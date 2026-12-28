"""Adapt v11's fusion head or all dense layers to packed Japanese weak-domain samples."""

import argparse
import math
import struct
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from szsk_v11 import SuzuriV11Student, _load_sztr

HEADER = struct.Struct("<8s7I")
DENSE_NAMES = (
    "near_slot_w", "far_slot_w", "q_fc1.weight", "q_fc1.bias",
    "q_fc2.weight", "q_fc2.bias", "slot_proj.weight", "slot_proj.bias",
    "film_proj.weight", "film_proj.bias", "f_skip",
    "f_fc1.weight", "f_fc1.bias", "f_fc2.weight", "f_fc2.bias",
)


def load_v11(blob):
    magic, ctx, cand, dctx, dq, dsem, dsyn, dfuse = HEADER.unpack_from(blob)
    if magic != b"SZSK0009":
        raise ValueError("Expected an SZSK0009 model")
    model = SuzuriV11Student(ctx, cand, dctx, dq, dsem, dsyn, dfuse)
    off = HEADER.size

    def read(dtype, shape):
        nonlocal off
        arr = np.frombuffer(blob, dtype=dtype, count=int(np.prod(shape)), offset=off)
        off += arr.nbytes
        return torch.from_numpy(arr.reshape(shape).copy())

    with torch.no_grad():
        ctx_q = read("i1", (ctx, dctx))
        ctx_scale = read("<f4", (ctx, 1))
        sal = read("<f4", (ctx,))
        cand_q = read("i1", (cand, dsem + dsyn))
        cand_scale = read("<f4", (cand, 1))
        model.ctx_emb.weight.copy_(ctx_q * ctx_scale)
        model.ctx_sal_raw.copy_(sal + torch.log(-torch.expm1(-sal)))
        model.cand_emb.weight.copy_(cand_q * cand_scale)
        dense_offset = off
        for name in DENSE_NAMES:
            param = model.get_parameter(name)
            param.copy_(read("<f4", tuple(param.shape)))
    if off != len(blob):
        raise ValueError("Unexpected trailing SZSK0009 data")
    return model, dense_offset


def export_v11(model, original, dense_offset):
    return original[:dense_offset] + b"".join(
        model.get_parameter(n).detach().cpu().numpy().astype("<f4").tobytes()
        for n in DENSE_NAMES
    )


def make_batch(ds, idx, device):
    def gather(data, starts, ends):
        return np.concatenate([data[a:b] for a, b in zip(starts, ends)])

    def offsets(lengths):
        return np.cumsum(np.r_[0, lengths[:-1]], dtype=np.int64)

    qa, qb = ds["q_ex_starts"][idx], ds["q_ex_starts"][idx + 1]
    ca, cb = ds["c_ex_starts"][idx], ds["c_ex_starts"][idx + 1]
    ia, ib = ds["cid_cand_starts"][ca], ds["cid_cand_starts"][cb]
    q_len = ds["q_bag_lens"][idx].astype(np.int64)
    arrays = (
        gather(ds["q_ids"], qa, qb).astype(np.int64), offsets(q_len.ravel()), q_len,
        gather(ds["c_ids"], ia, ib).astype(np.int64), offsets(gather(ds["c_bag_lens"], ca, cb)),
        gather(ds["c_meta"], ca, cb), ds["cand_counts"][idx].astype(np.int64),
        ds["targets"][idx].astype(np.int64),
    )
    return tuple(torch.from_numpy(a).to(device) for a in arrays)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument(
        "--data", required=True, type=Path,
        help="Packed SZTR data. For shipped v11, pack with --ctx-buckets 262144 --cand-buckets 262144.",
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--trainable", choices=("fusion", "dense"), default="fusion")
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1 or (args.max_steps is not None and args.max_steps < 1):
        parser.error("epochs, batch size, and max steps must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("learning rate must be finite and positive")
    start = time.monotonic()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    print(f"Device: {torch.cuda.get_device_name(device) if device.type == 'cuda' else device}", flush=True)
    blob = args.model.read_bytes()
    student, offset = load_v11(blob)
    ds = _load_sztr(args.data)
    if (ds["ctx_buckets"], ds["cand_buckets"]) != (student.ctx_buckets, student.cand_buckets):
        parser.error(
            f"Packed feature buckets ({ds['ctx_buckets']}, {ds['cand_buckets']}) do not match the seed model. "
            f"Repack with --ctx-buckets {student.ctx_buckets} --cand-buckets {student.cand_buckets}."
        )
    teacher, _ = load_v11(blob)
    student.to(device).eval().requires_grad_(False)
    teacher.to(device).eval().requires_grad_(False)
    for name, param in student.named_parameters():
        param.requires_grad_(name in DENSE_NAMES if args.trainable == "dense" else name.startswith("f_"))
    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, student.parameters()),
                            lr=args.lr, weight_decay=0.0)
    if ds["num_ex"] == 0:
        raise ValueError("No training samples")
    rng = np.random.default_rng(20261228)
    steps_per_epoch = math.ceil(ds["num_ex"] / args.batch_size)
    steps = steps_per_epoch * args.epochs
    if args.max_steps is not None:
        steps = min(steps, args.max_steps)
    checkpoints = {max(1, steps_per_epoch // 4), max(1, steps // 4), max(1, steps // 2), steps}
    print(f"Training {args.trainable} at lr={args.lr:g} for {steps} steps", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    for i in range(steps):
        batch = i % steps_per_epoch
        if batch == 0:
            order = rng.permutation(ds["num_ex"])
        idx = order[batch * args.batch_size:(batch + 1) * args.batch_size]
        step = i + 1
        *inputs, targets = make_batch(ds, idx, device)
        with torch.no_grad():
            baseline, _ = teacher(*inputs)
        logits, _ = student(*inputs)
        supervised = F.cross_entropy(logits, targets)
        anchor = F.kl_div(F.log_softmax(logits, dim=1), F.softmax(baseline, dim=1),
                          reduction="batchmean")
        loss = supervised + anchor
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in checkpoints:
            path = args.out / f"skk_reranker_v11_weakdomain_{step:03}.szsk"
            path.write_bytes(export_v11(student, blob, offset))
            print(f"step={step}/{steps} CE={supervised.item():.4f} KL={anchor.item():.4f} "
                  f"elapsed={time.monotonic() - start:.2f}s wrote {path.name}", flush=True)


if __name__ == "__main__":
    main()
