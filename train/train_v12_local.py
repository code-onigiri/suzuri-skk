#!/usr/bin/env python3
"""Warm-start a local SZSK0010 reranker from the shipped SZSK0009 model."""

from __future__ import annotations

import argparse
import gzip
import math
import struct
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

NUM_SLOTS = 8
NUM_BAGS = NUM_SLOTS + 1
LEGACY_FUSION_IN_DIM = 52
FUSION_IN_DIM = 64
META_DIM = FUSION_IN_DIM - 12
META_WIDTHS = {b"SZTR0006": 34, b"SZTR0007": 40, b"SZTR0008": META_DIM}
DEFAULT_BASE = Path.home() / ".local/share/suzuri-ime/skk_reranker_v11.szsk"
DENSE_WEIGHTS = (
    "near_slot_w", "far_slot_w", "q_fc1.weight", "q_fc1.bias",
    "q_fc2.weight", "q_fc2.bias", "slot_proj.weight", "slot_proj.bias",
    "film_proj.weight", "film_proj.bias",
)


class BinaryReader:
    def __init__(self, path: Path):
        self.path = path
        self.data = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
        self.offset = 8

    def take(self, dtype, *shape):
        count = math.prod(shape)
        size = np.dtype(dtype).itemsize * count
        if self.offset + size > len(self.data):
            raise ValueError(f"Truncated binary: {self.path}")
        result = np.frombuffer(self.data, dtype=dtype, count=count, offset=self.offset)
        self.offset += size
        return result.reshape(shape)

    def finish(self):
        if self.offset != len(self.data):
            raise ValueError(f"Trailing data in {self.path}")


def offsets(lengths):
    return np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(lengths, dtype=np.int64)))


class PackedDataset:
    def __init__(self, path: Path):
        reader = BinaryReader(path)
        width = META_WIDTHS.get(reader.data[:8])
        if width is None:
            raise ValueError(f"Unsupported SZTR magic in {path}")
        n, ctx_buckets, cand_buckets = map(int, reader.take("<u4", 3))
        q, c, ids = map(int, reader.take("<u8", 3))
        self.buckets = (ctx_buckets, cand_buckets)
        self.q_lens = reader.take("<u2", n, NUM_BAGS)
        self.q_ids = reader.take("<u4", q)
        self.counts = reader.take("u1", n)
        self.targets = reader.take("u1", n)
        c_lens = reader.take("<u2", c)
        self.c_ids = reader.take("<u4", ids)
        self.meta = np.zeros((c, META_DIM), dtype=np.float32)
        self.meta[:, :width] = reader.take("<f4", c, width)
        self.meta[:, 24] = 0.0
        reader.finish()
        self.q_starts = offsets(self.q_lens.sum(axis=1))
        self.c_starts = offsets(self.counts)
        id_starts = offsets(c_lens)
        self.c_lens = c_lens
        if (not n or not ctx_buckets or not cand_buckets or np.any(self.counts == 0)
                or np.any(self.targets >= self.counts)
                or (self.q_starts[-1], self.c_starts[-1], id_starts[-1]) != (q, c, ids)
                or self.q_ids.max(initial=0) >= ctx_buckets
                or self.c_ids.max(initial=0) >= cand_buckets
                or not np.isfinite(self.meta).all()):
            raise ValueError(f"Invalid or empty training data: {path}")
        self.cid_ex_starts = id_starts[self.c_starts]

    def __len__(self):
        return len(self.counts)

    def batch(self, indices, device):
        def gather(array, starts, ends, indices):
            return np.concatenate([array[starts[i]:ends[i]] for i in indices])

        q_lens = self.q_lens[indices].astype(np.int64)
        q_ids = gather(self.q_ids, self.q_starts, self.q_starts[1:], indices).astype(np.int64)
        counts = self.counts[indices].astype(np.int64)
        c_lens = gather(self.c_lens, self.c_starts, self.c_starts[1:], indices)
        meta = gather(self.meta, self.c_starts, self.c_starts[1:], indices)
        c_ids = gather(self.c_ids, self.cid_ex_starts, self.cid_ex_starts[1:],
                       indices).astype(np.int64)
        arrays = (q_ids, offsets(q_lens.ravel())[:-1], q_lens, c_ids, offsets(c_lens)[:-1],
                  meta, counts, self.targets[indices].astype(np.int64))
        return int(counts.max()), tuple(torch.from_numpy(x).to(device) for x in arrays)


class Reranker(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.dims = dims
        ctx_b, cand_b, d_ctx, d_hidden, d_sem, d_syn, d_fuse = dims
        self.d_ctx, self.d_sem, self.d_syn = d_ctx, d_sem, d_syn
        self.ctx_emb = nn.EmbeddingBag(ctx_b, d_ctx, mode="sum")
        self.ctx_sal_raw = nn.Parameter(torch.zeros(ctx_b))
        self.cand_emb = nn.EmbeddingBag(cand_b, d_sem + d_syn, mode="mean")
        self.near_slot_w = nn.Parameter(torch.zeros(4))
        self.far_slot_w = nn.Parameter(torch.zeros(4))
        self.q_fc1 = nn.Linear(3 * d_ctx, d_hidden)
        self.q_fc2 = nn.Linear(d_hidden, d_sem + d_syn)
        self.slot_proj = nn.Linear(d_ctx, d_sem)
        self.film_proj = nn.Linear(d_ctx, d_sem)
        self.f_skip = nn.Parameter(torch.zeros(LEGACY_FUSION_IN_DIM))
        self.f_fc1 = nn.Linear(LEGACY_FUSION_IN_DIM, d_fuse)
        self.f_fc2 = nn.Linear(d_fuse, 1)
        self.new_skip = nn.Parameter(torch.zeros(FUSION_IN_DIM - LEGACY_FUSION_IN_DIM))
        self.new_w1 = nn.Parameter(torch.zeros(d_fuse, FUSION_IN_DIM - LEGACY_FUSION_IN_DIM))

    def forward(self, k_max, q_ids, q_offsets, q_lens, c_ids, c_offsets, c_meta, counts):
        b = counts.numel()
        sal = F.softplus(self.ctx_sal_raw[q_ids])
        q_bags = self.ctx_emb(q_ids, q_offsets, per_sample_weights=sal)
        bag_idx = torch.arange(b * NUM_BAGS, device=q_ids.device).repeat_interleave(
            q_lens.flatten(), output_size=q_ids.numel()
        )
        denom = sal.new_zeros(b * NUM_BAGS).index_add_(0, bag_idx, sal)
        q_bags = (q_bags / (denom[:, None] + 1e-6)).reshape(b, NUM_BAGS, self.d_ctx)
        slots, rd = q_bags[:, :NUM_SLOTS], q_bags[:, NUM_SLOTS]
        has_slot = q_lens[:, :NUM_SLOTS] > 0
        near = torch.einsum("bmd,m->bd", slots[:, :4], self.near_slot_w)
        far = torch.einsum("bmd,m->bd", slots[:, 4:], self.far_slot_w)
        q = self.q_fc2(F.relu(self.q_fc1(torch.cat((near, far, rd), dim=-1))))
        slot_keys = self.slot_proj(slots) * (1 + torch.tanh(self.film_proj(rd)))[:, None]

        c = self.cand_emb(c_ids, c_offsets)
        batch_idx = torch.arange(b, device=c.device).repeat_interleave(counts, output_size=len(c))
        starts = counts.cumsum(0) - counts
        pos = torch.arange(len(c), device=c.device) - starts[batch_idx]
        valid = torch.arange(k_max, device=c.device)[None] < counts[:, None]
        padded = c.new_zeros((b, k_max, c.shape[1]))
        padded[batch_idx, pos] = c
        c_sem, c_syn = padded.split((self.d_sem, self.d_syn), dim=-1)
        q_sem, q_syn = q.split((self.d_sem, self.d_syn), dim=-1)
        inv_sem, inv_syn = self.d_sem ** -0.5, self.d_syn ** -0.5
        sem = (c_sem * q_sem[:, None]).sum(dim=-1) * inv_sem
        syn = (c_syn * q_syn[:, None]).sum(dim=-1) * inv_syn
        sims = (c_sem @ slot_keys.transpose(1, 2)) * inv_sem
        sims = sims.masked_fill(~has_slot[:, None], -torch.inf)
        any_slot = has_slot.any(dim=-1, keepdim=True)
        any_near = has_slot[:, :2].any(dim=-1, keepdim=True)
        sims = torch.where(any_slot[:, :, None], sims, 0.0)
        best = sims.amax(dim=-1)
        lse = torch.where(any_slot,
                          sims.logsumexp(dim=-1) - has_slot.sum(dim=-1, keepdim=True).clamp_min(1).log(),
                          0.0)
        near = torch.where(any_near, sims[:, :, :2].amax(dim=-1), 0.0)

        def center(x):
            return x - x.masked_fill(~valid, 0.0).sum(dim=-1, keepdim=True) / counts[:, None]

        def contrast(x):
            return x - x.masked_fill(~valid, -torch.inf).amax(dim=-1, keepdim=True)

        neural = torch.stack((sem, syn, center(sem), center(syn), contrast(sem), contrast(syn),
                              best, center(best), contrast(best), lse, contrast(lse), contrast(near)), dim=-1)
        feats = torch.cat((neural[batch_idx, pos], c_meta), dim=-1)
        old, new = feats.split((LEGACY_FUSION_IN_DIM, FUSION_IN_DIM - LEGACY_FUSION_IN_DIM), dim=-1)
        hidden = self.f_fc1(old) + F.linear(new, self.new_w1)
        scores = old @ self.f_skip + new @ self.new_skip + self.f_fc2(F.relu(hidden)).squeeze(-1)
        logits = scores.new_full((b, k_max), -torch.inf)
        logits[batch_idx, pos] = scores
        return logits


@torch.no_grad()
def warm_start(path):
    reader = BinaryReader(path)
    magic = reader.data[:8]
    if magic not in (b"SZSK0009", b"SZSK0010"):
        raise ValueError(f"Expected a SZSK0009 or SZSK0010 warm start: {path}")
    dims = tuple(map(int, reader.take("<u4", 7)))
    ctx_b, cand_b, d_ctx, _, d_sem, d_syn, _ = dims
    if any(d < 1 for d in dims):
        raise ValueError(f"Invalid SZSK dimensions: {dims}")
    ctx_q = reader.take("i1", ctx_b, d_ctx)
    ctx_scale = reader.take("<f4", ctx_b, 1)
    sal = reader.take("<f4", ctx_b)
    cand_q = reader.take("i1", cand_b, d_sem + d_syn)
    cand_scale = reader.take("<f4", cand_b, 1)
    if np.any(sal <= 0) or not np.isfinite(sal).all():
        raise ValueError("Expected positive, finite context saliency")
    model = Reranker(dims)
    model.ctx_emb.weight.copy_(torch.from_numpy(ctx_q * ctx_scale))
    model.cand_emb.weight.copy_(torch.from_numpy(cand_q * cand_scale))
    # Stable inverse of softplus: x + log(1 - exp(-x)).
    model.ctx_sal_raw.copy_(torch.from_numpy(sal + np.log(-np.expm1(-sal))))
    weights = dict(model.named_parameters())
    for name in DENSE_WEIGHTS:
        param = weights[name]
        param.copy_(torch.from_numpy(reader.take("<f4", *param.shape).copy()))
    width = FUSION_IN_DIM if magic == b"SZSK0010" else LEGACY_FUSION_IN_DIM
    skip = torch.from_numpy(reader.take("<f4", width).copy())
    first = torch.from_numpy(reader.take("<f4", dims[-1], width).copy())
    model.f_skip.copy_(skip[:LEGACY_FUSION_IN_DIM])
    model.f_fc1.weight.copy_(first[:, :LEGACY_FUSION_IN_DIM])
    if magic == b"SZSK0010":
        model.new_skip.copy_(skip[LEGACY_FUSION_IN_DIM:])
        model.new_w1.copy_(first[:, LEGACY_FUSION_IN_DIM:])
    for name in ("f_fc1.bias", "f_fc2.weight", "f_fc2.bias"):
        param = weights[name]
        param.copy_(torch.from_numpy(reader.take("<f4", *param.shape).copy()))
    reader.finish()
    return model


def quantize_rows(emb):
    weights = emb.detach().cpu().numpy()
    max_abs = np.max(np.abs(weights), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype("<f4")
    quantized = np.clip(np.round(weights / scales[:, None]), -127, 127).astype(np.int8)
    return quantized, scales


@torch.no_grad()
def export(model, path):
    def write_float(out, x):
        out.write(x.detach().cpu().numpy().astype("<f4", copy=False).tobytes())

    ctx_q, ctx_scale = quantize_rows(model.ctx_emb.weight)
    cand_q, cand_scale = quantize_rows(model.cand_emb.weight)
    params = dict(model.named_parameters())
    with path.open("wb") as out:
        out.write(struct.pack("<8s7I", b"SZSK0010", *model.dims))
        out.write(ctx_q.tobytes())
        out.write(ctx_scale.tobytes())
        write_float(out, F.softplus(model.ctx_sal_raw))
        out.write(cand_q.tobytes())
        out.write(cand_scale.tobytes())
        for name in DENSE_WEIGHTS:
            write_float(out, params[name])
        write_float(out, torch.cat((model.f_skip, model.new_skip)))
        write_float(out, torch.cat((model.f_fc1.weight, model.new_w1), dim=1))
        for name in ("f_fc1.bias", "f_fc2.weight", "f_fc2.bias"):
            write_float(out, params[name])


def train(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    model = warm_start(args.base.expanduser())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    warm_path = args.out_dir / "epoch-00.szsk"
    export(model, warm_path)
    print(f"Exported warm start: {warm_path}", flush=True)
    if args.epochs == 0:
        return

    datasets = [PackedDataset(p.expanduser()) for p in args.train]
    for p, data in zip(args.train, datasets):
        if data.buckets != model.dims[:2]:
            raise ValueError(f"{p}: packed buckets {data.buckets}, expected {model.dims[:2]}")
        print(f"{p}: {len(data):,} examples")
    model.to(device)
    fresh = [model.new_skip, model.new_w1]
    pretrained = []
    for name, p in model.named_parameters():
        if p is model.new_skip or p is model.new_w1:
            continue
        trainable = args.lr_backbone > 0 and (not args.freeze_backbone or name.startswith("f_"))
        p.requires_grad_(trainable)
        if trainable:
            pretrained.append(p)
    anchor = [p.detach().clone() for p in pretrained] if args.anchor_lambda else []
    optimizer = torch.optim.AdamW([
        {"params": pretrained, "lr": args.lr_backbone},
        {"params": fresh, "lr": args.lr_new},
    ], weight_decay=0.0)
    where = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)
    print(f"Training on {where}; {sum(map(len, datasets)):,} examples/epoch", flush=True)

    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        jobs = []
        for ds in datasets:
            indices = rng.permutation(len(ds))
            jobs.extend((ds, indices[i:i + args.batch_size]) for i in range(0, len(ds), args.batch_size))
        rng.shuffle(jobs)
        loss_sum = correct = n = 0
        for ds, indices in jobs:
            k_max, (*inputs, target) = ds.batch(indices, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(k_max, *inputs)
            loss = F.cross_entropy(logits, target)
            if args.margin_weight:
                gold = logits.gather(1, target[:, None]).squeeze(1)
                negative = logits.scatter(1, target[:, None], -torch.inf).amax(dim=1)
                loss = loss + args.margin_weight * F.relu(args.margin + negative - gold).mean()
            if anchor:
                drift = sum((p - initial).square().mean() for p, initial in zip(pretrained, anchor))
                loss = loss + args.anchor_lambda * drift
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Non-finite loss at epoch {epoch}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            n += len(indices)
            loss_sum += loss.item() * len(indices)
            correct += (logits.argmax(dim=1) == target).sum().item()
        out = args.out_dir / f"epoch-{epoch:02d}.szsk"
        export(model, out)
        print(f"Epoch {epoch:02d}: loss={loss_sum / n:.4f} Top-1={100 * correct / n:.2f}% "
              f"({time.monotonic() - start:.1f}s) -> {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--train", type=Path, action="append", default=[], help="Repeat to add shards.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr-new", type=float, default=2e-3)
    parser.add_argument("--lr-backbone", type=float, default=2e-4)
    parser.add_argument("--freeze-backbone", action="store_true", help="Train only the fusion layer.")
    parser.add_argument("--anchor-lambda", type=float, default=1e-2)
    parser.add_argument("--margin-weight", type=float, default=0.22)
    parser.add_argument("--margin", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20261228)
    args = parser.parse_args()
    if args.epochs < 0 or args.batch_size < 1 or (args.epochs and not args.train):
        parser.error("Use nonnegative epochs, a positive batch size, and --train for training.")
    for option in ("lr_new", "lr_backbone", "anchor_lambda", "margin_weight", "margin"):
        value = getattr(args, option)
        if not math.isfinite(value) or value < 0:
            parser.error(f"--{option.replace('_', '-')} must be finite and nonnegative")
    train(args)


if __name__ == "__main__":
    main()
