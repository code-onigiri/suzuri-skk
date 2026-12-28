#!/usr/bin/env python3
"""Modal A100-40GB Trainer for `SZSK0009` (v10): Unified Bilingual Japanese-English + FiLM-Gated 8-Slot + Ruri-v3 + 3B LLM Distillation.

Jointly trains on:
  - `/data/train_v9.sztr.gz` (2.5M+ Japanese SKK examples + 250k 3B LLM teacher soft targets; bilingual meta slots = 0.0 -> 100% zero distribution shift!)
  - `/data/train_bilingual_v10.sztr.gz` (10,000+ JP/EN collision + tech + English-context examples packed with `SZTR0007`, upsampled 14x)

Exports `SZSK0009` (`FUSION_IN_DIM = 52`, INT8 embeddings) -> `artifacts/skk_reranker_v10.szsk`.
"""

from __future__ import annotations

import math
import struct
import time
from pathlib import Path

import modal

app = modal.App("suzuri-skk-v11")
vol = modal.Volume.from_name("suzuri-skk-vol", create_if_missing=True)

student_image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch==2.6.0",
    "numpy>=2.0.0",
).add_local_python_source("szsk_v11")

def _concat_ds(a: dict, b: dict) -> dict:
    import numpy as np

    assert a["ctx_buckets"] == b["ctx_buckets"] and a["cand_buckets"] == b["cand_buckets"]
    num_ex = a["num_ex"] + b["num_ex"]
    q_bag_lens = np.concatenate([a["q_bag_lens"], b["q_bag_lens"]], axis=0)
    q_ids = np.concatenate([a["q_ids"], b["q_ids"]], axis=0)
    cand_counts = np.concatenate([a["cand_counts"], b["cand_counts"]], axis=0)
    targets = np.concatenate([a["targets"], b["targets"]], axis=0)
    c_bag_lens = np.concatenate([a["c_bag_lens"], b["c_bag_lens"]], axis=0)
    c_ids = np.concatenate([a["c_ids"], b["c_ids"]], axis=0)
    c_meta = np.concatenate([a["c_meta"], b["c_meta"]], axis=0)

    q_ex_lens = q_bag_lens.sum(axis=1, dtype=np.int64)
    q_ex_starts = np.zeros(num_ex + 1, dtype=np.int64)
    np.cumsum(q_ex_lens, out=q_ex_starts[1:])

    c_ex_starts = np.zeros(num_ex + 1, dtype=np.int64)
    np.cumsum(cand_counts.astype(np.int64), out=c_ex_starts[1:])

    cid_cand_starts = np.zeros(len(c_bag_lens) + 1, dtype=np.int64)
    np.cumsum(c_bag_lens.astype(np.int64), out=cid_cand_starts[1:])

    return {
        "num_ex": int(num_ex),
        "ctx_buckets": a["ctx_buckets"],
        "cand_buckets": a["cand_buckets"],
        "q_bag_lens": q_bag_lens,
        "q_ids": q_ids,
        "q_ex_starts": q_ex_starts,
        "cand_counts": cand_counts,
        "targets": targets,
        "c_ex_starts": c_ex_starts,
        "c_bag_lens": c_bag_lens,
        "c_ids": c_ids,
        "cid_cand_starts": cid_cand_starts,
        "c_meta": c_meta,
    }


@app.function(
    image=student_image,
    gpu="A100-40GB",
    memory=65536,
    volumes={"/data": vol},
    timeout=2400,
)
def train_v11_remote(
    train_jp_name: str = "train_v9.sztr.gz",
    val_jp_name: str = "val_v9.sztr.gz",
    train_bi_name: str = "train_bilingual_v10.sztr.gz",
    val_bi_name: str = "val_bilingual_v10.sztr.gz",
    train_gm_name: str = "train_games_colloquial_v11.sztr.gz",
    val_gm_name: str = "val_games_colloquial_v11.sztr.gz",
    teacher_name: str = "teacher_logits_v7_3b.npz",
    out_name: str = "skk_reranker_v11.szsk",
    bi_upsample: int = 14,
    gm_upsample: int = 16,
    epochs: int = 4,
    batch_size: int = 1536,
    lr: float = 2.0e-3,
    weight_decay: float = 2.5e-2,
    d_ctx: int = 64,
    d_q_hidden: int = 128,
    d_sem: int = 64,
    d_syn: int = 32,
    d_fuse_hidden: int = 48,
    kl_temp: float = 1.5,
    kl_weight: float = 0.65,
    margin_weight: float = 0.22,
    label_smoothing: float = 0.015,
    ema_decay: float = 0.9992,
    seed: int = 20261213,
) -> bytes:
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from szsk_v11 import SuzuriV11Student, _load_sztr

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})")

    t0 = time.time()
    tr_jp = _load_sztr(Path("/data") / train_jp_name)
    va_jp = _load_sztr(Path("/data") / val_jp_name)
    tr_bi = _load_sztr(Path("/data") / train_bi_name)
    va_bi = _load_sztr(Path("/data") / val_bi_name)
    tr_gm = _load_sztr(Path("/data") / train_gm_name)
    va_gm = _load_sztr(Path("/data") / val_gm_name)
    jp_n = tr_jp["num_ex"]
    bi_n = tr_bi["num_ex"]
    gm_n = tr_gm["num_ex"]
    tr = _concat_ds(_concat_ds(tr_jp, tr_bi), tr_gm)
    del tr_jp, tr_bi, tr_gm
    print(
        f"Loaded train_jp={jp_n:,} + train_bi={bi_n:,} ({bi_upsample}x) + train_gm={gm_n:,} ({gm_upsample}x) | "
        f"val_jp={va_jp['num_ex']:,} val_bi={va_bi['num_ex']:,} val_gm={va_gm['num_ex']:,} in {time.time() - t0:.1f}s"
    )

    teacher_map = np.full(tr["num_ex"], -1, dtype=np.int32)
    teacher_scores_arr = None
    t_path = Path("/data") / teacher_name
    if teacher_name and t_path.exists():
        tz = np.load(t_path)
        t_idx = tz["ex_indices"]
        teacher_scores_arr = tz["teacher_scores"]
        valid_mask = (t_idx >= 0) & (t_idx < jp_n)
        teacher_map[t_idx[valid_mask]] = np.arange(len(t_idx), dtype=np.int32)[valid_mask]
        print(f"Loaded 3B LLM Teacher soft targets: {int(valid_mask.sum()):,} examples")

    def make_batch(ds: dict, indices: np.ndarray, is_train: bool):
        q_lens_2d = ds["q_bag_lens"][indices].astype(np.int64)
        q_flat_lens = q_lens_2d.reshape(-1)
        q_starts = ds["q_ex_starts"][indices]
        q_ends = ds["q_ex_starts"][indices + 1]
        q_ids_list = [ds["q_ids"][s:e] for s, e in zip(q_starts, q_ends)]
        q_ids_np = np.concatenate(q_ids_list).astype(np.int64) if q_ids_list else np.empty(0, np.int64)
        q_off_np = np.zeros(len(q_flat_lens), dtype=np.int64)
        if len(q_flat_lens) > 1:
            np.cumsum(q_flat_lens[:-1], out=q_off_np[1:])

        counts_np = ds["cand_counts"][indices].astype(np.int64)
        targets_np = ds["targets"][indices].astype(np.int64)

        c_starts = ds["c_ex_starts"][indices]
        c_ends = ds["c_ex_starts"][indices + 1]
        c_bag_lens_np = np.concatenate([ds["c_bag_lens"][s:e] for s, e in zip(c_starts, c_ends)])
        c_meta_np = np.concatenate([ds["c_meta"][s:e] for s, e in zip(c_starts, c_ends)], axis=0)

        cid_starts = ds["cid_cand_starts"][c_starts]
        cid_ends = ds["cid_cand_starts"][c_ends]
        c_ids_np = np.concatenate([ds["c_ids"][s:e] for s, e in zip(cid_starts, cid_ends)]).astype(np.int64)

        c_off_np = np.zeros(len(c_bag_lens_np), dtype=np.int64)
        if len(c_bag_lens_np) > 1:
            np.cumsum(c_bag_lens_np[:-1], out=c_off_np[1:])

        if is_train and len(q_ids_np) > 0:
            drop_mask = np.random.random(len(q_ids_np)) < 0.09
            if drop_mask.any():
                q_ids_np = q_ids_np.copy()
                q_ids_np[drop_mask] = 0
        if is_train and len(c_ids_np) > 0:
            cdrop = np.random.random(len(c_ids_np)) < 0.05
            if cdrop.any():
                c_ids_np = c_ids_np.copy()
                c_ids_np[cdrop] = 0

        t_logits_t = None
        t_has_t = None
        if is_train and teacher_scores_arr is not None:
            k_max = int(counts_np.max())
            t_rows = teacher_map[indices]
            has_t = t_rows >= 0
            if has_t.any():
                t_mat = np.full((len(indices), k_max), -50.0, dtype=np.float32)
                w_k = min(k_max, teacher_scores_arr.shape[1])
                t_mat[has_t, :w_k] = teacher_scores_arr[t_rows[has_t], :w_k].astype(np.float32)
                t_logits_t = torch.from_numpy(t_mat).to(device, non_blocking=True)
                t_has_t = torch.from_numpy(has_t).to(device, non_blocking=True)

        return (
            torch.from_numpy(q_ids_np).to(device, non_blocking=True),
            torch.from_numpy(q_off_np).to(device, non_blocking=True),
            torch.from_numpy(q_lens_2d).to(device, non_blocking=True),
            torch.from_numpy(c_ids_np).to(device, non_blocking=True),
            torch.from_numpy(c_off_np).to(device, non_blocking=True),
            torch.from_numpy(c_meta_np).to(device, non_blocking=True),
            torch.from_numpy(counts_np).to(device, non_blocking=True),
            torch.from_numpy(targets_np).to(device, non_blocking=True),
            t_logits_t,
            t_has_t,
        )

    @torch.no_grad()
    def eval_ds(m: nn.Module, ds: dict) -> tuple[float, float, float]:
        m.eval()
        top1 = 0
        top3 = 0
        loss_sum = 0.0
        n = ds["num_ex"]
        all_idx = np.arange(n)
        for i in range(0, n, batch_size):
            idx = all_idx[i : i + batch_size]
            q_ids, q_off, q_lens, c_ids, c_off, c_meta, counts, targets, _, _ = make_batch(ds, idx, False)
            logits, _ = m(q_ids, q_off, q_lens, c_ids, c_off, c_meta, counts)
            loss_sum += float(F.cross_entropy(logits, targets, reduction="sum").item())
            preds = logits.argmax(dim=1)
            top1 += int((preds == targets).sum().item())
            k3 = min(3, logits.shape[1])
            top3_idx = logits.topk(k3, dim=1).indices
            top3 += int((top3_idx == targets.unsqueeze(1)).any(dim=1).sum().item())
        return 100.0 * top1 / n, 100.0 * top3 / n, loss_sum / n

    dims = (tr["ctx_buckets"], tr["cand_buckets"], d_ctx, d_q_hidden, d_sem, d_syn, d_fuse_hidden)
    model = SuzuriV11Student(*dims).to(device)
    ema_model = SuzuriV11Student(*dims).to(device)
    ema_model.load_state_dict(model.state_dict())

    jv1, jv3, jvl = eval_ds(model, va_jp)
    bv1, bv3, bvl = eval_ds(model, va_bi)
    print(
        f"Init | JP val loss={jvl:.4f} Top1={jv1:.2f}% Top3={jv3:.2f}% | "
        f"BI val loss={bvl:.4f} Top1={bv1:.2f}% Top3={bv3:.2f}%"
    )

    opt = torch.optim.AdamW(
        [
            {"params": [model.ctx_emb.weight, model.cand_emb.weight], "lr": lr, "weight_decay": weight_decay},
            {"params": [model.ctx_sal_raw], "lr": lr * 0.5, "weight_decay": 1e-3},
            {
                "params": [p for n, p in model.named_parameters() if "emb" not in n and "sal" not in n],
                "lr": lr * 0.7,
                "weight_decay": 1e-3,
            },
        ]
    )

    bi_indices = np.arange(jp_n, jp_n + bi_n)
    gm_indices = np.arange(jp_n + bi_n, jp_n + bi_n + gm_n)
    epoch_pool = np.concatenate(
        [np.arange(jp_n)] + [bi_indices] * bi_upsample + [gm_indices] * gm_upsample
    )
    steps_per_ep = (len(epoch_pool) + batch_size - 1) // batch_size
    total_steps = epochs * steps_per_ep
    warmup = max(250, total_steps // 12)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    best_score = 1e9
    best_state = None
    global_step = 0

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        perm = np.random.permutation(epoch_pool)
        half_pt = (len(perm) // 2 // batch_size) * batch_size
        tr_loss = 0.0
        tr_top1 = 0
        for i in range(0, len(perm), batch_size):
            idx = perm[i : i + batch_size]
            q_ids, q_off, q_lens, c_ids, c_off, c_meta, counts, targets, t_logits, t_has = make_batch(tr, idx, True)
            opt.zero_grad(set_to_none=True)
            logits, valid = model(q_ids, q_off, q_lens, c_ids, c_off, c_meta, counts)

            log_probs = F.log_softmax(logits, dim=1)
            nll = -log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
            vf = valid.float()
            smooth_loss = -(log_probs.masked_fill(~valid, 0.0).sum(dim=1) / vf.sum(dim=1).clamp(min=1.0))
            ce_vec = (1.0 - label_smoothing) * nll + label_smoothing * smooth_loss

            gold_s = logits.gather(1, targets.unsqueeze(1))
            neg_mask = valid.clone()
            neg_mask.scatter_(1, targets.unsqueeze(1), False)
            neg_logits = logits.masked_fill(~neg_mask, -1e9)
            k_neg = min(3, neg_logits.shape[1])
            top_negs = neg_logits.topk(k_neg, dim=1).values
            margin_loss = F.softplus(top_negs - gold_s + 0.75).masked_fill(top_negs < -1e4, 0.0).mean(dim=1)

            loss_vec = ce_vec + margin_weight * margin_loss

            if t_logits is not None and t_has is not None:
                t_valid = valid & (t_logits > -49.0)
                t_cnt = t_valid.sum(dim=1)
                use_kl = t_has & (t_cnt >= 2)
                if use_kl.any():
                    s_sub = logits[use_kl].masked_fill(~t_valid[use_kl], -1e9) / kl_temp
                    t_sub = t_logits[use_kl].masked_fill(~t_valid[use_kl], -1e9) / kl_temp
                    p_t = F.softmax(t_sub, dim=1)
                    log_p_s = F.log_softmax(s_sub, dim=1)
                    kl_terms = torch.where(
                        t_valid[use_kl],
                        p_t * (torch.log(p_t.clamp(min=1e-9)) - log_p_s),
                        torch.zeros_like(p_t),
                    )
                    kl_vec = kl_terms.sum(dim=1) * (kl_temp * kl_temp)
                    loss_vec = loss_vec.clone()
                    loss_vec[use_kl] = (1.0 - kl_weight) * loss_vec[use_kl] + kl_weight * kl_vec

            loss = loss_vec.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            global_step += 1

            d = min(ema_decay, (1 + global_step) / (10 + global_step))
            with torch.no_grad():
                for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                    p_ema.mul_(d).add_(p, alpha=1.0 - d)

            tr_loss += float(loss.item()) * len(idx)
            tr_top1 += int((logits.argmax(dim=1) == targets).sum().item())

            if i == half_pt and ep >= 2:
                je1, je3, jel = eval_ds(ema_model, va_jp)
                be1, be3, bel = eval_ds(ema_model, va_bi)
                ge1, ge3, gel = eval_ds(ema_model, va_gm)
                comb = jel + 0.12 * bel + 0.08 * gel
                print(
                    f"  Epoch {ep-0.5:4.1f}/{epochs} | "
                    f"JP={je1:.2f}%/{je3:.2f}%({jel:.4f}) | "
                    f"BI={be1:.2f}%({bel:.4f}) | GM={ge1:.2f}%({gel:.4f})"
                )
                if comb < best_score:
                    best_score = comb
                    best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
                model.train()

        je1, je3, jel = eval_ds(ema_model, va_jp)
        be1, be3, bel = eval_ds(ema_model, va_bi)
        ge1, ge3, gel = eval_ds(ema_model, va_gm)
        comb = jel + 0.12 * bel + 0.08 * gel
        print(
            f"Epoch {ep:02d}/{epochs} ({time.time()-ep_t0:.1f}s) | "
            f"tr loss={tr_loss/len(perm):.4f} Top1={100.0*tr_top1/len(perm):.2f}% | "
            f"JP={je1:.2f}%/{je3:.2f}%({jel:.4f}) | "
            f"BI={be1:.2f}%({bel:.4f}) | GM={ge1:.2f}%({gel:.4f})"
        )
        if comb < best_score:
            best_score = comb
            best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    je1, je3, jel = eval_ds(model, va_jp)
    be1, be3, bel = eval_ds(model, va_bi)
    ge1, ge3, gel = eval_ds(model, va_gm)
    print(
        f"Selected best EMA checkpoint | "
        f"JP={je1:.2f}%/{je3:.2f}%({jel:.4f}) | "
        f"BI={be1:.2f}%({bel:.4f}) | GM={ge1:.2f}%({gel:.4f})"
    )

    def q_rows(w: np.ndarray):
        max_abs = np.max(np.abs(w), axis=1)
        scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
        q = np.clip(np.round(w / scales[:, None]), -127, 127).astype(np.int8)
        return q, scales

    ctx_q, ctx_s = q_rows(model.ctx_emb.weight.detach().cpu().numpy().astype(np.float32))
    ctx_sal = F.softplus(model.ctx_sal_raw.detach().cpu()).numpy().astype(np.float32)
    cand_q, cand_s = q_rows(model.cand_emb.weight.detach().cpu().numpy().astype(np.float32))

    chunks = [
        b"SZSK0009",
        struct.pack("<7I", model.ctx_buckets, model.cand_buckets, d_ctx, d_q_hidden, d_sem, d_syn, d_fuse_hidden),
        ctx_q.tobytes(),
        ctx_s.tobytes(),
        ctx_sal.tobytes(),
        cand_q.tobytes(),
        cand_s.tobytes(),
    ]
    for tensor in [
        model.near_slot_w,
        model.far_slot_w,
        model.q_fc1.weight,
        model.q_fc1.bias,
        model.q_fc2.weight,
        model.q_fc2.bias,
        model.slot_proj.weight,
        model.slot_proj.bias,
        model.film_proj.weight,
        model.film_proj.bias,
        model.f_skip,
        model.f_fc1.weight,
        model.f_fc1.bias,
        model.f_fc2.weight,
        model.f_fc2.bias,
    ]:
        chunks.append(tensor.detach().cpu().numpy().astype(np.float32).tobytes())

    blob = b"".join(chunks)
    out_vol = Path("/data") / out_name
    out_vol.write_bytes(blob)
    vol.commit()
    print(f"Saved SZSK0009 to /data/{out_name} ({len(blob)/(1024*1024):.2f} MB)")
    return blob


@app.local_entrypoint()
def main(
    out: str = "artifacts/skk_reranker_v11.szsk",
    epochs: int = 4,
    bi_upsample: int = 14,
    gm_upsample: int = 16,
) -> None:
    blob = train_v11_remote.remote(
        out_name=Path(out).name,
        epochs=epochs,
        bi_upsample=bi_upsample,
        gm_upsample=gm_upsample,
    )
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)
    print(f"Downloaded SZSK0009 to {out_path} ({len(blob)/(1024*1024):.2f} MB)")
