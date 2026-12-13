#!/usr/bin/env python3
"""Modal GPU trainer & SZSK0003 INT8 exporter for suzuri-skk (<1ms Residual Bi-Encoder).

Usage:
  1. Upload binary shards once:
     uv run --with modal modal volume create suzuri-skk-vol
     uv run --with modal modal volume put suzuri-skk-vol artifacts/data/train_v3.sztr /train_v3.sztr
     uv run --with modal modal volume put suzuri-skk-vol artifacts/data/val_v3.sztr /val_v3.sztr
  2. Train on Modal GPU & download .szsk:
     uv run --with modal modal run train/modal_train_v3.py --epochs 8 --out artifacts/skk_reranker_v3.szsk
"""

from __future__ import annotations

import math
import struct
import time
from pathlib import Path

import modal

app = modal.App("suzuri-skk-train")
vol = modal.Volume.from_name("suzuri-skk-vol", create_if_missing=True)

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch==2.6.0",
    "numpy>=2.0.0",
)


def _load_sztr(path: Path) -> dict:
    import gzip
    import numpy as np

    buf = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
    if buf[:8] != b"SZTR0001":
        raise ValueError(f"Invalid SZTR magic: {buf[:8]!r}")
    num_ex, ctx_b, cand_b, total_q, total_c, total_cid = struct.unpack_from("<3I3Q", buf, 8)
    off = 8 + 12 + 24

    q_bag_lens = np.frombuffer(buf, dtype=np.uint16, count=num_ex * 6, offset=off).reshape(num_ex, 6).copy()
    off += num_ex * 6 * 2
    q_ids = np.frombuffer(buf, dtype=np.uint32, count=total_q, offset=off).copy()
    off += total_q * 4
    cand_counts = np.frombuffer(buf, dtype=np.uint8, count=num_ex, offset=off).copy()
    off += num_ex
    targets = np.frombuffer(buf, dtype=np.uint8, count=num_ex, offset=off).copy()
    off += num_ex
    c_bag_lens = np.frombuffer(buf, dtype=np.uint16, count=total_c, offset=off).copy()
    off += total_c * 2
    c_ids = np.frombuffer(buf, dtype=np.uint32, count=total_cid, offset=off).copy()
    off += total_cid * 4
    c_meta = np.frombuffer(buf, dtype=np.float32, count=total_c * 18, offset=off).reshape(total_c, 18).copy()

    # Precompute cumulative offsets for O(1) slice batching
    q_ex_lens = q_bag_lens.sum(axis=1, dtype=np.int64)
    q_ex_starts = np.zeros(num_ex + 1, dtype=np.int64)
    np.cumsum(q_ex_lens, out=q_ex_starts[1:])

    c_ex_starts = np.zeros(num_ex + 1, dtype=np.int64)
    np.cumsum(cand_counts.astype(np.int64), out=c_ex_starts[1:])

    cid_cand_starts = np.zeros(total_c + 1, dtype=np.int64)
    np.cumsum(c_bag_lens.astype(np.int64), out=cid_cand_starts[1:])

    return {
        "num_ex": int(num_ex),
        "ctx_buckets": int(ctx_b),
        "cand_buckets": int(cand_b),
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
    image=image,
    gpu="L4",
    volumes={"/data": vol},
    timeout=1800,
)
def train_remote(
    train_name: str = "train_v3.sztr",
    val_name: str = "val_v3.sztr",
    out_name: str = "skk_reranker_v3.szsk",
    epochs: int = 8,
    batch_size: int = 1024,
    lr: float = 2.5e-3,
    weight_decay: float = 1.5e-2,
    d_ctx: int = 96,
    d_q_hidden: int = 256,
    d_sem: int = 96,
    d_syn: int = 48,
    d_fuse_hidden: int = 48,
    label_smoothing: float = 0.02,
    seed: int = 42,
) -> bytes:
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})")

    t0 = time.time()
    tr = _load_sztr(Path("/data") / train_name)
    va = _load_sztr(Path("/data") / val_name)
    print(
        f"Loaded train={tr['num_ex']:,} val={va['num_ex']:,} "
        f"(ctx_b={tr['ctx_buckets']}, cand_b={tr['cand_buckets']}) in {time.time() - t0:.1f}s"
    )

    class ResidualSkkReranker(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ctx_buckets = tr["ctx_buckets"]
            self.cand_buckets = tr["cand_buckets"]
            self.d_ctx = d_ctx
            self.d_q_hidden = d_q_hidden
            self.d_sem = d_sem
            self.d_syn = d_syn
            self.d_fuse_hidden = d_fuse_hidden
            d_cand = d_sem + d_syn

            self.ctx_emb = nn.EmbeddingBag(self.ctx_buckets, d_ctx, mode="mean", sparse=False)
            self.cand_emb = nn.EmbeddingBag(self.cand_buckets, d_cand, mode="mean", sparse=False)
            nn.init.normal_(self.ctx_emb.weight, std=0.03)
            nn.init.normal_(self.cand_emb.weight, std=0.03)

            self.q_fc1 = nn.Linear(6 * d_ctx, d_q_hidden)
            self.q_fc2 = nn.Linear(d_q_hidden, d_cand)
            self.q_drop = nn.Dropout(0.20)

            self.f_skip = nn.Parameter(torch.zeros(24))
            with torch.no_grad():
                # 強い統計ベースラインからの残差学習初期値
                self.f_skip[0] = 0.50   # s_sem
                self.f_skip[1] = 0.50   # s_syn
                self.f_skip[6] = 0.65   # dict_prior
                self.f_skip[7] = 1.80   # surf_freq
                self.f_skip[9] = 0.25   # stem_freq
                self.f_skip[10] = 1.30  # left_bi
                self.f_skip[12] = 1.50  # joined_uni
                self.f_skip[19] = -1.20 # is_symbol

            self.f_fc1 = nn.Linear(24, d_fuse_hidden)
            self.f_fc2 = nn.Linear(d_fuse_hidden, 1)
            nn.init.normal_(self.f_fc2.weight, std=0.02)
            nn.init.zeros_(self.f_fc2.bias)

        def forward(
            self,
            q_ids: torch.Tensor,
            q_offsets: torch.Tensor,
            c_ids: torch.Tensor,
            c_offsets: torch.Tensor,
            c_meta: torch.Tensor,
            counts: torch.Tensor,
        ) -> torch.Tensor:
            bsz = counts.shape[0]
            q_bags = self.ctx_emb(q_ids, q_offsets).view(bsz, 6 * self.d_ctx)
            q_hid = F.relu(self.q_fc1(self.q_drop(q_bags)))
            q_vec = self.q_fc2(self.q_drop(q_hid))  # [B, d_sem + d_syn]

            c_vecs = self.cand_emb(c_ids, c_offsets)  # [N_c, d_sem + d_syn]
            batch_idx = torch.repeat_interleave(
                torch.arange(bsz, device=counts.device), counts
            )
            q_exp = q_vec[batch_idx]

            s_sem = (c_vecs[:, : self.d_sem] * q_exp[:, : self.d_sem]).sum(dim=-1) / math.sqrt(self.d_sem)
            s_syn = (c_vecs[:, self.d_sem :] * q_exp[:, self.d_sem :]).sum(dim=-1) / math.sqrt(self.d_syn)

            # Pad [N_c] -> [B, K_max] for vectorized Sibling-Contrast & CrossEntropy
            k_max = int(counts.max().item())
            starts = torch.cumsum(counts, dim=0) - counts
            pos_in_ex = torch.arange(c_vecs.shape[0], device=counts.device) - torch.repeat_interleave(starts, counts)

            sem_pad = torch.full((bsz, k_max), -1e4, device=counts.device, dtype=s_sem.dtype)
            syn_pad = torch.full((bsz, k_max), -1e4, device=counts.device, dtype=s_syn.dtype)
            meta_pad = torch.zeros((bsz, k_max, 18), device=counts.device, dtype=c_meta.dtype)
            valid = torch.zeros((bsz, k_max), device=counts.device, dtype=torch.bool)

            sem_pad[batch_idx, pos_in_ex] = s_sem
            syn_pad[batch_idx, pos_in_ex] = s_syn
            meta_pad[batch_idx, pos_in_ex] = c_meta
            valid[batch_idx, pos_in_ex] = True

            vf = valid.float()
            cnt_f = counts.float().unsqueeze(1).clamp(min=1.0)
            sem_zero = torch.where(valid, sem_pad, torch.zeros_like(sem_pad))
            syn_zero = torch.where(valid, syn_pad, torch.zeros_like(syn_pad))

            mean_sem = sem_zero.sum(dim=1, keepdim=True) / cnt_f
            mean_syn = syn_zero.sum(dim=1, keepdim=True) / cnt_f
            max_sem = sem_pad.max(dim=1, keepdim=True).values
            max_syn = syn_pad.max(dim=1, keepdim=True).values

            dot_feats = torch.stack(
                [
                    sem_zero,
                    syn_zero,
                    (sem_zero - mean_sem) * vf,
                    (syn_zero - mean_syn) * vf,
                    (sem_zero - max_sem) * vf,
                    (syn_zero - max_syn) * vf,
                ],
                dim=-1,
            )  # [B, K_max, 6]

            feat = torch.cat([dot_feats, meta_pad], dim=-1)  # [B, K_max, 24]
            skip = torch.einsum("bkf,f->bk", feat, self.f_skip)
            mlp_out = self.f_fc2(F.relu(self.f_fc1(feat))).squeeze(-1)
            logits = skip + mlp_out
            logits = logits.masked_fill(~valid, -1e9)
            return logits, valid

    def make_batch(ds: dict, indices: np.ndarray, is_train: bool):
        # Fast contiguous gather in numpy before single H2D transfer
        q_lens_2d = ds["q_bag_lens"][indices]  # [B, 6]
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

        # Light feature-bucket dropout during training to improve OOV generalization
        if is_train and len(q_ids_np) > 0:
            drop_mask = np.random.random(len(q_ids_np)) < 0.08
            if drop_mask.any():
                # Map dropped IDs to bucket 0 (near-zero norm due to weight decay)
                q_ids_np = q_ids_np.copy()
                q_ids_np[drop_mask] = 0

        return (
            torch.from_numpy(q_ids_np).to(device, non_blocking=True),
            torch.from_numpy(q_off_np).to(device, non_blocking=True),
            torch.from_numpy(c_ids_np).to(device, non_blocking=True),
            torch.from_numpy(c_off_np).to(device, non_blocking=True),
            torch.from_numpy(c_meta_np).to(device, non_blocking=True),
            torch.from_numpy(counts_np).to(device, non_blocking=True),
            torch.from_numpy(targets_np).to(device, non_blocking=True),
        )

    @torch.no_grad()
    def eval_ds(model: nn.Module, ds: dict) -> tuple[float, float, float]:
        model.eval()
        top1 = 0
        top3 = 0
        loss_sum = 0.0
        n = ds["num_ex"]
        all_idx = np.arange(n)
        for i in range(0, n, batch_size):
            idx = all_idx[i : i + batch_size]
            q_ids, q_off, c_ids, c_off, c_meta, counts, targets = make_batch(ds, idx, False)
            logits, _ = model(q_ids, q_off, c_ids, c_off, c_meta, counts)
            loss_sum += float(F.cross_entropy(logits, targets, reduction="sum").item())
            preds = logits.argmax(dim=1)
            top1 += int((preds == targets).sum().item())
            k3 = min(3, logits.shape[1])
            top3_idx = logits.topk(k3, dim=1).indices
            top3 += int((top3_idx == targets.unsqueeze(1)).any(dim=1).sum().item())
        return 100.0 * top1 / n, 100.0 * top3 / n, loss_sum / n

    model = ResidualSkkReranker().to(device)
    v1, v3, vl = eval_ds(model, va)
    print(f"Init (stat skip) | val loss={vl:.4f} Top1={v1:.2f}% Top3={v3:.2f}%")

    opt = torch.optim.AdamW(
        [
            {"params": [model.ctx_emb.weight, model.cand_emb.weight], "lr": lr, "weight_decay": weight_decay},
            {"params": [p for n, p in model.named_parameters() if "emb" not in n], "lr": lr * 0.7, "weight_decay": 1e-3},
        ]
    )
    total_steps = epochs * ((tr["num_ex"] + batch_size - 1) // batch_size)
    warmup = max(100, total_steps // 15)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    best_val = -1.0
    best_state = None
    tr_n = tr["num_ex"]

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        perm = np.random.permutation(tr_n)
        tr_loss = 0.0
        tr_top1 = 0
        for i in range(0, tr_n, batch_size):
            idx = perm[i : i + batch_size]
            q_ids, q_off, c_ids, c_off, c_meta, counts, targets = make_batch(tr, idx, True)
            opt.zero_grad(set_to_none=True)
            logits, valid = model(q_ids, q_off, c_ids, c_off, c_meta, counts)
            log_probs = F.log_softmax(logits, dim=1)
            nll = -log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
            if label_smoothing > 0.0:
                # Apply smoothing strictly over VALID candidates only (never over -1e9 padding!)
                vf = valid.float()
                smooth_loss = -(log_probs.masked_fill(~valid, 0.0).sum(dim=1) / vf.sum(dim=1).clamp(min=1.0))
                loss = ((1.0 - label_smoothing) * nll + label_smoothing * smooth_loss).mean()
            else:
                loss = nll.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

            tr_loss += float(loss.item()) * len(idx)
            tr_top1 += int((logits.argmax(dim=1) == targets).sum().item())

        v1, v3, vl = eval_ds(model, va)
        print(
            f"Epoch {ep:02d}/{epochs} ({time.time()-ep_t0:.1f}s) | "
            f"train loss={tr_loss/tr_n:.4f} Top1={100.0*tr_top1/tr_n:.2f}% | "
            f"val loss={vl:.4f} Top1={v1:.2f}% Top3={v3:.2f}%"
        )
        if v1 > best_val:
            best_val = v1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"Best val Top1={best_val:.2f}%")

    # Quantize & serialize SZSK0003
    def q_rows(w: np.ndarray):
        max_abs = np.max(np.abs(w), axis=1)
        scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
        q = np.clip(np.round(w / scales[:, None]), -127, 127).astype(np.int8)
        return q, scales

    ctx_q, ctx_s = q_rows(model.ctx_emb.weight.detach().cpu().numpy().astype(np.float32))
    cand_q, cand_s = q_rows(model.cand_emb.weight.detach().cpu().numpy().astype(np.float32))

    chunks = [
        b"SZSK0003",
        struct.pack("<7I", model.ctx_buckets, model.cand_buckets, d_ctx, d_q_hidden, d_sem, d_syn, d_fuse_hidden),
        ctx_q.tobytes(),
        ctx_s.tobytes(),
        cand_q.tobytes(),
        cand_s.tobytes(),
    ]
    # Match exact Rust load order: q_w1, q_b1, q_w2, q_b2, f_skip, f_w1, f_b1, f_w2, f_b2
    for tensor in [
        model.q_fc1.weight,
        model.q_fc1.bias,
        model.q_fc2.weight,
        model.q_fc2.bias,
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
    print(f"Saved SZSK0003 to /data/{out_name} ({len(blob)/(1024*1024):.2f} MB)")
    return blob


@app.local_entrypoint()
def main(
    train_name: str = "train_v3.sztr",
    val_name: str = "val_v3.sztr",
    out: str = "artifacts/skk_reranker_v3.szsk",
    epochs: int = 8,
    batch_size: int = 1024,
    lr: float = 2.5e-3,
    d_ctx: int = 96,
    d_q_hidden: int = 256,
    d_sem: int = 96,
    d_syn: int = 48,
    d_fuse_hidden: int = 48,
) -> None:
    blob = train_remote.remote(
        train_name=train_name,
        val_name=val_name,
        out_name=Path(out).name,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        d_ctx=d_ctx,
        d_q_hidden=d_q_hidden,
        d_sem=d_sem,
        d_syn=d_syn,
        d_fuse_hidden=d_fuse_hidden,
    )
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)
    print(f"Downloaded SZSK0003 to {out_path} ({len(blob)/(1024*1024):.2f} MB)")
