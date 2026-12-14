#!/usr/bin/env python3
"""Modal A100-40GB Trainer for `SZSK0009` (v10): Unified Bilingual Japanese-English + FiLM-Gated 8-Slot + Ruri-v3 + 3B LLM Distillation.

Jointly trains on:
  - `/data/train_v9.sztr.gz` (2.5M+ Japanese SKK examples + 250k 3B LLM teacher soft targets; bilingual meta slots = 0.0 -> 100% zero distribution shift!)
  - `/data/train_bilingual_v10.sztr.gz` (10,000+ JP/EN collision + tech + English-context examples packed with `SZTR0007`, upsampled 14x)

Exports `SZSK0009` (`FUSION_IN_DIM = 52`, INT8 embeddings) -> `artifacts/skk_reranker_v10.szsk`.
"""

from __future__ import annotations

import gzip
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
)

NUM_CTX_SLOTS = 8
NUM_Q_BAGS = 9
META_DIM_V9 = 34
META_DIM_V10 = 40
FUSION_IN_DIM = 52


def _load_sztr(path: Path) -> dict:
    import numpy as np

    buf = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
    magic = buf[:8]
    if magic == b"SZTR0006":
        file_meta_dim = META_DIM_V9
    elif magic == b"SZTR0007":
        file_meta_dim = META_DIM_V10
    else:
        raise ValueError(f"Invalid SZTR magic: {magic!r}")

    num_ex, ctx_b, cand_b, total_q, total_c, total_cid = struct.unpack_from("<3I3Q", buf, 8)
    off = 8 + 12 + 24

    q_bag_lens = (
        np.frombuffer(buf, dtype=np.uint16, count=num_ex * NUM_Q_BAGS, offset=off)
        .reshape(num_ex, NUM_Q_BAGS)
        .copy()
    )
    off += num_ex * NUM_Q_BAGS * 2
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
    raw_meta = (
        np.frombuffer(buf, dtype=np.float32, count=total_c * file_meta_dim, offset=off)
        .reshape(total_c, file_meta_dim)
    )
    if file_meta_dim == META_DIM_V10:
        c_meta = raw_meta.copy()
    else:
        c_meta = np.zeros((total_c, META_DIM_V10), dtype=np.float32)
        c_meta[:, :file_meta_dim] = raw_meta
    del buf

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

    class SuzuriV10Student(nn.Module):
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

            self.ctx_emb = nn.EmbeddingBag(self.ctx_buckets, d_ctx, mode="sum", sparse=False)
            self.ctx_sal_raw = nn.Parameter(torch.full((self.ctx_buckets,), 0.5413))
            self.cand_emb = nn.EmbeddingBag(self.cand_buckets, d_cand, mode="mean", sparse=False)
            nn.init.normal_(self.ctx_emb.weight, std=0.022)
            nn.init.normal_(self.cand_emb.weight, std=0.022)

            self.near_slot_w = nn.Parameter(torch.tensor([0.45, 0.30, 0.15, 0.10]))
            self.far_slot_w = nn.Parameter(torch.tensor([0.35, 0.30, 0.20, 0.15]))

            self.q_fc1 = nn.Linear(3 * d_ctx, d_q_hidden)
            self.q_fc2 = nn.Linear(d_q_hidden, d_cand)
            self.q_drop = nn.Dropout(0.20)

            self.slot_proj = nn.Linear(d_ctx, d_sem)
            self.film_proj = nn.Linear(d_ctx, d_sem)
            nn.init.normal_(self.film_proj.weight, std=0.02)
            nn.init.zeros_(self.film_proj.bias)

            self.f_skip = nn.Parameter(torch.zeros(FUSION_IN_DIM))
            with torch.no_grad():
                self.f_skip[0] = 0.45
                self.f_skip[1] = 0.45
                self.f_skip[6] = 0.40
                self.f_skip[9] = 0.30
                self.f_skip[12] = 0.65
                self.f_skip[13] = 1.80
                self.f_skip[15] = 0.25
                self.f_skip[16] = 1.30
                self.f_skip[18] = 1.50
                self.f_skip[20] = 1.80
                self.f_skip[22] = 1.60
                self.f_skip[24] = 1.00
                self.f_skip[30] = -0.50
                self.f_skip[31] = -1.20
                self.f_skip[38] = 0.35
                self.f_skip[39] = 0.15
                self.f_skip[40] = 0.90
                self.f_skip[41] = 0.40
                self.f_skip[42] = 0.70
                self.f_skip[43] = 0.30
                self.f_skip[44] = 0.50
                self.f_skip[45] = 0.25
                # Bilingual feature priors (indices 46..52)
                self.f_skip[46] = 0.10  # is_english_cand
                self.f_skip[47] = 1.50  # en_freq_prior
                self.f_skip[48] = 1.00  # left_has_ascii
                self.f_skip[49] = 0.40  # left_has_katakana
                self.f_skip[50] = 0.40  # is_canonical_or_mixed
                self.f_skip[51] = 3.00  # is_romaji_broken

            self.f_fc1 = nn.Linear(FUSION_IN_DIM, d_fuse_hidden)
            self.f_fc2 = nn.Linear(d_fuse_hidden, 1)
            nn.init.normal_(self.f_fc2.weight, std=0.02)
            nn.init.zeros_(self.f_fc2.bias)

        def forward(
            self,
            q_ids: torch.Tensor,
            q_offsets: torch.Tensor,
            q_lens: torch.Tensor,
            c_ids: torch.Tensor,
            c_offsets: torch.Tensor,
            c_meta: torch.Tensor,
            counts: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            bsz = counts.shape[0]
            sal_w = F.softplus(self.ctx_sal_raw[q_ids])
            weighted_sum = self.ctx_emb(q_ids, q_offsets, per_sample_weights=sal_w)
            bag_idx = torch.repeat_interleave(
                torch.arange(bsz * NUM_Q_BAGS, device=q_ids.device), q_lens.reshape(-1)
            )
            w_denom = torch.zeros(bsz * NUM_Q_BAGS, device=q_ids.device, dtype=sal_w.dtype)
            w_denom.index_add_(0, bag_idx, sal_w)
            q_bags = (weighted_sum / (w_denom.unsqueeze(-1) + 1e-6)).view(bsz, NUM_Q_BAGS, self.d_ctx)

            slot_vecs = q_bags[:, :NUM_CTX_SLOTS, :]
            rd_vec = q_bags[:, NUM_CTX_SLOTS, :]
            slot_nonempty = q_lens[:, :NUM_CTX_SLOTS] > 0

            slot_zeroed = slot_vecs * slot_nonempty.float().unsqueeze(-1)
            near_mix = torch.einsum("bmd,m->bd", slot_zeroed[:, :4, :], self.near_slot_w)
            far_mix = torch.einsum("bmd,m->bd", slot_zeroed[:, 4:, :], self.far_slot_w)
            q_in = torch.cat([near_mix, far_mix, rd_vec], dim=-1)

            q_hid = F.relu(self.q_fc1(self.q_drop(q_in)))
            q_vec = self.q_fc2(self.q_drop(q_hid))

            film_gate = 1.0 + torch.tanh(self.film_proj(rd_vec))
            slot_keys = self.slot_proj(self.q_drop(slot_vecs)) * film_gate.unsqueeze(1)

            c_vecs = self.cand_emb(c_ids, c_offsets)
            batch_idx = torch.repeat_interleave(torch.arange(bsz, device=counts.device), counts)
            q_exp = q_vec[batch_idx]

            inv_sqrt_sem = 1.0 / math.sqrt(self.d_sem)
            inv_sqrt_syn = 1.0 / math.sqrt(self.d_syn)
            c_sem = c_vecs[:, : self.d_sem]
            c_syn = c_vecs[:, self.d_sem :]

            s_sem = (c_sem * q_exp[:, : self.d_sem]).sum(dim=-1) * inv_sqrt_sem
            s_syn = (c_syn * q_exp[:, self.d_sem :]).sum(dim=-1) * inv_sqrt_syn

            k_max = int(counts.max().item())
            starts = torch.cumsum(counts, dim=0) - counts
            pos_in_ex = torch.arange(c_vecs.shape[0], device=counts.device) - torch.repeat_interleave(
                starts, counts
            )

            c_sem_pad = torch.zeros((bsz, k_max, self.d_sem), device=counts.device, dtype=c_sem.dtype)
            sem_pad = torch.full((bsz, k_max), -1e4, device=counts.device, dtype=s_sem.dtype)
            syn_pad = torch.full((bsz, k_max), -1e4, device=counts.device, dtype=s_syn.dtype)
            meta_pad = torch.zeros((bsz, k_max, META_DIM_V10), device=counts.device, dtype=c_meta.dtype)
            valid = torch.zeros((bsz, k_max), device=counts.device, dtype=torch.bool)

            c_sem_pad[batch_idx, pos_in_ex] = c_sem
            sem_pad[batch_idx, pos_in_ex] = s_sem
            syn_pad[batch_idx, pos_in_ex] = s_syn
            meta_pad[batch_idx, pos_in_ex] = c_meta
            valid[batch_idx, pos_in_ex] = True

            slot_sims = torch.bmm(c_sem_pad, slot_keys.transpose(1, 2)) * inv_sqrt_sem
            slot_mask = slot_nonempty.unsqueeze(1)
            has_any_slot = slot_nonempty.any(dim=1, keepdim=True)
            active_cnt = slot_nonempty.float().sum(dim=1, keepdim=True).clamp(min=1.0)

            slot_sims_masked = slot_sims.masked_fill(~slot_mask, -1e4)
            s_max_slot = torch.where(has_any_slot, slot_sims_masked.max(dim=-1).values, torch.zeros_like(sem_pad))
            s_lse_slot = torch.where(
                has_any_slot,
                torch.logsumexp(slot_sims_masked, dim=-1) - torch.log(active_cnt),
                torch.zeros_like(sem_pad),
            )
            near_mask = slot_nonempty[:, :2].unsqueeze(1)
            has_near = slot_nonempty[:, :2].any(dim=1, keepdim=True)
            near_sims = slot_sims[:, :, :2].masked_fill(~near_mask, -1e4)
            s_near_slot = torch.where(has_near, near_sims.max(dim=-1).values, torch.zeros_like(sem_pad))

            vf = valid.float()
            cnt_f = counts.float().unsqueeze(1).clamp(min=1.0)

            sem_z = torch.where(valid, sem_pad, torch.zeros_like(sem_pad))
            syn_z = torch.where(valid, syn_pad, torch.zeros_like(syn_pad))
            mslot_z = torch.where(valid, s_max_slot, torch.zeros_like(s_max_slot))
            lse_z = torch.where(valid, s_lse_slot, torch.zeros_like(s_lse_slot))
            near_z = torch.where(valid, s_near_slot, torch.zeros_like(s_near_slot))

            mean_sem = sem_z.sum(dim=1, keepdim=True) / cnt_f
            mean_syn = syn_z.sum(dim=1, keepdim=True) / cnt_f
            max_sem = sem_pad.max(dim=1, keepdim=True).values
            max_syn = syn_pad.max(dim=1, keepdim=True).values

            mean_mslot = mslot_z.sum(dim=1, keepdim=True) / cnt_f
            max_mslot = s_max_slot.masked_fill(~valid, -1e4).max(dim=1, keepdim=True).values
            max_lse = s_lse_slot.masked_fill(~valid, -1e4).max(dim=1, keepdim=True).values
            max_near = s_near_slot.masked_fill(~valid, -1e4).max(dim=1, keepdim=True).values

            neural_feats = torch.stack(
                [
                    sem_z,
                    syn_z,
                    (sem_z - mean_sem) * vf,
                    (syn_z - mean_syn) * vf,
                    (sem_z - max_sem) * vf,
                    (syn_z - max_syn) * vf,
                    mslot_z,
                    (mslot_z - mean_mslot) * vf,
                    (mslot_z - max_mslot) * vf,
                    lse_z,
                    (lse_z - max_lse) * vf,
                    (near_z - max_near) * vf,
                ],
                dim=-1,
            )

            feat = torch.cat([neural_feats, meta_pad], dim=-1)  # [B, K_max, 52]
            skip = torch.einsum("bkf,f->bk", feat, self.f_skip)
            mlp_out = self.f_fc2(F.relu(self.f_fc1(feat))).squeeze(-1)
            logits = (skip + mlp_out).masked_fill(~valid, -1e9)
            return logits, valid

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

    model = SuzuriV10Student().to(device)
    ema_model = SuzuriV10Student().to(device)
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
