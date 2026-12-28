"""Shared PyTorch architecture and packed data reader for the v11 reranker."""

from __future__ import annotations

import gzip
import math
import struct
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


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


class SuzuriV11Student(nn.Module):
    def __init__(self, ctx_buckets, cand_buckets, d_ctx, d_q_hidden, d_sem, d_syn, d_fuse_hidden) -> None:
        super().__init__()
        self.ctx_buckets = ctx_buckets
        self.cand_buckets = cand_buckets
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
