#!/usr/bin/env python3
"""Modal GPU trainer & SZSK0004 INT8 exporter for suzuri-skk:
Saliency-Weighted 8-Slot Cross-Match Residual Reranker + EMA.
"""

from __future__ import annotations

import math
import struct
import time
from pathlib import Path

import modal

app = modal.App("suzuri-skk-train-v4")
vol = modal.Volume.from_name("suzuri-skk-vol", create_if_missing=True)

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch==2.6.0",
    "numpy>=2.0.0",
)

NUM_CTX_SLOTS = 8
NUM_Q_BAGS = 9
META_DIM = 20
FUSION_IN_DIM = 32


def _load_sztr2(path: Path) -> dict:
    import gzip
    import numpy as np

    buf = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
    if buf[:8] != b"SZTR0002":
        raise ValueError(f"Invalid SZTR0002 magic: {buf[:8]!r}")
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
    c_meta = (
        np.frombuffer(buf, dtype=np.float32, count=total_c * META_DIM, offset=off)
        .reshape(total_c, META_DIM)
        .copy()
    )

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
    gpu="A10G",
    memory=24576,
    volumes={"/data": vol},
    timeout=2400,
)
def train_remote(
    train_name: str = "train_v4.sztr.gz",
    val_name: str = "val_v4.sztr.gz",
    out_name: str = "skk_reranker_v4.szsk",
    epochs: int = 5,
    batch_size: int = 1024,
    lr: float = 2.0e-3,
    weight_decay: float = 2.0e-2,
    d_ctx: int = 96,
    d_q_hidden: int = 256,
    d_sem: int = 96,
    d_syn: int = 48,
    d_fuse_hidden: int = 64,
    label_smoothing: float = 0.015,
    ema_decay: float = 0.999,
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
    tr = _load_sztr2(Path("/data") / train_name)
    va = _load_sztr2(Path("/data") / val_name)
    print(
        f"Loaded train={tr['num_ex']:,} val={va['num_ex']:,} "
        f"(ctx_b={tr['ctx_buckets']}, cand_b={tr['cand_buckets']}) in {time.time() - t0:.1f}s"
    )

    class SaliencyCrossMatchReranker(nn.Module):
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
            # Raw saliency logits: softplus(0.5413) ≈ 1.0 at init
            self.ctx_sal_raw = nn.Parameter(torch.full((self.ctx_buckets,), 0.5413))
            self.cand_emb = nn.EmbeddingBag(self.cand_buckets, d_cand, mode="mean", sparse=False)
            nn.init.normal_(self.ctx_emb.weight, std=0.025)
            nn.init.normal_(self.cand_emb.weight, std=0.025)

            self.q_fc1 = nn.Linear(NUM_Q_BAGS * d_ctx, d_q_hidden)
            self.q_fc2 = nn.Linear(d_q_hidden, d_cand)
            self.q_drop = nn.Dropout(0.20)

            self.slot_proj = nn.Linear(d_ctx, d_sem)

            self.f_skip = nn.Parameter(torch.zeros(FUSION_IN_DIM))
            with torch.no_grad():
                self.f_skip[0] = 0.45   # s_sem
                self.f_skip[1] = 0.45   # s_syn
                self.f_skip[6] = 0.40   # s_max_slot
                self.f_skip[9] = 0.30   # s_lse_slot
                self.f_skip[12] = 0.65  # dict_prior
                self.f_skip[13] = 1.80  # surf_freq
                self.f_skip[15] = 0.25  # stem_freq
                self.f_skip[16] = 1.30  # left_bi
                self.f_skip[18] = 1.50  # joined_uni
                self.f_skip[24] = -0.50 # is_kana_fallback
                self.f_skip[25] = -1.20 # is_symbol

            self.f_fc1 = nn.Linear(FUSION_IN_DIM, d_fuse_hidden)
            self.f_fc2 = nn.Linear(d_fuse_hidden, 1)
            nn.init.normal_(self.f_fc2.weight, std=0.02)
            nn.init.zeros_(self.f_fc2.bias)

        def forward(
            self,
            q_ids: torch.Tensor,
            q_offsets: torch.Tensor,
            q_lens: torch.Tensor,  # [B, 9]
            c_ids: torch.Tensor,
            c_offsets: torch.Tensor,
            c_meta: torch.Tensor,  # [N_c, 20]
            counts: torch.Tensor,  # [B]
        ) -> tuple[torch.Tensor, torch.Tensor]:
            bsz = counts.shape[0]
            # 1. Saliency-Weighted Pooling across all B*9 bags
            sal_w = F.softplus(self.ctx_sal_raw[q_ids])  # [total_q]
            weighted_sum = self.ctx_emb(q_ids, q_offsets, per_sample_weights=sal_w)  # [B*9, d_ctx]
            # Per-bag denominator sum(sal_w)
            bag_idx = torch.repeat_interleave(
                torch.arange(bsz * NUM_Q_BAGS, device=q_ids.device), q_lens.reshape(-1)
            )
            w_denom = torch.zeros(bsz * NUM_Q_BAGS, device=q_ids.device, dtype=sal_w.dtype)
            w_denom.index_add_(0, bag_idx, sal_w)
            q_bags = (weighted_sum / (w_denom.unsqueeze(-1) + 1e-6)).view(bsz, NUM_Q_BAGS, self.d_ctx)

            # 2. Global Query MLP
            q_flat = q_bags.reshape(bsz, NUM_Q_BAGS * self.d_ctx)
            q_hid = F.relu(self.q_fc1(self.q_drop(q_flat)))
            q_vec = self.q_fc2(self.q_drop(q_hid))  # [B, d_sem + d_syn]

            # 3. 8-Slot Keys [B, 8, d_sem]
            slot_vecs = q_bags[:, :NUM_CTX_SLOTS, :]  # [B, 8, d_ctx]
            slot_nonempty = q_lens[:, :NUM_CTX_SLOTS] > 0  # [B, 8]
            slot_keys = self.slot_proj(self.q_drop(slot_vecs))  # [B, 8, d_sem]

            # 4. Candidate embeddings [N_c, d_sem + d_syn]
            c_vecs = self.cand_emb(c_ids, c_offsets)
            batch_idx = torch.repeat_interleave(torch.arange(bsz, device=counts.device), counts)
            q_exp = q_vec[batch_idx]

            inv_sqrt_sem = 1.0 / math.sqrt(self.d_sem)
            inv_sqrt_syn = 1.0 / math.sqrt(self.d_syn)
            c_sem = c_vecs[:, : self.d_sem]
            c_syn = c_vecs[:, self.d_sem :]

            s_sem = (c_sem * q_exp[:, : self.d_sem]).sum(dim=-1) * inv_sqrt_sem
            s_syn = (c_syn * q_exp[:, self.d_sem :]).sum(dim=-1) * inv_sqrt_syn

            # Pad [N_c] -> [B, K_max]
            k_max = int(counts.max().item())
            starts = torch.cumsum(counts, dim=0) - counts
            pos_in_ex = torch.arange(c_vecs.shape[0], device=counts.device) - torch.repeat_interleave(
                starts, counts
            )

            c_sem_pad = torch.zeros((bsz, k_max, self.d_sem), device=counts.device, dtype=c_sem.dtype)
            sem_pad = torch.full((bsz, k_max), -1e4, device=counts.device, dtype=s_sem.dtype)
            syn_pad = torch.full((bsz, k_max), -1e4, device=counts.device, dtype=s_syn.dtype)
            meta_pad = torch.zeros((bsz, k_max, META_DIM), device=counts.device, dtype=c_meta.dtype)
            valid = torch.zeros((bsz, k_max), device=counts.device, dtype=torch.bool)

            c_sem_pad[batch_idx, pos_in_ex] = c_sem
            sem_pad[batch_idx, pos_in_ex] = s_sem
            syn_pad[batch_idx, pos_in_ex] = s_syn
            meta_pad[batch_idx, pos_in_ex] = c_meta
            valid[batch_idx, pos_in_ex] = True

            # 5. 8-Slot Direct Cross-Match: [B, K_max, d_sem] x [B, 8, d_sem] -> [B, K_max, 8]
            slot_sims = torch.bmm(c_sem_pad, slot_keys.transpose(1, 2)) * inv_sqrt_sem
            slot_mask = slot_nonempty.unsqueeze(1)  # [B, 1, 8]
            has_any_slot = slot_nonempty.any(dim=1, keepdim=True)  # [B, 1]
            active_cnt = slot_nonempty.float().sum(dim=1, keepdim=True).clamp(min=1.0)  # [B, 1]

            slot_sims_masked = slot_sims.masked_fill(~slot_mask, -1e4)
            s_max_slot = torch.where(has_any_slot, slot_sims_masked.max(dim=-1).values, torch.zeros_like(sem_pad))
            s_lse_slot = torch.where(
                has_any_slot,
                torch.logsumexp(slot_sims_masked, dim=-1) - torch.log(active_cnt),
                torch.zeros_like(sem_pad),
            )
            near_mask = slot_nonempty[:, :2].unsqueeze(1)  # [B, 1, 2]
            has_near = slot_nonempty[:, :2].any(dim=1, keepdim=True)
            near_sims = slot_sims[:, :, :2].masked_fill(~near_mask, -1e4)
            s_near_slot = torch.where(has_near, near_sims.max(dim=-1).values, torch.zeros_like(sem_pad))

            # 6. Sibling Contrast across valid candidates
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
            )  # [B, K_max, 12]

            feat = torch.cat([neural_feats, meta_pad], dim=-1)  # [B, K_max, 32]
            skip = torch.einsum("bkf,f->bk", feat, self.f_skip)
            mlp_out = self.f_fc2(F.relu(self.f_fc1(feat))).squeeze(-1)
            logits = (skip + mlp_out).masked_fill(~valid, -1e9)
            return logits, valid

    def make_batch(ds: dict, indices: np.ndarray, is_train: bool):
        q_lens_2d = ds["q_bag_lens"][indices].astype(np.int64)  # [B, 9]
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
            drop_mask = np.random.random(len(q_ids_np)) < 0.08
            if drop_mask.any():
                q_ids_np = q_ids_np.copy()
                q_ids_np[drop_mask] = 0

        return (
            torch.from_numpy(q_ids_np).to(device, non_blocking=True),
            torch.from_numpy(q_off_np).to(device, non_blocking=True),
            torch.from_numpy(q_lens_2d).to(device, non_blocking=True),
            torch.from_numpy(c_ids_np).to(device, non_blocking=True),
            torch.from_numpy(c_off_np).to(device, non_blocking=True),
            torch.from_numpy(c_meta_np).to(device, non_blocking=True),
            torch.from_numpy(counts_np).to(device, non_blocking=True),
            torch.from_numpy(targets_np).to(device, non_blocking=True),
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
            q_ids, q_off, q_lens, c_ids, c_off, c_meta, counts, targets = make_batch(ds, idx, False)
            logits, _ = m(q_ids, q_off, q_lens, c_ids, c_off, c_meta, counts)
            loss_sum += float(F.cross_entropy(logits, targets, reduction="sum").item())
            preds = logits.argmax(dim=1)
            top1 += int((preds == targets).sum().item())
            k3 = min(3, logits.shape[1])
            top3_idx = logits.topk(k3, dim=1).indices
            top3 += int((top3_idx == targets.unsqueeze(1)).any(dim=1).sum().item())
        return 100.0 * top1 / n, 100.0 * top3 / n, loss_sum / n

    model = SaliencyCrossMatchReranker().to(device)
    ema_model = SaliencyCrossMatchReranker().to(device)
    ema_model.load_state_dict(model.state_dict())

    v1, v3, vl = eval_ds(model, va)
    print(f"Init (stat skip) | val loss={vl:.4f} Top1={v1:.2f}% Top3={v3:.2f}%")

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
    tr_n = tr["num_ex"]
    total_steps = epochs * ((tr_n + batch_size - 1) // batch_size)
    warmup = max(200, total_steps // 12)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    best_val = -1.0
    best_state = None
    global_step = 0

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        perm = np.random.permutation(tr_n)
        tr_loss = 0.0
        tr_top1 = 0
        for i in range(0, tr_n, batch_size):
            idx = perm[i : i + batch_size]
            q_ids, q_off, q_lens, c_ids, c_off, c_meta, counts, targets = make_batch(tr, idx, True)
            opt.zero_grad(set_to_none=True)
            logits, valid = model(q_ids, q_off, q_lens, c_ids, c_off, c_meta, counts)
            log_probs = F.log_softmax(logits, dim=1)
            nll = -log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
            if label_smoothing > 0.0:
                vf = valid.float()
                smooth_loss = -(log_probs.masked_fill(~valid, 0.0).sum(dim=1) / vf.sum(dim=1).clamp(min=1.0))
                loss = ((1.0 - label_smoothing) * nll + label_smoothing * smooth_loss).mean()
            else:
                loss = nll.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            global_step += 1

            # Update EMA
            d = min(ema_decay, (1 + global_step) / (10 + global_step))
            with torch.no_grad():
                for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                    p_ema.mul_(d).add_(p, alpha=1.0 - d)

            tr_loss += float(loss.item()) * len(idx)
            tr_top1 += int((logits.argmax(dim=1) == targets).sum().item())

        v1, v3, vl = eval_ds(model, va)
        e1, e3, el = eval_ds(ema_model, va)
        print(
            f"Epoch {ep:02d}/{epochs} ({time.time()-ep_t0:.1f}s) | "
            f"tr loss={tr_loss/tr_n:.4f} Top1={100.0*tr_top1/tr_n:.2f}% | "
            f"val loss={vl:.4f} Top1={v1:.2f}% Top3={v3:.2f}% | "
            f"EMA loss={el:.4f} Top1={e1:.2f}% Top3={e3:.2f}%"
        )
        if v1 > best_val:
            best_val = v1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if e1 > best_val:
            best_val = e1
            best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"Best val Top1={best_val:.2f}%")

    # Quantize & serialize SZSK0004
    def q_rows(w: np.ndarray):
        max_abs = np.max(np.abs(w), axis=1)
        scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
        q = np.clip(np.round(w / scales[:, None]), -127, 127).astype(np.int8)
        return q, scales

    ctx_q, ctx_s = q_rows(model.ctx_emb.weight.detach().cpu().numpy().astype(np.float32))
    ctx_sal = F.softplus(model.ctx_sal_raw.detach().cpu()).numpy().astype(np.float32)
    cand_q, cand_s = q_rows(model.cand_emb.weight.detach().cpu().numpy().astype(np.float32))

    chunks = [
        b"SZSK0004",
        struct.pack("<7I", model.ctx_buckets, model.cand_buckets, d_ctx, d_q_hidden, d_sem, d_syn, d_fuse_hidden),
        ctx_q.tobytes(),
        ctx_s.tobytes(),
        ctx_sal.tobytes(),
        cand_q.tobytes(),
        cand_s.tobytes(),
    ]
    for tensor in [
        model.q_fc1.weight,
        model.q_fc1.bias,
        model.q_fc2.weight,
        model.q_fc2.bias,
        model.slot_proj.weight,
        model.slot_proj.bias,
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
    print(f"Saved SZSK0004 to /data/{out_name} ({len(blob)/(1024*1024):.2f} MB)")
    return blob


@app.local_entrypoint()
def main(
    train_name: str = "train_v4.sztr.gz",
    val_name: str = "val_v4.sztr.gz",
    out: str = "artifacts/skk_reranker_v4.szsk",
    epochs: int = 5,
    batch_size: int = 1024,
    lr: float = 2.0e-3,
    d_ctx: int = 96,
    d_q_hidden: int = 256,
    d_sem: int = 96,
    d_syn: int = 48,
    d_fuse_hidden: int = 64,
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
    print(f"Downloaded SZSK0004 to {out_path} ({len(blob)/(1024*1024):.2f} MB)")
