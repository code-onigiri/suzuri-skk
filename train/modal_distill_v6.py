#!/usr/bin/env python3
"""Modal GPU Japanese LLM Teacher Distillation & SZSK0006 Student Trainer.

Stage 1 (`distill_teacher`):
  Modal A100 上でオープン日本語 1.2B LM (`sbintuitions/sarashina2.2-1b`, fallback `Qwen/Qwen2.5-1.5B`) を用い、
  ハード負例 20万件の全候補に対する正確な教師対数確率 `log P_LLM(cand_j | left)` を算出・保存する。
  - 1トークン候補はプレフィックス一括フォワードの最終ロジットから O(1) 取得
  - 複数トークン候補のみ密バッチフォワードで厳密集計（高速・KVキャッシュ互換バグゼロ）

Stage 2 (`train_student`):
  Modal A10G 上で `SZSK0006` (`d_ctx=64, d_sem=64, d_syn=32`, FiLM-Gated 8-Slot Cross-Match, <= 0.2ms) を
  - 260万件ハードマイニング実コーパス（マスク付き CE + Top-3 ペアワイズマージン損失）
  - 20万件 LLM 教師ソフト分布（KL 蒸留損失 T=1.5）
  で同時学習し、EMA 重みを INT8 `SZSK0006` バイナリとしてエクスポートする。
"""

from __future__ import annotations

import gzip
import json
import math
import struct
import time
from pathlib import Path

import modal

app = modal.App("suzuri-skk-v6")
vol = modal.Volume.from_name("suzuri-skk-vol", create_if_missing=True)

teacher_image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch==2.6.0",
    "transformers>=4.48.0",
    "sentencepiece>=0.2.0",
    "accelerate>=1.2.0",
    "numpy>=2.0.0",
)

student_image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch==2.6.0",
    "numpy>=2.0.0",
)

NUM_CTX_SLOTS = 8
NUM_Q_BAGS = 9
META_DIM = 26
FUSION_IN_DIM = 38


def _load_sztr4(path: Path) -> dict:
    import numpy as np

    buf = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
    if buf[:8] != b"SZTR0004":
        raise ValueError(f"Invalid SZTR0004 magic: {buf[:8]!r}")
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
    image=teacher_image,
    gpu="A100-40GB",
    memory=24576,
    volumes={"/data": vol},
    timeout=3600,
)
def distill_teacher_remote(
    prompts_name: str = "teacher_prompts_v6.jsonl.gz",
    out_name: str = "teacher_logits_v6.npz",
    model_id: str = "sbintuitions/sarashina2.2-1b",
    max_examples: int = 200_000,
    max_cands_score: int = 16,
) -> dict:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    print(f"Loading Japanese LLM Teacher: {model_id}")
    try:
        tok = AutoTokenizer.from_pretrained(model_id)
        lm = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        ).cuda()
    except Exception as e:
        print(f"Fallback from {model_id} ({e}) -> Qwen/Qwen2.5-1.5B")
        model_id = "Qwen/Qwen2.5-1.5B"
        tok = AutoTokenizer.from_pretrained(model_id)
        lm = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        ).cuda()

    lm.eval()
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0
    pad_id = int(tok.pad_token_id)
    print(f"Loaded {model_id} in {time.time()-t0:.1f}s (vocab={len(tok)})")

    p_path = Path("/data") / prompts_name
    raw = gzip.decompress(p_path.read_bytes()).decode("utf-8") if p_path.suffix == ".gz" else p_path.read_text("utf-8")
    rows = []
    for line in raw.splitlines():
        if not line:
            continue
        rows.append(json.loads(line))
        if len(rows) >= max_examples:
            break
    n = len(rows)
    print(f"Loaded {n:,} hard prompts for distillation ({time.time()-t0:.1f}s)")

    max_k = max(len(r["c"]) for r in rows)
    ex_indices = np.zeros(n, dtype=np.int32)
    teacher_scores = np.full((n, max_k), -50.0, dtype=np.float16)

    # Pre-tokenize in chunks to keep memory tight & GPU saturated
    chunk_sz = 256
    multi_batch_sz = 256
    t_top1 = 0
    t_top3 = 0

    with torch.inference_mode():
        for start in range(0, n, chunk_sz):
            sub = rows[start : start + chunk_sz]
            b_len = len(sub)

            pref_seqs: list[list[int]] = []
            single_jobs: list[tuple[int, int, int]] = []  # (local_b, cand_j, tok_id)
            multi_jobs: list[tuple[int, int, list[int], int]] = []  # (local_b, cand_j, full_ids, score_start)

            for lb, r in enumerate(sub):
                ex_indices[start + lb] = int(r["i"])
                left = r["l"]
                cands = r["c"]
                # Keep last 36 tokens of left context
                p_ids = tok.encode(left, add_special_tokens=True)[-36:]
                if not p_ids:
                    p_ids = [tok.bos_token_id or pad_id]
                pref_seqs.append(p_ids)

                # Tokenize short left tail + candidate to get exact continuation tokens
                tail_str = left[-12:]
                tail_ids = tok.encode(tail_str, add_special_tokens=False)
                tail_len = len(tail_ids)

                # Score up to max_cands_score candidates (always including gold target r["t"])
                tgt = int(r["t"])
                cand_idxs = list(range(min(len(cands), max_cands_score)))
                if tgt not in cand_idxs:
                    cand_idxs[-1] = tgt

                for cj in cand_idxs:
                    full_tail = tok.encode(tail_str + cands[cj], add_special_tokens=False)
                    # Find longest common prefix with tail_ids
                    lcp = 0
                    lim = min(tail_len, len(full_tail))
                    while lcp < lim and tail_ids[lcp] == full_tail[lcp]:
                        lcp += 1
                    cont = full_tail[lcp:]
                    if not cont:
                        continue
                    if lcp == tail_len and len(cont) == 1:
                        # 1-token clean continuation -> O(1) lookup from prefix forward!
                        single_jobs.append((lb, cj, cont[0]))
                    else:
                        # Multi-token or boundary-merged continuation
                        back = tail_len - lcp
                        base = p_ids[:-back] if (back > 0 and back < len(p_ids)) else p_ids
                        seq = (base + cont)[-42:]
                        score_start = max(1, len(seq) - len(cont))
                        multi_jobs.append((lb, cj, seq, score_start))

            # Pass A: Prefix batch forward (right-padded, read logits at len-1)
            max_pl = max(len(s) for s in pref_seqs)
            inp = torch.full((b_len, max_pl), pad_id, dtype=torch.long, device="cuda")
            attn = torch.zeros((b_len, max_pl), dtype=torch.long, device="cuda")
            last_pos = torch.zeros(b_len, dtype=torch.long, device="cuda")
            for lb, seq in enumerate(pref_seqs):
                L = len(seq)
                inp[lb, :L] = torch.tensor(seq, dtype=torch.long)
                attn[lb, :L] = 1
                last_pos[lb] = L - 1

            out = lm(input_ids=inp, attention_mask=attn, use_cache=False)
            last_logits = out.logits[torch.arange(b_len, device="cuda"), last_pos]  # [B, V]
            last_logp = F.log_softmax(last_logits.float(), dim=-1)

            local_scores = np.full((b_len, max_k), -50.0, dtype=np.float32)
            if single_jobs:
                sb = torch.tensor([x[0] for x in single_jobs], dtype=torch.long, device="cuda")
                st = torch.tensor([x[2] for x in single_jobs], dtype=torch.long, device="cuda")
                vals = last_logp[sb, st].cpu().numpy()
                for (lb, cj, _), v in zip(single_jobs, vals):
                    local_scores[lb, cj] = float(v)

            # Pass B: Multi-token candidates in tight padded batches
            if multi_jobs:
                multi_jobs.sort(key=lambda x: len(x[2]))
                for m_start in range(0, len(multi_jobs), multi_batch_sz):
                    mb = multi_jobs[m_start : m_start + multi_batch_sz]
                    ml = max(len(x[2]) for x in mb)
                    m_inp = torch.full((len(mb), ml), pad_id, dtype=torch.long, device="cuda")
                    m_attn = torch.zeros((len(mb), ml), dtype=torch.long, device="cuda")
                    for mi, (_, _, seq, _) in enumerate(mb):
                        L = len(seq)
                        m_inp[mi, :L] = torch.tensor(seq, dtype=torch.long)
                        m_attn[mi, :L] = 1
                    m_out = lm(input_ids=m_inp, attention_mask=m_attn, use_cache=False)
                    # Shift logits: position p predicts token p+1
                    m_logp = F.log_softmax(m_out.logits[:, :-1, :].float(), dim=-1)
                    # Gather target token log-probs for all positions at once
                    tgt_toks = m_inp[:, 1:]  # [M, ml-1]
                    tok_lp = m_logp.gather(2, tgt_toks.unsqueeze(-1)).squeeze(-1).cpu().numpy()
                    for mi, (lb, cj, seq, sc_start) in enumerate(mb):
                        L = len(seq)
                        s = float(tok_lp[mi, sc_start - 1 : L - 1].sum())
                        local_scores[lb, cj] = s

            teacher_scores[start : start + b_len] = local_scores.astype(np.float16)
            for lb, r in enumerate(sub):
                k = len(r["c"])
                sc = local_scores[lb, :k]
                order = np.argsort(-sc)
                tgt = int(r["t"])
                if order[0] == tgt:
                    t_top1 += 1
                if tgt in order[:3]:
                    t_top3 += 1

            done = start + b_len
            if done % 10240 < chunk_sz or done == n:
                elapsed = time.time() - t0
                rate = done / max(elapsed, 1e-3)
                print(
                    f"  distilled {done:,}/{n:,} ({rate:.0f} ex/s, {elapsed:.1f}s) | "
                    f"Teacher Hard Top1={100.0*t_top1/done:.2f}% Top3={100.0*t_top3/done:.2f}%"
                )

    out_path = Path("/data") / out_name
    np.savez_compressed(out_path, ex_indices=ex_indices, teacher_scores=teacher_scores)
    vol.commit()
    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Saved teacher distillation targets -> {out_path} ({sz_mb:.2f} MB)")
    return {
        "n": n,
        "teacher_top1": 100.0 * t_top1 / max(n, 1),
        "teacher_top3": 100.0 * t_top3 / max(n, 1),
        "model_id": model_id,
    }


@app.function(
    image=student_image,
    gpu="A10G",
    memory=24576,
    volumes={"/data": vol},
    timeout=2400,
)
def train_student_remote(
    train_name: str = "train_v6.sztr.gz",
    val_name: str = "val_v6.sztr.gz",
    teacher_name: str = "teacher_logits_v6.npz",
    out_name: str = "skk_reranker_v6.szsk",
    epochs: int = 6,
    batch_size: int = 1024,
    lr: float = 2.2e-3,
    weight_decay: float = 2.0e-2,
    d_ctx: int = 64,
    d_q_hidden: int = 128,
    d_sem: int = 64,
    d_syn: int = 32,
    d_fuse_hidden: int = 48,
    kl_temp: float = 1.5,
    kl_weight: float = 0.65,
    margin_weight: float = 0.25,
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
    tr = _load_sztr4(Path("/data") / train_name)
    va = _load_sztr4(Path("/data") / val_name)
    print(
        f"Loaded train={tr['num_ex']:,} val={va['num_ex']:,} "
        f"(ctx_b={tr['ctx_buckets']}, cand_b={tr['cand_buckets']}) in {time.time() - t0:.1f}s"
    )

    # Load optional LLM Teacher soft targets mapped to train example indices
    teacher_map = np.full(tr["num_ex"], -1, dtype=np.int32)
    teacher_scores_arr = None
    t_path = Path("/data") / teacher_name
    if teacher_name and t_path.exists():
        tz = np.load(t_path)
        t_idx = tz["ex_indices"]
        teacher_scores_arr = tz["teacher_scores"]  # [M, max_K] float16
        valid_mask = (t_idx >= 0) & (t_idx < tr["num_ex"])
        teacher_map[t_idx[valid_mask]] = np.arange(len(t_idx), dtype=np.int32)[valid_mask]
        print(
            f"Loaded LLM Teacher soft targets: {int(valid_mask.sum()):,} examples "
            f"(shape={teacher_scores_arr.shape})"
        )
    else:
        print("No teacher targets found; running pure supervised + margin training.")

    class SuzuriV6Student(nn.Module):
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
            nn.init.normal_(self.ctx_emb.weight, std=0.025)
            nn.init.normal_(self.cand_emb.weight, std=0.025)

            self.near_slot_w = nn.Parameter(torch.tensor([0.45, 0.30, 0.15, 0.10]))
            self.far_slot_w = nn.Parameter(torch.tensor([0.35, 0.30, 0.20, 0.15]))

            self.q_fc1 = nn.Linear(3 * d_ctx, d_q_hidden)
            self.q_fc2 = nn.Linear(d_q_hidden, d_cand)
            self.q_drop = nn.Dropout(0.18)

            self.slot_proj = nn.Linear(d_ctx, d_sem)
            self.film_proj = nn.Linear(d_ctx, d_sem)
            nn.init.normal_(self.film_proj.weight, std=0.02)
            nn.init.zeros_(self.film_proj.bias)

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
                self.f_skip[20] = 1.80  # colloc.near_max_pmi
                self.f_skip[22] = 1.60  # colloc.max_pmi
                self.f_skip[24] = 1.00  # colloc.top3_sum_pmi
                self.f_skip[30] = -0.50 # is_kana_fallback
                self.f_skip[31] = -1.20 # is_symbol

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

            slot_vecs = q_bags[:, :NUM_CTX_SLOTS, :]  # [B, 8, d_ctx]
            rd_vec = q_bags[:, NUM_CTX_SLOTS, :]      # [B, d_ctx]
            slot_nonempty = q_lens[:, :NUM_CTX_SLOTS] > 0  # [B, 8]

            # Factored near/far mix matching Rust exactly
            slot_zeroed = slot_vecs * slot_nonempty.float().unsqueeze(-1)
            near_mix = torch.einsum("bmd,m->bd", slot_zeroed[:, :4, :], self.near_slot_w)
            far_mix = torch.einsum("bmd,m->bd", slot_zeroed[:, 4:, :], self.far_slot_w)
            q_in = torch.cat([near_mix, far_mix, rd_vec], dim=-1)  # [B, 3*d_ctx]

            q_hid = F.relu(self.q_fc1(self.q_drop(q_in)))
            q_vec = self.q_fc2(self.q_drop(q_hid))  # [B, d_sem + d_syn]

            # FiLM-Gated 8-Slot Keys
            film_gate = 1.0 + torch.tanh(self.film_proj(rd_vec))  # [B, d_sem]
            slot_keys = self.slot_proj(self.q_drop(slot_vecs)) * film_gate.unsqueeze(1)  # [B, 8, d_sem]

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
            meta_pad = torch.zeros((bsz, k_max, META_DIM), device=counts.device, dtype=c_meta.dtype)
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

            feat = torch.cat([neural_feats, meta_pad], dim=-1)  # [B, K_max, 38]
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
            drop_mask = np.random.random(len(q_ids_np)) < 0.08
            if drop_mask.any():
                q_ids_np = q_ids_np.copy()
                q_ids_np[drop_mask] = 0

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

    model = SuzuriV6Student().to(device)
    ema_model = SuzuriV6Student().to(device)
    ema_model.load_state_dict(model.state_dict())

    v1, v3, vl = eval_ds(model, va)
    print(f"Init (stat+colloc skip) | val loss={vl:.4f} Top1={v1:.2f}% Top3={v3:.2f}%")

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
    # Upsample LLM-distilled hard examples 2x inside each epoch so distillation strongly shapes rankings!
    distilled_idx = np.where(teacher_map >= 0)[0]
    epoch_pool = np.concatenate([np.arange(tr_n), distilled_idx]) if len(distilled_idx) > 0 else np.arange(tr_n)
    steps_per_ep = (len(epoch_pool) + batch_size - 1) // batch_size
    total_steps = epochs * steps_per_ep
    warmup = max(250, total_steps // 12)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    best_score = -1.0
    best_state = None
    global_step = 0

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        perm = np.random.permutation(epoch_pool)
        tr_loss = 0.0
        tr_top1 = 0
        for i in range(0, len(perm), batch_size):
            idx = perm[i : i + batch_size]
            q_ids, q_off, q_lens, c_ids, c_off, c_meta, counts, targets, t_logits, t_has = make_batch(tr, idx, True)
            opt.zero_grad(set_to_none=True)
            logits, valid = model(q_ids, q_off, q_lens, c_ids, c_off, c_meta, counts)

            # 1. Valid-masked label-smoothed CE
            log_probs = F.log_softmax(logits, dim=1)
            nll = -log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
            vf = valid.float()
            smooth_loss = -(log_probs.masked_fill(~valid, 0.0).sum(dim=1) / vf.sum(dim=1).clamp(min=1.0))
            ce_vec = (1.0 - label_smoothing) * nll + label_smoothing * smooth_loss

            # 2. Top-3 Hard-Negative Pairwise Margin Loss (directly drives Top-1 AND Top-3!)
            gold_s = logits.gather(1, targets.unsqueeze(1))  # [B, 1]
            neg_mask = valid.clone()
            neg_mask.scatter_(1, targets.unsqueeze(1), False)
            neg_logits = logits.masked_fill(~neg_mask, -1e9)
            k_neg = min(3, neg_logits.shape[1])
            top_negs = neg_logits.topk(k_neg, dim=1).values  # [B, k_neg]
            # Softplus margin pushing gold above top-3 negatives by margin=0.8
            margin_loss = F.softplus(top_negs - gold_s + 0.8).masked_fill(top_negs < -1e4, 0.0).mean(dim=1)

            loss_vec = ce_vec + margin_weight * margin_loss

            # 3. Japanese LLM Teacher Soft KL Distillation (for distilled hard examples!)
            if t_logits is not None and t_has is not None:
                # Only compute KL over candidates that Teacher actually scored (> -49) AND are valid
                t_valid = valid & (t_logits > -49.0)
                t_cnt = t_valid.sum(dim=1)
                use_kl = t_has & (t_cnt >= 2)
                if use_kl.any():
                    s_sub = logits[use_kl].masked_fill(~t_valid[use_kl], -1e9) / kl_temp
                    t_sub = t_logits[use_kl].masked_fill(~t_valid[use_kl], -1e9) / kl_temp
                    p_t = F.softmax(t_sub, dim=1)
                    log_p_s = F.log_softmax(s_sub, dim=1)
                    # Mask out padded entries where p_t == 0 before multiply (0 * -inf guard)
                    kl_terms = torch.where(t_valid[use_kl], p_t * (torch.log(p_t.clamp(min=1e-9)) - log_p_s), torch.zeros_like(p_t))
                    kl_vec = kl_terms.sum(dim=1) * (kl_temp * kl_temp)
                    # Blend KL with supervised CE+margin on distilled examples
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

        v1, v3, vl = eval_ds(model, va)
        e1, e3, el = eval_ds(ema_model, va)
        print(
            f"Epoch {ep:02d}/{epochs} ({time.time()-ep_t0:.1f}s) | "
            f"tr loss={tr_loss/len(perm):.4f} Top1={100.0*tr_top1/len(perm):.2f}% | "
            f"val loss={vl:.4f} Top1={v1:.2f}% Top3={v3:.2f}% | "
            f"EMA loss={el:.4f} Top1={e1:.2f}% Top3={e3:.2f}%"
        )
        # Select checkpoint optimizing Top-1 + 0.5*Top-3
        s_raw = v1 + 0.5 * v3
        s_ema = e1 + 0.5 * e3
        if s_raw > best_score:
            best_score = s_raw
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if s_ema > best_score:
            best_score = s_ema
            best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    f1, f3, fl = eval_ds(model, va)
    print(f"Selected best checkpoint: val loss={fl:.4f} Top1={f1:.2f}% Top3={f3:.2f}%")

    # Quantize & serialize SZSK0006
    def q_rows(w: np.ndarray):
        max_abs = np.max(np.abs(w), axis=1)
        scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
        q = np.clip(np.round(w / scales[:, None]), -127, 127).astype(np.int8)
        return q, scales

    ctx_q, ctx_s = q_rows(model.ctx_emb.weight.detach().cpu().numpy().astype(np.float32))
    ctx_sal = F.softplus(model.ctx_sal_raw.detach().cpu()).numpy().astype(np.float32)
    cand_q, cand_s = q_rows(model.cand_emb.weight.detach().cpu().numpy().astype(np.float32))

    chunks = [
        b"SZSK0006",
        struct.pack("<7I", model.ctx_buckets, model.cand_buckets, d_ctx, d_q_hidden, d_sem, d_syn, d_fuse_hidden),
        ctx_q.tobytes(),
        ctx_s.tobytes(),
        ctx_sal.tobytes(),
        cand_q.tobytes(),
        cand_s.tobytes(),
    ]
    # Exact Rust load order:
    # near_slot_w, far_slot_w, q_w1, q_b1, q_w2, q_b2, slot_w, slot_b, film_w, film_b, f_skip, f_w1, f_b1, f_w2, f_b2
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
    print(f"Saved SZSK0006 to /data/{out_name} ({len(blob)/(1024*1024):.2f} MB)")
    return blob


@app.local_entrypoint()
def main(
    stage: str = "all",
    train_name: str = "train_v6.sztr.gz",
    val_name: str = "val_v6.sztr.gz",
    prompts_name: str = "teacher_prompts_v6.jsonl.gz",
    teacher_name: str = "teacher_logits_v6.npz",
    out: str = "artifacts/skk_reranker_v6.szsk",
    model_id: str = "sbintuitions/sarashina2.2-1b",
    max_teacher: int = 200_000,
    epochs: int = 6,
) -> None:
    if stage in ("all", "teacher"):
        res = distill_teacher_remote.remote(
            prompts_name=prompts_name,
            out_name=teacher_name,
            model_id=model_id,
            max_examples=max_teacher,
        )
        print("Teacher distillation result:", res)

    if stage in ("all", "student"):
        blob = train_student_remote.remote(
            train_name=train_name,
            val_name=val_name,
            teacher_name=teacher_name,
            out_name=Path(out).name,
            epochs=epochs,
        )
        out_path = Path(out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(blob)
        print(f"Downloaded SZSK0006 to {out_path} ({len(blob)/(1024*1024):.2f} MB)")
