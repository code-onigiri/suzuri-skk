#!/usr/bin/env python3
"""Warm-start an `SZSK0009` reranker and fine-tune it on its own hard negatives.

Inputs are `SZTR0006`/`SZTR0007` files (see `build_finetune_data.py`). The base
model scores every training example first; examples where the answer ranks 2nd
or lower, or wins by less than `--hard-margin`, count as hard and can be
oversampled (`--hard-repeat`, `--easy-frac`). A margin loss separates the answer
from its top negatives. Forgetting is limited by pulling weights back towards
the base model (`--anchor`) and, optionally, by distilling its distribution
(`--distill-weight`).
Checkpoints are exported to `.szsk` and ranked
by `scripts/eval_blended.py`, which never reads AJIMEE-SKK Test here.

    python3 train/finetune_hard_negatives.py --base v11.szsk \\
        --train wiki.sztr weak.sztr --replay bilingual.sztr:6 games.sztr:10 --out-dir runs/a

    # compare PyTorch logits with the Rust scores of `pack_train_bin --scores-out`
    python3 train/finetune_hard_negatives.py --base v11.szsk --check-parity x.sztr x.scores
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import szsk  # noqa: E402
from eval_blended import build, evaluate  # noqa: E402

NUM_CTX_SLOTS = 8
NUM_Q_BAGS = 9
META_DIM = 40


def load_sztr(path: Path) -> dict:
    buf = Path(path).read_bytes()
    file_meta_dim = {b"SZTR0006": 34, b"SZTR0007": 40}[buf[:8]]
    num_ex, ctx_b, cand_b, total_q, total_c, total_cid = struct.unpack_from("<3I3Q", buf, 8)
    off = 8 + 12 + 24

    def take(dtype, count):
        nonlocal off
        arr = np.frombuffer(buf, dtype=dtype, count=count, offset=off)
        off += arr.nbytes
        return arr

    q_lens = take("<u2", num_ex * NUM_Q_BAGS).astype(np.int32).reshape(num_ex, NUM_Q_BAGS)
    q_ids = take("<u4", total_q).astype(np.int32)
    counts = take("u1", num_ex).astype(np.int32)
    targets = take("u1", num_ex).astype(np.int32)
    c_lens = take("<u2", total_c).astype(np.int32)
    c_ids = take("<u4", total_cid).astype(np.int32)
    meta = take("<f4", total_c * file_meta_dim).reshape(total_c, file_meta_dim)
    meta = np.pad(meta, ((0, 0), (0, META_DIM - file_meta_dim)))
    return {
        "ctx_buckets": ctx_b, "cand_buckets": cand_b, "q_lens": q_lens, "q_ids": q_ids,
        "counts": counts, "targets": targets, "c_lens": c_lens, "c_ids": c_ids, "meta": meta,
    }


class Dataset:
    """Concatenated ragged examples held as tensors on `device`."""

    def __init__(self, parts: list[dict], device: torch.device) -> None:
        def cat(key):
            return torch.from_numpy(np.concatenate([p[key] for p in parts])).to(device)

        self.device = device
        self.sizes = [len(p["counts"]) for p in parts]
        self.q_lens, self.q_ids, self.counts = cat("q_lens").long(), cat("q_ids"), cat("counts").long()
        self.targets, self.c_lens, self.c_ids = cat("targets").long(), cat("c_lens").long(), cat("c_ids")
        self.meta = cat("meta")
        self.n = len(self.counts)

        def starts(lens):
            return torch.cumsum(lens, 0) - lens

        self.q_total = self.q_lens.sum(1)
        self.q_start = starts(self.q_total)
        self.c_start = starts(self.counts)
        self.cid_start = starts(self.c_lens)

    def batch(self, idx: torch.Tensor) -> tuple:
        def ragged(start, length):
            total = int(length.sum())
            shift = start - (torch.cumsum(length, 0) - length)
            return torch.repeat_interleave(shift, length) + torch.arange(total, device=self.device)

        q_lens = self.q_lens[idx]
        counts = self.counts[idx]
        q_ids = self.q_ids[ragged(self.q_start[idx], self.q_total[idx])]
        cands = ragged(self.c_start[idx], counts)
        c_lens = self.c_lens[cands]
        c_ids = self.c_ids[ragged(self.cid_start[cands], c_lens)]
        flat = q_lens.reshape(-1)
        return (
            q_ids, torch.cumsum(flat, 0) - flat, q_lens,
            c_ids, torch.cumsum(c_lens, 0) - c_lens, self.meta[cands], counts,
        )


class Reranker(nn.Module):
    """The student of `modal_train_v11.py`, matching `NeuralReranker::score_candidates`."""

    def __init__(self, dims: dict, weights: dict[str, np.ndarray], dropout: float = 0.0) -> None:
        super().__init__()
        self.dims = dims
        d_ctx, d_qh, d_sem = dims["d_ctx"], dims["d_q_hidden"], dims["d_sem"]
        d_cand, d_fuse = d_sem + dims["d_syn"], dims["d_fuse_hidden"]
        self.ctx_emb = nn.EmbeddingBag(dims["ctx_buckets"], d_ctx, mode="sum")
        self.ctx_sal_raw = nn.Parameter(torch.zeros(dims["ctx_buckets"]))
        self.cand_emb = nn.EmbeddingBag(dims["cand_buckets"], d_cand, mode="mean")
        self.near_slot_w = nn.Parameter(torch.zeros(4))
        self.far_slot_w = nn.Parameter(torch.zeros(4))
        self.q_fc1 = nn.Linear(3 * d_ctx, d_qh)
        self.q_fc2 = nn.Linear(d_qh, d_cand)
        self.drop = nn.Dropout(dropout)
        self.slot_proj = nn.Linear(d_ctx, d_sem)
        self.film_proj = nn.Linear(d_ctx, d_sem)
        self.f_skip = nn.Parameter(torch.zeros(szsk.FUSION_IN_DIM))
        self.f_fc1 = nn.Linear(szsk.FUSION_IN_DIM, d_fuse)
        self.f_fc2 = nn.Linear(d_fuse, 1)
        self.load_state_dict({k: torch.from_numpy(np.array(v)) for k, v in weights.items()})

    def export(self, path: Path) -> None:
        szsk.save(path, self.dims, {k: v.detach().cpu().numpy() for k, v in self.state_dict().items()})

    def forward(self, q_ids, q_off, q_lens, c_ids, c_off, meta, counts):
        """Return (logits [B, K] padded with -1e9, valid mask)."""
        device = counts.device
        bsz = counts.shape[0]
        d_ctx, d_sem = self.dims["d_ctx"], self.dims["d_sem"]

        sal = F.softplus(self.ctx_sal_raw[q_ids])
        pooled = self.ctx_emb(q_ids, q_off, per_sample_weights=sal)
        bag = torch.repeat_interleave(torch.arange(bsz * NUM_Q_BAGS, device=device), q_lens.reshape(-1))
        denom = torch.zeros(bsz * NUM_Q_BAGS, device=device, dtype=sal.dtype).index_add_(0, bag, sal)
        bags = (pooled / (denom.unsqueeze(-1) + 1e-6)).view(bsz, NUM_Q_BAGS, d_ctx)
        slots, rd = bags[:, :NUM_CTX_SLOTS], bags[:, NUM_CTX_SLOTS]
        nonempty = q_lens[:, :NUM_CTX_SLOTS] > 0

        zeroed = slots * nonempty.unsqueeze(-1)
        near = torch.einsum("bmd,m->bd", zeroed[:, :4], self.near_slot_w)
        far = torch.einsum("bmd,m->bd", zeroed[:, 4:], self.far_slot_w)
        hid = F.relu(self.q_fc1(self.drop(torch.cat([near, far, rd], dim=-1))))
        q_vec = self.q_fc2(self.drop(hid))
        keys = self.slot_proj(self.drop(slots)) * (1.0 + torch.tanh(self.film_proj(rd))).unsqueeze(1)

        k_max = int(counts.max())
        batch_idx = torch.repeat_interleave(torch.arange(bsz, device=device), counts)
        pos = torch.arange(len(batch_idx), device=device) - torch.repeat_interleave(
            torch.cumsum(counts, 0) - counts, counts
        )
        valid = torch.arange(k_max, device=device).unsqueeze(0) < counts.unsqueeze(1)

        def pad(x):
            out = x.new_zeros((bsz, k_max, *x.shape[1:]))
            out[batch_idx, pos] = x
            return out

        c_vecs = pad(self.cand_emb(c_ids, c_off))
        c_sem, c_syn = c_vecs[..., :d_sem], c_vecs[..., d_sem:]
        s_sem = (c_sem * q_vec[:, None, :d_sem]).sum(-1) / math.sqrt(d_sem)
        s_syn = (c_syn * q_vec[:, None, d_sem:]).sum(-1) / math.sqrt(self.dims["d_syn"])
        sims = torch.bmm(c_sem, keys.transpose(1, 2)) / math.sqrt(d_sem)

        any_slot = nonempty.any(1, keepdim=True)
        active = nonempty.sum(1, keepdim=True).clamp(min=1)
        masked = sims.masked_fill(~nonempty.unsqueeze(1), -1e4)
        s_max = torch.where(any_slot, masked.max(-1).values, 0.0)
        s_lse = torch.where(any_slot, torch.logsumexp(masked, -1) - torch.log(active.float()), 0.0)
        near_sims = sims[..., :2].masked_fill(~nonempty[:, None, :2], -1e4)
        s_near = torch.where(nonempty[:, :2].any(1, keepdim=True), near_sims.max(-1).values, 0.0)

        def mean(x):
            return (x * valid).sum(1, keepdim=True) / counts.unsqueeze(1)

        def peak(x):
            return x.masked_fill(~valid, -1e4).max(1, keepdim=True).values

        neural = torch.stack(
            [
                s_sem, s_syn, s_sem - mean(s_sem), s_syn - mean(s_syn),
                s_sem - peak(s_sem), s_syn - peak(s_syn),
                s_max, s_max - mean(s_max), s_max - peak(s_max),
                s_lse, s_lse - peak(s_lse), s_near - peak(s_near),
            ],
            dim=-1,
        )
        feat = torch.cat([neural * valid.unsqueeze(-1), pad(meta)], dim=-1)
        logits = feat @ self.f_skip + self.f_fc2(F.relu(self.f_fc1(feat))).squeeze(-1)
        return logits.masked_fill(~valid, -1e9), valid


@torch.no_grad()
def score_all(model: Reranker, ds: Dataset, batch: int = 4096) -> torch.Tensor:
    """Base logits for every example as [N, K_max] (-1e9 padding)."""
    model.eval()
    k_max = int(ds.counts.max())
    out = torch.full((ds.n, k_max), -1e9, device=ds.device)
    for idx in torch.arange(ds.n, device=ds.device).split(batch):
        logits, _ = model(*ds.batch(idx))
        out[idx, : logits.shape[1]] = logits
    return out


def margins_and_ranks(logits: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    gold = logits.gather(1, targets[:, None])
    others = logits.scatter(1, targets[:, None], -1e9)
    return gold.squeeze(1) - others.max(1).values, 1 + (others > gold).sum(1)


def check_parity(model: Reranker, sztr: Path, scores: Path, device: torch.device) -> None:
    ds = Dataset([load_sztr(sztr)], device)
    logits = score_all(model, ds)
    valid = torch.arange(logits.shape[1], device=device) < ds.counts[:, None]
    rust = torch.zeros_like(logits)
    rust[valid] = torch.from_numpy(np.fromfile(scores, dtype="<f4")).to(device)
    diff = (logits - rust).abs()[valid]
    top1 = (logits.masked_fill(~valid, -1e9).argmax(1) == rust.masked_fill(~valid, -1e9).argmax(1)).float()
    print(
        f"parity: examples={ds.n} candidates={len(diff)} max|diff|={diff.max().item():.2e} "
        f"mean|diff|={diff.mean().item():.2e} same_top1={100 * top1.mean().item():.3f}%"
    )


def summarize(result: dict) -> str:
    sets = " ".join(f"{name.split('_')[0]}={s['hits']}/{s['n']}" for name, s in result["sets"].items())
    return f"blended={result['blended_top1']:.3f} dev={result['sets']['ajimee_skk_dev']['top1']:.3f} {sets}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, default=Path.home() / ".local/share/suzuri-ime/skk_reranker_v11.szsk")
    ap.add_argument("--check-parity", nargs=2, type=Path, metavar=("SZTR", "SCORES"))
    ap.add_argument("--train", type=Path, nargs="+", help="main corpora (.sztr)")
    ap.add_argument("--replay", nargs="*", default=[], help="file.sztr:repeats, sampled every epoch")
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--data-dir", type=Path, default=Path.home() / ".local/share/suzuri-ime")
    ap.add_argument("--ajimee-dir", type=Path, default=Path(__file__).resolve().parents[2] / "AJIMEE-SKK/data")
    ap.add_argument("--hard-margin", type=float, default=1.5)
    ap.add_argument("--hard-repeat", type=int, default=1)
    ap.add_argument("--easy-frac", type=float, default=1.0, help="share of non-hard examples per epoch")
    ap.add_argument("--max-rank", type=int, default=6, help="ignore examples the base ranks worse than this")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--emb-lr", type=float, default=2e-3)
    ap.add_argument("--margin", type=float, default=0.75)
    ap.add_argument("--margin-weight", type=float, default=0.3)
    ap.add_argument("--distill-weight", type=float, default=0.0)
    ap.add_argument("--anchor", type=float, default=1e-4, help="L2 pull towards the base weights")
    ap.add_argument("--freeze", nargs="*", default=[], help="parameter name prefixes kept at the base weights")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dims, weights = szsk.load(args.base)
    if args.check_parity:
        check_parity(Reranker(dims, weights).to(device), *args.check_parity, device)
        return
    if not args.train or not args.out_dir:
        ap.error("--train and --out-dir are required")

    base = Reranker(dims, weights).to(device).eval()
    model = Reranker(dims, weights, args.dropout).to(device)
    ema = Reranker(dims, weights).to(device).eval()

    replay = [(Path(p), int(n)) for p, n in (r.rsplit(":", 1) for r in args.replay)]
    parts = [load_sztr(p) for p in [*args.train, *(p for p, _ in replay)]]
    for p in parts:
        if (p["ctx_buckets"], p["cand_buckets"]) != (dims["ctx_buckets"], dims["cand_buckets"]):
            raise SystemExit("bucket counts of the data and the base model differ")
    ds = Dataset(parts, device)
    del parts

    base_logits = score_all(base, ds)
    margin, rank = margins_and_ranks(base_logits, ds.targets)
    is_replay = torch.zeros(ds.n, dtype=torch.bool, device=device)
    n_main = sum(ds.sizes[: len(args.train)])
    is_replay[n_main:] = True
    hard = ~is_replay & (rank <= args.max_rank) & (margin < args.hard_margin)
    easy = ~is_replay & (margin >= args.hard_margin)
    hard_idx, easy_idx = hard.nonzero().squeeze(1), easy.nonzero().squeeze(1)
    pools = [hard_idx.repeat(args.hard_repeat)]
    offset = n_main
    for (_, repeats), size in zip(replay, ds.sizes[len(args.train) :]):
        pools.append(torch.arange(offset, offset + size, device=device).repeat(repeats))
        offset += size
    fixed = torch.cat(pools)
    n_easy = int(len(easy_idx) * args.easy_frac)
    steps_per_epoch = max(1, (len(fixed) + n_easy) // args.batch)
    total = max(1, int(steps_per_epoch * args.epochs))
    main_rank = rank[:n_main]
    print(
        f"examples main={n_main:,} replay={ds.n - n_main:,} | base top1 on main={100 * (main_rank == 1).float().mean().item():.2f}% "
        f"rank2-3={int(((main_rank == 2) | (main_rank == 3)).sum()):,} hard={len(hard_idx):,} easy={len(easy_idx):,} "
        f"| steps/epoch={steps_per_epoch} total={total}",
        flush=True,
    )

    for name, p in model.named_parameters():
        p.requires_grad_(not name.startswith(tuple(args.freeze)))
    anchors = [p.detach().clone() for p in model.parameters()]
    emb = [model.ctx_emb.weight, model.cand_emb.weight, model.ctx_sal_raw]
    dense = [p for p in model.parameters() if all(p is not e for e in emb)]
    opt = torch.optim.AdamW(
        [{"params": emb, "lr": args.emb_lr}, {"params": dense, "lr": args.lr}], weight_decay=0.0, fused=device.type == "cuda"
    )
    warmup = max(1, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warmup if s < warmup else 0.1 + 0.45 * (1 + math.cos(math.pi * (s - warmup) / max(1, total - warmup))),
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log = (args.out_dir / "log.jsonl").open("w")
    build()
    start = evaluate(args.base, args.data_dir, args.ajimee_dir)
    print(f"base  {summarize(start)}", flush=True)
    best = (-1.0, -1.0)
    step = 0
    t0 = time.time()
    order = torch.empty(0, dtype=torch.long, device=device)
    while step < total:
        if len(order) < args.batch:
            sampled = easy_idx[torch.randperm(len(easy_idx), device=device)[:n_easy]]
            order = torch.cat([fixed, sampled])
            order = order[torch.randperm(len(order), device=device)]
        idx, order = order[: args.batch], order[args.batch :]
        model.train()
        logits, valid = model(*ds.batch(idx))
        targets = ds.targets[idx]
        ce = F.cross_entropy(logits, targets)
        gold = logits.gather(1, targets[:, None])
        negs = logits.scatter(1, targets[:, None], -1e9)
        top = negs.topk(min(3, negs.shape[1]), 1).values
        rank_loss = F.softplus(top - gold + args.margin).masked_fill(top < -1e8, 0.0).mean()
        teacher = base_logits[idx, : logits.shape[1]]
        # Only where the base model is right: elsewhere its distribution opposes the label.
        agree = (teacher.argmax(1) == targets).float()
        kl = F.kl_div(F.log_softmax(logits, 1), F.log_softmax(teacher, 1), log_target=True, reduction="none")
        distill = (kl.masked_fill(~valid, 0.0).sum(1) * agree).mean()
        pull = sum(((p - a) ** 2).sum() for p, a in zip(model.parameters(), anchors))
        loss = ce + args.margin_weight * rank_loss + args.distill_weight * distill + args.anchor * pull
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        step += 1
        decay = min(args.ema, step / (step + 10))
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - decay)

        if step % args.eval_every == 0 or step == total:
            path = args.out_dir / "last.szsk"
            ema.export(path)
            result = evaluate(path, args.data_dir, args.ajimee_dir)
            key = (result["blended_top1"], result["sets"]["ajimee_skk_dev"]["top1"])
            if key > best:
                best = key
                (args.out_dir / "best.szsk").write_bytes(path.read_bytes())
                (args.out_dir / "best.json").write_text(json.dumps({"step": step, **result}, indent=2) + "\n")
            print(f"step {step:5d} loss={loss.item():.4f} {summarize(result)} [{time.time() - t0:.0f}s]", flush=True)
            log.write(json.dumps({"step": step, "loss": loss.item(), **result}) + "\n")
            log.flush()
    print(f"best blended={best[0]:.3f} dev={best[1]:.3f} -> {args.out_dir / 'best.szsk'}")


if __name__ == "__main__":
    main()
