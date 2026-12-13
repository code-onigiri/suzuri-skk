#!/usr/bin/env python3
"""PyTorch trainer & SZSK0001 INT8 exporter for suzuri-skk (<1ms Bi-Encoder Reranker).

Rust 側 `src/features.rs` および `src/model.rs` と FNV-1a 64-bit ハッシュ・層構造を完全一致させ、
学習済み重みを `SZSK0001` バイナリとしてエクスポートする。
"""

from __future__ import annotations

import argparse
import json
import math
import random
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FNV_OFFSET = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3
MASK64 = 0xFFFFFFFFFFFFFFFF


def fnv1a_tag_str(tag: bytes, s: str, buckets: int) -> int:
    h = FNV_OFFSET
    for b in tag:
        h ^= b
        h = (h * FNV_PRIME) & MASK64
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * FNV_PRIME) & MASK64
    return h % buckets


def fnv1a_tag_pair(tag: bytes, a: str, b: str, buckets: int) -> int:
    h = FNV_OFFSET
    for x in tag:
        h ^= x
        h = (h * FNV_PRIME) & MASK64
    for x in a.encode("utf-8"):
        h ^= x
        h = (h * FNV_PRIME) & MASK64
    h ^= 9  # b'\t'
    h = (h * FNV_PRIME) & MASK64
    for x in b.encode("utf-8"):
        h ^= x
        h = (h * FNV_PRIME) & MASK64
    return h % buckets


def dist_to_zone(dist_end: int) -> int:
    if dist_end <= 4:
        return 0
    if dist_end <= 14:
        return 1
    if dist_end <= 40:
        return 2
    return 3


def extract_context_zones(left: str, global_ctx: list[str], buckets: int) -> list[list[int]]:
    zones: list[list[int]] = [[], [], [], []]
    s = left[-160:]
    m = len(s)
    for i in range(m):
        z1 = dist_to_zone(m - i)
        zones[z1].append(fnv1a_tag_str(b"c1:", s[i], buckets))
        if i + 1 < m:
            z2 = dist_to_zone(m - (i + 1))
            zones[z2].append(fnv1a_tag_str(b"c2:", s[i : i + 2], buckets))
        if i + 2 < m:
            z3 = dist_to_zone(m - (i + 2))
            zones[z3].append(fnv1a_tag_str(b"c3:", s[i : i + 3], buckets))

    g_rem = 160
    for sent in reversed(global_ctx):
        if g_rem <= 0:
            break
        take = min(len(sent), g_rem)
        gs = sent[-take:]
        g_rem -= take
        for i in range(len(gs)):
            if i + 1 < len(gs):
                zones[3].append(fnv1a_tag_str(b"c2:", gs[i : i + 2], buckets))
            if i + 2 < len(gs):
                zones[3].append(fnv1a_tag_str(b"c3:", gs[i : i + 3], buckets))
    return zones


def extract_query_reading_features(reading: str, okuri: str | None, buckets: int) -> list[int]:
    out = [fnv1a_tag_str(b"rd:", reading, buckets)]
    for i in range(len(reading) - 1):
        out.append(fnv1a_tag_str(b"r2:", reading[i : i + 2], buckets))
    if okuri:
        out.append(fnv1a_tag_str(b"ok:", okuri, buckets))
        out.append(fnv1a_tag_str(b"ok1:", okuri[0], buckets))
    else:
        out.append(fnv1a_tag_str(b"ok:", "<NONE>", buckets))
    return out


def extract_candidate_features(reading: str, cand: dict, buckets: int) -> list[int]:
    surf = cand["s"]
    stem = cand["st"]
    ok = cand["ok"]
    out = [
        fnv1a_tag_str(b"sf:", surf, buckets),
        fnv1a_tag_pair(b"rp:", reading, surf, buckets),
        fnv1a_tag_str(b"st:", stem, buckets),
    ]
    if ok:
        out.append(fnv1a_tag_str(b"co:", ok, buckets))
        out.append(fnv1a_tag_pair(b"so:", stem, ok, buckets))
    else:
        out.append(fnv1a_tag_str(b"co:", "<NONE>", buckets))
    for i in range(len(surf)):
        out.append(fnv1a_tag_str(b"s1:", surf[i], buckets))
        if i + 1 < len(surf):
            out.append(fnv1a_tag_str(b"s2:", surf[i : i + 2], buckets))
    return out


class SuzuriSkkReranker(nn.Module):
    def __init__(
        self,
        ctx_buckets: int = 32768,
        cand_buckets: int = 32768,
        d_ctx: int = 64,
        d_q_hidden: int = 128,
        d_sem: int = 64,
        d_syn: int = 32,
        d_fuse_hidden: int = 32,
    ) -> None:
        super().__init__()
        self.ctx_buckets = ctx_buckets
        self.cand_buckets = cand_buckets
        self.d_ctx = d_ctx
        self.d_q_hidden = d_q_hidden
        self.d_sem = d_sem
        self.d_syn = d_syn
        self.d_fuse_hidden = d_fuse_hidden
        d_cand = d_sem + d_syn

        self.ctx_emb = nn.EmbeddingBag(ctx_buckets, d_ctx, mode="mean", sparse=False)
        self.cand_emb = nn.EmbeddingBag(cand_buckets, d_cand, mode="mean", sparse=False)
        nn.init.normal_(self.ctx_emb.weight, std=0.05)
        nn.init.normal_(self.cand_emb.weight, std=0.05)

        self.q_fc1 = nn.Linear(5 * d_ctx, d_q_hidden)
        self.q_fc2 = nn.Linear(d_q_hidden, d_cand)
        self.f_fc1 = nn.Linear(18, d_fuse_hidden)
        self.f_fc2 = nn.Linear(d_fuse_hidden, 1)
        self.drop = nn.Dropout(0.15)

    def forward_batch(self, batch: dict[str, torch.Tensor]) -> list[torch.Tensor]:
        # Pool 5 query bags per example -> [B*5, d_ctx] -> [B, 5*d_ctx]
        q_bags = self.ctx_emb(batch["q_ids"], batch["q_offsets"])
        bsz = batch["bsz"]
        q_in = q_bags.view(bsz, 5 * self.d_ctx)
        q_hid = F.relu(self.q_fc1(self.drop(q_in)))
        q_vec = self.q_fc2(self.drop(q_hid))  # [B, d_sem + d_syn]

        c_vecs = self.cand_emb(batch["c_ids"], batch["c_offsets"])  # [total_C, d_sem + d_syn]
        c_meta = batch["c_meta"]  # [total_C, 11] (indices 5..16 of fusion input)
        counts = batch["counts"]

        inv_sqrt_sem = 1.0 / math.sqrt(self.d_sem)
        inv_sqrt_syn = 1.0 / math.sqrt(self.d_syn)

        logits_list: list[torch.Tensor] = []
        offset = 0
        for b, k in enumerate(counts):
            cv = c_vecs[offset : offset + k]
            cm = c_meta[offset : offset + k]
            offset += k

            q_sem = q_vec[b, : self.d_sem]
            q_syn = q_vec[b, self.d_sem :]

            s_sem = (cv[:, : self.d_sem] @ q_sem) * inv_sqrt_sem
            s_syn = (cv[:, self.d_sem :] @ q_syn) * inv_sqrt_syn

            mean_sem = s_sem.mean()
            mean_syn = s_syn.mean()
            max_sem = s_sem.max()

            dot_feats = torch.stack(
                [s_sem, s_syn, s_sem - mean_sem, s_syn - mean_syn, s_sem - max_sem],
                dim=-1,
            )  # [k, 5]
            feat = torch.cat([dot_feats, cm], dim=-1)  # [k, 16]
            h = F.relu(self.f_fc1(feat))
            logits = self.f_fc2(h).squeeze(-1)  # [k]
            logits_list.append(logits)
        return logits_list


def preprocess_file(path: Path, ctx_buckets: int, cand_buckets: int) -> list[dict]:
    items = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            left = row["left"]
            gctx = row.get("global_context", [])
            reading = row["reading"]
            cands = row["cands"]
            target = row["target"]

            zones = extract_context_zones(left, gctx, ctx_buckets)
            rd = extract_query_reading_features(reading, None, ctx_buckets)
            q_bags = [zones[0], zones[1], zones[2], zones[3], rd]

            c_bags = []
            c_meta = []
            max_fp = max((float(c["fp"]) for c in cands), default=0.0)
            max_bi = max((float(c.get("bi", 0.0)) for c in cands), default=0.0)
            for c in cands:
                c_bags.append(extract_candidate_features(reading, c, cand_buckets))
                surf_len = min(len(c["s"]), 12) / 12.0
                fp = float(c["fp"])
                bi = float(c.get("bi", 0.0))
                # doc_repeat signal from left/global_context (len >= 2)
                doc_rep = 0.0
                if len(c["s"]) >= 2 and (c["s"] in left or any(c["s"] in g for g in gctx)):
                    doc_rep = 0.85
                c_meta.append(
                    [
                        float(c["dp"]),
                        fp,
                        fp - max_fp,
                        bi,
                        bi - max_bi,
                        float(c["oa"]),
                        float(c["eo"]),
                        float(c["sk"]),
                        float(c["pn"]),
                        surf_len,
                        0.0,  # mru_score (0 in offline training)
                        doc_rep,
                        float(c["ud"]),
                    ]
                )
            items.append(
                {
                    "q_bags": q_bags,
                    "c_bags": c_bags,
                    "c_meta": c_meta,
                    "target": target,
                }
            )
    return items


def collate(batch_items: list[dict], device: torch.device) -> dict:
    q_ids: list[int] = []
    q_offsets: list[int] = []
    c_ids: list[int] = []
    c_offsets: list[int] = []
    c_meta: list[list[float]] = []
    counts: list[int] = []
    targets: list[int] = []

    for it in batch_items:
        for bag in it["q_bags"]:
            q_offsets.append(len(q_ids))
            q_ids.extend(bag)
        counts.append(len(it["c_bags"]))
        targets.append(it["target"])
        for bag in it["c_bags"]:
            c_offsets.append(len(c_ids))
            c_ids.extend(bag)
        c_meta.extend(it["c_meta"])

    return {
        "bsz": len(batch_items),
        "q_ids": torch.tensor(q_ids, dtype=torch.long, device=device),
        "q_offsets": torch.tensor(q_offsets, dtype=torch.long, device=device),
        "c_ids": torch.tensor(c_ids, dtype=torch.long, device=device),
        "c_offsets": torch.tensor(c_offsets, dtype=torch.long, device=device),
        "c_meta": torch.tensor(c_meta, dtype=torch.float32, device=device),
        "counts": counts,
        "targets": targets,
    }


def quantize_rows_i8(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Per-row symmetric INT8 quantization
    max_abs = np.max(np.abs(weight), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(weight / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales


def export_szsk(model: SuzuriSkkReranker, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ctx_w = model.ctx_emb.weight.detach().cpu().numpy().astype(np.float32)
    cand_w = model.cand_emb.weight.detach().cpu().numpy().astype(np.float32)
    ctx_q, ctx_s = quantize_rows_i8(ctx_w)
    cand_q, cand_s = quantize_rows_i8(cand_w)

    with out_path.open("wb") as f:
        f.write(b"SZSK0002")
        f.write(
            struct.pack(
                "<7I",
                model.ctx_buckets,
                model.cand_buckets,
                model.d_ctx,
                model.d_q_hidden,
                model.d_sem,
                model.d_syn,
                model.d_fuse_hidden,
            )
        )
        f.write(ctx_q.tobytes())
        f.write(ctx_s.tobytes())
        f.write(cand_q.tobytes())
        f.write(cand_s.tobytes())

        for tensor in [
            model.q_fc1.weight,
            model.q_fc1.bias,
            model.q_fc2.weight,
            model.q_fc2.bias,
            model.f_fc1.weight,
            model.f_fc1.bias,
            model.f_fc2.weight,
            model.f_fc2.bias,
        ]:
            arr = tensor.detach().cpu().numpy().astype(np.float32)
            f.write(arr.tobytes())
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Exported SZSK0002 to {out_path} ({size_mb:.2f} MB)")


@torch.no_grad()
def evaluate(model: SuzuriSkkReranker, items: list[dict], device: torch.device) -> tuple[float, float]:
    model.eval()
    top1 = 0
    loss_sum = 0.0
    bs = 128
    for i in range(0, len(items), bs):
        batch = collate(items[i : i + bs], device)
        logits_list = model.forward_batch(batch)
        for logits, tgt in zip(logits_list, batch["targets"]):
            loss_sum += float(F.cross_entropy(logits.unsqueeze(0), torch.tensor([tgt], device=device)))
            if int(logits.argmax().item()) == tgt:
                top1 += 1
    n = max(len(items), 1)
    return 100.0 * top1 / n, loss_sum / n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, required=True, help="Rust dumped train JSONL")
    ap.add_argument("--val", type=Path, required=True, help="Rust dumped val JSONL")
    ap.add_argument("--out", type=Path, required=True, help="Output .szsk path")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--ctx-buckets", type=int, default=32768)
    ap.add_argument("--cand-buckets", type=int, default=32768)
    ap.add_argument("--d-ctx", type=int, default=64)
    ap.add_argument("--d-q-hidden", type=int, default=128)
    ap.add_argument("--d-sem", type=int, default=64)
    ap.add_argument("--d-syn", type=int, default=32)
    ap.add_argument("--d-fuse-hidden", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    t0 = time.time()
    train_items = preprocess_file(args.train, args.ctx_buckets, args.cand_buckets)
    val_items = preprocess_file(args.val, args.ctx_buckets, args.cand_buckets)
    print(f"Preprocessed train={len(train_items)} val={len(val_items)} in {time.time() - t0:.1f}s")

    model = SuzuriSkkReranker(
        ctx_buckets=args.ctx_buckets,
        cand_buckets=args.cand_buckets,
        d_ctx=args.d_ctx,
        d_q_hidden=args.d_q_hidden,
        d_sem=args.d_sem,
        d_syn=args.d_syn,
        d_fuse_hidden=args.d_fuse_hidden,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_val_acc = -1.0
    best_state = None

    for ep in range(1, args.epochs + 1):
        model.train()
        random.shuffle(train_items)
        tr_loss = 0.0
        tr_top1 = 0
        for i in range(0, len(train_items), args.batch_size):
            batch = collate(train_items[i : i + args.batch_size], device)
            opt.zero_grad()
            logits_list = model.forward_batch(batch)
            losses = [
                F.cross_entropy(logits.unsqueeze(0), torch.tensor([tgt], device=device))
                for logits, tgt in zip(logits_list, batch["targets"])
            ]
            loss = torch.stack(losses).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            tr_loss += float(loss.item()) * len(losses)
            for logits, tgt in zip(logits_list, batch["targets"]):
                if int(logits.argmax().item()) == tgt:
                    tr_top1 += 1
        sched.step()

        tr_acc = 100.0 * tr_top1 / max(len(train_items), 1)
        val_acc, val_loss = evaluate(model, val_items, device)
        print(
            f"Epoch {ep:02d}/{args.epochs} | train loss={tr_loss/len(train_items):.4f} acc={tr_acc:.2f}% | "
            f"val loss={val_loss:.4f} acc={val_acc:.2f}%"
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"Best val in-Oracle Top-1: {best_val_acc:.2f}%")
    export_szsk(model, args.out)


if __name__ == "__main__":
    main()
