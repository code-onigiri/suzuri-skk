#!/usr/bin/env python3
"""Build zero-sparsity 64-dim INT8 Japanese Semantic Table (`SZSM0001`) via `cl-nagoya/ruri-v3-310m` on Modal A100.

Encodes ~260,000 SKK words, verb stems (via dictionary base forms), and corpus content cues
using `cl-nagoya/ruri-v3-310m` (`トピック: <term>`), applies centered SVD/PCA 768 -> 64 with
mild whitening (s^-0.15) + L2-normalization + per-row INT8 quantization, and exports `SZSM0001` (~19 MB).
"""

from __future__ import annotations

import gzip
import struct
import time
from pathlib import Path

import modal

app = modal.App("suzuri-skk-sem-ruri")
vol = modal.Volume.from_name("suzuri-skk-vol", create_if_missing=True)

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch==2.6.0",
    "transformers>=4.48.0",
    "sentencepiece>=0.2.0",
    "accelerate>=1.2.0",
    "numpy>=2.0.0",
)


def fnv1a_surface_hash(s: str) -> int:
    """Exact match to Rust `freq::hash_surface` (NFKC ASCII fullwidth->halfwidth + FNV-1a 64)."""
    FNV_OFFSET = 0xCBF29CE484222325
    FNV_PRIME = 0x100000001B3
    MASK64 = (1 << 64) - 1
    h = FNV_OFFSET
    for ch in s:
        u = ord(ch)
        if 0xFF01 <= u <= 0xFF5E:
            ch = chr(u - 0xFEE0)
        for b in ch.encode("utf-8"):
            h ^= b
            h = (h * FNV_PRIME) & MASK64
    return 1 if h == 0 else h


@app.function(
    image=image,
    gpu="A100-80GB",
    memory=32768,
    volumes={"/data": vol},
    timeout=1800,
)
def build_sem_table_remote(
    vocab_name: str = "sem_vocab_v1.tsv.gz",
    out_name: str = "sem_ruri_v1.szsm",
    model_id: str = "cl-nagoya/ruri-v3-310m",
    dim: int = 64,
) -> bytes:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    t0 = time.time()
    print(f"Loading Japanese semantic encoder: {model_id}")
    tok = AutoTokenizer.from_pretrained(model_id)
    enc = AutoModel.from_pretrained(model_id, dtype=torch.bfloat16).cuda()
    enc.eval()
    print(f"Loaded {model_id} in {time.time()-t0:.1f}s")

    v_path = Path("/data") / vocab_name
    raw = gzip.decompress(v_path.read_bytes()).decode("utf-8") if v_path.suffix == ".gz" else v_path.read_text("utf-8")
    keys: list[str] = []
    texts: list[str] = []
    seen_h: set[int] = set()
    hashes: list[int] = []
    for line in raw.splitlines():
        if not line:
            continue
        k, v = line.split("\t", 1)
        h = fnv1a_surface_hash(k)
        if h in seen_h:
            continue
        seen_h.add(h)
        keys.append(k)
        hashes.append(h)
        texts.append(f"トピック: {v}")
    n = len(keys)
    print(f"Encoding {n:,} unique terms...")

    # Encode all terms in large sorted-length batches on A100-80GB
    order = sorted(range(n), key=lambda i: len(texts[i]))
    bsz = 2048
    embs = None
    with torch.inference_mode():
        for start in range(0, n, bsz):
            batch_idx = order[start : start + bsz]
            batch_txt = [texts[i] for i in batch_idx]
            inp = tok(batch_txt, padding=True, truncation=True, max_length=24, return_tensors="pt").to("cuda")
            out = enc(**inp)
            # Mean pooling over non-padding tokens
            mask = inp["attention_mask"].unsqueeze(-1).to(out.last_hidden_state.dtype)
            pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            pooled = F.normalize(pooled.float(), p=2, dim=-1).cpu().numpy().astype(np.float32)
            if embs is None:
                embs = np.empty((n, pooled.shape[1]), dtype=np.float32)
            embs[batch_idx] = pooled
            if (start // bsz) % 25 == 0 or start + bsz >= n:
                print(f"  encoded {min(start+bsz, n):,}/{n:,} ({time.time()-t0:.1f}s)")

    assert embs is not None
    # Sanity check raw 768d cosine similarity on classic hard homophone pairs
    key_to_idx = {k: i for i, k in enumerate(keys)}
    probes = [
        ("運動会", "校庭", "高低"),
        ("海岸", "高潮", "好調"),
        ("防御", "砲火", "放火"),
        ("監査", "期限", "機嫌"),
        ("寮", "退寮", "大量"),
        ("ギャラリー", "開館", "快感"),
        ("画像", "盗用", "登用"),
        ("猫", "鳴く", "泣く"),
        ("ギター", "弾く", "引く"),
        ("写真", "撮る", "取る"),
    ]
    print("=== Raw 768d Ruri-v3 semantic probes ===")
    for cue, pos, neg in probes:
        if cue in key_to_idx and pos in key_to_idx and neg in key_to_idx:
            sp = float(np.dot(embs[key_to_idx[cue]], embs[key_to_idx[pos]]))
            sn = float(np.dot(embs[key_to_idx[cue]], embs[key_to_idx[neg]]))
            print(f"  {cue} -> {pos}: {sp:+.3f} vs {neg}: {sn:+.3f} (diff={sp-sn:+.3f})")

    # Fit centered PCA 768 -> dim with mild whitening (s^-0.15) on GPU
    print(f"Fitting PCA {embs.shape[1]} -> {dim} on GPU...")
    x_gpu = torch.from_numpy(embs).cuda()
    mean_v = x_gpu.mean(dim=0, keepdim=True)
    xc = x_gpu - mean_v
    # Compute covariance matrix [D, D] -> exact symmetric eigendecomposition (instant!)
    cov = (xc.T @ xc) / float(n)
    eigvals, eigvecs = torch.linalg.eigh(cov)
    top_idx = torch.argsort(eigvals, descending=True)[:dim]
    proj = eigvecs[:, top_idx]  # [768, dim]
    vals = eigvals[top_idx].clamp(min=1e-6)
    # Mild whitening preserves top semantic directions while spreading variance cleanly across 64 dims
    w_proj = proj * (vals.pow(-0.15)).unsqueeze(0)
    z = xc @ w_proj
    z = F.normalize(z, p=2, dim=-1).cpu().numpy().astype(np.float32)

    print(f"=== Compressed {dim}d INT8-ready semantic probes ===")
    for cue, pos, neg in probes:
        if cue in key_to_idx and pos in key_to_idx and neg in key_to_idx:
            sp = float(np.dot(z[key_to_idx[cue]], z[key_to_idx[pos]]))
            sn = float(np.dot(z[key_to_idx[cue]], z[key_to_idx[neg]]))
            print(f"  {cue} -> {pos}: {sp:+.3f} vs {neg}: {sn:+.3f} (diff={sp-sn:+.3f})")

    # Per-row INT8 quantization
    max_abs = np.max(np.abs(z), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(z / scales[:, None]), -127, 127).astype(np.int8)
    hashes_np = np.array(hashes, dtype=np.uint64)

    blob = b"".join(
        [
            b"SZSM0001",
            struct.pack("<2I", n, dim),
            hashes_np.tobytes(),
            scales.tobytes(),
            q.tobytes(),
        ]
    )
    out_vol = Path("/data") / out_name
    out_vol.write_bytes(blob)
    vol.commit()
    print(f"Saved SZSM0001 -> {out_vol} ({len(blob)/(1024*1024):.2f} MB) in {time.time()-t0:.1f}s")
    return blob


@app.local_entrypoint()
def main(
    vocab_name: str = "sem_vocab_v1.tsv.gz",
    out: str = "artifacts/sem_ruri_v1.szsm",
    model_id: str = "cl-nagoya/ruri-v3-310m",
    dim: int = 64,
) -> None:
    blob = build_sem_table_remote.remote(
        vocab_name=vocab_name,
        out_name=Path(out).name,
        model_id=model_id,
        dim=dim,
    )
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)
    print(f"Downloaded SZSM0001 to {out_path} ({len(blob)/(1024*1024):.2f} MB)")
