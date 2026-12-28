#!/usr/bin/env python3
"""Read and write `SZSK0009` rerankers (the layout of suzuri-ime's `model.rs`).

Weights are keyed like the `state_dict` of the student in `modal_train_v11.py`,
so a trained model can be loaded back for warm-starting. Embeddings are
dequantized on load and re-quantized per row on save.

    python3 train/szsk.py IN.szsk OUT.szsk   # load -> save round trip
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np

MAGIC = b"SZSK0009"
FUSION_IN_DIM = 52
DIM_NAMES = ("ctx_buckets", "cand_buckets", "d_ctx", "d_q_hidden", "d_sem", "d_syn", "d_fuse_hidden")


def _dense_layout(dims: dict) -> list[tuple[str, tuple[int, ...]]]:
    d_ctx, d_qh, d_sem, d_fuse = (dims[k] for k in ("d_ctx", "d_q_hidden", "d_sem", "d_fuse_hidden"))
    d_cand = d_sem + dims["d_syn"]
    return [
        ("near_slot_w", (4,)),
        ("far_slot_w", (4,)),
        ("q_fc1.weight", (d_qh, 3 * d_ctx)),
        ("q_fc1.bias", (d_qh,)),
        ("q_fc2.weight", (d_cand, d_qh)),
        ("q_fc2.bias", (d_cand,)),
        ("slot_proj.weight", (d_sem, d_ctx)),
        ("slot_proj.bias", (d_sem,)),
        ("film_proj.weight", (d_sem, d_ctx)),
        ("film_proj.bias", (d_sem,)),
        ("f_skip", (FUSION_IN_DIM,)),
        ("f_fc1.weight", (d_fuse, FUSION_IN_DIM)),
        ("f_fc1.bias", (d_fuse,)),
        ("f_fc2.weight", (1, d_fuse)),
        ("f_fc2.bias", (1,)),
    ]


def quantize_rows(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    max_abs = np.max(np.abs(w), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(w / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales


def load(path: Path | str) -> tuple[dict, dict[str, np.ndarray]]:
    """Return (dims, weights); `ctx_sal_raw` is the pre-softplus salience."""
    buf = Path(path).read_bytes()
    if buf[:8] != MAGIC:
        raise ValueError(f"not an SZSK0009 file: magic {buf[:8]!r}")
    dims = dict(zip(DIM_NAMES, struct.unpack_from("<7I", buf, 8)))
    off = 8 + 7 * 4

    def take(dtype, shape: tuple[int, ...]) -> np.ndarray:
        nonlocal off
        arr = np.frombuffer(buf, dtype=dtype, count=int(np.prod(shape)), offset=off).reshape(shape)
        off += arr.nbytes
        return arr

    def embedding(rows: int, dim: int) -> tuple[np.ndarray, np.ndarray]:
        return take(np.int8, (rows, dim)), take("<f4", (rows,))

    weights: dict[str, np.ndarray] = {}
    q, scales = embedding(dims["ctx_buckets"], dims["d_ctx"])
    weights["ctx_emb.weight"] = q.astype(np.float32) * scales[:, None]
    sal = take("<f4", (dims["ctx_buckets"],)).astype(np.float64)
    weights["ctx_sal_raw"] = (sal + np.log(-np.expm1(-sal))).astype(np.float32)
    q, scales = embedding(dims["cand_buckets"], dims["d_sem"] + dims["d_syn"])
    weights["cand_emb.weight"] = q.astype(np.float32) * scales[:, None]
    for name, shape in _dense_layout(dims):
        weights[name] = take("<f4", shape).astype(np.float32)
    if off != len(buf):
        raise ValueError(f"{len(buf) - off} unread bytes at the end of {path}")
    return dims, weights


def save(path: Path | str, dims: dict, weights: dict[str, np.ndarray]) -> None:
    """Write `weights` (numpy arrays or anything `np.asarray` accepts, on CPU)."""

    def f32(name: str, shape: tuple[int, ...]) -> np.ndarray:
        arr = np.asarray(weights[name], dtype=np.float32)
        if arr.shape != shape:
            raise ValueError(f"{name}: shape {arr.shape}, expected {shape}")
        return arr

    ctx = f32("ctx_emb.weight", (dims["ctx_buckets"], dims["d_ctx"]))
    cand = f32("cand_emb.weight", (dims["cand_buckets"], dims["d_sem"] + dims["d_syn"]))
    sal_raw = f32("ctx_sal_raw", (dims["ctx_buckets"],)).astype(np.float64)
    ctx_q, ctx_s = quantize_rows(ctx)
    cand_q, cand_s = quantize_rows(cand)
    chunks = [
        MAGIC,
        struct.pack("<7I", *(dims[k] for k in DIM_NAMES)),
        ctx_q.tobytes(),
        ctx_s.tobytes(),
        np.logaddexp(0.0, sal_raw).astype("<f4").tobytes(),
        cand_q.tobytes(),
        cand_s.tobytes(),
    ]
    chunks += [f32(name, shape).astype("<f4").tobytes() for name, shape in _dense_layout(dims)]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(chunks))


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    dims, weights = load(sys.argv[1])
    save(sys.argv[2], dims, weights)
    print(dims)


if __name__ == "__main__":
    main()
