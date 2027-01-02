#!/usr/bin/env python3
"""Modal GPU trainer for production v12 SZSK0010 reranker.

Two-stage pipeline cached on Modal Volume `suzuri-skk-v12-vol`:
  1. Score packed Japanese SZTR0008 shards with `sbintuitions/sarashina2.2-3b`
     using prefix-KV-cache batching (cached per shard in `/vol/teacher/*.npz`).
  2. Verify Rust-vs-PyTorch runtime logit parity on `parity.sztr`/`parity.scores`,
     then run the v12 student distillation sweep warm-started from `skk_reranker_v11.szsk`.

Usage:
    # Upload shards built by train/build_v12_data.py + base model:
    modal run train/modal_train_v12.py --upload-dir /tmp/v12_work/shards \
        --base-model ~/.local/share/suzuri-ime/skk_reranker_v11.szsk \
        --download-dir /tmp/v12_work/checkpoints
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import time
from pathlib import Path

import modal

APP_NAME = "suzuri-skk-v12"
VOLUME_NAME = "suzuri-skk-v12-vol"
TEACHER = "sbintuitions/sarashina2.2-3b"
TEACHER_SHARDS = ("wiki", "speech", "general", "games", "hiragana_ctx")
ALL_SHARDS = (*TEACHER_SHARDS, "hiragana_contrast", "bilingual")

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.6.0",
        "numpy>=2.0.0,<2.3",
        "transformers==4.57.6",
        "accelerate>=1.0.0",
        "sentencepiece",
        "protobuf",
    )
    .add_local_file(
        Path(__file__).resolve().parent / "train_v12_local.py",
        remote_path="/root/train_v12_local.py",
    )
    .add_local_file(
        Path(__file__).resolve().parent / "kaggle_distill_szsk0010.py",
        remote_path="/root/kaggle_distill_szsk0010.py",
    )
)


@dataclasses.dataclass(frozen=True)
class SweepRun:
    name: str
    alpha: float
    temperature: float
    lr: float
    emb_lr: float
    anchor_l2: float
    epochs: int
    shard_repeats: dict[str, int]
    cosine_decay: bool = True
    hira_alpha: float | None = None
    games_alpha: float | None = None
    v11_kl_wiki: float = 0.0
    v11_kl_other: float = 0.0
    v11_kl_temp: float = 2.0


V12_PROD_SWEEP: tuple[SweepRun, ...] = (
    SweepRun(
        name="v12_a05_lr1e4_h1",
        alpha=0.5,
        temperature=2.0,
        lr=1.0e-4,
        emb_lr=1.0e-4,
        anchor_l2=1.0e-3,
        epochs=3,
        shard_repeats={"wiki": 1, "speech": 1, "general": 1, "games": 3, "hiragana_ctx": 1, "bilingual": 2},
    ),
    SweepRun(
        name="v12_a06_lr1e4_h2",
        alpha=0.6,
        temperature=2.0,
        lr=1.0e-4,
        emb_lr=1.0e-4,
        anchor_l2=1.0e-3,
        epochs=3,
        shard_repeats={"wiki": 1, "speech": 1, "general": 1, "games": 3, "hiragana_ctx": 2, "bilingual": 2},
    ),
    SweepRun(
        name="v12_a05_lr1e4_emb5e5_h2",
        alpha=0.5,
        temperature=2.0,
        lr=1.0e-4,
        emb_lr=5.0e-5,
        anchor_l2=1.0e-3,
        epochs=3,
        shard_repeats={"wiki": 1, "speech": 1, "general": 1, "games": 4, "hiragana_ctx": 2, "bilingual": 3},
    ),
    SweepRun(
        name="v12_a07_lr1e4_h2",
        alpha=0.7,
        temperature=2.0,
        lr=1.0e-4,
        emb_lr=1.0e-4,
        anchor_l2=1.0e-3,
        epochs=3,
        shard_repeats={"wiki": 1, "speech": 1, "general": 1, "games": 3, "hiragana_ctx": 2, "bilingual": 2},
    ),
    SweepRun(
        name="v12_a05_lr15e5_emb7e5_anc2e3_h2",
        alpha=0.5,
        temperature=2.0,
        lr=1.5e-4,
        emb_lr=7.0e-5,
        anchor_l2=2.0e-3,
        epochs=3,
        shard_repeats={"wiki": 1, "speech": 1, "general": 1, "games": 4, "hiragana_ctx": 2, "bilingual": 3},
    ),
    SweepRun(
        name="v12_a05_lr1e4_emb8e5_h3_ha02",
        alpha=0.5,
        temperature=2.0,
        lr=1.0e-4,
        emb_lr=8.0e-5,
        anchor_l2=1.0e-3,
        epochs=3,
        shard_repeats={"wiki": 1, "speech": 1, "general": 1, "games": 4, "hiragana_ctx": 3, "bilingual": 3},
        hira_alpha=0.2,
    ),
    # Round 2: v11 base-model logit anchoring on prose + dedicated hard-labeled hiragana_contrast & games
    SweepRun(
        name="r2_v11kl030_a040_hc4",
        alpha=0.40,
        temperature=2.0,
        lr=1.0e-4,
        emb_lr=8.0e-5,
        anchor_l2=2.0e-3,
        epochs=3,
        shard_repeats={"wiki": 1, "speech": 1, "general": 1, "games": 5, "hiragana_ctx": 1, "hiragana_contrast": 4, "bilingual": 3},
        games_alpha=0.0,
        v11_kl_wiki=0.30,
    ),
    SweepRun(
        name="r2_v11kl050_a040_hc4",
        alpha=0.40,
        temperature=2.0,
        lr=1.0e-4,
        emb_lr=8.0e-5,
        anchor_l2=2.0e-3,
        epochs=3,
        shard_repeats={"wiki": 1, "speech": 1, "general": 1, "games": 5, "hiragana_ctx": 1, "hiragana_contrast": 4, "bilingual": 3},
        games_alpha=0.0,
        v11_kl_wiki=0.50,
        v11_kl_other=0.10,
    ),
    SweepRun(
        name="r2_v11kl030_a050_hc5",
        alpha=0.50,
        temperature=2.0,
        lr=1.2e-4,
        emb_lr=8.0e-5,
        anchor_l2=2.0e-3,
        epochs=3,
        shard_repeats={"wiki": 1, "speech": 1, "general": 1, "games": 6, "hiragana_ctx": 1, "hiragana_contrast": 5, "bilingual": 3},
        games_alpha=0.0,
        v11_kl_wiki=0.30,
    ),
    SweepRun(
        name="r2_v11kl060_a035_hc5",
        alpha=0.35,
        temperature=2.0,
        lr=1.0e-4,
        emb_lr=8.0e-5,
        anchor_l2=3.0e-3,
        epochs=3,
        shard_repeats={"wiki": 1, "speech": 1, "general": 1, "games": 6, "hiragana_ctx": 1, "hiragana_contrast": 5, "bilingual": 4},
        games_alpha=0.0,
        v11_kl_wiki=0.60,
        v11_kl_other=0.15,
    ),
    SweepRun(
        name="r2_v11kl040_a045_hc6_lr12",
        alpha=0.45,
        temperature=2.0,
        lr=1.2e-4,
        emb_lr=1.0e-4,
        anchor_l2=2.0e-3,
        epochs=3,
        shard_repeats={"wiki": 1, "speech": 1, "general": 1, "games": 6, "hiragana_ctx": 1, "hiragana_contrast": 6, "bilingual": 3},
        games_alpha=0.0,
        v11_kl_wiki=0.40,
        v11_kl_other=0.05,
    ),
    SweepRun(
        name="r2_v11kl020_a050_hc4_lr15",
        alpha=0.50,
        temperature=2.0,
        lr=1.5e-4,
        emb_lr=8.0e-5,
        anchor_l2=2.0e-3,
        epochs=3,
        shard_repeats={"wiki": 1, "speech": 1, "general": 1, "games": 6, "hiragana_ctx": 1, "hiragana_contrast": 4, "bilingual": 3},
        games_alpha=0.0,
        v11_kl_wiki=0.20,
    ),
    # Round 3: wiki-only v11 KL anchoring (v11_kl_other=0.0) + stronger hiragana_contrast & emb_lr
    SweepRun(
        name="r3_w045_a045_hc7_lr12",
        alpha=0.45,
        temperature=2.0,
        lr=1.2e-4,
        emb_lr=1.0e-4,
        anchor_l2=2.0e-3,
        epochs=3,
        shard_repeats={"wiki": 1, "speech": 1, "general": 1, "games": 6, "hiragana_ctx": 1, "hiragana_contrast": 7, "bilingual": 3},
        games_alpha=0.0,
        v11_kl_wiki=0.45,
    ),
    SweepRun(
        name="r3_w055_a045_hc8_lr12",
        alpha=0.45,
        temperature=2.0,
        lr=1.2e-4,
        emb_lr=1.1e-4,
        anchor_l2=2.0e-3,
        epochs=3,
        shard_repeats={"wiki": 1, "speech": 1, "general": 1, "games": 6, "hiragana_ctx": 1, "hiragana_contrast": 8, "bilingual": 3},
        games_alpha=0.0,
        v11_kl_wiki=0.55,
    ),
    SweepRun(
        name="r3_w045_a050_hc8_lr14",
        alpha=0.50,
        temperature=2.0,
        lr=1.4e-4,
        emb_lr=1.0e-4,
        anchor_l2=2.0e-3,
        epochs=3,
        shard_repeats={"wiki": 1, "speech": 1, "general": 1, "games": 6, "hiragana_ctx": 1, "hiragana_contrast": 8, "bilingual": 3},
        games_alpha=0.0,
        v11_kl_wiki=0.45,
    ),
    SweepRun(
        name="r3_w060_a050_hc9_lr13",
        alpha=0.50,
        temperature=2.0,
        lr=1.3e-4,
        emb_lr=1.1e-4,
        anchor_l2=2.0e-3,
        epochs=3,
        shard_repeats={"wiki": 1, "speech": 1, "general": 1, "games": 6, "hiragana_ctx": 1, "hiragana_contrast": 9, "bilingual": 3},
        games_alpha=0.0,
        v11_kl_wiki=0.60,
    ),
)


@app.function(
    image=image,
    gpu="A100-40GB",
    memory=32768,
    volumes={"/vol": vol},
    timeout=2400,
)
def score_teacher_remote(shards: list[str], force: bool = False, chunk_size: int = 512) -> dict:
    import os
    import sys

    os.environ["HF_HOME"] = "/vol/hf_cache"
    sys.path.insert(0, "/root")

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from kaggle_distill_szsk0010 import score_token_lists, tokenize_candidates

    vol.reload()
    shard_dir = Path("/vol/shards")
    out_dir = Path("/vol/teacher")
    out_dir.mkdir(parents=True, exist_ok=True)

    def _sha256(p: Path) -> str:
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    shard_hashes = {s: _sha256(shard_dir / f"{s}.teacher.jsonl") for s in shards}

    def _cache_valid(s: str) -> bool:
        p = out_dir / f"{s}.npz"
        if not p.exists():
            return False
        try:
            with np.load(p) as z:
                return "teacher_sha256" in z and str(z["teacher_sha256"].item()) == shard_hashes[s]
        except Exception:
            return False

    todo = [s for s in shards if force or not _cache_valid(s)]
    if not todo:
        print("All teacher shards already cached (hash-verified):", shards, flush=True)
        return {"cached": shards}

    device = torch.device("cuda")
    print(f"Loading teacher {TEACHER} on {torch.cuda.get_device_name(device)} (bf16)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(TEACHER, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        TEACHER, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device).eval()
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    assert tokenizer.bos_token_id is not None and pad is not None

    summary = {}
    for shard in todo:
        t0 = time.monotonic()
        with (shard_dir / f"{shard}.teacher.jsonl").open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        widths = np.array([len(r["c"]) for r in rows], dtype=np.int32)
        width = int(widths.max())
        scores = np.full((len(rows), width), np.nan, dtype=np.float16)
        last = t0
        for off in range(0, len(rows), chunk_size):
            chunk = rows[off : off + chunk_size]
            lists = tokenize_candidates(tokenizer, chunk)
            vals = score_token_lists(model, lists, pad, device, prefill_size=64, suffix_size=256)
            for j, row_scores in enumerate(vals):
                vec = np.asarray(row_scores, dtype=np.float32)
                if not np.isfinite(vec).all():
                    raise RuntimeError(f"Non-finite teacher score in {shard} row {chunk[j]['i']}")
                scores[off + j, : len(vec)] = vec - vec.max()
            now = time.monotonic()
            done = off + len(chunk)
            if now - last >= 15 or done == len(rows):
                rate = done / max(now - t0, 1e-3)
                print(
                    f"[teacher] {shard}: {done:,}/{len(rows):,} ({rate:.1f} rows/s, ETA {(len(rows)-done)/rate:.0f}s)",
                    flush=True,
                )
                last = now
        indices = np.array([r["i"] for r in rows], dtype=np.int32)
        np.savez_compressed(
            out_dir / f"{shard}.npz",
            ex_indices=indices,
            teacher_scores=scores,
            teacher_sha256=np.array(shard_hashes[shard]),
        )
        vol.commit()
        elapsed = time.monotonic() - t0
        summary[shard] = {"rows": len(rows), "candidates": int(widths.sum()), "seconds": round(elapsed, 1)}
        print(f"[teacher] saved {shard}.npz in {elapsed:.1f}s", flush=True)
    return summary


@app.function(
    image=image,
    gpu="A100-40GB",
    memory=32768,
    volumes={"/vol": vol},
    timeout=2400,
)
def train_sweep_remote(
    run_names: list[str] | None = None,
    batch_size: int = 1024,
    seed: int = 20261229,
) -> dict:
    import sys

    sys.path.insert(0, "/root")
    import numpy as np
    import torch

    from kaggle_distill_szsk0010 import distill_loss, load_teacher
    from train_v12_local import PackedDataset, export, warm_start

    vol.reload()
    shard_dir = Path("/vol/shards")
    teacher_dir = Path("/vol/teacher")
    ckpt_root = Path("/vol/checkpoints")
    ckpt_root.mkdir(parents=True, exist_ok=True)
    base_path = shard_dir / "skk_reranker_v11.szsk"
    device = torch.device("cuda")

    # Stage 0: Verify Rust vs PyTorch runtime parity before training
    parity_sztr = shard_dir / "parity.sztr"
    parity_scores = shard_dir / "parity.scores"
    if parity_sztr.exists() and parity_scores.exists():
        pds = PackedDataset(parity_sztr)
        rust_scores = np.fromfile(parity_scores, dtype="<f4")
        pmodel = warm_start(base_path).to(device).eval()
        with torch.no_grad():
            k, (*inputs, _) = pds.batch(np.arange(len(pds)), device)
            logits = pmodel(k, *inputs).cpu().numpy()
        py_scores = np.concatenate([logits[i, : pds.counts[i]] for i in range(len(pds))])
        max_diff = float(np.abs(py_scores - rust_scores).max())
        mean_diff = float(np.abs(py_scores - rust_scores).mean())
        print(f"[parity] {len(pds)} rows / {len(rust_scores)} cands: max_abs_diff={max_diff:.6f}, mean_abs_diff={mean_diff:.6f}", flush=True)
        if max_diff > 5e-3:
            raise RuntimeError(f"Rust vs PyTorch parity check failed: max_abs_diff={max_diff}")
        del pmodel

    datasets = {
        name: PackedDataset(shard_dir / f"{name}.sztr")
        for name in ALL_SHARDS
        if (shard_dir / f"{name}.sztr").exists()
    }
    teachers = {
        name: load_teacher(teacher_dir / f"{name}.npz", ds) if name in TEACHER_SHARDS else None
        for name, ds in datasets.items()
    }
    for name in TEACHER_SHARDS:
        if teachers.get(name) is None:
            raise RuntimeError(f"Missing teacher logits for {name}")
    print("Loaded shards:", {k: len(v) for k, v in datasets.items()}, flush=True)

    base_model_ref = warm_start(base_path).to(device).eval()
    for p in base_model_ref.parameters():
        p.requires_grad_(False)

    selected = [r for r in V12_PROD_SWEEP if run_names is None or r.name in run_names]
    all_metrics = {}
    for run in selected:
        print(f"\n=== Starting {run.name}: {run} ===", flush=True)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = warm_start(base_path).to(device)
        params = list(model.parameters())
        anchors = [p.detach().clone() for p in params]

        embeddings = [model.ctx_emb.weight, model.cand_emb.weight, model.ctx_sal_raw]
        embedding_ids = {id(p) for p in embeddings}
        optim_params = [
            {"params": embeddings, "lr": run.emb_lr},
            {"params": [p for p in params if id(p) not in embedding_ids], "lr": run.lr},
        ]
        optimizer = torch.optim.AdamW(optim_params, weight_decay=0.0)

        # Pre-count total steps for cosine decay
        total_steps = 0
        for name, ds in datasets.items():
            rep = run.shard_repeats.get(name, 0)
            total_steps += rep * math.ceil(len(ds) / batch_size)
        total_steps *= run.epochs

        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(total_steps, 1), eta_min=run.lr * 0.1)
            if run.cosine_decay
            else None
        )

        out_dir = ckpt_root / run.name
        out_dir.mkdir(parents=True, exist_ok=True)
        metrics = []
        for epoch in range(1, run.epochs + 1):
            t0 = time.monotonic()
            jobs = []
            for name, ds in datasets.items():
                rep = run.shard_repeats.get(name, 0)
                for _ in range(rep):
                    order = rng.permutation(len(ds))
                    jobs.extend((name, order[i : i + batch_size]) for i in range(0, len(order), batch_size))
            rng.shuffle(jobs)
            examples = teacher_examples = 0
            sums = torch.zeros(6, device=device)
            for name, idx in jobs:
                k, (*inputs, target) = datasets[name].batch(idx, device)
                logits = model(k, *inputs)
                soft = teachers[name]
                soft = torch.from_numpy(soft[idx, :k]).to(device) if soft is not None else None
                eff_alpha = run.alpha
                if name == "hiragana_ctx" and run.hira_alpha is not None:
                    eff_alpha = run.hira_alpha
                elif name == "games" and run.games_alpha is not None:
                    eff_alpha = run.games_alpha
                counts = inputs[-1]
                loss, ce, margin, kl, n_kl = distill_loss(
                    logits, target, counts, soft, eff_alpha, run.temperature
                )
                v11_beta = (
                    run.v11_kl_wiki
                    if name == "wiki"
                    else (run.v11_kl_other if name in ("speech", "general") else 0.0)
                )
                if v11_beta > 0.0:
                    with torch.no_grad():
                        base_logits = base_model_ref(k, *inputs)
                    cand_mask = torch.arange(k, device=device)[None, :] < counts[:, None]
                    t_v11 = run.v11_kl_temp
                    b_scaled = base_logits.masked_fill(~cand_mask, -1e9) / t_v11
                    s_scaled = logits.masked_fill(~cand_mask, -1e9) / t_v11
                    v11_kl = (
                        (torch.softmax(b_scaled, dim=1) * (torch.log_softmax(b_scaled, dim=1) - torch.log_softmax(s_scaled, dim=1)))
                        .masked_fill(~cand_mask, 0.0)
                        .sum(dim=1)
                        .mean()
                        * (t_v11 * t_v11)
                    )
                    loss = loss + v11_beta * v11_kl
                drift = sum((p - initial).square().mean() for p, initial in zip(params, anchors, strict=True))
                loss = loss + 0.22 * margin + run.anchor_l2 * drift
                if not torch.isfinite(loss).item():
                    raise RuntimeError(f"Non-finite loss in {run.name} epoch {epoch} shard {name}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 2.0, error_if_nonfinite=True)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                n = len(idx)
                examples += n
                teacher_examples += n_kl
                sums += torch.stack(
                    (
                        loss.detach() * n,
                        ce.detach() * n,
                        margin.detach() * n,
                        kl.detach() * n_kl,
                        drift.detach() * n,
                        (logits.argmax(1) == target).sum(),
                    )
                )
            loss_v, ce_v, margin_v, kl_v, drift_v, correct_v = sums.tolist()
            row = {
                "epoch": epoch,
                "samples": examples,
                "teacher_samples": teacher_examples,
                "loss": round(loss_v / examples, 5),
                "ce": round(ce_v / examples, 5),
                "margin": round(margin_v / examples, 5),
                "kl": round(kl_v / max(teacher_examples, 1), 5),
                "anchor": round(drift_v / examples, 6),
                "top1": round(100.0 * correct_v / examples, 3),
                "seconds": round(time.monotonic() - t0, 1),
            }
            export(model, out_dir / f"epoch-{epoch:02d}.szsk")
            metrics.append(row)
            (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
            print(f"[{run.name}] {json.dumps(row)}", flush=True)
        vol.commit()
        all_metrics[run.name] = metrics
        del model
    return all_metrics


@app.local_entrypoint()
def main(
    upload_dir: str = "",
    base_model: str = "",
    download_dir: str = "",
    runs: str = "",
    skip_teacher: bool = False,
    force_teacher: bool = False,
    batch_size: int = 1024,
):
    if upload_dir:
        src = Path(upload_dir)
        uploads: list[tuple[Path, str]] = []
        for s in ALL_SHARDS:
            p = src / f"{s}.sztr"
            uploads.append((p, f"shards/{p.name}"))
        for s in TEACHER_SHARDS:
            p = src / f"{s}.teacher.jsonl"
            uploads.append((p, f"shards/{p.name}"))
        for extra in ("parity.sztr", "parity.scores"):
            p = src / extra
            if p.exists():
                uploads.append((p, f"shards/{p.name}"))
        if base_model:
            uploads.append((Path(base_model), "shards/skk_reranker_v11.szsk"))
        print(f"Uploading {len(uploads)} files to Modal volume {VOLUME_NAME}:/shards/ ...")
        with vol.batch_upload(force=True) as batch:
            for local_p, remote_p in uploads:
                batch.put_file(str(local_p), remote_p)
        print("Upload complete.")

    if not skip_teacher:
        t_res = score_teacher_remote.remote(list(TEACHER_SHARDS), force=force_teacher)
        print("Teacher scoring result:", json.dumps(t_res, indent=2))

    run_list = [r.strip() for r in runs.split(",") if r.strip()] or None
    s_res = train_sweep_remote.remote(run_names=run_list, batch_size=batch_size)
    print("Student sweep summary:", json.dumps(s_res, indent=2))

    if download_dir:
        dst = Path(download_dir)
        dst.mkdir(parents=True, exist_ok=True)
        selected = [r.name for r in V12_PROD_SWEEP if run_list is None or r.name in run_list]
        for rname in selected:
            rdir = dst / rname
            rdir.mkdir(parents=True, exist_ok=True)
            for ep in (2, 3):
                remote_p = f"checkpoints/{rname}/epoch-{ep:02d}.szsk"
                local_p = rdir / f"epoch-{ep:02d}.szsk"
                data = b"".join(vol.read_file(remote_p))
                local_p.write_bytes(data)
            mdata = b"".join(vol.read_file(f"checkpoints/{rname}/metrics.json"))
            (rdir / "metrics.json").write_bytes(mdata)
            print(f"Downloaded {rname} (epoch-02, epoch-03)")
