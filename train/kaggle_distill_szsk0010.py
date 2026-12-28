#!/usr/bin/env python3
"""Score packed Japanese candidate lists with Sarashina, then distill SZSK0010."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from importlib import metadata
import json
import logging
import multiprocessing as mp
from multiprocessing.connection import wait
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from train_v12_local import PackedDataset, export, warm_start


TEACHER = "sbintuitions/sarashina2.2-3b"
TRANSFORMERS_VERSION = "4.57.6"
TEACHER_SHARDS = ("speech", "general", "games")
ALL_SHARDS = (*TEACHER_SHARDS, "bilingual")
BASES = {"v11": "skk_reranker_v11.szsk", "epoch-02": "epoch-02.szsk"}
LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Run:
    name: str
    base: str
    alpha: float
    temperature: float
    lr: float
    anchor_l2: float
    epochs: int
    emb_lr: float | None = None
    shard_repeats: dict[str, int] | None = None


LEGACY_SWEEP = (
    Run("v11_a05_t2_lr1e4", "v11", 0.5, 2, 1e-4, 1e-3, 3),
    Run("v11_a07_t2_lr1e4", "v11", 0.7, 2, 1e-4, 1e-3, 3),
    Run("v11_a05_t2_lr5e5_anc5e3", "v11", 0.5, 2, 5e-5, 5e-3, 3),
    Run("ep02_a05_t2_lr5e5", "epoch-02", 0.5, 2, 5e-5, 2e-3, 2),
    Run("ep02_a07_t2_lr3e5_anc5e3", "epoch-02", 0.7, 2, 3e-5, 5e-3, 2),
)

V12_COMBINED_SWEEP = (
    Run("rf_a05_t2_lr1e4_rep1", "v11", 0.5, 2, 1e-4, 1e-3, 3,
        emb_lr=1e-4, shard_repeats={"speech": 1, "general": 1, "games": 1, "bilingual": 1}),
    Run("rf_a07_t2_lr1e4_rep1", "v11", 0.7, 2, 1e-4, 1e-3, 3,
        emb_lr=1e-4, shard_repeats={"speech": 1, "general": 1, "games": 1, "bilingual": 1}),
    Run("rf_a05_t2_lr1e4_emb5e5_rep_g3b2", "v11", 0.5, 2, 1e-4, 1e-3, 3,
        emb_lr=5e-5, shard_repeats={"speech": 1, "general": 1, "games": 3, "bilingual": 2}),
    Run("rf_a07_t2_lr1e4_emb5e5_rep_g3b2", "v11", 0.7, 2, 1e-4, 1e-3, 3,
        emb_lr=5e-5, shard_repeats={"speech": 1, "general": 1, "games": 3, "bilingual": 2}),
    Run("rf_a05_t2_lr7e5_emb3e5_anc3e3_rep_g2b2", "v11", 0.5, 2, 7e-5, 3e-3, 3,
        emb_lr=3e-5, shard_repeats={"speech": 1, "general": 1, "games": 2, "bilingual": 2}),
    Run("rf_a06_t2_lr15e5_emb5e5_anc2e3_rep_g3b2", "v11", 0.6, 2, 1.5e-4, 2e-3, 3,
        emb_lr=5e-5, shard_repeats={"speech": 1, "general": 1, "games": 3, "bilingual": 2}),
)

SWEEPS = {"v12_combined": V12_COMBINED_SWEEP, "legacy": LEGACY_SWEEP}


def setup_logging(path):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=[
        logging.StreamHandler(), logging.FileHandler(path, encoding="utf-8"),
    ], force=True)


def common_prefix(sequences):
    limit = min(map(len, sequences)) - 1
    for i, tokens in enumerate(zip(*sequences)):
        if i == limit or any(t != tokens[0] for t in tokens[1:]):
            return i
    return limit


@torch.inference_mode()
def score_token_lists(model, lists, pad, device, prefill_size=32, suffix_size=128):
    from transformers.cache_utils import DynamicCache

    prefix_lengths = [common_prefix(sequences) for sequences in lists]
    if any(n < 1 for n in prefix_lengths):
        raise ValueError("Each candidate list must share a BOS token and have a continuation")
    results = [[0.0] * len(seqs) for seqs in lists]
    order = sorted(range(len(lists)), key=prefix_lengths.__getitem__)
    for start in range(0, len(order), prefill_size):
        group = order[start:start + prefill_size]
        width = max(prefix_lengths[row] for row in group)
        input_ids = torch.full((len(group), width), pad, dtype=torch.long)
        mask = torch.zeros_like(input_ids)
        first_batch, first_token, suffix = [], [], []
        for i, row in enumerate(group):
            n = prefix_lengths[row]
            input_ids[i, -n:] = torch.tensor(lists[row][0][:n])
            mask[i, -n:] = 1
            for j, seq in enumerate(lists[row]):
                first_batch.append(i)
                first_token.append(seq[n])
                if len(seq) > n + 1:
                    suffix.append((i, row, j, seq[n:-1], seq[n + 1:]))
        input_ids, mask = input_ids.to(device), mask.to(device)
        prefill = model.model(input_ids=input_ids, attention_mask=mask,
                              position_ids=(mask.cumsum(1) - 1).clamp_min(0), use_cache=True)
        logits = model.lm_head(prefill.last_hidden_state[:, -1]).float()
        first_batch = torch.tensor(first_batch, device=device)
        first_token = torch.tensor(first_token, device=device)
        first = (logits[first_batch, first_token] - logits.logsumexp(1)[first_batch]).tolist()
        offset = 0
        for row in group:
            k = len(results[row])
            results[row][:] = first[offset:offset + k]
            offset += k

        suffix.sort(key=lambda item: len(item[3]))
        for s in range(0, len(suffix), suffix_size):
            jobs = suffix[s:s + suffix_size]
            length = max(len(job[3]) for job in jobs)
            inputs = torch.full((len(jobs), length), pad, dtype=torch.long)
            valid = torch.zeros_like(inputs, dtype=torch.bool)
            targets = torch.full_like(inputs, pad)
            for i, (_, _, _, ids, expected) in enumerate(jobs):
                inputs[i, :len(ids)] = torch.tensor(ids)
                targets[i, :len(ids)] = torch.tensor(expected)
                valid[i, :len(ids)] = True
            source = torch.tensor([job[0] for job in jobs], device=device)
            positions = torch.arange(length, device=device)
            prompt_mask = mask.index_select(0, source)
            valid = valid.to(device)
            cache = DynamicCache.from_legacy_cache(tuple(
                (key.index_select(0, source), value.index_select(0, source))
                for key, value in prefill.past_key_values.to_legacy_cache()
            ))
            states = model.model(input_ids=inputs.to(device),
                                 attention_mask=torch.cat((prompt_mask, valid.long()), dim=1),
                                 position_ids=prompt_mask.sum(1, keepdim=True) + positions,
                                 cache_position=positions + width, past_key_values=cache,
                                 use_cache=True).last_hidden_state[valid]
            next_ids = targets.to(device)[valid]
            log_probs = []
            for block, block_ids in zip(states.split(128), next_ids.split(128), strict=True):
                scores = model.lm_head(block).float()
                log_probs.append(scores.gather(1, block_ids[:, None]).squeeze(1) - scores.logsumexp(1))
            dest = valid.nonzero()[:, 0]
            values = torch.zeros(len(jobs), device=device).index_add_(0, dest, torch.cat(log_probs))
            for (_, row, cand, _, _), value in zip(jobs, values.tolist(), strict=True):
                results[row][cand] += value
    return results


def tokenize_candidates(tokenizer, rows):
    flat = [row["l"] + cand for row in rows for cand in row["c"]]
    tokens = tokenizer(flat, add_special_tokens=False)["input_ids"]
    offset = 0
    lists = []
    for row in rows:
        n = len(row["c"])
        lists.append([[tokenizer.bos_token_id, *ids] for ids in tokens[offset:offset + n]])
        offset += n
    return lists


def teacher_rows(data, shard):
    with (data / f"{shard}.teacher.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def part_path(out, shard, rank):
    return out / f".{shard}.gpu{rank}.npz"


def run_teacher_worker(rank, world_size, data, out, logs, chunk_size):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    setup_logging(logs / f"teacher-gpu{rank}.log")
    torch.set_num_threads(1)
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    grouped = {name: teacher_rows(data, name)[rank::world_size] for name in TEACHER_SHARDS}
    total = sum(map(len, grouped.values()))
    LOG.info("teacher GPU %d %s: loading %s fp16; %d rows", rank, torch.cuda.get_device_name(device), TEACHER, total)
    tokenizer = AutoTokenizer.from_pretrained(TEACHER, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(TEACHER, dtype=torch.float16, attn_implementation="sdpa")
    model = model.to(device).eval()
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if tokenizer.bos_token_id is None or pad is None:
        raise ValueError("Teacher tokenizer must have a BOS token and a padding or EOS token")
    begin = last = time.monotonic()
    seen = 0
    for shard, rows in grouped.items():
        width = max((len(row["c"]) for row in rows), default=0)
        scores = np.full((len(rows), width), np.nan, dtype=np.float16)
        for offset in range(0, len(rows), chunk_size):
            chunk = rows[offset:offset + chunk_size]
            lists = tokenize_candidates(tokenizer, chunk)
            values = score_token_lists(model, lists, pad, device)
            for j, row_scores in enumerate(values):
                vec = np.asarray(row_scores, dtype=np.float32)
                if not np.isfinite(vec).all():
                    raise RuntimeError(f"Non-finite teacher scores for {shard} row {chunk[j]['i']}")
                scores[offset + j, :len(vec)] = vec - vec.max()
            seen += len(chunk)
            now = time.monotonic()
            if now - last >= 20 or offset + len(chunk) == len(rows):
                rate = seen / (now - begin)
                LOG.info("teacher GPU %d %s: %d/%d rows; %.1f rows/s; ETA %.0fs", rank, shard, seen, total, rate,
                         (total - seen) / rate)
                last = now
        np.savez_compressed(part_path(out, shard, rank),
                            ex_indices=np.array([row["i"] for row in rows], dtype=np.int32), teacher_scores=scores)


def collect_teacher(data, out, gpus):
    summary = {}
    for name in TEACHER_SHARDS:
        rows = teacher_rows(data, name)
        indices = np.array([r["i"] for r in rows], dtype=np.int32)
        widths = np.array([len(r["c"]) for r in rows])
        scores = np.full((len(rows), widths.max()), np.nan, dtype=np.float16)
        for rank in range(gpus):
            path = part_path(out, name, rank)
            with np.load(path) as result:
                part = result["teacher_scores"]
                if not np.array_equal(result["ex_indices"], indices[rank::gpus]):
                    raise ValueError(f"Teacher row indices differ in {path}")
                scores[rank::gpus, :part.shape[1]] = part
            path.unlink()
        if not np.array_equal(np.isfinite(scores), np.arange(scores.shape[1])[None] < widths[:, None]):
            raise ValueError(f"Incomplete teacher scores for {name}")
        np.savez_compressed(out / f"{name}.npz", ex_indices=indices, teacher_scores=scores)
        summary[name] = {"rows": len(indices), "candidates": int(widths.sum())}
        LOG.info("teacher %s coverage: %d/%d rows; %d candidate logits", name, len(indices), len(rows), widths.sum())
    return summary


def load_teacher(path, dataset):
    if not path.exists():
        return None
    with np.load(path) as f:
        indices = f["ex_indices"]
        scores = f["teacher_scores"]
    width = int(dataset.counts.max())
    if (indices.ndim != 1 or indices.dtype.kind not in "iu"
            or scores.ndim != 2 or scores.shape[0] != len(indices) or not 0 < scores.shape[1] <= width
            or np.any(indices < 0) or np.any(indices >= len(dataset)) or len(np.unique(indices)) != len(indices)):
        raise ValueError(f"Misaligned teacher scores: {path}")
    counts = dataset.counts[indices]
    if (counts.max(initial=0) > scores.shape[1]
            or not np.array_equal(np.isfinite(scores), np.arange(scores.shape[1])[None] < counts[:, None])):
        raise ValueError(f"Misaligned teacher scores: {path}")
    aligned = np.full((len(dataset), width), np.nan, dtype=np.float32)
    aligned[indices, :scores.shape[1]] = scores
    return aligned


def distill_loss(logits, target, counts, teacher, alpha, temperature):
    ce = F.cross_entropy(logits, target, reduction="none")
    gold = logits.gather(1, target[:, None]).squeeze(1)
    negative = logits.scatter(1, target[:, None], -torch.inf).amax(1)
    margin = F.relu(0.5 + negative - gold).mean()
    if teacher is None:
        return ce.mean(), ce.mean(), margin, logits.new_zeros(()), 0
    valid = (torch.arange(logits.shape[1], device=logits.device)[None] < counts[:, None]) & torch.isfinite(teacher)
    use_kl = valid.sum(1) >= 2
    n_kl = int(use_kl.sum().item())
    if not n_kl:
        return ce.mean(), ce.mean(), margin, logits.new_zeros(()), 0
    keep = valid[use_kl]
    s_logp = F.log_softmax(logits[use_kl].masked_fill(~keep, -1e9) / temperature, dim=1)
    t_prob = F.softmax(teacher[use_kl].masked_fill(~keep, -1e9) / temperature, dim=1)
    kl = F.kl_div(s_logp, t_prob, reduction="none").sum(1) * temperature**2
    loss = ce.mean() + alpha * (kl - ce[use_kl]).sum() / ce.numel()
    return loss, ce.mean(), margin, kl.mean(), n_kl


def train_run(run, model, datasets, teacher, device, batch_size, output):
    rng = np.random.default_rng(20261228)
    params = list(model.parameters())
    anchors = [p.detach().clone() for p in params]
    optim_params = params
    if run.emb_lr is not None:
        embeddings = [model.ctx_emb.weight, model.cand_emb.weight, model.ctx_sal_raw]
        embedding_ids = {id(p) for p in embeddings}
        optim_params = [
            {"params": embeddings, "lr": run.emb_lr},
            {"params": [p for p in params if id(p) not in embedding_ids], "lr": run.lr},
        ]
    optimizer = torch.optim.AdamW(optim_params, lr=run.lr, weight_decay=0)
    output.mkdir(parents=True, exist_ok=True)
    metrics = []
    for epoch in range(1, run.epochs + 1):
        start = time.monotonic()
        jobs = []
        for name, ds in datasets.items():
            repeats = 1 if run.shard_repeats is None else run.shard_repeats.get(name, 1)
            for _ in range(repeats):
                order = rng.permutation(len(ds))
                jobs.extend((name, order[i:i + batch_size]) for i in range(0, len(order), batch_size))
        rng.shuffle(jobs)
        examples = teacher_examples = 0
        sums = torch.zeros(6, device=device)
        for name, idx in jobs:
            k, (*inputs, target) = datasets[name].batch(idx, device)
            logits = model(k, *inputs)
            soft = teacher[name]
            soft = torch.from_numpy(soft[idx, :k]).to(device) if soft is not None else None
            loss, ce, margin, kl, n_kl = distill_loss(logits, target, inputs[-1], soft, run.alpha, run.temperature)
            drift = sum((p - initial).square().mean() for p, initial in zip(params, anchors, strict=True))
            loss = loss + 0.22 * margin + run.anchor_l2 * drift
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Non-finite loss: {run.name} epoch {epoch}, shard {name}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2, error_if_nonfinite=True)
            optimizer.step()
            n = len(idx)
            examples += n
            teacher_examples += n_kl
            sums += torch.stack((loss.detach() * n, ce.detach() * n, margin.detach() * n,
                                 kl.detach() * n_kl, drift.detach() * n, (logits.argmax(1) == target).sum()))
        loss, ce, margin, kl, drift, correct = sums.tolist()
        row = dict(epoch=epoch, samples=examples, teacher_samples=teacher_examples, loss=loss / examples,
                   ce=ce / examples, margin=margin / examples, kl=kl / max(teacher_examples, 1),
                   anchor=drift / examples, top1=100 * correct / examples)
        export(model, output / f"epoch-{epoch:02d}.szsk")
        row["seconds"] = time.monotonic() - start
        metrics.append(row)
        (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        LOG.info("%s %s", run.name, json.dumps(row))


def run_student_worker(rank, configs, data, teacher_out, output, logs, batch_size):
    setup_logging(logs / f"student-gpu{rank}.log")
    torch.set_num_threads(1)
    torch.manual_seed(20261228)
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    datasets = {name: PackedDataset(data / f"{name}.sztr") for name in ALL_SHARDS}
    teacher = {name: load_teacher(teacher_out / f"{name}.npz", ds) if name in TEACHER_SHARDS else None
               for name, ds in datasets.items()}
    if any(teacher[name] is None for name in TEACHER_SHARDS):
        raise ValueError("A required teacher shard was not produced")
    for run in configs:
        LOG.info("student GPU %d %s: %s", rank, torch.cuda.get_device_name(device), run)
        model = warm_start(data / BASES[run.base]).to(device)
        if any(ds.buckets != model.dims[:2] for ds in datasets.values()):
            raise ValueError("Packed shards do not match the warm-start bucket dimensions")
        train_run(run, model, datasets, teacher, device, batch_size, output / run.name)
        del model


def run_workers(name, target, jobs, deadline):
    LOG.info("Starting %s with %d GPU worker(s)", name, len(jobs))
    ctx = mp.get_context("spawn")
    children = []
    try:
        for job in jobs:
            p = ctx.Process(target=target, args=job)
            p.start()
            children.append(p)
        pending = {p.sentinel: p for p in children}
        while pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"{name} hit its wall-clock guard")
            for sentinel in wait(list(pending), timeout=remaining):
                p = pending.pop(sentinel)
                p.join()
                if p.exitcode != 0:
                    raise RuntimeError(f"{name} worker {p.name} exited {p.exitcode}; check worker logs")
    finally:
        for p in children:
            if p.is_alive():
                p.terminate()
        for p in children:
            p.join(timeout=2)
            if p.is_alive():
                p.kill()
                p.join()
            p.close()


def resolve_dataset(input_root):
    roots = list(input_root.rglob("speech.sztr"))
    if len(roots) != 1:
        raise ValueError(f"Expected one mounted distillation dataset under {input_root}; found {len(roots)}")
    return roots[0].parent


def ensure_transformers(timeout):
    try:
        version = metadata.version("transformers")
    except metadata.PackageNotFoundError:
        version = None
    if version != TRANSFORMERS_VERSION:
        LOG.info("Installing transformers %s (image has %s)", TRANSFORMERS_VERSION, version)
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", f"transformers=={TRANSFORMERS_VERSION}"],
                       check=True, timeout=timeout)


def kaggle_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--sweep", choices=SWEEPS, default="v12_combined")
    parser.add_argument("--teacher-seconds", type=int, default=2850)
    parser.add_argument("--total-seconds", type=int, default=3400)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()
    if min(args.teacher_seconds, args.total_seconds, args.chunk_size, args.batch_size) <= 0:
        parser.error("Time limits and batch sizes must be positive")
    start = time.monotonic()
    data = args.data or resolve_dataset(Path("/kaggle/input"))
    sweep = SWEEPS[args.sweep]
    for base in sorted({BASES[run.base] for run in sweep}):
        if not (data / base).is_file():
            parser.error(f"--sweep {args.sweep} requires {data / base}")
    logs, teacher_out, output = (args.output / name for name in ("logs", "teacher_logits", "checkpoints"))
    for path in (logs, teacher_out, output):
        path.mkdir(parents=True, exist_ok=True)
    setup_logging(logs / "overview.log")
    gpus = min(torch.cuda.device_count(), 2)
    if not gpus:
        raise RuntimeError("A Kaggle GPU accelerator is required")
    summary = {"gpus": [torch.cuda.get_device_name(rank) for rank in range(gpus)], "model": TEACHER}
    LOG.info("GPU devices: %s", summary["gpus"])
    ensure_transformers(timeout=min(180, args.teacher_seconds, args.total_seconds))
    run_workers("teacher scoring", run_teacher_worker,
                [(rank, gpus, data, teacher_out, logs, args.chunk_size) for rank in range(gpus)],
                start + min(args.teacher_seconds, args.total_seconds))
    summary["teacher_coverage"] = collect_teacher(data, teacher_out, gpus)
    summary["teacher_seconds"] = time.monotonic() - start
    LOG.info("Teacher finished in %.1fs", summary["teacher_seconds"])
    run_workers("student sweep", run_student_worker,
                [(rank, sweep[rank::gpus], data, teacher_out, output, logs, args.batch_size) for rank in range(gpus)],
                start + args.total_seconds)
    summary["total_seconds"] = time.monotonic() - start
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    LOG.info("Complete: %s", json.dumps(summary))


if __name__ == "__main__":
    kaggle_main()
