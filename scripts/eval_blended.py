#!/usr/bin/env python3
"""Blended Top-1 of a SZSK reranker, measured with no history.

Blended = mean of five numbers:
  * AJIMEE-SKK Dev, averaged over its domains (each domain weighs the same)
  * bilingual_collision_v1 (bench_bilingual)
  * broad_subculture_v1, games_colloquial_v1, modern_proper_v1 (bench_skk)

AJIMEE-SKK Test is held out: pass --include-test for a final check only.
It is reported next to the blended number and never enters it.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN_DIR = ROOT / "target/release/examples"
BENCH_SETS = ("broad_subculture_v1", "games_colloquial_v1", "modern_proper_v1")


def build() -> None:
    env = dict(os.environ)
    env.setdefault("RUSTFLAGS", "-C target-cpu=native")
    subprocess.run(
        ["cargo", "build", "--release", "--quiet", "--example", "bench_skk", "--example", "bench_bilingual"],
        cwd=ROOT,
        env=env,
        check=True,
    )


def run(cmd: list) -> str:
    return subprocess.run([str(c) for c in cmd], check=True, capture_output=True, text=True).stdout


def common_args(data_dir: Path, model: Path) -> list:
    return [
        "--dict", data_dir / "merged_v9_games.szdk",
        "--freq", data_dir / "ngram_v7.szng",
        "--colloc", data_dir / "colloc_v5.szcl",
        "--sem", data_dir / "sem_ruri_v1.szsm",
        "--model", model,
    ]


def bench_skk(args: list, data: Path) -> tuple[int, int]:
    """Return (Top-1 hits, rows)."""
    out = run([BIN_DIR / "bench_skk", *args, "--data", data])
    m = re.search(r"^ALL\s+n=(\d+)\s.*?Top1=\s*([\d.]+)%", out, re.M)
    if not m:
        raise RuntimeError(f"no overall line in bench_skk output for {data}:\n{out}")
    n = int(m[1])
    # bench_skk prints two decimals, which identifies the hit count for n < 10000.
    return round(float(m[2]) * n / 100), n


def bench_bilingual(args: list, english: Path, data: Path) -> tuple[int, int]:
    out = run([BIN_DIR / "bench_bilingual", *args, "--english", english, "--bench", data])
    m = re.search(r"OVERALL\s*:\s*Top-1 =\s*(\d+)/\s*(\d+)", out)
    if not m:
        raise RuntimeError(f"no OVERALL line in bench_bilingual output:\n{out}")
    return int(m[1]), int(m[2])


def ajimee(args: list, path: Path) -> dict:
    by_domain: dict[str, list[str]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                by_domain.setdefault(json.loads(line)["domain"], []).append(line)
    domains = {}
    with tempfile.TemporaryDirectory() as tmp:
        for i, (name, lines) in enumerate(sorted(by_domain.items())):
            split = Path(tmp) / f"domain_{i}.jsonl"
            split.write_text("".join(lines), encoding="utf-8")
            hits, n = bench_skk(args, split)
            if n != len(lines):
                raise RuntimeError(f"{path.name}/{name}: bench_skk read {n} of {len(lines)} rows")
            domains[name] = {"hits": hits, "n": n, "top1": 100 * hits / n}
    hits = sum(d["hits"] for d in domains.values())
    n = sum(d["n"] for d in domains.values())
    return {
        "top1": sum(d["top1"] for d in domains.values()) / len(domains),
        "raw_top1": 100 * hits / n,
        "hits": hits,
        "n": n,
        "domains": domains,
    }


def flat(hits: int, n: int) -> dict:
    return {"top1": 100 * hits / n, "hits": hits, "n": n}


def evaluate(model: Path, data_dir: Path, ajimee_dir: Path, include_test: bool = False) -> dict:
    args = common_args(data_dir, model)
    sets = {"ajimee_skk_dev": ajimee(args, ajimee_dir / "ajimee_skk_dev.jsonl")}
    sets["bilingual_collision_v1"] = flat(
        *bench_bilingual(args, data_dir / "english_v1.tsv", ROOT / "bench/bilingual_collision_v1.jsonl")
    )
    for name in BENCH_SETS:
        sets[name] = flat(*bench_skk(args, ROOT / f"bench/{name}.jsonl"))
    result = {
        "model": str(model),
        "blended_top1": sum(s["top1"] for s in sets.values()) / len(sets),
        "sets": sets,
    }
    if include_test:
        result["ajimee_skk_test"] = ajimee(args, ajimee_dir / "ajimee_skk_test.jsonl")
    return result


def main() -> None:
    default_data = Path.home() / ".local/share/suzuri-ime"
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=default_data / "skk_reranker_v11.szsk")
    ap.add_argument("--data-dir", type=Path, default=default_data)
    ap.add_argument("--ajimee-dir", type=Path, default=ROOT.parent / "AJIMEE-SKK/data")
    ap.add_argument("--include-test", action="store_true", help="final check only; never use for tuning")
    ap.add_argument("--json", type=Path, help="also write the result to this file")
    opts = ap.parse_args()

    build()
    result = evaluate(opts.model, opts.data_dir, opts.ajimee_dir, opts.include_test)

    print(f"model: {result['model']}")
    for name, s in result["sets"].items():
        print(f"  {name:<24} {s['top1']:6.2f}%  ({s['hits']}/{s['n']})")
    dev = result["sets"]["ajimee_skk_dev"]
    print(f"  (dev raw {dev['raw_top1']:.2f}%; per domain: "
          + ", ".join(f"{k} {v['top1']:.2f}" for k, v in dev["domains"].items()) + ")")
    print(f"BLENDED Top-1: {result['blended_top1']:.2f}%")
    if "ajimee_skk_test" in result:
        t = result["ajimee_skk_test"]
        print(f"AJIMEE-SKK Test (held out): domain-balanced {t['top1']:.2f}%, raw {t['raw_top1']:.2f}% ({t['hits']}/{t['n']})")
    if opts.json:
        opts.json.parent.mkdir(parents=True, exist_ok=True)
        opts.json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
