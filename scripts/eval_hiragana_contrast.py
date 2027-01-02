#!/usr/bin/env python3
"""Evaluate SZSK reranker(s) on the held-out hiragana-context contrast suite (no history)."""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BENCH = ROOT / "bench/hiragana_context_contrast_v1.jsonl"
METRIC = re.compile(r"^(\S+)\s+n=(\d+)\s+Oracle=.*?Top1=\s*([\d.]+)%", re.MULTILINE)


def model_arg(value: str) -> tuple[str, Path]:
    name, sep, path = value.partition("=")
    if not sep or not name.strip() or not path:
        raise argparse.ArgumentTypeError("expected name=path")
    return name, Path(path)


def run_bench(binary: Path, data_dir: Path, model: Path, bench: Path, dump_errors: int) -> str:
    cmd = [
        str(binary),
        "--dict", str(data_dir / "merged_v9_games.szdk"),
        "--freq", str(data_dir / "ngram_v7.szng"),
        "--colloc", str(data_dir / "colloc_v5.szcl"),
        "--sem", str(data_dir / "sem_ruri_v1.szsm"),
        "--model", str(model),
        "--data", str(bench),
    ]
    if dump_errors > 0:
        cmd += ["--dump-errors", str(dump_errors)]
    return subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True).stdout


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench", type=Path, default=DEFAULT_BENCH)
    ap.add_argument("--data-dir", type=Path, default=Path.home() / ".local/share/suzuri-ime")
    ap.add_argument("--binary", type=Path, default=ROOT / "target/release/examples/bench_skk")
    ap.add_argument("--model", type=model_arg, action="append", required=True)
    ap.add_argument("--dump-errors", type=int, default=0)
    args = ap.parse_args()

    parsed = []
    for name, path in args.model:
        out = run_bench(args.binary, args.data_dir, path, args.bench, args.dump_errors)
        if args.dump_errors:
            print(f"=== {name} ===\n{out}")
        parsed.append((name, {m[1]: (int(m[2]), float(m[3])) for m in METRIC.finditer(out)}))

    labels = list(parsed[0][1].keys())
    header = "| Group | N | " + " | ".join(n for n, _ in parsed) + " |"
    sep = "| --- | ---: | " + " | ".join("---:" for _ in parsed) + " |"
    print(header)
    print(sep)
    for label in labels:
        n = parsed[0][1][label][0]
        cells = " | ".join(f"{res[label][1]:.2f}%" for _, res in parsed)
        print(f"| {label} | {n} | {cells} |")


if __name__ == "__main__":
    main()
