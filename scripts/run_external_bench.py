#!/usr/bin/env python3
"""Compare SZSK reranker Top-1 accuracy on the external suites, with no history.

Build first: cargo build --locked --release --example bench_skk
Generate data first: python scripts/build_external_bench.py
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

from build_external_bench import DEFAULT_OUT, SUITES

ROOT = Path(__file__).resolve().parents[1]
METRIC = re.compile(r"^(\S+)\s+n=(\d+)\s+Oracle=.*?Top1=\s*([\d.]+)%", re.MULTILINE)


def model_arg(value):
    name, sep, path = value.partition("=")
    if not sep or not name.strip() or not path:
        raise argparse.ArgumentTypeError("expected name=path")
    return name, Path(path)


def benchmark(binary, data_dir, model, suite, dump_errors):
    args = [
        binary, "--dict", data_dir / "merged_v9_games.szdk",
        "--freq", data_dir / "ngram_v7.szng", "--colloc", data_dir / "colloc_v5.szcl",
        "--sem", data_dir / "sem_ruri_v1.szsm", "--model", model, "--data", suite,
    ]
    if dump_errors:
        args += ["--dump-errors", str(dump_errors)]
    return subprocess.run(args, check=True, stdout=subprocess.PIPE, text=True).stdout


def read_metrics(output, expected):
    results = {label: (int(n), top1) for label, n, top1 in METRIC.findall(output)}
    if not expected or results.get("ALL", (0,))[0] != expected:
        raise ValueError(f"expected {expected} nonempty rows in bench_skk output, got {results.get('ALL')}")
    return results


def markdown_row(*cells):
    return "| " + " | ".join(str(cell).replace("|", "\\|") for cell in cells) + " |"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--data-dir", type=Path, default=Path.home() / ".local/share/suzuri-ime")
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/examples/bench_skk")
    parser.add_argument("--model", type=model_arg, action="append", required=True)
    parser.add_argument("--raw", action="store_true", help="emit the unchanged bench_skk output to stderr")
    parser.add_argument("--dump-errors", type=int, default=0, help="include up to N misses per run in --raw")
    args = parser.parse_args()
    if args.dump_errors < 0 or (args.dump_errors and not args.raw):
        parser.error("--dump-errors requires --raw and a nonnegative limit")
    if len({name for name, _ in args.model}) != len(args.model):
        parser.error("--model names must be unique")

    table = [markdown_row("Suite (Top-1)", "N", *(name for name, _ in args.model)),
             markdown_row("---", "---:", *("---:" for _ in args.model))]
    for suite in SUITES:
        path = args.bench_dir / f"{suite}.jsonl"
        with path.open(encoding="utf-8") as data:
            expected = sum(bool(line.strip()) for line in data)
        results = []
        for name, model in args.model:
            output = benchmark(args.binary.resolve(), args.data_dir, model, path, args.dump_errors)
            if args.raw:
                print(f"=== {suite} / {name} ===\n{output}", file=sys.stderr, end="")
            results.append(read_metrics(output, expected))

        labels = list(results[0]) if suite in (SUITES[0], SUITES[2]) else ["ALL"]
        for label in labels:
            n = results[0][label][0]
            if any(result[label][0] != n for result in results):
                raise ValueError(f"{suite}/{label}: inconsistent row counts")
            title = suite if label == "ALL" else f"↳ {label}"
            table.append(markdown_row(title, n, *(f"{result[label][1]}%" for result in results)))
    print("\n".join(table))


if __name__ == "__main__":
    main()
