"""Score the five no-history development sets with the v11 runtime."""

import argparse
import json
import re
import subprocess
from fractions import Fraction
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ("business", "colloquial-chat", "colloquial-speech", "general",
           "production-feedback", "tech-web")
JAPANESE = ("modern_proper", "broad_subculture", "games_colloquial")


def split_dev(path):
    domains = {name: [] for name in DOMAINS}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row["split"] != "dev" or row["domain"] not in domains:
                raise ValueError(f"Expected an AJIMEE-SKK Dev row: {row['id']}")
            domains[row["domain"]].append(line)
    if not all(domains.values()):
        raise ValueError("AJIMEE-SKK Dev must cover all six domains")
    return domains


def parse_skk(output):
    n, pct = re.search(r"^ALL\s+n=(\d+)\s+Oracle=.*?Top1=\s*([\d.]+)%", output, re.M).groups()
    if not 0 < int(n) < 10000:
        raise ValueError("Cannot recover exact hits from this benchmark size")
    score = Fraction(round(Fraction(pct) * int(n) / 100), int(n))
    p50, p99 = re.search(r"p50=([\d.]+) us.*p99=([\d.]+) us", output).groups()
    return score, {"p50_us": float(p50), "p99_us": float(p99)}


def parse_bilingual(output):
    hits, n, p50, p99 = re.search(
        r"OVERALL\s*: Top-1 =\s*(\d+)/\s*(\d+).*p50=([\d.]+)us p99=([\d.]+)us", output
    ).groups()
    return Fraction(int(hits), int(n)), {"p50_us": float(p50), "p99_us": float(p99)}


def blend_scores(dev_domains, other_sets):
    dev = mean(dev_domains)
    return dev, mean([dev, *other_sets])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dev", type=Path, default=ROOT / "../AJIMEE-SKK/data/ajimee_skk_dev.jsonl")
    parser.add_argument("--data-dir", type=Path, default=Path.home() / ".local/share/suzuri-ime")
    parser.add_argument("--examples-dir", type=Path, default=ROOT / "target/release/examples")
    args = parser.parse_args()
    examples_dir = args.examples_dir.resolve()
    common = [
        "--dict", args.data_dir / "merged_v9_games.szdk",
        "--freq", args.data_dir / "ngram_v7.szng",
        "--colloc", args.data_dir / "colloc_v5.szcl",
        "--sem", args.data_dir / "sem_ruri_v1.szsm",
        "--model", args.model,
    ]

    def run(example, *options):
        return subprocess.check_output([examples_dir / example, *common, *options], text=True)

    domains = {}
    with TemporaryDirectory() as temp:
        for domain, rows in split_dev(args.dev).items():
            path = Path(temp) / f"{domain}.jsonl"
            path.write_text("\n".join(rows) + "\n", encoding="utf-8")
            domains[domain], _ = parse_skk(run("bench_skk", "--data", path))

    pooled_dev, dev_latency = parse_skk(run("bench_skk", "--data", args.dev))
    sets = {name: parse_skk(run("bench_skk", "--data", ROOT / f"bench/{name}_v1.jsonl"))
            for name in JAPANESE}
    sets["bilingual_collision"] = parse_bilingual(run(
        "bench_bilingual", "--english", args.data_dir / "english_v1.tsv",
        "--bench", ROOT / "bench/bilingual_collision_v1.jsonl",
    ))
    dev, blend = blend_scores(domains.values(), [score for score, _ in sets.values()])
    result = {
        "model": str(args.model),
        "blend_top1": float(blend * 100),
        "dev_domain_balanced_top1": float(dev * 100),
        "dev_domains_top1": {key: float(score * 100) for key, score in domains.items()},
        "dev_pooled": {"top1": float(pooled_dev * 100), **dev_latency},
        "other_sets": {key: {"top1": float(score * 100), **latency}
                       for key, (score, latency) in sets.items()},
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
