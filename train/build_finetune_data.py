#!/usr/bin/env python3
"""Build the leak-filtered `.sztr` mix for `finetune_hard_negatives.py`.

  wiki      Japanese Wikipedia (`wikimedia/wikipedia` 20231101.ja parquet shards)
  weak      `train/data/weak_domains_speech_general.tsv.gz` (skipped if absent)
  games     rows of `build_games_dict_and_colloc.py`
  bilingual rows of `build_bilingual_dataset.py`

The dataset builders also rewrite files under `bench/`, so they run from a copy
inside `--out-dir`. Every row is dropped if it shares 8 characters (NFKC, no
whitespace) with an AJIMEE-SKK item, an AJIMEE-Bench source text or a
`bench/*.jsonl` case, or repeats a case's (left, reading, answer). Wikipedia
articles sharing 20 characters with any of those are skipped whole.

Needs fugashi, unidic-lite and pyarrow, the release build of both packers, and
AJIMEE-Bench `JWTD_v2/v2/{dev,test}.json` in `--ajimee-raw`.

    python3 train/build_finetune_data.py --wiki shard.parquet --ajimee-raw DIR --out-dir DIR
"""

from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing as mp
import random
import re
import shutil
import subprocess
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

SENTENCE_BREAK = re.compile(r"(?<=[。！？])")
MIN_OVERLAP = 8
ARTICLE_OVERLAP = 20
BUCKETS = "262144"


def norm(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC", text).split())


class Banned:
    def __init__(self, ajimee_dir: Path, ajimee_raw: Path) -> None:
        texts: list[str] = []
        self.keys: set[tuple[str, str, str]] = set()
        for split in ("dev", "test", "legacy_v1"):
            path = ajimee_dir / f"ajimee_skk_{split}.jsonl"
            for line in path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                for answer in {row["answer"], *row.get("acceptable", [])}:
                    texts.append(row["left"] + answer + row.get("right", ""))
                    self.keys.add((norm(row["left"]), norm(row["reading"]), norm(answer)))
        for split in ("dev", "test", "legacy_v1"):
            path = ajimee_raw / f"{split}.json"
            if split == "legacy_v1" and not path.exists():
                continue
            for src in json.loads(path.read_text(encoding="utf-8")):
                left, right = src.get("context_text") or "", src.get("right_context_text") or ""
                texts.append(src.get("original_text") or "")
                texts += [left + answer + right for answer in src.get("expected_output", [])]
        for path in sorted((ROOT / "bench").glob("*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                left = row.get("left", row.get("left_context", ""))
                texts.append(left + row["answer"])
                self.keys.add((norm(left), norm(row["reading"]), norm(row["answer"])))
        texts = [norm(t) for t in texts]
        self.short = {t[i : i + MIN_OVERLAP] for t in texts for i in range(len(t) - MIN_OVERLAP + 1)}
        self.long = {t[i : i + ARTICLE_OVERLAP] for t in texts for i in range(len(t) - ARTICLE_OVERLAP + 1)}

    @staticmethod
    def _hits(text: str, grams: set[str], size: int) -> bool:
        return any(text[i : i + size] in grams for i in range(len(text) - size + 1))

    def text(self, text: str) -> bool:
        return self._hits(norm(text), self.short, MIN_OVERLAP)

    def article(self, text: str) -> bool:
        return self._hits(norm(text), self.long, ARTICLE_OVERLAP)

    def row(self, line: str) -> bool:
        gctx, left, reading, _, _, answer = line.rstrip("\n").split("\t")
        return (
            (norm(left), norm(reading), norm(answer)) in self.keys
            or self.text(gctx)
            or self.text(left + answer)
        )


_BANNED: Banned
_PER_ARTICLE = 4


def _wiki_article(item: tuple[int, str]) -> tuple[list[str], int]:
    from extract_corpus_skk import extract_chunk

    index, article = item
    if _BANNED.article(article):
        return [], 1
    pairs = []
    for paragraph in article.splitlines():
        paragraph = paragraph.strip()
        if paragraph.startswith(("=", "*", "#", "|")):
            continue
        previous = ""
        for sentence in SENTENCE_BREAK.split(paragraph):
            sentence = sentence.strip()
            if 14 <= len(sentence) <= 180 and sentence.endswith(("。", "！", "？")) and not _BANNED.text(sentence):
                pairs.append(("" if _BANNED.text(previous) else previous, sentence))
            previous = sentence
    pairs = random.Random(index).sample(pairs, min(_PER_ARTICLE, len(pairs)))
    return [line for line in extract_chunk(pairs) if not _BANNED.row(line)], 0


def _init_worker() -> None:
    import extract_corpus_skk

    extract_corpus_skk._init_worker()


def build_wiki(shards: list[Path], out: Path, max_rows: int, workers: int) -> None:
    import pyarrow.parquet as pq

    articles: list[str] = []
    for shard in shards:
        articles += pq.read_table(shard, columns=["text"])["text"].to_pylist()
    order = list(range(len(articles)))
    random.Random(42).shuffle(order)
    rows = used = skipped = 0
    with mp.get_context("fork").Pool(workers, initializer=_init_worker) as pool, out.open("w", encoding="utf-8") as f:
        for lines, banned in pool.imap(_wiki_article, ((i, articles[i]) for i in order), chunksize=64):
            f.writelines(lines)
            rows += len(lines)
            skipped += banned
            used += 1
            if rows >= max_rows:
                break
    print(f"wiki: {rows:,} rows from {used:,} articles ({skipped} skipped whole for benchmark overlap)")


def write_rows(lines: list[str], banned: Banned, out: Path, name: str) -> None:
    kept = [line for line in lines if not banned.row(line)]
    out.write_text("".join(kept), encoding="utf-8")
    print(f"{name}: {len(kept):,} rows ({len(lines) - len(kept)} dropped for benchmark overlap)")


def run_builder(name: str, out_dir: Path, output: str) -> list[dict]:
    """Run a dataset builder from a copy, so its `bench/` writes stay in `out_dir`."""
    copy = out_dir / "builders/scripts" / name
    copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "scripts" / name, copy)
    subprocess.run([sys.executable, str(copy)], check=True, stdout=subprocess.DEVNULL)
    path = out_dir / "builders/artifacts/data" / output
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def main() -> None:
    global _BANNED, _PER_ARTICLE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wiki", type=Path, nargs="+", required=True)
    ap.add_argument("--ajimee-raw", type=Path, required=True)
    ap.add_argument("--ajimee-dir", type=Path, default=ROOT.parent / "AJIMEE-SKK/data")
    ap.add_argument("--data-dir", type=Path, default=Path.home() / ".local/share/suzuri-ime")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--weak", type=Path, default=ROOT / "train/data/weak_domains_speech_general.tsv.gz")
    ap.add_argument("--wiki-rows", type=int, default=1_800_000)
    ap.add_argument("--per-article", type=int, default=4)
    ap.add_argument("--workers", type=int, default=mp.cpu_count())
    args = ap.parse_args()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    _BANNED = Banned(args.ajimee_dir, args.ajimee_raw)
    _PER_ARTICLE = args.per_article

    build_wiki(args.wiki, out / "wiki.tsv", args.wiki_rows, args.workers)

    packed = ["wiki", "games"]
    if args.weak.exists():
        weak = gzip.decompress(args.weak.read_bytes()).decode("utf-8")
        write_rows(weak.splitlines(keepends=True), _BANNED, out / "weak.tsv", "weak")
        packed.append("weak")
    else:
        print(f"weak: skipped, {args.weak} not found")

    games = run_builder("build_games_dict_and_colloc.py", out, "games_colloquial_train_v11.jsonl")
    write_rows(
        [f"\t{r['left_context']}\t{r['reading']}\t{r['reading']}\t\t{r['answer']}\n" for r in games],
        _BANNED,
        out / "games.tsv",
        "games",
    )

    bilingual = run_builder("build_bilingual_dataset.py", out, "bilingual_train_v10.jsonl")
    kept = [
        r for r in bilingual
        if (norm(r["left_context"]), norm(r["reading"]), norm(r["answer"])) not in _BANNED.keys
        and not _BANNED.text(r["left_context"] + r["answer"])
    ]
    (out / "bilingual.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8"
    )
    print(f"bilingual: {len(kept):,} rows ({len(bilingual) - len(kept)} dropped for benchmark overlap)")

    data = args.data_dir
    common = [
        "--dict", data / "merged_v9_games.szdk", "--freq", data / "ngram_v7.szng",
        "--colloc", data / "colloc_v5.szcl", "--sem", data / "sem_ruri_v1.szsm",
    ]
    examples = ROOT / "target/release/examples"
    for name in packed:
        subprocess.run(
            [examples / "pack_train_bin", *common, "--in", out / f"{name}.tsv", "--out", out / f"{name}.sztr",
             "--ctx-buckets", BUCKETS, "--cand-buckets", BUCKETS, "--runtime-funnel",
             "--max-examples", "10000000", "--threads", str(args.workers)],
            check=True,
        )
    subprocess.run(
        [examples / "pack_bilingual_bin", *common, "--english", data / "english_v1.tsv",
         "--in", out / "bilingual.jsonl", "--out", out / "bilingual.sztr"],
        check=True,
    )


if __name__ == "__main__":
    main()
