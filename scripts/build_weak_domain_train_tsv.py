#!/usr/bin/env python3
"""Build or verify Japanese speech/general data for pack_train_bin.

Run with Python 3.12 plus fugashi and unidic-lite. Verification replays the
source selection against the cached, hash-checked inputs: the training TSV
contains no right context, so it cannot establish source isolation on its own.
Keep the source cache if you need to verify later; Tatoeba replaces its export.
Put JWTD_v2/v2/{dev,test,legacy_v1}.json from the AJIMEE-Bench revision in BENCH_URL
in /tmp/weak-domain-ajimee or pass the directory with --raw-dir.
"""

from __future__ import annotations

import argparse
import bz2
import gzip
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from extract_corpus_skk import _init_worker, extract_chunk


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "train/data/weak_domains_speech_general"
BENCH_REVISION = "c0783bba1ec6b9a9e06d07fa52ce3e23d0a7dfe1"
BENCH_URL = f"https://raw.githubusercontent.com/nyanko3141592/AJIMEE-Bench/{BENCH_REVISION}/JWTD_v2/v2"
BENCH = {
    "dev": (1652, 298, "a488a3cb3d0027692bc91f98ed2a9f2f29b08f30b15bead972d8f81229daa298",
            "7944118f7f6635f31f8c1014d50e1f6c743852e38cd63520dc87759fa6221bf2"),
    "test": (748, 130, "e5b847dc852fedb452294ea974e48d64b62ce131087d90c9a2e958a1c907db2c",
             "e7c140be18d21c08c46b9c9bf921ed08513d5fa3ee5b7e61be34997cfc539b05"),
    "legacy_v1": (1172, 200, "b53347340687b9bdaea82a7802b46571d4df3595ab7875ea16c72ee1b6c2a93e",
                  "ffab5935c0b48bb23228631b582feefc998a596f83082328192f4bf564f3280a"),
}
TATOEBA_URL = "https://downloads.tatoeba.org/exports/per_language/jpn/jpn_sentences.tsv.bz2"
WIKI_DATASET = "range3/wikipedia-ja-20230101"
WIKI_REVISION = "8e3272f867812aa23cfd3214a36f44aafd45d4fc"
WIKI_URL = "https://datasets-server.huggingface.co/rows"
WIKI_OFFSETS = range(10_000, 1_210_000, 50_000)
WIKI_LENGTH = 20
SEED = 42
MIN_OVERLAP = 8
SPOKEN = re.compile(
    r"^(?:「|え[えっ]と|あの[、ー]|う[うー]ん|いや[、ー]|ねえ|ほら[、ー]|もしもし)"
    r"|(?:ですよ|ですね|ですか|ますか|でしたか|だよ|だね|だろ[う]?|じゃん|かな|かしら|"
    r"ちょうだい|ってば|だっけ|んだ[よね]?|んです[よねか]?|ましょう|ください|よね)"
    r"[。！？!?…」]*$|[！？!?]"
)
SENTENCE_BREAK = re.compile(r"(?<=[。！？])")


def sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def norm(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC", text).split())


def windows(text: str):
    return (text[i : i + MIN_OVERLAP] for i in range(len(text) - MIN_OVERLAP + 1))


def row_key(left, reading, okuri, answer):
    return tuple(map(norm, (left, reading, okuri or "", answer)))


class LeakageIndex:
    def __init__(self, sentences, items):
        self.sentences = {norm(s) for s in sentences if len(norm(s)) >= MIN_OVERLAP}
        self.substrings = {piece for s in self.sentences for piece in windows(s)}
        self.items = items

    def sentence_overlaps(self, text):
        return not self.substrings.isdisjoint(windows(norm(text)))

    def row_overlaps(self, fields):
        gctx, left, reading, _, okuri, answer = fields
        return (
            row_key(left, reading, okuri, answer) in self.items
            or self.sentence_overlaps(gctx)
            or self.sentence_overlaps(left + answer)
        )


def download(url):
    req = Request(url, headers={"User-Agent": "suzuri-skk-weak-domain-data/1.0"})
    with urlopen(req, timeout=60) as response:
        return response.read(), response.headers


def load_bench(ajimee_dir, raw_dir):
    indexes, checks = {}, {}
    for split, (item_count, source_count, raw_hash, item_hash) in BENCH.items():
        source_file = raw_dir / f"{split}.json"
        if not source_file.is_file():
            raise ValueError(f"missing pinned AJIMEE-Bench {split} file (use --raw-dir)")
        raw_bytes = source_file.read_bytes()
        if sha256(raw_bytes) != raw_hash:
            raise ValueError(f"AJIMEE-Bench {split} does not match the pinned revision")
        item_file = ajimee_dir / f"ajimee_skk_{split}.jsonl"
        if not item_file.is_file():
            raise ValueError(f"missing AJIMEE-SKK {split} file")
        item_bytes = item_file.read_bytes()
        if sha256(item_bytes) != item_hash:
            raise ValueError(f"AJIMEE-SKK {split} does not match the expected benchmark snapshot")
        raw = json.loads(raw_bytes)
        items = [json.loads(line) for line in item_bytes.splitlines()]
        source_ids = {str(row["index"]) for row in raw}
        if (
            len(items) != item_count
            or len(source_ids) != source_count
            or len({row["id"] for row in items}) != item_count
            or any(row["split"] != split or row["source_index"] not in source_ids for row in items)
        ):
            raise ValueError(f"unexpected AJIMEE {split} split schema or size")
        sentences = set()
        for src in raw:
            sentences.add(src["original_text"])
            left = src.get("context_text") or ""
            right = src.get("right_context_text") or ""
            for answer in src["expected_output"]:
                sentences.update((answer, left + answer + right, left + answer, answer + right))
        keys = set()
        for row in items:
            for answer in {row["answer"], *row["acceptable"]}:
                sentences.add(row["left"] + answer + row["right"])
                keys.add(row_key(row["left"], row["reading"], row["okuri"], answer))
        index = LeakageIndex(sentences, keys)
        indexes[split] = index
        checks[split] = {
            "items_checked": len(items),
            "upstream_records_checked": len(raw),
            "distinct_normalized_source_texts_checked": len(index.sentences),
            "ajimee_skk_sha256": item_hash,
        }
    return indexes, checks


def load_tatoeba(cache, source, verify):
    url = TATOEBA_URL + "?download=1"
    path = cache / "jpn_sentences.tsv.bz2"
    if not path.exists():
        payload, headers = download(url)
        if verify and sha256(payload) != source["sha256"]:
            raise ValueError("Tatoeba export changed; restore the original source cache")
        path.write_bytes(payload)
        path.with_suffix(".date").write_text(headers.get("Last-Modified", "unknown"), encoding="utf-8")
    payload = path.read_bytes()
    if verify and sha256(payload) != source["sha256"]:
        raise ValueError("cached Tatoeba export does not match the manifest")
    date = path.with_suffix(".date")
    source.update({
        "url": url,
        "last_modified": date.read_text(encoding="utf-8") if date.exists() else "unknown",
        "sha256": sha256(payload),
        "license": "CC BY 2.0 FR",
        "license_url": "https://creativecommons.org/licenses/by/2.0/fr/",
        "attribution": "Japanese sentences by Tatoeba contributors; modified into word-level SKK training examples. Use --attribution-out for links to the sentence and its contributor.",
    })
    records = []
    for line in bz2.decompress(payload).decode("utf-8").split("\n"):
        if not line:
            continue
        sentence_id, lang, sentence = line.split("\t", 2)
        sentence = sentence.strip()
        if lang == "jpn" and 14 <= len(sentence) <= 180 and SPOKEN.search(sentence):
            records.append((sentence_id, sentence))
    random.Random(SEED).shuffle(records)
    for sentence_id, sentence in records:
        yield sentence, f"https://tatoeba.org/en/sentences/show/{sentence_id}"


def load_wiki(cache, source, verify):
    expected = source.get("pages", {})
    pages = {}
    source.update({
        "url": f"https://huggingface.co/datasets/{WIKI_DATASET}/tree/{WIKI_REVISION}",
        "viewer_url": WIKI_URL,
        "revision": WIKI_REVISION,
        "snapshot": "2023-01-01",
        "license": "CC BY-SA 3.0 / GFDL; Wikipedia-derived rows use CC BY-SA 3.0",
        "license_url": "https://creativecommons.org/licenses/by-sa/3.0/",
        "attribution": "Japanese Wikipedia contributors (article histories). Article links are reproducible with --attribution-out. Sentences were segmented and converted into word-level SKK training examples.",
        "pages": pages,
    })
    for offset in WIKI_OFFSETS:
        key = str(offset)
        if verify and key not in expected:
            raise ValueError("manifest did not record a required Wikipedia offset")
        query = urlencode({"dataset": WIKI_DATASET, "config": "default", "split": "train",
                           "offset": offset, "length": WIKI_LENGTH})
        url = f"{WIKI_URL}?{query}"
        path = cache / f"wiki-{WIKI_REVISION}-{offset}.json"
        if not path.exists():
            payload, headers = download(url)
            if headers.get("X-Revision") != WIKI_REVISION:
                raise ValueError("Wikipedia viewer did not return the pinned revision")
            if verify and sha256(payload) != expected[key]["sha256"]:
                raise ValueError("Wikipedia viewer page does not match the manifest")
            path.write_bytes(payload)
        payload = path.read_bytes()
        digest = sha256(payload)
        if verify and digest != expected[key]["sha256"]:
            raise ValueError("cached Wikipedia page does not match the manifest")
        pages[key] = {"url": url, "sha256": digest}
        page = json.loads(payload)
        if [article["row_idx"] for article in page["rows"]] != list(range(offset, offset + WIKI_LENGTH)):
            raise ValueError("Wikipedia viewer returned an incomplete or misaligned page")
        for article in page["rows"]:
            if article["truncated_cells"]:
                continue
            row = article["row"]
            for paragraph in row["text"].splitlines():
                paragraph = paragraph.strip()
                if paragraph.startswith(("=", "*", "#", "|")):
                    continue
                for sentence in SENTENCE_BREAK.split(paragraph):
                    sentence = sentence.strip()
                    if 14 <= len(sentence) <= 180 and sentence.endswith(("。", "！", "？")):
                        yield sentence, row["url"]


def parse_row(line):
    fields = line.removesuffix("\n").split("\t")
    if len(fields) != 6 or any("\r" in field or "\n" in field for field in fields):
        raise ValueError("invalid six-field TSV row")
    _, _, reading, skk_reading, okuri, answer = fields
    if not reading or not skk_reading or not answer or reading != skk_reading + okuri:
        raise ValueError("invalid TSV reading, okuri, or answer")
    return fields


def select_rows(stream, indexes, target, seen_sentences, seen_rows, counts, filtered, attributions):
    lines = []
    for sentence, url in stream:
        normalized = norm(sentence)
        if normalized in seen_sentences:
            continue
        seen_sentences.add(normalized)
        matched = [split for split, idx in indexes.items() if idx.sentence_overlaps(sentence)]
        if matched:
            for split in matched:
                filtered[split]["source_sentences"] += 1
            continue
        first_line = len(lines)
        for line in extract_chunk([("", sentence)]):
            fields = parse_row(line)
            matched = [split for split, idx in indexes.items() if idx.row_overlaps(fields)]
            if matched:
                for split in matched:
                    filtered[split]["rows"] += 1
                continue
            if line in seen_rows:
                continue
            seen_rows.add(line)
            lines.append(line)
            counts["with_okuri" if fields[4] else "without_okuri"] += 1
        if len(lines) != first_line:
            attributions.append((first_line + 1, len(lines), url))
        if len(lines) >= target:
            break
    if len(lines) < target:
        raise ValueError(f"source exhausted before reaching {target} rows (found {len(lines)})")
    counts["total"] = len(lines)
    counts["source_sentences"] = len(attributions)
    return lines


def audit(lines, indexes):
    overlaps = dict.fromkeys(indexes, 0)
    for line in lines:
        fields = parse_row(line)
        for split, idx in indexes.items():
            overlaps[split] += idx.row_overlaps(fields)
    return overlaps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ajimee-dir", type=Path, default=ROOT.parent / "AJIMEE-SKK/data")
    parser.add_argument("--raw-dir", type=Path, default=Path("/tmp/weak-domain-ajimee"))
    parser.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache/suzuri-skk/weak-domain-data")
    parser.add_argument("--out", type=Path, default=DATA.with_suffix(".tsv.gz"))
    parser.add_argument("--manifest", type=Path, default=DATA.with_suffix(".manifest.json"))
    parser.add_argument("--attribution-out", type=Path, help="optional TSV of domain, first row, last row, source URL")
    parser.add_argument("--rows-per-domain", type=int, default=20_000)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    try:
        run(args)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        # Don't put benchmark contents from parser exceptions into logs.
        if isinstance(exc, (ValueError, OSError)) and type(exc) in (ValueError, OSError, FileNotFoundError):
            parser.exit(1, f"error: {exc}\n")
        parser.exit(1, f"error: invalid input or failed request ({type(exc).__name__})\n")


def run(args):
    indexes, checks = load_bench(args.ajimee_dir, args.raw_dir)
    filtered = {split: {"source_sentences": 0, "rows": 0} for split in indexes}
    previous = json.loads(args.manifest.read_bytes()) if args.verify_only else {}
    target = previous["selection"]["rows_per_domain"] if args.verify_only else args.rows_per_domain
    if not isinstance(target, int) or target < 1:
        raise ValueError("rows-per-domain must be positive")
    if args.verify_only:
        actual = gzip.decompress(args.out.read_bytes())
        actual_lines = actual.decode("utf-8").rstrip("\n").split("\n") if actual else []
        overlaps = audit(actual_lines, indexes)
        print(f"TSV rows checked: {len(actual_lines)}; item/text row overlaps: {overlaps}")
        if any(overlaps.values()):
            raise ValueError("benchmark overlaps in TSV")
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    _init_worker()
    sources = previous.get("sources", {})
    domains = {}
    lines, seen_sentences, seen_rows = [], set(), set()
    attribution = []
    for domain, loader in (("speech", load_tatoeba), ("general", load_wiki)):
        counts = Counter({"with_okuri": 0, "without_okuri": 0})
        source = sources.setdefault(domain, {})
        refs = []
        stream = loader(args.cache_dir, source, args.verify_only)
        offset = len(lines)
        lines.extend(select_rows(stream, indexes, target, seen_sentences, seen_rows, counts, filtered, refs))
        domains[domain] = dict(counts)
        attribution.extend((domain, offset + first, offset + last, url) for first, last, url in refs)
    payload = "".join(lines).encode("utf-8")
    totals = {key: sum(d[key] for d in domains.values()) for key in ("total", "with_okuri", "without_okuri", "source_sentences")}
    if args.verify_only:
        if payload != actual or sha256(actual) != previous["tsv_sha256"]:
            raise ValueError("TSV does not match the leakage-filtered replay of its source sentences")
        print(f"Full source sentences replayed and checked: {totals['source_sentences']}")
    else:
        overlaps = audit(lines, indexes)
        if any(overlaps.values()):
            raise ValueError("benchmark overlaps in generated TSV")
        manifest = {
            "rows": {**totals, "by_domain": domains},
            "sources": sources,
            "selection": {"rows_per_domain": target, "speech_shuffle_seed": SEED, "wiki_rows_per_offset": WIKI_LENGTH},
            "tsv_sha256": sha256(payload),
            "leakage": {
                "ajimee_bench_revision": BENCH_REVISION,
                "ajimee_bench_url": BENCH_URL,
                "minimum_shared_normalized_substring_characters": MIN_OVERLAP,
                "splits": {
                    split: {**counts, "filtered": filtered[split], "verified_post_build_overlaps": overlaps[split]}
                    for split, counts in checks.items()
                },
            },
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(gzip.compress(payload, mtime=0))
        args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if args.attribution_out:
        with args.attribution_out.open("w", encoding="utf-8") as file:
            for domain, first, last, url in attribution:
                file.write(f"{domain}\t{first}\t{last}\t{url}\n")
    print(f"Rows by domain: {domains}")
    for split, checked in checks.items():
        print(f"{split}: {checked['items_checked']} benchmark items, "
              f"{checked['upstream_records_checked']} upstream records, "
              f"{checked['distinct_normalized_source_texts_checked']} normalized source texts; "
              f"filtered={filtered[split]}; verified overlaps={overlaps[split]}")


if __name__ == "__main__":
    main()
