#!/usr/bin/env python3
"""Download pinned external Japanese text and build bench_skk JSONL.

Install fugashi==1.5.2 and unidic-lite==1.0.8 before running.
Outputs are derived evaluation fixtures, not the upstream benchmark tasks.
Mozc: BSD-3-Clause; JCommonsenseQA: CC BY-SA 4.0; Parakeet: MIT (see NOTICE).
GSD annotations: CC BY-SA 4.0; upstream does not grant blanket rights to the
underlying text. Generate GSD locally rather than redistributing its text.
"""

from __future__ import annotations

import argparse
import json
import re
from importlib.metadata import version
from pathlib import Path
from urllib.request import urlopen

DEFAULT_OUT = Path.home() / ".cache" / "suzuri-skk" / "external_bench"
MOZC = "https://raw.githubusercontent.com/google/mozc/83e3c2bc7dd937cdfaeefc12dffce68a1e4a58bb/src/data/test/quality_regression_test"
JCOMMONSENSEQA = "https://raw.githubusercontent.com/yahoojapan/JGLUE/6f071c09316baae89c3d083a90985b4b1cb9968c/datasets/jcommonsenseqa-v1.3/test-v1.3.json"
JOYO = "https://huggingface.co/datasets/Parakeet-Inc/joyo-kanji-yomi-benchmark-parakeet/resolve/7d2d6a1c6df53d109bfe7386e7ecfa4d2b406e75/data/common_kanji_source.jsonl"
GSD = "https://raw.githubusercontent.com/UniversalDependencies/UD_Japanese-GSD/c662dc96ed5ee5ac0fc8b5e44261557e431f50e6/ja_gsd-ud-test.conllu"
SUITES = (
    "mozc_quality_regression",
    "jcommonsenseqa_test",
    "joyo_yomi_parakeet",
    "ud_ja_gsd_test",
)
KANJI = re.compile(r"[㐀-䶿一-鿿豈-﫿𠀀-𫠟𰀀-𲎯]")
KANA = re.compile(r"[ぁ-ゖァ-ヶーゝゞヽヾ]+")
TO_HIRAGANA = str.maketrans({chr(c): chr(c - 0x60) for c in range(0x30A1, 0x30F7)}
                            | {"ヽ": "ゝ", "ヾ": "ゞ"})
TAG = re.compile(r"([^<>]*)<([^<>]+)>[^<>]*")


def download(url):
    with urlopen(url, timeout=60) as response:
        return response.read().decode("utf-8")


def make_tagger():
    import fugashi
    import unidic_lite

    for package, required in (("fugashi", "1.5.2"), ("unidic-lite", "1.0.8")):
        if version(package) != required:
            raise ValueError(f"{package}=={required} is required")
    return fugashi.Tagger(f'-r /dev/null -d "{unidic_lite.DICDIR}"')


def case(left, reading, answer, phenomenon):
    return {"left": left, "reading": reading, "answer": answer, "phenomenon": phenomenon}


def mozc_rows(sources, tagger):
    seen = set()
    for text in sources:
        for line in text.splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            _, reading, answer, command, *fields = (field for field in line.split("\t") if field)
            if command != "Conversion Expected" or (fields and fields[0] != "0"):
                continue
            pair = (reading, answer)
            if pair in seen:
                continue
            seen.add(pair)
            phenomenon = "single_word" if len(tagger(answer)) == 1 else "phrase"
            yield case("", reading, answer, phenomenon)


def word_rows(texts, tagger):
    for text in texts:
        left = ""
        for word in tagger(text):
            left += word.white_space
            answer = word.surface
            kana = None if word.is_unk else word.feature.kana
            if KANJI.search(answer) and kana and KANA.fullmatch(kana):
                yield case(left, kana.translate(TO_HIRAGANA), answer, "single_word")
            left += answer


def joyo_rows(items):
    for item in items:
        surface = TAG.fullmatch(item["tagged_text"])
        yomi = TAG.fullmatch(item["tagged_yomi"])
        if not surface or not yomi:
            raise ValueError(f"expected one aligned tagged span in {item['key']}")
        left, answer = surface.groups()
        reading = yomi[2].translate(TO_HIRAGANA)
        phenomenon = "single_kanji" if KANJI.fullmatch(answer) else "whole_word"
        yield case(left, reading, answer, phenomenon)


def json_rows(text):
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def gsd_sentences(text):
    prefix = "# text = "
    return [line[len(prefix):] for line in text.splitlines() if line.startswith(prefix)]


def checked(items, expected, suite):
    if len(items) != expected:
        raise ValueError(f"{suite}: expected {expected} source cases, got {len(items)}")
    return items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    tagger = make_tagger()

    mozc = list(mozc_rows((download(f"{MOZC}/{name}.tsv") for name in ("oss", "regression")), tagger))
    questions = checked(json_rows(download(JCOMMONSENSEQA)), 1118, SUITES[1])
    joyo = checked(json_rows(download(JOYO)), 13536, SUITES[2])
    gsd = checked(gsd_sentences(download(GSD)), 543, SUITES[3])
    datasets = (
        checked(mozc, 306, SUITES[0]),
        word_rows((item["question"] for item in questions), tagger),
        joyo_rows(joyo),
        word_rows(gsd, tagger),
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, dataset in zip(SUITES, datasets):
        rows = list(dataset)
        if not rows:
            raise ValueError(f"{name}: no conversion rows")
        path = args.out_dir / f"{name}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as output:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=output)
        print(f"{path}: {len(rows):,} rows")


if __name__ == "__main__":
    main()
