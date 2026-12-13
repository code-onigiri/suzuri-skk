#!/usr/bin/env python3
"""実コーパス（AJIMEE 除外済み `corpus_skk_v4.tsv`）から、
既存 SKK 辞書に未登録の高頻度語（現代語・複合語・送りあり語幹）を自動抽出し、
`dicts/SKK-JISYO.suzuri-extra.utf8` へ非破壊マージする。
"""

from __future__ import annotations

import collections
import re
from pathlib import Path

RE_HIRA_ONLY = re.compile(r"^[\u3041-\u3096ー]+$")
RE_KANJI = re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF々]")
RE_CLEAN_SURF = re.compile(r"^[\u3400-\u4DBF\u4E00-\u9FFF\u3041-\u3096\u30A1-\u30F6ー々]+$")

KANA_TO_HEAD = {
    "あ": "a", "い": "i", "う": "u", "え": "e", "お": "o",
    "か": "k", "き": "k", "く": "k", "け": "k", "こ": "k",
    "が": "g", "ぎ": "g", "ぐ": "g", "げ": "g", "ご": "g",
    "さ": "s", "し": "s", "す": "s", "せ": "s", "そ": "s",
    "ざ": "z", "じ": "z", "ず": "z", "ぜ": "z", "ぞ": "z",
    "た": "t", "ち": "t", "つ": "t", "て": "t", "と": "t", "っ": "t",
    "だ": "d", "ぢ": "d", "づ": "d", "で": "d", "ど": "d",
    "な": "n", "に": "n", "ぬ": "n", "ね": "n", "の": "n", "ん": "n",
    "は": "h", "ひ": "h", "ふ": "h", "へ": "h", "ほ": "h",
    "ば": "b", "び": "b", "ぶ": "b", "べ": "b", "ぼ": "b",
    "ま": "m", "み": "m", "む": "m", "め": "m", "も": "m",
    "や": "y", "ゆ": "y", "よ": "y",
    "ら": "r", "り": "r", "る": "r", "れ": "r", "ろ": "r",
    "わ": "w",
}


def load_skk_pairs(path: Path) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    ari: dict[str, list[str]] = collections.defaultdict(list)
    nasi: dict[str, list[str]] = collections.defaultdict(list)
    if not path.exists():
        return ari, nasi
    in_ari = False
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith(";;"):
                low = s.lower()
                if "okuri-ari entries" in low:
                    in_ari = True
                elif "okuri-nasi entries" in low:
                    in_ari = False
                continue
            if " " not in s:
                continue
            key, body = s.split(" ", 1)
            body = body.strip()
            if not body.startswith("/"):
                continue
            dst = ari if in_ari else nasi
            for raw in body.strip("/").split("/"):
                if not raw or raw.startswith("[") or raw == "]":
                    continue
                raw = raw.rstrip("]")
                surf = raw.split(";", 1)[0].strip()
                if surf and surf not in dst[key]:
                    dst[key].append(surf)
    return ari, nasi


def main() -> None:
    base_path = Path("../suzuri-nn/artifacts/skk_dicts/merged_v7.utf8.skk")
    extra_path = Path("dicts/SKK-JISYO.suzuri-extra.utf8")
    tsv_path = Path("artifacts/data/corpus_skk_v4.tsv")

    base_ari, base_nasi = load_skk_pairs(base_path)
    ex_ari, ex_nasi = load_skk_pairs(extra_path)

    nasi_counts: collections.Counter[tuple[str, str]] = collections.Counter()
    ari_counts: collections.Counter[tuple[str, str]] = collections.Counter()

    with tsv_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 6:
                continue
            _, _, reading, skk_read, okuri, surf = parts[:6]
            if not reading or not surf or not RE_CLEAN_SURF.match(surf):
                continue
            if okuri:
                head = KANA_TO_HEAD.get(okuri[0])
                if not head or len(surf) <= len(okuri):
                    continue
                stem = surf[: len(surf) - len(okuri)]
                if not RE_KANJI.search(stem) or len(stem) > 5 or len(skk_read) > 7:
                    continue
                key = f"{skk_read}{head}"
                if stem not in base_ari.get(key, ()) and stem not in ex_ari.get(key, ()):
                    ari_counts[(key, stem)] += 1
            else:
                if len(surf) < 2 or len(surf) > 6 or len(reading) > 10:
                    continue
                if not RE_KANJI.search(surf) or not RE_HIRA_ONLY.match(reading):
                    continue
                if surf not in base_nasi.get(reading, ()) and surf not in ex_nasi.get(reading, ()):
                    nasi_counts[(reading, surf)] += 1

    added_ari = 0
    for (key, stem), cnt in ari_counts.most_common():
        if cnt < 12:
            break
        if stem not in ex_ari[key]:
            ex_ari[key].append(stem)
            added_ari += 1
        if added_ari >= 800:
            break

    added_nasi = 0
    for (read, surf), cnt in nasi_counts.most_common():
        if cnt < 12:
            break
        if surf not in ex_nasi[read]:
            ex_nasi[read].append(surf)
            added_nasi += 1
        if added_nasi >= 4000:
            break

    with extra_path.open("w", encoding="utf-8") as f:
        f.write(";; SKK-JISYO.suzuri-extra.utf8 (Apache-2.0)\n")
        f.write(";; 現代日本語・複合動詞・コーパス高頻度未登録語の非破壊拡張オーバーレイ辞書。\n")
        f.write(";; okuri-ari entries.\n")
        for key in sorted(ex_ari):
            f.write(f"{key} /{'/'.join(ex_ari[key])}/\n")
        f.write(";; okuri-nasi entries.\n")
        for key in sorted(ex_nasi):
            f.write(f"{key} /{'/'.join(ex_nasi[key])}/\n")

    print(
        f"Updated {extra_path}: +{added_ari} okuri-ari stems, +{added_nasi} okuri-nasi words "
        f"(total keys: ari={len(ex_ari)}, nasi={len(ex_nasi)})"
    )


if __name__ == "__main__":
    main()
