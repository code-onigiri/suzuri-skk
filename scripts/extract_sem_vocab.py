#!/usr/bin/env python3
"""Extract ~250k Japanese words/stems/cues from SKK dicts + corpus for Ruri-v3-310m static semantic table.

Output TSV (`artifacts/data/sem_vocab_v1.tsv`):
  key \t encode_text
where `key` is the exact lookup string (surface, stem, or content cue) and `encode_text` is the
semantic text passed to `cl-nagoya/ruri-v3-310m` (for okuri-ari verb stems like `鳴` under `なk`,
we encode `鳴く` so single-kanji verb stems carry full verb semantics!).
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

CJK_OR_KATA = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u30a1-\u30f6ー]+")
HAS_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")

HEAD_TO_BASE_KANA = {
    "k": "く",
    "g": "ぐ",
    "s": "す",
    "z": "ず",
    "t": "つ",
    "d": "づ",
    "n": "ぬ",
    "h": "ふ",
    "b": "ぶ",
    "m": "む",
    "r": "る",
    "w": "う",
    "u": "う",
    "i": "い",
    "e": "える",
    "a": "う",
}


def load_skk_terms(paths: list[Path], max_rank_nasi: int = 16, max_rank_ari: int = 12) -> dict[str, str]:
    terms: dict[str, str] = {}
    for p in paths:
        if not p.exists():
            continue
        in_ari = False
        with p.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                if s.startswith(";;"):
                    if "okuri-ari" in s:
                        in_ari = True
                    elif "okuri-nasi" in s:
                        in_ari = False
                    continue
                sp = s.find(" ")
                if sp <= 0:
                    continue
                key = s[:sp].strip()
                body = s[sp + 1 :].strip()
                if not body.startswith("/"):
                    continue
                is_ari = in_ari or (len(key) >= 2 and key[-1].isascii() and key[-1].islower() and not key[0].isascii())
                head = key[-1] if is_ari else ""
                base_kana = HEAD_TO_BASE_KANA.get(head, "")
                lim = max_rank_ari if is_ari else max_rank_nasi
                rank = 0
                for raw in body.strip("/").split("/"):
                    if not raw or raw.startswith("[") or raw.startswith("]"):
                        continue
                    surf = raw.split(";", 1)[0].strip()
                    if not surf or len(surf) > 10:
                        continue
                    if not CJK_OR_KATA.search(surf):
                        continue
                    if rank < lim:
                        if is_ari and base_kana:
                            full_form = surf + base_kana
                            # Store both base form (`鳴く`) and stem (`鳴` -> encoded as `鳴く`)
                            if full_form not in terms:
                                terms[full_form] = full_form
                            if surf not in terms:
                                terms[surf] = full_form
                        else:
                            if surf not in terms:
                                terms[surf] = surf
                    rank += 1
                    if rank >= lim:
                        break
    return terms


def mine_corpus_cues(paths: list[Path], max_cues: int = 90_000, min_count: int = 6) -> list[str]:
    cnt: Counter[str] = Counter()
    for p in paths:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8", errors="ignore") as f:
            for idx, line in enumerate(f):
                if idx >= 2_500_000:
                    break
                for m in CJK_OR_KATA.finditer(line):
                    w = m.group(0)
                    L = len(w)
                    if 2 <= L <= 8:
                        cnt[w] += 1
                    elif L == 1 and HAS_CJK.match(w):
                        cnt[w] += 1
                    if L >= 4 and L <= 10:
                        # Also capture 2-char kanji compounds inside longer runs (matches CollocTable::extract_left_cues)
                        for i in range(0, min(L - 1, 6)):
                            sub = w[i : i + 2]
                            if HAS_CJK.match(sub[0]) and HAS_CJK.match(sub[1]):
                                cnt[sub] += 1
    out = [w for w, c in cnt.most_common(max_cues) if c >= min_count]
    return out


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    terms = load_skk_terms(
        [
            root / "dicts/SKK-JISYO.suzuri-extra.utf8",
            root.parent / "suzuri-nn/artifacts/skk_dicts/merged_v7.utf8.skk",
        ],
        max_rank_nasi=12,
        max_rank_ari=10,
    )
    print(f"SKK dictionary terms: {len(terms):,}")

    cues = mine_corpus_cues(
        [root.parent / "suzuri-nn/artifacts/data_v7/v7_ngram_sents.txt"],
        max_cues=90_000,
        min_count=6,
    )
    added = 0
    for c in cues:
        if c not in terms:
            terms[c] = c
            added += 1
    print(f"Added {added:,} corpus cues -> total unique terms: {len(terms):,}")

    # Cap to 260,000 terms prioritizing corpus-frequent + short/common words
    out_path = root / "artifacts/data/sem_vocab_v1.tsv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Keep corpus cues first, then all SKK terms up to 260k
    cue_set = set(cues)
    ordered = [(k, terms[k]) for k in cues if k in terms]
    for k, v in terms.items():
        if k not in cue_set:
            ordered.append((k, v))
            if len(ordered) >= 260_000:
                break

    with out_path.open("w", encoding="utf-8") as f:
        for k, v in ordered:
            f.write(f"{k}\t{v}\n")
    print(f"Wrote {len(ordered):,} terms -> {out_path} ({out_path.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
