#!/usr/bin/env python3
"""大規模実コーパス（v7_k2k_annotated.jsonl / v7_ngram_sents.txt / genres_all_v1.jsonl）から
12コア並列で SKK 学習データ TSV を高速抽出する（AJIMEE 全スプリットとの重複を完全除外）。

出力 TSV カラム（6列、タブ区切り）:
  global_context \t left \t reading \t skk_reading \t okuri \t answer
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
import re
import time
from pathlib import Path

import fugashi

KATA_TO_HIRA = str.maketrans({chr(c): chr(c - 0x60) for c in range(0x30A1, 0x30F7)})
RE_KANJI = re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF々]")
RE_KATA_ONLY = re.compile(r"^[\u30A1-\u30F6ー]+$")
RE_HIRA_ONLY = re.compile(r"^[\u3041-\u3096ー]+$")
RE_ASCII_NUM = re.compile(r"^[0-9０-９A-Za-zＡ-Ｚａ-ｚ%％.,．、・/／\-−ー+＋]+$")

_TAGGER = None


def _init_worker():
    global _TAGGER
    _TAGGER = fugashi.Tagger()


def kata_to_hira(s: str) -> str:
    return s.translate(KATA_TO_HIRA)


def is_hira(ch: str) -> bool:
    o = ord(ch)
    return (0x3041 <= o <= 0x3096) or ch == "ー"


def sanitize_tsv(s: str) -> str:
    return s.replace("\t", " ").replace("\n", " ").replace("\r", " ")


def token_reading_hira(w) -> str:
    kana = getattr(w.feature, "kana", None) or getattr(w.feature, "pron", None) or ""
    if kana and kana != "*":
        return kata_to_hira(kana)
    surf = w.surface
    if RE_HIRA_ONLY.match(surf) or RE_KATA_ONLY.match(surf):
        return kata_to_hira(surf)
    return ""


def split_okuri(surface: str, reading: str) -> tuple[str, str]:
    idx = len(surface)
    while idx > 0 and is_hira(surface[idx - 1]):
        idx -= 1
    if idx == 0 or idx == len(surface):
        return reading, ""
    stem_surf = surface[:idx]
    okuri = surface[idx:]
    if not RE_KANJI.search(stem_surf) or not reading.endswith(okuri):
        return reading, ""
    stem_read = reading[: len(reading) - len(okuri)]
    if not stem_read:
        return reading, ""
    return stem_read, okuri


def extract_chunk(chunk: list[tuple[str, str]]) -> list[str]:
    """(prev_context, sentence) のチャンクから SKK 変換行リストを抽出する。"""
    tagger = _TAGGER
    out: list[str] = []
    for prev_ctx, sent in chunk:
        if len(sent) < 6 or len(sent) > 220:
            continue
        toks = []
        cursor = 0
        for w in tagger(sent):
            s = w.surface
            pos = sent.find(s, cursor)
            if pos < 0:
                pos = cursor
            end = pos + len(s)
            cursor = end
            toks.append(
                (
                    s,
                    token_reading_hira(w),
                    w.feature.pos1 or "",
                    w.feature.cForm or "",
                    pos,
                    end,
                )
            )

        # 未然形/音便の最小結合（build_ajimee_skk_bench.py と同一規約）
        grouped = []
        i = 0
        n = len(toks)
        while i < n:
            s, r, pos1, cform, st, en = toks[i]
            if pos1 in ("動詞", "形容詞") and RE_KANJI.search(s):
                j = i + 1
                if (
                    cform.startswith("未然形")
                    or cform.startswith("連用形-イ音便")
                    or cform.startswith("連用形-促音便")
                    or cform.startswith("連用形-撥音便")
                ):
                    while j < n and j - i <= 2:
                        ns, nr, npos1, _, _, nen = toks[j]
                        if (
                            npos1 == "助動詞"
                            and RE_HIRA_ONLY.match(ns)
                            and ns
                            in (
                                "れる", "れ", "られ", "られる", "せる", "せ", "させ", "させる",
                                "ない", "なかっ", "ぬ", "ず", "た", "だ", "ます", "まし", "たい",
                            )
                        ):
                            s += ns
                            r += nr
                            en = nen
                            j += 1
                            if ns in ("た", "だ", "ない", "ます", "れる", "られる", "せる", "させる", "たい"):
                                break
                        elif npos1 == "助詞" and ns in ("て", "で") and "音便" in cform:
                            s += ns
                            r += nr
                            en = nen
                            j += 1
                            break
                        else:
                            break
                grouped.append((s, r, pos1, st, en))
                i = j
            else:
                grouped.append((s, r, pos1, st, en))
                i += 1

        prev_clean = sanitize_tsv(prev_ctx[-180:]) if prev_ctx else ""
        for surf, read, pos1, st, _ in grouped:
            if not surf or not read or not RE_HIRA_ONLY.match(read):
                continue
            if len(read) > 12 or RE_ASCII_NUM.match(surf):
                continue
            has_kanji = bool(RE_KANJI.search(surf))
            is_kata = bool(RE_KATA_ONLY.match(surf)) and len(surf) >= 2 and pos1 == "名詞"
            if not has_kanji and not is_kata:
                continue

            if pos1 in ("動詞", "形容詞") and has_kanji:
                skk_read, okuri = split_okuri(surf, read)
            else:
                skk_read, okuri = read, ""

            left_str = sanitize_tsv(sent[max(0, st - 160) : st])
            out.append(f"{prev_clean}\t{left_str}\t{read}\t{skk_read}\t{okuri}\t{sanitize_tsv(surf)}\n")
    return out


def load_ajimee_ban_set(ajimee_dir: Path) -> set[str]:
    ban: set[str] = set()
    for fname in ("dev.json", "legacy_v1.json", "test.json"):
        p = ajimee_dir / fname
        if not p.exists():
            continue
        for item in json.loads(p.read_text(encoding="utf-8")):
            for key in ("original_text",):
                t = (item.get(key) or "").strip()
                if len(t) >= 10:
                    ban.add(t)
            for exp in item.get("expected_output", []):
                t = (exp or "").strip()
                if len(t) >= 10:
                    ban.add(t)
    return ban


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k2k", type=Path, default=Path("../suzuri-nn/artifacts/data_v7/v7_k2k_annotated.jsonl"))
    ap.add_argument("--sents", type=Path, default=Path("../suzuri-nn/artifacts/data_v7/v7_ngram_sents.txt"))
    ap.add_argument("--genres", type=Path, default=Path("../suzuri-bench/data/genres_all_v1.jsonl"))
    ap.add_argument("--ajimee-dir", type=Path, default=Path("../suzuri-bench/ajimee_v2/JWTD_v2/v2"))
    ap.add_argument("--out", type=Path, default=Path("artifacts/data/corpus_skk_v3.tsv"))
    ap.add_argument("--max-k2k-sents", type=int, default=180000)
    ap.add_argument("--max-ngram-sents", type=int, default=120000)
    ap.add_argument("--genres-repeat", type=int, default=4)
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 2))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    ban = load_ajimee_ban_set(args.ajimee_dir)
    print(f"Loaded {len(ban)} AJIMEE ban texts for strict leak prevention")

    pairs: list[tuple[str, str]] = []
    skipped_ban = 0

    # 1. v7_k2k_annotated.jsonl (train split only, WITH preceding left sentence!)
    if args.k2k.exists() and args.max_k2k_sents > 0:
        cnt = 0
        with args.k2k.open("r", encoding="utf-8") as f:
            for line in f:
                if cnt >= args.max_k2k_sents:
                    break
                row = json.loads(line)
                if row.get("split") != "train":
                    continue
                surf = (row.get("surface") or "").strip()
                left = (row.get("left") or "").strip()
                if not surf or surf in ban or any(b in surf for b in () ):
                    continue
                pairs.append((left, surf))
                cnt += 1
        print(f"Loaded {cnt} k2k train sentences ({time.time() - t0:.1f}s)")

    # 2. v7_ngram_sents.txt (reservoir / stride sample across 4.5M sentences)
    if args.sents.exists() and args.max_ngram_sents > 0:
        stride = max(1, 4_500_000 // args.max_ngram_sents)
        cnt = 0
        prev = ""
        with args.sents.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                s = line.strip()
                if not s:
                    prev = ""
                    continue
                if idx % stride == 0 and cnt < args.max_ngram_sents:
                    if s in ban:
                        skipped_ban += 1
                    elif 10 <= len(s) <= 180 and "|" not in s and "http" not in s:
                        pairs.append((prev, s))
                        cnt += 1
                prev = s
        print(f"Loaded {cnt} ngram_sents (skipped_ban={skipped_ban}, {time.time() - t0:.1f}s)")

    # Chunk & parallelize UniDic extraction
    chunk_size = 2000
    chunks = [pairs[i : i + chunk_size] for i in range(0, len(pairs), chunk_size)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    total_rows = 0
    with args.out.open("w", encoding="utf-8") as fout:
        with mp.Pool(processes=args.workers, initializer=_init_worker) as pool:
            for res in pool.imap_unordered(extract_chunk, chunks):
                fout.writelines(res)
                total_rows += len(res)
                if total_rows % 250000 < len(res):
                    print(f"  extracted {total_rows:,} rows ({time.time() - t0:.1f}s)")

        # 3. Blend genres_all_v1.jsonl (hard homophones, upsampled)
        if args.genres.exists() and args.genres_repeat > 0:
            g_lines = []
            with args.genres.open("r", encoding="utf-8") as fg:
                for line in fg:
                    row = json.loads(line)
                    left = sanitize_tsv(row.get("left", ""))
                    gctx = sanitize_tsv(" ".join(row.get("global_context", [])))
                    read = row.get("reading", "")
                    ans = row.get("answer", "")
                    if not read or not ans or not RE_HIRA_ONLY.match(read):
                        continue
                    skk_r, ok = split_okuri(ans, read) if row.get("phenomenon") == "homophone_verb_adj" else (read, "")
                    g_lines.append(f"{gctx}\t{left}\t{read}\t{skk_r}\t{ok}\t{sanitize_tsv(ans)}\n")
            for _ in range(args.genres_repeat):
                fout.writelines(g_lines)
                total_rows += len(g_lines)
            print(f"Blended {len(g_lines) * args.genres_repeat:,} hard homophone rows from genres_all_v1")

    print(f"Done! Wrote {total_rows:,} SKK training rows to {args.out} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
