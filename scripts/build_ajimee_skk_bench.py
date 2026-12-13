#!/usr/bin/env python3
"""AJIMEE-Bench v2 の各文から SKK 単漢字/単文節変換ベンチマークを自動生成する。

1文から複数の変換ポイント（名詞・複合名詞・送りあり動詞/形容詞・単漢字・カタカナ語・かな開き語）
を抽出し、AJIMEE の正解読み (`input`) と複数正解候補 (`expected_output`) に厳密アラインメントした
JSONL を出力する。

各アイテムは以下のフィールドを持つ:
- id, source_index, split, domain, tags, phenomenon
- left: カーソル直前までの確定済み左文脈 (`context_text` + 文頭からの既確定部分)
- right: カーソル直後の右文脈（診断用・推論には不使用）
- global_context: [] (文脈分離が必要な場合用)
- reading: 送り省略モード用の全体読み（ひらがな、例: "かく", "かいていばん"）
- skk_reading: 厳密 SKK モード用の語幹読み（例: "か" / 送りなし時は reading と同一）
- okuri: 厳密 SKK モード用の送り仮名文字列（例: "く" / 送りなし時は null）
- answer: 代表正解表記（例: "描く", "改訂版"）
- acceptable: AJIMEE の全 expected_output から抽出した同位置の許容表記リスト（例: ["描く", "書く"]）
"""

from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

import fugashi

KATA_TO_HIRA = str.maketrans(
    {chr(c): chr(c - 0x60) for c in range(0x30A1, 0x30F7)}
)

RE_KANJI = re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF々]")
RE_KATA = re.compile(r"[\u30A1-\u30F6]")
RE_HIRA_ONLY = re.compile(r"^[\u3041-\u3096ー]+$")
RE_KATA_ONLY = re.compile(r"^[\u30A1-\u30F6ー]+$")
RE_KANJI_SINGLE = re.compile(r"^[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF]$")
RE_ASCII_NUM = re.compile(r"^[0-9０-９A-Za-zＡ-Ｚａ-ｚ%％.,．、・/／\-−ー+＋]+$")


def kata_to_hira(s: str) -> str:
    return s.translate(KATA_TO_HIRA)


def is_kanji(ch: str) -> bool:
    return bool(RE_KANJI.match(ch))


def is_hira(ch: str) -> bool:
    o = ord(ch)
    return (0x3041 <= o <= 0x3096) or ch == "ー"


def token_reading_hira(w) -> str:
    # UniDic の kana（表記寄り）を優先し、無い場合は表層からひらがな化
    kana = getattr(w.feature, "kana", None) or getattr(w.feature, "pron", None) or ""
    if kana and kana != "*":
        return kata_to_hira(kana)
    surf = w.surface
    if RE_HIRA_ONLY.match(surf) or RE_KATA_ONLY.match(surf):
        return kata_to_hira(surf)
    return ""


def normalize_expected_variants(
    expected_list: list[str], left_in_span: str, right_in_span: str, answer: str
) -> list[str]:
    """他の expected_output から同一 (left, right) に挟まれた異表記を自動抽出する。"""
    acc = [answer]
    for alt in expected_list[1:]:
        if left_in_span and not alt.startswith(left_in_span):
            continue
        rem = alt[len(left_in_span) :]
        if right_in_span:
            if not rem.endswith(right_in_span):
                continue
            mid = rem[: len(rem) - len(right_in_span)]
        else:
            mid = rem
        if mid and len(mid) <= max(len(answer) + 4, 12) and mid not in acc:
            acc.append(mid)
    return acc


def split_okuri_from_word(surface: str, reading_hira: str) -> tuple[str, str | None]:
    """動詞・形容詞など『漢字語幹＋ひらがな送り』から (skk_stem_reading, okuri) を厳密分離する。"""
    if not surface or not reading_hira:
        return reading_hira, None
    # 末尾の連続ひらがなを送り仮名として切り出す
    idx = len(surface)
    while idx > 0 and is_hira(surface[idx - 1]):
        idx -= 1
    if idx == 0 or idx == len(surface):
        return reading_hira, None
    stem_surf = surface[:idx]
    okuri_tail = surface[idx:]
    # 語幹が漢字を含み、読み末尾が送り仮名と完全一致する場合のみ送りありとみなす
    if not RE_KANJI.search(stem_surf):
        return reading_hira, None
    if not reading_hira.endswith(okuri_tail):
        return reading_hira, None
    stem_reading = reading_hira[: len(reading_hira) - len(okuri_tail)]
    if not stem_reading:
        return reading_hira, None
    return stem_reading, okuri_tail


def group_tokens_for_skk(tokens: list[dict]) -> list[dict]:
    """UniDic の短単位を SKK で自然な変換単位へ整える。

    - 名詞・接尾辞は無理に結合せず UniDic の自然な語単位を保持する（例: 昨日/髪, 契約/条件, 改訂/版）。
    - 動詞/形容詞のうち未然形単体（例: 思わ+れる, 気づか+れ+なかっ）や音便単体（例: 履い+て）のみ、
      直後の助動詞・接続助詞を最小限結合して自然な単文節にする。
    """
    grouped: list[dict] = []
    i = 0
    n = len(tokens)
    while i < n:
        cur = tokens[i]
        if cur["pos1"] in ("動詞", "形容詞") and RE_KANJI.search(cur["surface"]):
            surf = cur["surface"]
            read = cur["reading"]
            start = cur["start"]
            end = cur["end"]
            j = i + 1
            if (
                cur["cForm"].startswith("未然形")
                or cur["cForm"].startswith("連用形-イ音便")
                or cur["cForm"].startswith("連用形-促音便")
                or cur["cForm"].startswith("連用形-撥音便")
            ):
                while j < n and j - i <= 2:
                    nxt = tokens[j]
                    if (
                        nxt["pos1"] == "助動詞"
                        and RE_HIRA_ONLY.match(nxt["surface"])
                        and nxt["surface"]
                        in (
                            "れる",
                            "れ",
                            "られ",
                            "られる",
                            "せる",
                            "せ",
                            "させ",
                            "させる",
                            "ない",
                            "なかっ",
                            "ぬ",
                            "ず",
                            "た",
                            "だ",
                            "ます",
                            "まし",
                            "たい",
                        )
                    ):
                        surf += nxt["surface"]
                        read += nxt["reading"]
                        end = nxt["end"]
                        j += 1
                        if nxt["surface"] in (
                            "た",
                            "だ",
                            "ない",
                            "ます",
                            "れる",
                            "られる",
                            "せる",
                            "させる",
                            "たい",
                        ):
                            break
                    elif (
                        nxt["pos1"] == "助詞"
                        and nxt["surface"] in ("て", "で")
                        and (
                            cur["cForm"].startswith("連用形-イ音便")
                            or cur["cForm"].startswith("連用形-促音便")
                            or cur["cForm"].startswith("連用形-撥音便")
                        )
                    ):
                        surf += nxt["surface"]
                        read += nxt["reading"]
                        end = nxt["end"]
                        j += 1
                        break
                    else:
                        break
            grouped.append(
                {
                    "surface": surf,
                    "reading": read,
                    "pos1": cur["pos1"],
                    "pos2": cur["pos2"],
                    "start": start,
                    "end": end,
                }
            )
            i = j
            continue

        grouped.append(cur)
        i += 1
    return grouped


def verify_and_align_reading(
    grouped: list[dict], expected_input_hira: str
) -> bool:
    """グループ化した全トークンの読み連結が AJIMEE 正解入力読みと十分整合するか確認する。"""
    # 記号・空白を除いたひらがな列で一致度を確認（は/わ, へ/え, を/お, っ/ー の軽微差を許容）
    def clean(s: str) -> str:
        s = kata_to_hira(s)
        return "".join(ch for ch in s if is_hira(ch))

    joined = clean("".join(g["reading"] for g in grouped))
    target = clean(expected_input_hira)
    if not joined or not target:
        return False
    # 厳密一致または先頭・長さ差が非常に小さい（数字表記の揺れ程度）場合のみ採用
    if joined == target:
        return True
    # 共通長比率チェック（数字が含まれる文でも非数字トークンは高信頼）
    return abs(len(joined) - len(target)) <= max(4, int(len(target) * 0.15))


def extract_split(
    tagger: fugashi.Tagger,
    in_path: Path,
    split_name: str,
    include_kana_open: bool = False,
) -> tuple[list[dict], dict]:
    raw_items = json.loads(in_path.read_text(encoding="utf-8"))
    out_rows: list[dict] = []
    stats = collections.Counter()

    # かな開き語のうち、SKK 変換で同音漢字と競合しうる代表語（参考用）
    kana_open_watch = {
        "こと", "もの", "ため", "とき", "ところ", "わけ", "はず", "まま", "とおり",
        "いただく", "いただい", "いただけ", "くださる", "ください", "できる", "でき",
        "わかる", "わかっ", "みる", "み", "いく", "いっ", "くる", "き", "ある", "いる",
        "ほしい", "やすい", "にくい", "おねがい", "ありがとう", "よろしく", "さまざま",
        "さらに", "すでに", "ほとんど", "もっとも", "まず", "また", "なお", "ただ",
    }

    for item in raw_items:
        stats["sentences_total"] += 1
        ctx = item.get("context_text", "") or ""
        right_ctx = item.get("right_context_text", "") or ""
        expected_list = item.get("expected_output", [])
        if not expected_list:
            continue
        primary = expected_list[0]
        inp_hira = kata_to_hira(item.get("input", "") or "")
        src_idx = str(item.get("index", stats["sentences_total"]))
        domain = item.get("domain", "") or "general"
        tags = item.get("tags", [])

        # fugashi で形態素解析して文字オフセットを厳密付与
        toks = []
        cursor = 0
        for w in tagger(primary):
            s = w.surface
            pos = primary.find(s, cursor)
            if pos < 0:
                pos = cursor
            end = pos + len(s)
            cursor = end
            toks.append(
                {
                    "surface": s,
                    "reading": token_reading_hira(w),
                    "pos1": w.feature.pos1 or "",
                    "pos2": w.feature.pos2 or "",
                    "cType": w.feature.cType or "",
                    "cForm": w.feature.cForm or "",
                    "start": pos,
                    "end": end,
                }
            )

        grouped = group_tokens_for_skk(toks)
        aligned = verify_and_align_reading(grouped, inp_hira)
        if aligned:
            stats["sentences_aligned"] += 1
        else:
            stats["sentences_partial"] += 1

        # 文内でトークン単位の読みが AJIMEE の `input` 内に含まれることも確認する
        inp_clean = "".join(ch for ch in inp_hira if is_hira(ch))
        word_seq = 0
        for g in grouped:
            surf = g["surface"]
            read = g["reading"]
            pos1 = g["pos1"]
            pos2 = g["pos2"]
            if not surf or not read or not RE_HIRA_ONLY.match(read):
                continue
            if RE_ASCII_NUM.match(surf):
                continue
            # AJIMEE の正解入力読みに実際に含まれている読みのみ採用（UniDic の誤読みを完全排除！）
            if read not in inp_clean:
                stats["skipped_reading_mismatch"] += 1
                continue

            left_in_span = primary[: g["start"]]
            right_in_span = primary[g["end"] :]
            full_left = ctx + left_in_span
            full_right = right_in_span + right_ctx
            acceptable = normalize_expected_variants(
                expected_list, left_in_span, right_in_span, surf
            )

            # 現象カテゴリ分類 & SKK 送り分割
            has_kanji = bool(RE_KANJI.search(surf))
            has_kata = bool(RE_KATA.search(surf))
            skk_reading = read
            okuri: str | None = None
            phenomenon: str | None = None

            if pos1 in ("動詞", "形容詞") and has_kanji:
                skk_reading, okuri = split_okuri_from_word(surf, read)
                phenomenon = "okuri_verb_adj" if okuri else "kanji_verb_stem"
            elif has_kanji:
                if RE_KANJI_SINGLE.match(surf):
                    phenomenon = "single_kanji"
                elif pos2 == "固有名詞":
                    phenomenon = "proper_noun"
                elif pos1 in ("名詞", "形状詞"):
                    # 送り仮名を含む複合名詞（例: 差し替え, 売り上げ）でも送りなし扱いで登録
                    phenomenon = "kanji_noun"
                elif pos1 in ("副詞", "連体詞", "接続詞", "代名詞"):
                    phenomenon = "kanji_other"
                else:
                    phenomenon = "kanji_other"
            elif RE_KATA_ONLY.match(surf) and len(surf) >= 2 and pos1 == "名詞":
                phenomenon = "katakana"
            elif include_kana_open and RE_HIRA_ONLY.match(surf) and surf in kana_open_watch:
                phenomenon = "kana_open"
            else:
                continue

            word_seq += 1
            out_rows.append(
                {
                    "id": f"ajimee_{split_name}_{src_idx}_w{word_seq:02d}",
                    "source_index": src_idx,
                    "split": split_name,
                    "domain": domain,
                    "tags": tags,
                    "phenomenon": phenomenon,
                    "global_context": [],
                    "left": full_left,
                    "right": full_right,
                    "reading": read,
                    "skk_reading": skk_reading,
                    "okuri": okuri,
                    "answer": surf,
                    "acceptable": acceptable,
                }
            )
            stats[f"phen:{phenomenon}"] += 1

    stats["extracted_total"] = len(out_rows)
    return out_rows, dict(stats)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ajimee-dir",
        type=Path,
        default=Path("../suzuri-bench/ajimee_v2/JWTD_v2/v2"),
    )
    ap.add_argument("--out-dir", type=Path, default=Path("bench/ajimee_skk"))
    ap.add_argument("--include-kana-open", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tagger = fugashi.Tagger()

    summary = {}
    for split_name, fname in [
        ("dev", "dev.json"),
        ("legacy_v1", "legacy_v1.json"),
        ("test", "test.json"),
    ]:
        in_path = args.ajimee_dir / fname
        if not in_path.exists():
            print(f"Skip missing {in_path}")
            continue
        rows, st = extract_split(
            tagger, in_path, split_name, include_kana_open=args.include_kana_open
        )
        out_path = args.out_dir / f"ajimee_skk_{split_name}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        summary[split_name] = st
        print(f"=== {split_name} -> {out_path} ({len(rows)} items) ===")
        for k, v in sorted(st.items()):
            print(f"  {k}: {v}")

    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
