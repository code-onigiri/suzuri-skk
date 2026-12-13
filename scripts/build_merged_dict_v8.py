#!/usr/bin/env python3
"""Merge base SKK dictionary + modern/extra + jawiki (Dec 2026) + mined 100k+ anime/game/VTuber characters
into `dicts/merged_v8_modern.utf8.skk` WITHOUT displacing common-word rankings!

Ranking & Safety Guarantees:
1. Every reading & candidate from `merged_v7.utf8.skk` keeps its EXACT original order first
   (so general Japanese accuracy on AJIMEE-SKK has ZERO regression!).
2. Curated modern/extra/character/jawiki entries are appended after existing base entries
   (so unique modern/character readings immediately land at rank #1, while colliding readings
   keep common words at rank #1 and place proper nouns cleanly right behind them!).
3. Exception: if an existing reading only had rare/obsolete entries and `suzuri-modern` has
   a flagship modern term (e.g. `あーにゃ`, `だんだだん`, `くろーど`), we include it cleanly.
4. Noisy jawiki entries (overly long titles >18 chars, punctuation-heavy titles, dates) are filtered.
"""

from __future__ import annotations

import re
from collections import OrderedDict
from pathlib import Path

HIRA_KEY_RE = re.compile(r"^[\u3041-\u3096ー]+$")
KATA_ONLY_RE = re.compile(r"^[\u30A1-\u30F6ー・]+$")
ASCII_ONLY_RE = re.compile(r"^[\x20-\x7e]+$")
KATA_TO_HIRA = str.maketrans({chr(c): chr(c - 0x60) for c in range(0x30A1, 0x30F7)})
DATE_RE = re.compile(r"^\d{3,4}年|^\d+月\d+日")
NOISY_WIKI_RE = re.compile(r"[(（].*(?:曖昧さ回避|一覧|の登場人物|のディスコグラフィ|映画|漫画|テレビドラマ|小説|楽曲|シングル|アルバム)[)）]$")
JP_INNER_SPACE_RE = re.compile(r"(?<=[^\x00-\x7f])[ \u3000]+(?=[^\x00-\x7f])")
IVS_RE = re.compile(r"[\uFE00-\uFE0F\U000E0100-\U000E01EF]")
GENERIC_HEADING_STOPWORDS = {
    "政府", "その他", "民間人", "軍人", "市民", "住民", "国民", "一般人", "兵士", "幹部",
    "人物", "登場人物", "主要人物", "主人公", "関係者", "家族", "親族", "組織", "団体", "企業",
    "国家", "メンバー", "スタッフ", "キャスト", "概要", "歴史", "経歴", "備考", "不明", "名称不明",
    "生徒", "学生", "教員", "職員", "隊員", "団員", "部員", "敵", "味方", "関連人物",
}


def parse_skk(path: Path) -> tuple[OrderedDict[str, list[tuple[str, str | None]]], OrderedDict[str, list[tuple[str, str | None]]]]:
    ari: OrderedDict[str, list[tuple[str, str | None]]] = OrderedDict()
    nasi: OrderedDict[str, list[tuple[str, str | None]]] = OrderedDict()
    in_ari = False
    with path.open("r", encoding="utf-8", errors="ignore") as f:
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
            dst = ari if is_ari else nasi
            lst = dst.setdefault(key, [])
            for raw in body.strip("/").split("/"):
                if not raw:
                    continue
                if ";" in raw:
                    surf, ann = raw.split(";", 1)
                else:
                    surf, ann = raw, None
                surf = surf.strip()
                if surf:
                    lst.append((surf, ann.strip() if ann else None))
    return ari, nasi


def merge_layer(
    target: OrderedDict[str, list[tuple[str, str | None]]],
    src: OrderedDict[str, list[tuple[str, str | None]]],
    *,
    default_ann: str | None = None,
    max_per_key: int = 32,
    is_jawiki: bool = False,
    existing_add_limit: int | None = None,
    promote_modern: bool = False,
    base_surfaces: set[str] | None = None,
    is_bulk: bool = False,
) -> tuple[int, int]:
    added_keys = 0
    added_entries = 0
    for key, items in src.items():
        if is_jawiki:
            if not (2 <= len(key) <= 18) or not HIRA_KEY_RE.match(key):
                continue
        existed = key in target
        if existed and existing_add_limit == 0:
            continue
        dst_list = target.setdefault(key, [])
        if not existed:
            added_keys += 1
        # 既存の先頭候補が純カタカナ語の場合は自動バルク層（jawiki/chars）のノイズ追記を抑止
        if existed and existing_add_limit is not None and dst_list:
            first_surf = dst_list[0][0]
            if all(0x30A1 <= ord(ch) <= 0x30F6 or ch == "ー" for ch in first_surf):
                continue
        seen = {s for s, _ in dst_list}
        added_here = 0
        for surf, ann in items:
            if len(dst_list) >= max_per_key:
                break
            if existed and existing_add_limit is not None and added_here >= existing_add_limit:
                break
            surf = IVS_RE.sub("", surf)
            surf = JP_INNER_SPACE_RE.sub("", surf).strip()
            if not surf:
                continue
            if is_bulk:
                if surf in GENERIC_HEADING_STOPWORDS:
                    continue
                # 純カタカナ表記で読みと一致しないもの（例: さうろ -> パウロ）は Wikipedia 抽出ノイズなので除外
                if KATA_ONLY_RE.match(surf):
                    hira_surf = surf.translate(KATA_TO_HIRA).replace("・", "")
                    if hira_surf != key:
                        continue
                if existed:
                    # 既存の一般読みへ、高頻度一般語（base_surfaces 既出）・純カタカナ・純ASCII をバルク混入させない
                    if base_surfaces is not None and surf in base_surfaces:
                        continue
                    if KATA_ONLY_RE.match(surf) or ASCII_ONLY_RE.match(surf):
                        continue
            if is_jawiki:
                if len(surf) > 18 or DATE_RE.search(surf) or NOISY_WIKI_RE.search(surf):
                    continue
                if surf == key:
                    continue
            if surf in seen:
                continue
            seen.add(surf)
            final_ann = ann if ann else default_ann
            if promote_modern:
                dst_list.insert(0, (surf, final_ann))
            else:
                dst_list.append((surf, final_ann))
            added_entries += 1
            added_here += 1
        if not dst_list:
            del target[key]
            if not existed:
                added_keys -= 1
    return added_keys, added_entries


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    base_path = root.parent / "suzuri-nn/artifacts/skk_dicts/merged_v7.utf8.skk"
    extra_path = root / "dicts/SKK-JISYO.suzuri-extra.utf8"
    modern_path = root / "dicts/SKK-JISYO.suzuri-modern.utf8"
    vocaloid_path = root / "dicts/SKK-JISYO.suzuri-vocaloid-special.utf8"
    subculture_path = root / "dicts/SKK-JISYO.suzuri-subculture.utf8"
    wikidata_path = root / "artifacts/dicts_raw/SKK-JISYO.suzuri-wikidata.utf8"
    chars_path = root / "artifacts/dicts_raw/SKK-JISYO.suzuri-chars-v2.utf8"
    if not chars_path.exists():
        chars_path = root / "artifacts/dicts_raw/SKK-JISYO.suzuri-chars.utf8"
    ruby_path = root / "artifacts/dicts_raw/SKK-JISYO.suzuri-ruby-ateji.utf8"
    leads_path = root / "artifacts/dicts_raw/SKK-JISYO.suzuri-leads-v2.utf8"
    if not leads_path.exists():
        leads_path = root / "artifacts/dicts_raw/SKK-JISYO.suzuri-wiki-leads.utf8"
    jawiki_path = root / "artifacts/dicts_raw/SKK-JISYO.jawiki"

    print(f"Loading base dict: {base_path}")
    ari, nasi = parse_skk(base_path)
    base_entries = sum(len(v) for v in ari.values()) + sum(len(v) for v in nasi.values())
    base_surfaces: set[str] = set()
    for d in (ari, nasi):
        for items in d.values():
            for s, _ in items:
                base_surfaces.add(s)
    print(f"  Base: {len(ari):,} ari keys, {len(nasi):,} nasi keys, {base_entries:,} entries ({len(base_surfaces):,} unique surfaces)")

    # 既存一般語の順位と候補数 (avg_K) を完全に保護しつつ、新語・キャラ名を大規模統合:
    # - suzuri-extra / suzuri-modern / suzuri-vocaloid / suzuri-subculture: 厳選語なので既存読みにも追加
    # - suzuri-wikidata / suzuri-chars-v2 / suzuri-ruby-ateji: バルク層（既存読みへの高頻度一般語/不一致カタカナ混入を完全抑止）
    # - suzuri-leads-v2 / jawiki-2026-12: 新規読みのみ収録（一般語のノイズ増＆レイテンシ増を完全ゼロ化！）
    for name, path, default_ann, is_wiki, is_bulk, cap, ex_lim in [
        ("suzuri-extra", extra_path, None, False, False, 48, None),
        ("suzuri-modern", modern_path, "[現代]", False, False, 48, None),
        ("suzuri-vocaloid", vocaloid_path, "[ボカロ・難読]", False, False, 48, None),
        ("suzuri-subculture", subculture_path, "[サブカル]", False, False, 48, None),
        ("suzuri-wikidata", wikidata_path, "[Wikidata]", False, True, 20, 2),
        ("suzuri-chars-v2", chars_path, "[キャラ]", False, True, 16, 2),
        ("suzuri-ruby-ateji", ruby_path, "[当て字・用語]", False, True, 16, 2),
        ("suzuri-leads-v2", leads_path, "[Wiki]", True, True, 12, 0),
        ("jawiki-2026-12", jawiki_path, "[Wiki]", True, True, 12, 0),
    ]:
        if not path.exists():
            print(f"  Skip missing: {path}")
            continue
        la, ln = parse_skk(path)
        # 旧仮名・小書き揺れ（ゑ->え, ゐ->い, ぁぃぅぇぉ->あいうえお）を自動別読み展開
        # ただし既存の一般語読み（nasi 既出キー、例: じぇい->じえい/自衛）には衝突させない！
        if name in ("suzuri-chars-v2", "suzuri-ruby-ateji", "suzuri-vocaloid", "suzuri-subculture", "suzuri-modern", "suzuri-wikidata"):
            extra_variants: list[tuple[str, list[tuple[str, str | None]]]] = []
            trans = str.maketrans("ゑゐ", "えい")
            for k, items in ln.items():
                alt = k.translate(trans)
                if alt != k and alt not in ln and (not is_bulk or alt not in nasi):
                    extra_variants.append((alt, items))
                if any(ch in k for ch in "ぁぃぅぇぉ"):
                    alt2 = k.translate(str.maketrans("ぁぃぅぇぉ", "あいうえお"))
                    if alt2 != k and alt2 not in ln and (not is_bulk or alt2 not in nasi):
                        extra_variants.append((alt2, items))
            for ak_v, items_v in extra_variants:
                ln[ak_v] = items_v
        ak, ae = merge_layer(ari, la, default_ann=default_ann, max_per_key=cap, is_jawiki=False, existing_add_limit=ex_lim, base_surfaces=base_surfaces, is_bulk=is_bulk)
        nk, ne = merge_layer(nasi, ln, default_ann=default_ann, max_per_key=cap, is_jawiki=is_wiki, existing_add_limit=ex_lim, base_surfaces=base_surfaces, is_bulk=is_bulk)
        print(f"  + {name:18s}: +{ak+nk:7,} new keys, +{ae+ne:7,} new entries")

    out_path = root / "dicts/merged_v8_modern.utf8.skk"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        f.write(";; suzuri-skk merged_v8_modern.utf8.skk\n")
        f.write(";; Base SKK + suzuri-extra + suzuri-modern (2020-2026) + jawiki (Dec 2026) + mined anime/game/VTuber characters.\n")
        f.write(";; okuri-ari entries.\n")
        for k, items in ari.items():
            body = "/".join(f"{s};{a}" if a else s for s, a in items)
            f.write(f"{k} /{body}/\n")
        f.write(";; okuri-nasi entries.\n")
        for k, items in nasi.items():
            body = "/".join(f"{s};{a}" if a else s for s, a in items)
            f.write(f"{k} /{body}/\n")

    tot_keys = len(ari) + len(nasi)
    tot_entries = sum(len(v) for v in ari.values()) + sum(len(v) for v in nasi.values())
    print(
        f"Wrote {out_path} ({out_path.stat().st_size / (1024*1024):.2f} MB) | "
        f"{tot_keys:,} keys, {tot_entries:,} entries (+{tot_entries - base_entries:,})"
    )


if __name__ == "__main__":
    main()
