#!/usr/bin/env python3
"""Merge base SKK dictionary + modern/extra + vocaloid + subculture + GAMES (v1.1) + jawiki + mined characters
into `dicts/merged_v9_games.utf8.skk` WITHOUT displacing common-word rankings!
"""

from __future__ import annotations

from pathlib import Path

from build_merged_dict_v8 import merge_layer, parse_skk


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    base_path = root.parent / "suzuri-nn/artifacts/skk_dicts/merged_v7.utf8.skk"
    extra_path = root / "dicts/SKK-JISYO.suzuri-extra.utf8"
    modern_path = root / "dicts/SKK-JISYO.suzuri-modern.utf8"
    vocaloid_path = root / "dicts/SKK-JISYO.suzuri-vocaloid-special.utf8"
    subculture_path = root / "dicts/SKK-JISYO.suzuri-subculture.utf8"
    games_path = root / "dicts/SKK-JISYO.suzuri-games.utf8"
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
    print(f"  Base: {len(ari):,} ari keys, {len(nasi):,} nasi keys, {base_entries:,} entries")

    for name, path, default_ann, is_wiki, is_bulk, cap, ex_lim in [
        ("suzuri-extra", extra_path, None, False, False, 48, None),
        ("suzuri-modern", modern_path, "[現代]", False, False, 48, None),
        ("suzuri-vocaloid", vocaloid_path, "[ボカロ・難読]", False, False, 48, None),
        ("suzuri-subculture", subculture_path, "[サブカル]", False, False, 48, None),
        ("suzuri-games", games_path, "[ゲーム]", False, False, 48, None),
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
        if name in ("suzuri-chars-v2", "suzuri-ruby-ateji", "suzuri-vocaloid", "suzuri-subculture", "suzuri-games", "suzuri-modern", "suzuri-wikidata"):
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

    out_path = root / "dicts/merged_v9_games.utf8.skk"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        f.write(";; suzuri-skk merged_v9_games.utf8.skk\n")
        f.write(";; Base SKK + suzuri-extra + suzuri-modern + suzuri-vocaloid + suzuri-subculture + suzuri-games + jawiki + mined characters.\n")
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
