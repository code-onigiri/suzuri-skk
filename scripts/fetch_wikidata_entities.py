#!/usr/bin/env python3
"""Fetch Japanese pop-culture & modern entities with exact kana readings (P1814) from Wikidata SPARQL.

Covers:
- Anime & manga characters, video game characters, fictional humans
- Virtual YouTubers (VTubers)
- Voice synthesizers / Vocaloids
- Japanese voice actors (seiyuu) & musicians/bands
- Anime, manga, light novels, video games

Also emits `(series_or_genre_cue, surface)` pairs for entity co-occurrence boosting!
"""

from __future__ import annotations

import json
import re
import time
import unicodedata
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

ENDPOINT = "https://query.wikidata.org/sparql"
UA = "suzuri-skk-dict-builder/0.2 (https://github.com/suzuri-skk; respectful research batch)"

HIRA_RE = re.compile(r"^[\u3041-\u3096ー]+$")
HAS_CJK_KATA_ALPHA = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\u30a1-\u30f6A-Za-z]")
JP_INNER_SPACE_RE = re.compile(r"(?<=[^\x00-\x7f])[ \u3000]+(?=[^\x00-\x7f])")

QUERIES: list[tuple[str, str, str]] = [
    (
        "VTuber",
        "[VTuber]",
        """
        SELECT DISTINCT ?label ?kana ?workLabel WHERE {
          ?item wdt:P31/wdt:P279* wd:Q55509198 .
          ?item rdfs:label ?label FILTER(LANG(?label)="ja") .
          ?item wdt:P1814 ?kana .
          OPTIONAL { ?item wdt:P108|wdt:P463|wdt:P749 ?work . ?work rdfs:label ?workLabel FILTER(LANG(?workLabel)="ja") }
        } LIMIT 12000
        """,
    ),
    (
        "AnimeMangaChar",
        "[キャラ]",
        """
        SELECT DISTINCT ?label ?kana ?workLabel WHERE {
          ?item wdt:P31 wd:Q15773317 .
          ?item rdfs:label ?label FILTER(LANG(?label)="ja") .
          ?item wdt:P1814 ?kana .
          OPTIONAL { ?item wdt:P1441 ?work . ?work rdfs:label ?workLabel FILTER(LANG(?workLabel)="ja") }
        } LIMIT 15000
        """,
    ),
    (
        "GameChar",
        "[キャラ]",
        """
        SELECT DISTINCT ?label ?kana ?workLabel WHERE {
          ?item wdt:P31 wd:Q1569167 .
          ?item rdfs:label ?label FILTER(LANG(?label)="ja") .
          ?item wdt:P1814 ?kana .
          OPTIONAL { ?item wdt:P1441 ?work . ?work rdfs:label ?workLabel FILTER(LANG(?workLabel)="ja") }
        } LIMIT 15000
        """,
    ),
    (
        "FictionalHuman",
        "[キャラ]",
        """
        SELECT DISTINCT ?label ?kana ?workLabel WHERE {
          ?item wdt:P31 wd:Q15632617 .
          ?item rdfs:label ?label FILTER(LANG(?label)="ja") .
          ?item wdt:P1814 ?kana .
          OPTIONAL { ?item wdt:P1441 ?work . ?work rdfs:label ?workLabel FILTER(LANG(?workLabel)="ja") }
        } LIMIT 15000
        """,
    ),
    (
        "VoiceSynth",
        "[合成音声]",
        """
        SELECT DISTINCT ?label ?kana ?workLabel WHERE {
          { ?item wdt:P31/wdt:P279* wd:Q12078075 } UNION { ?item wdt:P31 wd:Q15773317 ; wdt:P1441 wd:Q261830 }
          ?item rdfs:label ?label FILTER(LANG(?label)="ja") .
          ?item wdt:P1814 ?kana .
          OPTIONAL { ?item wdt:P1441|wdt:P178 ?work . ?work rdfs:label ?workLabel FILTER(LANG(?workLabel)="ja") }
        } LIMIT 5000
        """,
    ),
    (
        "Seiyuu",
        "[声優]",
        """
        SELECT DISTINCT ?label ?kana ?workLabel WHERE {
          ?item wdt:P106 wd:Q622807 ; wdt:P27 wd:Q17 .
          ?item rdfs:label ?label FILTER(LANG(?label)="ja") .
          ?item wdt:P1814 ?kana .
          BIND("声優" AS ?workLabel)
        } LIMIT 15000
        """,
    ),
    (
        "AnimeWork",
        "[アニメ]",
        """
        SELECT DISTINCT ?label ?kana ?workLabel WHERE {
          ?item wdt:P31 wd:Q1107 .
          ?item rdfs:label ?label FILTER(LANG(?label)="ja") .
          ?item wdt:P1814 ?kana .
          BIND("アニメ" AS ?workLabel)
        } LIMIT 12000
        """,
    ),
    (
        "MangaWork",
        "[漫画]",
        """
        SELECT DISTINCT ?label ?kana ?workLabel WHERE {
          ?item wdt:P31 wd:Q21198342 .
          ?item rdfs:label ?label FILTER(LANG(?label)="ja") .
          ?item wdt:P1814 ?kana .
          BIND("漫画" AS ?workLabel)
        } LIMIT 15000
        """,
    ),
    (
        "VideoGame",
        "[ゲーム]",
        """
        SELECT DISTINCT ?label ?kana ?workLabel WHERE {
          ?item wdt:P31 wd:Q7889 .
          ?item rdfs:label ?label FILTER(LANG(?label)="ja") .
          ?item wdt:P1814 ?kana .
          BIND("ゲーム" AS ?workLabel)
        } LIMIT 15000
        """,
    ),
]


def to_hiragana(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    out = []
    for ch in s:
        u = ord(ch)
        if 0x30A1 <= u <= 0x30F6:
            out.append(chr(u - 0x60))
        elif 0x3041 <= u <= 0x3096 or ch == "ー":
            out.append(ch)
        elif ch in " ・　-‐‑–—＝=/":
            continue
        else:
            return ""
    return "".join(out)


def run_sparql(query: str) -> list[dict]:
    url = f"{ENDPOINT}?{urllib.parse.urlencode({'query': query, 'format': 'json'})}"
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/sparql-results+json"})
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data.get("results", {}).get("bindings", [])


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    by_rd: dict[str, list[tuple[str, str]]] = defaultdict(list)
    seen_pairs: set[tuple[str, str]] = set()
    collocs: set[tuple[str, str]] = set()

    for name, tag, q in QUERIES:
        t0 = time.time()
        try:
            rows = run_sparql(q)
        except Exception as e:
            print(f"  [WARN] {name} query failed: {e}")
            continue
        added = 0
        for row in rows:
            surf_raw = row.get("label", {}).get("value", "").strip()
            kana_raw = row.get("kana", {}).get("value", "").strip()
            work_raw = row.get("workLabel", {}).get("value", "").strip()
            if not surf_raw or not kana_raw:
                continue
            surf = JP_INNER_SPACE_RE.sub("", surf_raw).strip()
            rd = to_hiragana(kana_raw)
            if not (2 <= len(rd) <= 20) or not HIRA_RE.match(rd):
                continue
            if not (1 <= len(surf) <= 20) or not HAS_CJK_KATA_ALPHA.search(surf):
                continue
            if surf == rd or any(c in surf for c in "/;\n\r"):
                continue
            ann = f"{tag} {work_raw[:20]}" if work_raw and work_raw != tag.strip("[]") else tag
            ann = ann.replace("/", "・").replace(";", ":")
            if (rd, surf) not in seen_pairs:
                seen_pairs.add((rd, surf))
                by_rd[rd].append((surf, ann))
                added += 1
            if work_raw and len(work_raw) <= 12 and len(surf) <= 10 and work_raw != surf:
                collocs.add((work_raw, surf))
            # Split surname + given name if both have matching spaces
            sp = [p for p in re.split(r"[\s　・]+", surf_raw) if p]
            kp = [p for p in re.split(r"[\s　・]+", kana_raw) if p]
            if len(sp) == 2 and len(kp) == 2:
                for s_part, k_part in zip(sp, kp):
                    s_c = JP_INNER_SPACE_RE.sub("", s_part).strip()
                    k_c = to_hiragana(k_part)
                    if 2 <= len(k_c) <= 12 and 2 <= len(s_c) <= 12 and s_c != k_c and (k_c, s_c) not in seen_pairs:
                        seen_pairs.add((k_c, s_c))
                        by_rd[k_c].append((s_c, ann))
                        added += 1
        print(f"  {name:16s}: fetched {len(rows):6,} rows -> +{added:6,} SKK pairs ({time.time()-t0:.1f}s)")
        time.sleep(1.0)

    out_skk = root / "artifacts/dicts_raw/SKK-JISYO.suzuri-wikidata.utf8"
    out_skk.parent.mkdir(parents=True, exist_ok=True)
    with out_skk.open("w", encoding="utf-8") as f:
        f.write(";; SKK-JISYO.suzuri-wikidata.utf8 (CC0, Wikidata P1814 kana entities)\n")
        f.write(";; okuri-ari entries.\n")
        f.write(";; okuri-nasi entries.\n")
        for rd in sorted(by_rd.keys()):
            parts = [f"{s};{a}" for s, a in by_rd[rd][:12]]
            f.write(f"{rd} /{'/'.join(parts)}/\n")

    out_col = root / "artifacts/dicts_raw/entity_colloc_wikidata.tsv"
    with out_col.open("w", encoding="utf-8") as f:
        for w, s in sorted(collocs):
            f.write(f"{w}\t{s}\t5\n")

    print(
        f"Wrote {out_skk} ({len(by_rd):,} keys, {len(seen_pairs):,} pairs, {out_skk.stat().st_size/(1024*1024):.2f} MB) "
        f"& {len(collocs):,} collocs"
    )


if __name__ == "__main__":
    main()
