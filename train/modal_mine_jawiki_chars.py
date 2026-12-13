#!/usr/bin/env python3
"""Modal 16-CPU Live Japanese Wikipedia (Dec 2026) Character & Modern Proper-Noun Miner.

Streams `jawiki-latest-pages-articles-multistream.xml.bz2` with parallel `pbzip2 -dc`,
parses all ~1.45M Japanese Wikipedia articles, and extracts:
1. `SKK-JISYO.suzuri-chars.utf8`:
   Anime / manga / light novel / game / VTuber / drama character names from
   `== 登場人物 ==`, `== キャラクター ==`, `== メンバー ==`, `== 所属タレント ==`, etc.
   Extracts BOTH full names (`ごとうひとり /後藤ひとり;[キャラ] ぼっち・ざ・ろっく!/`)
   AND split surname/given names (`にじか /虹夏;[キャラ] ぼっち・ざ・ろっく!/`,
   `たんじろう /炭治郎;[キャラ] 鬼滅の刃/`, `まおまお /猫猫;[キャラ] 薬屋のひとりごと/`),
   plus katakana character names (`ふぇるん /フェルン;[キャラ] 葬送のフリーレン/`).
2. `SKK-JISYO.suzuri-wiki-katakana.utf8`:
   Popular katakana/mixed/English-named modern works, VTuber agencies, games, and tech terms
   (e.g. `ブルーアーカイブ`, `ダンダダン`, `ホロライブ`, `Claude`, `TypeScript`) from article leads
   that standard jawiki SKK dicts often skip.
"""

from __future__ import annotations

import gzip
import re
import subprocess
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

import modal

app = modal.App("suzuri-skk-mine-jawiki-chars")
vol = modal.Volume.from_name("suzuri-skk-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("pbzip2", "curl")
)

DUMP_URL = "https://dumps.wikimedia.org/jawiki/latest/jawiki-latest-pages-articles-multistream.xml.bz2"

CHAR_SECTION_RE = re.compile(
    r"^={2,4}\s*(?:主な)?(?:登場人物|キャラクター|登場キャラクター|主要キャラクター|登場人物・キャスト|登場人物とキャスト|キャスト|メンバー|所属タレント|所属ライバー|所属メンバー|主な所属タレント|キャラクター一覧)[^=]*={2,4}\s*$",
    re.MULTILINE,
)
ANY_H2_RE = re.compile(r"^==[^=].*==\s*$", re.MULTILINE)
TITLE_CHAR_LIST_RE = re.compile(r"(?:の登場人物|のキャラクター|の登場キャラクター|の人物一覧|の登場人物一覧)")

# Patterns to clean wikitext
REF_PAIR_RE = re.compile(r"<ref[^>]*>.*?</ref>", re.DOTALL)
REF_SELF_RE = re.compile(r"<ref[^>]*/\s*>")
COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
TAG_RE = re.compile(r"<[^>]+>")
RUBY_RE = re.compile(r"\{\{(?:Ruby|ruby|読み仮名|振り仮名)\|([^|{}]+)\|([^|{}]+)(?:\|[^}]*)?\}\}")
ILL_RE = re.compile(r"\{\{(?:仮リンク|ill2?)\|([^|{}]+)\|[^}]*\}\}")
VOICE_TMPL_RE = re.compile(r"\{\{[^}]*\}\}")
LINK_PIPE_RE = re.compile(r"\[\[[^\[\]|]+\|([^\[\]]+)\]\]")
LINK_SIMPLE_RE = re.compile(r"\[\[([^\[\]]+)\]\]")

# Character header line: `; Name（reading）` or `* '''Name'''（reading）`
CHAR_DEF_RE = re.compile(
    r"^(?:;+|\*+\s*'{2,3})\s*([^（(\n\r:：—–\-]{1,28}?)\s*(?:'{2,3})?\s*[（(]([^）)\n\r]{1,36})[）)]"
)
# Pure katakana character header without explicit reading: `; フェルン` or `; アーニャ・フォージャー`
CHAR_KATA_RE = re.compile(
    r"^(?:;+|\*+\s*'{2,3})\s*([\u30A1-\u30F6ー・＝=]{2,18})(?:'{2,3})?(?:\s*$|\s*(?:声\s*[-－–—]|CV|演\s*[-－–—]|[:：]))"
)
# Lead paragraph: `'''Surface'''（reading）`
LEAD_RE = re.compile(
    r"'''([^'\n\r（(]{2,26})'''\s*[（(]([^）)\n\r]{2,40})[）)]"
)

HIRA_ONLY_RE = re.compile(r"^[\u3041-\u3096ー]+$")
KATA_ONLY_RE = re.compile(r"^[\u30A1-\u30F6ー・]+$")
HAS_CJK_OR_KATA_OR_ALPHA = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\u30a1-\u30f6A-Za-z]")
BAD_SURF_RE = re.compile(r"[\[\]{}<>|#=*\\/\"'\t\n\r]|曖昧さ回避|一覧|カテゴリ|Template|File:")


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


def clean_wikitext_line(line: str) -> str:
    line = COMMENT_RE.sub("", line)
    line = REF_PAIR_RE.sub("", line)
    line = REF_SELF_RE.sub("", line)
    # Expand {{Ruby|漢|かな}} -> 漢（かな） when standalone, else keep base
    line = ILL_RE.sub(r"\1", line)
    line = LINK_PIPE_RE.sub(r"\1", line)
    line = LINK_SIMPLE_RE.sub(r"\1", line)
    line = TAG_RE.sub("", line)
    return line.strip()


def clean_surface(s: str) -> str:
    s = s.replace("'''", "").replace("''", "").strip()
    # Remove trailing voice actor annotations if leaked
    for sep in (" 声", " CV", " 演", "（", "(", "：", ":", " - ", " — "):
        idx = s.find(sep)
        if idx > 0:
            s = s[:idx].strip()
    s = s.strip("・　 ")
    return s


def clean_work_title(title: str) -> str:
    t = re.sub(r"\s*\([^)]*\)\s*$", "", title).strip()
    t = TITLE_CHAR_LIST_RE.sub("", t).strip()
    if len(t) > 22:
        t = t[:22]
    return t


def is_valid_pair(reading: str, surface: str) -> bool:
    if not (2 <= len(reading) <= 18):
        return False
    if not HIRA_ONLY_RE.match(reading):
        return False
    if not (1 <= len(surface) <= 20):
        return False
    if BAD_SURF_RE.search(surface):
        return False
    if not HAS_CJK_OR_KATA_OR_ALPHA.search(surface):
        return False
    # Exclude pure hiragana surfaces identical to reading
    if surface == reading:
        return False
    # Exclude noisy sentences/descriptions
    if any(ch in surface for ch in "。、！？!?"):
        return False
    return True


def extract_from_page(
    title: str,
    text: str,
    char_entries: dict[tuple[str, str], tuple[int, str]],
    lead_entries: dict[tuple[str, str], tuple[int, str]],
) -> None:
    if ":" in title and any(
        title.startswith(p)
        for p in ("Wikipedia:", "Template:", "Category:", "Help:", "Portal:", "File:", "MediaWiki:", "Module:", "プロジェクト:")
    ):
        return
    if text.startswith("#REDIRECT") or text.startswith("#転送"):
        return

    text_len = len(text)
    if text_len < 400:
        return

    work = clean_work_title(title)
    # Weight popularity by article length (major anime/games/VTubers have huge rich articles!)
    base_pop = min(text_len, 250_000)

    def add_char(rd: str, surf: str, pop: int) -> None:
        if not is_valid_pair(rd, surf):
            return
        key = (rd, surf)
        prev = char_entries.get(key)
        if prev is None or pop > prev[0]:
            char_entries[key] = (pop, work)

    def add_lead(rd: str, surf: str, pop: int) -> None:
        if not is_valid_pair(rd, surf):
            return
        key = (rd, surf)
        prev = lead_entries.get(key)
        if prev is None or pop > prev[0]:
            lead_entries[key] = (pop, work)

    # 1. Lead paragraph extraction for popular katakana / English / modern terms
    if text_len >= 2500:
        lead_chunk = clean_wikitext_line(text[:800].replace("\n", " "))
        m = LEAD_RE.search(lead_chunk)
        if m:
            raw_surf = clean_surface(m.group(1))
            raw_rd_part = m.group(2).split("、")[0].split("，")[0].split(",")[0].split(";")[0].split("；")[0].strip()
            rd = to_hiragana(raw_rd_part)
            if rd and raw_surf:
                surf_compact = raw_surf.replace(" ", "").replace("　", "")
                # Capture modern katakana/alpha/mixed terms (e.g. Claude, TypeScript, ブルーアーカイブ, ちいかわ)
                if (KATA_ONLY_RE.match(surf_compact) or re.search(r"[A-Za-z]", surf_compact) or len(surf_compact) <= 12):
                    add_lead(rd, surf_compact, base_pop)
        # Also pure-katakana article titles (e.g. ブルーアーカイブ, ダンダダン, ホロライブ, 葬送のフリーレン)
        clean_t = re.sub(r"\s*\([^)]*\)\s*$", "", title).strip()
        if 3 <= len(clean_t) <= 18 and KATA_ONLY_RE.match(clean_t) and text_len >= 4000:
            rd = to_hiragana(clean_t)
            if rd:
                add_lead(rd, clean_t, base_pop)

    # 2. Character-section extraction
    is_char_article = bool(TITLE_CHAR_LIST_RE.search(title))
    sections: list[str] = []
    if is_char_article:
        sections.append(text)
    else:
        for sm in CHAR_SECTION_RE.finditer(text):
            sec_start = sm.end()
            # Collect until the next level-2 heading
            nm = ANY_H2_RE.search(text, sec_start)
            sec_end = nm.start() if nm else min(len(text), sec_start + 80_000)
            sections.append(text[sec_start:sec_end])

    if not sections:
        return

    # Boost character-dedicated pages slightly
    if is_char_article:
        base_pop = max(base_pop, 40_000)

    for sec in sections:
        order_idx = 0
        for raw_line in sec.splitlines():
            s = raw_line.strip()
            if not s or (s[0] != ";" and s[0] != "*"):
                continue
            if len(s) > 400:
                s = s[:400]

            # Handle explicit {{Ruby|漢字|よみ}} inside character headers first
            if "{{Ruby|" in s or "{{ruby|" in s or "{{読み仮名|" in s:
                rubies = RUBY_RE.findall(s[:160])
                if rubies:
                    # Only take rubies from the header prefix before voice actor info
                    head_cut = s[:120]
                    for cut_tok in ("声 -", "CV", "演 -", "：", ":"):
                        ci = head_cut.find(cut_tok)
                        if ci > 0:
                            head_cut = head_cut[:ci]
                    head_rubies = RUBY_RE.findall(head_cut)
                    if head_rubies:
                        full_s = "".join(b.strip() for b, _ in head_rubies)
                        full_r = "".join(to_hiragana(r) for _, r in head_rubies)
                        pop = max(1, base_pop - order_idx * 40)
                        if full_r and full_s:
                            add_char(full_r, full_s, pop)
                        for b, r in head_rubies:
                            br = to_hiragana(r)
                            bs = b.strip()
                            if br and len(br) >= 2 and len(bs) >= 2:
                                add_char(br, bs, pop // 2)
                        order_idx += 1
                        continue

            line = clean_wikitext_line(VOICE_TMPL_RE.sub("", s))
            if not line:
                continue

            pop = max(1, base_pop - order_idx * 40)

            m = CHAR_DEF_RE.match(line)
            if m:
                raw_surf = clean_surface(m.group(1))
                raw_rd = m.group(2).split("、")[0].split("，")[0].split(",")[0].split("/")[0].split("／")[0].strip()
                # Skip English-only parentheticals like `(Protagonist)` or `(CV: ...)`
                if re.search(r"[A-Za-z0-9]|声|演|初登場|参照", raw_rd):
                    pass
                else:
                    # Handle space/nakaguro-separated surname + given name cleanly!
                    surf_parts = [p for p in re.split(r"[\s　・]+", raw_surf) if p]
                    rd_parts = [p for p in re.split(r"[\s　・]+", raw_rd) if p]

                    full_rd = to_hiragana(raw_rd)
                    full_surf = raw_surf.replace(" ", "").replace("　", "")
                    if full_rd and full_surf:
                        add_char(full_rd, full_surf, pop)
                        order_idx += 1

                    # If surname + given name align 2-to-2 (e.g. `竈門 炭治郎` / `かまど たんじろう`)
                    if len(surf_parts) == 2 and len(rd_parts) == 2:
                        for sp, rp in zip(surf_parts, rd_parts):
                            pr = to_hiragana(rp)
                            if pr and len(pr) >= 2 and (len(sp) >= 2 or (len(sp) == 1 and len(pr) >= 3)):
                                add_char(pr, sp, pop // 2)
                    continue

            mk = CHAR_KATA_RE.match(line)
            if mk:
                ksurf = mk.group(1).strip("・")
                krd = to_hiragana(ksurf)
                if krd and len(krd) >= 2:
                    add_char(krd, ksurf, pop)
                    order_idx += 1
                if "・" in ksurf:
                    for part in ksurf.split("・"):
                        if 2 <= len(part) <= 10:
                            prd = to_hiragana(part)
                            if prd and len(prd) >= 2:
                                add_char(prd, part, pop // 2)


@app.function(
    image=image,
    cpu=16.0,
    memory=24576,
    volumes={"/data": vol},
    timeout=2400,
)
def mine_jawiki_remote() -> tuple[bytes, bytes]:
    t0 = time.time()
    print(f"Streaming & parallel-decompressing live Dec 2026 jawiki dump: {DUMP_URL}")
    # Stream curl | pbzip2 -dc -p14 directly into Python (zero 30GB disk write!)
    curl_proc = subprocess.Popen(
        ["curl", "-sSL", "--retry", "3", DUMP_URL],
        stdout=subprocess.PIPE,
    )
    bz_proc = subprocess.Popen(
        ["pbzip2", "-dc", "-p14"],
        stdin=curl_proc.stdout,
        stdout=subprocess.PIPE,
        bufsize=4 * 1024 * 1024,
    )
    assert curl_proc.stdout is not None
    curl_proc.stdout.close()
    assert bz_proc.stdout is not None

    char_entries: dict[tuple[str, str], tuple[int, str]] = {}
    lead_entries: dict[tuple[str, str], tuple[int, str]] = {}

    pages = 0
    in_page = False
    in_text = False
    title = ""
    text_chunks: list[str] = []

    for raw_b in bz_proc.stdout:
        line = raw_b.decode("utf-8", errors="ignore")
        if not in_page:
            if "<page>" in line:
                in_page = True
                title = ""
                text_chunks = []
                in_text = False
            continue

        if not in_text:
            if "<title>" in line:
                s = line.find("<title>") + 7
                e = line.find("</title>", s)
                if e > s:
                    title = (
                        line[s:e]
                        .replace("&amp;", "&")
                        .replace("&quot;", '"')
                        .replace("&lt;", "<")
                        .replace("&gt;", ">")
                    )
            elif "<text" in line:
                gt = line.find(">")
                if gt >= 0:
                    rest = line[gt + 1 :]
                    end_i = rest.find("</text>")
                    if end_i >= 0:
                        text_chunks.append(rest[:end_i])
                    else:
                        text_chunks.append(rest)
                        in_text = True
            elif "</page>" in line:
                in_page = False
        else:
            end_i = line.find("</text>")
            if end_i >= 0:
                text_chunks.append(line[:end_i])
                in_text = False
                pages += 1
                full_text = "".join(text_chunks)
                extract_from_page(title, full_text, char_entries, lead_entries)
                text_chunks = []
                if pages % 100_000 == 0:
                    print(
                        f"  parsed {pages:,} pages ({time.time()-t0:.1f}s) | "
                        f"chars={len(char_entries):,} leads={len(lead_entries):,}"
                    )
            else:
                text_chunks.append(line)

    bz_proc.wait()
    curl_proc.wait()
    print(
        f"Finished parsing {pages:,} jawiki pages in {time.time()-t0:.1f}s | "
        f"raw chars={len(char_entries):,}, leads={len(lead_entries):,}"
    )

    def format_skk(entries: dict[tuple[str, str], tuple[int, str]], header_note: str, tag: str, min_pop: int) -> bytes:
        by_rd: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
        for (rd, surf), (pop, work) in entries.items():
            if pop >= min_pop:
                by_rd[rd].append((pop, surf, work))
        lines = [
            f";; {header_note}",
            ";; okuri-ari entries.",
            ";; okuri-nasi entries.",
        ]
        total_pairs = 0
        for rd in sorted(by_rd.keys()):
            items = by_rd[rd]
            items.sort(key=lambda x: -x[0])
            # Cap per reading to top 12 to keep dictionary clean & fast
            parts = []
            for _, surf, work in items[:12]:
                ann = f"{tag} {work}" if work else tag
                ann = ann.replace("/", "・").replace(";", ":")
                parts.append(f"{surf};{ann}")
                total_pairs += 1
            lines.append(f"{rd} /{'/'.join(parts)}/")
        print(f"Formatted {header_note}: {len(by_rd):,} readings, {total_pairs:,} pairs")
        return ("\n".join(lines) + "\n").encode("utf-8")

    chars_bytes = format_skk(
        char_entries,
        "SKK-JISYO.suzuri-chars.utf8 (mined from jawiki Dec 2026 character sections, CC BY-SA 4.0)",
        "[キャラ]",
        min_pop=1500,
    )
    leads_bytes = format_skk(
        lead_entries,
        "SKK-JISYO.suzuri-wiki-leads.utf8 (mined from jawiki Dec 2026 leads/katakana titles, CC BY-SA 4.0)",
        "[Wiki]",
        min_pop=3000,
    )

    (Path("/data") / "SKK-JISYO.suzuri-chars.utf8.gz").write_bytes(gzip.compress(chars_bytes, compresslevel=6))
    (Path("/data") / "SKK-JISYO.suzuri-wiki-leads.utf8.gz").write_bytes(gzip.compress(leads_bytes, compresslevel=6))
    vol.commit()
    return gzip.compress(chars_bytes, compresslevel=6), gzip.compress(leads_bytes, compresslevel=6)


@app.local_entrypoint()
def main() -> None:
    c_gz, l_gz = mine_jawiki_remote.remote()
    out_dir = Path("artifacts/dicts_raw")
    out_dir.mkdir(parents=True, exist_ok=True)
    c_path = out_dir / "SKK-JISYO.suzuri-chars.utf8"
    l_path = out_dir / "SKK-JISYO.suzuri-wiki-leads.utf8"
    c_path.write_bytes(gzip.decompress(c_gz))
    l_path.write_bytes(gzip.decompress(l_gz))
    print(f"Downloaded {c_path} ({c_path.stat().st_size/(1024*1024):.2f} MB)")
    print(f"Downloaded {l_path} ({l_path.stat().st_size/(1024*1024):.2f} MB)")
