#!/usr/bin/env python3
"""Modal 16-CPU Live Japanese Wikipedia (Dec 2026) Super-Parser v2.

Upgrades over v1 to cover ALL broad Japanese pop-culture & modern genres
(Vocaloid/SynthV/VOICEVOX/CeVIO, anime/manga/LN, games, Touhou, gacha, VTuber,
music/Vocaloid-P/songs, tech/IT, skills/terms, novels, sports, etc.):

1. Sub-headings (`=== 表記（よみ） ===` AND `=== 表記 ===` followed by lead `'''表記'''（よみ）`)
   -> Recovers 紲星あかり, 琴葉茜, 東北きりたん, 藤原妹紅, 射命丸文, 楓原万葉, 珊瑚宮心海, 沙花叉クロヱ, 戌亥とこ, etc.!
2. Wikitables (`| 表記 || よみ`, `| '''表記'''（よみ）`, `| {{Ruby|...}}`)
   -> Recovers VOICEVOX, CeVIO, UTAU, SynthV, gacha rosters, song lists, VTuber rosters, spells/techniques!
3. Inline `{{Ruby|漢字|よみ}}` / `{{読み仮名|漢字|よみ}}` anywhere in pop-culture/music/fiction articles
   -> Recovers ateji/furigana terms, technique/spell names (無量空処, 伏魔御廚子, 栗花落カナヲ, etc.) & song titles!
4. Full-article lead extraction `'''表記'''（よみ）` down to 250-byte stubs + Katakana/English/mixed titles!
5. Entity-to-Work/Genre Co-Occurrence Mining (`entity_colloc_jawiki.tsv`):
   Emits `(work_or_topic_cue, entity_surface, count)` pairs so `SuzuriSkkEngine`'s O(1) `colloc` table
   can rank `チェンソーマンの でんじ -> デンジ`, `音楽的同位体の かふ -> 可不`, `薬屋の まおまお -> 猫猫`
   straight to Rank #1 with ZERO extra latency!
"""

from __future__ import annotations

import gzip
import re
import subprocess
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import modal

app = modal.App("suzuri-skk-mine-jawiki-v2")
vol = modal.Volume.from_name("suzuri-skk-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("pbzip2", "curl")
)

DUMP_URL = "https://dumps.wikimedia.org/jawiki/latest/jawiki-latest-pages-articles-multistream.xml.bz2"

TARGET_SECTION_RE = re.compile(
    r"^={2,3}\s*(?:主な)?(?:登場人物|キャラクター|登場キャラクター|主要キャラクター|登場人物・キャスト|登場人物とキャスト|キャスト|"
    r"メンバー|所属タレント|所属ライバー|所属メンバー|主な所属タレント|キャラクター一覧|ユニット|"
    r"音声ライブラリ|ライブラリ|製品一覧|ボイスバンク|収録曲|楽曲|ディスコグラフィ|代表曲|用語|技|必殺技|能力|スタンド|宝具|術式|スペルカード)[^=]*={2,3}\s*$",
    re.MULTILINE,
)
ANY_H2_RE = re.compile(r"^==[^=].*==\s*$", re.MULTILINE)
SUBHEAD_RE = re.compile(r"^={3,5}\s*([^=\n\r]{1,40}?)\s*={3,5}\s*$")
TITLE_LIST_RE = re.compile(
    r"(?:の登場人物|のキャラクター|の登場キャラクター|の人物一覧|の登場人物一覧|一覧|VOCALOID|VOICEROID|VOICEVOX|CeVIO|UTAU|Synthesizer V|ホロライブ|にじさんじ|東方Project|原神|ブルーアーカイブ|崩壊|アイドルマスター|ラブライブ|プロジェクトセカイ|ウマ娘|Fate)"
)

POP_CAT_RE = re.compile(
    r"\[\[Category:[^\]\n]*(?:アニメ|漫画|マンガ|ライトノベル|小説|ゲーム|キャラクター|登場人物|架空の|バーチャルYouTuber|VTuber|"
    r"VOCALOID|ボーカロイド|音声合成|歌声合成|CeVIO|UTAU|Synthesizer|ボカロ|楽曲|ミュージシャン|声優|アイドル|東方Project|"
    r"インターネット|スラング|ソフトウェア|人工知能|プログラミング)"
)

REF_PAIR_RE = re.compile(r"<ref[^>]*>.*?</ref>", re.DOTALL)
REF_SELF_RE = re.compile(r"<ref[^>]*/\s*>")
COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
TAG_RE = re.compile(r"<[^>]+>")
RUBY_RE = re.compile(r"\{\{(?:Ruby|ruby|読み仮名|振り仮名|ルビ)\|([^|{}]{1,20})\|([^|{}]{1,28})(?:\|[^}]*)?\}\}")
ILL_RE = re.compile(r"\{\{(?:仮リンク|ill2?)\|([^|{}]+)\|[^}]*\}\}")
TMPL_RE = re.compile(r"\{\{[^}]*\}\}")
LINK_PIPE_RE = re.compile(r"\[\[[^\[\]|]+\|([^\[\]]+)\]\]")
LINK_SIMPLE_RE = re.compile(r"\[\[([^\[\]]+)\]\]")

# Definition / bullet / table cell `Name（reading）`
NAME_RD_RE = re.compile(
    r"^(?:;+|\*+\s*|\|+\s*!?\s*|!+\s*)?(?:'{2,3})?\s*([^（(\n\r:：—–\-|!]{1,28}?)\s*(?:'{2,3})?\s*[（(]([^）)\n\r]{1,36})[）)]"
)
KATA_HEADER_RE = re.compile(
    r"^(?:;+|\*+\s*'{2,3}|={3,5}\s*)\s*([\u30A1-\u30F6ー・＝=]{2,18})(?:'{2,3}|\s*={3,5})?(?:\s*$|\s*(?:声\s*[-－–—]|CV|演\s*[-－–—]|[:：]))"
)
LEAD_BOLD_RE = re.compile(
    r"'''([^'\n\r（(]{1,28})'''\s*[（(]([^）)\n\r]{2,44})[）)]"
)

HIRA_ONLY_RE = re.compile(r"^[\u3041-\u3096ー]+$")
KATA_ONLY_RE = re.compile(r"^[\u30A1-\u30F6ー・]+$")
HAS_CJK_KATA_ALPHA = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\u30a1-\u30f6A-Za-z]")
JP_INNER_SPACE_RE = re.compile(r"(?<=[^\x00-\x7f])[ \u3000]+(?=[^\x00-\x7f])")
IVS_RE = re.compile(r"[\uFE00-\uFE0F\U000E0100-\U000E01EF]")
BAD_SURF_RE = re.compile(r"[\[\]{}<>|#=*\\/\"'\t\n\r]|曖昧さ回避|一覧|カテゴリ|Template|File:")
CUE_TOKEN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\u30a1-\u30f6ー]{2,10}")


def to_hiragana(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    out = []
    for ch in s:
        u = ord(ch)
        if 0x30A1 <= u <= 0x30F6:
            out.append(chr(u - 0x60))
        elif 0x3041 <= u <= 0x3096 or ch == "ー":
            out.append(ch)
        elif ch in " ・　-‐‑–—＝=/、,":
            continue
        else:
            return ""
    return "".join(out)


def clean_line(s: str) -> str:
    s = COMMENT_RE.sub("", s)
    s = REF_PAIR_RE.sub("", s)
    s = REF_SELF_RE.sub("", s)
    s = ILL_RE.sub(r"\1", s)
    s = LINK_PIPE_RE.sub(r"\1", s)
    s = LINK_SIMPLE_RE.sub(r"\1", s)
    s = TAG_RE.sub("", s)
    return s.strip()


def norm_surface(s: str) -> str:
    s = s.replace("'''", "").replace("''", "").strip()
    s = IVS_RE.sub("", s)
    for sep in (" 声", " CV", " 演", "（", "(", "：", ":", " - ", " — "):
        idx = s.find(sep)
        if idx > 0:
            s = s[:idx].strip()
    s = JP_INNER_SPACE_RE.sub("", s)
    s = s.strip("・　 !|")
    return s


def clean_work_title(title: str) -> str:
    t = re.sub(r"\s*\([^)]*\)\s*$", "", title).strip()
    t = re.sub(r"(?:の登場人物|のキャラクター|の登場キャラクター|の人物一覧|の登場人物一覧)$", "", t).strip()
    return t[:22]


def is_valid_pair(rd: str, surf: str) -> bool:
    if not (2 <= len(rd) <= 20):
        return False
    if not HIRA_ONLY_RE.match(rd):
        return False
    if not (1 <= len(surf) <= 20):
        return False
    if BAD_SURF_RE.search(surf):
        return False
    if not HAS_CJK_KATA_ALPHA.search(surf):
        return False
    if surf == rd:
        return False
    if any(ch in surf for ch in "。、！？!?"):
        return False
    return True


def extract_page(
    title: str,
    text: str,
    char_entries: dict[tuple[str, str], tuple[int, str]],
    ruby_entries: dict[tuple[str, str], tuple[int, str]],
    lead_entries: dict[tuple[str, str], tuple[int, str]],
    colloc_pairs: Counter[tuple[str, str]],
) -> None:
    if ":" in title and any(
        title.startswith(p)
        for p in ("Wikipedia:", "Template:", "Category:", "Help:", "Portal:", "File:", "MediaWiki:", "Module:", "プロジェクト:")
    ):
        return
    if text.startswith("#REDIRECT") or text.startswith("#転送"):
        return
    tlen = len(text)
    if tlen < 250:
        return

    work = clean_work_title(title)
    base_pop = min(tlen, 250_000)
    is_pop = bool(POP_CAT_RE.search(text[-2500:])) or bool(TITLE_LIST_RE.search(title))

    # Work cues for entity co-occurrence (e.g. `鬼滅`, `呪術`, `チェンソーマン`, `薬屋`, `東方`, `ボカロ`, `ホロライブ`)
    work_cues: list[str] = []
    if is_pop:
        for m in CUE_TOKEN_RE.finditer(work):
            tok = m.group(0)
            if 2 <= len(tok) <= 8:
                work_cues.append(tok)
        if len(work) >= 2 and len(work) <= 10 and work not in work_cues:
            work_cues.append(work)
        # Add broad genre cues from categories
        tail_cat = text[-2000:]
        for kw in ("ボカロ", "VOCALOID", "VOICEROID", "VOICEVOX", "CeVIO", "UTAU", "東方", "原神", "ホロライブ", "にじさんじ", "ブルーアーカイブ", "ウマ娘", "アイドルマスター", "ラブライブ", "Fate"):
            if kw in tail_cat or kw in title:
                work_cues.append(kw)
        work_cues = list(dict.fromkeys(work_cues))[:4]

    def add_char(rd: str, surf: str, pop: int, dst=char_entries) -> None:
        if not is_valid_pair(rd, surf):
            return
        k = (rd, surf)
        prev = dst.get(k)
        if prev is None or pop > prev[0]:
            dst[k] = (pop, work)
        if is_pop and pop >= 8000 and len(surf) <= 10 and work_cues:
            for wc in work_cues:
                if wc != surf:
                    colloc_pairs[(wc, surf)] += 1

    # 1. Lead paragraph extraction (works down to 250-byte stubs for pop-culture / >= 2000 for general)
    if is_pop or tlen >= 2000:
        lead_raw = clean_line(text[:900].replace("\n", " "))
        # Also catch {{Ruby|漢字|よみ}} in the lead!
        for b, r in RUBY_RE.findall(text[:600]):
            rd = to_hiragana(r)
            sf = norm_surface(b)
            if rd and sf:
                add_char(rd, sf, base_pop, lead_entries)
        m = LEAD_BOLD_RE.search(lead_raw)
        if m:
            raw_surf = norm_surface(m.group(1))
            raw_rd_str = re.split(r"[、，,;；/／]", m.group(2))[0].strip()
            if not re.search(r"[A-Za-z0-9]|生年月日|発売|放送", raw_rd_str):
                rd = to_hiragana(raw_rd_str)
                if rd and raw_surf:
                    add_char(rd, raw_surf, base_pop, lead_entries)
        clean_t = re.sub(r"\s*\([^)]*\)\s*$", "", title).strip()
        if 3 <= len(clean_t) <= 18 and KATA_ONLY_RE.match(clean_t) and (is_pop or tlen >= 3000):
            rd = to_hiragana(clean_t)
            if rd:
                add_char(rd, clean_t, base_pop, lead_entries)

    # 2. Inline {{Ruby|漢字|よみ}} across pop-culture / fiction / music articles (catches ateji, skills, songs, characters!)
    if is_pop and ("{{Ruby|" in text or "{{ruby|" in text or "{{読み仮名|" in text or "{{ルビ|" in text):
        ruby_hits = 0
        for b, r in RUBY_RE.findall(text):
            if ruby_hits >= 120:
                break
            sf = norm_surface(b)
            rd = to_hiragana(r)
            if rd and sf and len(sf) <= 16:
                add_char(rd, sf, max(2000, base_pop // 2), ruby_entries)
                ruby_hits += 1

    # 3. Target sections (characters, members, voicebanks, songs, skills, terms)
    is_list_page = bool(TITLE_LIST_RE.search(title))
    sections: list[str] = []
    if is_list_page:
        sections.append(text[:350_000])
    else:
        for sm in TARGET_SECTION_RE.finditer(text):
            s0 = sm.end()
            nm = ANY_H2_RE.search(text, s0)
            s1 = nm.start() if nm else min(len(text), s0 + 100_000)
            sections.append(text[s0:s1])

    if not sections:
        return

    if is_list_page:
        base_pop = max(base_pop, 40_000)

    def handle_name_rd(raw_surf: str, raw_rd_raw: str, pop: int) -> bool:
        raw_rd = re.split(r"[、，,;；/／]", raw_rd_raw)[0].strip()
        if re.search(r"[A-Za-z0-9]|声|演|初登場|参照|発売日|年齢|身長|体重|血液型", raw_rd):
            return False
        surf_parts = [p for p in re.split(r"[\s　・]+", raw_surf.strip()) if p]
        rd_parts = [p for p in re.split(r"[\s　・]+", raw_rd) if p]
        full_rd = to_hiragana(raw_rd)
        full_surf = norm_surface(raw_surf)
        ok = False
        if full_rd and full_surf:
            add_char(full_rd, full_surf, pop)
            ok = True
        if len(surf_parts) == 2 and len(rd_parts) == 2:
            for sp, rp in zip(surf_parts, rd_parts):
                sp_c = norm_surface(sp)
                pr = to_hiragana(rp)
                if pr and len(pr) >= 2 and (len(sp_c) >= 2 or (len(sp_c) == 1 and len(pr) >= 3)):
                    add_char(pr, sp_c, pop // 2)
        return ok

    for sec in sections:
        order_idx = 0
        lines = sec.splitlines()
        n_lines = len(lines)
        for li, raw_line in enumerate(lines):
            s = raw_line.strip()
            if not s:
                continue
            if len(s) > 450:
                s = s[:450]

            pop = max(1, base_pop - order_idx * 35)

            # 3A. Sub-heading `=== 名前（よみ） ===` or `=== 名前 ===`
            shm = SUBHEAD_RE.match(s)
            if shm:
                h_inner = clean_line(TMPL_RE.sub("", shm.group(1)))
                m_nr = NAME_RD_RE.match(h_inner)
                if m_nr and handle_name_rd(m_nr.group(1), m_nr.group(2), pop):
                    order_idx += 1
                    continue
                # Check if next 1..2 lines have `'''名前'''（よみ）` or `; 名前（よみ）`
                h_surf = norm_surface(h_inner)
                if h_surf and KATA_ONLY_RE.match(h_surf) and 2 <= len(h_surf) <= 16:
                    rd = to_hiragana(h_surf)
                    if rd:
                        add_char(rd, h_surf, pop)
                        order_idx += 1
                elif h_surf and 2 <= len(h_surf) <= 16 and li + 1 < n_lines:
                    nxt = clean_line(TMPL_RE.sub("", lines[li + 1].strip()[:220]))
                    mn = LEAD_BOLD_RE.search(nxt) or NAME_RD_RE.match(nxt)
                    if mn and handle_name_rd(mn.group(1), mn.group(2), pop):
                        order_idx += 1
                continue

            # 3B. Wikitable rows: `| 表記 || よみ` or `| '''表記'''（よみ）`
            if s.startswith("|") and not s.startswith("|-") and not s.startswith("|}") and not s.startswith("|+"):
                # Split cells by `||`
                raw_cells = s.lstrip("|!").split("||")
                cleaned_cells = []
                for rc in raw_cells[:4]:
                    # Strip table cell styling like `style="..." | text`
                    if "|" in rc:
                        rc = rc.rsplit("|", 1)[-1]
                    # Check inline Ruby in cell first
                    for b, r in RUBY_RE.findall(rc):
                        rd = to_hiragana(r)
                        sf = norm_surface(b)
                        if rd and sf:
                            add_char(rd, sf, pop)
                    cleaned_cells.append(clean_line(TMPL_RE.sub("", rc)))
                # Case 1: cell 0 has `表記（よみ）`
                if cleaned_cells:
                    m0 = NAME_RD_RE.match(cleaned_cells[0])
                    if m0 and handle_name_rd(m0.group(1), m0.group(2), pop):
                        order_idx += 1
                        continue
                # Case 2: cell 0 is Surface, cell 1 is Reading (classic VOICEVOX/character/song table!)
                if len(cleaned_cells) >= 2:
                    c0 = norm_surface(cleaned_cells[0])
                    c1 = cleaned_cells[1].strip()
                    if c0 and c1 and len(c0) <= 16 and len(c1) <= 24:
                        rd1 = to_hiragana(c1)
                        if rd1 and is_valid_pair(rd1, c0):
                            add_char(rd1, c0, pop)
                            order_idx += 1
                            continue
                # Case 3: Pure katakana name in cell 0 of character/voicebank table
                if cleaned_cells and is_pop:
                    c0 = norm_surface(cleaned_cells[0])
                    if 3 <= len(c0) <= 16 and KATA_ONLY_RE.match(c0):
                        rd0 = to_hiragana(c0)
                        if rd0:
                            add_char(rd0, c0, pop // 2)
                continue

            # 3C. Classic `; ` definition lists & `* '''...'''` bullets
            if s[0] != ";" and s[0] != "*":
                continue

            if "{{Ruby|" in s or "{{ruby|" in s or "{{読み仮名|" in s:
                head_cut = s[:140]
                for cut_tok in ("声 -", "CV", "演 -", "：", ":"):
                    ci = head_cut.find(cut_tok)
                    if ci > 0:
                        head_cut = head_cut[:ci]
                head_rubies = RUBY_RE.findall(head_cut)
                if head_rubies:
                    full_s = norm_surface("".join(b.strip() for b, _ in head_rubies))
                    full_r = "".join(to_hiragana(r) for _, r in head_rubies)
                    if full_r and full_s:
                        add_char(full_r, full_s, pop)
                    for b, r in head_rubies:
                        br = to_hiragana(r)
                        bs = norm_surface(b)
                        if br and len(br) >= 2 and len(bs) >= 2:
                            add_char(br, bs, pop // 2)
                    order_idx += 1
                    continue

            line = clean_line(TMPL_RE.sub("", s))
            if not line:
                continue

            m = NAME_RD_RE.match(line)
            if m and handle_name_rd(m.group(1), m.group(2), pop):
                order_idx += 1
                continue

            mk = KATA_HEADER_RE.match(line)
            if mk:
                ksurf = norm_surface(mk.group(1))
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
def mine_jawiki_v2_remote() -> tuple[bytes, bytes, bytes, bytes]:
    t0 = time.time()
    print(f"Streaming & parallel-decompressing Dec 2026 jawiki (Super-Parser v2): {DUMP_URL}")
    curl_proc = subprocess.Popen(["curl", "-sSL", "--retry", "3", DUMP_URL], stdout=subprocess.PIPE)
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
    ruby_entries: dict[tuple[str, str], tuple[int, str]] = {}
    lead_entries: dict[tuple[str, str], tuple[int, str]] = {}
    colloc_pairs: Counter[tuple[str, str]] = Counter()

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
                extract_page(title, "".join(text_chunks), char_entries, ruby_entries, lead_entries, colloc_pairs)
                text_chunks = []
                if pages % 150_000 == 0:
                    print(
                        f"  parsed {pages:,} pages ({time.time()-t0:.1f}s) | "
                        f"chars={len(char_entries):,} ruby={len(ruby_entries):,} "
                        f"leads={len(lead_entries):,} collocs={len(colloc_pairs):,}"
                    )
            else:
                text_chunks.append(line)

    bz_proc.wait()
    curl_proc.wait()
    print(
        f"Done {pages:,} pages in {time.time()-t0:.1f}s | "
        f"chars={len(char_entries):,} ruby={len(ruby_entries):,} "
        f"leads={len(lead_entries):,} collocs={len(colloc_pairs):,}"
    )

    def format_skk(entries: dict[tuple[str, str], tuple[int, str]], note: str, tag: str, min_pop: int, cap: int = 12) -> bytes:
        by_rd: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
        for (rd, surf), (pop, work) in entries.items():
            if pop >= min_pop:
                by_rd[rd].append((pop, surf, work))
        out = [f";; {note}", ";; okuri-ari entries.", ";; okuri-nasi entries."]
        pairs = 0
        for rd in sorted(by_rd.keys()):
            items = sorted(by_rd[rd], key=lambda x: -x[0])[:cap]
            parts = []
            for _, sf, wk in items:
                ann = f"{tag} {wk}" if wk else tag
                ann = ann.replace("/", "・").replace(";", ":")
                parts.append(f"{sf};{ann}")
                pairs += 1
            out.append(f"{rd} /{'/'.join(parts)}/")
        print(f"Formatted {note}: {len(by_rd):,} readings, {pairs:,} pairs")
        return gzip.compress(("\n".join(out) + "\n").encode("utf-8"), compresslevel=6)

    c_gz = format_skk(char_entries, "SKK-JISYO.suzuri-chars-v2.utf8", "[キャラ]", min_pop=1200, cap=12)
    r_gz = format_skk(ruby_entries, "SKK-JISYO.suzuri-ruby-ateji.utf8", "[当て字・用語]", min_pop=2500, cap=10)
    l_gz = format_skk(lead_entries, "SKK-JISYO.suzuri-leads-v2.utf8", "[Wiki]", min_pop=1500, cap=10)

    # Top 400k entity co-occurrences (work_cue \t entity_surface \t count)
    col_lines = [f"{w}\t{e}\t{cnt}" for (w, e), cnt in colloc_pairs.most_common(400_000)]
    col_gz = gzip.compress(("\n".join(col_lines) + "\n").encode("utf-8"), compresslevel=6)
    print(f"Formatted entity_colloc_jawiki.tsv: {len(col_lines):,} pairs")

    for name, data in [
        ("SKK-JISYO.suzuri-chars-v2.utf8.gz", c_gz),
        ("SKK-JISYO.suzuri-ruby-ateji.utf8.gz", r_gz),
        ("SKK-JISYO.suzuri-leads-v2.utf8.gz", l_gz),
        ("entity_colloc_jawiki.tsv.gz", col_gz),
    ]:
        (Path("/data") / name).write_bytes(data)
    vol.commit()
    return c_gz, r_gz, l_gz, col_gz


@app.local_entrypoint()
def main() -> None:
    c_gz, r_gz, l_gz, col_gz = mine_jawiki_v2_remote.remote()
    out_dir = Path("artifacts/dicts_raw")
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, gz in [
        ("SKK-JISYO.suzuri-chars-v2.utf8", c_gz),
        ("SKK-JISYO.suzuri-ruby-ateji.utf8", r_gz),
        ("SKK-JISYO.suzuri-leads-v2.utf8", l_gz),
        ("entity_colloc_jawiki.tsv", col_gz),
    ]:
        p = out_dir / fname
        p.write_bytes(gzip.decompress(gz))
        print(f"Downloaded {p} ({p.stat().st_size / (1024*1024):.2f} MB)")
