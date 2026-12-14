#!/usr/bin/env python3
"""Build `dicts/ja_en_v1.tsv` (Japanese hiragana reading -> English translations) from JMdict_e.gz.

Output format (UTF-8, strictly sorted by `reading` for O(log N) Rust binary search):
    <hira_reading>\t<katakana_loanword_en1|...>\t<semantic_en1|...>

Layer 1 (col 2, K): Katakana loanword readings (e.g. `てくのろじー` -> `technology`),
                    surfaced unobtrusively inside `▽` candidates behind Japanese.
Layer 2 (col 3, M): Semantic Japanese->English translations (e.g. `ぎじゅつ` -> `technology|technique|engineering`),
                    surfaced on demand via `Action::JaToEnConvert` (default `Ctrl+e`).

Attribution: JMdict / EDICT (Electronic Dictionary Research and Development Group), CC BY-SA 4.0.
"""

from __future__ import annotations

import gzip
import re
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JMDICT_PATH = ROOT / "artifacts/dicts_raw/JMdict_e.gz"
EN_LEX_PATH = ROOT / "dicts/english_v1.tsv"
OUT_PATH = ROOT / "dicts/ja_en_v1.tsv"

# Curated high-priority overrides (guaranteed rank #1 for modern tech & daily terms)
CURATED_K: dict[str, list[str]] = {
    "てくのろじー": ["technology"],
    "あーきてくちゃ": ["architecture"],
    "ぱふぉーまんす": ["performance"],
    "れいてんし": ["latency"],
    "れいてんしー": ["latency"],
    "べんちまーく": ["benchmark"],
    "りぽじとり": ["repository"],
    "こんてな": ["container"],
    "でぷろい": ["deploy", "deployment"],
    "りふぁくたりんぐ": ["refactoring"],
    "あるごりずむ": ["algorithm"],
    "でーたべーす": ["database"],
    "ふれーむわーく": ["framework"],
    "らいぶらり": ["library"],
    "いんたーふぇーす": ["interface"],
    "いんたーふぇいす": ["interface"],
    "こんぽーねんと": ["component"],
    "あぷりけーしょん": ["application"],
    "あぷり": ["app", "application"],
    "ぷらぐいん": ["plugin"],
    "わーくふろー": ["workflow"],
    "えーじぇんと": ["agent"],
    "ぷろんぷと": ["prompt"],
    "とーくん": ["token"],
    "もでる": ["model"],
    "べくとる": ["vector"],
    "てんそる": ["tensor"],
    "きゃっしゅ": ["cache"],
    "きゅー": ["queue"],
    "すたっく": ["stack"],
    "さーばー": ["server"],
    "さーば": ["server"],
    "くらいあんと": ["client"],
    "ぶらうざ": ["browser"],
    "たーみなる": ["terminal"],
    "きーぼーど": ["keyboard"],
    "もにたー": ["monitor"],
    "でぃすぷれい": ["display"],
    "せきゅりてぃ": ["security"],
    "ねっとわーく": ["network"],
    "めもり": ["memory"],
    "めもりー": ["memory"],
    "すれっど": ["thread"],
    "ぷろせす": ["process"],
    "かーねる": ["kernel"],
    "こんぱいら": ["compiler"],
    "いんたぷりた": ["interpreter"],
    "でばっぐ": ["debug"],
    "びるど": ["build"],
    "りりーす": ["release"],
    "ばーじょん": ["version"],
    "あっぷでーと": ["update"],
    "だうんろーど": ["download"],
    "あっぷろーど": ["upload"],
    "こみっと": ["commit"],
    "ぶらんち": ["branch"],
    "まーじ": ["merge"],
    "いしゅー": ["issue"],
    "れびゅー": ["review"],
    "こんふぃぐ": ["config", "configuration"],
    "でふぉると": ["default"],
    "おぷしょん": ["option"],
    "ぱらめーた": ["parameter"],
    "ぱらめーたー": ["parameter"],
    "えらー": ["error"],
    "わーにんぐ": ["warning"],
    "めっせーじ": ["message"],
    "ふぁいる": ["file"],
    "ふぉるだ": ["folder"],
    "でぃれくとり": ["directory"],
    "うぃんどう": ["window"],
    "すくりーん": ["screen"],
    "ぼたん": ["button"],
    "めにゅー": ["menu"],
    "ぱねる": ["panel"],
    "だいあろぐ": ["dialog"],
    "うぃじぇっと": ["widget"],
    "れいあうと": ["layout"],
    "すたいる": ["style"],
    "てーま": ["theme"],
    "ふぉんと": ["font"],
    "すくりぷと": ["script"],
    "しんたっくす": ["syntax"],
    "ぷろぐらむ": ["program"],
    "ぷろぐらみんぐ": ["programming"],
    "そふとうぇあ": ["software"],
    "はーどうぇあ": ["hardware"],
    "こんぴゅーた": ["computer"],
    "こんぴゅーたー": ["computer"],
    "しみゅれーしょん": ["simulation"],
    "しゅみれーしょん": ["simulation"],
    "いんふら": ["infrastructure", "infra"],
    "くらうど": ["cloud"],
    "ばっくえんど": ["backend"],
    "ふろんとえんど": ["frontend"],
    "ふるすたっく": ["full-stack", "fullstack"],
    "れすぽんす": ["response"],
    "りくえすと": ["request"],
    "えんどぽいんと": ["endpoint"],
    "みどるうぇあ": ["middleware"],
    "ぷろとこる": ["protocol"],
    "そけっと": ["socket"],
    "すとりーむ": ["stream"],
    "ぱいぷらいん": ["pipeline"],
    "まいくろさーびす": ["microservice"],
    "おーばーへっど": ["overhead"],
    "するーぷっと": ["throughput"],
    "ぼとるねっく": ["bottleneck"],
    "きーばいんど": ["keybind", "keybinding"],
    "しょーとかっと": ["shortcut"],
    "くりっぷぼーど": ["clipboard"],
    "すくりーんしょっと": ["screenshot"],
    "だーくもーど": ["dark mode"],
    "げーむ": ["game"],
    "きゃらくたー": ["character"],
    "すとりーまー": ["streamer"],
    "すぴーどらん": ["speedrun"],
    "まるちぷれい": ["multiplayer"],
    "しんぐるぷれい": ["singleplayer"],
    "こらぼ": ["collab", "collaboration"],
    "いべんと": ["event"],
    "らんきんぐ": ["ranking"],
    "すきる": ["skill"],
    "すてーたす": ["status"],
    "いんべんとり": ["inventory"],
    "だんじょん": ["dungeon"],
    "くえすと": ["quest"],
    "ぼす": ["boss"],
    "あいてむ": ["item"],
    "すてーじ": ["stage"],
    "れべる": ["level"],
    "ぎるど": ["guild"],
    "ぱーてぃー": ["party"],
    "れいど": ["raid"],
    "ぱっち": ["patch"],
    "なーふ": ["nerf"],
    "ばふ": ["buff"],
    "でばふ": ["debuff"],
    "くりてぃかる": ["critical"],
    "だめーじ": ["damage"],
    "ひーらー": ["healer"],
    "たんく": ["tank"],
    "あたっかー": ["attacker"],
    "さぽーと": ["support"],
    "まっちめいきんぐ": ["matchmaking"],
    "らんくまっち": ["ranked match"],
}

CURATED_M: dict[str, list[str]] = {
    "ぎじゅつ": ["technology", "technique", "engineering", "skill"],
    "せってい": ["settings", "config", "configuration", "setup"],
    "そくど": ["speed", "latency", "velocity", "rate"],
    "かいはつ": ["development", "dev"],
    "じっそう": ["implementation"],
    "せっけい": ["design", "architecture"],
    "けんさく": ["search", "query"],
    "ほぞん": ["save", "storage"],
    "さくじょ": ["delete", "remove"],
    "へんしゅう": ["edit", "editing"],
    "へんかん": ["conversion", "convert", "transform"],
    "にゅうりょく": ["input", "typing"],
    "しゅつりょく": ["output"],
    "ひょうじ": ["display", "view", "render"],
    "がめん": ["screen", "display"],
    "じしょ": ["dictionary", "lexicon"],
    "りれき": ["history"],
    "がくしゅう": ["learning", "training"],
    "すいろん": ["inference"],
    "せいど": ["accuracy", "precision"],
    "けいりょう": ["lightweight"],
    "こうそく": ["fast", "high-speed"],
    "ちえん": ["latency", "delay"],
    "しゅうせい": ["fix", "patch", "correction"],
    "かいぜん": ["improvement", "optimization"],
    "さいてきか": ["optimization"],
    "きほん": ["basic", "default"],
    "しょうさい": ["details", "advanced"],
    "かくちょう": ["extension", "plugin"],
    "ついか": ["add", "addition"],
    "こうしん": ["update", "refresh"],
    "かんりょう": ["complete", "done"],
    "しっぱい": ["failure", "failed", "error"],
    "せいこう": ["success"],
    "しゃしん": ["photo", "photograph", "picture"],
    "おんがく": ["music"],
    "どうが": ["video", "movie"],
    "がぞう": ["image", "picture"],
    "にほんご": ["Japanese"],
    "えいご": ["English"],
    "ほんやく": ["translation", "translate"],
    "じどう": ["auto", "automatic"],
    "しゅどう": ["manual"],
    "むこう": ["disabled", "off"],
    "ゆうこう": ["enabled", "active"],
    "あんぜん": ["safety", "security", "safe"],
    "ひみつ": ["secret", "private"],
    "こうかい": ["public", "publish", "release"],
    "きょうゆう": ["share", "sharing"],
    "せつぞく": ["connection", "connect"],
    "せつだん": ["disconnect"],
    "さいきどう": ["restart", "reboot"],
    "しゅうりょう": ["exit", "quit", "shutdown"],
    "きどう": ["startup", "launch", "boot"],
    "ばぐ": ["bug"],
    "ふぐあい": ["bug", "defect", "issue"],
    "かだい": ["task", "issue", "challenge"],
    "けいかく": ["plan", "schedule"],
    "もくひょう": ["goal", "target"],
    "けっか": ["result", "outcome"],
    "りゆう": ["reason", "cause"],
    "げんいん": ["cause", "root cause"],
    "たいさく": ["workaround", "countermeasure", "fix"],
    "ひかく": ["comparison", "compare"],
    "けんしょう": ["verification", "verify"],
    "きろく": ["record", "log"],
    "ぶんせき": ["analysis", "analytics"],
    "よそく": ["prediction", "forecast"],
    "こうほ": ["candidate"],
    "ぶんみゃく": ["context"],
    "たんご": ["word", "term"],
    "もじ": ["character", "char", "letter"],
    "ぶんしょう": ["sentence", "text"],
    "きごう": ["symbol"],
    "すうじ": ["number", "digit"],
    "ひづけ": ["date"],
    "じこく": ["time"],
    "じかん": ["time", "duration"],
    "きょう": ["today"],
    "あした": ["tomorrow"],
    "きのう": ["yesterday"],
}

GLOSS_RE = re.compile(r"^[A-Za-z][A-Za-z0-9'\- ]{1,26}$")
PAREN_RE = re.compile(r"\([^)]*\)")
BAD_WORDS = {
    "etc", "e.g", "i.e", "esp", "usu", "abbr", "slang", "archaic",
    "derogatory", "vulgar", "dated", "obscure", "idiom", "proverb",
    "prefix", "suffix", "counter", "particle", "auxiliary", "interjection",
    "someone", "something", "oneself", "one's", "person", "thing",
}


def kata_to_hira(s: str) -> str:
    out = []
    for ch in s:
        u = ord(ch)
        if 0x30A1 <= u <= 0x30F6:
            out.append(chr(u - 0x60))
        elif ch == "・" or ch == "　" or ch == " ":
            continue
        else:
            out.append(ch)
    return "".join(out)


def is_all_katakana(s: str) -> bool:
    has_kata = False
    for ch in s:
        u = ord(ch)
        if 0x30A1 <= u <= 0x30F6:
            has_kata = True
        elif ch in ("ー", "・"):
            continue
        else:
            return False
    return has_kata


def is_all_hiragana(s: str) -> bool:
    if not s:
        return False
    for ch in s:
        u = ord(ch)
        if not ((0x3041 <= u <= 0x3096) or ch == "ー"):
            return False
    return True


def load_english_freq() -> tuple[dict[str, float], dict[str, str]]:
    freq: dict[str, float] = {}
    canon: dict[str, str] = {}
    if not EN_LEX_PATH.exists():
        return freq, canon
    with EN_LEX_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            lw = parts[0].strip().lower()
            c = parts[1].strip()
            try:
                z = float(parts[2])
            except ValueError:
                z = 0.0
            freq[lw] = z
            if c and c != lw:
                canon[lw] = c
    return freq, canon


def clean_gloss(raw: str) -> str | None:
    s = PAREN_RE.sub("", raw).strip()
    if s.startswith("to "):
        s = s[3:].strip()
    elif s.startswith("a ") or s.startswith("an "):
        s = s.split(" ", 1)[1].strip()
    elif s.startswith("the "):
        s = s[4:].strip()
    s = re.sub(r"\s+", " ", s).strip(" ,.;:!?-\"'")
    if not s or len(s) < 2 or len(s) > 26:
        return None
    if not GLOSS_RE.match(s):
        return None
    words = s.split(" ")
    if len(words) > 2:
        return None
    for w in words:
        if w.lower() in BAD_WORDS:
            return None
    return s


def priority_bonus(pri_tags: list[str]) -> float:
    score = 0.0
    for tag in pri_tags:
        if tag in ("ichi1", "news1", "spec1", "gai1"):
            score = max(score, 3.0)
        elif tag in ("ichi2", "news2", "spec2", "gai2"):
            score = max(score, 2.0)
        elif tag.startswith("nf"):
            try:
                nf = int(tag[2:])
                score = max(score, 2.8 - 0.03 * nf)
            except ValueError:
                pass
    return score


def main() -> None:
    if not JMDICT_PATH.exists():
        sys.exit(f"Missing {JMDICT_PATH}")

    en_freq, en_canon = load_english_freq()
    print(f"Loaded {len(en_freq)} English frequencies from {EN_LEX_PATH.name}")

    # reading -> {word_lower: (best_score, display_word)}
    k_map: dict[str, dict[str, tuple[float, str]]] = defaultdict(dict)
    m_map: dict[str, dict[str, tuple[float, str]]] = defaultdict(dict)

    n_entries = 0
    with gzip.open(JMDICT_PATH, "rb") as gz:
        context = ET.iterparse(gz, events=("end",))
        for event, elem in context:
            if elem.tag != "entry":
                continue
            n_entries += 1

            # Collect priority tags
            pri_tags: list[str] = []
            for p in elem.findall("./k_ele/ke_pri"):
                if p.text:
                    pri_tags.append(p.text.strip())
            for p in elem.findall("./r_ele/re_pri"):
                if p.text:
                    pri_tags.append(p.text.strip())
            pri_score = priority_bonus(pri_tags)

            # Collect readings (pure katakana entries with no <k_ele> -> Layer K; kanji entries -> Layer M)
            has_kanji = elem.find("./k_ele") is not None
            kata_readings: list[str] = []
            hira_readings: list[str] = []
            for r_ele in elem.findall("./r_ele"):
                reb = r_ele.findtext("reb")
                if not reb:
                    continue
                reb = reb.strip()
                if is_all_katakana(reb):
                    h = kata_to_hira(reb)
                    if is_all_hiragana(h) and 3 <= len(h) <= 18:
                        if not has_kanji:
                            kata_readings.append(h)
                        else:
                            hira_readings.append(h)
                elif is_all_hiragana(reb) and 2 <= len(reb) <= 14:
                    hira_readings.append(reb)

            if not kata_readings and not hira_readings:
                elem.clear()
                continue

            # Collect clean English glosses + lsource
            glosses: list[tuple[str, float, bool]] = []  # (word, score, is_lsource_eng)
            for s_idx, sense in enumerate(elem.findall("./sense")):
                # Skip archaic/obscure/vulgar senses
                miscs = {m.text or "" for m in sense.findall("misc")}
                if any(
                    bad in m.lower()
                    for m in miscs
                    for bad in ("archaic", "obsolete", "obscure", "vulgar", "derogatory")
                ):
                    continue

                sense_decay = 1.0 / (1.0 + 0.35 * s_idx)

                # Explicit English loanword source `<lsource xml:lang="eng">`
                for ls in sense.findall("lsource"):
                    lang = ls.attrib.get("{http://www.w3.org/XML/1998/namespace}lang", "eng")
                    if lang == "eng" and ls.text:
                        cleaned = clean_gloss(ls.text)
                        if cleaned:
                            lw = cleaned.lower()
                            disp = en_canon.get(lw, cleaned)
                            z = en_freq.get(lw, 2.0)
                            glosses.append((disp, (pri_score + 4.0 + 0.5 * z) * sense_decay, True))

                for g_idx, g in enumerate(sense.findall("gloss")):
                    lang = g.attrib.get("{http://www.w3.org/XML/1998/namespace}lang", "eng")
                    if lang != "eng" or not g.text:
                        continue
                    cleaned = clean_gloss(g.text)
                    if not cleaned:
                        continue
                    lw = cleaned.lower()
                    disp = en_canon.get(lw, cleaned)
                    is_single = " " not in lw
                    z = en_freq.get(lw, 0.0)
                    # Strong preference for known frequent single English words
                    word_bonus = (2.2 + 0.65 * z) if (is_single and z > 0.0) else (0.5 if is_single else -0.4)
                    rank_decay = 1.0 / (1.0 + 0.25 * g_idx)
                    sc = (pri_score + word_bonus) * sense_decay * rank_decay
                    glosses.append((disp, sc, False))

            if not glosses:
                elem.clear()
                continue

            # Populate Layer K (katakana loanwords)
            for h in kata_readings:
                bucket = k_map[h]
                for disp, sc, is_ls in glosses:
                    lw = disp.lower()
                    # For katakana loanwords, require either known English word, lsource, or high priority
                    if not is_ls and lw not in en_freq and pri_score < 1.5:
                        continue
                    # Single-word loanword gets extra boost in Layer K
                    k_sc = sc + (1.5 if " " not in lw else -0.5)
                    prev = bucket.get(lw)
                    if prev is None or k_sc > prev[0]:
                        bucket[lw] = (k_sc, disp)

            # Populate Layer M (semantic Japanese -> English)
            # Only keep priority words OR entries with strong known English glosses to keep table crisp
            for h in hira_readings:
                bucket = m_map[h]
                for disp, sc, _ in glosses:
                    lw = disp.lower()
                    if pri_score < 0.5 and en_freq.get(lw, 0.0) < 3.5:
                        continue
                    prev = bucket.get(lw)
                    if prev is None or sc > prev[0]:
                        bucket[lw] = (sc, disp)

            elem.clear()

    print(f"Parsed {n_entries} JMdict entries -> raw K={len(k_map)}, M={len(m_map)}")

    # Merge curated overrides on top with unbeatable scores
    for h, words in CURATED_K.items():
        bucket = k_map[h]
        for idx, w in enumerate(words):
            bucket[w.lower()] = (1000.0 - idx * 10.0, w)

    for h, words in CURATED_M.items():
        bucket = m_map[h]
        for idx, w in enumerate(words):
            bucket[w.lower()] = (1000.0 - idx * 10.0, w)

    # Sort & emit TSV
    all_keys = sorted(set(k_map.keys()) | set(m_map.keys()))
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    n_k_only = 0
    n_m_only = 0
    n_both = 0
    with OUT_PATH.open("w", encoding="utf-8") as out:
        out.write("# suzuri-ime Japanese reading -> English lexicon (JMdict CC BY-SA 4.0 + curated)\n")
        out.write("# reading<TAB>katakana_en_list<TAB>semantic_en_list\n")
        for h in all_keys:
            k_items = sorted(k_map.get(h, {}).values(), key=lambda x: -x[0])
            m_items = sorted(m_map.get(h, {}).values(), key=lambda x: -x[0])

            k_words = [w for _, w in k_items[:4]]
            m_words = [w for _, w in m_items[:6]]
            if not k_words and not m_words:
                continue
            if k_words and m_words:
                n_both += 1
            elif k_words:
                n_k_only += 1
            else:
                n_m_only += 1
            out.write(f"{h}\t{'|'.join(k_words)}\t{'|'.join(m_words)}\n")

    size_mb = OUT_PATH.stat().st_size / (1024 * 1024)
    print(f"Wrote {OUT_PATH} ({size_mb:.2f} MB): total={n_k_only+n_m_only+n_both} (K-only={n_k_only}, M-only={n_m_only}, both={n_both})")


if __name__ == "__main__":
    main()
