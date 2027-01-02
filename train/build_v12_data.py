#!/usr/bin/env python3
"""Build leak-filtered SZTR0008 (--v10 --runtime-funnel) shards for v12 Modal training.

Shards produced in `--out-dir`:
  wiki          Japanese Wikipedia prose replay (prevents UD Japanese GSD regression)
  speech        Tatoeba speech rows from train/data/weak_domains_speech_general.tsv.gz
  general       Wikipedia general rows from train/data/weak_domains_speech_general.tsv.gz
  games         Colloquial/games rows from scripts/build_games_dict_and_colloc.py
  hiragana_ctx  All-hiragana-context examples (naturally mined + hiragana-converted
                left-context augmentation + diverse compositional verb/adverb contrasts)
  bilingual     JP/EN collision rows from scripts/build_bilingual_dataset.py (SZTR0008)

Every row is strictly leak-filtered against:
  - AJIMEE-SKK dev / test / legacy_v1
  - AJIMEE-Bench JWTD_v2 raw dev / test
  - All bench/*.jsonl (including bench/hiragana_context_contrast_v1.jsonl)
  - External benchmark suites in --external-bench-dir (if present)
"""

from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing as mp
import random
import re
import shutil
import subprocess
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

SENTENCE_BREAK = re.compile(r"(?<=[。！？])")
HIRAGANA_RE = re.compile(r"^[ぁ-ゖー]+$")
KANJI_OR_KATA_RE = re.compile(r"[一-龥々ァ-ヶ]")
TO_HIRAGANA = str.maketrans({chr(c): chr(c - 0x60) for c in range(0x30A1, 0x30F7)}
                            | {"ヽ": "ゝ", "ヾ": "ゞ"})
MIN_OVERLAP = 8
ARTICLE_OVERLAP = 20
BUCKETS = "262144"
SPEECH_ROWS_IN_WEAK = 20003


def norm(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC", text).split())


class Banned:
    def __init__(self, ajimee_dir: Path, ajimee_raw: Path, external_dir: Path | None) -> None:
        texts: list[str] = []
        self.keys: set[tuple[str, str, str]] = set()
        for split in ("dev", "test", "legacy_v1"):
            path = ajimee_dir / f"ajimee_skk_{split}.jsonl"
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                for answer in {row["answer"], *row.get("acceptable", [])}:
                    texts.append(row["left"] + answer + row.get("right", ""))
                    self.keys.add((norm(row["left"]), norm(row["reading"]), norm(answer)))
        for split in ("dev", "test", "legacy_v1"):
            path = ajimee_raw / f"{split}.json"
            if split == "legacy_v1" and not path.exists():
                continue
            for src in json.loads(path.read_text(encoding="utf-8")):
                left, right = src.get("context_text") or "", src.get("right_context_text") or ""
                texts.append(src.get("original_text") or "")
                texts += [left + answer + right for answer in src.get("expected_output", [])]
        for path in sorted((ROOT / "bench").glob("*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                left = row.get("left", row.get("left_context", ""))
                texts.append(left + row["answer"])
                self.keys.add((norm(left), norm(row["reading"]), norm(row["answer"])))
        if external_dir and external_dir.is_dir():
            for path in sorted(external_dir.glob("*.jsonl")):
                for line in path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    left = row.get("left", "")
                    texts.append(left + row["answer"])
                    self.keys.add((norm(left), norm(row["reading"]), norm(row["answer"])))
        texts = [norm(t) for t in texts]
        self.short = {t[i : i + MIN_OVERLAP] for t in texts for i in range(len(t) - MIN_OVERLAP + 1)}
        self.long = {t[i : i + ARTICLE_OVERLAP] for t in texts for i in range(len(t) - ARTICLE_OVERLAP + 1)}

    @staticmethod
    def _hits(text: str, grams: set[str], size: int) -> bool:
        return any(text[i : i + size] in grams for i in range(len(text) - size + 1))

    def text(self, text: str) -> bool:
        return self._hits(norm(text), self.short, MIN_OVERLAP)

    def article(self, text: str) -> bool:
        return self._hits(norm(text), self.long, ARTICLE_OVERLAP)

    def row(self, line: str) -> bool:
        parts = line.rstrip("\n").split("\t")
        if len(parts) != 6:
            return True
        gctx, left, reading, _, _, answer = parts
        return (
            (norm(left), norm(reading), norm(answer)) in self.keys
            or self.text(gctx)
            or self.text(left + answer)
        )


_BANNED: Banned
_PER_ARTICLE = 3
_TAGGER = None


def _init_worker() -> None:
    global _TAGGER
    import extract_corpus_skk
    import fugashi
    import unidic_lite

    extract_corpus_skk._init_worker()
    _TAGGER = fugashi.Tagger(f'-r /dev/null -d "{unidic_lite.DICDIR}"')


def _to_hiragana_text(text: str) -> str | None:
    """Convert a short Japanese phrase to hiragana using fugashi; return None if unconvertible."""
    out = []
    for w in _TAGGER(text):
        surf = w.surface
        if HIRAGANA_RE.fullmatch(surf) or surf in "、。！？「」『』（）・":
            out.append(surf)
            continue
        kana = None if w.is_unk else w.feature.kana
        if not kana:
            return None
        hira = kana.translate(TO_HIRAGANA)
        if not HIRAGANA_RE.fullmatch(hira):
            return None
        out.append(hira)
    res = "".join(out)
    return res if res else None


def _wiki_article(item: tuple[int, str]) -> tuple[list[str], list[str], int]:
    """Return (prose_rows, hiragana_ctx_rows, skipped_flag)."""
    from extract_corpus_skk import extract_chunk

    index, article = item
    if _BANNED.article(article):
        return [], [], 1
    pairs = []
    for paragraph in article.splitlines():
        paragraph = paragraph.strip()
        if paragraph.startswith(("=", "*", "#", "|")):
            continue
        previous = ""
        for sentence in SENTENCE_BREAK.split(paragraph):
            sentence = sentence.strip()
            if 14 <= len(sentence) <= 160 and sentence.endswith(("。", "！", "？")) and not _BANNED.text(sentence):
                pairs.append(("" if _BANNED.text(previous) else previous, sentence))
            previous = sentence
    if not pairs:
        return [], [], 0
    rng = random.Random(index)
    chosen = rng.sample(pairs, min(_PER_ARTICLE, len(pairs)))
    prose = [line for line in extract_chunk(chosen) if not _BANNED.row(line)]

    # Mine natural all-hiragana-context rows + hiragana-normalized left-context rows
    hira_rows: list[str] = []
    for line in prose:
        gctx, left, reading, stem_r, okuri, answer = line.rstrip("\n").split("\t")
        if not left:
            continue
        tail = left[-6:]
        # 1) Naturally all-hiragana trailing context (>= 3 chars) ending in a particle or te-form
        if len(tail) >= 3 and HIRAGANA_RE.fullmatch(tail) and tail[-1] in "をがはにでのとてもく":
            if okuri or len(answer) >= 2:
                hira_rows.append(f"\t{tail}\t{reading}\t{stem_r}\t{okuri}\t{answer}\n")
        # 2) Convert kanji/katakana trailing clause of left context to hiragana (forces zero PMI/sem)
        elif (okuri or answer in ("決して", "却って", "切手", "全く", "必ず")) and KANJI_OR_KATA_RE.search(left[-8:]):
            # Take trailing clause after punctuation
            clause = re.split(r"[、。！？「」『』（）]", left)[-1]
            if 2 <= len(clause) <= 12 and clause[-1] in "をがはにでのとても":
                hira_left = _to_hiragana_text(clause)
                if hira_left and 2 <= len(hira_left) <= 14 and HIRAGANA_RE.fullmatch(hira_left):
                    cand_line = f"\t{hira_left}\t{reading}\t{stem_r}\t{okuri}\t{answer}\n"
                    if not _BANNED.row(cand_line):
                        hira_rows.append(cand_line)
    return prose, hira_rows, 0


def build_compositional_contrasts(banned: Banned) -> list[str]:
    """Modest, diverse compositional all-hiragana-context verb/adverb/noun contrasts.

    Every row is leak-filtered against all benchmarks (including hiragana_context_contrast_v1.jsonl),
    so held-out test pairs like (それを, けして, 消して) are never emitted here.
    """
    rows: list[str] = []

    def add(left: str, reading: str, stem_r: str, okuri: str, answer: str) -> None:
        line = f"\t{left}\t{reading}\t{stem_r}\t{okuri}\t{answer}\n"
        if not banned.row(line):
            rows.append(line)

    # All-hiragana object / location / action cues paired with diverse transitive verbs
    obj_prefixes = [
        "それを", "これを", "あれを", "ひとつを", "ふたつを", "のこりを", "もとのを",
        "ふるいのを", "べつのを", "あまったのを", "まちがえたのを", "まえのを", "さきのを",
        "こいつを", "そいつを", "あいつを", "みんなのを", "じぶんのを", "すべてを",
        "なにかを", "いらないのを", "さきほどの", "いまの", "ここを", "そこを",
        "このばで", "そのばで", "いますぐ", "はやめに", "さきに", "ついでに",
        "あとで", "ちゃんと", "きれいに", "まるごと", "まとめて", "いったん",
        "もういちど", "すぐにもとのを", "いまのうちにそれを", "あとでこれを",
    ]
    # Note: for けして, Banned drops any held-out (それを, けして, 消して) etc. automatically.
    # For other transitive verbs, それを/これを/あれを teach ctx_emb(end:それを) -> transitive verb!
    transitive_verbs = [
        ("けして", "け", "して", "消して"),
        ("けす", "け", "す", "消す"),
        ("けした", "け", "した", "消した"),
        ("けせる", "け", "せる", "消せる"),
        ("きって", "き", "って", "切って"),
        ("とって", "と", "って", "取って"),
        ("あけて", "あ", "けて", "開けて"),
        ("なおして", "なお", "して", "直して"),
        ("とめて", "と", "めて", "止めて"),
        ("よんで", "よ", "んで", "読んで"),
        ("きいて", "き", "いて", "聞いて"),
        ("かけて", "か", "けて", "掛けて"),
        ("かえて", "か", "えて", "変えて"),
        ("かいて", "か", "いて", "書いて"),
        ("みて", "み", "て", "見て"),
        ("いれて", "い", "れて", "入れて"),
        ("だして", "だ", "して", "出して"),
        ("すてて", "す", "てて", "捨てて"),
        ("わけて", "わ", "けて", "分けて"),
        ("おいて", "お", "いて", "置いて"),
        ("おして", "お", "して", "押して"),
        ("ひいて", "ひ", "いて", "引いて"),
        ("はずして", "はず", "して", "外して"),
        ("つけて", "つ", "けて", "付けて"),
        ("つくって", "つく", "って", "作って"),
        ("つかって", "つか", "って", "使って"),
        ("おくって", "おく", "って", "送って"),
        ("かえして", "かえ", "して", "返して"),
        ("わたして", "わた", "して", "渡して"),
        ("もって", "も", "って", "持って"),
    ]
    for reading, stem_r, okuri, answer in transitive_verbs:
        for pref in obj_prefixes:
            if pref.endswith("の") and answer not in ("切手",):
                continue
            add(pref, reading, stem_r, okuri, answer)

    # Negative-polarity / subject / clause cues -> 決して (and other adverbs)
    neg_adv_prefixes = [
        "もうにどと", "ぜったい", "どうあっても", "なにをしても", "どんなときも",
        "だれにも", "いつまでも", "じぶんは", "きみは", "ぼくは", "おれは",
        "かのじょは", "あのひとは", "そのことは", "そんなふうには", "どんなことがあっても",
        "これからさき", "いかなるときも", "いかなるばあいも", "わたしたちは",
        "かれらは", "ぼくたちは", "みんなは", "それは", "これは", "あれは",
        "もう", "これからも", "こんごは", "きょうから", "いっしょう",
    ]
    for pref in neg_adv_prefixes:
        add(pref, "けして", "け", "して", "決して")

    # Contrastive adverb 却って vs verb 帰って
    for pref in [
        "それが", "これが", "あれが", "そっちのほうが", "こっちのほうが", "むしろ",
        "そうすると", "それをやると", "そのけっか", "ぎゃくに", "いまは",
        "かえりみれば", "そのせいで", "おかげで", "そのことが", "そのほうが",
        "それでは", "これでは", "そんなことをすると", "むりをすると",
    ]:
        add(pref, "かえって", "かえ", "って", "却って")
    for pref in [
        "いえに", "うちに", "じっかに", "へやに", "くにに", "まちに",
        "はやく", "すぐに", "ぶじに", "ひとりで", "みんなで", "よるに",
        "ゆうがたに", "しごとから", "がっこうから", "りょこうから",
    ]:
        add(pref, "かえって", "かえ", "って", "帰って")

    # Specific semantic all-hiragana contrasts for common verb/noun homophones
    specific = [
        # 切手 (noun) vs 切って (verb)
        (["はがきの", "ふうとうの", "てがみの", "きねんの", "めずらしい", "ふるい", "じゅうえんの", "はちじゅうえんの", "かいがいの", "きれいな"], "きって", "きって", "", "切手"),
        # 経って (elapse) vs 立って (stand)
        (["すうねん", "なんねんも", "みっか", "とおか", "いっかげつ", "はんとし", "じゅっぷん", "いちじかん", "ながいじかんが", "ときが", "ひが", "つきひが"], "たって", "た", "って", "経って"),
        (["まえに", "うしろに", "となりに", "まんなかに", "さきに", "いりぐちに", "まどぎわに", "そこに", "ここに", "あそこに"], "たって", "た", "って", "立って"),
        # 明けて (dawn/new year) vs 開けて (open)
        (["よるが", "あさが", "としが", "つゆが", "ふゆが", "ながいよるが", "ねんが", "れんきゅうが"], "あけて", "あ", "けて", "明けて"),
        (["まどを", "ふたを", "はこを", "かぎを", "とびらを", "くちを", "めを", "ひきだしを"], "あけて", "あ", "けて", "開けて"),
        # 治して (cure) vs 直して (fix)
        (["けがを", "きずを", "いたみを", "ねつを", "せきを", "むしばを", "からだを", "はやくびょうきを", "しっかりかぜを"], "なおして", "なお", "して", "治して"),
        (["とけいを", "きかいを", "くるまを", "こわれたのを", "まちがいを", "ぶんしょうを", "しせいを", "くせを"], "なおして", "なお", "して", "直して"),
        # 泊めて (lodge) vs 止めて (stop)
        (["いえに", "へやに", "りょかんに", "ほてるに", "いっぱく", "こんや", "ともだちを", "きゃくを"], "とめて", "と", "めて", "泊めて"),
        (["くるまを", "みずを", "おとを", "とけいを", "じかんを", "うごきを", "いきを", "なみだを"], "とめて", "と", "めて", "止めて"),
        # 呼んで (call) vs 読んで (read)
        (["ひとを", "ともだちを", "いしゃを", "けいさつを", "たくしーを", "かのじょを", "せんせいを", "なまえを", "おおごえで"], "よんで", "よ", "んで", "呼んで"),
        (["ほんを", "てがみを", "しんぶんを", "きじを", "しょうせつを", "めーるを", "こえにだして", "さいごまで"], "よんで", "よ", "んで", "読んで"),
        # 効いて (take effect) vs 聞いて (listen)
        (["ちりょうが", "まほうが", "わさが", "エアコンが", "だんぼうが", "れいぼうが", "ぶれーきが", "スパイスが", "しおが", "よく"], "きいて", "き", "いて", "効いて"),
        (["はなしを", "おんがくを", "こえを", "うわさを", "りゆうを", "いけんを", "しつもんを", "よく"], "きいて", "き", "いて", "聞いて"),
        # 欠けて (lack/chip) vs 掛けて (hang)
        (["はが", "つきが", "ふちが", "いちぶが", "じしんが", "きもちが", "だいじなものが", "なにか", "すこし"], "かけて", "か", "けて", "欠けて"),
        (["めがねを", "でんわを", "こえを", "まほうを", "じかんを", "おかねを", "かぎを", "ぬのを"], "かけて", "か", "けて", "掛けて"),
        # 撮って (photograph) vs 取って (take)
        (["かめらで", "すまほで", "びでおを", "どうがを", "きねんに", "えいがを", "いいえを", "きれいにしゃしんを"], "とって", "と", "って", "撮って"),
        (["てを", "めもを", "やすみを", "すいみんを", "ばらんすを", "れんらくを", "きょかを", "しかくを"], "とって", "と", "って", "取って"),
    ]
    for prefs, reading, stem_r, okuri, answer in specific:
        for pref in prefs:
            add(pref, reading, stem_r, okuri, answer)

    return rows


def write_rows(lines: list[str], banned: Banned, out: Path, name: str) -> int:
    kept = [line for line in lines if not banned.row(line)]
    out.write_text("".join(kept), encoding="utf-8")
    print(f"{name}: {len(kept):,} rows ({len(lines) - len(kept)} dropped for benchmark overlap)")
    return len(kept)


def run_builder(name: str, out_dir: Path, output: str) -> list[dict]:
    copy = out_dir / "builders/scripts" / name
    copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "scripts" / name, copy)
    subprocess.run([sys.executable, str(copy)], check=True, stdout=subprocess.DEVNULL)
    path = out_dir / "builders/artifacts/data" / output
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def main() -> None:
    global _BANNED, _PER_ARTICLE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wiki", type=Path, nargs="+", required=True)
    ap.add_argument("--ajimee-raw", type=Path, required=True)
    ap.add_argument("--ajimee-dir", type=Path, default=ROOT.parent / "AJIMEE-SKK/data")
    ap.add_argument("--external-bench-dir", type=Path, default=Path.home() / ".cache/suzuri-skk/external_bench")
    ap.add_argument("--data-dir", type=Path, default=Path.home() / ".local/share/suzuri-ime")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--weak", type=Path, default=ROOT / "train/data/weak_domains_speech_general.tsv.gz")
    ap.add_argument(
        "--speech-rows",
        type=int,
        default=SPEECH_ROWS_IN_WEAK,
        help="row boundary splitting --weak into speech vs general shards",
    )
    ap.add_argument("--wiki-rows", type=int, default=80_000)
    ap.add_argument("--hira-mine-rows", type=int, default=15_000)
    ap.add_argument("--per-article", type=int, default=3)
    ap.add_argument("--workers", type=int, default=mp.cpu_count())
    args = ap.parse_args()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    _BANNED = Banned(args.ajimee_dir, args.ajimee_raw, args.external_bench_dir)
    _PER_ARTICLE = args.per_article

    # 1. Wikipedia prose + naturally mined/augmented hiragana-context rows
    import pyarrow.parquet as pq

    articles: list[str] = []
    for shard in args.wiki:
        articles += pq.read_table(shard, columns=["text"])["text"].to_pylist()
    order = list(range(len(articles)))
    random.Random(20261229).shuffle(order)

    wiki_lines: list[str] = []
    hira_mined: list[str] = []
    used = skipped = 0
    with mp.get_context("fork").Pool(args.workers, initializer=_init_worker) as pool:
        for prose, hira, banned_flag in pool.imap(_wiki_article, ((i, articles[i]) for i in order), chunksize=64):
            used += 1
            skipped += banned_flag
            if len(wiki_lines) < args.wiki_rows:
                wiki_lines.extend(prose)
            if len(hira_mined) < args.hira_mine_rows:
                hira_mined.extend(hira)
            if len(wiki_lines) >= args.wiki_rows and len(hira_mined) >= args.hira_mine_rows:
                break
    wiki_lines = wiki_lines[: args.wiki_rows]
    hira_mined = hira_mined[: args.hira_mine_rows]
    (out / "wiki.tsv").write_text("".join(wiki_lines), encoding="utf-8")
    print(f"wiki: {len(wiki_lines):,} rows from {used:,} articles ({skipped} skipped for benchmark overlap)")

    # 2. Speech + general from weak_domains_speech_general.tsv.gz
    weak_lines = gzip.decompress(args.weak.read_bytes()).decode("utf-8").splitlines(keepends=True)
    if not (0 < args.speech_rows < len(weak_lines)):
        raise ValueError(
            f"--speech-rows ({args.speech_rows}) must be strictly between 0 and len(--weak) ({len(weak_lines)})"
        )
    write_rows(weak_lines[: args.speech_rows], _BANNED, out / "speech.tsv", "speech")
    write_rows(weak_lines[args.speech_rows :], _BANNED, out / "general.tsv", "general")

    # 3. Games colloquial
    games = run_builder("build_games_dict_and_colloc.py", out, "games_colloquial_train_v11.jsonl")
    write_rows(
        [f"\t{r['left_context']}\t{r['reading']}\t{r['reading']}\t\t{r['answer']}\n" for r in games],
        _BANNED,
        out / "games.tsv",
        "games",
    )

    # 4. Hiragana-context shards: mined/augmented (teacher-scored) + compositional contrasts (hard-labeled)
    comp_rows = build_compositional_contrasts(_BANNED)
    random.Random(20261229).shuffle(hira_mined)
    write_rows(hira_mined, _BANNED, out / "hiragana_ctx.tsv", "hiragana_ctx")
    random.Random(20261229).shuffle(comp_rows)
    write_rows(comp_rows, _BANNED, out / "hiragana_contrast.tsv", "hiragana_contrast")

    # 5. Bilingual
    bilingual = run_builder("build_bilingual_dataset.py", out, "bilingual_train_v10.jsonl")
    kept_bi = [
        r for r in bilingual
        if (norm(r["left_context"]), norm(r["reading"]), norm(r["answer"])) not in _BANNED.keys
        and not _BANNED.text(r["left_context"] + r["answer"])
    ]
    (out / "bilingual.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept_bi), encoding="utf-8"
    )
    print(f"bilingual: {len(kept_bi):,} rows ({len(bilingual) - len(kept_bi)} dropped for benchmark overlap)")

    # 6. Pack all shards with --v10 --runtime-funnel (+ --teacher-all for Japanese shards)
    data = args.data_dir
    common = [
        "--dict", data / "merged_v9_games.szdk", "--freq", data / "ngram_v7.szng",
        "--colloc", data / "colloc_v5.szcl", "--sem", data / "sem_ruri_v1.szsm",
    ]
    examples = ROOT / "target/release/examples"
    for name in ("wiki", "speech", "general", "games", "hiragana_ctx"):
        subprocess.run(
            [
                examples / "pack_train_bin", *common,
                "--in", out / f"{name}.tsv",
                "--out", out / f"{name}.sztr",
                "--teacher-out", out / f"{name}.teacher.jsonl",
                "--teacher-all",
                "--max-teacher", "10000000",
                "--ctx-buckets", BUCKETS, "--cand-buckets", BUCKETS,
                "--v10", "--runtime-funnel",
                "--max-examples", "10000000",
                "--threads", str(args.workers),
            ],
            check=True,
        )
    subprocess.run(
        [
            examples / "pack_train_bin", *common,
            "--in", out / "hiragana_contrast.tsv",
            "--out", out / "hiragana_contrast.sztr",
            "--ctx-buckets", BUCKETS, "--cand-buckets", BUCKETS,
            "--v10", "--runtime-funnel",
            "--max-examples", "10000000",
            "--threads", str(args.workers),
        ],
        check=True,
    )
    subprocess.run(
        [
            examples / "pack_bilingual_bin", *common,
            "--english", data / "english_v1.tsv",
            "--in", out / "bilingual.jsonl",
            "--out", out / "bilingual.sztr",
            "--v10",
        ],
        check=True,
    )

    # 7. Pack a small parity check sample scored by Rust v11
    parity_tsv = out / "parity.tsv"
    parity_tsv.write_text("".join(hira_mined[:200]), encoding="utf-8")
    subprocess.run(
        [
            examples / "pack_train_bin", *common,
            "--in", parity_tsv,
            "--out", out / "parity.sztr",
            "--ctx-buckets", BUCKETS, "--cand-buckets", BUCKETS,
            "--v10", "--runtime-funnel", "--threads", "4",
            "--model", data / "skk_reranker_v11.szsk",
            "--scores-out", out / "parity.scores",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
