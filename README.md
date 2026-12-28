# suzuri-skk

[suzuri-ime の変換エンジン](https://github.com/code-onigiri/suzuri-ime/tree/main/crates/suzuri-skk) 用の学習・辞書構築・評価ツールです。Rust の各ツールは隣の `suzuri-ime` のソースを直接使います。エンジンの変更はそちらに加えてください。

## 設計方針

- **入力**: `左文脈 (left_context)`・`文書文脈 (global_context)`・`読み (reading)`・`送り情報 (okuri)`・`履歴 (history)`
- **出力**: 外部 SKK 辞書（＋英語辞書・和英辞書・ユーザー辞書）から生成された候補の文脈最適ランキング（ハルシネーションゼロ）
- **2つの操作モードを1エンジンで統一**:
  1. **送りなし一括入力モード（`suzuri-ime` 既定）**: `とる` / `かわって` / `とめちゃった` / `とめっちゃた` / `おしかつ` のように送りや口語語尾を含めた読み全体を入力し、送りあり活用展開＋口語・促音タイポ救済＋送りなし語の全候補から文脈リランク
  2. **厳密 SKK モード**: 送りあり（明示キー or `reading + okuri`）／送りなしをそのまま変換
- **5層超低遅延アーキテクチャ（`SZSK0009 v11`, ゼロアロケーション AVX2+FMA, 実測 p50 ~22–49 μs / p99 ≤ 0.173 ms）**:
  1. `SZDK0001` フラットバイナリ高速ロード SKK 辞書（`merged_v9_games.szdk`: 181.7万エントリを ~90 ms で読み込み、`FastStrSet` ゼロアロケーション重複排除）＋ 50,295 語英語辞書 (`english_v1.tsv`) ＋ 41,793 読み和英辞書 (`ja_en_v1.tsv`) ＋ 7,674 キー絵文字・顔文字辞書 (`emoji_v1.tsv`)
  2. `SZNG0001` N-gram（Unigram・Bigram・結合語 `joined_uni`・`LeftTailCache`）
  3. `SZCL0001` 長距離スキップ共起 PPMI（`colloc_v5.szcl`: 588.0万ペア — 一般コーパス 500万＋作品/ジャンル/日英/ゲーム文脈↔エンティティ 88.0万）
  4. `SZSM0001` 事前学習日本語セマンティックベクトル表（`cl-nagoya/ruri-v3-310m` 26万語を PCA-64d INT8 圧縮、実測 `2.3 μs`）
  5. `SZSK0009` 日英・口語・ゲーム統一 FiLM-Gated 8-Slot ニューラルリランカー（52次元 Fusion・`sbintuitions/sarashina2.2-3b` 3B 教師蒸留＋400万件日本語＋日英衝突＋ゲーム/口語共同学習）＋履歴融合（MRU・文書再出・取り消し可能な文脈付き訂正記憶）

## ベンチマーク実測（`SZSK0009 v11` + `merged_v9_games.szdk` + `colloc_v5.szcl`, 1-thread CPU, AVX2+FMA）

AJIMEE 全スプリット（公開版: [code-onigiri/AJIMEE-SKK](https://github.com/code-onigiri/AJIMEE-SKK)）および全評価セットは学習・共起集計から除外しています。

| ベンチマーク | 問数 | Oracle | **Top-1** (in-Oracle) | **Top-3** | p50 | **p99** |
|---|---:|---:|---:|---:|---:|---:|
| **AJIMEE-SKK Test（公式最終テスト）** | 748 | 99.73% | **90.37%** (90.62%) | **98.53%** | 46.6 μs | **0.173 ms** |
| **AJIMEE-SKK Dev** | 1,652 | 99.27% | **88.56%** (89.21%) | **98.18%** | 31.5 μs | **0.125 ms** |
| **AJIMEE-SKK Legacy v1** | 1,172 | 99.40% | **88.05%** (88.58%) | **97.70%** | 31.3 μs | **0.133 ms** |
| **Modern Proper v1（最新語・固有名詞）** | 60 | 100.00% | **95.00%** (95.00%) | **100.00%** | 21.7 μs | **0.040 ms** |
| **Broad Subculture v1（ボカロ・難読キャラ等）** | 100 | 99.00% | **98.00%** (98.99%) | **99.00%** | 23.7 μs | **0.059 ms** |
| **Games & Colloquial v1（ゲーム・口語・促音タイポ）** | 126 | 100.00% | **98.41%** (98.41%) | **99.21%** | 31.7 μs | **0.132 ms** |
| **Bilingual Collision v1（日英衝突＋1-Editタイポ）** | 170 | — | **95.29%** | **98.82%** | 49.4 μs | **0.155 ms** |

- `Games & Colloquial v1` 内訳: 口語動詞 **100.00%** (27/27)・促音タイポ **100.00%** (4/4)・慣用読み **100.00%** (6/6)・ゲーム文脈 **97.75%** (87/89)
- `Bilingual Collision v1` 内訳: 崩れローマ字英語 **100.00%** (20/20)・1-Edit タイポ補正 **100.00%** (15/15)・日英衝突(英語勝) **95.71%** (67/70)・日英衝突(日本語勝) **92.31%** (60/65)

### 追加学習の評価

履歴なしの blended Top-1 は、AJIMEE-SKK Dev・Modern Proper・Broad Subculture・Games & Colloquial・Bilingual Collision の単純平均です。Dev だけは全問の集計値（v11: 88.56%）ではなく、6 ドメイン（business、colloquial-chat、colloquial-speech、general、production-feedback、tech-web）の Top-1 を等重みで平均します。v11 のドメイン平均は **90.08%**、blended Top-1 は **95.36%** です。

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release --example bench_skk --example bench_bilingual
python3 scripts/score_v11_blend.py --model artifacts/skk_reranker_v11.szsk
```

スコアラーは配布データを `~/.local/share/suzuri-ime`（変更は `--data-dir`）から読み、日英セットは `bench_bilingual --english english_v1.tsv` で評価します。チェックポイントは blended Top-1 で選び、AJIMEE-SKK Test は選定後の最終評価にのみ使用します。

## 主な辞書・データ構築・学習スクリプト

- `scripts/build_merged_dict_v9_games.py` — 基本 SKK 辞書＋現代語・ボカロ・サブカル・ゲーム (`SKK-JISYO.suzuri-games.utf8`)・jawiki・Wikidata・キャラ辞書を既存一般語順位を保護しつつ統合
- `scripts/build_games_dict_and_colloc.py` — ゲーム用語辞書・ゲーム文脈共起・`bench/games_colloquial_v1.jsonl`・`v11` 学習/検証データを生成
- `scripts/build_ja_en_lexicon.py` — JMdict (`JMdict_e.gz`, CC BY-SA 4.0)＋厳選現代語からカタカナ外来語 (Layer K)＋意味和英 (Layer M) 辞書 `dicts/ja_en_v1.tsv` を構築
- `scripts/build_emoji_lexicon.py` — Unicode CLDR 日本語/英語アノテーション (`Unicode-3.0`)＋厳選顔文字から絵文字・顔文字辞書 `dicts/emoji_v1.tsv` (7,674 キー) を構築
- `scripts/build_english_lexicon.py` — 50,295 語頻度付き英語辞書＋535 語正規技術表記 `dicts/english_v1.tsv` を構築
- `train/modal_train_v11.py` — Modal A100-40GB による `SZSK0009 v11` 共同学習・INT8 エクスポート
- `train/finetune_v11.py` — 配布済み v11 の融合ヘッド（既定）または全密結合層（`--trainable dense`、埋め込みは固定）を追加学習。`--epochs` と `--lr` で学習量を調整できます。配布モデル用の学習データを `pack_train_bin` で作る際は、`--ctx-buckets 262144 --cand-buckets 262144` を指定してください（既定値は各 131072）。

## クイックスタート

```bash
git clone https://github.com/code-onigiri/suzuri-ime.git
git clone https://github.com/code-onigiri/suzuri-skk.git
cd suzuri-skk
cargo check --locked --examples
cargo test --manifest-path ../suzuri-ime/Cargo.toml -p suzuri-skk

# 評価データは別途取得。辞書・モデルは suzuri-ime の Releases (v1.1.0) から取得し、
# 展開した各ファイルを下記の --dict 等で指定する。
git clone https://github.com/code-onigiri/AJIMEE-SKK.git ../AJIMEE-SKK
ln -s ../../AJIMEE-SKK/data bench/ajimee_skk

# 日本語 / ゲーム・口語ベンチマーク実行
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench_skk -- \
  --dict dicts/merged_v9_games.szdk \
  --freq artifacts/ngram_v7.szng \
  --colloc artifacts/colloc_v5.szcl \
  --sem artifacts/sem_ruri_v1.szsm \
  --model artifacts/skk_reranker_v11.szsk \
  --data bench/ajimee_skk/ajimee_skk_test.jsonl

# 日英衝突ベンチマーク実行
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench_bilingual -- \
  --dict dicts/merged_v9_games.szdk \
  --freq artifacts/ngram_v7.szng \
  --colloc artifacts/colloc_v5.szcl \
  --sem artifacts/sem_ruri_v1.szsm \
  --english dicts/english_v1.tsv \
  --model artifacts/skk_reranker_v11.szsk \
  --bench bench/bilingual_collision_v1.jsonl

# WebUI プレイグラウンド起動 (http://127.0.0.1:8765/)
RUSTFLAGS="-C target-cpu=native" cargo run --release --example webui -- --port 8765 \
  --dict dicts/merged_v9_games.szdk \
  --freq artifacts/ngram_v7.szng \
  --colloc artifacts/colloc_v5.szcl \
  --sem artifacts/sem_ruri_v1.szsm \
  --model artifacts/skk_reranker_v11.szsk
```

詳細は [DESIGN.md](./DESIGN.md) および [DESIGN_V6.md](./DESIGN_V6.md) を参照してください。
