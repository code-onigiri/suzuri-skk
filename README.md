# suzuri-skk

[suzuri-ime の変換エンジン](https://github.com/code-onigiri/suzuri-ime/tree/main/crates/suzuri-skk) 用の学習・辞書構築・評価ツールです。Rust の各ツールは隣の `suzuri-ime` のソースを直接使います。エンジンの変更はそちらに加えてください。

## 設計方針

- **入力**: `左文脈 (left_context)`・`文書文脈 (global_context)`・`読み (reading)`・`送り情報 (okuri)`・`履歴 (history)`
- **出力**: 外部 SKK 辞書（＋ユーザー辞書）から生成された候補の文脈最適ランキング（ハルシネーションゼロ）
- **2つの操作モードを1エンジンで統一**:
  1. **送りなし一括入力モード（`suzuri-ime` 既定）**: `とる` / `かわって` / `ないて` / `おしかつ` のように送りを含めた読み全体を入力し、送りあり活用展開＋送りなし語の全候補から文脈リランク
  2. **厳密 SKK モード**: 送りあり（明示キー or `reading + okuri`）／送りなしをそのまま変換
- **5層超低遅延アーキテクチャ（`SZSK0008`, ゼロアロケーション AVX2+FMA, 実測 p50 ~21–32 μs / p99 ~107–172 μs）**:
  1. `SZDK0001` フラットバイナリ高速ロード SKK 辞書（181.7万エントリを ~74–300 ms で読み込み、`FastStrSet` ゼロアロケーション重複排除）
  2. `SZNG0001` N-gram（Unigram・Bigram・結合語 `joined_uni`・`LeftTailCache`）
  3. `SZCL0001` 長距離スキップ共起 PPMI（587.7万ペア: 一般コーパス 500万＋作品・ジャンル↔エンティティ 87.7万、近距離/遠距離分離）
  4. `SZSM0001` 事前学習日本語セマンティックベクトル表（`cl-nagoya/ruri-v3-310m` 26万語を PCA-64d INT8 圧縮、実測 `2.3 μs`）
  5. `SZSK0008` FiLM-Gated 8-Slot ニューラルリランカー（`sbintuitions/sarashina2.2-3b` 3B 教師蒸留＋400 万件自然分布学習、実測 `10.4 μs`）＋履歴融合（MRU・文書再出・取り消し可能な文脈付き訂正記憶）

## ベンチマーク実測（`SZSK0008 v9` + Ruri-v3, 1-thread CPU, Pure-Rust AVX2+FMA）

AJIMEE 全スプリット（公開版: [code-onigiri/AJIMEE-SKK](https://github.com/code-onigiri/AJIMEE-SKK)）は学習・共起集計から除外しています。

### 1. 一般日本語・文脈変換（`merged_v7.utf8.skk`, 50.5万エントリ）

| ベンチマーク | モード | Oracle | Top-1 (in-Oracle) | Top-3 | MRR | p50 / **p99** |
|---|---|---:|---:|---:|---:|---:|
| **AJIMEE-SKK legacy_v1** (1,172問) | 厳密 SKK | 99.40% | **89.85%** (90.39%) | **97.70%** | 0.9384 | 21.8 μs / **118.1 μs (0.118 ms)** |
| **AJIMEE-SKK dev** (1,652問) | 厳密 SKK | 99.33% | **89.10%** (89.70%) | **98.31%** | 0.9358 | 21.5 μs / **107.1 μs (0.107 ms)** |
| **AJIMEE-SKK dev** (1,652問) | 送りなし一括 | 99.27% | **88.56%** (89.21%) | **98.18%** | 0.9324 | 29.7 μs / **130.7 μs (0.131 ms)** |
| **core_v1** (150問) | 送りなし一括 | 99.33% | **94.00%** (94.63%) | **99.33%** | 0.9633 | 27.1 μs / **90.0 μs (0.090 ms)** |
| **hard_context_v1** (16問) | 送りなし一括 | 100.00% | **93.75%** (93.75%) | **93.75%** | 0.9500 | 50.9 μs / **104.5 μs (0.105 ms)** |
| **hydrogen_clean_v1** (9,981問) | 送りなし一括 | 97.92% | **91.38%** (93.33%) | **96.11%** | 0.9385 | 27.6 μs / **123.2 μs (0.123 ms)** |

### 2. 現代語・ボカロ・難読キャラ・広域サブカル拡張辞書（`dicts/merged_v8_modern.szdk`, 1,817,227 エントリ + `artifacts/colloc_v3.szcl`, 587.7万共起ペア）

2026年12月版 `SKK-JISYO.jawiki` ＋ 日本語 Wikipedia 全 224.9 万ページ Super-Parser v2（見出し・wikitable・本文 `{{Ruby}}` 当て字・リード＋作品↔エンティティ共起 40万組）＋ Wikidata `P1814`（声優・作品・キャラ 8,344件＋共起 9,189組）＋ 現代語/AI/IT・ボカロ/SynthV/VOICEVOX・広域サブカル厳選辞書を、既存一般語の順位を完全保護するフィルタガード付きで統合しました。

| ベンチマーク | 構成 | Oracle | Top-1 (in-Oracle) | Top-3 | p50 / **p99** |
|---|---|---:|---:|---:|---:|
| **broad_subculture_v1** (100問: 10ジャンル＋文脈曖昧性) | 拡張前 (`v7` + `colloc_v2`) | 8.00% | 4.00% | 8.00% | — |
| **broad_subculture_v1** (100問: 10ジャンル＋文脈曖昧性) | **拡張後 (`v8.szdk` + `colloc_v3`)** | **99.00%** | **97.00%** (97.98%) | **99.00%** | 26.2 μs / **81.5 μs (0.082 ms)** |
| **modern_proper_v1** (60問: 現代語・AI・キャラ・VTuber) | 拡張前 (`v7` + `colloc_v2`) | 28.33% | 21.67% | 28.33% | 26.4 μs / 48.5 μs |
| **modern_proper_v1** (60問: 現代語・AI・キャラ・VTuber) | **拡張後 (`v8.szdk` + `colloc_v3`)** | **100.00%** | **98.33%** (98.33%) | **100.00%** | 22.6 μs / **31.6 μs (0.032 ms)** |
| **AJIMEE-SKK dev** (厳密 SKK, 回帰確認) | **拡張後 (`v8.szdk` + `colloc_v3`)** | 99.33% | **89.10%** (89.70%) | **98.18%** | 32.2 μs / **164.9 μs (0.165 ms)** |
| **AJIMEE-SKK legacy_v1** (厳密 SKK, 回帰確認) | **拡張後 (`v8.szdk` + `colloc_v3`)** | 99.40% | **90.02%** (90.56%) | **97.70%** | 35.5 μs / **172.4 μs (0.172 ms)** |

## クイックスタート

```bash
git clone https://github.com/code-onigiri/suzuri-ime.git
git clone https://github.com/code-onigiri/suzuri-skk.git
cd suzuri-skk
cargo check --locked --examples
cargo test --manifest-path ../suzuri-ime/Cargo.toml -p suzuri-skk

# 評価データは別途取得。辞書・モデルは suzuri-ime の Releases から取得し、
# 展開した各ファイルを下記の --dict 等で指定する。
git clone https://github.com/code-onigiri/AJIMEE-SKK.git ../AJIMEE-SKK
ln -s ../../AJIMEE-SKK/data bench/ajimee_skk

# WebUI プレイグラウンド起動 (http://127.0.0.1:8765/)
RUSTFLAGS="-C target-cpu=native" cargo run --release --example webui -- --port 8765 \
  --freq artifacts/ngram_v7.szng --colloc artifacts/colloc_v4.szcl \
  --model artifacts/skk_reranker_v10.szsk

# ベンチマーク実行
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench_skk -- \
  --dict dicts/merged_v8_modern.szdk \
  --freq artifacts/ngram_v7.szng \
  --colloc artifacts/colloc_v4.szcl \
  --sem artifacts/sem_ruri_v1.szsm \
  --model artifacts/skk_reranker_v10.szsk \
  --data bench/ajimee_skk/ajimee_skk_dev.jsonl --strict-skk
```

詳細は [DESIGN.md](./DESIGN.md) および [DESIGN_V6.md](./DESIGN_V6.md) を参照してください。
