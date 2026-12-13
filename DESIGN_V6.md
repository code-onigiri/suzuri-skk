# suzuri-skk v6 (`SZSK0006`) 設計書：<= 0.2 ms × Top-1 >= 90% / Top-3 ~100%

## 1. 目標と設計原則

| 指標 | v5 実測 | **v6 目標** |
|---|---:|---:|
| 1-thread 推論速度 (p50 / p99) | 0.184 ms / 0.591 ms | **<= 0.06 ms / <= 0.20 ms** |
| AJIMEE-SKK Top-1 (dev / legacy_v1) | 88.26% / 90.10% | **>= 90% / >= 91%** |
| AJIMEE-SKK Top-3 (dev / legacy_v1) | 97.70% / 97.53% | **~99% (Oracle 近傍)** |
| 外部クレート依存 | 0 | **0 (Pure Rust + `std::arch` AVX2/FMA)** |

---

## 2. レイテンシ 4 倍高速化設計（254 μs → <= 60 μs mean / <= 200 μs p99）

v5 の実測プロファイルでは、全遅延の **89%**（226 μs）が `nn_score` だった。原因は：
1. `864 -> 256` の巨大な密行列（885 KB、スカラー f32）
2. 変換 1 回あたり 100 回以上のヒープ確保（`Vec` / `String` / `HashSet<String>`）
3. 48 候補すべてにフル NN を回していた点

これを以下 4 点で一掃する：

1. **Factored 64-dim FiLM-Gated 8-Slot アーキテクチャ**:
   - `d_ctx = 64`, `d_sem = 64`, `d_syn = 32`（`d_cand = 96`）, `ctx_buckets = 131_072`, `cand_buckets = 131_072`（INT8 約 **21.5 MB** → L3 キャッシュ親和性が大幅向上）。
   - 8 スロット共通射影 `slot_proj: 64 -> 64`（非空スロットのみ、平均 ~20K MACs）。
   - **読み/送り条件付き FiLM ゲーティング**: `rd_ok` から `film_gate(64)` を生成し、各スロットキーに `k_m * (1 + tanh(film_gate))` を掛けることで、読みごとに「注目すべき文脈語」（例: `はし` → 食事語 vs 橋/道語、`ない` → 動物語 vs 感情語）を動的選択。コストは 512 ops（< 0.2 μs）。
   - Global Query は `[near_pool(64), far_pool(64), rd_ok(64)]` の **192 -> 128 -> 96**（36.8K MACs、v5 比 **7 倍削減**）。
   - Fusion MLP は **38 -> 48 -> 1**（Residual Skip 付き）。
2. **Pure-Rust AVX2 + FMA SIMD カーネル (`src/simd.rs`)**:
   - `std::arch::x86_64` の `is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")` で動的ディスパッチ（非 AVX2 環境ではスカラー自動フォールバック）。
   - `dot_f32`, `axpy_i8_scaled`, `linear_relu` を 8-wide FMA 化。
3. **ゼロアロケーション推論**:
   - 特徴抽出・プーリング・行列積の中間バッファをすべてスタック固定配列（`[f32; 64]`, `[u32; 384]` 等）で完結。
4. **2 段ファネル（Top-24 ニューラル集中評価）**:
   - 全候補（最大 48 件）を高速統計スコア（`freq + left_bi + joined_uni + near/far colloc`, 計 ~15 μs）で事前評価し、上位 **24 候補** のみに NN リランカーを適用（Oracle@24 > 99.1%）。

---

## 3. 精度突破設計（Top-1 >= 90% / Top-3 ~99%+）

1. **日本語 LLM 教師からのソフト確率知識蒸留（Knowledge Distillation）**:
   - Modal A10G/A100 上でオープン日本語 Causal LM（例: `sbintuitions/sarashina2.2-1b` / `Qwen/Qwen2.5-1.5B`）を使い、KV キャッシュ共有でハード負例 25〜35 万件の全候補に対する教師確率分布 $P_{\text{teacher}}(c_i \mid \text{left})$ を算出。
   - **KL 蒸留損失**（温度 $T = 1.5$）＋ **1-hot CE** ＋ **Top-3 マージンランキング損失** で `SZSK0006` を学習することで、十億トークン規模の日本語世界知識と滑らかな Top-1/Top-2/Top-3 順位構造を 0.05 ms の小型学生モデルへ凝縮する。
2. **483万文フルスキャン Near/Far 分離 PPMI (`colloc_v2.szcl`)**:
   - `v7_ngram_sents.txt`（450万文）＋ `v7_k2k_annotated.jsonl`（32万文・前文クロス共起込み）の全 483万文（AJIMEE 厳密除外）から 500万ペアの厳密平滑化 PPMI を構築。
   - 推論時は **近距離共起（直前 14 文字以内）** と **全体/遠距離共起（直前 48 文字＋文書文脈）** を別特徴として NN へ渡す。
3. **コーパス駆動の非破壊辞書拡充**:
   - `v7_k2k_annotated.jsonl`（AJIMEE 除外）から高頻度かつ既存辞書未登録の現代語・複合語を自動抽出し、`dicts/SKK-JISYO.suzuri-extra.utf8` を拡充して辞書 Oracle 天井を 99.5% 以上へ押し上げる。
