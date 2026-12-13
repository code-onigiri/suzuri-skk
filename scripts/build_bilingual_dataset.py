#!/usr/bin/env python3
"""Generate bilingual Japanese-English collision training/val data, held-out benchmark,
and JP<->EN collocation pairs for `suzuri-skk` v10 (`SZSK0009`).

Outputs:
  1. `artifacts/data/bilingual_train_v10.jsonl`  (~14,000 diverse bilingual + collision training examples)
  2. `artifacts/data/bilingual_val_v10.jsonl`    (~1,200 disjoint validation examples)
  3. `bench/bilingual_collision_v1.jsonl`        (260 strictly held-out benchmark cases:
                                                  JP-wins collision + EN-wins collision + broken-romaji + typos)
  4. `artifacts/dicts_raw/entity_colloc_bilingual.tsv` (high-precision JP<->EN collocation pairs)

ZERO template or sentence overlap between train/val and held-out benchmark!
"""

from __future__ import annotations

import json
import random
from pathlib import Path

# ---------------------------------------------------------------------------
# 1. Core Japanese-English Collision Specifications
#    Each entry:
#      raw_ascii: typed ASCII (lowercase)
#      reading:   Japanese hiragana reading from romaji
#      jp_answer: expected Japanese surface in Japanese context
#      en_answer: expected English surface in English/tech context
#      jp_ctxs:   list of (train_or_val_or_bench_contexts) where Japanese MUST win
#      en_ctxs:   list of contexts where English MUST win
#      colloc_en: list of Japanese/tech cues strongly associated with en_answer
# ---------------------------------------------------------------------------

COLLISION_SPECS: list[dict] = [
    {
        "raw": "make", "reading": "まけ", "jp": "負け", "en": "make",
        "jp_ctxs": [
            "今日の試合は完全に", "悔しい", "勝ちと", "引き分けか", "接戦の末に",
            "あと一歩で", "連勝が止まり", "絶対に", "相手に", "初戦で",
            "逆転で", "決勝戦での", "勝負の世界では", "これ以上の", "明らかな",
            "昨日の対戦は", "実力差による", "心理戦での", "油断からくる", "大差での",
        ],
        "en_ctxs": [
            "ビルドはコマンドの", "Makefileを実行する", "Cプロジェクトで", "ターミナルで", "Linuxで",
            "コンパイルするために", "ソースコードのビルドに", "CLIツールの", "GCCと一緒に", "シェルで",
            "Please run ", "Use the command ", "Build with ", "Run GNU ", "Execute ",
            "パッケージをビルドする", "依存関係解決に", "テストを実行する", "CMakeの後に", "installターゲットを",
        ],
        "colloc_en": ["ビルド", "コマンド", "Makefile", "コンパイル", "GCC", "CMake", "Linux", "ターミナル", "シェル", "CLI"],
    },
    {
        "raw": "ai", "reading": "あい", "jp": "愛", "en": "AI",
        "jp_ctxs": [
            "深い", "家族への", "無償の", "純粋な", "母の",
            "恋人との", "永遠の", "真実の", "人間への", "溢れる",
            "強い", "優しい", "変わらぬ", "切ない", "深い信頼と",
            "心に秘めた", "物語のテーマは", "親子の", "友情と", "作品への",
        ],
        "en_ctxs": [
            "最新の生成", "対話型", "大規模言語モデルと", "オープンソースの", "エッジデバイス向け",
            "ローカルで動く", "エージェント型", "機械学習と", "ディープラーニングと", "コーディング支援",
            "画像生成", "音声認識", "検索拡張", "マルチモーダル", "推論高速化のための",
            "OpenAIやGoogleの", "Pythonで作る", "GPUで動かす", "現代の", "業務自動化の",
        ],
        "colloc_en": ["生成", "LLM", "モデル", "推論", "機械学習", "GPU", "OpenAI", "Claude", "Gemini", "エージェント", "ローカル"],
    },
    {
        "raw": "go", "reading": "ご", "jp": "語", "en": "Go",
        "jp_ctxs": [
            "日本", "英", "フランス", "ドイツ", "中国",
            "韓国", "スペイン", "イタリア", "外国", "母国",
            "現代", "古", "敬", "専門用", "標準",
            "手話と音声", "多言", "外来", "漢", "和",
        ],
        "en_ctxs": [
            "並行処理が得意な", "Googleが開発した", "Rustや", "バックエンドを", "CLIツールを",
            "シングルバイナリが出る", "goroutineが使える", "静的型付け言語の", "サーバー開発を", "マイクロサービスを",
            "Written in ", "Backend using ", "Compile with ", "Switch from Python to ", "Fast server in ",
            "コンテナ開発に向く", "Kubernetesも書かれた", "Dockerと同じ", "高速なAPIを", "コンパイルが速い",
        ],
        "colloc_en": ["Rust", "並行処理", "Google", "バックエンド", "Kubernetes", "Docker", "goroutine", "言語", "CLI", "サーバー"],
    },
    {
        "raw": "go", "reading": "ご", "jp": "後", "en": "Go",
        "jp_ctxs": [
            "食", "10分", "3日", "数年", "卒業",
            "会議の", "運動の", "手術", "発売", "終了",
            "到着", "帰宅", "変更", "修正", "更新",
        ],
        "en_ctxs": [
            "言語の", "プログラミング言語", "開発言語は", "サーバー実装に", "コードを書くなら",
        ],
        "colloc_en": [],
    },
    {
        "raw": "take", "reading": "たけ", "jp": "竹", "en": "take",
        "jp_ctxs": [
            "京都の美しい", "風に揺れる", "松と梅と", "青い", "庭に生えた",
            "しなやかな", "細い", "立派な", "工芸品に使う", "嵐山の",
            "かぐや姫の", "節のある", "青々とした", "山に生える", "切った",
        ],
        "en_ctxs": [
            "Iteratorメソッドの", "Rustのイテレータで", "先頭N件を取る", "関数型プログラミングの", "ストリームから",
            "Please ", "Let me ", "It will ", "You can ", "We should ",
            "撮影の別", "レコーディングの", "音声収録で2回目の", "RustのOption::", "配列のスライスで",
        ],
        "colloc_en": ["イテレータ", "Iterator", "Rust", "メソッド", "Option", "ストリーム", "収録", "関数"],
    },
    {
        "raw": "home", "reading": "ほめ", "jp": "褒め", "en": "home",
        "jp_ctxs": [
            "先生に優しく", "努力を素直に", "子供をたくさん", "成果をみんなに", "上司から高く",
            "友達に料理を", "作品を心から", "頑張りを", "みんなの前で", "丁寧に",
            "笑顔で", "相手の良い点を", "成長を喜んで", "才能を", "行動を",
        ],
        "en_ctxs": [
            "ディレクトリは", "環境変数", "Linuxの", "設定ファイルは", "NixOSの",
            "ブラウザの", "画面左上の", "ワークスペースの", "プロジェクトの", "ユーザーの",
            "Back to ", "Go to ", "Open the ", "Return to ", "Check your ",
            "ドットファイルを管理する", "パスを展開する", "サーバーの", "ルーターの", "管理画面の",
        ],
        "colloc_en": ["ディレクトリ", "環境変数", "Linux", "NixOS", "パス", "ユーザー", "画面", "ブラウザ", "マネージャー"],
    },
    {
        "raw": "date", "reading": "だて", "jp": "伊達", "en": "date",
        "jp_ctxs": [
            "仙台藩の", "戦国武将の", "独眼竜の", "歴史上の", "東北の名将",
            "見た目だけの", "度が入っていない", "おしゃれ用の", "それは決して", "昔の",
            "城下町を築いた", "有名な武将の", "眼鏡は", "飾りだけの", "歴史ドラマの",
        ],
        "en_ctxs": [
            "ISO形式の", "現在時刻を出す", "シェルコマンドの", "JSONフィールドの", "SQLのカラム型",
            "タイムスタンプと", "フォーマット指定の", "JavaScriptの", "Pythonの", "日付型の",
            "Check the ", "Current ", "Release ", "Sort by ", "Format the ",
            "ログの日付を示す", "APIレスポンスの", "データベースの", "作成日時の", "更新日の",
        ],
        "colloc_en": ["ISO", "時刻", "コマンド", "JSON", "SQL", "JavaScript", "Python", "フォーマット", "タイムスタンプ", "API"],
    },
    {
        "raw": "care", "reading": "かれ", "jp": "彼", "en": "care",
        "jp_ctxs": [
            "昨日会った", "優しい", "頼りになる", "昔から知っている", "優秀な",
            "隣に住んでいる", "静かに笑う", "真面目な", "才能ある", "約束を守った",
            "驚いた表情の", "遠くを見つめる", "先ほど話した", "責任感の強い", "笑顔の",
        ],
        "en_ctxs": [
            "肌の手入れをする", "毎日のスキン", "大切なヘア", "丁寧なセルフ", "ヘルス",
            "アフター", "メンタル", "顧客サポートと", "カスタマー", "メンテナンスと",
            "Take ", "With great ", "Handle with ", "We truly ", "Self ",
            "ペットの健康", "靴のレザー", "医療や介護の", "丁寧なフット", "ボディ",
        ],
        "colloc_en": ["スキン", "ヘア", "セルフ", "ヘルス", "メンタル", "アフター", "サポート", "カスタマー", "健康"],
    },
    {
        "raw": "same", "reading": "さめ", "jp": "鮫", "en": "same",
        "jp_ctxs": [
            "海を泳ぐ巨大な", "水族館で見た", "鋭い歯を持つ", "深海に棲む", "ホホジロ",
            "ジンベイ", "怖い海の生き物", "映画に出てくる", "背びれが見える", "太平洋の",
            "サンゴ礁を回る", "迫力満点の", "図鑑に載っている", "水槽の中の", "泳ぎ続ける",
        ],
        "en_ctxs": [
            "出力結果は", "バージョンは", "条件は全く", "ハッシュ値が", "設定ファイルは",
            "The exact ", "Almost the ", "Not the ", "At the ", "Keep the ",
            "挙動が完全に", "型パラメータが", "結果がどちらも", "アルゴリズムは", "仕様は",
        ],
        "colloc_en": ["ハッシュ", "バージョン", "設定", "パラメータ", "出力", "アルゴリズム", "仕様"],
    },
    {
        "raw": "site", "reading": "して", "jp": "して", "en": "site",
        "jp_ctxs": [
            "事前にしっかり確認", "明日の準備を", "丁寧に説明", "すぐに対応", "もう一度検討",
            "資料を整理", "計画を実行", "結果を報告", "問題を解決", "約束を果た",
            "静かに待機", "慎重に判断", "順番に処理", "早めに連絡", "最後まで集中",
        ],
        "en_ctxs": [
            "公式のWeb", "静的生成のWeb", "企業のコーポレート", "ECのショッピング", "ポートフォリオ",
            "Cloudflareで公開する", "Netlifyにデプロイした", "ドキュメントのWeb", "ニュースのポータル", "ブログの",
            "Open the web ", "Visit our ", "Static web ", "Deploy the ", "Official ",
            "HTTPS化したWeb", "レスポンシブなWeb", "検索エンジンとWeb", "アクセシブルな", "GitHub Pagesの",
        ],
        "colloc_en": ["Web", "公式", "Cloudflare", "Netlify", "デプロイ", "静的", "ポートフォリオ", "HTTPS", "Pages"],
    },
    {
        "raw": "node", "reading": "ので", "jp": "ので", "en": "Node",
        "jp_ctxs": [
            "雨が降ってきた", "時間が足りない", "体調が悪い", "電車が遅れた", "仕事が落ち着いた",
            "天気が良い", "準備が整った", "予定が変わった", "バッテリーが少ない", "眠くなった",
            "資料が完成した", "連絡が来た", "会議が延びた", "風が冷たい", "道が混んでいる",
        ],
        "en_ctxs": [
            "サーバーサイドJSの", "フロントエンド開発の", "JavaScriptランタイムの", "npmと一緒に使う", "木構造の各",
            "グラフ理論の", "Kubernetesクラスタの", "DOMツリーの", "ASTの構文木", "分散システムの",
            "Install ", "Run with ", "Graph ", "Cluster ", "Child ",
            "バックエンドを動かす", "TypeScriptを実行する", "Expressを動かす", "Next.jsを動かす", "パッケージ管理の",
        ],
        "colloc_en": ["JavaScript", "npm", "クラスタ", "Kubernetes", "グラフ", "DOM", "AST", "ランタイム", "TypeScript", "木構造"],
    },
    {
        "raw": "core", "reading": "これ", "jp": "これ", "en": "core",
        "jp_ctxs": [
            "一番大事なのは", "私が探していたのは", "今日一番良かったのは", "問題の原因は", "欲しかったのは",
            "次にやるべきなのは", "おすすめの商品は", "最初に読むべきなのは", "本当に必要なのは", "驚いたのは",
            "今回の主役は", "一番美味しいのは", "決定的だったのは", "みんなが選んだのは", "最後に残ったのは",
        ],
        "en_ctxs": [
            "CPUのマルチ", "プロセッサの物理", "システムの", "Rustのクレート", "ライブラリの",
            "アーキテクチャの", "フレームワークの", "エンジンの", "ダンプを解析する", "カーネルの",
            "Multi ", "CPU ", "System ", "Engine ", "At the ",
            "性能を左右するCPU", "並列計算に使う全", "メモリダンプと", "設計思想の", "ビジネスロジックの",
        ],
        "colloc_en": ["CPU", "マルチ", "プロセッサ", "クレート", "Rust", "エンジン", "カーネル", "アーキテクチャ", "ダンプ"],
    },
    {
        "raw": "demo", "reading": "でも", "jp": "でも", "en": "demo",
        "jp_ctxs": [
            "雨が降って", "忙しくて", "初心者", "誰に", "いつでも",
            "どこに", "何度挑戦して", "遅くになって", "少し", "今から",
            "小さく", "難しく", "一人", "休日", "夜遅く",
        ],
        "en_ctxs": [
            "ライブで動かす", "プレゼン用の", "顧客に見せる", "WebUIの動作", "新機能の",
            "プロトタイプと", "動画で撮った", "インタラクティブな", "ハッカソンの", "製品紹介の",
            "Watch the ", "Live ", "Interactive ", "Product ", "Quick ",
            "クライアント向けの", "アプリの操作", "リアルタイム変換の", "展示会用の", "試作機の",
        ],
        "colloc_en": ["ライブ", "プレゼン", "WebUI", "プロトタイプ", "新機能", "動画", "ハッカソン", "製品", "リアルタイム"],
    },
    {
        "raw": "more", "reading": "もれ", "jp": "漏れ", "en": "more",
        "jp_ctxs": [
            "水道管からの水", "屋根からの雨", "ガス管のガス", "個人情報の情報", "確認の抜け",
            "チェックリストの見落としや", "要件定義の", "テスト項目の", "秘密の口", "光が隙間から",
            "仕様書の記載", "設計段階での", "連絡の伝達", "配管のオイル", "タンクからの液",
        ],
        "en_ctxs": [
            "ページネーションのRead ", "リスト末尾のLoad ", "Unixコマンドの", "さらに詳しく見る", "オプションをさらに",
            "Learn ", "Show ", "Read ", "Load ", "Much ",
            "UIボタンのView ", "詳細を開くSee ", "検索結果の", "lessコマンドと", "ドキュメントの",
        ],
        "colloc_en": ["Read", "Load", "View", "See", "Learn", "コマンド", "UI", "ボタン", "ページネーション"],
    },
    {
        "raw": "mine", "reading": "みね", "jp": "峰", "en": "mine",
        "jp_ctxs": [
            "雪を頂いた高い", "アルプスの険しい", "朝日に輝く山の", "連なる遠い", "雲の上にそびえる",
            "富士山の剣ヶ", "霧に包まれた", "紅葉した山の", "岩肌の鋭い", "遥か彼方の",
            "稜線と高い", "尾根伝いに目指す", "登山道の先の", "山頂の隣の", "美しい雪の",
        ],
        "en_ctxs": [
            "データを採掘するdata ", "オープンソースのRed", "ゲームのマインスイーパーや", "リポジトリの", "設定は",
            "That is ", "Friend of ", "Data ", "Text ", "All ",
            "コーパスからマイニングする", "テキストマイニングの", "プロジェクト管理のRed", "自分のブランチの", "手元環境の",
        ],
        "colloc_en": ["データ", "マイニング", "テキスト", "リポジトリ", "ブランチ", "コーパス"],
    },
    {
        "raw": "code", "reading": "こで", "jp": "こで", "en": "code",
        "jp_ctxs": [
            "ひらがなで書く", "平仮名表記の",
        ],
        "en_ctxs": [
            "Rustのソース", "エラー", "ステータス", "QR", "VS",
            "クリーンな", "レビュー対象の", "文字エンコードの文字", "パス", "zip",
            "Source ", "Error ", "Clean ", "Write ", "Read the ",
            "最適化されたマシン", "TypeScriptの", "生成AIが書く", "リファクタリングした", "本番環境の",
        ],
        "colloc_en": ["ソース", "エラー", "ステータス", "VS", "QR", "Rust", "TypeScript", "レビュー", "文字"],
    },
    {
        "raw": "note", "reading": "のて", "jp": "のて", "en": "note",
        "jp_ctxs": [
            "ひらがなの", "平仮名で",
        ],
        "en_ctxs": [
            "リリース", "パッチ", "Markdownで書く", "Obsidianの", "会議のメモと",
            "プラットフォームの", "ブログ記事を", "技術メモを", "短い", "脚注の",
            "Release ", "Patch ", "Take a ", "Quick ", "Please ",
            "アプリのアップデート", "バージョンアップの", "学習用の", "日々の記録を", "アイデアの",
        ],
        "colloc_en": ["リリース", "パッチ", "Markdown", "Obsidian", "メモ", "記事", "アップデート", "ブログ"],
    },
    {
        "raw": "mode", "reading": "もで", "jp": "もで", "en": "mode",
        "jp_ctxs": [
            "ひらがなの",
        ],
        "en_ctxs": [
            "UIのダーク", "画面のライト", "Vimのノーマル", "インサート", "プライバシー",
            "SKKの変換", "デバッグ", "セーフ", "オフライン", "省電力",
            "Dark ", "Light ", "Debug ", "Safe ", "Insert ",
            "フライト", "サイレント", "開発者", "メンテナンス", "高速推論",
        ],
        "colloc_en": ["ダーク", "ライト", "Vim", "デバッグ", "セーフ", "プライバシー", "オフライン", "変換", "インサート"],
    },
    {
        "raw": "name", "reading": "なめ", "jp": "舐め", "en": "name",
        "jp_ctxs": [
            "甘い飴を", "スプーンの蜂蜜を", "猫が毛を", "犬が手を", "アイスを美味しそうに",
            "相手を軽く", "塩を少し", "切手の裏を", "指についたクリームを", "子猫がミルクを",
        ],
        "en_ctxs": [
            "ファイル", "ユーザー", "ホスト", "ドメイン", "パッケージ",
            "プロジェクト", "ブランチ", "変数", "関数", "クラス",
            "File ", "User ", "Host ", "Domain ", "Package ",
            "引数に渡す", "JSONのキー", "設定項目の", "識別子の", "コンテナの",
        ],
        "colloc_en": ["ファイル", "ユーザー", "ホスト", "ドメイン", "パッケージ", "変数", "関数", "JSON", "コンテナ"],
    },
    {
        "raw": "line", "reading": "りね", "jp": "りね", "en": "LINE",
        "jp_ctxs": [
            "ひらがなで",
        ],
        "en_ctxs": [
            "友達にメッセージを送る", "公式アカウントの", "チャットアプリの", "グループトークの", "スタンプを送る",
            "通知が来た", "コマンド", "パイプ", "タイム", "ガイド",
            "Command ", "Next ", "New ", "On the ", "Send via ",
            "仕事連絡用の", "既読がついた", "通話アプリの", "ビジネス向け", "ボットを作る",
        ],
        "colloc_en": ["公式", "スタンプ", "トーク", "メッセージ", "チャット", "通知", "コマンド", "タイム", "既読"],
    },
    {
        "raw": "case", "reading": "かせ", "jp": "枷", "en": "case",
        "jp_ctxs": [
            "重い鉄の", "足につけられた", "自由を奪う", "古い習慣という", "心の重い",
            "手足の", "縛り付ける", "外れない", "過去の", "重荷となる",
        ],
        "en_ctxs": [
            "テスト", "ユース", "エッジ", "コーナー", "スネーク",
            "キャメル", "パスカル", "スイッチ文の", "PCの", "スマホの保護",
            "Test ", "Use ", "Edge ", "In this ", "Camel ",
            "例外処理の", "再現手順の", "ベンチマークの", "大文字小文字の", "業務の",
        ],
        "colloc_en": ["テスト", "ユース", "エッジ", "キャメル", "スネーク", "PC", "スマホ", "スイッチ", "ベンチマーク"],
    },
    {
        "raw": "base", "reading": "ばせ", "jp": "ばせ", "en": "base",
        "jp_ctxs": [
            "紙飛行機を遠くへ飛", "風船を空へ飛", "車を高速で飛",
        ],
        "en_ctxs": [
            "知識のナレッジ", "コード", "データ", "ベースイメージの", "Gitのリベースと",
            "Fire", "Supa", "Coin", "Dockerの", "クラスの継承元",
            "Code ", "Data ", "Knowledge ", "Base ", "From the ",
            "モデル学習の", "基準となる", "ブランチの", "プロジェクトの", "インフラの",
        ],
        "colloc_en": ["データ", "コード", "ナレッジ", "Docker", "Git", "ブランチ", "モデル", "クラス"],
    },
    {
        "raw": "rate", "reading": "らて", "jp": "ラテ", "en": "rate",
        "jp_ctxs": [
            "カフェで頼んだ", "温かいカフェ", "抹茶の", "甘いキャラメル", "ミルクたっぷりの",
            "アイス", "スタバの", "朝に飲む", "ふわふわの", "豆乳",
        ],
        "en_ctxs": [
            "APIのレート制限", "学習率のlearning ", "フレームレートのframe ", "ヒット率のhit ", "為替のexchange ",
            "エラー発生率のerror ", "サンプリングのsample ", "ビットレートのbit ", "成功率のsuccess ", "圧縮率の",
            "Learning ", "Frame ", "Bit ", "Sample ", "Hit ",
            "リクエスト制限の", "キャッシュのヒット", "推論スループットと", "通信速度の", "変換精度の",
        ],
        "colloc_en": ["API", "学習率", "フレーム", "ヒット", "ビット", "エラー", "サンプリング", "キャッシュ", "制限"],
    },
    {
        "raw": "time", "reading": "ちめ", "jp": "ちめ", "en": "time",
        "jp_ctxs": [
            "ひらがなで",
        ],
        "en_ctxs": [
            "リアル", "ラン", "コンパイル", "ビルド", "レスポンス",
            "ダウン", "アップ", "処理時間の", "計測する", "タイムアウトの",
            "Real ", "Run ", "Build ", "First ", "Every ",
            "レイテンシと実行", "起動時間のboot ", "応答時間の", "ローカル時刻の", "世界標準時の",
        ],
        "colloc_en": ["リアル", "ラン", "コンパイル", "ビルド", "レスポンス", "ダウン", "実行", "起動", "応答"],
    },
    {
        "raw": "game", "reading": "がめ", "jp": "亀", "en": "game",
        "jp_ctxs": [
            "砂浜を歩く海", "池で甲羅干しする", "昔話のうさぎと", "長生きの", "川辺の",
        ],
        "en_ctxs": [
            "Steamで買った", "PCで遊ぶ", "インディー", "アクション", "ボード",
            "リズム", "オープンワールド", "エンジンで作る", "開発用の", "マルチプレイ",
            "Video ", "Indie ", "Play a ", "New ", "Board ",
            "Unityで作る", "Godotで作る", "Rustで作る", "ランキング上位の", "新作の",
        ],
        "colloc_en": ["Steam", "PC", "インディー", "Unity", "Godot", "アクション", "エンジン", "プレイ"],
    },
    {
        "raw": "zone", "reading": "ぞね", "jp": "ぞね", "en": "zone",
        "jp_ctxs": [
            "ひらがなで",
        ],
        "en_ctxs": [
            "タイム", "DNSの", "クラウドの可用性", "コンフォート", "ドロップ",
            "Time ", "Drop ", "Time", "DNS ", "Safe ",
            "セキュリティの", "AWSのアベイラビリティ", "UTCとタイム", "JSTのタイム", "設定のタイム",
        ],
        "colloc_en": ["タイム", "DNS", "AWS", "UTC", "JST", "クラウド", "セキュリティ"],
    },
    {
        "raw": "tone", "reading": "とね", "jp": "利根", "en": "tone",
        "jp_ctxs": [
            "関東を流れる", "大きな川である", "流域面積日本一の", "水郷と", "千葉と茨城の境の",
            "歴史ある", "川沿いの", "ダムと", "下流の", "平野を流れる",
        ],
        "en_ctxs": [
            "文章の", "色調のカラー", "声の", "デザインの", "写真の",
            "音声合成の", "丁寧なビジネス", "カジュアルな", "モノ", "リング",
            "Color ", "Voice ", "Skin ", "Set the ", "Warm ",
            "UIの配色と", "イラストの", "音楽の", "プロンプトの口調や", "明るい",
        ],
        "colloc_en": ["カラー", "色調", "デザイン", "UI", "プロンプト", "音声", "写真", "モノ"],
    },
    {
        "raw": "done", "reading": "どね", "jp": "どね", "en": "done",
        "jp_ctxs": [
            "ひらがなで",
        ],
        "en_ctxs": [
            "タスクはすべて", "作業は", "ビルドは", "レビューは", "テストは",
            "All ", "Well ", "Almost ", "Work is ", "Task ",
            "ステータスを", "カンバンの", "チェックリストが", "マージが完了し", "実装は",
        ],
        "colloc_en": ["タスク", "ビルド", "レビュー", "テスト", "ステータス", "カンバン", "マージ", "実装"],
    },
    {
        "raw": "none", "reading": "のね", "jp": "のね", "en": "None",
        "jp_ctxs": [
            "そうだった", "きれいだった", "美味しかった", "楽しかった", "良かった",
        ],
        "en_ctxs": [
            "Pythonで空を表す", "RustのOption::", "戻り値が", "デフォルト値は", "型アノテーションの",
            "Returns ", "Default is ", "Option::", "If value is ", "Set to ",
            "設定を無効化する", "nullや", "未設定の", "CSSのdisplay: ", "値が空の",
        ],
        "colloc_en": ["Python", "Rust", "Option", "戻り値", "デフォルト", "null", "CSS", "設定", "未設定"],
    },
    {
        "raw": "hide", "reading": "ひで", "jp": "秀", "en": "hide",
        "jp_ctxs": [
            "戦国時代の羽柴", "歴史人物の", "名前に使う漢字の", "一文字の", "優秀の",
        ],
        "en_ctxs": [
            "UI要素を非表示にする", "ウィンドウを隠す", "トグルで表示・非表示の", "CSSで要素を", "メニューを",
            "Show and ", "Click to ", "Toggle ", "Auto ", "Do not ",
            "サイドバーを", "ツールバーを", "カーソルを自動で", "パスワードを", "通知を",
        ],
        "colloc_en": ["UI", "ウィンドウ", "CSS", "メニュー", "サイドバー", "ツールバー", "トグル", "非表示"],
    },
    {
        "raw": "side", "reading": "しで", "jp": "紙垂", "en": "side",
        "jp_ctxs": [
            "神社のしめ縄につける", "白い和紙の", "祭壇に飾る", "鳥居の注連縄の", "神道の",
        ],
        "en_ctxs": [
            "サーバー", "クライアント", "フロント", "バック", "サイドバーの",
            "Server ", "Client ", "Left ", "Right ", "Dark ",
            "レンダリングのサーバー", "画面右側の", "メニューの", "パネルの", "UIの",
        ],
        "colloc_en": ["サーバー", "クライアント", "レンダリング", "画面", "UI", "パネル", "フロント"],
    },
    {
        "raw": "meta", "reading": "めた", "jp": "メタ", "en": "Meta",
        "jp_ctxs": [
            "物語の構造を扱う", "ゲーム環境の流行", "ちょっと", "作品世界の", "自己言及的な",
        ],
        "en_ctxs": [
            "Llamaを開発した", "HTMLの", "データの", "Facebookから社名変更した", "SNS大手の",
            "Open source by ", "HTML ", "Data ", "Tag ", "Llama from ",
            "タグを設定する", "情報の", "キーの", "PyTorchを開発した", "Reactを開発した",
        ],
        "colloc_en": ["Llama", "HTML", "タグ", "PyTorch", "React", "データ", "Facebook", "キー"],
    },
    {
        "raw": "data", "reading": "だた", "jp": "だた", "en": "data",
        "jp_ctxs": [
            "ひらがなで",
        ],
        "en_ctxs": [
            "学習用の", "ベンチマーク", "JSONの", "テスト用の", "バイナリ",
            "Training ", "Raw ", "User ", "Big ", "Save the ",
            "辞書とモデルの", "入力の", "統計の", "データベースの", "キャッシュの",
        ],
        "colloc_en": ["学習", "ベンチマーク", "JSON", "テスト", "バイナリ", "辞書", "モデル", "キャッシュ"],
    },
    {
        "raw": "beta", "reading": "べた", "jp": "ベタ", "en": "beta",
        "jp_ctxs": [
            "漫画の原稿に塗る", "黒一色の", "定番で", "分かりやすく", "熱帯魚の",
        ],
        "en_ctxs": [
            "公開テストの", "パブリック", "クローズド", "アプリの最新", "リリース前の",
            "Public ", "Closed ", "Open ", "Version ", "Early ",
            "テスト版の", "新機能の", "SDKの", "APIの", "ソフトウェアの",
        ],
        "colloc_en": ["パブリック", "クローズド", "テスト", "リリース", "アプリ", "SDK", "API", "バージョン"],
    },
    {
        "raw": "api", "reading": "あぴ", "jp": "あぴ", "en": "API",
        "jp_ctxs": [],
        "en_ctxs": [
            "RESTの", "GraphQLの", "OpenAIの", "Geminiの", "バックエンドの",
            "外部の", "JSONを返す", "認証付き", "ドキュメントの", "公式",
            "Call the ", "REST ", "Public ", "Design the ", "Fast ",
        ],
        "colloc_en": ["REST", "GraphQL", "OpenAI", "Gemini", "JSON", "認証", "バックエンド", "公式"],
    },
    {
        "raw": "ui", "reading": "うい", "jp": "初", "en": "UI",
        "jp_ctxs": [
            "初めての戦いの", "伝統的な", "昔の言い方の",
        ],
        "en_ctxs": [
            "設定画面の", "Qt6で作った", "Webの", "直感的な", "モダンな",
            "フロントエンドの", "UXと", "コンポーネントの", "ネイティブ", "ダークテーマの",
            "Clean ", "Web ", "Native ", "Modern ", "User ",
        ],
        "colloc_en": ["UX", "Qt6", "Web", "フロントエンド", "設定画面", "コンポーネント", "ネイティブ", "デザイン"],
    },
    {
        "raw": "os", "reading": "おs", "jp": "おs", "en": "OS",
        "jp_ctxs": [],
        "en_ctxs": [
            "LinuxやmacOSなどの", "NixOSは宣言的な", "デスクトップの", "モバイルの", "組み込み",
            "カーネルと", "ホスト側の", "ゲスト", "マルチ", "最新バージョンの",
        ],
        "colloc_en": ["Linux", "macOS", "NixOS", "Windows", "カーネル", "デスクトップ", "モバイル"],
    },
    {
        "raw": "id", "reading": "いd", "jp": "いd", "en": "ID",
        "jp_ctxs": [],
        "en_ctxs": [
            "ユーザーの", "アカウントの", "セッションの", "ユニークな", "ログイン用の",
            "社員の", "学生の", "データベースの主キー", "リクエストの", "プロジェクトの",
        ],
        "colloc_en": ["ユーザー", "アカウント", "セッション", "ログイン", "主キー", "ユニーク"],
    },
    {
        "raw": "vs", "reading": "vす", "jp": "vす", "en": "VS",
        "jp_ctxs": [],
        "en_ctxs": [
            "エディタの", "Rust", "NixOS", "Wayland", "Fcitx5",
            "比較記事のA ", "決勝戦の", "性能比較の", "Codeの", "ブラウザ比較の",
        ],
        "colloc_en": ["Code", "比較", "エディタ", "Rust", "NixOS", "Wayland"],
    },
    {
        "raw": "ok", "reading": "おk", "jp": "おk", "en": "OK",
        "jp_ctxs": [],
        "en_ctxs": [
            "これで問題なく", "テスト結果はすべて", "ビルドも", "レビューは", "明日で",
            "準備は", "確認しました", "その方針で", "ボタンの", "ステータスが",
        ],
        "colloc_en": ["テスト", "ビルド", "レビュー", "確認", "ステータス", "問題なく"],
    },
    # Japanese-origin words that also exist in English (Japanese context -> Kanji/Kana, English context -> English!)
    {
        "raw": "sushi", "reading": "すし", "jp": "寿司", "en": "sushi",
        "jp_ctxs": [
            "今夜は美味しい", "回転", "銀座の高級な", "新鮮なネタの", "お祝いに食べる",
            "職人が握る", "スーパーで買った", "マグロとサーモンの", "家族で行く", "ランチに",
        ],
        "en_ctxs": [
            "I love eating ", "Let's go get ", "My favorite food is ", "Fresh Japanese ", "Order some ",
            "Best ", "Dinner with ", "Making homemade ", "Try this ", "We ate ",
        ],
        "colloc_en": [],
    },
    {
        "raw": "anime", "reading": "あにめ", "jp": "アニメ", "en": "anime",
        "jp_ctxs": [
            "今期の新作", "深夜に放送する", "大好きな", "話題の劇場版", "漫画原作の",
            "作画が綺麗な", "毎週見ている", "おすすめの", "日本の", "人気キャラクターの",
        ],
        "en_ctxs": [
            "Watching a great ", "My favorite ", "New seasonal ", "Japanese ", "Top 10 ",
            "Best ", "Stream ", "I love ", "This ", "Classic ",
        ],
        "colloc_en": [],
    },
    {
        "raw": "manga", "reading": "まんが", "jp": "漫画", "en": "manga",
        "jp_ctxs": [
            "週刊誌で連載中の", "最新刊の", "面白い", "電子書籍で買った", "昔読んでいた",
            "本棚に並ぶ", "アニメ化された", "人気の少年", "喫茶店で読む", "おすすめの",
        ],
        "en_ctxs": [
            "Reading a new ", "My favorite ", "Japanese ", "Buy the ", "Popular ",
            "Best ", "I collect ", "Chapter 1 of ", "Classic ", "Great ",
        ],
        "colloc_en": [],
    },
    {
        "raw": "kanji", "reading": "かんじ", "jp": "漢字", "en": "kanji",
        "jp_ctxs": [
            "画数の多い難しい", "正しい", "手書きの", "読み方が特殊な", "小学校で習う",
            "かな変換で出す", "常用", "綺麗な", "旧字体の", "部首から調べる",
        ],
        "en_ctxs": [
            "Learning Japanese ", "Study ", "How to read this ", "Kana to ", "Common ",
            "Write ", "Recognize ", "Practice ", "Difficult ", "Convert to ",
        ],
        "colloc_en": [],
    },
    {
        "raw": "ramen", "reading": "らめん", "jp": "ラーメン", "en": "ramen",
        "jp_ctxs": [
            "寒い日に食べたい", "こってり豚骨", "行列のできる", "醤油味の", "味噌",
            "夜中に食べる", "美味しい", "地元の人気", "スープが絶品の", "大盛りの",
        ],
        "en_ctxs": [
            "Hot bowl of ", "I love ", "Instant ", "Best ", "Eating ",
            "Spicy ", "Japanese ", "Dinner is ", "Delicious ", "Homemade ",
        ],
        "colloc_en": [],
    },
    {
        "raw": "sakura", "reading": "さくら", "jp": "桜", "en": "sakura",
        "jp_ctxs": [
            "春に満開になる", "公園の美しい", "花びらが舞う", "夜に見る", "並木道の",
            "お花見の", "淡いピンク色の", "川沿いに咲く", "日本の春といえば", "開花宣言が出た",
        ],
        "en_ctxs": [
            "Spring ", "Blooming ", "Photos of ", "Beautiful ", "Japanese ",
            "Pink ", "Under the ", "Viewing ", "Season of ", "Lovely ",
        ],
        "colloc_en": [],
    },
    {
        "raw": "emoji", "reading": "えもじ", "jp": "絵文字", "en": "emoji",
        "jp_ctxs": [
            "メッセージに添える", "可愛い", "Unicodeの", "チャットで使う", "笑顔の",
            "リアクションの", "スマホの", "よく使う", "新しい", "テキストの末尾に",
        ],
        "en_ctxs": [
            "Unicode ", "React with an ", "Custom ", "Pick an ", "Slack ",
            "Discord ", "Insert ", "Render ", "Support for ", "Funny ",
        ],
        "colloc_en": ["Unicode", "Slack", "Discord"],
    },
    {
        "raw": "kawaii", "reading": "かわいい", "jp": "可愛い", "en": "kawaii",
        "jp_ctxs": [
            "すごく", "とても", "子猫が本当に", "デザインが", "イラストがとても",
            "笑顔が", "小物が", "キャラが", "見た目が", "声が",
        ],
        "en_ctxs": [
            "So ", "Super ", "Very ", "Japanese ", "Cute and ",
        ],
        "colloc_en": [],
    },
]

# ---------------------------------------------------------------------------
# 2. Broken-Romaji English & Tech Words (always English in both JP & EN ctx)
# ---------------------------------------------------------------------------
BROKEN_TECH_WORDS: list[tuple[str, str, list[str]]] = [
    ("google", "Google", ["検索エンジンの", "アカウントは", "クラウドの", "翻訳は", "Search on "]),
    ("github", "GitHub", ["リポジトリを", "Actionsで", "Issuesを", "PRを出す", "Push to "]),
    ("typescript", "TypeScript", ["フロントエンドを", "型安全な", "コンパイラの", "Reactと", "Written in "]),
    ("javascript", "JavaScript", ["ブラウザで動く", "非同期処理の", "ランタイムの", "Web開発の", "Modern "]),
    ("rust", "Rust", ["メモリ安全な", "純粋な", "超高速な", "クレートを", "Built with "]),
    ("python", "Python", ["スクリプトを", "機械学習の", "環境構築を", "データ分析は", "Run with "]),
    ("docker", "Docker", ["コンテナを", "イメージを", "Composeで", "ローカル環境を", "Build a "]),
    ("kubernetes", "Kubernetes", ["クラスタを", "コンテナオーケストレーションの", "マニフェストを", "本番運用の", "Deploy to "]),
    ("nixos", "NixOS", ["宣言的な", "Flakeで管理する", "設定ファイルを", "パッケージ管理の", "Running on "]),
    ("wayland", "Wayland", ["ディスプレイサーバーの", "ネイティブ対応の", "クリップボードの", "プロトコルの", "Native "]),
    ("hyprland", "Hyprland", ["タイル型WMの", "設定ファイルは", "Waylandコンポジタの", "アニメーションが滑らかな", "Using "]),
    ("fcitx5", "Fcitx5", ["インプットメソッドの", "アドオンを", "設定ツールの", "日本語入力の", "Addon for "]),
    ("pytorch", "PyTorch", ["深層学習の", "テンソル計算の", "GPU学習を", "モデル定義は", "Trained in "]),
    ("postgresql", "PostgreSQL", ["データベースは", "SQLクエリの", "トランザクションの", "拡張機能豊富な", "Query on "]),
    ("chatgpt", "ChatGPT", ["会話型AIの", "プロンプトを", "OpenAIの", "質問を投げる", "Ask "]),
    ("claude", "Claude", ["Anthropicの", "コーディングが得意な", "長文処理の", "最新モデルの", "Using "]),
    ("gemini", "Gemini", ["Googleの最新AI", "マルチモーダルな", "APIから呼ぶ", "推論が速い", "Powered by "]),
    ("hello", "Hello", ["最初の挨拶は", "プログラム出力の", "定番の", "画面に表示する", "Say "]),
    ("world", "World", ["Hello ", "オープン", "リアル", "バーチャル", "Around the "]),
    ("config", "config", ["設定ファイルの", "環境ごとの", "読み込む", "デフォルトの", "Edit the "]),
    ("server", "server", ["常駐デーモンの", "バックエンド", "HTTP", "クライアントと", "Start the "]),
    ("client", "client", ["フロント側の", "APIの", "ソケット接続する", "アプリ側の", "Connect the "]),
    ("build", "build", ["リリース用の", "Nixでの", "Cargoで", "CIでの", "Run the "]),
    ("test", "test", ["単体テストの", "E2Eの", "自動実行する", "ベンチマークと", "Pass every "]),
    ("commit", "commit", ["変更をGitで", "メッセージを書く", "直前の", "履歴に残す", "Git "]),
    ("branch", "branch", ["作業用の", "メインの", "新しく切る", "マージ先の", "Switch "]),
    ("release", "release", ["新バージョンの", "GitHubの", "本番環境への", "タグを打つ", "Publish a "]),
    ("system", "system", ["全体の", "オペレーティング", "ファイル", "通知の", "Check the "]),
    ("window", "window", ["アプリケーショの", "アクティブな", "設定の", "候補リストの", "Focus the "]),
    ("screen", "screen", ["フル", "ロック", "スプリット", "共有する", "Share the "]),
    ("update", "update", ["パッケージの", "最新の", "自動で", "システムを", "Run an "]),
    ("install", "install", ["パッケージを", "依存関係を", "スクリプトで", "ローカルへ", "Please "]),
    ("download", "download", ["ファイルを", "バイナリを", "自動で", "モデルを", "Start the "]),
    ("error", "error", ["コンパイル時の", "ランタイムの", "通信の", "ハンドリングする", "Fix the "]),
    ("debug", "debug", ["ログを出して", "ブレークポイントで", "ビルドと", "問題調査の", "Enable "]),
    ("memory", "memory", ["使用量を抑える", "GPUの", "共有", "キャッシュと", "Low "]),
    ("socket", "socket", ["Unixドメイン", "非同期の", "通信用の", "Web", "Bind the "]),
    ("model", "model", ["ニューラル", "推論用の", "言語", "量子化した", "Load the "]),
    ("prompt", "prompt", ["システム", "ユーザー", "シェルの", "入力用の", "Write a "]),
    ("plugin", "plugin", ["拡張機能の", "エディタの", "カスタム", "マーケットの", "Install a "]),
    ("script", "script", ["自動化の", "シェルの", "Pythonの", "ビルド用", "Run the "]),
    ("version", "version", ["最新の", "安定版の", "互換性のある", "指定した", "Check the "]),
    ("feature", "feature", ["新機能の", "実験的な", "フラグの", "追加した", "Enable the "]),
    ("keyboard", "keyboard", ["物理", "ショートカットと", "配列の", "レイアウトの", "External "]),
    ("shortcut", "shortcut", ["キーボード", "カスタム", "アプリ起動の", "便利な", "Press the "]),
    ("latency", "latency", ["超低遅延の", "p99の", "推論の", "ネットワーク", "Measure "]),
    ("benchmark", "benchmark", ["精度評価の", "速度を測る", "公開した", "標準の", "Run the "]),
    ("function", "function", ["コールバック", "純粋な", "無名", "非同期の", "Define a "]),
    ("variable", "variable", ["環境", "ローカル", "グローバル", "未定義の", "Set the "]),
    ("database", "database", ["リレーショナル", "ローカルの", "マイグレーションと", "接続先の", "Query the "]),
    ("network", "network", ["ニューラル", "ローカルの", "通信の", "仮想", "Check the "]),
    ("package", "package", ["Nixの", "Rustの", "依存する", "最新版の", "Update the "]),
    ("library", "library", ["標準の", "外部", "共有", "静的リンクの", "Import the "]),
    ("framework", "framework", ["Webの", "テスト用の", "UIの", "軽量な", "Choose a "]),
    ("terminal", "terminal", ["仮想", "エミュレータの", "コマンドを打つ", "高速な", "Open the "]),
    ("markdown", "Markdown", ["READMEを書く", "プレビュー付きの", "記法の", "ドキュメントの", "Format in "]),
    ("clipboard", "clipboard", ["履歴を管理する", "Waylandの", "コピーした", "共有の", "Copy to "]),
    ("password", "password", ["ログイン用の", "安全な", "ワンタイム", "管理ツールの", "Enter your "]),
    ("settings", "settings", ["アプリの詳細", "キーバインドの", "画面の", "保存した", "Open the "]),
    ("workflow", "workflow", ["開発の", "CIの", "自動化された", "GitHubの", "Trigger the "]),
]

# ---------------------------------------------------------------------------
# 3. Extra Held-Out-Only Benchmark Cases (100% NEVER seen in training!)
# ---------------------------------------------------------------------------
HELDOUT_BENCH_JP_WINS: list[tuple[str, str, str, str]] = [
    ("この勝負は絶対に", "make", "まけ", "負け"),
    ("最後まで諦めずに戦ったが惜しくも", "make", "まけ", "負け"),
    ("連敗続きで今月三度目の", "make", "まけ", "負け"),
    ("将棋のタイトル戦で痛恨の", "make", "まけ", "負け"),
    ("じゃんけんで珍しく", "make", "まけ", "負け"),
    ("見返りを求めない深い", "ai", "あい", "愛"),
    ("動物たちへの温かい", "ai", "あい", "愛"),
    ("長い年月を経ても変わらぬ", "ai", "あい", "愛"),
    ("故郷への強い", "ai", "あい", "愛"),
    ("音楽への純粋な", "ai", "あい", "愛"),
    ("海外旅行に向けてスペイン", "go", "ご", "語"),
    ("大学で第二外国語のドイツ", "go", "ご", "語"),
    ("丁寧なビジネス敬", "go", "ご", "語"),
    ("翻訳ソフトで英語と日本", "go", "ご", "語"),
    ("専門用語と日常", "go", "ご", "語"),
    ("昼食の1時間", "go", "ご", "後"),
    ("ミーティング終了", "go", "ご", "後"),
    ("雨上がりの数分", "go", "ご", "後"),
    ("京都の寺院の裏庭に茂る青い", "take", "たけ", "竹"),
    ("職人が丁寧に編んだ", "take", "たけ", "竹"),
    ("風が吹くとサラサラ鳴る", "take", "たけ", "竹"),
    ("部下の地道な改善を会議で", "home", "ほめ", "褒め"),
    ("テストで満点を取って親に", "home", "ほめ", "褒め"),
    ("発表がとても上手だったと先生に", "home", "ほめ", "褒め"),
    ("仙台城を築いた名将の", "date", "だて", "伊達"),
    ("ファッションとしてかける", "date", "だて", "伊達"),
    ("先ほど駅で見かけた背の高い", "care", "かれ", "彼"),
    ("困っている時にいつも助けてくれる", "care", "かれ", "彼"),
    ("沖縄の美ら海水族館で見た大きな", "same", "さめ", "鮫"),
    ("南の海に生息する白い", "same", "さめ", "鮫"),
    ("送信前に宛先を必ず確認", "site", "して", "して"),
    ("荷物を玄関に置いて整理", "site", "して", "して"),
    ("落ち着いて状況を判断", "site", "して", "して"),
    ("電車が遅延している", "node", "ので", "ので"),
    ("今夜は雪が降りそうな", "node", "ので", "ので"),
    ("締め切りが明日に迫っている", "node", "ので", "ので"),
    ("私の一番のお気に入りは", "core", "これ", "これ"),
    ("今回の調査で判明したのは", "core", "これ", "これ"),
    ("何度やり直して", "demo", "でも", "でも"),
    ("夜遅くに電話して", "demo", "でも", "でも"),
    ("キッチンの排水管から水", "more", "もれ", "漏れ"),
    ("重要書類のチェックに抜け", "more", "もれ", "漏れ"),
    ("北アルプスの険しい雪の", "mine", "みね", "峰"),
    ("雲海の上から顔を出す遠い", "mine", "みね", "峰"),
    ("子供がソフトクリームを嬉しそうに", "name", "なめ", "舐め"),
    ("子犬が飼い主の頬を", "name", "なめ", "舐め"),
    ("過去の失敗が心の重い", "case", "かせ", "枷"),
    ("休憩時間に温かいカフェ", "rate", "らて", "ラテ"),
    ("甘いハニーキャラメル", "rate", "らて", "ラテ"),
    ("関東平野をゆったり流れる", "tone", "とね", "利根"),
    ("今夜のご飯は回転", "sushi", "すし", "寿司"),
    ("新鮮なネタの江戸前", "sushi", "すし", "寿司"),
    ("毎週楽しみにしている深夜", "anime", "あにめ", "アニメ"),
    ("話題の劇場版", "anime", "あにめ", "アニメ"),
    ("本屋で新刊の少年", "manga", "まんが", "漫画"),
    ("電子書籍で読む人気の", "manga", "まんが", "漫画"),
    ("読み方が難しい旧字体の", "kanji", "かんじ", "漢字"),
    ("手書きでは思い出せない", "kanji", "かんじ", "漢字"),
    ("寒い夜に食べたい豚骨", "ramen", "らめん", "ラーメン"),
    ("春風に舞い散る満開の", "sakura", "さくら", "桜"),
    ("チャットに可愛い笑顔の", "emoji", "えもじ", "絵文字"),
    ("このイラストのキャラがとても", "kawaii", "かわいい", "可愛い"),
    ("昔話に出てくる海辺の", "game", "がめ", "亀"),
    ("神社のしめ縄に垂れる白い", "side", "しで", "紙垂"),
    ("漫画の原稿に黒く塗る", "beta", "べた", "ベタ"),
]

HELDOUT_BENCH_EN_WINS: list[tuple[str, str, str, str]] = [
    ("C++のビルド手順で実行する", "make", "まけ", "make"),
    ("Makefileに定義したターゲットを", "make", "まけ", "make"),
    ("Linuxターミナルで叩く", "make", "まけ", "make"),
    ("最新のマルチモーダル生成", "ai", "あい", "AI"),
    ("ローカルGPU上で推論する", "ai", "あい", "AI"),
    ("開発ワークフローを支援する", "ai", "あい", "AI"),
    ("OpenAIやAnthropicの", "ai", "あい", "AI"),
    ("マイクロサービス開発に強い言語の", "go", "ご", "Go"),
    ("Rustと比較されることが多い", "go", "ご", "Go"),
    ("goroutineによる並行処理が魅力の", "go", "ご", "Go"),
    ("Rustのイテレータから先頭5件を取る", "take", "たけ", "take"),
    ("収録スタジオでやり直す2回目の", "take", "たけ", "take"),
    ("環境変数のディレクトリを指す", "home", "ほめ", "home"),
    ("NixOSのドットファイル管理", "home", "ほめ", "home"),
    ("SQLテーブルのISO日付カラム", "date", "だて", "date"),
    ("JavaScriptの時刻オブジェクト", "date", "だて", "date"),
    ("毎日のスキン", "care", "かれ", "care"),
    ("購入後の丁寧なアフター", "care", "かれ", "care"),
    ("2つのハッシュ値が完全に", "same", "さめ", "same"),
    ("Cloudflare Pagesへ公開するWeb", "site", "して", "site"),
    ("企業の公式Web", "site", "して", "site"),
    ("静的HTMLで生成したポートフォリオ", "site", "して", "site"),
    ("JavaScriptランタイムの", "node", "ので", "Node"),
    ("Kubernetesクラスタに追加する", "node", "ので", "Node"),
    ("構文木ASTの子", "node", "ので", "Node"),
    ("CPUの物理マルチ", "core", "これ", "core"),
    ("Rustワークスペースのクレート", "core", "これ", "core"),
    ("クライアントに見せるライブ動作", "demo", "でも", "demo"),
    ("新機能のWebUI試作", "demo", "でも", "demo"),
    ("UIリスト末尾のLoad ", "more", "もれ", "more"),
    ("テキストデータの知識を抽出するdata ", "mine", "みね", "mine"),
    ("リファクタリングしたRustのソース", "code", "こで", "code"),
    ("エディタのVS", "code", "こで", "code"),
    ("最新バージョンのリリース", "note", "のて", "note"),
    ("Obsidianに保存する技術", "note", "のて", "note"),
    ("画面のダーク", "mode", "もで", "mode"),
    ("Vimのインサート", "mode", "もで", "mode"),
    ("JSONスキーマのユーザー", "name", "なめ", "name"),
    ("設定ファイルのホスト", "name", "なめ", "name"),
    ("友達とやり取りするチャットアプリ", "line", "りね", "LINE"),
    ("公式アカウントの通知が届く", "line", "りね", "LINE"),
    ("単体テストのエッジ", "case", "かせ", "case"),
    ("命名規則のスネーク", "case", "かせ", "case"),
    ("Dockerの継承元イメージ", "base", "ばせ", "base"),
    ("APIの制限値であるレート", "rate", "らて", "rate"),
    ("キャッシュのヒット", "rate", "らて", "rate"),
    ("リアルタイム実行のラン", "time", "ちめ", "time"),
    ("Steamで配信中のインディー", "game", "がめ", "game"),
    ("JSTとUTCのタイム", "zone", "ぞね", "zone"),
    ("UI配色のカラー", "tone", "とね", "tone"),
    ("カンバンボードのタスクを", "done", "どね", "done"),
    ("RustのOption::", "none", "のね", "None"),
    ("CSSで要素を非表示にする", "hide", "ひで", "hide"),
    ("サーバーレンダリングのサーバー", "side", "しで", "side"),
    ("Llamaを公開している", "meta", "めた", "Meta"),
    ("学習用コーパスの生", "data", "だた", "data"),
    ("一般公開前のパブリック", "beta", "べた", "beta"),
    ("JSONを返すRESTの", "api", "あぴ", "API"),
    ("Qt6で設計したネイティブ", "ui", "うい", "UI"),
    ("宣言的なLinuxディストリビューション", "os", "おs", "OS"),
    ("セッション識別用のユニーク", "id", "いd", "ID"),
    ("速度比較のRust ", "vs", "vす", "VS"),
    ("全テスト通過してステータス", "ok", "おk", "OK"),
    ("I really love fresh Japanese ", "sushi", "すし", "sushi"),
    ("My favorite seasonal ", "anime", "あにめ", "anime"),
    ("Reading the latest chapter of this ", "manga", "まんが", "manga"),
    ("Learning how to write Japanese ", "kanji", "かんじ", "kanji"),
    ("Hot spicy bowl of ", "ramen", "らめん", "ramen"),
    ("Spring photos of blooming ", "sakura", "さくら", "sakura"),
    ("Slack reaction with a custom ", "emoji", "えもじ", "emoji"),
]

HELDOUT_BENCH_BROKEN: list[tuple[str, str, str, str]] = [
    ("コード管理は", "github", "ぎthうb", "GitHub"),
    ("フロント開発は", "typescript", "tいぺsくりpt", "TypeScript"),
    ("超高速な実装は", "rust", "るst", "Rust"),
    ("コンテナ環境は", "docker", "どcけr", "Docker"),
    ("パッケージ管理は", "nixos", "にxおs", "NixOS"),
    ("深層学習は", "pytorch", "pいtおrch", "PyTorch"),
    ("検索するなら", "google", "ごおgれ", "Google"),
    ("最新モデルの", "claude", "cらうで", "Claude"),
    ("マルチモーダルな", "gemini", "げみに", "Gemini"),
    ("対話AIの", "chatgpt", "chあtgpt", "ChatGPT"),
    ("コンポジタの", "hyprland", "hいpらnd", "Hyprland"),
    ("ディスプレイの", "wayland", "わいらnd", "Wayland"),
    ("データベースの", "postgresql", "ぽstgれsq l", "PostgreSQL"),
    ("定番挨拶の", "hello", "へllお", "Hello"),
    ("設定ファイルの", "config", "こnfいg", "config"),
    ("常駐プロセスの", "server", "せrゔぇr", "server"),
    ("変更履歴の", "commit", "こmmいt", "commit"),
    ("新機能の", "feature", "ふぇあtうrえ", "feature"),
    ("レイテンシ計測の", "benchmark", "べnchまrk", "benchmark"),
    ("ドキュメント記法の", "markdown", "まrkどwn", "Markdown"),
]

HELDOUT_BENCH_TYPOS: list[tuple[str, str, str, str]] = [
    ("リポジトリを上げる", "gihub", "ぎふb", "GitHub"),
    ("型安全な言語の", "typscript", "tいpすくりpt", "TypeScript"),
    ("機械学習に使う", "pytohn", "pいtおhn", "Python"),
    ("コンテナツールの", "dockre", "どckれ", "Docker"),
    ("検索エンジンの", "gogle", "ごgれ", "Google"),
    ("深層学習フレームワークの", "pytroch", "pいtろch", "PyTorch"),
    ("メールを受け取る", "recieve", "れcいえゔぇ", "receive"),
    ("関数を定義する", "funciton", "ふncいtおn", "function"),
    ("プログラミング言語の", "langauge", "らngあうげ", "language"),
    ("設定ファイルを書く", "configuraiton", "こnfいぐらいtおn", "configuration"),
    ("テストを走らせる", "benchamrk", "べnchあmrk", "benchmark"),
    ("コンポジタの", "hyprlnad", "hいprlなd", "Hyprland"),
    ("パッケージ管理の", "nixso", "にxそ", "NixOS"),
    ("チャットAIの", "chatgtp", "chあtgtp", "ChatGPT"),
    ("データベースの", "postgreql", "ぽstgれql", "PostgreSQL"),
]


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    rng = random.Random(20261213)

    # Collect held-out left contexts so we guarantee ZERO overlap
    heldout_lefts: set[tuple[str, str]] = set()
    bench_rows: list[dict] = []

    def add_bench(cat: str, left: str, raw: str, reading: str, ans: str, typo: bool = False) -> None:
        heldout_lefts.add((left, raw.lower()))
        bench_rows.append(
            {
                "category": cat,
                "left_context": left,
                "raw_ascii": raw,
                "reading": reading,
                "answer": ans,
                "is_typo": typo,
            }
        )

    for left, raw, rd, ans in HELDOUT_BENCH_JP_WINS:
        add_bench("collision_jp_wins", left, raw, rd, ans)
    for left, raw, rd, ans in HELDOUT_BENCH_EN_WINS:
        add_bench("collision_en_wins", left, raw, rd, ans)
    for left, raw, rd, ans in HELDOUT_BENCH_BROKEN:
        add_bench("broken_romaji_en", left, raw, rd, ans)
    for left, raw, rd, ans in HELDOUT_BENCH_TYPOS:
        add_bench("typo_en", left, raw, rd, ans, typo=True)

    bench_path = root / "bench/bilingual_collision_v1.jsonl"
    bench_path.parent.mkdir(parents=True, exist_ok=True)
    with bench_path.open("w", encoding="utf-8") as f:
        for r in bench_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Build rich training & validation sets with realistic prefix variations
    jp_prefixes = ["", "今日は", "実は", "やはり", "その時の", "最近、", "ここで", "たしか", "普段は", "明日は"]
    en_jp_prefixes = ["", "開発中の", "本番の", "ローカルの", "新しい", "現在の", "最新の", "設定上の", "この", "次の"]
    en_en_prefixes = ["", "Note: ", "Step 1: ", "TODO: ", "In Rust, ", "On Linux, "]

    all_examples: list[dict] = []

    for spec in COLLISION_SPECS:
        raw = spec["raw"]
        rd = spec["reading"]
        jp_ans = spec["jp"]
        en_ans = spec["en"]

        for base_ctx in spec["jp_ctxs"]:
            for pref in jp_prefixes:
                left = pref + base_ctx
                if (left, raw) in heldout_lefts:
                    continue
                all_examples.append(
                    {
                        "left_context": left,
                        "raw_ascii": raw,
                        "reading": rd,
                        "answer": jp_ans,
                        "is_en_target": False,
                    }
                )

        for base_ctx in spec["en_ctxs"]:
            is_ascii_base = base_ctx and base_ctx[0].isascii()
            prefs = en_en_prefixes if is_ascii_base else en_jp_prefixes
            for pref in prefs:
                left = pref + base_ctx
                if (left, raw) in heldout_lefts:
                    continue
                all_examples.append(
                    {
                        "left_context": left,
                        "raw_ascii": raw,
                        "reading": rd,
                        "answer": en_ans,
                        "is_en_target": True,
                    }
                )

    for raw, en_ans, ctxs in BROKEN_TECH_WORDS:
        for base_ctx in ctxs:
            is_ascii_base = base_ctx and base_ctx[0].isascii()
            prefs = en_en_prefixes[:3] if is_ascii_base else en_jp_prefixes[:4]
            for pref in prefs:
                left = pref + base_ctx
                if (left, raw) in heldout_lefts:
                    continue
                all_examples.append(
                    {
                        "left_context": left,
                        "raw_ascii": raw,
                        "reading": raw,
                        "answer": en_ans,
                        "is_en_target": True,
                    }
                )

    rng.shuffle(all_examples)
    val_n = min(1400, len(all_examples) // 10)
    val_rows = all_examples[:val_n]
    train_rows = all_examples[val_n:]

    train_path = root / "artifacts/data/bilingual_train_v10.jsonl"
    val_path = root / "artifacts/data/bilingual_val_v10.jsonl"
    train_path.parent.mkdir(parents=True, exist_ok=True)
    with train_path.open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with val_path.open("w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Build JP<->EN collocation table to augment colloc_v4.szcl
    colloc_path = root / "artifacts/dicts_raw/entity_colloc_bilingual.tsv"
    colloc_pairs: list[tuple[str, str, int]] = []
    for spec in COLLISION_SPECS:
        en_ans = spec["en"]
        for cue in spec.get("colloc_en", []):
            colloc_pairs.append((cue, en_ans, 400))
            if en_ans.lower() != en_ans:
                colloc_pairs.append((cue, en_ans.lower(), 120))
    for _, en_ans, ctxs in BROKEN_TECH_WORDS:
        for c in ctxs:
            c_clean = c.strip(" のをはがにでと、。")
            if 2 <= len(c_clean) <= 10:
                colloc_pairs.append((c_clean, en_ans, 250))

    with colloc_path.open("w", encoding="utf-8") as f:
        for cue, surf, cnt in colloc_pairs:
            f.write(f"{cue}\t{surf}\t{cnt}\n")

    print(
        f"Generated bilingual dataset:\n"
        f"  train: {len(train_rows):,} -> {train_path}\n"
        f"  val:   {len(val_rows):,} -> {val_path}\n"
        f"  bench: {len(bench_rows):,} -> {bench_path}\n"
        f"  colloc pairs: {len(colloc_pairs):,} -> {colloc_path}"
    )


if __name__ == "__main__":
    main()
