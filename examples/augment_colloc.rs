//! 既存の `colloc_v2.szcl`（コーパス 500万共起ペア）に、
//! Wikipedia / Wikidata / 厳選辞書由来の「作品・ジャンル・技術文脈 ↔ 固有名詞」共起ペアを
//! 高速マージして `colloc_v3.szcl` を生成する。
//!
//! 実行時間: 約 2 秒 / 推論レイテンシ増加ゼロ（O(1) ハッシュ検索）。

use std::collections::HashMap;
use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::time::Instant;

use suzuri_skk::colloc::{CollocTable, push_content_hashes};
use suzuri_skk::freq::{hash_bigram, hash_surface};

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut base_path = PathBuf::from("artifacts/colloc_v2.szcl");
    let mut out_path = PathBuf::from("artifacts/colloc_v3.szcl");
    let mut tsv_paths: Vec<PathBuf> = Vec::new();
    let mut skk_paths: Vec<PathBuf> = Vec::new();
    let mut entity_pmi: f32 = 8.2; // scale=9.0 に対して ~0.91 の明瞭な文脈共起スコア

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--base" => { i += 1; if let Some(v) = args.get(i) { base_path = PathBuf::from(v); } }
            "--out" => { i += 1; if let Some(v) = args.get(i) { out_path = PathBuf::from(v); } }
            "--entity-tsv" => { i += 1; if let Some(v) = args.get(i) { tsv_paths.push(PathBuf::from(v)); } }
            "--skk-ann" => { i += 1; if let Some(v) = args.get(i) { skk_paths.push(PathBuf::from(v)); } }
            "--entity-pmi" => { i += 1; if let Some(v) = args.get(i).and_then(|s| s.parse().ok()) { entity_pmi = v; } }
            _ => {}
        }
        i += 1;
    }

    let t0 = Instant::now();
    let base = CollocTable::load_from_file(&base_path).expect("load base colloc");
    let scale = base.max_pmi_scale();
    println!("Loaded base colloc '{}' ({} pairs, scale={:.2}) in {:.2}s", base_path.display(), base.len(), scale, t0.elapsed().as_secs_f64());

    let mut merged: HashMap<u64, f32> = HashMap::with_capacity(base.len() + 600_000);
    for (k, v) in base.iter_raw_entries() {
        merged.insert(k, (v as f32 / 255.0) * scale);
    }

    let mut add_pair = |cue_str: &str, entity_str: &str, pmi: f32| {
        let entity = entity_str.trim();
        if entity.is_empty() {
            return;
        }
        let eh = hash_surface(entity);
        let mut cue_hashes = Vec::with_capacity(8);
        push_content_hashes(cue_str, &mut cue_hashes, 8);
        let direct = hash_surface(cue_str.trim());
        if !cue_str.trim().is_empty() && !cue_hashes.contains(&direct) {
            cue_hashes.push(direct);
        }
        for ch in cue_hashes {
            if ch == eh {
                continue;
            }
            let pk = hash_bigram(ch, eh);
            let e = merged.entry(pk).or_insert(0.0);
            if pmi > *e {
                *e = pmi;
            }
        }
    };

    // 1. TSV ファイル (`cue \t entity [\t count]`) からの注入
    let mut tsv_added = 0usize;
    for tp in &tsv_paths {
        if !tp.exists() {
            continue;
        }
        let f = File::open(tp).expect("open entity tsv");
        for line in BufReader::new(f).lines().map_while(Result::ok) {
            let mut parts = line.split('\t');
            let Some(cue) = parts.next() else { continue };
            let Some(ent) = parts.next() else { continue };
            let cnt: u32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(1);
            let pmi = (entity_pmi * (0.85 + 0.15 * (cnt.min(10) as f32 / 10.0))).min(scale);
            add_pair(cue, ent, pmi);
            tsv_added += 1;
        }
        println!("  Ingested {} pairs from {}", tsv_added, tp.display());
    }

    // 2. SKK 厳選辞書のアノテーション (`表記;[タグ] 作品/ジャンル名`) からの自動共起抽出
    let mut ann_added = 0usize;
    for sp in &skk_paths {
        if !sp.exists() {
            continue;
        }
        let f = File::open(sp).expect("open skk dict");
        for line in BufReader::new(f).lines().map_while(Result::ok) {
            let s = line.trim();
            if s.is_empty() || s.starts_with(";;") {
                continue;
            }
            let Some((_, body)) = s.split_once(' ') else { continue };
            for raw in body.trim().trim_matches('/').split('/') {
                let Some((surf, ann)) = raw.split_once(';') else { continue };
                let surf = surf.trim();
                let ann = ann.trim();
                if surf.is_empty() || ann.is_empty() {
                    continue;
                }
                // `[タグ] 作品名` の両方（タグ自体＆作品名）を文脈キューとして登録
                if let Some(rest) = ann.strip_prefix('[')
                    && let Some((tag, after)) = rest.split_once(']')
                {
                    let work = after.trim();
                    if !work.is_empty() {
                        add_pair(work, surf, entity_pmi);
                        ann_added += 1;
                    }
                    // 特徴的なジャンルタグのみ登録（汎用すぎる「現代」「キャラ」単体は過剰発火防止のため除外）
                    if matches!(
                        tag,
                        "ボカロ" | "ボカロP" | "ボカロ曲" | "音楽的同位体" | "VOICEVOX" | "VOICEROID"
                            | "CeVIO" | "SynthV" | "UTAU" | "VTuber" | "AI" | "IT"
                            | "ゲーム用語" | "ボカロ・VOICEROID" | "UTAU・SynthV" | "UTAU・VOICEVOX"
                    ) {
                        add_pair(tag, surf, entity_pmi * 0.92);
                        ann_added += 1;
                    }
                }
            }
        }
    }

    // 3. 高頻度曖昧ケース向けの代表ジャンル・作品共起（少数・汎用ドメイン）
    let curated_cues: &[(&str, &str)] = &[
        ("Google", "Gemini"), ("最新モデル", "Gemini"), ("AI", "Gemini"),
        ("Anthropic", "Claude"), ("コード", "Claude"), ("コードレビュー", "Claude"), ("AI", "Claude"),
        ("OpenAI", "ChatGPT"), ("プロンプト", "ChatGPT"),
        ("チェンソーマン", "デンジ"), ("デビルハンター", "デンジ"),
        ("薬屋", "猫猫"), ("薬屋のひとりごと", "猫猫"), ("後宮", "猫猫"), ("後宮", "壬氏"), ("宦官", "壬氏"),
        ("音楽的同位体", "可不"), ("CeVIO", "可不"), ("ボカロ", "可不"), ("花譜", "可不"),
        ("音楽的同位体", "星界"), ("音楽的同位体", "裏命"), ("音楽的同位体", "狐子"), ("音楽的同位体", "羽累"),
        ("DEATH", "月"), ("デスノート", "月"), ("夜神", "月"),
        ("東方", "橙"), ("東方", "妹紅"), ("東方", "霊夢"), ("東方", "魔理沙"),
        ("原神", "胡桃"), ("原神", "鍾離"), ("原神", "魈"), ("原神", "万葉"),
        ("スターレイル", "ホタル"), ("スターレイル", "黄泉"), ("崩壊", "ホタル"), ("崩壊", "黄泉"),
        ("呪術廻戦", "茈"), ("呪術廻戦", "赫"), ("呪術廻戦", "蒼"), ("虚式", "茈"), ("術式反転", "赫"), ("術式順転", "蒼"),
        ("呪術", "五条悟"), ("特級", "乙骨憂太"), ("呪術", "羂索"),
        ("鬼滅", "炭治郎"), ("鬼滅", "禰豆子"), ("鬼滅", "カナヲ"),
        ("漫画", "ダンダダン"), ("アニメ", "ダンダダン"), ("話題", "ダンダダン"),
        ("バンドリ", "MyGO!!!!!"), ("バンドリ", "Ave Mujica"),
        ("学マス", "花海咲季"), ("学マス", "月村手毬"), ("学マス", "藤田ことね"),
        ("ブルアカ", "シロコ"), ("ブルアカ", "ヒナ"), ("ブルアカ", "アリス"), ("ブルアカ", "ホシノ"), ("ブルアカ", "アル"),
        ("ホロライブ", "星街すいせい"), ("ホロライブ", "兎田ぺこら"), ("ホロライブ", "沙花叉クロヱ"),
        ("にじさんじ", "葛葉"), ("にじさんじ", "戌亥とこ"), ("にじさんじ", "社築"),
        ("プロセカ", "宵崎奏"), ("プロセカ", "朝比奈まふゆ"), ("プロセカ", "暁山瑞希"),
    ];
    for &(cue, ent) in curated_cues {
        add_pair(cue, ent, scale * 0.96);
    }

    println!(
        "Total merged colloc pairs: {} (ann_added={}) in {:.2}s",
        merged.len(),
        ann_added,
        t0.elapsed().as_secs_f64()
    );

    let pairs: Vec<(u64, f32)> = merged.into_iter().collect();
    let table = CollocTable::from_pairs(&pairs, scale);
    table.save_to_file(&out_path).expect("save colloc_v3");
    let sz_mb = std::fs::metadata(&out_path).unwrap().len() as f64 / (1024.0 * 1024.0);
    println!("Saved {} ({:.2} MB, {} pairs) in {:.2}s", out_path.display(), sz_mb, table.len(), t0.elapsed().as_secs_f64());
}
