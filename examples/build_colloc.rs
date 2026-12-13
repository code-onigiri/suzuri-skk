//! 450万文の日本語コーパスから長距離スキップ共起 PMI テーブル (`SZCL0001`) を構築する。
//!
//! - AJIMEE-Bench v2 の全文を除外（厳密リーク防止）。
//! - 文内の `(左内容語, 右内容語)` ペアを高速集計し、平滑化 PMI の上位ペアを `SZCL0001` へ保存。

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::time::Instant;

use suzuri_skk::colloc::{CollocTable, push_content_hashes};
use suzuri_skk::freq::hash_bigram;

fn load_ajimee_ban(dir: &PathBuf) -> HashSet<String> {
    let mut ban = HashSet::new();
    for fname in ["dev.json", "legacy_v1.json", "test.json"] {
        let p = dir.join(fname);
        if let Ok(text) = std::fs::read_to_string(&p) {
            // 簡易抽出: "original_text": "..." の中身を登録
            let mut rest = text.as_str();
            while let Some(pos) = rest.find("\"original_text\"") {
                rest = &rest[pos + 15..];
                if let Some(q1) = rest.find('"') {
                    let s = &rest[q1 + 1..];
                    if let Some(q2) = s.find('"') {
                        let cand = &s[..q2];
                        if cand.chars().count() >= 10 {
                            ban.insert(cand.to_string());
                        }
                        rest = &s[q2 + 1..];
                    }
                }
            }
        }
    }
    ban
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut sents_path = PathBuf::from("../suzuri-nn/artifacts/data_v7/v7_ngram_sents.txt");
    let mut k2k_path = PathBuf::from("../suzuri-nn/artifacts/data_v7/v7_k2k_annotated.jsonl");
    let mut ajimee_dir = PathBuf::from("../suzuri-bench/ajimee_v2/JWTD_v2/v2");
    let mut out_path = PathBuf::from("artifacts/colloc_v2.szcl");
    let mut max_sents: usize = 4_500_000;
    let mut min_count: u32 = 3;
    let mut max_pairs: usize = 5_000_000;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--sents" => { i += 1; if let Some(v) = args.get(i) { sents_path = PathBuf::from(v); } }
            "--k2k" => { i += 1; if let Some(v) = args.get(i) { k2k_path = PathBuf::from(v); } }
            "--ajimee-dir" => { i += 1; if let Some(v) = args.get(i) { ajimee_dir = PathBuf::from(v); } }
            "--out" => { i += 1; if let Some(v) = args.get(i) { out_path = PathBuf::from(v); } }
            "--max-sents" => { i += 1; if let Some(v) = args.get(i).and_then(|s| s.parse().ok()) { max_sents = v; } }
            "--min-count" => { i += 1; if let Some(v) = args.get(i).and_then(|s| s.parse().ok()) { min_count = v; } }
            "--max-pairs" => { i += 1; if let Some(v) = args.get(i).and_then(|s| s.parse().ok()) { max_pairs = v; } }
            _ => {}
        }
        i += 1;
    }

    let t0 = Instant::now();
    let ban = load_ajimee_ban(&ajimee_dir);
    println!("Loaded {} AJIMEE ban strings", ban.len());

    // Pass 1: 内容語 Unigram 頻度を集計し、上位 120,000 語に絞る（メモリを 2GB 以内に抑えるため）
    let mut uni_counts: HashMap<u64, u32> = HashMap::with_capacity(500_000);
    let mut sent_count = 0usize;
    let mut cues: Vec<u64> = Vec::with_capacity(32);

    {
        let f = File::open(&sents_path).expect("open sents");
        for line in BufReader::new(f).lines().map_while(Result::ok) {
            if sent_count >= max_sents {
                break;
            }
            let s = line.trim();
            if s.len() < 12 || s.len() > 450 || ban.contains(s) {
                continue;
            }
            cues.clear();
            push_content_hashes(s, &mut cues, 24);
            if cues.len() < 2 {
                continue;
            }
            for &h in &cues {
                *uni_counts.entry(h).or_insert(0) += 1;
            }
            sent_count += 1;
        }
    }
    println!(
        "Pass 1 done: {} sents, {} unique content cues ({:.1}s)",
        sent_count,
        uni_counts.len(),
        t0.elapsed().as_secs_f64()
    );

    // 出現回数 >= 10 の上位 120,000 語へ 0..N の連番 ID を付与（u64 に (l_id << 32 | r_id) をパックして厳密 PPMI を算出）
    let mut uni_vec: Vec<(u64, u32)> = uni_counts
        .into_iter()
        .filter(|&(_, c)| c >= 10)
        .collect();
    uni_vec.sort_by(|a, b| b.1.cmp(&a.1));
    uni_vec.truncate(120_000);
    let mut id_of: HashMap<u64, u32> = HashMap::with_capacity(uni_vec.len());
    let mut hash_of: Vec<u64> = Vec::with_capacity(uni_vec.len());
    let mut count_of: Vec<u32> = Vec::with_capacity(uni_vec.len());
    for (idx, (h, c)) in uni_vec.into_iter().enumerate() {
        id_of.insert(h, idx as u32);
        hash_of.push(h);
        count_of.push(c);
    }
    let total_tokens: f64 = count_of.iter().map(|&c| c as f64).sum();
    println!(
        "Kept {} frequent content cues (total occ={:.0})",
        id_of.len(),
        total_tokens
    );

    // Pass 2: 順序付きスキップ共起 (left_id -> right_id, 最大距離 10 キュー以内) を集計
    let mut pair_counts: HashMap<u64, u32> = HashMap::with_capacity(8_000_000);
    let mut total_pairs: f64 = 0.0;
    let mut processed = 0usize;
    let mut active_ids: Vec<u32> = Vec::with_capacity(24);
    {
        let f = File::open(&sents_path).expect("open sents");
        for line in BufReader::new(f).lines().map_while(Result::ok) {
            if processed >= max_sents {
                break;
            }
            let s = line.trim();
            if s.len() < 12 || s.len() > 450 || ban.contains(s) {
                continue;
            }
            cues.clear();
            push_content_hashes(s, &mut cues, 24);
            if cues.len() < 2 {
                continue;
            }
            active_ids.clear();
            for &h in &cues {
                if let Some(&id) = id_of.get(&h) {
                    active_ids.push(id);
                }
            }
            let m = active_ids.len();
            for a in 0..m {
                let lid = active_ids[a];
                let end = (a + 10).min(m);
                for b in (a + 1)..end {
                    let rid = active_ids[b];
                    if lid == rid {
                        continue;
                    }
                    let pk = ((lid as u64) << 32) | (rid as u64);
                    *pair_counts.entry(pk).or_insert(0) += 1;
                    total_pairs += 1.0;
                }
            }
            processed += 1;
            if pair_counts.len() > 28_000_000 {
                pair_counts.retain(|_, &mut c| c >= 2);
                println!(
                    "  pruned at {} sents -> {} pairs ({:.1}s)",
                    processed,
                    pair_counts.len(),
                    t0.elapsed().as_secs_f64()
                );
            }
        }
    }
    // Pass 2b: k2k の前文 -> 現在文 クロス共起も集計（文書トピック文脈を強化）
    if k2k_path.exists() {
        let mut prev_cues: Vec<u64> = Vec::with_capacity(24);
        let mut prev_ids: Vec<u32> = Vec::with_capacity(24);
        let mut k2k_cnt = 0usize;
        if let Ok(f) = File::open(&k2k_path) {
            for line in BufReader::new(f).lines().map_while(Result::ok) {
                if !line.contains("\"split\": \"train\"") && !line.contains("\"split\":\"train\"") {
                    continue;
                }
                let Some(left) = extract_json_field(&line, "left") else { continue; };
                let Some(surf) = extract_json_field(&line, "surface") else { continue; };
                if ban.contains(&surf) {
                    continue;
                }
                cues.clear();
                push_content_hashes(&surf, &mut cues, 24);
                active_ids.clear();
                for &h in &cues {
                    if let Some(&id) = id_of.get(&h) {
                        active_ids.push(id);
                    }
                }
                // 文内共起
                let m = active_ids.len();
                for a in 0..m {
                    let lid = active_ids[a];
                    for b in (a + 1)..(a + 10).min(m) {
                        let rid = active_ids[b];
                        if lid != rid {
                            let pk = ((lid as u64) << 32) | (rid as u64);
                            *pair_counts.entry(pk).or_insert(0) += 1;
                            total_pairs += 1.0;
                        }
                    }
                }
                // 前文 -> 現在文 クロス共起（最大 8x8）
                if !left.is_empty() {
                    prev_cues.clear();
                    push_content_hashes(&left, &mut prev_cues, 12);
                    prev_ids.clear();
                    for &h in &prev_cues {
                        if let Some(&id) = id_of.get(&h) {
                            prev_ids.push(id);
                        }
                    }
                    for &lid in prev_ids.iter().take(8) {
                        for &rid in active_ids.iter().take(8) {
                            if lid != rid {
                                let pk = ((lid as u64) << 32) | (rid as u64);
                                *pair_counts.entry(pk).or_insert(0) += 1;
                                total_pairs += 1.0;
                            }
                        }
                    }
                }
                k2k_cnt += 1;
                if pair_counts.len() > 32_000_000 {
                    pair_counts.retain(|_, &mut c| c >= 2);
                }
            }
        }
        println!("Pass 2b (k2k cross-sentence) done: {} rows ({:.1}s)", k2k_cnt, t0.elapsed().as_secs_f64());
    }
    println!(
        "Pass 2 done: {} raw pairs (total_pair_occ={:.0}, {:.1}s)",
        pair_counts.len(),
        total_pairs,
        t0.elapsed().as_secs_f64()
    );

    // 厳密平滑化 PPMI: ln((c_lr * total_pairs) / ((c_l * avg_window) * (c_r * avg_window))) の代わりに
    // (c_l / total_tokens) * (c_r / total_tokens) を期待確率として exact PPMI を計算し、
    // 低頻度ノイズを抑えるため頻度ダンピング `min(1, ln(1+c_lr)/ln(15))` を掛ける。
    let mut scored: Vec<(u64, f32)> = Vec::with_capacity(max_pairs.min(pair_counts.len()));
    let log_denom_scale = (total_tokens * total_tokens / total_pairs.max(1.0)).ln();
    for (pk, cnt) in pair_counts {
        if cnt < min_count {
            continue;
        }
        let lid = (pk >> 32) as usize;
        let rid = (pk & 0xFFFF_FFFF) as usize;
        let cl = count_of[lid] as f64 + 25.0;
        let cr = count_of[rid] as f64 + 25.0;
        let pmi = (cnt as f64).ln() + log_denom_scale - cl.ln() - cr.ln();
        if pmi <= 0.4 {
            continue;
        }
        let conf = ((1.0 + cnt as f64).ln() / 15.0f64.ln()).min(1.0);
        let score = (pmi * conf) as f32;
        let out_key = hash_bigram(hash_of[lid], hash_of[rid]);
        scored.push((out_key, score));
    }
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    scored.truncate(max_pairs);
    let max_val = scored.first().map(|x| x.1).unwrap_or(8.0).max(1.0);
    println!(
        "Selected top {} PPMI collocation pairs (max={:.2}, min={:.2})",
        scored.len(),
        max_val,
        scored.last().map(|x| x.1).unwrap_or(0.0)
    );

    let table = CollocTable::from_pairs(&scored, max_val);
    table.save_to_file(&out_path).expect("save colloc");
    let sz_mb = std::fs::metadata(&out_path).unwrap().len() as f64 / (1024.0 * 1024.0);
    println!(
        "Saved {} ({} entries, {:.1} MB disk, {:.1} MB RAM) in {:.1}s",
        out_path.display(),
        table.len(),
        sz_mb,
        table.memory_bytes() as f64 / (1024.0 * 1024.0),
        t0.elapsed().as_secs_f64()
    );
}

fn extract_json_field(line: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let pos = line.find(&pat)?;
    let rest = &line[pos + pat.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    if !after.starts_with('"') {
        return None;
    }
    let bytes = after.as_bytes();
    let mut out = String::new();
    let mut i = 1usize;
    while i < bytes.len() {
        let ch = after[i..].chars().next()?;
        if ch == '"' {
            return Some(out);
        }
        if ch == '\\' {
            i += 1;
            let esc = after[i..].chars().next()?;
            match esc {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                'n' => out.push('\n'),
                't' => out.push('\t'),
                other => out.push(other),
            }
            i += esc.len_utf8();
        } else {
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    None
}
