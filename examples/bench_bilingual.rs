//! Evaluate unified bilingual Japanese-English conversion on `bench/bilingual_collision_v1.jsonl`
//! (JP-wins collision + EN-wins collision + broken-romaji + 1-edit typo correction) + p50/p99 latency!

use std::collections::BTreeMap;
use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::time::Instant;

use suzuri_skk::colloc::CollocTable;
use suzuri_skk::dict::SkkDict;
use suzuri_skk::engine::{ConvertRequest, EngineConfig, SuzuriSkkEngine};
use suzuri_skk::english::EnglishLexicon;
use suzuri_skk::freq::FreqTable;
use suzuri_skk::model::NeuralReranker;
use suzuri_skk::sem::SemTable;

fn extract_json_str(line: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\":");
    let pos = line.find(&pat)?;
    let rest = line[pos + pat.len()..].trim_start();
    let bytes = rest.as_bytes();
    if bytes.first().copied() != Some(b'"') {
        return None;
    }
    let mut out = String::new();
    let mut i = 1usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            return Some(out);
        }
        if b == b'\\' && i + 1 < bytes.len() {
            i += 1;
            match bytes[i] {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'n' => out.push('\n'),
                b't' => out.push('\t'),
                b'u' if i + 4 < bytes.len() => {
                    if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 5]) {
                        if let Ok(cp) = u32::from_str_radix(hex, 16) {
                            if let Some(ch) = char::from_u32(cp) {
                                out.push(ch);
                            }
                        }
                    }
                    i += 4;
                }
                other => out.push(other as char),
            }
            i += 1;
        } else {
            let s = &rest[i..];
            let ch = s.chars().next()?;
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    None
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut dict_path = PathBuf::from("dicts/merged_v8_modern.szdk");
    let mut freq_path = PathBuf::from("../suzuri-nn/artifacts/skk_dicts/ngram_v7.szng");
    let mut colloc_path = PathBuf::from("artifacts/colloc_v4.szcl");
    let mut sem_path = PathBuf::from("artifacts/sem_ruri_v1.szsm");
    let mut english_path = PathBuf::from("dicts/english_v1.tsv");
    let mut model_path = PathBuf::from("artifacts/skk_reranker_v10.szsk");
    let mut bench_path = PathBuf::from("bench/bilingual_collision_v1.jsonl");
    let mut show_errors = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--dict" => { i += 1; if let Some(v) = args.get(i) { dict_path = PathBuf::from(v); } }
            "--freq" => { i += 1; if let Some(v) = args.get(i) { freq_path = PathBuf::from(v); } }
            "--colloc" => { i += 1; if let Some(v) = args.get(i) { colloc_path = PathBuf::from(v); } }
            "--sem" => { i += 1; if let Some(v) = args.get(i) { sem_path = PathBuf::from(v); } }
            "--english" => { i += 1; if let Some(v) = args.get(i) { english_path = PathBuf::from(v); } }
            "--model" => { i += 1; if let Some(v) = args.get(i) { model_path = PathBuf::from(v); } }
            "--bench" => { i += 1; if let Some(v) = args.get(i) { bench_path = PathBuf::from(v); } }
            "--show-errors" => { show_errors = true; }
            _ => {}
        }
        i += 1;
    }

    let mut dict = SkkDict::load_auto(&dict_path).expect("load dict");
    if freq_path.exists() {
        dict.freq = FreqTable::load_szng(&freq_path).expect("load freq");
    }
    if colloc_path.exists() {
        dict.colloc = CollocTable::load_from_file(&colloc_path).expect("load colloc");
    }
    if sem_path.exists() {
        dict.sem = SemTable::load_szsm(&sem_path).expect("load sem");
    }
    dict.english = EnglishLexicon::load_tsv(&english_path).expect("load english");
    let model = NeuralReranker::load(&model_path).expect("load model");
    let engine = SuzuriSkkEngine::new(dict, Some(model), EngineConfig::default());

    let mut cat_stats: BTreeMap<String, (usize, usize, usize)> = BTreeMap::new();
    let mut total = 0usize;
    let mut top1 = 0usize;
    let mut top3 = 0usize;
    let mut latencies_us: Vec<f64> = Vec::new();

    let f = File::open(&bench_path).expect("open bench");
    for line in BufReader::new(f).lines().map_while(Result::ok) {
        if line.trim().is_empty() {
            continue;
        }
        let cat = extract_json_str(&line, "category").unwrap_or_else(|| "other".into());
        let Some(left) = extract_json_str(&line, "left_context") else { continue };
        let Some(raw) = extract_json_str(&line, "raw_ascii") else { continue };
        let Some(reading) = extract_json_str(&line, "reading") else { continue };
        let Some(answer) = extract_json_str(&line, "answer") else { continue };

        let romaji_broken = reading.chars().any(|c| c.is_ascii_alphabetic());
        let started_upper = answer.chars().next().is_some_and(|c| c.is_ascii_uppercase());

        let t0 = Instant::now();
        let extra = engine.dict.english.generate_candidates(
            &raw,
            romaji_broken,
            false,
            started_upper,
            true,
            true,
        );
        let req = ConvertRequest {
            left_context: &left,
            global_context: &[],
            reading: if romaji_broken { "" } else { &reading },
            okuri: None,
            allow_implicit_okuri: Some(true),
        };
        let ranked = engine.convert_with_extra_candidates(&req, extra);
        latencies_us.push(t0.elapsed().as_secs_f64() * 1e6);

        let hit1 = ranked.first().is_some_and(|r| r.candidate.surface == answer);
        let hit3 = ranked.iter().take(3).any(|r| r.candidate.surface == answer);

        total += 1;
        if hit1 { top1 += 1; }
        if hit3 { top3 += 1; }
        let e = cat_stats.entry(cat.clone()).or_default();
        e.0 += 1;
        if hit1 { e.1 += 1; }
        if hit3 { e.2 += 1; }

        if show_errors && !hit1 {
            let preds: Vec<&str> = ranked.iter().take(4).map(|r| r.candidate.surface.as_str()).collect();
            println!("  MISS [{cat}] {left} + {raw} ({reading}) -> gold={answer} pred={preds:?}");
        }
    }

    latencies_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50 = latencies_us[latencies_us.len() / 2];
    let p99 = latencies_us[(latencies_us.len() as f64 * 0.99) as usize];

    println!("=== Bilingual Collision Benchmark ({}) ===", model_path.display());
    for (cat, (n, h1, h3)) in &cat_stats {
        println!(
            "  {cat:<20}: Top-1 = {:3}/{:3} ({:5.2}%) | Top-3 = {:3}/{:3} ({:5.2}%)",
            h1, n, 100.0 * (*h1 as f64) / (*n as f64),
            h3, n, 100.0 * (*h3 as f64) / (*n as f64),
        );
    }
    println!(
        "  OVERALL             : Top-1 = {:3}/{:3} ({:5.2}%) | Top-3 = {:3}/{:3} ({:5.2}%) | p50={p50:.1}us p99={p99:.1}us ({:.3}ms)",
        top1, total, 100.0 * (top1 as f64) / (total as f64),
        top3, total, 100.0 * (top3 as f64) / (total as f64),
        p99 / 1000.0,
    );
}
