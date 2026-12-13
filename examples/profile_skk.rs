//! ステージ別 μs プロファイラ（<= 200 μs 設計のための実測分解）。

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::time::Instant;

use suzuri_skk::colloc::{CollocScore, CollocTable};
use suzuri_skk::freq::LeftTailCache;
use suzuri_skk::history::HistorySignals;
use suzuri_skk::sem::SemScore;
use suzuri_skk::{NeuralReranker, SkkDict};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut model_path = PathBuf::from("artifacts/skk_reranker_v9.szsk");
    let mut sem_path = PathBuf::from("artifacts/sem_ruri_v1.szsm");
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--model" && i + 1 < args.len() {
            model_path = PathBuf::from(&args[i + 1]);
            i += 2;
        } else if args[i] == "--sem" && i + 1 < args.len() {
            sem_path = PathBuf::from(&args[i + 1]);
            i += 2;
        } else {
            i += 1;
        }
    }
    let mut dict = SkkDict::load_utf8(&PathBuf::from(
        "../suzuri-nn/artifacts/skk_dicts/merged_v7.utf8.skk",
    ))
    .unwrap();
    let _ = dict.load_extra_skk(&PathBuf::from("dicts/SKK-JISYO.suzuri-extra.utf8"));
    let _ = dict.load_freq_szng(&PathBuf::from("../suzuri-nn/artifacts/v7/ngram_v7.szng"));
    let _ = dict.load_colloc_szcl(&PathBuf::from("artifacts/colloc_v2.szcl"));
    if sem_path.exists() {
        let _ = dict.load_sem_szsm(&sem_path);
    }
    let model = NeuralReranker::load(&model_path).unwrap();

    let mut rows = Vec::new();
    for line in BufReader::new(File::open("bench/ajimee_skk/ajimee_skk_dev.jsonl").unwrap())
        .lines()
        .map_while(Result::ok)
    {
        let left = get_str(&line, "left").unwrap_or_default();
        let skk_r = get_str(&line, "skk_reading").unwrap_or_default();
        let ok = get_str(&line, "okuri");
        if !skk_r.is_empty() {
            rows.push((left, skk_r, ok));
        }
    }

    let mut t_gen = Vec::with_capacity(rows.len());
    let mut t_stat = Vec::with_capacity(rows.len());
    let mut t_colloc = Vec::with_capacity(rows.len());
    let mut t_sem = Vec::with_capacity(rows.len());
    let mut t_nn = Vec::with_capacity(rows.len());
    let mut t_tot = Vec::with_capacity(rows.len());
    let mut cand_lens = Vec::with_capacity(rows.len());

    // Warmup
    for (left, r, ok) in rows.iter().take(50) {
        let cands = dict.generate_candidates(r, ok.as_deref(), false, 48);
        let nn_k = cands.len().min(24);
        let tails = LeftTailCache::new(left);
        let stats: Vec<_> = cands
            .iter()
            .map(|c| dict.freq.candidate_stats_cached(&tails, &c.surface, &c.stem))
            .collect();
        let cues = CollocTable::extract_left_cues(left, &[]);
        let collocs: Vec<_> = cands
            .iter()
            .map(|c| dict.colloc.score_candidate(&cues, &c.surface, &c.stem))
            .collect();
        let sem_cache = dict.sem.prepare_query(&cues);
        let sems: Vec<SemScore> = cands
            .iter()
            .map(|c| dict.sem.score_candidate(&sem_cache, &c.surface, &c.stem))
            .collect();
        let h = vec![HistorySignals::default(); nn_k];
        let _ = model.score_candidates(
            left,
            &[],
            r,
            ok.as_deref(),
            &cands[..nn_k],
            &stats[..nn_k],
            &collocs[..nn_k],
            &sems[..nn_k],
            &h,
        );
    }

    for (left, r, ok) in &rows {
        let t0 = Instant::now();
        let cands = dict.generate_candidates(r, ok.as_deref(), false, 48);
        let nn_k = cands.len().min(24);
        let t1 = Instant::now();
        let tails = LeftTailCache::new(left);
        let stats: Vec<_> = cands
            .iter()
            .map(|c| dict.freq.candidate_stats_cached(&tails, &c.surface, &c.stem))
            .collect();
        let t2 = Instant::now();
        let cues = CollocTable::extract_left_cues(left, &[]);
        let collocs: Vec<CollocScore> = cands
            .iter()
            .map(|c| dict.colloc.score_candidate(&cues, &c.surface, &c.stem))
            .collect();
        let t3 = Instant::now();
        let sem_cache = dict.sem.prepare_query(&cues);
        let sems: Vec<SemScore> = cands
            .iter()
            .map(|c| dict.sem.score_candidate(&sem_cache, &c.surface, &c.stem))
            .collect();
        let t4 = Instant::now();
        let h = vec![HistorySignals::default(); nn_k];
        let _ = model.score_candidates(
            left,
            &[],
            r,
            ok.as_deref(),
            &cands[..nn_k],
            &stats[..nn_k],
            &collocs[..nn_k],
            &sems[..nn_k],
            &h,
        );
        let t5 = Instant::now();

        cand_lens.push(cands.len());
        t_gen.push((t1 - t0).as_secs_f64() * 1e6);
        t_stat.push((t2 - t1).as_secs_f64() * 1e6);
        t_colloc.push((t3 - t2).as_secs_f64() * 1e6);
        t_sem.push((t4 - t3).as_secs_f64() * 1e6);
        t_nn.push((t5 - t4).as_secs_f64() * 1e6);
        t_tot.push((t5 - t0).as_secs_f64() * 1e6);
    }

    let show = |name: &str, mut v: Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        let p50 = v[v.len() / 2];
        let p95 = v[(v.len() as f64 * 0.95) as usize];
        let p99 = v[(v.len() as f64 * 0.99) as usize];
        println!("{name:<14} mean={mean:6.1} us | p50={p50:6.1} us | p95={p95:6.1} us | p99={p99:6.1} us");
    };
    let avg_k = cand_lens.iter().sum::<usize>() as f64 / cand_lens.len() as f64;
    println!("n={} avg_K={:.1} max_K={}", rows.len(), avg_k, cand_lens.iter().max().unwrap());
    show("1. dict_gen", t_gen);
    show("2. freq_stat", t_stat);
    show("3. colloc", t_colloc);
    show("4. sem_ruri", t_sem);
    show("5. nn_score", t_nn);
    show("TOTAL", t_tot);
}

fn get_str(line: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let pos = line.find(&pat)?;
    let rest = &line[pos + pat.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    if !after.starts_with('"') {
        return None;
    }
    let mut out = String::new();
    let bytes = after.as_bytes();
    let mut i = 1;
    while i < bytes.len() {
        let ch = after[i..].chars().next()?;
        if ch == '"' {
            return Some(out);
        }
        if ch == '\\' {
            i += 1;
            let esc = after[i..].chars().next()?;
            out.push(esc);
            i += esc.len_utf8();
        } else {
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    None
}
