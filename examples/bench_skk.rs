//! SKK 変換ベンチマーク（精度・辞書 Oracle・μs 単位レイテンシ計測）。
//!
//! 外部クレート依存ゼロで `suzuri-bench/data/*.jsonl` を読み込み、
//! Top-1 / Top-3 / MRR / Oracle / p50・p95・p99 レイテンシ（μs）を出力する。

use std::collections::BTreeMap;
use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::time::Instant;

use suzuri_skk::{ConvertRequest, EngineConfig, NeuralReranker, SkkDict, SuzuriSkkEngine};

struct BenchRow {
    left: String,
    global_context: Vec<String>,
    reading: String,
    skk_reading: Option<String>,
    okuri: Option<String>,
    answer: String,
    acceptable: Vec<String>,
    phenomenon: String,
}

#[derive(Default)]
struct Metrics {
    total: usize,
    oracle: usize,
    top1: usize,
    top3: usize,
    mrr_sum: f64,
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut dict_path: Option<PathBuf> = None;
    let mut extra_dict_path: Option<PathBuf> = None;
    let mut data_path: Option<PathBuf> = None;
    let mut model_path: Option<PathBuf> = None;
    let mut model2_path: Option<PathBuf> = None;
    let mut model2_weight: f32 = 1.0;
    let mut freq_path: Option<PathBuf> = None;
    let mut colloc_path: Option<PathBuf> = None;
    let mut sem_path: Option<PathBuf> = None;
    let mut max_cands: usize = 48;
    let mut strict_skk = false;
    let mut enable_mru = false;
    let mut limit: Option<usize> = None;
    let mut dump_errors: usize = 0;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--dict" => {
                i += 1;
                dict_path = args.get(i).map(PathBuf::from);
            }
            "--extra-dict" => {
                i += 1;
                extra_dict_path = args.get(i).map(PathBuf::from);
            }
            "--data" => {
                i += 1;
                data_path = args.get(i).map(PathBuf::from);
            }
            "--model" => {
                i += 1;
                model_path = args.get(i).map(PathBuf::from);
            }
            "--model2" => {
                i += 1;
                model2_path = args.get(i).map(PathBuf::from);
            }
            "--model2-weight" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|s| s.parse().ok()) {
                    model2_weight = v;
                }
            }
            "--freq" => {
                i += 1;
                freq_path = args.get(i).map(PathBuf::from);
            }
            "--colloc" => {
                i += 1;
                colloc_path = args.get(i).map(PathBuf::from);
            }
            "--sem" => {
                i += 1;
                sem_path = args.get(i).map(PathBuf::from);
            }
            "--max-cands" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|s| s.parse().ok()) {
                    max_cands = v;
                }
            }
            "--limit" => {
                i += 1;
                limit = args.get(i).and_then(|s| s.parse().ok());
            }
            "--strict-skk" => {
                strict_skk = true;
            }
            "--mru" => {
                enable_mru = true;
            }
            "--dump-errors" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|s| s.parse().ok()) {
                    dump_errors = v;
                }
            }
            other => {
                eprintln!("Unknown arg: {other}");
            }
        }
        i += 1;
    }

    let dict_path = dict_path.expect("--dict <path> is required");
    let data_path = data_path.expect("--data <path> is required");

    let t0 = Instant::now();
    let mut dict = SkkDict::load_auto(&dict_path).expect("failed to load SKK dict");
    if let Some(ref ep) = extra_dict_path {
        let n = dict.load_extra_skk(ep).expect("failed to load extra SKK dict");
        println!("Loaded extra SKK dict '{}': {n} entries", ep.display());
    }
    if let Some(ref fp) = freq_path {
        let n = if fp.extension().and_then(|s| s.to_str()) == Some("szng") {
            dict.load_freq_szng(fp).expect("failed to load SZNG freq")
        } else {
            dict.load_freq_tsv(fp).expect("failed to load freq TSV")
        };
        println!(
            "Loaded freq table '{}' ({n} unigrams, {} bigrams)",
            fp.display(),
            dict.freq.num_bigrams()
        );
    }
    if let Some(ref cp) = colloc_path {
        let n = dict.load_colloc_szcl(cp).expect("failed to load SZCL colloc");
        println!("Loaded colloc PPMI table '{}' ({n} pairs)", cp.display());
    }
    if let Some(ref sp) = sem_path {
        let n = dict.load_sem_szsm(sp).expect("failed to load SZSM sem");
        println!("Loaded sem vector table '{}' ({n} terms, dim={})", sp.display(), dict.sem.dim());
    }
    println!(
        "Loaded dict '{}' ({} entries, {:.2} MB) in {:.1} ms",
        dict.label,
        dict.total_entries,
        dict.estimated_memory_bytes() as f64 / (1024.0 * 1024.0),
        t0.elapsed().as_secs_f64() * 1000.0
    );

    let model = model_path.map(|p| {
        let tm = Instant::now();
        let m = NeuralReranker::load(&p).expect("failed to load SZSK model");
        println!(
            "Loaded model '{}' ({:.2} MB, ctx_b={}, cand_b={}, d_ctx={}, d_sem={}, d_syn={}) in {:.1} ms",
            p.display(),
            m.estimated_memory_bytes() as f64 / (1024.0 * 1024.0),
            m.ctx_buckets,
            m.cand_buckets,
            m.d_ctx,
            m.d_sem,
            m.d_syn,
            tm.elapsed().as_secs_f64() * 1000.0
        );
        m
    });

    let cfg = EngineConfig {
        max_candidates: max_cands,
        allow_implicit_okuri: !strict_skk,
        ..EngineConfig::default()
    };
    let mut engine = SuzuriSkkEngine::new(dict, model, cfg);
    if let Some(ref p2) = model2_path {
        let m2 = NeuralReranker::load(p2).expect("failed to load model2");
        println!(
            "Loaded ensemble model2 '{}' ({:.2} MB, weight={:.2})",
            p2.display(),
            m2.estimated_memory_bytes() as f64 / (1024.0 * 1024.0),
            model2_weight
        );
        engine.add_ensemble_model(m2, model2_weight);
    }

    let rows = load_jsonl(&data_path, limit);
    println!("Loaded {} rows from {}", rows.len(), data_path.display());

    // ウォームアップ（先頭最大 20 件）
    for row in rows.iter().take(20) {
        let g_refs: Vec<&str> = row.global_context.iter().map(String::as_str).collect();
        let (q_reading, q_okuri) = if strict_skk {
            (
                row.skk_reading.as_deref().unwrap_or(&row.reading),
                row.okuri.as_deref(),
            )
        } else {
            (row.reading.as_str(), None)
        };
        let req = ConvertRequest {
            left_context: &row.left,
            global_context: &g_refs,
            reading: q_reading,
            okuri: q_okuri,
            allow_implicit_okuri: None,
        };
        let _ = engine.convert(&req);
    }

    let mut overall = Metrics::default();
    let mut by_phen: BTreeMap<String, Metrics> = BTreeMap::new();
    let mut latencies_us: Vec<f64> = Vec::with_capacity(rows.len());
    let mut error_samples: Vec<String> = Vec::new();

    for row in &rows {
        let g_refs: Vec<&str> = row.global_context.iter().map(String::as_str).collect();
        let (q_reading, q_okuri) = if strict_skk {
            (
                row.skk_reading.as_deref().unwrap_or(&row.reading),
                row.okuri.as_deref(),
            )
        } else {
            (row.reading.as_str(), None)
        };
        let req = ConvertRequest {
            left_context: &row.left,
            global_context: &g_refs,
            reading: q_reading,
            okuri: q_okuri,
            allow_implicit_okuri: None,
        };

        let ts = Instant::now();
        let cands = engine.convert(&req);
        let dt_us = ts.elapsed().as_secs_f64() * 1_000_000.0;
        latencies_us.push(dt_us);

        let hit_rank = cands.iter().position(|c| {
            c.candidate.surface == row.answer
                || row.acceptable.iter().any(|a| a == &c.candidate.surface)
        });

        let update = |m: &mut Metrics| {
            m.total += 1;
            if let Some(rank) = hit_rank {
                m.oracle += 1;
                if rank == 0 {
                    m.top1 += 1;
                }
                if rank < 3 {
                    m.top3 += 1;
                }
                m.mrr_sum += 1.0 / (rank as f64 + 1.0);
            }
        };
        update(&mut overall);
        update(by_phen.entry(row.phenomenon.clone()).or_default());

        if dump_errors > 0 && hit_rank != Some(0) && error_samples.len() < dump_errors {
            let top4: Vec<String> = cands
                .iter()
                .take(4)
                .map(|c| {
                    format!(
                        "{}(s={:.2},fp={:.2},dp={:.2})",
                        c.candidate.surface, c.total_score, c.candidate.freq_prior, c.candidate.dict_prior
                    )
                })
                .collect();
            let left_tail: String = row
                .left
                .chars()
                .rev()
                .take(18)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
            error_samples.push(format!(
                "[{}] ...{} | {}({:?}) -> gold={} rank={:?} | top4={}",
                row.phenomenon,
                left_tail,
                q_reading,
                q_okuri,
                row.answer,
                hit_rank,
                top4.join(", ")
            ));
        }

        if enable_mru {
            let pred = cands.first().map(|c| c.candidate.surface.as_str());
            engine.commit(q_reading, q_okuri, &row.left, &row.answer, pred);
        }
    }

    latencies_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pct = |p: f64| -> f64 {
        if latencies_us.is_empty() {
            return 0.0;
        }
        let idx = ((latencies_us.len() as f64 - 1.0) * p).round() as usize;
        latencies_us[idx.min(latencies_us.len() - 1)]
    };
    let mean_us = latencies_us.iter().sum::<f64>() / latencies_us.len().max(1) as f64;

    println!("\n=== Overall ({}) ===", rows.len());
    print_metrics("ALL", &overall);
    println!(
        "Latency (1-thread): mean={:.1} us | p50={:.1} us | p95={:.1} us | p99={:.1} us ({:.3} ms)",
        mean_us,
        pct(0.50),
        pct(0.95),
        pct(0.99),
        pct(0.99) / 1000.0
    );

    println!("\n=== By Phenomenon ===");
    for (phen, m) in &by_phen {
        print_metrics(phen, m);
    }
    if !error_samples.is_empty() {
        println!("\n=== Error Samples ({}) ===", error_samples.len());
        for s in &error_samples {
            println!("  {s}");
        }
    }
}

fn print_metrics(label: &str, m: &Metrics) {
    let n = m.total.max(1) as f64;
    let oracle_pct = 100.0 * m.oracle as f64 / n;
    let top1_pct = 100.0 * m.top1 as f64 / n;
    let top3_pct = 100.0 * m.top3 as f64 / n;
    let top1_in_oracle = if m.oracle > 0 {
        100.0 * m.top1 as f64 / m.oracle as f64
    } else {
        0.0
    };
    let mrr = m.mrr_sum / n;
    println!(
        "{label:<22} n={:<5} Oracle={:6.2}%  Top1={:6.2}% (in-Oracle {:6.2}%)  Top3={:6.2}%  MRR={:.4}",
        m.total, oracle_pct, top1_pct, top1_in_oracle, top3_pct, mrr
    );
}

fn load_jsonl(path: &PathBuf, limit: Option<usize>) -> Vec<BenchRow> {
    let f = File::open(path).expect("failed to open jsonl");
    let reader = BufReader::new(f);
    let mut rows = Vec::new();
    for line in reader.lines() {
        let line = line.expect("read line");
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let left = extract_json_str(line, "left").unwrap_or_default();
        let reading = extract_json_str(line, "reading").unwrap_or_default();
        let skk_reading = extract_json_str(line, "skk_reading");
        let okuri = extract_json_str(line, "okuri");
        let answer = extract_json_str(line, "answer").unwrap_or_default();
        let phenomenon = extract_json_str(line, "phenomenon").unwrap_or_else(|| "unknown".into());
        let acceptable = extract_json_str_array(line, "acceptable");
        let global_context = extract_json_str_array(line, "global_context");
        if reading.is_empty() || answer.is_empty() {
            continue;
        }
        rows.push(BenchRow {
            left,
            global_context,
            reading,
            skk_reading,
            okuri,
            answer,
            acceptable,
            phenomenon,
        });
        if let Some(lim) = limit
            && rows.len() >= lim
        {
            break;
        }
    }
    rows
}

fn extract_json_str(line: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let pos = line.find(&pat)?;
    let rest = &line[pos + pat.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    if !after.starts_with('"') {
        return None;
    }
    parse_json_string(after).map(|(s, _)| s)
}

fn extract_json_str_array(line: &str, key: &str) -> Vec<String> {
    let pat = format!("\"{key}\"");
    let Some(pos) = line.find(&pat) else {
        return Vec::new();
    };
    let rest = &line[pos + pat.len()..];
    let Some(colon) = rest.find(':') else {
        return Vec::new();
    };
    let mut cur = rest[colon + 1..].trim_start();
    if !cur.starts_with('[') {
        return Vec::new();
    }
    cur = &cur[1..];
    let mut out = Vec::new();
    loop {
        cur = cur.trim_start();
        if cur.starts_with(']') || cur.is_empty() {
            break;
        }
        if cur.starts_with(',') {
            cur = &cur[1..];
            continue;
        }
        if cur.starts_with('"') {
            if let Some((s, next)) = parse_json_string(cur) {
                out.push(s);
                cur = next;
                continue;
            }
        }
        break;
    }
    out
}

fn parse_json_string(s: &str) -> Option<(String, &str)> {
    let bytes = s.as_bytes();
    if bytes.first() != Some(&b'"') {
        return None;
    }
    let mut out = String::new();
    let mut i = 1usize;
    while i < bytes.len() {
        let ch = s[i..].chars().next()?;
        if ch == '"' {
            return Some((out, &s[i + 1..]));
        }
        if ch == '\\' {
            i += 1;
            let esc = s[i..].chars().next()?;
            match esc {
                '"' => {
                    out.push('"');
                    i += 1;
                }
                '\\' => {
                    out.push('\\');
                    i += 1;
                }
                '/' => {
                    out.push('/');
                    i += 1;
                }
                'n' => {
                    out.push('\n');
                    i += 1;
                }
                'r' => {
                    out.push('\r');
                    i += 1;
                }
                't' => {
                    out.push('\t');
                    i += 1;
                }
                'u' => {
                    let hex = s.get(i + 1..i + 5)?;
                    if let Ok(code) = u32::from_str_radix(hex, 16)
                        && let Some(uc) = char::from_u32(code)
                    {
                        out.push(uc);
                    }
                    i += 5;
                }
                other => {
                    out.push(other);
                    i += other.len_utf8();
                }
            }
        } else {
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    None
}
