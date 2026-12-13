//! 辞書 Oracle 欠損の原因分解ツール（枠落ち / 送り展開漏れ / 真の辞書未登録）。

use std::collections::{BTreeMap, HashMap};
use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;

use suzuri_skk::SkkDict;

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut dict_path: Option<PathBuf> = None;
    let mut extra_dict_path: Option<PathBuf> = None;
    let mut freq_path: Option<PathBuf> = None;
    let mut data_path: Option<PathBuf> = None;
    let mut max_cands: usize = 48;
    let mut sample_limit: usize = 30;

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
            "--freq" => {
                i += 1;
                freq_path = args.get(i).map(PathBuf::from);
            }
            "--data" => {
                i += 1;
                data_path = args.get(i).map(PathBuf::from);
            }
            "--max-cands" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|s| s.parse().ok()) {
                    max_cands = v;
                }
            }
            "--samples" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|s| s.parse().ok()) {
                    sample_limit = v;
                }
            }
            _ => {}
        }
        i += 1;
    }

    let mut dict = SkkDict::load_utf8(&dict_path.expect("--dict required")).expect("load dict");
    if let Some(ref ep) = extra_dict_path {
        let _ = dict.load_extra_skk(ep).expect("load extra dict");
    }
    if let Some(ref fp) = freq_path {
        let _ = dict.load_freq_szng(fp).expect("load freq");
    }
    let fin = File::open(data_path.expect("--data required")).expect("open data");

    let mut total = 0usize;
    let mut hit_k = 0usize;
    let mut miss_trunc = 0usize;
    let mut miss_unbounded = 0usize;
    let mut by_phen_trunc: BTreeMap<String, usize> = BTreeMap::new();
    let mut by_phen_oov: BTreeMap<String, usize> = BTreeMap::new();
    let mut trunc_samples: Vec<String> = Vec::new();
    let mut oov_samples: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut oov_freq: HashMap<(String, String, String), usize> = HashMap::new();

    for line in BufReader::new(fin).lines() {
        let line = line.expect("read");
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let reading = extract_json_str(line, "reading").unwrap_or_default();
        let answer = extract_json_str(line, "answer").unwrap_or_default();
        let phenomenon = extract_json_str(line, "phenomenon").unwrap_or_else(|| "unknown".into());
        let acceptable = extract_json_str_array(line, "acceptable");
        if reading.is_empty() || answer.is_empty() {
            continue;
        }
        total += 1;

        let cands_k = dict.generate_candidates(&reading, None, true, max_cands);
        let in_k = cands_k.iter().any(|c| {
            c.surface == answer || acceptable.iter().any(|a| a == &c.surface)
        });
        if in_k {
            hit_k += 1;
            continue;
        }

        // 上限を外して（max=2048）本当に枠落ちか真の未生成かを判定
        let cands_all = dict.generate_candidates(&reading, None, true, 2048);
        if let Some(pos) = cands_all.iter().position(|c| {
            c.surface == answer || acceptable.iter().any(|a| a == &c.surface)
        }) {
            miss_trunc += 1;
            *by_phen_trunc.entry(phenomenon.clone()).or_default() += 1;
            if trunc_samples.len() < sample_limit {
                trunc_samples.push(format!(
                    "[{phenomenon}] {reading} -> {answer} (pos={pos}/{} total)",
                    cands_all.len()
                ));
            }
        } else {
            miss_unbounded += 1;
            *by_phen_oov.entry(phenomenon.clone()).or_default() += 1;
            *oov_freq
                .entry((phenomenon.clone(), reading.clone(), answer.clone()))
                .or_default() += 1;
            let list = oov_samples.entry(phenomenon).or_default();
            if list.len() < sample_limit {
                let top5: Vec<&str> = cands_all.iter().take(5).map(|c| c.surface.as_str()).collect();
                list.push(format!("{reading} -> {answer}  (got top5={top5:?})"));
            }
        }
    }

    println!(
        "Total={total} | Oracle@{max_cands}={hit_k} ({:.2}%) | Truncated(>{max_cands})={miss_trunc} ({:.2}%) | UnboundedMiss={miss_unbounded} ({:.2}%)",
        100.0 * hit_k as f64 / total as f64,
        100.0 * miss_trunc as f64 / total as f64,
        100.0 * miss_unbounded as f64 / total as f64,
    );
    println!("\n--- Truncated by phenomenon ---");
    for (p, c) in &by_phen_trunc {
        println!("  {p:<22}: {c}");
    }
    println!("\n--- Unbounded Miss by phenomenon ---");
    for (p, c) in &by_phen_oov {
        println!("  {p:<22}: {c}");
    }
    println!("\n--- Truncated samples ---");
    for s in &trunc_samples {
        println!("  {s}");
    }
    println!("\n--- Unbounded Miss samples by phenomenon ---");
    for (p, list) in &oov_samples {
        println!("  [{p}]");
        for s in list.iter().take(20) {
            println!("    {s}");
        }
    }
    let mut top_oov: Vec<_> = oov_freq.into_iter().collect();
    top_oov.sort_by(|a, b| b.1.cmp(&a.1));
    println!("\n--- Top repeated Unbounded Misses ---");
    for ((p, r, a), cnt) in top_oov.iter().take(30) {
        println!("  x{cnt:<3} [{p}] {r} -> {a}");
    }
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
