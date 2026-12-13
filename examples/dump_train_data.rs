//! Rust 側 `SkkDict::generate_candidates` を使って学習/検証用の完全一致候補付き JSONL を高速生成する。
//!
//! 候補生成とハッシュ特徴抽出のズレを完全に防ぐため、
//! Python 学習器はこの出力（または同一の FNV-1a ハッシュ）を受け取って学習する。

use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;

use suzuri_skk::dict::{CandidateKind, CandidateSource};
use suzuri_skk::SkkDict;

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut dict_path: Option<PathBuf> = None;
    let mut extra_dict_path: Option<PathBuf> = None;
    let mut freq_path: Option<PathBuf> = None;
    let mut in_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut max_cands: usize = 48;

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
            "--in" => {
                i += 1;
                in_path = args.get(i).map(PathBuf::from);
            }
            "--out" => {
                i += 1;
                out_path = args.get(i).map(PathBuf::from);
            }
            "--max-cands" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|s| s.parse().ok()) {
                    max_cands = v;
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
    let fin = File::open(in_path.expect("--in required")).expect("open in");
    let fout = File::create(out_path.expect("--out required")).expect("create out");
    let mut writer = BufWriter::new(fout);

    let mut total = 0usize;
    let mut kept = 0usize;

    for line in BufReader::new(fin).lines() {
        let line = line.expect("read");
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        total += 1;
        let left = extract_json_str(line, "left").unwrap_or_default();
        let reading = extract_json_str(line, "reading").unwrap_or_default();
        let answer = extract_json_str(line, "answer").unwrap_or_default();
        let acceptable = extract_json_str_array(line, "acceptable");
        let global_context = extract_json_str_array(line, "global_context");
        if reading.is_empty() || answer.is_empty() {
            continue;
        }

        let cands = dict.generate_candidates(&reading, None, true, max_cands);
        if cands.len() < 2 {
            continue;
        }
        let Some(target_idx) = cands.iter().position(|c| {
            c.surface == answer || acceptable.iter().any(|a| a == &c.surface)
        }) else {
            continue;
        };

        // JSON 1行を依存ゼロで出力
        write!(writer, "{{\"left\":").unwrap();
        write_json_str(&mut writer, &left);
        write!(writer, ",\"global_context\":[").unwrap();
        for (gi, g) in global_context.iter().enumerate() {
            if gi > 0 {
                write!(writer, ",").unwrap();
            }
            write_json_str(&mut writer, g);
        }
        write!(writer, "],\"reading\":").unwrap();
        write_json_str(&mut writer, &reading);
        write!(writer, ",\"target\":{target_idx},\"cands\":[").unwrap();
        for (ci, c) in cands.iter().enumerate() {
            if ci > 0 {
                write!(writer, ",").unwrap();
            }
            let is_okuri_ari = if c.kind == CandidateKind::OkuriAri { 1 } else { 0 };
            let is_explicit = if c.is_explicit_okuri { 1 } else { 0 };
            let is_single = if c.kind == CandidateKind::SingleKanji { 1 } else { 0 };
            let is_proper = if c.kind == CandidateKind::ProperNoun { 1 } else { 0 };
            let is_user = if c.source == CandidateSource::UserDict { 1 } else { 0 };
            write!(writer, "{{\"s\":").unwrap();
            write_json_str(&mut writer, &c.surface);
            write!(writer, ",\"st\":").unwrap();
            write_json_str(&mut writer, &c.stem);
            write!(writer, ",\"ok\":").unwrap();
            match &c.okuri {
                Some(ok) => write_json_str(&mut writer, ok),
                None => write!(writer, "null").unwrap(),
            }
            let bi = dict.freq.left_bigram_prior(&left, &c.surface);
            write!(
                writer,
                ",\"dp\":{:.6},\"fp\":{:.6},\"bi\":{:.6},\"oa\":{is_okuri_ari},\"eo\":{is_explicit},\"sk\":{is_single},\"pn\":{is_proper},\"ud\":{is_user}}}",
                c.dict_prior, c.freq_prior, bi
            )
            .unwrap();
        }
        writeln!(writer, "]}}").unwrap();
        kept += 1;
    }
    writer.flush().unwrap();
    println!("Dumped {kept}/{total} trainable examples (with >=2 candidates & Oracle hit)");
}

fn write_json_str<W: Write>(w: &mut W, s: &str) {
    w.write_all(b"\"").unwrap();
    for ch in s.chars() {
        match ch {
            '"' => w.write_all(b"\\\"").unwrap(),
            '\\' => w.write_all(b"\\\\").unwrap(),
            '\n' => w.write_all(b"\\n").unwrap(),
            '\r' => w.write_all(b"\\r").unwrap(),
            '\t' => w.write_all(b"\\t").unwrap(),
            c if (c as u32) < 0x20 => write!(w, "\\u{:04x}", c as u32).unwrap(),
            c => {
                let mut buf = [0u8; 4];
                w.write_all(c.encode_utf8(&mut buf).as_bytes()).unwrap();
            }
        }
    }
    w.write_all(b"\"").unwrap();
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
