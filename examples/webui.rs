//! Pure-Rust (ゼロ外部クレート) インタラクティブ WebUI サーバー (`suzuri-skk`)。
//!
//! 起動例:
//! ```bash
//! RUSTFLAGS="-C target-cpu=native" cargo run --release --example webui -- --port 8765
//! ```
//! ブラウザで `http://127.0.0.1:8765` を開くと、
//! - 厳密 SKK モード / 送り省略 (suzuri-ime) モードの切り替え
//! - リアルタイム変換＆実測レイテンシ（μs）表示
//! - 候補別の根拠シグナル可視化（NN / 共起 PPMI / 結合語 / Bigram / 漢字再出 / 履歴）
//! - 候補確定による MRU・文書再出・文脈付き訂正記憶（＋Undo）の体験
//! - ユーザー辞書の即時登録
//! が試せる。

use std::env;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use suzuri_skk::colloc::CollocTable;
use suzuri_skk::features::KanjiReuseCache;
use suzuri_skk::freq::LeftTailCache;
use suzuri_skk::{ConvertRequest, EngineConfig, NeuralReranker, SkkDict, SuzuriSkkEngine};

struct AppState {
    engine: SuzuriSkkEngine,
    model_label: String,
    model_mem_mb: f64,
    dict_mem_mb: f64,
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 8765;
    let mut dict_path = if PathBuf::from("dicts/merged_v8_modern.szdk").exists() {
        PathBuf::from("dicts/merged_v8_modern.szdk")
    } else if PathBuf::from("dicts/merged_v8_modern.utf8.skk").exists() {
        PathBuf::from("dicts/merged_v8_modern.utf8.skk")
    } else {
        PathBuf::from("../suzuri-nn/artifacts/skk_dicts/merged_v7.utf8.skk")
    };
    let mut extra_dict_path = PathBuf::from("dicts/SKK-JISYO.suzuri-extra.utf8");
    let mut freq_path = PathBuf::from("../suzuri-nn/artifacts/v7/ngram_v7.szng");
    let mut colloc_path = if PathBuf::from("artifacts/colloc_v3.szcl").exists() {
        PathBuf::from("artifacts/colloc_v3.szcl")
    } else {
        PathBuf::from("artifacts/colloc_v2.szcl")
    };
    let mut sem_path = PathBuf::from("artifacts/sem_ruri_v1.szsm");
    let mut model_path: Option<PathBuf> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--host" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    host = v.clone();
                }
            }
            "--port" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|s| s.parse().ok()) {
                    port = v;
                }
            }
            "--dict" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    dict_path = PathBuf::from(v);
                }
            }
            "--extra-dict" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    extra_dict_path = PathBuf::from(v);
                }
            }
            "--freq" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    freq_path = PathBuf::from(v);
                }
            }
            "--colloc" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    colloc_path = PathBuf::from(v);
                }
            }
            "--sem" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    sem_path = PathBuf::from(v);
                }
            }
            "--model" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    model_path = Some(PathBuf::from(v));
                }
            }
            _ => {}
        }
        i += 1;
    }

    // モデル未指定時はチャンピオン v9 -> v9b -> v8 -> v7 -> v6 の順で自動検出
    let chosen_model_path = model_path.or_else(|| {
        for cand in [
            "artifacts/skk_reranker_v9.szsk",
            "artifacts/skk_reranker_v9b.szsk",
            "artifacts/skk_reranker_v8.szsk",
            "artifacts/skk_reranker_v7.szsk",
            "artifacts/skk_reranker_v6.szsk",
        ] {
            let p = PathBuf::from(cand);
            if p.exists() {
                return Some(p);
            }
        }
        None
    });

    let t0 = Instant::now();
    let mut dict = SkkDict::load_auto(&dict_path).expect("failed to load SKK dict");
    if extra_dict_path.exists()
        && !matches!(
            dict_path.file_name().and_then(|s| s.to_str()),
            Some("merged_v8_modern.utf8.skk" | "merged_v8_modern.szdk")
        )
    {
        let n = dict
            .load_extra_skk(&extra_dict_path)
            .expect("failed to load extra SKK dict");
        println!("Loaded extra dict: {n} entries");
    }
    if freq_path.exists() {
        let n = dict
            .load_freq_szng(&freq_path)
            .expect("failed to load freq table");
        println!(
            "Loaded freq table: {n} unigrams, {} bigrams",
            dict.freq.num_bigrams()
        );
    }
    if colloc_path.exists() {
        let n = dict
            .load_colloc_szcl(&colloc_path)
            .expect("failed to load colloc table");
        println!("Loaded colloc table: {n} pairs");
    }
    if sem_path.exists() {
        let n = dict
            .load_sem_szsm(&sem_path)
            .expect("failed to load sem table");
        println!("Loaded Ruri-v3 sem table: {n} terms (dim={})", dict.sem.dim());
    }
    let dict_mem_mb = dict.estimated_memory_bytes() as f64 / (1024.0 * 1024.0);

    let (model, model_label, model_mem_mb) = match chosen_model_path {
        Some(ref p) => {
            let m = NeuralReranker::load(p).expect("failed to load SZSK model");
            let mb = m.estimated_memory_bytes() as f64 / (1024.0 * 1024.0);
            let name = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("model.szsk")
                .to_string();
            println!(
                "Loaded model '{}' ({:.2} MB, ctx_b={}, cand_b={}, d_ctx={}, d_sem={}, d_syn={})",
                name, mb, m.ctx_buckets, m.cand_buckets, m.d_ctx, m.d_sem, m.d_syn
            );
            (Some(m), name, mb)
        }
        None => {
            println!("No neural model found; running in Stat+Colloc mode.");
            (None, "stat+colloc (no NN)".to_string(), 0.0)
        }
    };

    let engine = SuzuriSkkEngine::new(dict, model, EngineConfig::default());
    println!(
        "Engine ready in {:.1} ms (dict {:.1} MB, model {:.1} MB)",
        t0.elapsed().as_secs_f64() * 1000.0,
        dict_mem_mb,
        model_mem_mb
    );

    let state = Arc::new(Mutex::new(AppState {
        engine,
        model_label,
        model_mem_mb,
        dict_mem_mb,
    }));

    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr).expect("failed to bind TCP port");
    println!("suzuri-skk WebUI listening on http://{addr}/");

    for stream in listener.incoming() {
        match stream {
            Ok(stream) => {
                let st = Arc::clone(&state);
                std::thread::spawn(move || {
                    let _ = handle_client(stream, st);
                });
            }
            Err(e) => eprintln!("accept error: {e}"),
        }
    }
}

fn handle_client(mut stream: TcpStream, state: Arc<Mutex<AppState>>) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(());
    }
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Ok(());
    }
    let method = parts[0];
    let path = parts[1].split('?').next().unwrap_or("/");

    let mut content_len: usize = 0;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':')
            && k.trim().eq_ignore_ascii_case("content-length")
            && let Ok(cl) = v.trim().parse::<usize>()
        {
            content_len = cl.min(1024 * 1024);
        }
    }

    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        reader.read_exact(&mut body)?;
    }
    let body_str = String::from_utf8_lossy(&body);

    match (method, path) {
        ("GET", "/") | ("GET", "/index.html") => {
            write_response(&mut stream, "200 OK", "text/html; charset=utf-8", INDEX_HTML)?;
        }
        ("GET", "/api/info") => {
            let st = state.lock().unwrap();
            let json = format!(
                "{{\"model\":{},\"model_mb\":{:.2},\"dict_mb\":{:.2},\"dict_entries\":{},\"unigrams\":{},\"bigrams\":{},\"colloc_pairs\":{}}}",
                json_escape(&st.model_label),
                st.model_mem_mb,
                st.dict_mem_mb,
                st.engine.dict.total_entries,
                st.engine.dict.freq.num_unigrams(),
                st.engine.dict.freq.num_bigrams(),
                st.engine.dict.colloc.len(),
            );
            write_response(&mut stream, "200 OK", "application/json; charset=utf-8", &json)?;
        }
        ("POST", "/api/convert") => {
            let left = json_get_str(&body_str, "left").unwrap_or_default();
            let global_text = json_get_str(&body_str, "global").unwrap_or_default();
            let reading = json_get_str(&body_str, "reading").unwrap_or_default();
            let okuri = json_get_str(&body_str, "okuri").filter(|s| !s.trim().is_empty());
            let allow_implicit = json_get_bool(&body_str, "allow_implicit").unwrap_or(true);
            let limit = json_get_usize(&body_str, "limit").unwrap_or(16).clamp(1, 48);

            let global_lines: Vec<&str> = global_text
                .lines()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();

            let st = state.lock().unwrap();
            let req = ConvertRequest {
                left_context: &left,
                global_context: &global_lines,
                reading: &reading,
                okuri: okuri.as_deref(),
                allow_implicit_okuri: Some(allow_implicit),
            };
            let t0 = Instant::now();
            let ranked = st.engine.convert(&req);
            let latency_us = t0.elapsed().as_secs_f64() * 1e6;

            // 表示用の補助シグナルを算出（計測外）
            let tails = LeftTailCache::new(&left);
            let cues = if !st.engine.dict.colloc.is_empty() || !st.engine.dict.sem.is_empty() {
                CollocTable::extract_left_cues(&left, &global_lines)
            } else {
                Default::default()
            };
            let sem_cache = st.engine.dict.sem.prepare_query(&cues);
            let kanji_cache = KanjiReuseCache::new(&left, &global_lines);

            let mut out = String::with_capacity(4096);
            out.push_str(&format!(
                "{{\"latency_us\":{:.2},\"total_candidates\":{},\"candidates\":[",
                latency_us,
                ranked.len()
            ));
            for (idx, rc) in ranked.iter().take(limit).enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                let c = &rc.candidate;
                let st_sig = st
                    .engine
                    .dict
                    .freq
                    .candidate_stats_cached(&tails, &c.surface, &c.stem);
                let cl_sig = if cues.len > 0 {
                    st.engine
                        .dict
                        .colloc
                        .score_candidate(&cues, &c.surface, &c.stem)
                } else {
                    Default::default()
                };
                let sm_sig = st.engine.dict.sem.score_candidate(&sem_cache, &c.surface, &c.stem);
                let (kr_near, kr_doc) = kanji_cache.score(&c.surface);

                out.push_str(&format!(
                    "{{\"surface\":{},\"stem\":{},\"okuri\":{},\"kind\":{},\"source\":{},\"annotation\":{},\"total_score\":{:.4},\"neural_score\":{:.4},\"dict_prior\":{:.3},\"surf_freq\":{:.3},\"left_bi\":{:.3},\"joined_uni\":{:.3},\"colloc_near\":{:.3},\"colloc_max\":{:.3},\"sem_sim\":{:.3},\"kanji_reuse\":{:.3},\"mru\":{:.3},\"doc_repeat\":{:.3},\"correction\":{:.3}}}",
                    json_escape(&c.surface),
                    json_escape(&c.stem),
                    match &c.okuri {
                        Some(o) => json_escape(o),
                        None => "null".to_string(),
                    },
                    json_escape(&format!("{:?}", c.kind)),
                    json_escape(&format!("{:?}", c.source)),
                    match &c.annotation {
                        Some(a) => json_escape(a),
                        None => "null".to_string(),
                    },
                    rc.total_score,
                    rc.neural_score,
                    c.dict_prior,
                    st_sig.surf_freq,
                    st_sig.left_bi,
                    st_sig.joined_uni,
                    cl_sig.near_max_pmi,
                    cl_sig.max_pmi,
                    sm_sig.near_max.max(sm_sig.any_max),
                    kr_near.max(kr_doc),
                    rc.history.mru_score,
                    rc.history.doc_repeat_score,
                    rc.history.correction_delta,
                ));
            }
            out.push_str("]}");
            write_response(&mut stream, "200 OK", "application/json; charset=utf-8", &out)?;
        }
        ("POST", "/api/commit") => {
            let left = json_get_str(&body_str, "left").unwrap_or_default();
            let reading = json_get_str(&body_str, "reading").unwrap_or_default();
            let okuri = json_get_str(&body_str, "okuri").filter(|s| !s.trim().is_empty());
            let chosen = json_get_str(&body_str, "chosen").unwrap_or_default();
            let top_pred = json_get_str(&body_str, "top_predicted").filter(|s| !s.is_empty());

            let mut st = state.lock().unwrap();
            st.engine.commit(
                &reading,
                okuri.as_deref(),
                &left,
                &chosen,
                top_pred.as_deref(),
            );
            write_response(
                &mut stream,
                "200 OK",
                "application/json; charset=utf-8",
                "{\"ok\":true}",
            )?;
        }
        ("POST", "/api/undo") => {
            let mut st = state.lock().unwrap();
            let undone = st.engine.undo_last_correction();
            let json = format!("{{\"undone\":{undone}}}");
            write_response(&mut stream, "200 OK", "application/json; charset=utf-8", &json)?;
        }
        ("POST", "/api/reset-doc") => {
            let mut st = state.lock().unwrap();
            st.engine.reset_document();
            write_response(
                &mut stream,
                "200 OK",
                "application/json; charset=utf-8",
                "{\"ok\":true}",
            )?;
        }
        ("POST", "/api/user-word") => {
            let reading = json_get_str(&body_str, "reading").unwrap_or_default();
            let surface = json_get_str(&body_str, "surface").unwrap_or_default();
            let annotation = json_get_str(&body_str, "annotation").filter(|s| !s.trim().is_empty());
            let mut st = state.lock().unwrap();
            st.engine
                .dict
                .add_user_word(&reading, &surface, annotation.as_deref());
            write_response(
                &mut stream,
                "200 OK",
                "application/json; charset=utf-8",
                "{\"ok\":true}",
            )?;
        }
        ("POST", "/api/reload-model") => {
            let mut st = state.lock().unwrap();
            let mut loaded_name = None;
            for cand in [
                "artifacts/skk_reranker_v9.szsk",
                "artifacts/skk_reranker_v9b.szsk",
                "artifacts/skk_reranker_v8.szsk",
                "artifacts/skk_reranker_v7.szsk",
                "artifacts/skk_reranker_v6.szsk",
            ] {
                let p = PathBuf::from(cand);
                if p.exists()
                    && let Ok(m) = NeuralReranker::load(&p)
                {
                    st.model_mem_mb = m.estimated_memory_bytes() as f64 / (1024.0 * 1024.0);
                    st.model_label = p
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or(cand)
                        .to_string();
                    st.engine.model = Some(m);
                    loaded_name = Some(st.model_label.clone());
                    break;
                }
            }
            let json = match loaded_name {
                Some(n) => format!("{{\"ok\":true,\"model\":{}}}", json_escape(&n)),
                None => "{\"ok\":false,\"error\":\"no model found\"}".to_string(),
            };
            write_response(&mut stream, "200 OK", "application/json; charset=utf-8", &json)?;
        }
        _ => {
            write_response(&mut stream, "404 Not Found", "text/plain; charset=utf-8", "Not Found")?;
        }
    }
    Ok(())
}

fn write_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &str,
) -> std::io::Result<()> {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn find_json_value<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("\"{key}\"");
    let pos = json.find(&pat)?;
    let rest = &json[pos + pat.len()..];
    let colon = rest.find(':')?;
    Some(rest[colon + 1..].trim_start())
}

fn json_get_str(json: &str, key: &str) -> Option<String> {
    let after = find_json_value(json, key)?;
    if after.starts_with("null") {
        return None;
    }
    if !after.starts_with('"') {
        return None;
    }
    let mut out = String::new();
    let mut chars = after[1..].chars();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => return Some(out),
            '\\' => match chars.next()? {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'u' => {
                    let mut hex = String::with_capacity(4);
                    for _ in 0..4 {
                        hex.push(chars.next()?);
                    }
                    if let Ok(code) = u32::from_str_radix(&hex, 16)
                        && let Some(c) = char::from_u32(code)
                    {
                        out.push(c);
                    }
                }
                other => out.push(other),
            },
            c => out.push(c),
        }
    }
    None
}

fn json_get_bool(json: &str, key: &str) -> Option<bool> {
    let after = find_json_value(json, key)?;
    if after.starts_with("true") {
        Some(true)
    } else if after.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

fn json_get_usize(json: &str, key: &str) -> Option<usize> {
    let after = find_json_value(json, key)?;
    let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

const INDEX_HTML: &str = r##"<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>suzuri-skk — 超低遅延 SKK かな漢字変換 プレイグラウンド</title>
<style>
  :root {
    --bg: #0b0f17;
    --panel: #131926;
    --panel2: #1a2234;
    --border: #263147;
    --text: #e6edf7;
    --muted: #8b9bb4;
    --accent: #60a5fa;
    --accent2: #34d399;
    --warn: #fbbf24;
    --purple: #a78bfa;
    --pink: #f472b6;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Hiragino Kaku Gothic ProN", "Yu Gothic", "Noto Sans JP", sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }
  .wrap {
    max-width: 1080px;
    margin: 0 auto;
    padding: 20px 18px 48px;
  }
  header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 18px;
    padding-bottom: 14px;
    border-bottom: 1px solid var(--border);
  }
  .brand {
    display: flex;
    align-items: baseline;
    gap: 10px;
  }
  .brand h1 {
    margin: 0;
    font-size: 1.35rem;
    letter-spacing: 0.02em;
    background: linear-gradient(90deg, #60a5fa, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }
  .brand .sub {
    color: var(--muted);
    font-size: 0.85rem;
  }
  .stats-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    font-size: 0.78rem;
  }
  .chip {
    background: var(--panel2);
    border: 1px solid var(--border);
    padding: 4px 10px;
    border-radius: 999px;
    color: var(--muted);
    font-family: var(--mono);
  }
  .chip strong { color: var(--text); font-weight: 600; }
  .chip.fast { border-color: rgba(52, 211, 153, 0.45); color: var(--accent2); }
  .grid {
    display: grid;
    grid-template-columns: 1.15fr 0.85fr;
    gap: 16px;
  }
  @media (max-width: 860px) {
    .grid { grid-template-columns: 1fr; }
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px;
  }
  .card h2 {
    margin: 0 0 12px;
    font-size: 0.95rem;
    color: var(--muted);
    font-weight: 600;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  label {
    display: block;
    font-size: 0.78rem;
    color: var(--muted);
    margin-bottom: 5px;
  }
  input[type="text"], textarea {
    width: 100%;
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 9px 11px;
    font-size: 0.98rem;
    font-family: inherit;
    outline: none;
    transition: border-color 0.15s;
  }
  input[type="text"]:focus, textarea:focus {
    border-color: var(--accent);
  }
  textarea { resize: vertical; min-height: 54px; }
  .mode-tabs {
    display: inline-flex;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 3px;
    gap: 3px;
    margin-bottom: 12px;
  }
  .mode-tab {
    border: none;
    background: transparent;
    color: var(--muted);
    padding: 6px 12px;
    border-radius: 6px;
    font-size: 0.82rem;
    font-weight: 600;
    cursor: pointer;
  }
  .mode-tab.active {
    background: #1d4ed8;
    color: #fff;
  }
  .mode-desc {
    font-size: 0.76rem;
    color: var(--muted);
    margin: -6px 0 12px;
  }
  .row {
    display: grid;
    grid-template-columns: 1fr 140px;
    gap: 10px;
    margin-top: 12px;
  }
  .row.single {
    grid-template-columns: 1fr;
  }
  .controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-top: 12px;
  }
  .toggle {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-size: 0.85rem;
    cursor: pointer;
    user-select: none;
  }
  .toggle input { accent-color: var(--accent); width: 16px; height: 16px; }
  .btn-row { display: flex; flex-wrap: wrap; gap: 6px; }
  button {
    background: var(--panel2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 6px 11px;
    font-size: 0.82rem;
    cursor: pointer;
    transition: background 0.12s, border-color 0.12s;
  }
  button:hover { background: #222d44; border-color: var(--accent); }
  button.primary {
    background: #1d4ed8;
    border-color: #2563eb;
    color: #fff;
  }
  button.primary:hover { background: #2563eb; }
  .presets {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 12px;
  }
  .preset-btn {
    font-size: 0.76rem;
    padding: 4px 9px;
    border-radius: 999px;
    background: rgba(96, 165, 250, 0.08);
    border: 1px solid rgba(96, 165, 250, 0.28);
    color: #bfdbfe;
  }
  .preset-btn:hover { background: rgba(96, 165, 250, 0.2); }
  .compose-preview {
    margin-top: 12px;
    padding: 10px 12px;
    border-radius: 8px;
    background: rgba(15, 23, 42, 0.9);
    border: 1px dashed var(--border);
    font-size: 1.05rem;
    min-height: 44px;
    word-break: break-all;
  }
  .compose-preview .caret-word {
    background: rgba(96, 165, 250, 0.22);
    border-bottom: 2px solid var(--accent);
    padding: 1px 4px;
    border-radius: 4px;
    color: #fff;
  }
  .cand-list {
    display: flex;
    flex-direction: column;
    gap: 7px;
  }
  .cand {
    display: grid;
    grid-template-columns: 28px 1fr auto;
    align-items: center;
    gap: 10px;
    padding: 9px 11px;
    border-radius: 9px;
    background: var(--panel2);
    border: 1px solid transparent;
    cursor: pointer;
    transition: border-color 0.12s, transform 0.08s;
  }
  .cand:hover, .cand.selected {
    border-color: var(--accent);
    background: #1e2940;
  }
  .cand.top1 {
    border-color: rgba(52, 211, 153, 0.55);
    background: rgba(52, 211, 153, 0.08);
  }
  .rank {
    font-family: var(--mono);
    font-size: 0.8rem;
    color: var(--muted);
    text-align: center;
    background: var(--bg);
    border-radius: 6px;
    padding: 2px 0;
  }
  .cand.top1 .rank { color: var(--accent2); font-weight: 700; }
  .surf-row {
    display: flex;
    align-items: baseline;
    gap: 8px;
    flex-wrap: wrap;
  }
  .surf { font-size: 1.12rem; font-weight: 600; }
  .ann { font-size: 0.76rem; color: var(--muted); }
  .tags { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 3px; }
  .tag {
    font-size: 0.68rem;
    padding: 1px 6px;
    border-radius: 5px;
    font-family: var(--mono);
    background: rgba(148, 163, 184, 0.12);
    color: var(--muted);
  }
  .tag.colloc { background: rgba(52, 211, 153, 0.16); color: #6ee7b7; }
  .tag.joined { background: rgba(96, 165, 250, 0.16); color: #93c5fd; }
  .tag.bi     { background: rgba(167, 139, 250, 0.16); color: #c4b5fd; }
  .tag.kanji  { background: rgba(251, 191, 36, 0.18); color: #fde68a; }
  .tag.hist   { background: rgba(244, 114, 182, 0.18); color: #fbcfe8; }
  .score {
    font-family: var(--mono);
    font-size: 0.8rem;
    color: var(--muted);
    text-align: right;
  }
  .score strong { display: block; color: var(--text); font-size: 0.88rem; }
  .empty {
    color: var(--muted);
    text-align: center;
    padding: 28px 10px;
    font-size: 0.9rem;
  }
  .mini-form {
    display: grid;
    grid-template-columns: 1fr 1fr auto;
    gap: 8px;
    margin-top: 8px;
  }
  .toast {
    position: fixed;
    bottom: 18px;
    right: 18px;
    background: #1e293b;
    border: 1px solid var(--accent2);
    color: var(--text);
    padding: 8px 14px;
    border-radius: 8px;
    font-size: 0.84rem;
    opacity: 0;
    pointer-events: none;
    transition: opacity 0.2s;
  }
  .toast.show { opacity: 1; }
  .hint {
    font-size: 0.76rem;
    color: var(--muted);
    margin-top: 8px;
  }
  kbd {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 0 5px;
    font-family: var(--mono);
    font-size: 0.72rem;
    color: var(--text);
  }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">
      <h1>suzuri-skk</h1>
      <span class="sub">Pure-Rust AVX2+FMA 超低遅延 SKK 変換エンジン</span>
    </div>
    <div class="stats-bar">
      <span class="chip" id="info-model">model: loading...</span>
      <span class="chip" id="info-dict">dict: ...</span>
      <span class="chip fast" id="info-latency">latency: — μs</span>
      <button onclick="reloadModel()" title="学習完了した最新モデル (v7等) へ切替">モデル再読込</button>
    </div>
  </header>

  <div class="grid">
    <!-- 左ペイン: 入力・文脈・ツール -->
    <div style="display:flex; flex-direction:column; gap:14px;">
      <div class="card">
        <h2>
          <span>入力・文脈</span>
          <span style="font-weight:400; font-size:0.76rem;">候補クリック / <kbd>Enter</kbd> で左文脈へ確定＆履歴学習</span>
        </h2>

        <div class="mode-tabs">
          <button class="mode-tab active" id="tab-unified" onclick="setMode('unified')">送りなし（読み一括・全候補展開）</button>
          <button class="mode-tab" id="tab-skk" onclick="setMode('skk')">SKK 送り明示（読み＋送り分離）</button>
        </div>
        <div class="mode-desc" id="mode-desc">
          送りを分けずに <code>とる</code> / <code>かわって</code> / <code>かいてい</code> のように読み全体を入力し、送りあり活用形＋送りなし語の全候補からリランクします。
        </div>

        <label for="global">文書文脈（前の文・トピック、任意）</label>
        <input type="text" id="global" placeholder="例: 昨日の会議で新しいカメラを買いました。" />

        <div style="margin-top:10px;">
          <label for="left">左文脈（カーソル直前までの文章）</label>
          <textarea id="left" placeholder="例: 週末に公園で綺麗な写真を"></textarea>
        </div>

        <div class="row single" id="reading-row">
          <div>
            <label for="reading" id="reading-label">読み（送りを含めて一括入力: 例 `とる`, `ないて`, `かわって`, `かいてい`）</label>
            <input type="text" id="reading" placeholder="例: とる / ないて / かわって / かいてい / たいりょう" autocomplete="off" />
          </div>
          <div id="okuri-wrap" style="display:none;">
            <label for="okuri">送り（SKK 明示）</label>
            <input type="text" id="okuri" placeholder="例: る / いて / わって" autocomplete="off" />
          </div>
        </div>

        <div class="controls">
          <span style="font-size:0.78rem; color:var(--muted);" id="mode-status">全候補展開モード (allow_implicit_okuri=true)</span>
          <div class="btn-row">
            <button onclick="undoCorrection()">訂正Undo</button>
            <button onclick="resetDoc()">文書リセット</button>
            <button onclick="clearInput()">クリア</button>
          </div>
        </div>

        <div class="compose-preview" id="preview">
          <span style="color:var(--muted);">ここに確定文と変換中プレビューが表示されます</span>
        </div>

        <div class="presets">
          <button class="preset-btn" onclick="applyPreset('', '週末に公園で綺麗な写真を', 'とる', 'と', 'る')">写真をとる(撮る)</button>
          <button class="preset-btn" onclick="applyPreset('', '改札を通って電車に', 'のる', 'の', 'る')">電車にのる(乗る)</button>
          <button class="preset-btn" onclick="applyPreset('', '契約書の', 'かいてい', 'かいてい', '')">契約書のかいてい</button>
          <button class="preset-btn" onclick="applyPreset('', '寮を出るには事務室に', 'たいりょう', 'たいりょう', '')">寮…たいりょう(退寮)</button>
          <button class="preset-btn" onclick="applyPreset('', '夜中にベランダで猫がずっと', 'ないて', 'な', 'いて')">猫がないて(鳴いて)</button>
          <button class="preset-btn" onclick="applyPreset('', 'ごめん、明日のシフト', 'かわって', 'か', 'わって')">シフトかわって</button>
          <button class="preset-btn" onclick="applyPreset('', '監査で指摘された事項は', 'きげん', 'きげん', '')">監査…きげん(期限)</button>
          <button class="preset-btn" onclick="applyPreset('', '運動会で全員が', 'こうてい', 'こうてい', '')">運動会…こうてい(校庭)</button>
          <button class="preset-btn" onclick="applyPreset('', 'また海岸では', 'こうちょう', 'こうちょう', '')">海岸…こうちょう(高潮)</button>
          <button class="preset-btn" onclick="applyPreset('', '公衆衛生上の', 'けんち', 'けんち', '')">公衆衛生上のけんち</button>
          <button class="preset-btn" onclick="applyPreset('アコースティックギターを練習している。', '明日のライブで', 'ひく', 'ひ', 'く')">遠距離共起: ギター→弾く</button>
          <button class="preset-btn" onclick="applyPreset('', '週末に友達と', 'おしかつ', 'おしかつ', '')">現代語: おしかつ(推し活)</button>
          <button class="preset-btn" onclick="applyPreset('', '業務に最新の', 'せいせいえーあい', 'せいせいえーあい', '')">AI: 生成AI</button>
          <button class="preset-btn" onclick="applyPreset('', 'ぼっち・ざ・ろっくの', 'ごとうひとり', 'ごとうひとり', '')">キャラ: 後藤ひとり</button>
          <button class="preset-btn" onclick="applyPreset('', '特級呪術師の', 'おっこつゆうた', 'おっこつゆうた', '')">キャラ: 乙骨憂太</button>
          <button class="preset-btn" onclick="applyPreset('', 'リコリコの', 'にしきぎちさと', 'にしきぎちさと', '')">キャラ: 錦木千束</button>
          <button class="preset-btn" onclick="applyPreset('', 'ホロライブの歌姫', 'ほしまちすいせい', 'ほしまちすいせい', '')">VTuber: 星街すいせい</button>
        </div>
        <div class="hint">
          操作: <kbd>↑</kbd><kbd>↓</kbd> で候補選択、<kbd>Enter</kbd> で確定して左文脈に追記（非1位候補を選ぶと<strong>文脈付き訂正記憶</strong>が即座に学習されます）。
        </div>
      </div>

      <div class="card">
        <h2><span>ユーザー辞書へ即時登録</span><span style="font-size:0.75rem; font-weight:400;">登録後すぐ変換に反映</span></h2>
        <div class="mini-form">
          <input type="text" id="ud-reading" placeholder="読み (例: すずり)" />
          <input type="text" id="ud-surface" placeholder="表記 (例: 硯IME)" />
          <button class="primary" onclick="addUserWord()">登録</button>
        </div>
      </div>
    </div>

    <!-- 右ペイン: 候補一覧＆スコア内訳 -->
    <div class="card">
      <h2>
        <span>変換候補</span>
        <span id="cand-count" style="font-family:var(--mono); font-size:0.78rem;">0件</span>
      </h2>
      <div id="cand-list" class="cand-list">
        <div class="empty">左の「読み」欄に入力するか、上のプリセットを押してみてください。</div>
      </div>
    </div>
  </div>
</div>
<div class="toast" id="toast"></div>

<script>
const $ = id => document.getElementById(id);
let mode = 'unified'; // 'unified' = 送りなし読み一括・全候補展開, 'skk' = SKK 送り明示
let lastCands = [];
let selectedIdx = 0;
let timer = null;

function setMode(nextMode) {
  if (nextMode === mode) return;
  if (nextMode === 'unified') {
    // SKK の読み+送りを結合して1つの読みへ
    const ok = $('okuri').value.trim();
    if (ok) {
      $('reading').value = $('reading').value.trim() + ok;
      $('okuri').value = '';
    }
  }
  mode = nextMode;
  $('tab-unified').classList.toggle('active', mode === 'unified');
  $('tab-skk').classList.toggle('active', mode === 'skk');
  $('reading-row').classList.toggle('single', mode === 'unified');
  $('okuri-wrap').style.display = mode === 'skk' ? 'block' : 'none';
  if (mode === 'unified') {
    $('reading-label').textContent = '読み（送りを含めて一括入力: 例 `とる`, `ないて`, `かわって`, `かいてい`）';
    $('mode-desc').innerHTML = '送りを分けずに <code>とる</code> / <code>かわって</code> / <code>かいてい</code> のように読み全体を入力し、送りあり活用形＋送りなし語の全候補からリランクします。';
    $('mode-status').textContent = '全候補展開モード (allow_implicit_okuri=true)';
  } else {
    $('reading-label').textContent = '語幹の読み（例: `と`, `な`, `か` / `おく*り` 記法も可）';
    $('mode-desc').innerHTML = '伝統的 SKK のように語幹（<code>と</code>）と送り（<code>る</code>）を明示分離して候補を絞り込みます。';
    $('mode-status').textContent = 'SKK 送り明示モード (allow_implicit_okuri=false)';
  }
  runConvert();
}

function showToast(msg) {
  const t = $('toast');
  t.textContent = msg;
  t.classList.add('show');
  setTimeout(() => t.classList.remove('show'), 2200);
}

async function fetchInfo() {
  const r = await fetch('/api/info');
  const d = await r.json();
  $('info-model').innerHTML = `model: <strong>${d.model}</strong> (${d.model_mb.toFixed(1)} MB)`;
  $('info-dict').innerHTML = `dict: <strong>${d.dict_entries.toLocaleString()}</strong> / colloc: <strong>${(d.colloc_pairs/1e6).toFixed(1)}M</strong>`;
}

function updatePreview() {
  const left = $('left').value;
  const rd = $('reading').value;
  const ok = $('okuri').value;
  const cur = lastCands[selectedIdx]?.surface || (rd + ok);
  if (!left && !cur) {
    $('preview').innerHTML = '<span style="color:var(--muted);">ここに確定文と変換中プレビューが表示されます</span>';
    return;
  }
  const esc = s => s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
  $('preview').innerHTML = esc(left) + (cur ? `<span class="caret-word">${esc(cur)}</span>` : '');
}

async function runConvert() {
  let rd = $('reading').value.trim();
  let ok = mode === 'skk' ? $('okuri').value.trim() : '';
  // SKK 簡易記法 `おく*り` or `おく/り` はどちらのモードでも自動認識
  const m = rd.match(/^([^*/]+)[*/](.+)$/);
  if (m && !ok) {
    rd = m[1];
    ok = m[2];
  }
  if (!rd) {
    lastCands = [];
    selectedIdx = 0;
    $('cand-count').textContent = '0件';
    $('cand-list').innerHTML = '<div class="empty">読みを入力してください。</div>';
    updatePreview();
    return;
  }
  const payload = {
    left: $('left').value,
    global: $('global').value,
    reading: rd,
    okuri: ok || null,
    allow_implicit: mode === 'unified' && !ok,
    limit: 24
  };
  const r = await fetch('/api/convert', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });
  const d = await r.json();
  lastCands = d.candidates || [];
  selectedIdx = 0;
  $('info-latency').innerHTML = `latency: <strong>${d.latency_us.toFixed(1)} μs</strong> (${(d.latency_us/1000).toFixed(3)} ms)`;
  $('cand-count').textContent = `${lastCands.length} / ${d.total_candidates}件`;
  renderCandidates();
  updatePreview();
}

function renderCandidates() {
  const box = $('cand-list');
  if (!lastCands.length) {
    box.innerHTML = '<div class="empty">候補が見つかりませんでした。</div>';
    return;
  }
  const esc = s => String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
  box.innerHTML = lastCands.map((c, idx) => {
    const tags = [];
    if (c.colloc_near > 0.05) tags.push(`<span class="tag colloc">近共起 ${c.colloc_near.toFixed(2)}</span>`);
    else if (c.colloc_max > 0.05) tags.push(`<span class="tag colloc">遠共起 ${c.colloc_max.toFixed(2)}</span>`);
    if (c.sem_sim > 0.18) tags.push(`<span class="tag colloc">Ruri意味 ${c.sem_sim.toFixed(2)}</span>`);
    if (c.joined_uni > 0.05) tags.push(`<span class="tag joined">結合語 ${c.joined_uni.toFixed(2)}</span>`);
    if (c.left_bi > 0.05) tags.push(`<span class="tag bi">Bigram ${c.left_bi.toFixed(2)}</span>`);
    if (c.kanji_reuse > 0.01) tags.push(`<span class="tag kanji">漢字再出 ${c.kanji_reuse.toFixed(2)}</span>`);
    if (c.mru > 0.01) tags.push(`<span class="tag hist">MRU ${c.mru.toFixed(2)}</span>`);
    if (c.doc_repeat > 0.01) tags.push(`<span class="tag hist">文書再出</span>`);
    if (Math.abs(c.correction) > 0.01) tags.push(`<span class="tag hist">訂正記憶 ${c.correction > 0 ? '+' : ''}${c.correction.toFixed(2)}</span>`);
    if (c.source === 'UserDict') tags.push(`<span class="tag hist">ユーザー辞書</span>`);
    if (c.surf_freq > 0.01) tags.push(`<span class="tag">頻度 ${c.surf_freq.toFixed(2)}</span>`);

    const cls = ['cand', idx === 0 ? 'top1' : '', idx === selectedIdx ? 'selected' : ''].join(' ');
    return `
      <div class="${cls}" onclick="commitCandidate(${idx})">
        <div class="rank">${idx + 1}</div>
        <div>
          <div class="surf-row">
            <span class="surf">${esc(c.surface)}</span>
            ${c.annotation ? `<span class="ann">${esc(c.annotation)}</span>` : ''}
          </div>
          <div class="tags">${tags.join('')}</div>
        </div>
        <div class="score">
          <strong>${c.total_score.toFixed(2)}</strong>
          <span>NN ${c.neural_score.toFixed(2)}</span>
        </div>
      </div>
    `;
  }).join('');
}

async function commitCandidate(idx) {
  const c = lastCands[idx];
  if (!c) return;
  let rd = $('reading').value.trim();
  let ok = mode === 'skk' ? $('okuri').value.trim() : '';
  const m = rd.match(/^([^*/]+)[*/](.+)$/);
  if (m && !ok) { rd = m[1]; ok = m[2]; }

  await fetch('/api/commit', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      left: $('left').value,
      reading: rd,
      okuri: ok || null,
      chosen: c.surface,
      top_predicted: lastCands[0]?.surface || null
    })
  });
  $('left').value += c.surface;
  $('reading').value = '';
  $('okuri').value = '';
  const corrected = idx > 0 ? '（文脈付き訂正記憶に登録！）' : '';
  showToast(`確定: 「${c.surface}」 ${corrected}`);
  lastCands = [];
  selectedIdx = 0;
  $('cand-list').innerHTML = '<div class="empty">確定しました。続けて次の「読み」を入力できます。</div>';
  $('cand-count').textContent = '0件';
  updatePreview();
  $('reading').focus();
}

function scheduleConvert() {
  clearTimeout(timer);
  timer = setTimeout(runConvert, 20);
}

function applyPreset(global, left, fullRd, skkStem, skkOk) {
  $('global').value = global;
  $('left').value = left;
  if (mode === 'unified') {
    $('reading').value = fullRd;
    $('okuri').value = '';
  } else {
    $('reading').value = skkStem;
    $('okuri').value = skkOk;
  }
  runConvert();
  $('reading').focus();
}

function clearInput() {
  $('reading').value = '';
  $('okuri').value = '';
  runConvert();
  $('reading').focus();
}

async function undoCorrection() {
  const r = await fetch('/api/undo', { method: 'POST' });
  const d = await r.json();
  showToast(d.undone ? '直前の訂正記憶を取り消しました' : '取り消す訂正記憶はありません');
  runConvert();
}

async function resetDoc() {
  await fetch('/api/reset-doc', { method: 'POST' });
  showToast('文書内再出キャッシュをリセットしました');
  runConvert();
}

async function addUserWord() {
  const reading = $('ud-reading').value.trim();
  const surface = $('ud-surface').value.trim();
  if (!reading || !surface) return;
  await fetch('/api/user-word', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ reading, surface })
  });
  showToast(`ユーザー辞書に登録: ${reading} → ${surface}`);
  $('reading').value = reading;
  $('okuri').value = '';
  runConvert();
}

async function reloadModel() {
  const r = await fetch('/api/reload-model', { method: 'POST' });
  const d = await r.json();
  if (d.ok) {
    showToast(`モデルを再読込しました: ${d.model}`);
    await fetchInfo();
    runConvert();
  } else {
    showToast('モデルの再読込に失敗しました');
  }
}

['global', 'left', 'reading', 'okuri'].forEach(id => {
  $(id).addEventListener('input', scheduleConvert);
});

['reading', 'okuri'].forEach(id => {
  $(id).addEventListener('keydown', e => {
    if (!lastCands.length) return;
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      selectedIdx = (selectedIdx + 1) % lastCands.length;
      renderCandidates();
      updatePreview();
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      selectedIdx = (selectedIdx - 1 + lastCands.length) % lastCands.length;
      renderCandidates();
      updatePreview();
    } else if (e.key === 'Enter' && !e.isComposing) {
      e.preventDefault();
      commitCandidate(selectedIdx);
    }
  });
});

fetchInfo();
applyPreset('', '週末に公園で綺麗な写真を', 'とる', 'と', 'る');
</script>
</body>
</html>
"##;
