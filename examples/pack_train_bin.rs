//! 12スレッド並列 Pure-Rust ハード負例マイニング付きパッカー (`SZTR0004` for `SZSK0006`)。
//!
//! - `SZSK0006` のゼロアロケーション特徴抽出と 100% ビット一致。
//! - 近距離/遠距離分離 PPMI (`near_max_pmi`, `max_pmi`, `top3_sum_pmi`) を含む 26 次元メタデータを格納。
//! - `--teacher-out <jsonl>` 指定時、特に難しい上位例（統計誤答またはマージン小）を
//!   Modal 日本語 LLM 教師蒸留用のコンパクト JSONL（`ex_idx, left, cands`）として同時出力する。
//! - `--teacher-all` は曖昧さによる選別を行わず、`--max-teacher` 件まで出力する。
//! - `--runtime-funnel`: keep exactly the candidates `SuzuriSkkEngine` sends to the reranker
//!   (statistical Top-`max-train-cands`, no document-repeat feature); rows whose answer
//!   falls outside them are dropped.
//! - `--model <szsk> --scores-out <bin>`: also write the Rust reranker's score (f32 LE) of
//!   every packed candidate.

use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use suzuri_skk::colloc::{CollocScore, CollocTable};
use suzuri_skk::dict::{CandidateKind, CandidateSource};
use suzuri_skk::features::{
    KanjiReuseCache, LEFT_MORPH_DIM, LeftMorphFeatures, NUM_CTX_SLOTS,
    extract_candidate_features_stack, extract_query_features_stack,
    is_hiragana_only, is_kanji_only, is_katakana_only, is_symbol_only,
};
use suzuri_skk::freq::LeftTailCache;
use suzuri_skk::model::NeuralReranker;
use suzuri_skk::sem::SemScore;
use suzuri_skk::SkkDict;

const MAGIC: &[u8; 8] = b"SZTR0006";
const MAGIC_SZTR8: &[u8; 8] = b"SZTR0008";
const NUM_Q_BAGS: usize = NUM_CTX_SLOTS + 1; // 9
const META_DIM: usize = 34;
const BILINGUAL_META_DIM: usize = 6;
const RICH_META_DIM: usize = META_DIM + BILINGUAL_META_DIM + LEFT_MORPH_DIM;

struct PackedExample {
    q_bag_lens: [u16; NUM_Q_BAGS],
    q_ids: Vec<u32>,
    cand_count: u8,
    target: u8,
    c_bag_lens: Vec<u16>,
    c_ids: Vec<u32>,
    c_meta: Vec<f32>,
    /// LLM 教師蒸留対象フラグ＋元テキスト（必要な例のみ保持して省メモリ化）
    teacher_payload: Option<(String, Vec<String>)>,
    scores: Vec<f32>,
}

#[derive(Clone, Copy)]
enum TeacherSelection {
    None,
    Ambiguous,
    All,
}

impl TeacherSelection {
    fn includes(self, left: &str, candidate_count: usize, margin: f32) -> bool {
        match self {
            Self::None => false,
            Self::Ambiguous => left.chars().count() >= 4 && candidate_count >= 3 && margin < 2.4,
            Self::All => true,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn pack_one(
    dict: &SkkDict,
    gctx: &str,
    left: &str,
    reading: &str,
    okuri: Option<&str>,
    allow_implicit: bool,
    answer: &str,
    ctx_buckets: usize,
    cand_buckets: usize,
    max_dict_cands: usize,
    max_train_cands: usize,
    hard_mine: bool,
    rich_left_context: bool,
    teacher: TeacherSelection,
    seed: usize,
    runtime_funnel: bool,
    model: Option<&NeuralReranker>,
) -> Option<PackedExample> {
    let mut cands = dict.generate_candidates(reading, okuri, allow_implicit, max_dict_cands);
    if cands.len() < 2 {
        return None;
    }
    let gold_pos = cands.iter().position(|c| c.surface == answer)?;

    let g_slice: Vec<&str> = if gctx.is_empty() { vec![] } else { vec![gctx] };
    let cues = if !dict.colloc.is_empty() || !dict.sem.is_empty() {
        CollocTable::extract_left_cues(left, &g_slice)
    } else {
        Default::default()
    };

    let left_tails = LeftTailCache::new(left);
    let mut base_scores: Vec<(usize, f32)> = cands
        .iter()
        .enumerate()
        .map(|(idx, c)| {
            let st = dict.freq.candidate_stats_cached(&left_tails, &c.surface, &c.stem);
            let cl = if cues.len > 0 {
                dict.colloc.score_candidate(&cues, &c.surface, &c.stem)
            } else {
                CollocScore::default()
            };
            let sym_pen = if is_symbol_only(&c.surface) { -1.2 } else { 0.0 };
            let sc = 1.8 * st.surf_freq
                + 0.25 * st.stem_freq
                + 1.3 * st.left_bi
                + 1.5 * st.joined_uni
                + 1.8 * cl.near_max_pmi
                + 1.6 * cl.max_pmi
                + 1.0 * cl.top3_sum_pmi
                + 0.65 * c.dict_prior
                + sym_pen;
            (idx, sc)
        })
        .collect();
    base_scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let margin = base_scores[0].1 - base_scores[1].1;

    // 入力特徴のみに基づく中立フィルタ（gold_pos を見ないため事前確率バイアスがゼロ！）
    if hard_mine {
        let is_ambig = margin < 2.5 || cands.len() >= 4 || okuri.is_some();
        if !is_ambig && (seed % 2 != 0) {
            return None;
        }
    }

    if runtime_funnel {
        cands = base_scores
            .iter()
            .take(max_train_cands)
            .map(|&(idx, _)| cands[idx].clone())
            .collect();
    } else if cands.len() > max_train_cands {
        // 推論ファネル (Top-24) と整合するよう、正解 + 上位 18 + 下位テイル負例最大 6 件を保持
        let head_limit = max_train_cands.saturating_sub(6).max(1);
        let mut keep_indices: Vec<usize> = Vec::with_capacity(max_train_cands);
        keep_indices.push(gold_pos);

        let mut tail_pool: Vec<usize> = Vec::new();
        for &(idx, _) in &base_scores {
            if idx == gold_pos {
                continue;
            }
            if keep_indices.len() < head_limit {
                keep_indices.push(idx);
            } else {
                tail_pool.push(idx);
            }
        }
        if !tail_pool.is_empty() {
            let need = max_train_cands.saturating_sub(keep_indices.len());
            let step = (tail_pool.len() / need.max(1)).max(1);
            let start = seed % tail_pool.len();
            for j in 0..need.min(tail_pool.len()) {
                let pick = tail_pool[(start + j * step) % tail_pool.len()];
                if !keep_indices.contains(&pick) {
                    keep_indices.push(pick);
                }
            }
        }
        keep_indices.sort_unstable();
        let mut filtered = Vec::with_capacity(keep_indices.len());
        for idx in keep_indices {
            filtered.push(cands[idx].clone());
        }
        cands = filtered;
    }

    let target = cands.iter().position(|c| c.surface == answer)? as u8;
    let k = cands.len();

    let qf = extract_query_features_stack(left, &g_slice, reading, okuri, ctx_buckets);
    let left_morph = rich_left_context.then(|| LeftMorphFeatures::new(left));
    let mut q_bag_lens = [0u16; NUM_Q_BAGS];
    let mut q_ids = Vec::with_capacity(140);
    for z in 0..NUM_CTX_SLOTS {
        let len = qf.slot_lens[z];
        q_bag_lens[z] = len as u16;
        q_ids.extend_from_slice(&qf.slot_ids[z][..len]);
    }
    q_bag_lens[NUM_CTX_SLOTS] = qf.rd_len as u16;
    q_ids.extend_from_slice(&qf.rd_ids[..qf.rd_len]);

    let stats: Vec<_> = cands
        .iter()
        .map(|c| dict.freq.candidate_stats_cached(&left_tails, &c.surface, &c.stem))
        .collect();
    let collocs: Vec<_> = cands
        .iter()
        .map(|c| {
            if cues.len > 0 && !dict.colloc.is_empty() {
                dict.colloc.score_candidate(&cues, &c.surface, &c.stem)
            } else {
                CollocScore::default()
            }
        })
        .collect();
    let sems: Vec<_> = if cues.len > 0 && !dict.sem.is_empty() {
        let sem_cache = dict.sem.prepare_query(&cues);
        cands
            .iter()
            .map(|c| dict.sem.score_candidate(&sem_cache, &c.surface, &c.stem))
            .collect()
    } else {
        vec![SemScore::default(); cands.len()]
    };
    let kanji_cache = KanjiReuseCache::new(left, &g_slice);

    let max_sf = stats.iter().map(|s| s.surf_freq).fold(0.0f32, f32::max);
    let max_bi = stats.iter().map(|s| s.left_bi).fold(0.0f32, f32::max);
    let max_ju = stats.iter().map(|s| s.joined_uni).fold(0.0f32, f32::max);
    let max_cn = collocs.iter().map(|c| c.near_max_pmi).fold(0.0f32, f32::max);
    let max_cm = collocs.iter().map(|c| c.max_pmi).fold(0.0f32, f32::max);
    let max_cs = collocs.iter().map(|c| c.top3_sum_pmi).fold(0.0f32, f32::max);
    let max_sn = sems.iter().map(|s| s.near_max).fold(f32::NEG_INFINITY, f32::max);
    let max_sa = sems.iter().map(|s| s.any_max).fold(f32::NEG_INFINITY, f32::max);
    let max_sm = sems.iter().map(|s| s.ctx_mean).fold(f32::NEG_INFINITY, f32::max);

    let mut c_bag_lens = Vec::with_capacity(k);
    let mut c_ids = Vec::with_capacity(k * 14);
    let mut c_meta = Vec::with_capacity(k * if rich_left_context { RICH_META_DIM } else { META_DIM });
    let mut cid_buf = [0u32; 40];

    for (((c, st), cl), sm) in cands.iter().zip(&stats).zip(&collocs).zip(&sems) {
        let clen = extract_candidate_features_stack(c, cand_buckets, &mut cid_buf);
        c_bag_lens.push(clen as u16);
        c_ids.extend_from_slice(&cid_buf[..clen]);

        let surf_len = (c.surface.chars().count().min(12) as f32) / 12.0;
        let doc_rep = if !runtime_funnel
            && c.surface.chars().count() >= 2
            && (left.contains(&c.surface) || (!gctx.is_empty() && gctx.contains(&c.surface)))
        {
            0.85
        } else {
            0.0
        };
        let (kr_near, kr_doc) = kanji_cache.score(&c.surface);
        // Exact match to SZSK0008 fusion features indices 12..46 (34 floats)
        let meta = [
            c.dict_prior,
            st.surf_freq,
            st.surf_freq - max_sf,
            st.stem_freq,
            st.left_bi,
            st.left_bi - max_bi,
            st.joined_uni,
            st.joined_uni - max_ju,
            cl.near_max_pmi,
            cl.near_max_pmi - max_cn,
            cl.max_pmi,
            cl.max_pmi - max_cm,
            cl.top3_sum_pmi,
            cl.top3_sum_pmi - max_cs,
            if c.kind == CandidateKind::OkuriAri { 1.0 } else { 0.0 },
            if c.is_explicit_okuri { 1.0 } else { 0.0 },
            if c.kind == CandidateKind::SingleKanji { 1.0 } else { 0.0 },
            if c.kind == CandidateKind::ProperNoun { 1.0 } else { 0.0 },
            if c.kind == CandidateKind::KanaFallback { 1.0 } else { 0.0 },
            if is_symbol_only(&c.surface) { 1.0 } else { 0.0 },
            if is_katakana_only(&c.surface) { 1.0 } else { 0.0 },
            if is_kanji_only(&c.surface) { 1.0 } else { 0.0 },
            if is_hiragana_only(&c.surface) { 1.0 } else { 0.0 },
            surf_len,
            0.5 * doc_rep,
            if c.source == CandidateSource::UserDict { 1.0 } else { 0.0 },
            kr_near,
            kr_doc,
            sm.near_max,
            if max_sn.is_finite() { sm.near_max - max_sn } else { 0.0 },
            sm.any_max,
            if max_sa.is_finite() { sm.any_max - max_sa } else { 0.0 },
            sm.ctx_mean,
            if max_sm.is_finite() { sm.ctx_mean - max_sm } else { 0.0 },
        ];
        c_meta.extend_from_slice(&meta);
        if let Some(left_morph) = &left_morph {
            c_meta.extend_from_slice(&[0.0; BILINGUAL_META_DIM]);
            c_meta.extend_from_slice(&left_morph.candidate_features(c));
        }
    }

    let scores = model.map_or_else(Vec::new, |m| {
        m.score_candidates(left, &g_slice, reading, okuri, &cands, &stats, &collocs, &sems, &[])
    });

    // LLM 教師蒸留用: 入力側の曖昧さ（gold を見ない！）のみで選別 → 事前確率バイアスゼロ！
    let teacher_payload = if teacher.includes(left, k, margin) {
        let ctx_text = if gctx.is_empty() {
            left.to_string()
        } else {
            let g_tail: String = gctx
                .chars()
                .rev()
                .take(40)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
            format!("{g_tail}{left}")
        };
        let l_tail: String = ctx_text
            .chars()
            .rev()
            .take(80)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        let surfs: Vec<String> = cands.iter().map(|c| c.surface.clone()).collect();
        Some((l_tail, surfs))
    } else {
        None
    };

    Some(PackedExample {
        q_bag_lens,
        q_ids,
        cand_count: k as u8,
        target,
        c_bag_lens,
        c_ids,
        c_meta,
        teacher_payload,
        scores,
    })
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

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut dict_path: Option<PathBuf> = None;
    let mut extra_dict_path: Option<PathBuf> = None;
    let mut freq_path: Option<PathBuf> = None;
    let mut colloc_path: Option<PathBuf> = None;
    let mut sem_path: Option<PathBuf> = None;
    let mut in_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut teacher_out_path: Option<PathBuf> = None;
    let mut teacher_all = false;
    let mut max_teacher_examples: usize = 250_000;
    let mut ctx_buckets = None;
    let mut cand_buckets = None;
    let max_dict_cands: usize = 48;
    let mut max_train_cands: usize = 24;
    let mut max_examples: usize = 2_600_000;
    let mut hard_mine = false;
    let mut runtime_funnel = false;
    let mut model_path: Option<PathBuf> = None;
    let mut scores_out_path: Option<PathBuf> = None;
    let mut rich_left_context = false;
    let mut threads: usize = 10;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--dict" => { i += 1; dict_path = args.get(i).map(PathBuf::from); }
            "--extra-dict" => { i += 1; extra_dict_path = args.get(i).map(PathBuf::from); }
            "--freq" => { i += 1; freq_path = args.get(i).map(PathBuf::from); }
            "--colloc" => { i += 1; colloc_path = args.get(i).map(PathBuf::from); }
            "--sem" => { i += 1; sem_path = args.get(i).map(PathBuf::from); }
            "--in" => { i += 1; in_path = args.get(i).map(PathBuf::from); }
            "--out" => { i += 1; out_path = args.get(i).map(PathBuf::from); }
            "--teacher-out" => { i += 1; teacher_out_path = args.get(i).map(PathBuf::from); }
            "--teacher-all" => { teacher_all = true; }
            "--max-teacher" => { i += 1; if let Some(v) = args.get(i).and_then(|s| s.parse().ok()) { max_teacher_examples = v; } }
            "--ctx-buckets" => { i += 1; if let Some(v) = args.get(i).and_then(|s| s.parse().ok()) { ctx_buckets = Some(v); } }
            "--cand-buckets" => { i += 1; if let Some(v) = args.get(i).and_then(|s| s.parse().ok()) { cand_buckets = Some(v); } }
            "--max-train-cands" => { i += 1; if let Some(v) = args.get(i).and_then(|s| s.parse().ok()) { max_train_cands = v; } }
            "--max-examples" => { i += 1; if let Some(v) = args.get(i).and_then(|s| s.parse().ok()) { max_examples = v; } }
            "--hard-mine" => { hard_mine = true; }
            "--runtime-funnel" => { runtime_funnel = true; }
            "--model" => { i += 1; model_path = args.get(i).map(PathBuf::from); }
            "--scores-out" => { i += 1; scores_out_path = args.get(i).map(PathBuf::from); }
            "--v10" => { rich_left_context = true; }
            "--threads" => { i += 1; if let Some(v) = args.get(i).and_then(|s| s.parse().ok()) { threads = v; } }
            _ => {}
        }
        i += 1;
    }

    let model = model_path.map(|p| Arc::new(NeuralReranker::load(&p).expect("load model")));
    let default_buckets = if rich_left_context { 262_144 } else { 131_072 };
    let ctx_buckets = ctx_buckets
        .unwrap_or_else(|| model.as_ref().map_or(default_buckets, |m| m.ctx_buckets));
    let cand_buckets = cand_buckets
        .unwrap_or_else(|| model.as_ref().map_or(default_buckets, |m| m.cand_buckets));
    if let Some(m) = &model {
        assert_eq!(
            (ctx_buckets, cand_buckets),
            (m.ctx_buckets, m.cand_buckets),
            "--ctx-buckets/--cand-buckets must match --model"
        );
    }
    let t0 = Instant::now();
    let mut dict = SkkDict::load_auto(&dict_path.expect("--dict required")).expect("load dict");
    if let Some(ref ep) = extra_dict_path {
        let _ = dict.load_extra_skk(ep).expect("load extra dict");
    }
    if let Some(ref fp) = freq_path {
        let _ = dict.load_freq_szng(fp).expect("load freq");
    }
    if let Some(ref cp) = colloc_path {
        let n = dict.load_colloc_szcl(cp).expect("load colloc");
        println!("Loaded colloc ({n} pairs)");
    }
    if let Some(ref sp) = sem_path {
        let n = dict.load_sem_szsm(sp).expect("load sem");
        println!("Loaded sem ({n} terms, dim={})", dict.sem.dim());
    }
    let dict = Arc::new(dict);

    let fin = File::open(in_path.expect("--in required")).expect("open in");
    let lines: Vec<String> = BufReader::new(fin)
        .lines()
        .map_while(Result::ok)
        .collect();
    println!("Read {} TSV lines in {:.1}s", lines.len(), t0.elapsed().as_secs_f64());

    let teacher = match (teacher_out_path.is_some(), teacher_all) {
        (false, _) => TeacherSelection::None,
        (true, false) => TeacherSelection::Ambiguous,
        (true, true) => TeacherSelection::All,
    };
    let chunk_size = (lines.len() / threads.max(1)).max(1);
    let mut all_packed: Vec<PackedExample> = Vec::with_capacity(max_examples.min(lines.len()));

    thread::scope(|s| {
        let mut handles = Vec::new();
        for (cidx, chunk) in lines.chunks(chunk_size).enumerate() {
            let dict_ref = Arc::clone(&dict);
            let model = model.clone();
            handles.push(s.spawn(move || {
                let mut local = Vec::with_capacity(chunk.len() / 2);
                for (row_idx, line) in chunk.iter().enumerate() {
                    let seed = cidx * 1_000_003 + row_idx;
                    let mut parts = line.split('\t');
                    let gctx = parts.next().unwrap_or("");
                    let left = parts.next().unwrap_or("");
                    let reading = parts.next().unwrap_or("");
                    let skk_reading = parts.next().unwrap_or("");
                    let okuri = parts.next().unwrap_or("");
                    let answer = parts.next().unwrap_or("");
                    if reading.is_empty() || answer.is_empty() {
                        continue;
                    }
                    if !okuri.is_empty() {
                        if let Some(ex) = pack_one(
                            &dict_ref,
                            gctx,
                            left,
                            skk_reading,
                            Some(okuri),
                            false,
                            answer,
                            ctx_buckets,
                            cand_buckets,
                            max_dict_cands,
                            max_train_cands,
                            hard_mine,
                            rich_left_context,
                            teacher,
                            seed,
                            runtime_funnel,
                            model.as_deref(),
                        ) {
                            local.push(ex);
                        }
                        if let Some(ex) = pack_one(
                            &dict_ref,
                            gctx,
                            left,
                            reading,
                            None,
                            true,
                            answer,
                            ctx_buckets,
                            cand_buckets,
                            max_dict_cands,
                            max_train_cands,
                            hard_mine,
                            rich_left_context,
                            match teacher {
                                TeacherSelection::All => TeacherSelection::All,
                                _ => TeacherSelection::None,
                            },
                            seed.wrapping_add(17),
                            runtime_funnel,
                            model.as_deref(),
                        ) {
                            local.push(ex);
                        }
                    } else {
                        let allow_imp = runtime_funnel || row_idx % 2 == 0;
                        if let Some(ex) = pack_one(
                            &dict_ref,
                            gctx,
                            left,
                            reading,
                            None,
                            allow_imp,
                            answer,
                            ctx_buckets,
                            cand_buckets,
                            max_dict_cands,
                            max_train_cands,
                            hard_mine,
                            rich_left_context,
                            teacher,
                            seed,
                            runtime_funnel,
                            model.as_deref(),
                        ) {
                            local.push(ex);
                        }
                    }
                }
                local
            }));
        }
        for h in handles {
            all_packed.extend(h.join().expect("worker panic"));
        }
    });

    if all_packed.len() > max_examples {
        all_packed.truncate(max_examples);
    }

    // LLM 教師蒸留用 JSONL を書き出し（元の all_packed インデックス `idx` を厳密紐付け）
    if let Some(ref tp) = teacher_out_path {
        if let Some(parent) = tp.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let mut tw = BufWriter::new(File::create(tp).expect("create teacher out"));
        let mut t_written = 0usize;
        for (ex_idx, e) in all_packed.iter().enumerate() {
            if t_written >= max_teacher_examples {
                break;
            }
            if let Some((ref left, ref surfs)) = e.teacher_payload {
                write!(tw, "{{\"i\":{ex_idx},\"t\":{},\"l\":", e.target).unwrap();
                write_json_str(&mut tw, left);
                write!(tw, ",\"c\":[").unwrap();
                for (ci, s) in surfs.iter().enumerate() {
                    if ci > 0 {
                        tw.write_all(b",").unwrap();
                    }
                    write_json_str(&mut tw, s);
                }
                writeln!(tw, "]}}").unwrap();
                t_written += 1;
            }
        }
        tw.flush().unwrap();
        println!("Wrote {} hard examples for LLM Teacher distillation -> {}", t_written, tp.display());
    }

    let num_examples = all_packed.len() as u32;
    let total_q_ids: u64 = all_packed.iter().map(|e| e.q_ids.len() as u64).sum();
    let total_cands: u64 = all_packed.iter().map(|e| e.cand_count as u64).sum();
    let total_c_ids: u64 = all_packed.iter().map(|e| e.c_ids.len() as u64).sum();

    println!(
        "Packed {} examples (hard_mine={}, total_cands={}, avg K={:.2}) in {:.1}s",
        num_examples,
        hard_mine,
        total_cands,
        total_cands as f64 / num_examples.max(1) as f64,
        t0.elapsed().as_secs_f64()
    );

    if let Some(ref sp) = scores_out_path {
        let mut sw = BufWriter::new(File::create(sp).expect("create scores out"));
        for score in all_packed.iter().flat_map(|e| &e.scores) {
            sw.write_all(&score.to_le_bytes()).unwrap();
        }
        sw.flush().unwrap();
    }

    let out_path = out_path.expect("--out required");
    if let Some(parent) = out_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let mut w = BufWriter::new(File::create(&out_path).expect("create out"));
    w.write_all(if rich_left_context { MAGIC_SZTR8 } else { MAGIC }).unwrap();
    w.write_all(&num_examples.to_le_bytes()).unwrap();
    w.write_all(&(ctx_buckets as u32).to_le_bytes()).unwrap();
    w.write_all(&(cand_buckets as u32).to_le_bytes()).unwrap();
    w.write_all(&total_q_ids.to_le_bytes()).unwrap();
    w.write_all(&total_cands.to_le_bytes()).unwrap();
    w.write_all(&total_c_ids.to_le_bytes()).unwrap();

    for e in &all_packed {
        for &l in &e.q_bag_lens {
            w.write_all(&l.to_le_bytes()).unwrap();
        }
    }
    for e in &all_packed {
        for &id in &e.q_ids {
            w.write_all(&id.to_le_bytes()).unwrap();
        }
    }
    for e in &all_packed {
        w.write_all(&[e.cand_count]).unwrap();
    }
    for e in &all_packed {
        w.write_all(&[e.target]).unwrap();
    }
    for e in &all_packed {
        for &l in &e.c_bag_lens {
            w.write_all(&l.to_le_bytes()).unwrap();
        }
    }
    for e in &all_packed {
        for &id in &e.c_ids {
            w.write_all(&id.to_le_bytes()).unwrap();
        }
    }
    for e in &all_packed {
        for &v in &e.c_meta {
            w.write_all(&v.to_le_bytes()).unwrap();
        }
    }
    w.flush().unwrap();

    let sz_mb = std::fs::metadata(&out_path).unwrap().len() as f64 / (1024.0 * 1024.0);
    println!("Wrote {} ({:.1} MB) in {:.1}s", out_path.display(), sz_mb, t0.elapsed().as_secs_f64());
}

#[cfg(test)]
mod tests {
    use super::TeacherSelection;

    #[test]
    fn teacher_selection_preserves_legacy_filter_unless_all_requested() {
        assert!(!TeacherSelection::None.includes("今日はね", 3, 1.0));
        assert!(TeacherSelection::Ambiguous.includes("今日はね", 3, 1.0));
        assert!(!TeacherSelection::Ambiguous.includes("", 3, 1.0));
        assert!(!TeacherSelection::Ambiguous.includes("今日はね", 2, 1.0));
        assert!(!TeacherSelection::Ambiguous.includes("今日はね", 3, 2.4));
        assert!(TeacherSelection::All.includes("", 2, 2.4));
    }
}
