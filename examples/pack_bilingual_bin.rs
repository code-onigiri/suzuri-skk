//! Pack `bilingual_train_v10.jsonl` / `bilingual_val_v10.jsonl` into `SZTR0007` (`META_DIM = 40`)
//! using the EXACT `SuzuriSkkEngine` + `EnglishLexicon` + `SZSK0009` feature pipeline!

use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

use suzuri_skk::colloc::{CollocScore, CollocTable};
use suzuri_skk::dict::{Candidate, CandidateKind, CandidateSource, SkkDict};
use suzuri_skk::english::EnglishLexicon;
use suzuri_skk::features::{
    KanjiReuseCache, LeftMorphFeatures, NUM_CTX_SLOTS, extract_candidate_features_stack,
    extract_query_features_stack,
    is_hiragana_only, is_kanji_only, is_katakana_only, is_symbol_only,
};
use suzuri_skk::freq::{FreqTable, LeftTailCache};
use suzuri_skk::model::{is_canonical_or_mixed_case, left_has_ascii_cue, left_has_katakana_cue};
use suzuri_skk::sem::{SemScore, SemTable};

const MAGIC_SZTR7: &[u8; 8] = b"SZTR0007";
const MAGIC_SZTR8: &[u8; 8] = b"SZTR0008";
const META_DIM: usize = 40; // 34 (SZSK0008) + 6 (bilingual)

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

fn is_romaji_broken_reading(reading: &str) -> bool {
    reading.chars().any(|c| c.is_ascii_alphabetic())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut dict_path = PathBuf::from("dicts/merged_v8_modern.szdk");
    let mut freq_path = PathBuf::from("../suzuri-nn/artifacts/skk_dicts/ngram_v7.szng");
    let mut colloc_path = PathBuf::from("artifacts/colloc_v4.szcl");
    let mut sem_path = PathBuf::from("artifacts/sem_ruri_v1.szsm");
    let mut english_path = PathBuf::from("dicts/english_v1.tsv");
    let mut in_path = PathBuf::from("artifacts/data/bilingual_train_v10.jsonl");
    let mut out_path = None;
    let ctx_buckets: usize = 262_144;
    let cand_buckets: usize = 262_144;
    let max_train_cands: usize = 24;
    let mut rich_left_context = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--dict" => { i += 1; if let Some(v) = args.get(i) { dict_path = PathBuf::from(v); } }
            "--freq" => { i += 1; if let Some(v) = args.get(i) { freq_path = PathBuf::from(v); } }
            "--colloc" => { i += 1; if let Some(v) = args.get(i) { colloc_path = PathBuf::from(v); } }
            "--sem" => { i += 1; if let Some(v) = args.get(i) { sem_path = PathBuf::from(v); } }
            "--english" => { i += 1; if let Some(v) = args.get(i) { english_path = PathBuf::from(v); } }
            "--in" => { i += 1; if let Some(v) = args.get(i) { in_path = PathBuf::from(v); } }
            "--out" => { i += 1; out_path = args.get(i).map(PathBuf::from).or(out_path); }
            "--v10" => { rich_left_context = true; }
            _ => {}
        }
        i += 1;
    }

    let out_path = out_path.unwrap_or_else(|| PathBuf::from(if rich_left_context {
        "artifacts/data/train_bilingual_v12.sztr"
    } else {
        "artifacts/data/train_bilingual_v10.sztr"
    }));
    let t0 = Instant::now();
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
    println!(
        "Loaded dict+freq+colloc+sem+english ({} EN words) in {:.2}s",
        dict.english.len(),
        t0.elapsed().as_secs_f64()
    );

    let mut q_bag_lens_all: Vec<u16> = Vec::new();
    let mut q_ids_all: Vec<u32> = Vec::new();
    let mut cand_counts_all: Vec<u8> = Vec::new();
    let mut targets_all: Vec<u8> = Vec::new();
    let mut c_bag_lens_all: Vec<u16> = Vec::new();
    let mut c_ids_all: Vec<u32> = Vec::new();
    let mut c_meta_all: Vec<f32> = Vec::new();

    let mut total_in = 0usize;
    let mut kept = 0usize;
    let mut skipped_no_gold = 0usize;

    let f = File::open(&in_path).expect("open input jsonl");
    for line in BufReader::new(f).lines().map_while(Result::ok) {
        if line.trim().is_empty() {
            continue;
        }
        total_in += 1;
        let Some(left) = extract_json_str(&line, "left_context") else { continue };
        let Some(raw) = extract_json_str(&line, "raw_ascii") else { continue };
        let Some(reading) = extract_json_str(&line, "reading") else { continue };
        let Some(answer) = extract_json_str(&line, "answer") else { continue };

        let romaji_broken = is_romaji_broken_reading(&reading);
        let started_upper = answer.chars().next().is_some_and(|c| c.is_ascii_uppercase());

        // Generate combined Japanese + English candidate pool identically to runtime!
        let mut cands: Vec<Candidate> = if !romaji_broken {
            dict.generate_candidates(&reading, None, true, 16)
        } else {
            Vec::new()
        };
        let en_cands = dict.english.generate_candidates(
            &raw,
            romaji_broken,
            false,
            started_upper,
            true,
            true,
        );
        for ec in en_cands {
            if !cands.iter().any(|c| c.surface == ec.surface) {
                cands.push(ec);
            }
        }
        if cands.len() < 2 {
            skipped_no_gold += 1;
            continue;
        }
        let Some(gold_pos) = cands.iter().position(|c| c.surface == answer) else {
            skipped_no_gold += 1;
            continue;
        };

        if cands.len() > max_train_cands {
            let gold = cands.remove(gold_pos);
            cands.truncate(max_train_cands - 1);
            cands.insert(0, gold);
        }
        let target = cands.iter().position(|c| c.surface == answer).unwrap() as u8;
        let k = cands.len();

        let qf = extract_query_features_stack(&left, &[], &reading, None, ctx_buckets);
        let left_morph = rich_left_context.then(|| LeftMorphFeatures::new(&left));
        for z in 0..NUM_CTX_SLOTS {
            let len = qf.slot_lens[z];
            q_bag_lens_all.push(len as u16);
            q_ids_all.extend_from_slice(&qf.slot_ids[z][..len]);
        }
        q_bag_lens_all.push(qf.rd_len as u16);
        q_ids_all.extend_from_slice(&qf.rd_ids[..qf.rd_len]);

        let left_tails = LeftTailCache::new(&left);
        let cues = CollocTable::extract_left_cues(&left, &[]);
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
            let sc = dict.sem.prepare_query(&cues);
            cands
                .iter()
                .map(|c| dict.sem.score_candidate(&sc, &c.surface, &c.stem))
                .collect()
        } else {
            vec![SemScore::default(); k]
        };

        let kanji_cache = KanjiReuseCache::new(&left, &[]);
        let left_ascii_cue = left_has_ascii_cue(&left);
        let left_kata_cue = left_has_katakana_cue(&left);

        let max_sf = stats.iter().map(|s| s.surf_freq).fold(0.0f32, f32::max);
        let max_bi = stats.iter().map(|s| s.left_bi).fold(0.0f32, f32::max);
        let max_ju = stats.iter().map(|s| s.joined_uni).fold(0.0f32, f32::max);
        let max_cn = collocs.iter().map(|c| c.near_max_pmi).fold(0.0f32, f32::max);
        let max_cm = collocs.iter().map(|c| c.max_pmi).fold(0.0f32, f32::max);
        let max_cs = collocs.iter().map(|c| c.top3_sum_pmi).fold(0.0f32, f32::max);
        let max_sn = sems.iter().map(|s| s.near_max).fold(f32::NEG_INFINITY, f32::max);
        let max_sa = sems.iter().map(|s| s.any_max).fold(f32::NEG_INFINITY, f32::max);
        let max_sm = sems.iter().map(|s| s.ctx_mean).fold(f32::NEG_INFINITY, f32::max);

        let mut cid_buf = [0u32; 40];
        for (((c, st), cl), sm) in cands.iter().zip(&stats).zip(&collocs).zip(&sems) {
            let clen = extract_candidate_features_stack(c, cand_buckets, &mut cid_buf);
            c_bag_lens_all.push(clen as u16);
            c_ids_all.extend_from_slice(&cid_buf[..clen]);

            let surf_len = (c.surface.chars().count().min(12) as f32) / 12.0;
            let (kr_near, kr_doc) = kanji_cache.score(&c.surface);
            let is_en = c.source == CandidateSource::EnglishDict;
            let (en_f0, en_f1, en_f2, en_f3, en_f4, en_f5) = if is_en {
                (
                    1.0,
                    c.dict_prior,
                    if left_ascii_cue { 1.0 } else { 0.0 },
                    if left_kata_cue { 1.0 } else { 0.0 },
                    if is_canonical_or_mixed_case(&c.surface) { 1.0 } else { 0.0 },
                    if c.kind == CandidateKind::EnglishBroken { 1.0 } else { 0.0 },
                )
            } else {
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            };

            let meta: [f32; META_DIM] = [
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
                0.0, // doc_rep
                if c.source == CandidateSource::UserDict { 1.0 } else { 0.0 },
                kr_near,
                kr_doc,
                sm.near_max,
                if max_sn.is_finite() { sm.near_max - max_sn } else { 0.0 },
                sm.any_max,
                if max_sa.is_finite() { sm.any_max - max_sa } else { 0.0 },
                sm.ctx_mean,
                if max_sm.is_finite() { sm.ctx_mean - max_sm } else { 0.0 },
                en_f0,
                en_f1,
                en_f2,
                en_f3,
                en_f4,
                en_f5,
            ];
            c_meta_all.extend_from_slice(&meta);
            if let Some(left_morph) = &left_morph {
                c_meta_all.extend_from_slice(&left_morph.candidate_features(c));
            }
        }

        cand_counts_all.push(k as u8);
        targets_all.push(target);
        kept += 1;
    }

    let num_ex = kept as u32;
    let total_q = q_ids_all.len() as u64;
    let total_c = c_bag_lens_all.len() as u64;
    let total_cid = c_ids_all.len() as u64;

    let out_f = File::create(&out_path).expect("create out sztr");
    let mut w = BufWriter::with_capacity(1 << 20, out_f);
    w.write_all(if rich_left_context { MAGIC_SZTR8 } else { MAGIC_SZTR7 }).unwrap();
    w.write_all(&num_ex.to_le_bytes()).unwrap();
    w.write_all(&(ctx_buckets as u32).to_le_bytes()).unwrap();
    w.write_all(&(cand_buckets as u32).to_le_bytes()).unwrap();
    w.write_all(&total_q.to_le_bytes()).unwrap();
    w.write_all(&total_c.to_le_bytes()).unwrap();
    w.write_all(&total_cid.to_le_bytes()).unwrap();

    for &v in &q_bag_lens_all {
        w.write_all(&v.to_le_bytes()).unwrap();
    }
    for &v in &q_ids_all {
        w.write_all(&v.to_le_bytes()).unwrap();
    }
    w.write_all(&cand_counts_all).unwrap();
    w.write_all(&targets_all).unwrap();
    for &v in &c_bag_lens_all {
        w.write_all(&v.to_le_bytes()).unwrap();
    }
    for &v in &c_ids_all {
        w.write_all(&v.to_le_bytes()).unwrap();
    }
    for &v in &c_meta_all {
        w.write_all(&v.to_le_bytes()).unwrap();
    }
    w.flush().unwrap();

    println!(
        "Packed {kept}/{total_in} bilingual examples (skipped={skipped_no_gold}, total_cands={total_c}) -> {} in {:.2}s",
        out_path.display(),
        t0.elapsed().as_secs_f64()
    );
}
