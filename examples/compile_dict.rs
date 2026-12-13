//! UTF-8 SKK 辞書を高速バイナリフラットアリーナ (`SZDK0001`) へコンパイルするツール。
//!
//! 160万エントリの起動時間を 700ms -> ~40ms へ約 15〜20 倍高速化する。

use std::env;
use std::path::PathBuf;
use std::time::Instant;

use suzuri_skk::SkkDict;

fn main() {
    let args: Vec<String> = env::args().collect();
    let in_path = PathBuf::from(args.get(1).expect("usage: compile_dict <in.skk> <out.szdk>"));
    let out_path = PathBuf::from(args.get(2).expect("usage: compile_dict <in.skk> <out.szdk>"));

    let t0 = Instant::now();
    let dict = SkkDict::load_utf8(&in_path).expect("load utf8 skk");
    println!(
        "Parsed '{}' ({} entries) in {:.1} ms",
        in_path.display(),
        dict.total_entries,
        t0.elapsed().as_secs_f64() * 1000.0
    );

    let t1 = Instant::now();
    dict.save_szdk(&out_path).expect("save szdk");
    let sz_mb = std::fs::metadata(&out_path).unwrap().len() as f64 / (1024.0 * 1024.0);
    println!(
        "Saved '{}' ({:.2} MB) in {:.1} ms",
        out_path.display(),
        sz_mb,
        t1.elapsed().as_secs_f64() * 1000.0
    );

    let t2 = Instant::now();
    let reloaded = SkkDict::load_szdk(&out_path).expect("reload szdk");
    println!(
        "Verified binary load '{}' ({} entries) in {:.1} ms",
        out_path.display(),
        reloaded.total_entries,
        t2.elapsed().as_secs_f64() * 1000.0
    );
}
