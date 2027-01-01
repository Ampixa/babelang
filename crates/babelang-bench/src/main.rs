use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::time::Instant;

use babelang::{Detector, detect as bb_detect};

fn first_n_chars(s: &str, n: usize) -> &str {
    match s.char_indices().nth(n) {
        Some((idx, _)) => &s[..idx],
        None => s,
    }
}

fn main() {
    // Warm up embedded model
    let _ = bb_detect("warm up");

    // 1. whatlang-rs examples.json (69 languages)
    let raw = std::fs::read_to_string("data/whatlang-rs/tests/examples.json")
        .expect("missing data/whatlang-rs/tests/examples.json");
    let examples: HashMap<String, String> = serde_json::from_str(&raw).unwrap();
    let wl_codes: HashSet<String> = examples.keys().cloned().collect();
    let bb_wl70 = Detector::with_allowlist(wl_codes.iter().map(|s| s.as_str()));

    let mut wl_ok = 0usize;
    let mut bb_all_ok = 0usize;
    let mut bb_70_ok = 0usize;
    for (gold, text) in &examples {
        if whatlang::detect_lang(text).map(|l| l.code()) == Some(gold.as_str()) {
            wl_ok += 1;
        }
        if bb_detect(text).map(|i| i.code().to_string()).as_deref() == Some(gold.as_str()) {
            bb_all_ok += 1;
        }
        if bb_wl70.detect(text).map(|i| i.code().to_string()).as_deref() == Some(gold.as_str()) {
            bb_70_ok += 1;
        }
    }

    println!("=== 1. whatlang-rs examples.json (69 languages) ===");
    println!("  whatlang-rs  (70 langs)   : {}/{} ({:.2}%)", wl_ok, examples.len(), 100.0 * wl_ok as f64 / examples.len() as f64);
    println!("  babelang     (1001 langs) : {}/{} ({:.2}%)", bb_all_ok, examples.len(), 100.0 * bb_all_ok as f64 / examples.len() as f64);
    println!("  babelang     (70 allow)   : {}/{} ({:.2}%)", bb_70_ok, examples.len(), 100.0 * bb_70_ok as f64 / examples.len() as f64);

    // 2. FLORES-200 devtest (general domain — single-threaded for fair latency comparison!)
    let flores_file = File::open("data/prepared/eval_flores.tsv").unwrap();
    let flores_rows: Vec<(String, String)> = BufReader::new(flores_file)
        .lines()
        .filter_map(|l| {
            let l = l.ok()?;
            let mut p = l.splitn(3, '\t');
            let code = p.next()?.to_string();
            let _tag = p.next()?;
            let text = p.next()?.to_string();
            Some((code, text))
        })
        .collect();

    // Subset of FLORES-200 belonging to whatlang-rs's 69 supported languages
    let flores_wl_subset: Vec<&(String, String)> = flores_rows
        .iter()
        .filter(|(c, _)| wl_codes.contains(c))
        .collect();

    // Benchmark on FLORES whatlang-69 subset (full sentences)
    let t0 = Instant::now();
    let mut wl_f_ok = 0usize;
    for (gold, text) in &flores_wl_subset {
        if whatlang::detect_lang(text).map(|l| l.code()) == Some(gold.as_str()) {
            wl_f_ok += 1;
        }
    }
    let dt_wl = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let mut bb_f_all_ok = 0usize;
    for (gold, text) in &flores_wl_subset {
        if bb_detect(text).map(|i| i.code().to_string()).as_deref() == Some(gold.as_str()) {
            bb_f_all_ok += 1;
        }
    }
    let dt_bb_all = t1.elapsed().as_secs_f64();

    let t2 = Instant::now();
    let mut bb_f_70_ok = 0usize;
    for (gold, text) in &flores_wl_subset {
        if bb_wl70.detect(text).map(|i| i.code().to_string()).as_deref() == Some(gold.as_str()) {
            bb_f_70_ok += 1;
        }
    }
    let dt_bb_70 = t2.elapsed().as_secs_f64();

    let n = flores_wl_subset.len();
    println!("\n=== 2. FLORES-200 General-Domain (whatlang's supported languages, {} sentences, 1 thread) ===", n);
    println!("  whatlang-rs  (70 langs)   : {:.2}% | {:.1} us/doc ({:.0} docs/s)", 100.0 * wl_f_ok as f64 / n as f64, 1e6 * dt_wl / n as f64, n as f64 / dt_wl);
    println!("  babelang     (1001 langs) : {:.2}% | {:.1} us/doc ({:.0} docs/s)", 100.0 * bb_f_all_ok as f64 / n as f64, 1e6 * dt_bb_all / n as f64, n as f64 / dt_bb_all);
    println!("  babelang     (70 allow)   : {:.2}% | {:.1} us/doc ({:.0} docs/s)", 100.0 * bb_f_70_ok as f64 / n as f64, 1e6 * dt_bb_70 / n as f64, n as f64 / dt_bb_70);

    // 3. Short-text benchmark (first 40 chars of FLORES whatlang-69 subset)
    let mut wl_short = 0usize;
    let mut bb_short_all = 0usize;
    let mut bb_short_70 = 0usize;
    for (gold, text) in &flores_wl_subset {
        let short = first_n_chars(text, 40);
        if whatlang::detect_lang(short).map(|l| l.code()) == Some(gold.as_str()) {
            wl_short += 1;
        }
        if bb_detect(short).map(|i| i.code().to_string()).as_deref() == Some(gold.as_str()) {
            bb_short_all += 1;
        }
        if bb_wl70.detect(short).map(|i| i.code().to_string()).as_deref() == Some(gold.as_str()) {
            bb_short_70 += 1;
        }
    }
    println!("\n=== 3. Short-Text (40 chars) FLORES-200 (whatlang's supported langs, {} samples) ===", n);
    println!("  whatlang-rs  (70 langs)   : {:.2}%", 100.0 * wl_short as f64 / n as f64);
    println!("  babelang     (1001 langs) : {:.2}%", 100.0 * bb_short_all as f64 / n as f64);
    println!("  babelang     (70 allow)   : {:.2}%", 100.0 * bb_short_70 as f64 / n as f64);

    // 4. ALL FLORES-200 (186 languages, 205,436 sentences)
    let mut wl_all_f = 0usize;
    let mut bb_all_f = 0usize;
    for (gold, text) in &flores_rows {
        if whatlang::detect_lang(text).map(|l| l.code()) == Some(gold.as_str()) {
            wl_all_f += 1;
        }
        if bb_detect(text).map(|i| i.code().to_string()).as_deref() == Some(gold.as_str()) {
            bb_all_f += 1;
        }
    }
    println!("\n=== 4. Full FLORES-200 (186 languages, {} sentences) ===", flores_rows.len());
    println!("  whatlang-rs  (70 langs)   : {:.2}%", 100.0 * wl_all_f as f64 / flores_rows.len() as f64);
    println!("  babelang     (1001 langs) : {:.2}%", 100.0 * bb_all_f as f64 / flores_rows.len() as f64);

    // 5. Held-out parallel text (909 languages, 90,484 sentences)
    let parallel_file = File::open("data/prepared/eval_parallel.tsv").unwrap();
    let parallel_rows: Vec<(String, String)> = BufReader::new(parallel_file)
        .lines()
        .filter_map(|l| {
            let l = l.ok()?;
            let (c, t) = l.split_once('\t')?;
            Some((c.to_string(), t.to_string()))
        })
        .collect();
    let mut wl_b = 0usize;
    let mut bb_b = 0usize;
    for (gold, text) in &parallel_rows {
        if whatlang::detect_lang(text).map(|l| l.code()) == Some(gold.as_str()) {
            wl_b += 1;
        }
        if bb_detect(text).map(|i| i.code().to_string()).as_deref() == Some(gold.as_str()) {
            bb_b += 1;
        }
    }
    println!("\n=== 5. Held-Out Parallel Text (909 languages, {} sentences) ===", parallel_rows.len());
    println!("  whatlang-rs  (70 langs)   : {:.2}%", 100.0 * wl_b as f64 / parallel_rows.len() as f64);
    println!("  babelang     (1001 langs) : {:.2}%", 100.0 * bb_b as f64 / parallel_rows.len() as f64);
}
