//! Fast multi-threaded Rust trainer & evaluator for `babelang` BLM1 models.
//!
//! Supports two modes:
//!   - `tfidf` : Fast L2-normalized sublinear TF-IDF cosine centroid baseline
//!   - `sgd`   : Multi-class cross-entropy softmax SGD with domain-balanced + short-span
//!               augmentation, Top-K sparse pruning, per-class i8 quantization, and
//!               temperature calibration.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::time::Instant;

use babelang::features::extract_weighted_features;
use babelang::model::{LangInfo, Model, Options, ProfileMeta, ScriptModel};
use babelang::script::{NUM_SCRIPTS, Script, detect_script};
use rayon::prelude::*;
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct ManifestEntry {
    code: String,
    iso639_1: Option<String>,
    name: String,
    #[allow(dead_code)]
    sources: Vec<String>,
}

struct TrainSample {
    class_idx: usize,
    features: Vec<(u32, f32)>,
}

/// Simple deterministic xorshift64 PRNG so training is 100% reproducible.
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    #[inline]
    fn gen_range(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_range(i + 1);
            slice.swap(i, j);
        }
    }
}

/// Take a random clean substring (char-aligned) of length 25..80 chars for short-text robustness.
fn random_subspan(text: &str, rng: &mut Rng) -> Option<String> {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() < 45 {
        return None;
    }
    let span_len = 25 + rng.gen_range(55.min(chars.len() - 25));
    let max_start = chars.len() - span_len;
    let start = rng.gen_range(max_start + 1);
    Some(chars[start..start + span_len].iter().collect())
}

struct TrainConfig {
    data_dir: PathBuf,
    out_path: PathBuf,
    mode: String, // "tfidf" or "sgd"
    ngram_min: u8,
    ngram_max: u8,
    top_k_per_class: usize,
    vocab_per_class: usize,
    samples_per_class: usize,
    epochs: usize,
    lr: f32,
    l2: f32,
    whatlang_examples: Option<PathBuf>,
}

fn parse_args() -> TrainConfig {
    let mut cfg = TrainConfig {
        data_dir: PathBuf::from("data/prepared"),
        out_path: PathBuf::from("crates/babelang/model/babelang.blm"),
        mode: "sgd".to_string(),
        ngram_min: 1,
        ngram_max: 4,
        top_k_per_class: 1500,
        vocab_per_class: 1800,
        samples_per_class: 500,
        epochs: 6,
        lr: 1.8,
        l2: 1e-6,
        whatlang_examples: Some(PathBuf::from(
            "data/whatlang-rs/tests/examples.json",
        )),
    };

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--data" => {
                i += 1;
                cfg.data_dir = PathBuf::from(&args[i]);
            }
            "--out" => {
                i += 1;
                cfg.out_path = PathBuf::from(&args[i]);
            }
            "--mode" => {
                i += 1;
                cfg.mode = args[i].clone();
            }
            "--ngram-max" => {
                i += 1;
                cfg.ngram_max = args[i].parse().unwrap();
            }
            "--top-k" => {
                i += 1;
                cfg.top_k_per_class = args[i].parse().unwrap();
            }
            "--vocab-k" => {
                i += 1;
                cfg.vocab_per_class = args[i].parse().unwrap();
            }
            "--samples" => {
                i += 1;
                cfg.samples_per_class = args[i].parse().unwrap();
            }
            "--epochs" => {
                i += 1;
                cfg.epochs = args[i].parse().unwrap();
            }
            "--lr" => {
                i += 1;
                cfg.lr = args[i].parse().unwrap();
            }
            "--l2" => {
                i += 1;
                cfg.l2 = args[i].parse().unwrap();
            }
            other => {
                eprintln!("Unknown arg: {}", other);
                std::process::exit(1);
            }
        }
        i += 1;
    }
    cfg
}

/// Build a quantized ScriptModel from a dense/sparse float weight matrix W[feat][cls] and biases[cls].
fn quantize_and_pack_script_model(
    script: Script,
    profile_indices: Vec<u16>,
    feature_hashes: Vec<u32>,
    class_weights: &[Vec<(usize, f32)>], // per class: list of (feat_idx, weight)
    biases: &[f32],
    top_k_per_class: usize,
) -> (ScriptModel, Vec<f32>, Vec<f32>) {
    let num_cls = profile_indices.len();
    let num_feats = feature_hashes.len();

    let mut scales = vec![1.0f32; num_cls];
    let mut per_feat_postings: Vec<Vec<(u16, i8)>> = vec![Vec::new(); num_feats];

    for c in 0..num_cls {
        let mut entries = class_weights[c].clone();
        // Sort by descending absolute magnitude to keep most discriminative features
        entries.sort_unstable_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
        entries.truncate(top_k_per_class);

        let max_abs = entries
            .iter()
            .map(|(_, w)| w.abs())
            .fold(0.0f32, f32::max);
        let scale = if max_abs > 1e-9 { max_abs / 127.0 } else { 1.0 };
        scales[c] = scale;

        for (fidx, w) in entries {
            let q = (w / scale).round().clamp(-127.0, 127.0) as i8;
            if q != 0 {
                per_feat_postings[fidx].push((c as u16, q));
            }
        }
    }

    // Compact out any features with 0 postings
    let mut kept_hashes = Vec::new();
    let mut offsets = Vec::new();
    let mut posting_classes = Vec::new();
    let mut posting_weights = Vec::new();
    offsets.push(0u32);

    for (fidx, mut plist) in per_feat_postings.into_iter().enumerate() {
        if plist.is_empty() {
            continue;
        }
        plist.sort_unstable_by_key(|&(c, _)| c);
        kept_hashes.push(feature_hashes[fidx]);
        for (c, q) in plist {
            posting_classes.push(c);
            posting_weights.push(q);
        }
        offsets.push(posting_classes.len() as u32);
    }

    let hash_buckets = ScriptModel::build_buckets(&kept_hashes);
    let sm = ScriptModel {
        script,
        profile_indices,
        local_scales: scales.clone(),
        local_biases: biases.to_vec(),
        feature_hashes: kept_hashes,
        posting_offsets: offsets,
        posting_classes,
        posting_weights,
        hash_buckets,
        has_duplicate_langs: false,
    };

    (sm, scales, biases.to_vec())
}

fn train_script_bucket(
    script: Script,
    profile_indices: Vec<u16>,
    // For each local class: (parallel_lines, flores_lines)
    class_texts: &[(Vec<String>, Vec<String>)],
    cfg: &TrainConfig,
) -> (ScriptModel, Vec<f32>, Vec<f32>) {
    let num_cls = profile_indices.len();
    if num_cls <= 1 {
        let sm = ScriptModel {
            script,
            profile_indices,
            local_scales: vec![1.0; num_cls],
            local_biases: vec![0.0; num_cls],
            feature_hashes: Vec::new(),
            posting_offsets: Vec::new(),
            posting_classes: Vec::new(),
            posting_weights: Vec::new(),
            hash_buckets: Vec::new(),
            has_duplicate_langs: false,
        };
        return (sm, vec![1.0; num_cls], vec![0.0; num_cls]);
    }

    // Give logographic Han script a wider character/bigram budget (only 3 classes, ~60 KB extra)
    let eff_vocab_k = if script == Script::Han { 8000 } else { cfg.vocab_per_class };
    let eff_top_k = if script == Script::Han { 6000 } else { cfg.top_k_per_class };
    let eff_samples = if script == Script::Han { 1200 } else { cfg.samples_per_class };

    let t0 = Instant::now();

    // 1. Compute per-class aggregate feature counts (normalized to identical 1000-line scale
    //    regardless of whether a language has parallel-only, FLORES-only, or both!)
    let per_class_counts: Vec<HashMap<u32, f32>> = class_texts
        .par_iter()
        .map(|(parallel, flores)| {
            let mut acc: HashMap<u32, f32> = HashMap::new();
            let scale_total = 1000.0f32;
            let (w_parallel, w_flores) = match (!parallel.is_empty(), !flores.is_empty()) {
                (true, true) => (0.55 * scale_total, 0.45 * scale_total),
                (true, false) => (scale_total, 0.0),
                (false, true) => (0.0, scale_total),
                (false, false) => (0.0, 0.0),
            };
            if !parallel.is_empty() {
                let n = parallel.len();
                let target = n.min(2500);
                let step = n as f64 / target as f64;
                let weight = w_parallel / (target as f32);
                for i in 0..target {
                    let line = &parallel[(i as f64 * step) as usize];
                    for (h, w) in extract_weighted_features(line, script, cfg.ngram_min, cfg.ngram_max) {
                        *acc.entry(h).or_insert(0.0) += w * weight;
                    }
                }
            }
            if !flores.is_empty() {
                let weight = w_flores / (flores.len() as f32);
                for line in flores {
                    for (h, w) in extract_weighted_features(line, script, cfg.ngram_min, cfg.ngram_max) {
                        *acc.entry(h).or_insert(0.0) += w * weight;
                    }
                }
            }
            acc
        })
        .collect();

    // Document frequency across classes in this script
    let mut df: HashMap<u32, u32> = HashMap::new();
    for map in &per_class_counts {
        for &h in map.keys() {
            *df.entry(h).or_insert(0) += 1;
        }
    }

    let num_cls_f = num_cls as f32;
    let idf_of = |h: u32| -> f32 {
        let d = *df.get(&h).unwrap_or(&1) as f32;
        ((num_cls_f + 1.0) / (d + 1.0)).ln() + 1.0
    };

    // Select top vocab_per_class TF-IDF features per class -> union vocabulary
    let vocab_sets: Vec<Vec<u32>> = per_class_counts
        .par_iter()
        .map(|map| {
            let mut scored: Vec<(u32, f32)> = map
                .iter()
                .map(|(&h, &tf)| (h, (1.0 + tf).ln() * idf_of(h)))
                .collect();
            scored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            scored.truncate(eff_vocab_k);
            scored.into_iter().map(|(h, _)| h).collect()
        })
        .collect();

    let mut vocab_set: HashSet<u32> = HashSet::new();
    for v in vocab_sets {
        vocab_set.extend(v);
    }
    let mut feature_hashes: Vec<u32> = vocab_set.into_iter().collect();
    feature_hashes.sort_unstable();
    let vocab_size = feature_hashes.len();

    let hash_to_idx: HashMap<u32, u32> = feature_hashes
        .iter()
        .enumerate()
        .map(|(i, &h)| (h, i as u32))
        .collect();

    // Compute L2-normalized TF-IDF centroids (used both for --mode tfidf and as info)
    if cfg.mode == "tfidf" {
        let class_weights: Vec<Vec<(usize, f32)>> = per_class_counts
            .par_iter()
            .map(|map| {
                let mut vec_w: Vec<(usize, f32)> = Vec::new();
                let mut norm_sq = 0.0f32;
                for (&h, &tf) in map {
                    if let Some(&fidx) = hash_to_idx.get(&h) {
                        let w = (1.0 + tf).ln() * idf_of(h);
                        norm_sq += w * w;
                        vec_w.push((fidx as usize, w));
                    }
                }
                let inv = if norm_sq > 0.0 { 1.0 / norm_sq.sqrt() } else { 1.0 };
                for (_, w) in &mut vec_w {
                    *w *= inv;
                }
                vec_w
            })
            .collect();
        let biases = vec![0.0f32; num_cls];
        let res = quantize_and_pack_script_model(
            script,
            profile_indices,
            feature_hashes,
            &class_weights,
            &biases,
            cfg.top_k_per_class,
        );
        eprintln!(
            "  [{:?}] TF-IDF: {} classes, {} vocab -> {} kept feats, {} postings ({:.2}s)",
            script,
            num_cls,
            vocab_size,
            res.0.feature_hashes.len(),
            res.0.posting_classes.len(),
            t0.elapsed().as_secs_f32()
        );
        return res;
    }

    // === MODE: Discriminative Multi-Class Softmax Cross-Entropy SGD ===
    // Build domain-balanced training samples (including 20% random short spans for short-text robustness!)
    let samples_per_cls = eff_samples;
    let all_samples: Vec<TrainSample> = (0..num_cls)
        .into_par_iter()
        .flat_map(|c| {
            let (ref parallel, ref flores) = class_texts[c];
            let mut rng = Rng::new(0x9e3779b97f4a7c15 ^ ((c as u64 + 1) * 0xbf58476d1ce4e5b9));
            let mut out = Vec::with_capacity(samples_per_cls);

            let (n_flores_target, n_parallel_target) = match (!parallel.is_empty(), !flores.is_empty()) {
                (true, true) => {
                    let nf = (samples_per_cls * 60) / 100;
                    (nf, samples_per_cls - nf)
                }
                (true, false) => (0, samples_per_cls),
                (false, true) => (samples_per_cls, 0),
                (false, false) => (0, 0),
            };

            let mut add_line = |line: &str, make_short: bool, rng: &mut Rng| {
                let text_owned;
                let txt = if make_short {
                    if let Some(sub) = random_subspan(line, rng) {
                        text_owned = sub;
                        text_owned.as_str()
                    } else {
                        line
                    }
                } else {
                    line
                };
                let raw = extract_weighted_features(txt, script, cfg.ngram_min, cfg.ngram_max);
                let mut mapped: Vec<(u32, f32)> = Vec::with_capacity(raw.len());
                for (h, w) in raw {
                    if let Some(&fidx) = hash_to_idx.get(&h) {
                        mapped.push((fidx, w));
                    }
                }
                if !mapped.is_empty() {
                    out.push(TrainSample {
                        class_idx: c,
                        features: mapped,
                    });
                }
            };

            for i in 0..n_parallel_target {
                let idx = if i < parallel.len() {
                    (i * parallel.len()) / n_parallel_target.max(1)
                } else {
                    rng.gen_range(parallel.len())
                };
                let make_short = (i % 5) == 0;
                add_line(&parallel[idx], make_short, &mut rng);
            }
            for i in 0..n_flores_target {
                let idx = i % flores.len();
                let make_short = (i % 5) == 0;
                add_line(&flores[idx], make_short, &mut rng);
            }
            out
        })
        .collect();

    // Dense weight matrix W[feat_idx * num_cls + cls] warm-started from L2-normalized TF-IDF!
    // This gives strong initial IDF-scaled weights even for rare languages, so SGD focuses
    // directly on sharpening discriminative boundaries between confusable languages.
    let mut weights = vec![0.0f32; vocab_size * num_cls];
    let mut biases = vec![0.0f32; num_cls];

    let tfidf_init: Vec<Vec<(usize, f32)>> = per_class_counts
        .par_iter()
        .map(|map| {
            let mut vec_w: Vec<(usize, f32)> = Vec::new();
            let mut norm_sq = 0.0f32;
            for (&h, &tf) in map {
                if let Some(&fidx) = hash_to_idx.get(&h) {
                    let w = (1.0 + tf).ln() * idf_of(h);
                    norm_sq += w * w;
                    vec_w.push((fidx as usize, w));
                }
            }
            let inv = if norm_sq > 0.0 { 1.0 / norm_sq.sqrt() } else { 1.0 };
            for (_, w) in &mut vec_w {
                *w *= inv * 12.0; // scaled so initial cosine similarities sit in logit range ~[0..8]
            }
            vec_w
        })
        .collect();

    for (c, entries) in tfidf_init.into_iter().enumerate() {
        for (fidx, w) in entries {
            weights[fidx * num_cls + c] = w;
        }
    }

    // Mini-batch parallel SGD with cosine LR schedule!
    let mut order: Vec<usize> = (0..all_samples.len()).collect();
    let mut rng = Rng::new(42 + script as u64);
    let batch_size = 64usize;
    let total_batches = (order.len() + batch_size - 1) / batch_size;
    let total_steps = (cfg.epochs * total_batches).max(1) as f32;
    let mut step = 0usize;

    for epoch in 0..cfg.epochs {
        rng.shuffle(&mut order);
        let mut epoch_loss = 0.0f64;
        let mut epoch_correct = 0usize;

        for chunk in order.chunks(batch_size) {
            let progress = step as f32 / total_steps;
            let lr = cfg.lr * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos()).max(0.05);
            step += 1;

            // Compute gradients in parallel over the mini-batch and sparsify non-negligible entries!
            let batch_grads: Vec<(usize, f32, bool, Vec<(u16, f32)>)> = chunk
                .par_iter()
                .map(|&sidx| {
                    let sample = &all_samples[sidx];
                    let mut logits = biases.clone();
                    for &(fidx, xw) in &sample.features {
                        let row = &weights[(fidx as usize) * num_cls..(fidx as usize + 1) * num_cls];
                        for c in 0..num_cls {
                            logits[c] += xw * row[c];
                        }
                    }

                    // Softmax
                    let mut max_l = f32::NEG_INFINITY;
                    let mut argmax = 0usize;
                    for (c, &v) in logits.iter().enumerate() {
                        if v > max_l {
                            max_l = v;
                            argmax = c;
                        }
                    }
                    let mut sum_exp = 0.0f32;
                    for v in &mut logits {
                        let e = (*v - max_l).exp();
                        *v = e;
                        sum_exp += e;
                    }
                    let inv_sum = 1.0 / sum_exp;
                    for v in &mut logits {
                        *v *= inv_sum;
                    }

                    let prob_true = logits[sample.class_idx].max(1e-12);
                    let loss = -prob_true.ln();
                    let correct = argmax == sample.class_idx;

                    // Gradient dL/dlogits = p - y; keep only non-negligible entries (50x speedup!)
                    logits[sample.class_idx] -= 1.0;
                    let mut sparse_g: Vec<(u16, f32)> = Vec::with_capacity(16);
                    for (c, &g) in logits.iter().enumerate() {
                        if g.abs() > 4e-4 {
                            sparse_g.push((c as u16, g));
                        }
                    }
                    (sidx, loss, correct, sparse_g)
                })
                .collect();

            // Sparse-friendly step size: scale by 1/sqrt(batch_size) for sparse features,
            // and 1/batch_size for dense biases.
            let step_feat = lr / (chunk.len() as f32).sqrt();
            let step_bias = lr / (chunk.len() as f32);
            let decay = 1.0 - step_feat * cfg.l2;

            for (sidx, loss, correct, sparse_g) in batch_grads {
                epoch_loss += loss as f64;
                if correct {
                    epoch_correct += 1;
                }
                for &(c, g) in &sparse_g {
                    biases[c as usize] -= step_bias * g;
                }
                let sample = &all_samples[sidx];
                for &(fidx, xw) in &sample.features {
                    let sx = step_feat * xw;
                    let row = &mut weights[(fidx as usize) * num_cls..(fidx as usize + 1) * num_cls];
                    for &(c, g) in &sparse_g {
                        let ci = c as usize;
                        row[ci] = row[ci] * decay - sx * g;
                    }
                }
            }
        }

        eprintln!(
            "    [{:?}] epoch {}/{}: loss={:.4}, train_acc={:.2}%",
            script,
            epoch + 1,
            cfg.epochs,
            epoch_loss / all_samples.len().max(1) as f64,
            100.0 * epoch_correct as f64 / all_samples.len().max(1) as f64
        );
    }

    // Extract per-class sparse weights from dense matrix & quantize to i8
    let class_weights: Vec<Vec<(usize, f32)>> = (0..num_cls)
        .into_par_iter()
        .map(|c| {
            let mut entries = Vec::with_capacity(cfg.top_k_per_class * 2);
            for fidx in 0..vocab_size {
                let w = weights[fidx * num_cls + c];
                if w.abs() > 1e-4 {
                    entries.push((fidx, w));
                }
            }
            entries
        })
        .collect();

    let res = quantize_and_pack_script_model(
        script,
        profile_indices,
        feature_hashes,
        &class_weights,
        &biases,
        eff_top_k,
    );

    eprintln!(
        "  [{:?}] SGD done: {} classes, {} vocab -> {} kept feats, {} postings ({:.2}s)",
        script,
        num_cls,
        vocab_size,
        res.0.feature_hashes.len(),
        res.0.posting_classes.len(),
        t0.elapsed().as_secs_f32()
    );
    res
}

fn evaluate_model(model: &Model, cfg: &TrainConfig) {
    let opts = Options::default();

    // 1. Evaluate held-out parallel text (all ~900+ languages!)
    let parallel_path = cfg.data_dir.join("eval_parallel.tsv");
    if parallel_path.exists() {
        let f = File::open(&parallel_path).unwrap();
        let rows: Vec<(String, String)> = BufReader::new(f)
            .lines()
            .filter_map(|l| {
                let l = l.ok()?;
                let (code, text) = l.split_once('\t')?;
                Some((code.to_string(), text.to_string()))
            })
            .collect();

        let t0 = Instant::now();
        let results: Vec<(String, bool, bool)> = rows
            .par_iter()
            .map(|(gold, text)| {
                let top5 = model.detect_top_k(text, 5, &opts);
                let top1 = top5.first().map(|r| r.code() == gold).unwrap_or(false);
                let in5 = top5.iter().any(|r| r.code() == gold);
                (gold.clone(), top1, in5)
            })
            .collect();
        let elapsed = t0.elapsed().as_secs_f64();

        let total = results.len();
        let correct1 = results.iter().filter(|r| r.1).count();
        let correct5 = results.iter().filter(|r| r.2).count();
        let mut by_lang: HashMap<&str, (usize, usize)> = HashMap::new();
        for (g, c1, _) in &results {
            let e = by_lang.entry(g.as_str()).or_insert((0, 0));
            e.0 += 1;
            if *c1 {
                e.1 += 1;
            }
        }
        let macro_acc: f64 = by_lang
            .values()
            .map(|&(n, c)| c as f64 / n.max(1) as f64)
            .sum::<f64>()
            / by_lang.len().max(1) as f64;

        println!(
            "\n=== Held-Out Parallel-Text Eval ({} languages, {} sentences) ===",
            by_lang.len(),
            total
        );
        println!(
            "  Top-1 micro: {:.2}% | Top-1 macro: {:.2}% | Top-5: {:.2}% | Speed: {:.0} docs/s ({:.1} us/doc)",
            100.0 * correct1 as f64 / total as f64,
            100.0 * macro_acc,
            100.0 * correct5 as f64 / total as f64,
            total as f64 / elapsed,
            1e6 * elapsed / total as f64
        );
    }

    // 2. Evaluate held-out FLORES-200 devtest (general domain!)
    let flores_path = cfg.data_dir.join("eval_flores.tsv");
    if flores_path.exists() {
        let f = File::open(&flores_path).unwrap();
        let rows: Vec<(String, String, String)> = BufReader::new(f)
            .lines()
            .filter_map(|l| {
                let l = l.ok()?;
                let mut parts = l.splitn(3, '\t');
                let code = parts.next()?.to_string();
                let tag = parts.next()?.to_string();
                let text = parts.next()?.to_string();
                Some((code, tag, text))
            })
            .collect();

        let t0 = Instant::now();
        let results: Vec<(String, bool, bool)> = rows
            .par_iter()
            .map(|(gold, _tag, text)| {
                let top5 = model.detect_top_k(text, 5, &opts);
                let top1 = top5.first().map(|r| r.code() == gold).unwrap_or(false);
                let in5 = top5.iter().any(|r| r.code() == gold);
                (gold.clone(), top1, in5)
            })
            .collect();
        let elapsed = t0.elapsed().as_secs_f64();

        let total = results.len();
        let correct1 = results.iter().filter(|r| r.1).count();
        let correct5 = results.iter().filter(|r| r.2).count();
        let mut by_lang: HashMap<&str, (usize, usize)> = HashMap::new();
        for (g, c1, _) in &results {
            let e = by_lang.entry(g.as_str()).or_insert((0, 0));
            e.0 += 1;
            if *c1 {
                e.1 += 1;
            }
        }
        let macro_acc: f64 = by_lang
            .values()
            .map(|&(n, c)| c as f64 / n.max(1) as f64)
            .sum::<f64>()
            / by_lang.len().max(1) as f64;

        println!(
            "\n=== Held-Out FLORES-200 General-Domain Eval ({} langs, {} sentences) ===",
            by_lang.len(),
            total
        );
        println!(
            "  Top-1 micro: {:.2}% | Top-1 macro: {:.2}% | Top-5: {:.2}% | Speed: {:.0} docs/s ({:.1} us/doc)",
            100.0 * correct1 as f64 / total as f64,
            100.0 * macro_acc,
            100.0 * correct5 as f64 / total as f64,
            total as f64 / elapsed,
            1e6 * elapsed / total as f64
        );

        // Print 15 worst FLORES languages for diagnostic visibility
        let mut worst: Vec<(&str, f64, usize)> = by_lang
            .iter()
            .map(|(&k, &(n, c))| (k, 100.0 * c as f64 / n as f64, n))
            .collect();
        worst.sort_by(|a, b| a.1.total_cmp(&b.1));
        println!("  Lowest 12 FLORES langs:");
        for (k, acc, n) in worst.iter().take(12) {
            println!("    {} : {:5.1}% (n={})", k, acc, n);
        }
    }

    // 3. Evaluate whatlang-rs examples.json (70 major languages!)
    if let Some(ref ex_path) = cfg.whatlang_examples {
        if ex_path.exists() {
            let raw = std::fs::read_to_string(ex_path).unwrap();
            let map: HashMap<String, String> = serde_json::from_str(&raw).unwrap();
            let mut ok = 0usize;
            let mut misses = Vec::new();
            for (gold, text) in &map {
                let pred = model.detect(text, &opts);
                let pred_code = pred.as_ref().map(|p| p.code()).unwrap_or("NONE");
                if pred_code == gold {
                    ok += 1;
                } else {
                    misses.push((
                        gold.clone(),
                        pred_code.to_string(),
                        pred.as_ref().map(|p| p.confidence()).unwrap_or(0.0),
                    ));
                }
            }
            println!(
                "\n=== whatlang-rs examples.json ({} languages) ===",
                map.len()
            );
            println!("  Exact Top-1: {}/{} ({:.2}%)", ok, map.len(), 100.0 * ok as f64 / map.len() as f64);
            for (g, p, c) in misses {
                println!("    miss: gold={} pred={} (conf={:.3})", g, p, c);
            }
        }
    }
}

fn main() {
    let cfg = parse_args();
    let t_start = Instant::now();

    println!(
        "Training babelang model (mode={}, ngrams={}..={}, top_k={}, vocab_k={}, samples={}, epochs={})",
        cfg.mode,
        cfg.ngram_min,
        cfg.ngram_max,
        cfg.top_k_per_class,
        cfg.vocab_per_class,
        cfg.samples_per_class,
        cfg.epochs
    );

    // 1. Load manifest
    let manifest_raw = std::fs::read_to_string(cfg.data_dir.join("manifest.json"))
        .expect("missing manifest.json");
    let manifest: Vec<ManifestEntry> = serde_json::from_str(&manifest_raw).unwrap();
    let code_to_id: HashMap<String, usize> = manifest
        .iter()
        .enumerate()
        .map(|(i, m)| (m.code.clone(), i))
        .collect();

    // 2. Stream train.tsv and bucket lines by (lang_idx, subprofile, script) and source (parallel vs flores)
    let train_file = File::open(cfg.data_dir.join("train.tsv")).expect("missing train.tsv");
    let mut by_profile_script: HashMap<(usize, String, Script), (Vec<String>, Vec<String>)> =
        HashMap::new();
    let mut profile_total_lines: HashMap<(usize, String), usize> = HashMap::new();

    for line in BufReader::new(train_file).lines() {
        let Ok(line) = line else { continue };
        let mut parts = line.splitn(3, '\t');
        let Some(pkey) = parts.next() else { continue };
        let Some(src) = parts.next() else { continue };
        let Some(text) = parts.next() else { continue };
        let (code, sub) = match pkey.split_once('#') {
            Some((c, s)) => (c, s.to_string()),
            None => (pkey, String::new()),
        };
        let Some(&lang_idx) = code_to_id.get(code) else { continue };
        let Some(script) = detect_script(text) else { continue };

        *profile_total_lines
            .entry((lang_idx, sub.clone()))
            .or_insert(0) += 1;
        let entry = by_profile_script
            .entry((lang_idx, sub, script))
            .or_insert_with(|| (Vec::new(), Vec::new()));
        if src == "flores" {
            entry.1.push(text.to_string());
        } else {
            entry.0.push(text.to_string());
        }
    }

    // 3. Filter active (lang, subprofile, script) profiles (>= 40 lines and >= 5% of that subprofile's data)
    let mut script_groups: Vec<Vec<(usize, String, Vec<String>, Vec<String>)>> =
        (0..NUM_SCRIPTS).map(|_| Vec::new()).collect();
    let mut primary_script_of: Vec<(Script, usize)> = vec![(Script::Latin, 0); manifest.len()];

    for ((lang_idx, sub, script), (parallel, flores)) in by_profile_script {
        let n = parallel.len() + flores.len();
        let total = *profile_total_lines
            .get(&(lang_idx, sub.clone()))
            .unwrap_or(&1);
        if n >= 40 && (n as f64 / total.max(1) as f64) >= 0.05 {
            if n > primary_script_of[lang_idx].1 {
                primary_script_of[lang_idx] = (script, n);
            }
            script_groups[script as usize].push((lang_idx, sub, parallel, flores));
        }
    }

    // Keep only languages that have at least 1 valid profile
    let mut active_lang_old_to_new: HashMap<usize, u16> = HashMap::new();
    let mut langs: Vec<LangInfo> = Vec::new();
    for (old_idx, entry) in manifest.iter().enumerate() {
        if primary_script_of[old_idx].1 > 0 {
            let new_id = langs.len() as u16;
            active_lang_old_to_new.insert(old_idx, new_id);
            langs.push(LangInfo {
                id: new_id,
                code: entry.code.clone(),
                iso639_1: entry.iso639_1.clone(),
                primary_script: primary_script_of[old_idx].0,
                name: entry.name.clone(),
            });
        }
    }

    println!(
        "Loaded {} active languages across {} non-empty scripts ({:.1}s)",
        langs.len(),
        script_groups.iter().filter(|g| !g.is_empty()).count(),
        t_start.elapsed().as_secs_f32()
    );

    // 4. Train each script bucket
    let mut profiles: Vec<ProfileMeta> = Vec::new();
    let mut script_models: Vec<Option<ScriptModel>> = vec![None; NUM_SCRIPTS];

    for (s_idx, mut group) in script_groups.into_iter().enumerate() {
        if group.is_empty() {
            continue;
        }
        let script = Script::from_u8(s_idx as u8).unwrap();
        group.sort_by(|a, b| (a.0, &a.1).cmp(&(b.0, &b.1)));

        let mut profile_indices = Vec::with_capacity(group.len());
        let mut class_texts = Vec::with_capacity(group.len());

        for (old_lang_idx, _sub, parallel, flores) in group {
            let new_lang_id = active_lang_old_to_new[&old_lang_idx];
            let pidx = profiles.len() as u16;
            profiles.push(ProfileMeta {
                lang_idx: new_lang_id,
                script,
                scale: 1.0,
                bias: 0.0,
            });
            profile_indices.push(pidx);
            class_texts.push((parallel, flores));
        }

        let (sm, scales, biases) = train_script_bucket(script, profile_indices.clone(), &class_texts, &cfg);
        for (c, &pidx) in profile_indices.iter().enumerate() {
            profiles[pidx as usize].scale = scales[c];
            profiles[pidx as usize].bias = biases[c];
        }
        script_models[s_idx] = Some(sm);
    }

    let temperature = if cfg.mode == "tfidf" { 0.05 } else { 0.35 };
    let model = Model {
        ngram_min: cfg.ngram_min,
        ngram_max: cfg.ngram_max,
        temperature,
        langs,
        profiles,
        script_models,
    };

    // 5. Serialize and verify round-trip
    let bytes = model.to_bytes();
    if let Some(parent) = cfg.out_path.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(&cfg.out_path, &bytes).unwrap();
    println!(
        "\nSaved BLM1 model to {} ({:.2} MB, {} langs, {} profiles) in {:.1}s",
        cfg.out_path.display(),
        bytes.len() as f64 / (1024.0 * 1024.0),
        model.langs.len(),
        model.profiles.len(),
        t_start.elapsed().as_secs_f32()
    );

    // Reload from disk to guarantee exact serialization parity before evaluation!
    let reloaded = Model::from_bytes(&bytes).expect("roundtrip load failed");
    evaluate_model(&reloaded, &cfg);
}
