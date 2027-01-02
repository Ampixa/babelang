# babelang

Fast, compact, zero-runtime-dependency natural language detection for **1,001 ISO 639-3 languages** across **32 writing systems**, inspired by [`whatlang-rs`](https://github.com/greyblake/whatlang-rs) and trained on public parallel-text corpora plus [`FLORES-200`](https://github.com/facebookresearch/flores).

Built once in **pure Rust**, exposed natively to **Rust**, **CLI**, **Python (PyO3/maturin)**, and **JavaScript / TypeScript (Node.js, Bun, Deno, Browser via WebAssembly)**.

## Highlights

- **1,001 languages** (14.3× more than `whatlang-rs`'s 70 languages), covering hundreds of low-resource languages plus all major world languages.
- **Just as good — and better — than `whatlang-rs`**: on the exact 70 languages `whatlang-rs` supports, `babelang` reaches **99.50%** vs `98.84%` on general-domain FLORES-200 (and **95.62%** vs `92.98%` on short 40-character snippets).
- **Tiny footprint**: **4.46 MB** uncompressed (`3.3 MB` gzipped) for all 1,001 languages (`76 KB` WASM binary).
- **Blazing fast**: **47 µs/doc** single-threaded (~21,000 docs/sec) and **6–9 µs/doc** multi-threaded (~110k–160k docs/sec) across 1,001 languages.
- **Ergonomic API**: `detect`, `detect_lang`, `detect_top_k`, `detect_script`, plus `allowlist` / `denylist` filtering and calibrated confidence + `is_reliable`.

## Benchmarks (`babelang` vs `whatlang-rs`)

Evaluated on strictly held-out splits (contiguous tail holdout for the parallel-text corpora; official `devtest` for FLORES-200; single-threaded latency on Apple Silicon):

| Benchmark | `whatlang-rs` (70 langs) | `babelang` (1,001 langs) | `babelang` (70-lang allowlist) |
|---|---:|---:|---:|
| `whatlang-rs` `examples.json` (69 langs) | 100.00% (69/69) | 95.65% (66/69)\* | **100.00% (69/69)** |
| **FLORES-200 general domain** (whatlang's 69 langs, 79,948 sents) | 98.84% (30.6 µs/doc) | 97.07% (47.1 µs/doc) | **99.50%** |
| **Short-text 40 chars** FLORES-200 (79,948 samples) | 92.98% | 89.94% | **95.62%** |
| **Full FLORES-200 general domain** (186 langs, 205,436 sents) | 38.96% | **97.38%** (99.90% Top-5) | — |
| **Held-out parallel text** (909 langs, 90,484 sentences) | 6.29% | **98.79%** (99.80% Top-5) | — |

\*In 1,001-language mode, the only 3 differences on `examples.json` are mutually close sibling varieties not supported by `whatlang-rs` (`bos` vs `hrv`, `msa` vs `ind`, `yue` vs Traditional `cmn`).

## Architecture

1. **Unicode Script Router (`crates/babelang/src/script.rs`)**: Fast single-pass script classification across 48 Unicode script buckets with ASCII fast-path and Hiragana/Katakana Japanese disambiguation.
2. **Script-Aware Feature Extraction (`crates/babelang/src/features.rs`)**: Lowercased, boundary-padded character 1–4-grams (1–2-grams for Han/Japanese), preserving phonemic glottal stops/combining marks while silently stripping optional vocalization marks (Arabic tashkeel/harakat, Hebrew niqqud, bidi controls) so fully pointed text and everyday modern text align seamlessly.
3. **Quantized Sparse Linear Softmax Model (`BLM2`, `crates/babelang/src/model.rs`)**: TF-IDF warm-started multi-class cross-entropy SGD trained in Rust with domain-balanced sampling and short-span augmentation, pruned to top-1,500 features per class, `i8`-quantized with per-class scale & bias, stored on disk as delta-varint-coded hashes and posting lists, and indexed in memory via a 12-bit prefix-bucketed CSR inverted index.

## Usage

### Installation

- **Prebuilt CLI binaries & model files**: Download from [GitHub Releases](https://github.com/Ampixa/babelang/releases)
- **Rust library**: `cargo add babelang`
- **CLI (from source)**: `cargo install babelang-cli`
- **Python**: `pip install babelang`
- **JavaScript / TypeScript**: `npm install babelang`

### Rust

```rust
use babelang::{detect, detect_top_k, Detector};

let info = detect("नमस्ते, म नेपालबाट बोल्दैछु।").unwrap();
assert_eq!(info.code(), "nep");
assert_eq!(info.iso639_1(), Some("ne"));
assert!(info.is_reliable());

// Low-resource languages work out of the box (e.g. Tok Pisin of Papua New Guinea):
let tpi = detect("Dispela pikinini i save go long skul long olgeta de.").unwrap();
assert_eq!(tpi.code(), "tpi");

// Restrict to a known subset of languages:
let det = Detector::with_allowlist(["eng", "spa", "fra", "nep"]);
let top3 = det.detect_top_k("Hola, ¿cómo estás hoy?", 3);
```

### CLI

```sh
cargo build --release -p babelang-cli
./target/release/babelang "नमस्ते, म नेपालबाट बोल्दैछु।" --top 3
./target/release/babelang "Dispela pikinini i save go long skul long olgeta de." --json
./target/release/babelang --list-langs
```

### Python (Native PyO3 Extension)

```sh
cd bindings/python
uv venv .venv && source .venv/bin/activate
uv pip install maturin
maturin develop --release
```

```python
import babelang

info = babelang.detect("नमस्ते, म नेपालबाट बोल्दैछु।")
print(info.code, info.name, info.confidence, info.is_reliable)
# nep Nepali 0.7430 True

top5 = babelang.detect_top_k("Dispela pikinini i save go long skul long olgeta de.", k=5)
det = babelang.Detector(allowlist=["eng", "spa", "fra"])
results = det.detect_batch(["Hello world", "Bonjour tout le monde"])
```

### JavaScript / TypeScript (Node.js, Bun, Browser via WASM)

The WebAssembly engine is only **76 KB**, and the compressed 1,001-language model (`babelang.blm.gz`) is **3.3 MB**.

**Node.js / Bun:**
```js
import { detect, detectTopK, getDefaultDetector } from "./bindings/wasm/js/index.mjs";

console.log(detect("नमस्ते, म नेपालबाट बोल्दैछु।"));
// { lang: 'nep', name: 'Nepali', iso639_1: 'ne', script: 'Devanagari', confidence: 0.743, is_reliable: true }

const det = getDefaultDetector().withAllowlist(["eng", "spa", "fra"]);
console.log(det.detect("Bonjour tout le monde"));
```

**Browser / Edge Workers:**
```js
import { loadDetector } from "./bindings/wasm/js/browser.mjs";

// Streams & decompresses babelang.blm.gz via native DecompressionStream("gzip")
const detector = await loadDetector("/model/babelang.blm.gz");
console.log(detector.detect("Hola, ¿cómo estás?"));
```

## Reproducing Training & Benchmarks

```sh
# 1. Provide prepared splits in data/prepared/ (not shipped in this repo):
#    manifest.json, train.tsv (<lang>\t<source>\t<text>),
#    eval_parallel.tsv and eval_flores.tsv (<lang>\t<text>)

# 2. Train & evaluate the BLM2 model (~90s on Apple Silicon)
cargo run --release -p babelang-train -- \
  --mode sgd --top-k 1500 --vocab-k 1800 --samples 450 --epochs 6 \
  --out crates/babelang/model/babelang.blm

# 3. Run head-to-head benchmark vs whatlang-rs
cargo run --release -p babelang-bench
```

## Project Layout

- `crates/babelang/` — Core zero-dep Rust library + embedded `BLM2` model
- `crates/babelang-cli/` — Command-line interface
- `crates/babelang-train/` — Fast parallel Rust model trainer & evaluator
- `crates/babelang-bench/` — Head-to-head benchmark suite vs `whatlang-rs`
- `bindings/python/` — PyO3 + maturin native Python bindings
- `bindings/wasm/` — `wasm-bindgen` + Node/Bun/Browser JS/TS bindings
