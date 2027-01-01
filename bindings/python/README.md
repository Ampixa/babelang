# babelang (Python)

Fast, compact, zero-runtime-dependency natural language detection for **1,001 ISO 639-3 languages** across **32 writing systems**, implemented in Rust with native Python bindings (PyO3).

## Installation

```sh
pip install babelang
```

## Quick Start

```python
import babelang

info = babelang.detect("नमस्ते, म नेपालबाट बोल्दैछु।")
print(info.code, info.name, info.confidence, info.is_reliable)
# nep Nepali 0.7430 True

# Top-K candidates
top5 = babelang.detect_top_k("Dispela pikinini i save go long skul long olgeta de.", k=5)

# Restrict to an allowlist / denylist and batch-detect (releases the GIL)
det = babelang.Detector(allowlist=["eng", "spa", "fra"])
results = det.detect_batch(["Hello world", "Bonjour tout le monde"])

# All 1,001 supported languages
print(len(babelang.supported_languages()))
```

See the full documentation and benchmarks at [github.com/Ampixa/babelang](https://github.com/Ampixa/babelang).
