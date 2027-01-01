import { WasmDetector, detectScript } from "../pkg/babelang_wasm.js";
import { readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

export { WasmDetector, detectScript };

let _defaultDetector = null;

/**
 * Load a detector from raw BLM1 bytes (or gzipped .blm.gz bytes).
 * Works in Node.js, Bun, Deno, and Browsers.
 */
export function createDetectorFromBytes(bytes) {
  const arr = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  // Check gzip magic header 0x1f 0x8b
  if (arr.length >= 2 && arr[0] === 0x1f && arr[1] === 0x8b) {
    return WasmDetector.fromBytes(gunzipSync(arr));
  }
  return WasmDetector.fromBytes(arr);
}

/**
 * Lazily load the bundled default model (Node.js / Bun / Deno).
 */
export function getDefaultDetector() {
  if (!_defaultDetector) {
    const here = dirname(fileURLToPath(import.meta.url));
    const gzPath = join(here, "..", "model", "babelang.blm.gz");
    const rawPath = join(here, "..", "model", "babelang.blm");
    try {
      const gz = readFileSync(gzPath);
      _defaultDetector = WasmDetector.fromBytes(gunzipSync(gz));
    } catch {
      const raw = readFileSync(rawPath);
      _defaultDetector = WasmDetector.fromBytes(raw);
    }
  }
  return _defaultDetector;
}

/** Detect the single most likely language using the default bundled model. */
export function detect(text) {
  return getDefaultDetector().detect(text);
}

/** Detect only the ISO 639-3 language code (e.g. "eng", "nep", "aai"). */
export function detectLang(text) {
  return getDefaultDetector().detectLang(text);
}

/** Detect the top k candidate languages. */
export function detectTopK(text, k = 5) {
  return getDefaultDetector().detectTopK(text, k);
}

/** List metadata for all supported languages. */
export function supportedLanguages() {
  return getDefaultDetector().languages();
}
