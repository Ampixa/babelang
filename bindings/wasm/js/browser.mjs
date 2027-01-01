import initWasm, { WasmDetector, detectScript } from "../pkg-web/babelang_wasm.js";

export { WasmDetector, detectScript };

let _wasmReady = null;

/**
 * Decompress gzipped bytes using the standard browser/edge DecompressionStream API.
 */
async function maybeGunzip(bytes) {
  const arr = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  if (arr.length >= 2 && arr[0] === 0x1f && arr[1] === 0x8b) {
    const ds = new DecompressionStream("gzip");
    const stream = new Blob([arr]).stream().pipeThrough(ds);
    const buf = await new Response(stream).arrayBuffer();
    return new Uint8Array(buf);
  }
  return arr;
}

/**
 * Initialize babelang in a browser or edge worker by fetching `babelang.blm.gz` (or `.blm`).
 *
 * Example:
 *   const detector = await loadDetector("/assets/babelang.blm.gz");
 *   console.log(detector.detect("नमस्ते, आज मौसम कस्तो छ?"));
 */
export async function loadDetector(modelUrlOrBytes, wasmUrl) {
  if (!_wasmReady) {
    _wasmReady = wasmUrl ? initWasm(wasmUrl) : initWasm();
  }
  await _wasmReady;

  let rawBytes;
  if (typeof modelUrlOrBytes === "string" || modelUrlOrBytes instanceof URL) {
    const resp = await fetch(modelUrlOrBytes);
    if (!resp.ok) {
      throw new Error(`Failed to fetch babelang model: ${resp.status} ${resp.statusText}`);
    }
    rawBytes = new Uint8Array(await resp.arrayBuffer());
  } else {
    rawBytes = modelUrlOrBytes;
  }

  const modelBytes = await maybeGunzip(rawBytes);
  return WasmDetector.fromBytes(modelBytes);
}
