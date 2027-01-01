import type { WasmDetector } from "./index.d.ts";
export { WasmDetector, detectScript } from "./index.d.ts";
export type { Info, LangInfo } from "./index.d.ts";

/**
 * Initialize babelang in a browser or edge worker by fetching `babelang.blm.gz` (or `.blm`)
 * or passing raw / gzipped model bytes directly.
 */
export declare function loadDetector(
  modelUrlOrBytes: string | URL | Uint8Array | ArrayBuffer,
  wasmUrl?: string | URL
): Promise<WasmDetector>;
