export interface Info {
  lang: string;
  name: string;
  iso639_1: string | null;
  script: string;
  confidence: number;
  is_reliable: boolean;
}

export interface LangInfo {
  id: number;
  code: string;
  iso639_1: string | null;
  primary_script: string;
  name: string;
}

export declare class WasmDetector {
  static fromBytes(bytes: Uint8Array): WasmDetector;
  withAllowlist(codes: string[]): WasmDetector;
  withDenylist(codes: string[]): WasmDetector;
  detect(text: string): Info | null;
  detectLang(text: string): string | null;
  detectTopK(text: string, k: number): Info[];
  languages(): LangInfo[];
  languageCount(): number;
}

export declare function detectScript(text: string): string | null;
export declare function createDetectorFromBytes(bytes: Uint8Array | ArrayBuffer): WasmDetector;
export declare function getDefaultDetector(): WasmDetector;
export declare function detect(text: string): Info | null;
export declare function detectLang(text: string): string | null;
export declare function detectTopK(text: string, k?: number): Info[];
export declare function supportedLanguages(): LangInfo[];
