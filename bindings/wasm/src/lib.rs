use babelang::{Detector, detect_script as core_detect_script};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct WasmDetector {
    inner: Detector,
}

#[wasm_bindgen]
impl WasmDetector {
    /// Load a detector from raw BLM1 binary bytes (ideal for fetch/fs loading in JS/TS).
    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(bytes: &[u8]) -> Result<WasmDetector, JsValue> {
        let inner = Detector::from_bytes(bytes)
            .map_err(|e| JsValue::from_str(&format!("invalid BLM1 model: {}", e)))?;
        Ok(WasmDetector { inner })
    }

    /// Return a new detector restricted to an allowlist of ISO 639-3 codes.
    #[wasm_bindgen(js_name = withAllowlist)]
    pub fn with_allowlist(&self, codes: Vec<String>) -> WasmDetector {
        let inner = self.inner.allowlist(codes.iter().map(|s| s.as_str()));
        WasmDetector { inner }
    }

    /// Return a new detector excluding a denylist of ISO 639-3 codes.
    #[wasm_bindgen(js_name = withDenylist)]
    pub fn with_denylist(&self, codes: Vec<String>) -> WasmDetector {
        let inner = self.inner.denylist(codes.iter().map(|s| s.as_str()));
        WasmDetector { inner }
    }

    /// Detect the single most likely language. Returns JS object or null.
    pub fn detect(&self, text: &str) -> JsValue {
        match self.inner.detect(text) {
            Some(info) => serde_wasm_bindgen::to_value(&info).unwrap_or(JsValue::NULL),
            None => JsValue::NULL,
        }
    }

    /// Detect only the ISO 639-3 language code (e.g. "eng", "nep").
    #[wasm_bindgen(js_name = detectLang)]
    pub fn detect_lang(&self, text: &str) -> Option<String> {
        self.inner.detect_lang(text).map(|l| l.code().to_string())
    }

    /// Detect top-k candidate languages. Returns JS array of Info objects.
    #[wasm_bindgen(js_name = detectTopK)]
    pub fn detect_top_k(&self, text: &str, k: usize) -> JsValue {
        let res = self.inner.detect_top_k(text, k);
        serde_wasm_bindgen::to_value(&res).unwrap_or(JsValue::NULL)
    }

    /// Return metadata for all supported languages.
    pub fn languages(&self) -> JsValue {
        serde_wasm_bindgen::to_value(self.inner.languages()).unwrap_or(JsValue::NULL)
    }

    /// Number of supported languages.
    #[wasm_bindgen(js_name = languageCount)]
    pub fn language_count(&self) -> usize {
        self.inner.languages().len()
    }
}

/// Fast standalone Unicode script detection (no model needed!).
#[wasm_bindgen(js_name = detectScript)]
pub fn detect_script(text: &str) -> Option<String> {
    core_detect_script(text).map(|s| s.name().to_string())
}
