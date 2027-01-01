//! # Babelang
//!
//! Fast, compact, high-accuracy natural language detection for **1,000+ languages**,
//! trained on public parallel-text corpora and
//! `FLORES-200`, with an ergonomic `whatlang`-style API.
//!
//! ## Quick Start
//! ```no_run
//! use babelang::{detect, detect_top_k, Detector, Lang};
//!
//! let info = detect("नमस्ते, आज मौसम कस्तो छ?").unwrap();
//! assert_eq!(info.code(), "nep");
//!
//! // Or filter to a specific subset of languages:
//! let det = Detector::with_allowlist(["eng", "spa", "fra"]);
//! let res = det.detect("Hola, ¿cómo estás?").unwrap();
//! assert_eq!(res.code(), "spa");
//! ```

pub mod features;
pub mod model;
pub mod script;

pub use model::{Info, Lang, LangInfo, Model, ModelError, Options};
pub use script::{Script, ScriptProfile, detect_script};

#[cfg(feature = "embedded-model")]
use std::sync::OnceLock;

#[cfg(feature = "embedded-model")]
static EMBEDDED_MODEL_BYTES: &[u8] = include_bytes!("../model/babelang.blm");

#[cfg(feature = "embedded-model")]
static DEFAULT_MODEL: OnceLock<Model> = OnceLock::new();

/// Access the lazily-initialized built-in embedded model.
#[cfg(feature = "embedded-model")]
pub fn default_model() -> &'static Model {
    DEFAULT_MODEL.get_or_init(|| {
        Model::from_bytes(EMBEDDED_MODEL_BYTES)
            .expect("embedded babelang.blm model must be valid BLM1")
    })
}

/// Detect the most likely language of `text` using the built-in model.
#[cfg(feature = "embedded-model")]
pub fn detect(text: &str) -> Option<Info> {
    default_model().detect(text, &Options::default())
}

/// Detect only the `Lang` (ISO 639-3 code) of `text` using the built-in model.
#[cfg(feature = "embedded-model")]
pub fn detect_lang(text: &str) -> Option<Lang> {
    detect(text).map(|info| info.lang)
}

/// Detect the top `k` candidate languages of `text` using the built-in model.
#[cfg(feature = "embedded-model")]
pub fn detect_top_k(text: &str, k: usize) -> Vec<Info> {
    default_model().detect_top_k(text, k, &Options::default())
}

/// List all languages supported by the built-in model.
#[cfg(feature = "embedded-model")]
pub fn supported_languages() -> &'static [LangInfo] {
    default_model().languages()
}

/// Configurable detector supporting allowlists, denylists, and custom/external models
/// (useful for WASM/JS dynamic loading or custom subsets).
#[derive(Debug, Clone)]
pub struct Detector {
    model: ModelSource,
    options: Options,
}

#[derive(Debug, Clone)]
enum ModelSource {
    #[cfg(feature = "embedded-model")]
    Embedded,
    Owned(std::sync::Arc<Model>),
}

impl Detector {
    /// Create a detector using the built-in embedded model with default options.
    #[cfg(feature = "embedded-model")]
    pub fn new() -> Self {
        Self {
            model: ModelSource::Embedded,
            options: Options::default(),
        }
    }

    /// Create a detector using the built-in embedded model restricted to an allowlist
    /// of ISO 639-3 codes (e.g. `["eng", "nep", "hin"]`).
    #[cfg(feature = "embedded-model")]
    pub fn with_allowlist<'a>(codes: impl IntoIterator<Item = &'a str>) -> Self {
        let langs: Vec<Lang> = codes.into_iter().filter_map(Lang::from_code).collect();
        Self {
            model: ModelSource::Embedded,
            options: Options::with_allowlist(langs),
        }
    }

    /// Create a detector using the built-in embedded model excluding a denylist
    /// of ISO 639-3 codes.
    #[cfg(feature = "embedded-model")]
    pub fn with_denylist<'a>(codes: impl IntoIterator<Item = &'a str>) -> Self {
        let langs: Vec<Lang> = codes.into_iter().filter_map(Lang::from_code).collect();
        Self {
            model: ModelSource::Embedded,
            options: Options::with_denylist(langs),
        }
    }

    /// Load a detector from raw `BLM1` model bytes (works even without `embedded-model`,
    /// ideal for WASM / browser fetch / custom models).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ModelError> {
        let m = Model::from_bytes(bytes)?;
        Ok(Self {
            model: ModelSource::Owned(std::sync::Arc::new(m)),
            options: Options::default(),
        })
    }

    /// Wrap an already-parsed `Model`.
    pub fn from_model(model: Model) -> Self {
        Self {
            model: ModelSource::Owned(std::sync::Arc::new(model)),
            options: Options::default(),
        }
    }

    /// Return a new detector with an allowlist applied.
    pub fn allowlist<'a>(&self, codes: impl IntoIterator<Item = &'a str>) -> Self {
        let langs: Vec<Lang> = codes.into_iter().filter_map(Lang::from_code).collect();
        Self {
            model: self.model.clone(),
            options: Options::with_allowlist(langs),
        }
    }

    /// Return a new detector with a denylist applied.
    pub fn denylist<'a>(&self, codes: impl IntoIterator<Item = &'a str>) -> Self {
        let langs: Vec<Lang> = codes.into_iter().filter_map(Lang::from_code).collect();
        Self {
            model: self.model.clone(),
            options: Options::with_denylist(langs),
        }
    }

    #[inline]
    fn model(&self) -> &Model {
        match &self.model {
            #[cfg(feature = "embedded-model")]
            ModelSource::Embedded => default_model(),
            ModelSource::Owned(arc) => arc.as_ref(),
        }
    }

    /// Detect the most likely language.
    pub fn detect(&self, text: &str) -> Option<Info> {
        self.model().detect(text, &self.options)
    }

    /// Detect only the language code.
    pub fn detect_lang(&self, text: &str) -> Option<Lang> {
        self.detect(text).map(|i| i.lang)
    }

    /// Detect the top `k` candidate languages.
    pub fn detect_top_k(&self, text: &str, k: usize) -> Vec<Info> {
        self.model().detect_top_k(text, k, &self.options)
    }

    /// List all supported languages in this detector's model.
    pub fn languages(&self) -> &[LangInfo] {
        self.model().languages()
    }
}

#[cfg(feature = "embedded-model")]
impl Default for Detector {
    fn default() -> Self {
        Self::new()
    }
}
