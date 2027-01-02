//! Compact binary model (`BLM2`) reader, writer, and ultra-fast quantized
//! inverted-index linear scorer.

use std::fmt;

use crate::features::extract_weighted_features;
use crate::script::{NUM_SCRIPTS, Script, ScriptProfile};

pub const MAGIC: &[u8; 4] = b"BLM2";
pub const FORMAT_VERSION: u16 = 2;

/// Metadata for a single supported ISO 639-3 language.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LangInfo {
    /// Internal language index inside the model.
    pub id: u16,
    /// Canonical ISO 639-3 3-letter language code (e.g., "eng", "nep", "aai").
    pub code: String,
    /// Optional ISO 639-1 2-letter code (e.g., "en", "ne") if one exists.
    pub iso639_1: Option<String>,
    /// Primary script used by this language.
    pub primary_script: Script,
    /// Human-readable English name (e.g., "English", "Nepali", "Miniafia").
    pub name: String,
}

/// Lightweight handle to a detected language (Copy + cheap to pass around).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Lang {
    /// 3-byte ASCII ISO 639-3 code (e.g. *b"eng").
    code: [u8; 3],
}

#[cfg(feature = "serde")]
impl serde::Serialize for Lang {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.code())
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for Lang {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Lang::from_code(&s).ok_or_else(|| serde::de::Error::custom("invalid ISO 639-3 code"))
    }
}

impl Lang {
    /// Create a `Lang` from a 3-letter ASCII ISO 639-3 code (case-insensitive).
    pub fn from_code(s: &str) -> Option<Self> {
        let b = s.as_bytes();
        if b.len() != 3 || !b.iter().all(|c| c.is_ascii_alphabetic()) {
            return None;
        }
        Some(Self {
            code: [
                b[0].to_ascii_lowercase(),
                b[1].to_ascii_lowercase(),
                b[2].to_ascii_lowercase(),
            ],
        })
    }

    /// ISO 639-3 3-letter code as `&str`.
    #[inline]
    pub fn code(&self) -> &str {
        // SAFETY: validated ASCII alphabetic
        unsafe { std::str::from_utf8_unchecked(&self.code) }
    }

    /// Raw 3-byte code.
    #[inline]
    pub const fn as_bytes(&self) -> &[u8; 3] {
        &self.code
    }
}

impl fmt::Display for Lang {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

/// Detection result (ergonomically modeled after `whatlang::Info`, plus language name & ISO 639-1).
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, PartialEq)]
pub struct Info {
    pub lang: Lang,
    pub name: String,
    pub iso639_1: Option<String>,
    pub script: Script,
    /// Calibrated probability/confidence in `[0.0, 1.0]`.
    pub confidence: f64,
    /// Whether the detection is considered reliable given text length and score margin.
    pub is_reliable: bool,
}

impl Info {
    #[inline]
    pub fn lang(&self) -> Lang {
        self.lang
    }

    #[inline]
    pub fn code(&self) -> &str {
        self.lang.code()
    }

    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[inline]
    pub fn iso639_1(&self) -> Option<&str> {
        self.iso639_1.as_deref()
    }

    #[inline]
    pub fn script(&self) -> Script {
        self.script
    }

    #[inline]
    pub fn confidence(&self) -> f64 {
        self.confidence
    }

    #[inline]
    pub fn is_reliable(&self) -> bool {
        self.is_reliable
    }
}

/// Filter options (allowlist / denylist) matching `whatlang::Detector` ergonomics.
#[derive(Debug, Clone, Default)]
pub struct Options {
    pub allowlist: Option<Vec<Lang>>,
    pub denylist: Option<Vec<Lang>>,
}

impl Options {
    pub fn with_allowlist(langs: impl IntoIterator<Item = Lang>) -> Self {
        Self {
            allowlist: Some(langs.into_iter().collect()),
            denylist: None,
        }
    }

    pub fn with_denylist(langs: impl IntoIterator<Item = Lang>) -> Self {
        Self {
            allowlist: None,
            denylist: Some(langs.into_iter().collect()),
        }
    }

    #[inline]
    fn is_allowed(&self, lang: Lang) -> bool {
        if let Some(ref allow) = self.allowlist {
            if !allow.contains(&lang) {
                return false;
            }
        }
        if let Some(ref deny) = self.denylist {
            if deny.contains(&lang) {
                return false;
            }
        }
        true
    }
}

/// A (language, script) profile inside the model.
#[derive(Debug, Clone)]
pub struct ProfileMeta {
    pub lang_idx: u16,
    pub script: Script,
    pub scale: f32,
    pub bias: f32,
}

/// Per-script inverted-index linear classifier.
/// Uses a 12-bit prefix bucket table (4,096 buckets) to narrow binary search to ~4-6 steps!
#[derive(Debug, Clone)]
pub struct ScriptModel {
    pub script: Script,
    /// Maps local class index `0..C` -> global `profile_idx`.
    pub profile_indices: Vec<u16>,
    /// Pre-copied per-local-class dequantization scale for cache-hot scoring.
    pub local_scales: Vec<f32>,
    /// Pre-copied per-local-class bias for cache-hot scoring.
    pub local_biases: Vec<f32>,
    /// Strictly ascending sorted 32-bit feature hashes.
    pub feature_hashes: Vec<u32>,
    /// CSR offsets into `posting_classes` and `posting_weights` (len = feature_hashes.len() + 1).
    pub posting_offsets: Vec<u32>,
    /// Parallel arrays for cache-friendly inner loop: local class id + quantized i8 weight.
    pub posting_classes: Vec<u16>,
    pub posting_weights: Vec<i8>,
    /// Prefix bucket index on top 12 bits of `feature_hashes` (len = 4097).
    pub hash_buckets: Vec<u32>,
    /// True only if multiple profiles in this script map to the same `lang_idx`
    /// (e.g. Simplified + Traditional Mandarin in Han). Avoids O(C^2) dedup on Latin!
    pub has_duplicate_langs: bool,
}

const BUCKET_BITS: u32 = 12;
const NUM_BUCKETS: usize = 1 << BUCKET_BITS;
const BUCKET_SHIFT: u32 = 32 - BUCKET_BITS;

impl ScriptModel {
    pub fn build_buckets(feature_hashes: &[u32]) -> Vec<u32> {
        let mut buckets = vec![0u32; NUM_BUCKETS + 1];
        for &h in feature_hashes {
            let b = (h >> BUCKET_SHIFT) as usize;
            buckets[b + 1] += 1;
        }
        for b in 0..NUM_BUCKETS {
            buckets[b + 1] += buckets[b];
        }
        buckets
    }

    #[inline]
    fn find_feature(&self, hash: u32) -> Option<usize> {
        let b = (hash >> BUCKET_SHIFT) as usize;
        let lo = self.hash_buckets[b] as usize;
        let hi = self.hash_buckets[b + 1] as usize;
        if lo == hi {
            return None;
        }
        self.feature_hashes[lo..hi]
            .binary_search(&hash)
            .ok()
            .map(|offset| lo + offset)
    }
}

/// Errors encountered when loading a binary `BLM2` model.
#[derive(Debug, Clone)]
pub enum ModelError {
    Truncated,
    InvalidMagic,
    UnsupportedVersion(u16),
    InvalidScript(u8),
    InvalidUtf8,
    /// Structurally invalid data: bad varint, non-ascending hashes, posting counts that
    /// don't add up, or a class / profile index out of range.
    Corrupt,
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ModelError::Truncated => write!(f, "model buffer truncated"),
            ModelError::InvalidMagic => write!(f, "invalid model magic (expected BLM2)"),
            ModelError::UnsupportedVersion(v) => write!(f, "unsupported model version {}", v),
            ModelError::InvalidScript(s) => write!(f, "invalid script id {}", s),
            ModelError::InvalidUtf8 => write!(f, "invalid UTF-8 in language table"),
            ModelError::Corrupt => write!(f, "model data is corrupt"),
        }
    }
}

impl std::error::Error for ModelError {}

/// Complete multi-script language detection model.
#[derive(Debug, Clone)]
pub struct Model {
    pub ngram_min: u8,
    pub ngram_max: u8,
    pub temperature: f32,
    pub langs: Vec<LangInfo>,
    pub profiles: Vec<ProfileMeta>,
    /// Indexed directly by `Script as usize`.
    pub script_models: Vec<Option<ScriptModel>>,
}

/// LEB128: 7 bits per byte, low bits first, high bit set on every byte but the last.
fn write_varint(out: &mut Vec<u8>, mut v: u32) {
    while v >= 0x80 {
        out.push((v as u8 & 0x7f) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], ModelError> {
        if self.pos + n > self.buf.len() {
            return Err(ModelError::Truncated);
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8, ModelError> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, ModelError> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, ModelError> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    fn read_varint(&mut self) -> Result<u32, ModelError> {
        let mut v = 0u32;
        let mut shift = 0;
        loop {
            let &b = self.buf.get(self.pos).ok_or(ModelError::Truncated)?;
            self.pos += 1;
            if b < 0x80 {
                // The fifth byte may only carry the top 4 bits of a u32.
                if shift == 28 && b > 0x0f {
                    return Err(ModelError::Corrupt);
                }
                return Ok(v | u32::from(b) << shift);
            }
            if shift == 28 {
                return Err(ModelError::Corrupt);
            }
            v |= u32::from(b & 0x7f) << shift;
            shift += 7;
        }
    }

    fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }

    fn read_f32(&mut self) -> Result<f32, ModelError> {
        let b = self.read_bytes(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
}

impl Model {
    /// Load a model from raw `BLM2` binary bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ModelError> {
        let mut c = Cursor::new(bytes);
        let magic = c.read_bytes(4)?;
        if magic != MAGIC {
            return Err(ModelError::InvalidMagic);
        }
        let version = c.read_u16()?;
        if version != FORMAT_VERSION {
            return Err(ModelError::UnsupportedVersion(version));
        }
        let _flags = c.read_u16()?;
        let num_langs = c.read_u16()? as usize;
        let num_profiles = c.read_u16()? as usize;
        let num_script_models = c.read_u16()? as usize;
        let ngram_min = c.read_u8()?;
        let ngram_max = c.read_u8()?;
        let temperature = c.read_f32()?;

        // Language table
        let mut langs = Vec::with_capacity(num_langs);
        for id in 0..num_langs {
            let code_raw = c.read_bytes(4)?;
            let code = std::str::from_utf8(&code_raw[..3])
                .map_err(|_| ModelError::InvalidUtf8)?
                .to_string();
            let iso1_raw = c.read_bytes(2)?;
            let iso639_1 = if iso1_raw[0] != 0 {
                Some(
                    std::str::from_utf8(iso1_raw)
                        .map_err(|_| ModelError::InvalidUtf8)?
                        .to_string(),
                )
            } else {
                None
            };
            let ps_raw = c.read_u8()?;
            let primary_script = Script::from_u8(ps_raw).ok_or(ModelError::InvalidScript(ps_raw))?;
            let name_len = c.read_u8()? as usize;
            let name_bytes = c.read_bytes(name_len)?;
            let name = std::str::from_utf8(name_bytes)
                .map_err(|_| ModelError::InvalidUtf8)?
                .to_string();
            langs.push(LangInfo {
                id: id as u16,
                code,
                iso639_1,
                primary_script,
                name,
            });
        }

        // Profile table
        let mut profiles = Vec::with_capacity(num_profiles);
        for _ in 0..num_profiles {
            let lang_idx = c.read_u16()?;
            let script_raw = c.read_u8()?;
            let _pad = c.read_u8()?;
            let script = Script::from_u8(script_raw).ok_or(ModelError::InvalidScript(script_raw))?;
            let scale = c.read_f32()?;
            let bias = c.read_f32()?;
            profiles.push(ProfileMeta {
                lang_idx,
                script,
                scale,
                bias,
            });
        }

        // Script models
        let mut script_models: Vec<Option<ScriptModel>> = vec![None; NUM_SCRIPTS];
        for _ in 0..num_script_models {
            let script_raw = c.read_u8()?;
            let _pad = c.read_u8()?;
            let script = Script::from_u8(script_raw).ok_or(ModelError::InvalidScript(script_raw))?;
            let num_cls = c.read_u16()? as usize;

            let mut profile_indices = Vec::with_capacity(num_cls);
            let mut local_scales = Vec::with_capacity(num_cls);
            let mut local_biases = Vec::with_capacity(num_cls);
            for _ in 0..num_cls {
                let pidx = c.read_u16()?;
                profile_indices.push(pidx);
                let p = profiles.get(pidx as usize).ok_or(ModelError::Corrupt)?;
                local_scales.push(p.scale);
                local_biases.push(p.bias);
            }

            let num_features = c.read_u32()? as usize;
            let total_postings = c.read_u32()? as usize;

            // Every feature and posting takes at least one byte, so larger counts are
            // truncated input; checking first keeps a bad header from allocating gigabytes.
            if num_features > c.remaining() || total_postings > c.remaining() {
                return Err(ModelError::Truncated);
            }

            // Feature hashes: varint deltas (first one absolute), strictly ascending.
            let mut feature_hashes = Vec::with_capacity(num_features);
            let mut prev = 0u32;
            for i in 0..num_features {
                let delta = c.read_varint()?;
                if i > 0 && delta == 0 {
                    return Err(ModelError::Corrupt);
                }
                prev = prev.checked_add(delta).ok_or(ModelError::Corrupt)?;
                feature_hashes.push(prev);
            }

            // Posting-list lengths -> CSR offsets.
            let mut posting_offsets = Vec::with_capacity(if num_features > 0 { num_features + 1 } else { 0 });
            let mut end = 0u32;
            if num_features > 0 {
                posting_offsets.push(end);
                for _ in 0..num_features {
                    end = end.checked_add(c.read_varint()?).ok_or(ModelError::Corrupt)?;
                    posting_offsets.push(end);
                }
            }
            if end as usize != total_postings {
                return Err(ModelError::Corrupt);
            }

            // Class ids: varint deltas within each list (first one absolute).
            let mut posting_classes = Vec::with_capacity(total_postings);
            for w in posting_offsets.windows(2) {
                let mut cls = 0u32;
                for _ in w[0]..w[1] {
                    cls = cls.checked_add(c.read_varint()?).ok_or(ModelError::Corrupt)?;
                    if cls as usize >= num_cls {
                        return Err(ModelError::Corrupt);
                    }
                    posting_classes.push(cls as u16);
                }
            }

            let w_bytes = c.read_bytes(total_postings)?;
            let posting_weights: Vec<i8> = w_bytes.iter().map(|&b| b as i8).collect();

            let hash_buckets = if num_features > 0 {
                ScriptModel::build_buckets(&feature_hashes)
            } else {
                Vec::new()
            };

            let mut seen_langs: Vec<u16> = profile_indices
                .iter()
                .map(|&pidx| profiles[pidx as usize].lang_idx)
                .collect();
            seen_langs.sort_unstable();
            let has_duplicate_langs = seen_langs.windows(2).any(|w| w[0] == w[1]);

            script_models[script as usize] = Some(ScriptModel {
                script,
                profile_indices,
                local_scales,
                local_biases,
                feature_hashes,
                posting_offsets,
                posting_classes,
                posting_weights,
                hash_buckets,
                has_duplicate_langs,
            });
        }

        Ok(Self {
            ngram_min,
            ngram_max,
            temperature,
            langs,
            profiles,
            script_models,
        })
    }

    /// Serialize this model to `BLM2` binary bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(1024 * 1024);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&(self.langs.len() as u16).to_le_bytes());
        out.extend_from_slice(&(self.profiles.len() as u16).to_le_bytes());
        let active_scripts = self.script_models.iter().filter(|s| s.is_some()).count() as u16;
        out.extend_from_slice(&active_scripts.to_le_bytes());
        out.push(self.ngram_min);
        out.push(self.ngram_max);
        out.extend_from_slice(&self.temperature.to_le_bytes());

        // Languages
        for lang in &self.langs {
            let cb = lang.code.as_bytes();
            let mut code4 = [0u8; 4];
            for i in 0..cb.len().min(3) {
                code4[i] = cb[i];
            }
            out.extend_from_slice(&code4);
            let mut iso1 = [0u8; 2];
            if let Some(ref s1) = lang.iso639_1 {
                let b1 = s1.as_bytes();
                if b1.len() >= 2 {
                    iso1[0] = b1[0];
                    iso1[1] = b1[1];
                }
            }
            out.extend_from_slice(&iso1);
            out.push(lang.primary_script as u8);
            let nb = lang.name.as_bytes();
            let nlen = nb.len().min(255);
            out.push(nlen as u8);
            out.extend_from_slice(&nb[..nlen]);
        }

        // Profiles
        for p in &self.profiles {
            out.extend_from_slice(&p.lang_idx.to_le_bytes());
            out.push(p.script as u8);
            out.push(0u8);
            out.extend_from_slice(&p.scale.to_le_bytes());
            out.extend_from_slice(&p.bias.to_le_bytes());
        }

        // Script models
        for sm_opt in &self.script_models {
            let Some(sm) = sm_opt else { continue };
            out.push(sm.script as u8);
            out.push(0u8);
            out.extend_from_slice(&(sm.profile_indices.len() as u16).to_le_bytes());
            for &pidx in &sm.profile_indices {
                out.extend_from_slice(&pidx.to_le_bytes());
            }
            out.extend_from_slice(&(sm.feature_hashes.len() as u32).to_le_bytes());
            out.extend_from_slice(&(sm.posting_classes.len() as u32).to_le_bytes());
            // Feature hashes: varint deltas (first one absolute).
            let mut prev = 0u32;
            for (i, &h) in sm.feature_hashes.iter().enumerate() {
                assert!(i == 0 || h > prev, "feature_hashes must be strictly ascending");
                write_varint(&mut out, h - prev);
                prev = h;
            }
            // Posting-list lengths: one varint per feature.
            for w in sm.posting_offsets.windows(2) {
                write_varint(&mut out, w[1] - w[0]);
            }
            // Class ids: varint deltas within each list, sorted by class. Weights follow in
            // the same order, one byte each.
            let mut weights = Vec::with_capacity(sm.posting_weights.len());
            let mut list: Vec<(u16, i8)> = Vec::new();
            for w in sm.posting_offsets.windows(2) {
                let (a, e) = (w[0] as usize, w[1] as usize);
                list.clear();
                list.extend(sm.posting_classes[a..e].iter().copied().zip(sm.posting_weights[a..e].iter().copied()));
                list.sort_by_key(|&(cls, _)| cls);
                let mut prev = 0u16;
                for &(cls, weight) in &list {
                    write_varint(&mut out, u32::from(cls - prev));
                    prev = cls;
                    weights.push(weight as u8);
                }
            }
            out.extend_from_slice(&weights);
        }

        out
    }

    /// Detect top-`k` candidate languages for `text` under optional allow/deny filters.
    pub fn detect_top_k(&self, text: &str, k: usize, options: &Options) -> Vec<Info> {
        if k == 0 || text.is_empty() {
            return Vec::new();
        }
        let script_profile = ScriptProfile::from_text(text);
        let Some(script) = script_profile.dominant_script() else {
            return Vec::new();
        };

        let Some(sm) = &self.script_models[script as usize] else {
            return Vec::new();
        };

        let num_cls = sm.profile_indices.len();
        if num_cls == 0 {
            return Vec::new();
        }

        // Single-language script fast path (O(1)!)
        if num_cls == 1 {
            let pidx = sm.profile_indices[0] as usize;
            let li = &self.langs[self.profiles[pidx].lang_idx as usize];
            let lang = Lang::from_code(&li.code).unwrap();
            if !options.is_allowed(lang) {
                return Vec::new();
            }
            return vec![Info {
                lang,
                name: li.name.clone(),
                iso639_1: li.iso639_1.clone(),
                script,
                confidence: 1.0,
                is_reliable: script_profile.total >= 3,
            }];
        }

        // Extract L2-normalized sublinear-TF char n-gram features
        let features = extract_weighted_features(text, script, self.ngram_min, self.ngram_max);
        if features.is_empty() {
            return Vec::new();
        }

        // Sparse inverted-index accumulation (quantized i8 weights)
        let mut scores = vec![0.0f32; num_cls];
        let mut matched_features = 0usize;
        for &(hash, q_tf) in &features {
            if let Some(fidx) = sm.find_feature(hash) {
                matched_features += 1;
                let start = sm.posting_offsets[fidx] as usize;
                let end = sm.posting_offsets[fidx + 1] as usize;
                let classes = &sm.posting_classes[start..end];
                let weights = &sm.posting_weights[start..end];
                for i in 0..classes.len() {
                    let c = classes[i] as usize;
                    scores[c] += q_tf * (weights[i] as f32);
                }
            }
        }

        if matched_features == 0 {
            return Vec::new();
        }

        // Apply per-class dequantization scale and bias + allow/deny filtering
        // Only deduplicate by lang_idx when this script actually has multi-profile languages
        // (e.g. Han Simplified + Traditional Mandarin), keeping Latin strictly O(C)!
        let mut best_by_lang: Vec<(u16, f32)> = Vec::with_capacity(num_cls);
        if sm.has_duplicate_langs {
            for c in 0..num_cls {
                let pidx = sm.profile_indices[c] as usize;
                let lang_idx = self.profiles[pidx].lang_idx;
                let li = &self.langs[lang_idx as usize];
                let lang = Lang::from_code(&li.code).unwrap();
                if !options.is_allowed(lang) {
                    continue;
                }
                let raw = scores[c] * sm.local_scales[c] + sm.local_biases[c];
                if let Some(existing) = best_by_lang.iter_mut().find(|(l, _)| *l == lang_idx) {
                    if raw > existing.1 {
                        existing.1 = raw;
                    }
                } else {
                    best_by_lang.push((lang_idx, raw));
                }
            }
        } else {
            for c in 0..num_cls {
                let pidx = sm.profile_indices[c] as usize;
                let lang_idx = self.profiles[pidx].lang_idx;
                let li = &self.langs[lang_idx as usize];
                let lang = Lang::from_code(&li.code).unwrap();
                if !options.is_allowed(lang) {
                    continue;
                }
                let raw = scores[c] * sm.local_scales[c] + sm.local_biases[c];
                best_by_lang.push((lang_idx, raw));
            }
        }

        if best_by_lang.is_empty() {
            return Vec::new();
        }

        // Sort descending by raw score
        best_by_lang.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        // Temperature-scaled softmax over allowed candidates for calibrated confidence
        let temp = if self.temperature > 0.0 {
            self.temperature
        } else {
            1.0
        };
        let max_s = best_by_lang[0].1;
        let mut sum_exp = 0.0f64;
        for &(_, s) in &best_by_lang {
            let z = ((s - max_s) / temp) as f64;
            if z > -60.0 {
                sum_exp += z.exp();
            }
        }

        let top_conf = (1.0 / sum_exp).clamp(0.0, 1.0);
        let second_margin = if best_by_lang.len() >= 2 {
            (best_by_lang[0].1 - best_by_lang[1].1) as f64
        } else {
            f64::INFINITY
        };

        // Reliability heuristic combining character count, calibrated confidence, and margin
        let is_reliable_top = (script_profile.total >= 20 && top_conf >= 0.35)
            || (script_profile.total >= 10 && top_conf >= 0.65 && second_margin >= 0.5)
            || (best_by_lang.len() == 1 && script_profile.total >= 3);

        let mut results = Vec::with_capacity(k.min(best_by_lang.len()));
        for (rank, &(lang_idx, s)) in best_by_lang.iter().take(k).enumerate() {
            let li = &self.langs[lang_idx as usize];
            let lang = Lang::from_code(&li.code).unwrap();
            let prob = ((((s - max_s) / temp) as f64).exp() / sum_exp).clamp(0.0, 1.0);
            results.push(Info {
                lang,
                name: li.name.clone(),
                iso639_1: li.iso639_1.clone(),
                script,
                confidence: prob,
                is_reliable: rank == 0 && is_reliable_top,
            });
        }

        results
    }

    /// Detect the single most likely language.
    pub fn detect(&self, text: &str, options: &Options) -> Option<Info> {
        self.detect_top_k(text, 1, options).into_iter().next()
    }

    /// List all supported languages in this model.
    pub fn languages(&self) -> &[LangInfo] {
        &self.langs
    }
}
