//! Deterministic text normalization and character n-gram feature hashing.
//! Shared verbatim between `babelang-train` and `babelang` inference so there is
//! zero train/serve skew.

use crate::script::{Script, char_script};

/// Fast deterministic 64-bit FNV-1a folded into a high-entropy 32-bit feature hash.
/// Includes the n-gram order `n` in the hash seed so 1-grams, 2-grams, etc. never collide.
#[inline]
pub fn hash_ngram(n: u8, bytes: &[u8]) -> u32 {
    let mut h: u64 = 0xcbf29ce484222325 ^ (n as u64).wrapping_mul(0x9e3779b97f4a7c15);
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    // Murmur3-style finalizer avalanche before folding to u32
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51afd7ed558ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ceb9fe1a85ec53);
    h ^= h >> 33;
    (h ^ (h >> 32)) as u32
}

/// Optional vocalization/cantillation marks (Arabic tashkeel/harakat & tatweel, Hebrew niqqud,
/// Syriac vowels, Unicode bidi/invisible controls) that vary wildly between formal, fully pointed text
/// and everyday web text (usually unvowelized).
/// Skipping them silently (without breaking words) aligns pointed and unpointed text seamlessly!
#[inline]
fn is_skippable_mark(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x0591..=0x05BD // Hebrew cantillation & niqqud
        | 0x05BF | 0x05C1..=0x05C2 | 0x05C4..=0x05C5 | 0x05C7
        | 0x0610..=0x061A | 0x0640 | 0x064B..=0x065F | 0x0670 | 0x06D6..=0x06ED // Arabic harakat & tatweel
        | 0x0730..=0x074A // Syriac vowel marks
        | 0x00AD          // soft hyphen
        | 0x200B | 0x200E..=0x200F | 0x202A..=0x202E | 0x2060..=0x206F | 0xFEFF
    )
}

#[inline]
fn is_combining_mark(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x0300..=0x036F   // Combining Diacritical Marks (Latin/Greek/etc.)
        | 0x0483..=0x0489 // Cyrillic combining
        | 0x0900..=0x0903 | 0x093A..=0x094F | 0x0951..=0x0957 | 0x0962..=0x0963 // Devanagari matras/virama
        | 0x1AB0..=0x1AFF // Combining Diacritical Marks Extended
        | 0x1DC0..=0x1DFF // Combining Diacritical Marks Supplement
        | 0x20D0..=0x20FF
        | 0xFE20..=0xFE2F
    )
}

/// Glottal stop / apostrophe characters that are phonemic in many PNG, Polynesian,
/// Mayan, African, and Turkic orthographies (e.g. Hawaiian ʻ, Navajo ʼ, Uzbek oʻ).
#[inline]
fn is_glottal_or_apostrophe(ch: char) -> bool {
    matches!(
        ch,
        '\'' | '\u{2019}' | '\u{02BC}' | '\u{02BB}' | '\u{A78C}' | '\u{A78B}' | '\u{02C0}' | '\u{0294}'
    )
}

/// Normalize text for n-gram extraction, keeping characters relevant to `target_script`
/// (plus combining marks and internal apostrophes/glottal stops), lowercasing, and
/// collapsing non-word spans to single spaces with leading & trailing spaces.
pub fn normalize_for_script(text: &str, target_script: Script, out: &mut String) {
    out.clear();
    out.push(' ');
    let mut last_was_space = true;

    let chars: Vec<char> = text.chars().collect();
    let len = chars.len();

    for i in 0..len {
        let ch = chars[i];
        if is_skippable_mark(ch) {
            continue;
        }
        let keep_char = if let Some(s) = char_script(ch) {
            // For Japanese, keep both Kana and Han characters
            s == target_script
                || (target_script == Script::Japanese && s == Script::Han)
                || (target_script == Script::Han && s == Script::Japanese)
        } else if is_combining_mark(ch) {
            !last_was_space
        } else if is_glottal_or_apostrophe(ch) {
            // Keep apostrophe/glottal if adjacent to a target-script char
            let prev_ok = i > 0 && char_script(chars[i - 1]).is_some();
            let next_ok = i + 1 < len && char_script(chars[i + 1]).is_some();
            prev_ok || next_ok
        } else {
            false
        };

        if keep_char {
            if is_glottal_or_apostrophe(ch) {
                // Canonicalize curly/modifier apostrophes to ASCII '\'' so orthographies match
                out.push('\'');
            } else {
                for lc in ch.to_lowercase() {
                    out.push(lc);
                }
            }
            last_was_space = false;
        } else if !last_was_space {
            out.push(' ');
            last_was_space = true;
        }
    }

    if !last_was_space {
        out.push(' ');
    }
}

/// Extract hashed character n-grams with sublinear term frequency weights:
/// `(hash, 1.0 + ln(count))`, L2-normalized to unit length!
///
/// For CJK (`Han` / `Japanese`), uses 1-grams and 2-grams (no spaces).
/// For alphabetic/abugida/abjad scripts, uses `ngram_min..=ngram_max` (default 1..=4).
pub fn extract_weighted_features(
    text: &str,
    script: Script,
    ngram_min: u8,
    ngram_max: u8,
) -> Vec<(u32, f32)> {
    let mut norm = String::with_capacity(text.len() + 2);
    normalize_for_script(text, script, &mut norm);

    // Collect byte offsets of each char boundary for O(1) char-window slicing
    let mut offsets: Vec<usize> = Vec::with_capacity(norm.len() + 1);
    for (idx, _) in norm.char_indices() {
        offsets.push(idx);
    }
    offsets.push(norm.len());
    let num_chars = offsets.len() - 1;
    if num_chars <= 1 {
        return Vec::new();
    }

    let bytes = norm.as_bytes();
    let (eff_min, eff_max) = if script.is_cjk() {
        (1u8, 2u8)
    } else {
        (ngram_min, ngram_max)
    };

    // Estimate capacity
    let est = num_chars.saturating_mul((eff_max - eff_min + 1) as usize);
    let mut raw_hashes: Vec<u32> = Vec::with_capacity(est);

    for n in eff_min..=eff_max {
        let nu = n as usize;
        if num_chars < nu {
            continue;
        }
        for i in 0..=(num_chars - nu) {
            let slice = &bytes[offsets[i]..offsets[i + nu]];
            // Skip pure single-space unigram
            if nu == 1 && slice == b" " {
                continue;
            }
            // Skip n-grams that are just spaces or start+end with space if len==2
            if nu == 2 && slice[0] == b' ' && slice[1] == b' ' {
                continue;
            }
            raw_hashes.push(hash_ngram(n, slice));
        }
    }

    if raw_hashes.is_empty() {
        return Vec::new();
    }

    // Sort & RLE-aggregate counts (avoids HashMap overhead completely!)
    raw_hashes.sort_unstable();

    let mut features: Vec<(u32, f32)> = Vec::with_capacity(raw_hashes.len() / 2 + 1);
    let mut norm_sq = 0.0f32;
    let mut i = 0;
    while i < raw_hashes.len() {
        let h = raw_hashes[i];
        let mut j = i + 1;
        while j < raw_hashes.len() && raw_hashes[j] == h {
            j += 1;
        }
        let count = (j - i) as f32;
        let tf = 1.0 + count.ln();
        norm_sq += tf * tf;
        features.push((h, tf));
        i = j;
    }

    // L2-normalize feature vector so scoring is length-invariant!
    let inv_norm = if norm_sq > 0.0 {
        1.0 / norm_sq.sqrt()
    } else {
        1.0
    };
    for (_, w) in &mut features {
        *w *= inv_norm;
    }

    features
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_normalize_and_extract() {
        let mut out = String::new();
        normalize_for_script("Hello, World! 123", Script::Latin, &mut out);
        assert_eq!(out, " hello world ");

        let feats = extract_weighted_features("Hello world", Script::Latin, 1, 4);
        assert!(!feats.is_empty());
        let l2: f32 = feats.iter().map(|(_, w)| w * w).sum();
        assert!((l2 - 1.0).abs() < 1e-4);
    }
}
