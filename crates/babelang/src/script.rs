//! Fast Unicode script detection covering all major and minority scripts
//! represented across the training corpora and FLORES-200.

use std::fmt;

/// Writing system (Unicode script) detected in input text.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum Script {
    Latin = 0,
    Cyrillic = 1,
    Arabic = 2,
    Devanagari = 3,
    Bengali = 4,
    Gujarati = 5,
    Gurmukhi = 6,
    Oriya = 7,
    Tamil = 8,
    Telugu = 9,
    Kannada = 10,
    Malayalam = 11,
    Sinhala = 12,
    Thai = 13,
    Lao = 14,
    Myanmar = 15,
    Khmer = 16,
    Tibetan = 17,
    Ethiopic = 18,
    Hebrew = 19,
    Greek = 20,
    Georgian = 21,
    Armenian = 22,
    Han = 23,
    Japanese = 24,
    Hangul = 25,
    Coptic = 26,
    Syriac = 27,
    Thaana = 28,
    CanadianAboriginal = 29,
    Cherokee = 30,
    Tifinagh = 31,
    OlChiki = 32,
    MeeteiMayek = 33,
    Nko = 34,
    Mongolian = 35,
    Javanese = 36,
    Lisu = 37,
    Miao = 38,
    Adlam = 39,
    Batak = 40,
    Buginese = 41,
    Balinese = 42,
    Sundanese = 43,
    Tagalog = 44,
    Vai = 45,
    Bopomofo = 46,
    Glagolitic = 47,
}

pub const NUM_SCRIPTS: usize = 48;

impl Script {
    /// Convert a raw u8 tag into a `Script`.
    pub fn from_u8(v: u8) -> Option<Self> {
        if (v as usize) < NUM_SCRIPTS {
            // SAFETY: repr(u8) contiguous enum 0..NUM_SCRIPTS
            Some(unsafe { std::mem::transmute::<u8, Script>(v) })
        } else {
            None
        }
    }

    /// ISO 15924 4-letter script code.
    pub const fn iso15924(self) -> &'static str {
        match self {
            Script::Latin => "Latn",
            Script::Cyrillic => "Cyrl",
            Script::Arabic => "Arab",
            Script::Devanagari => "Deva",
            Script::Bengali => "Beng",
            Script::Gujarati => "Gujr",
            Script::Gurmukhi => "Guru",
            Script::Oriya => "Orya",
            Script::Tamil => "Taml",
            Script::Telugu => "Telu",
            Script::Kannada => "Knda",
            Script::Malayalam => "Mlym",
            Script::Sinhala => "Sinh",
            Script::Thai => "Thai",
            Script::Lao => "Laoo",
            Script::Myanmar => "Mymr",
            Script::Khmer => "Khmr",
            Script::Tibetan => "Tibt",
            Script::Ethiopic => "Ethi",
            Script::Hebrew => "Hebr",
            Script::Greek => "Grek",
            Script::Georgian => "Geor",
            Script::Armenian => "Armn",
            Script::Han => "Hani",
            Script::Japanese => "Jpan",
            Script::Hangul => "Hang",
            Script::Coptic => "Copt",
            Script::Syriac => "Syrc",
            Script::Thaana => "Thaa",
            Script::CanadianAboriginal => "Cans",
            Script::Cherokee => "Cher",
            Script::Tifinagh => "Tfng",
            Script::OlChiki => "Olck",
            Script::MeeteiMayek => "Mtei",
            Script::Nko => "Nkoo",
            Script::Mongolian => "Mong",
            Script::Javanese => "Java",
            Script::Lisu => "Lisu",
            Script::Miao => "Plrd",
            Script::Adlam => "Adlm",
            Script::Batak => "Batk",
            Script::Buginese => "Bugi",
            Script::Balinese => "Bali",
            Script::Sundanese => "Sund",
            Script::Tagalog => "Tglg",
            Script::Vai => "Vaii",
            Script::Bopomofo => "Bopo",
            Script::Glagolitic => "Glag",
        }
    }

    /// Human-readable English script name.
    pub const fn name(self) -> &'static str {
        match self {
            Script::Latin => "Latin",
            Script::Cyrillic => "Cyrillic",
            Script::Arabic => "Arabic",
            Script::Devanagari => "Devanagari",
            Script::Bengali => "Bengali",
            Script::Gujarati => "Gujarati",
            Script::Gurmukhi => "Gurmukhi",
            Script::Oriya => "Oriya",
            Script::Tamil => "Tamil",
            Script::Telugu => "Telugu",
            Script::Kannada => "Kannada",
            Script::Malayalam => "Malayalam",
            Script::Sinhala => "Sinhala",
            Script::Thai => "Thai",
            Script::Lao => "Lao",
            Script::Myanmar => "Myanmar",
            Script::Khmer => "Khmer",
            Script::Tibetan => "Tibetan",
            Script::Ethiopic => "Ethiopic",
            Script::Hebrew => "Hebrew",
            Script::Greek => "Greek",
            Script::Georgian => "Georgian",
            Script::Armenian => "Armenian",
            Script::Han => "Han",
            Script::Japanese => "Japanese",
            Script::Hangul => "Hangul",
            Script::Coptic => "Coptic",
            Script::Syriac => "Syriac",
            Script::Thaana => "Thaana",
            Script::CanadianAboriginal => "Canadian Aboriginal",
            Script::Cherokee => "Cherokee",
            Script::Tifinagh => "Tifinagh",
            Script::OlChiki => "Ol Chiki",
            Script::MeeteiMayek => "Meetei Mayek",
            Script::Nko => "N'Ko",
            Script::Mongolian => "Mongolian",
            Script::Javanese => "Javanese",
            Script::Lisu => "Lisu",
            Script::Miao => "Miao",
            Script::Adlam => "Adlam",
            Script::Batak => "Batak",
            Script::Buginese => "Buginese",
            Script::Balinese => "Balinese",
            Script::Sundanese => "Sundanese",
            Script::Tagalog => "Tagalog",
            Script::Vai => "Vai",
            Script::Bopomofo => "Bopomofo",
            Script::Glagolitic => "Glagolitic",
        }
    }

    /// Whether this script is primarily logographic / syllabic where 1-2 grams work best.
    pub const fn is_cjk(self) -> bool {
        matches!(self, Script::Han | Script::Japanese)
    }
}

impl fmt::Display for Script {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Classify a single Unicode scalar value into its `Script` (if alphabetic / script-bearing).
#[inline]
pub fn char_script(ch: char) -> Option<Script> {
    let cp = ch as u32;
    // Ultra-fast ASCII path
    if cp < 0x0080 {
        return if ch.is_ascii_alphabetic() {
            Some(Script::Latin)
        } else {
            None
        };
    }

    // Exclude all Unicode digits and common script-specific punctuation so they act as word boundaries
    if ch.is_numeric()
        || matches!(
            cp,
            0x0589
                | 0x05BE
                | 0x05C0
                | 0x05C3
                | 0x05C6
                | 0x060C
                | 0x061B
                | 0x061F
                | 0x06D4
                | 0x0964..=0x0965
                | 0x0970
                | 0x0F04..=0x0F14
                | 0x104A..=0x104F
                | 0x1360..=0x1368
                | 0x17D4..=0x17DA
        )
    {
        return None;
    }

    match cp {
        // Latin Extended (Latin-1 letters, Latin-A, Latin-B, IPA, Phonetic, Latin Extended Additional, Latin-C/D/E)
        0x00C0..=0x00D6
        | 0x00D8..=0x00F6
        | 0x00F8..=0x02AF
        | 0x1D00..=0x1DBF
        | 0x1E00..=0x1EFF
        | 0x2C60..=0x2C7F
        | 0xA720..=0xA7FF
        | 0xAB30..=0xAB6F => Some(Script::Latin),

        // Greek & Coptic (separate Coptic block 0x03E2..=0x03EF + 0x2C80..=0x2CFF)
        0x0370..=0x03E1 | 0x03F0..=0x03FF | 0x1F00..=0x1FFF => Some(Script::Greek),
        0x03E2..=0x03EF | 0x2C80..=0x2CFF => Some(Script::Coptic),

        // Cyrillic
        0x0400..=0x052F | 0x1C80..=0x1C8F | 0x2DE0..=0x2DFF | 0xA640..=0xA69F => {
            Some(Script::Cyrillic)
        }

        // Armenian
        0x0530..=0x058F | 0xFB13..=0xFB17 => Some(Script::Armenian),

        // Hebrew
        0x0590..=0x05FF | 0xFB1D..=0xFB4F => Some(Script::Hebrew),

        // Arabic
        0x0600..=0x06FF
        | 0x0750..=0x077F
        | 0x0870..=0x08FF
        | 0xFB50..=0xFDFF
        | 0xFE70..=0xFEFF => Some(Script::Arabic),

        // Syriac
        0x0700..=0x074F | 0x0860..=0x086F => Some(Script::Syriac),

        // Thaana
        0x0780..=0x07BF => Some(Script::Thaana),

        // N'Ko
        0x07C0..=0x07FF => Some(Script::Nko),

        // Devanagari
        0x0900..=0x097F | 0xA8E0..=0xA8FF | 0x11B00..=0x11B5F => Some(Script::Devanagari),

        // Bengali
        0x0980..=0x09FF => Some(Script::Bengali),

        // Gurmukhi
        0x0A00..=0x0A7F => Some(Script::Gurmukhi),

        // Gujarati
        0x0A80..=0x0AFF => Some(Script::Gujarati),

        // Oriya (Odia)
        0x0B00..=0x0B7F => Some(Script::Oriya),

        // Tamil
        0x0B80..=0x0BFF => Some(Script::Tamil),

        // Telugu
        0x0C00..=0x0C7F => Some(Script::Telugu),

        // Kannada
        0x0C80..=0x0CFF => Some(Script::Kannada),

        // Malayalam
        0x0D00..=0x0D7F => Some(Script::Malayalam),

        // Sinhala
        0x0D80..=0x0DFF => Some(Script::Sinhala),

        // Thai
        0x0E00..=0x0E7F => Some(Script::Thai),

        // Lao
        0x0E80..=0x0EFF => Some(Script::Lao),

        // Tibetan
        0x0F00..=0x0FFF => Some(Script::Tibetan),

        // Myanmar
        0x1000..=0x109F | 0xA9E0..=0xA9FF | 0xAA60..=0xAA7F => Some(Script::Myanmar),

        // Georgian
        0x10A0..=0x10FF | 0x1C90..=0x1CBF | 0x2D00..=0x2D2F => Some(Script::Georgian),

        // Hangul
        0x1100..=0x11FF | 0x3130..=0x318F | 0xA960..=0xA97F | 0xAC00..=0xD7FF => {
            Some(Script::Hangul)
        }

        // Ethiopic
        0x1200..=0x139F | 0x2D80..=0x2DDF | 0xAB00..=0xAB2F | 0x1E7E0..=0x1E7FF => {
            Some(Script::Ethiopic)
        }

        // Cherokee
        0x13A0..=0x13FF | 0xAB70..=0xABBF => Some(Script::Cherokee),

        // Unified Canadian Aboriginal Syllabics
        0x1400..=0x167F | 0x18B0..=0x18FF | 0x11AB0..=0x11ABF => {
            Some(Script::CanadianAboriginal)
        }

        // Tagalog
        0x1700..=0x171F => Some(Script::Tagalog),

        // Khmer
        0x1780..=0x17FF | 0x19E0..=0x19FF => Some(Script::Khmer),

        // Mongolian
        0x1800..=0x18AF => Some(Script::Mongolian),

        // Buginese
        0x1A00..=0x1A1F => Some(Script::Buginese),

        // Balinese
        0x1B00..=0x1B7F => Some(Script::Balinese),

        // Sundanese
        0x1B80..=0x1BBF => Some(Script::Sundanese),

        // Batak
        0x1BC0..=0x1BFF => Some(Script::Batak),

        // Ol Chiki
        0x1C50..=0x1C7F => Some(Script::OlChiki),

        // Glagolitic
        0x2C00..=0x2C5F => Some(Script::Glagolitic),

        // Tifinagh
        0x2D30..=0x2D7F => Some(Script::Tifinagh),

        // Japanese Kana (Hiragana + Katakana + Halfwidth Katakana)
        0x3040..=0x309F | 0x30A0..=0x30FF | 0x31F0..=0x31FF | 0xFF66..=0xFF9F => {
            Some(Script::Japanese)
        }

        // Bopomofo
        0x3100..=0x312F | 0x31A0..=0x31BF => Some(Script::Bopomofo),

        // CJK Unified Ideographs (Han)
        0x3400..=0x4DBF
        | 0x4E00..=0x9FFF
        | 0xF900..=0xFAFF
        | 0x20000..=0x2EBEF
        | 0x30000..=0x323AF => Some(Script::Han),

        // Lisu
        0xA4D0..=0xA4FF => Some(Script::Lisu),

        // Vai
        0xA500..=0xA63F => Some(Script::Vai),

        // Javanese
        0xA980..=0xA9DF => Some(Script::Javanese),

        // Meetei Mayek
        0xAAE0..=0xAAFF | 0xABC0..=0xABFF => Some(Script::MeeteiMayek),

        // Miao
        0x16F00..=0x16F9F => Some(Script::Miao),

        // Adlam
        0x1E900..=0x1E95F => Some(Script::Adlam),

        _ => None,
    }
}

/// Detailed script counts from scanning an input text.
#[derive(Debug, Clone)]
pub struct ScriptProfile {
    pub counts: [u32; NUM_SCRIPTS],
    pub total: u32,
}

impl ScriptProfile {
    /// Scan a text and count characters belonging to each script.
    pub fn from_text(text: &str) -> Self {
        let mut counts = [0u32; NUM_SCRIPTS];
        let mut total = 0u32;
        for ch in text.chars() {
            if let Some(s) = char_script(ch) {
                counts[s as usize] += 1;
                total += 1;
            }
        }
        Self { counts, total }
    }

    /// Return the dominant script, with Japanese Kana+Han disambiguation.
    pub fn dominant_script(&self) -> Option<Script> {
        if self.total == 0 {
            return None;
        }
        let han = self.counts[Script::Han as usize];
        let jpn = self.counts[Script::Japanese as usize];
        let cjk_total = han + jpn;

        // Find highest non-CJK script
        let mut best_script = Script::Latin;
        let mut best_count = 0u32;
        for i in 0..NUM_SCRIPTS {
            if i == Script::Han as usize || i == Script::Japanese as usize {
                continue;
            }
            if self.counts[i] > best_count {
                best_count = self.counts[i];
                best_script = Script::from_u8(i as u8).unwrap();
            }
        }

        if cjk_total > best_count {
            // If >= 4% of CJK characters are Hiragana/Katakana, it's Japanese!
            if jpn > 0 && (jpn as f32 / cjk_total as f32) >= 0.04 {
                return Some(Script::Japanese);
            }
            return Some(Script::Han);
        }

        if best_count > 0 {
            Some(best_script)
        } else {
            None
        }
    }
}

/// Detect the dominant writing system (`Script`) of a text.
pub fn detect_script(text: &str) -> Option<Script> {
    ScriptProfile::from_text(text).dominant_script()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_basic_scripts() {
        assert_eq!(detect_script("Hello world"), Some(Script::Latin));
        assert_eq!(detect_script("नमस्ते संसार"), Some(Script::Devanagari));
        assert_eq!(detect_script("Привет мир"), Some(Script::Cyrillic));
        assert_eq!(detect_script("مرحبا بالعالم"), Some(Script::Arabic));
        assert_eq!(detect_script("Rust（ラスト）はプログラミング言語である"), Some(Script::Japanese));
        assert_eq!(detect_script("你好世界，欢迎来到北京"), Some(Script::Han));
        assert_eq!(detect_script("안녕하세요 세계"), Some(Script::Hangul));
        assert_eq!(detect_script("12345 !!!"), None);
    }
}
