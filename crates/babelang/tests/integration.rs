use babelang::{Detector, Script, detect, detect_lang, detect_script, detect_top_k, supported_languages};

#[test]
fn test_language_coverage() {
    let langs = supported_languages();
    assert!(langs.len() >= 1000, "expected >= 1000 languages, got {}", langs.len());
    // Spot-check major world languages + low-resource languages
    for code in ["eng", "spa", "fra", "deu", "rus", "ara", "hin", "nep", "cmn", "jpn", "kor", "aai", "aak", "aau", "aaz", "tpi", "ceb", "swa", "amh", "kat", "hye"] {
        assert!(
            langs.iter().any(|l| l.code == code),
            "expected language '{}' to be supported",
            code
        );
    }
}

#[test]
fn test_major_world_languages() {
    let cases = [
        ("eng", Script::Latin, "There is no reason not to learn a new language every few years."),
        ("spa", Script::Latin, "Además de todo lo anteriormente dicho, también encontramos muchos ejemplos."),
        ("fra", Script::Latin, "La commission a annoncé aujourd'hui une nouvelle stratégie pour l'énergie."),
        ("deu", Script::Latin, "Es ist die Zeit des Sommers und des üppigen Wachstums in ganz Europa."),
        ("rus", Script::Cyrillic, "Происхождение названия села в советское время упоминалось в документах."),
        ("nep", Script::Devanagari, "नेपाल हिमालयको काखमा अवस्थित एक सुन्दर र विविधतापूर्ण देश हो।"),
        ("hin", Script::Devanagari, "उन्होंने बताया कि भारत के विभिन्न राज्यों में मौसम बदल रहा है।"),
        ("ara", Script::Arabic, "عندما يريد العالم أن يتكلم، فهو يتحدث بلغة يونيكود في المؤتمر الدولي."),
        ("pes", Script::Arabic, "ایران کشوری در جنوب غربی آسیا است که تاریخ و فرهنگ بسیار کهنی دارد."),
        ("jpn", Script::Japanese, "Rust（ラスト）は並列かつマルチパラダイムのプログラミング言語である。"),
        ("kor", Script::Hangul, "대한민국의 수도는 서울이며 수많은 역사와 문화가 공존하는 도시입니다."),
        ("cmn", Script::Han, "中国科学院今天在北京发布了最新的人工智能研究成果和开源数据集。"),
        ("cmn", Script::Han, "民國卅八年，從南京經廣州、香港返回香日德，並參與了和平解放西藏的談判。"),
        ("kat", Script::Georgian, "მასალა ვიკიპედიიდან — თავისუფალი ენციკლოპედია"),
        ("ell", Script::Greek, "Η Ελλάδα είναι χώρα της νοτιοανατολικής Ευρώπης στη Μεσόγειο."),
        ("heb", Script::Hebrew, "האקדמיה ללשון העברית היא המוסד העליון למדע הלשון העברית."),
        ("tha", Script::Thai, "ประเทศไทยตั้งอยู่ในภูมิภาคเอเชียตะวันออกเฉียงใต้มีวัฒนธรรมอันงดงาม"),
    ];

    for (expected_code, expected_script, text) in cases {
        let info = detect(text).unwrap_or_else(|| panic!("no detection for {}", expected_code));
        assert_eq!(
            info.code(),
            expected_code,
            "expected {}, got {} (conf={:.3}) for {:?}",
            expected_code,
            info.code(),
            info.confidence(),
            text
        );
        assert_eq!(info.script(), expected_script);
        assert!(info.confidence() > 0.2);
    }
}

#[test]
fn test_allowlist_and_denylist() {
    let det = Detector::with_allowlist(["eng", "spa", "fra"]);
    let info = det.detect("Hola, ¿cómo estás hoy?").unwrap();
    assert_eq!(info.code(), "spa");

    // Denylist Spanish -> should pick another allowed Romance language
    let det_deny = Detector::with_denylist(["spa"]);
    let info2 = det_deny.detect("Hola, ¿cómo estás hoy?").unwrap();
    assert_ne!(info2.code(), "spa");
}

#[test]
fn test_top_k_and_edge_cases() {
    assert!(detect("").is_none());
    assert!(detect("1234567890 !@#$%").is_none());
    assert_eq!(detect_script("12345"), None);
    assert_eq!(detect_lang("Hello world, this is English text.").unwrap().code(), "eng");

    let top5 = detect_top_k("The quick brown fox jumps over the lazy dog.", 5);
    assert_eq!(top5.len(), 5);
    assert_eq!(top5[0].code(), "eng");
    // Probabilities must be monotonically non-increasing
    for w in top5.windows(2) {
        assert!(w[0].confidence() >= w[1].confidence());
    }
}
