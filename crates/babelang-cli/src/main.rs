use std::io::{self, Read, Write};

use babelang::{Detector, detect_script};

fn usage() {
    eprintln!(
        "babelang - Fast language detection for 1,000+ languages\n\n\
         USAGE:\n\
           babelang [OPTIONS] [TEXT...]\n\
           echo \"Hola mundo\" | babelang [OPTIONS]\n\n\
         OPTIONS:\n\
           -k, --top <N>         Show top N candidates (default: 1)\n\
           -j, --json            Output JSON\n\
           -a, --allow <CODES>   Comma-separated ISO 639-3 allowlist (e.g. eng,spa,nep)\n\
           -d, --deny <CODES>    Comma-separated ISO 639-3 denylist\n\
           -m, --model <PATH>    Load external .blm model file instead of embedded model\n\
           -l, --list-langs      List all supported languages\n\
           -V, --version         Show version\n\
           -h, --help            Show help"
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut top_k = 1usize;
    let mut json_out = false;
    let mut allow: Option<String> = None;
    let mut deny: Option<String> = None;
    let mut model_path: Option<String> = None;
    let mut list_langs = false;
    let mut text_parts: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                usage();
                return;
            }
            "-V" | "--version" => {
                println!("babelang {}", env!("CARGO_PKG_VERSION"));
                return;
            }
            "-j" | "--json" => json_out = true,
            "-l" | "--list-langs" => list_langs = true,
            "-k" | "--top" => {
                i += 1;
                if i < args.len() {
                    top_k = args[i].parse().unwrap_or(1);
                }
            }
            "-a" | "--allow" => {
                i += 1;
                if i < args.len() {
                    allow = Some(args[i].clone());
                }
            }
            "-d" | "--deny" => {
                i += 1;
                if i < args.len() {
                    deny = Some(args[i].clone());
                }
            }
            "-m" | "--model" => {
                i += 1;
                if i < args.len() {
                    model_path = Some(args[i].clone());
                }
            }
            other => text_parts.push(other.to_string()),
        }
        i += 1;
    }

    let mut det = if let Some(ref p) = model_path {
        let bytes = std::fs::read(p).expect("failed to read model file");
        Detector::from_bytes(&bytes).expect("invalid BLM1 model")
    } else {
        Detector::new()
    };

    if let Some(ref a) = allow {
        det = det.allowlist(a.split(',').map(|s| s.trim()));
    } else if let Some(ref d) = deny {
        det = det.denylist(d.split(',').map(|s| s.trim()));
    }

    if list_langs {
        let langs = det.languages();
        let mut out = io::BufWriter::new(io::stdout().lock());
        if json_out {
            let _ = writeln!(out, "{}", serde_json::to_string_pretty(langs).unwrap());
        } else {
            let _ = writeln!(out, "Supported languages: {}", langs.len());
            for l in langs {
                let iso1 = l.iso639_1.as_deref().unwrap_or("--");
                if writeln!(
                    out,
                    "{}\t{}\t{}\t{}",
                    l.code,
                    iso1,
                    l.primary_script.iso15924(),
                    l.name
                )
                .is_err()
                {
                    break;
                }
            }
        }
        return;
    }

    let text = if !text_parts.is_empty() {
        text_parts.join(" ")
    } else {
        let mut buf = String::new();
        io::stdin().read_to_string(&mut buf).unwrap_or(0);
        buf
    };

    let text = text.trim();
    if text.is_empty() {
        usage();
        std::process::exit(1);
    }

    let results = det.detect_top_k(text, top_k);
    if json_out {
        println!("{}", serde_json::to_string_pretty(&results).unwrap());
    } else if results.is_empty() {
        let s = detect_script(text)
            .map(|s| s.name())
            .unwrap_or("Unknown");
        println!("No language detected (script: {})", s);
    } else {
        for (idx, r) in results.iter().enumerate() {
            let iso1 = r
                .iso639_1
                .as_deref()
                .map(|c| format!("/{}", c))
                .unwrap_or_default();
            println!(
                "{}. {}{} ({}) [{}] conf={:.4} reliable={}",
                idx + 1,
                r.code(),
                iso1,
                r.name(),
                r.script().name(),
                r.confidence(),
                r.is_reliable()
            );
        }
    }
}
