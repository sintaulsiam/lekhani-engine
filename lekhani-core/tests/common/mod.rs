use lekhani_core::phonetic::PhoneticSuggestion;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

static SHARED_ENGINE: OnceLock<Mutex<PhoneticSuggestion>> = OnceLock::new();

fn build_engine() -> PhoneticSuggestion {
    let mut sugg = PhoneticSuggestion::new();
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));

    let layout_candidates = [
        manifest_dir.join("../data/layouts/avrophonetic.json"),
        PathBuf::from("../../data/layouts/avrophonetic.json"),
        PathBuf::from("../data/layouts/avrophonetic.json"),
        PathBuf::from("data/layouts/avrophonetic.json"),
    ];
    for p in layout_candidates {
        if p.exists() {
            if let Ok(content) = std::fs::read_to_string(&p) {
                if let Ok(json) = serde_json::from_str(&content) {
                    sugg.set_layout(&json);
                    break;
                }
            }
        }
    }

    let dict_candidates = [
        manifest_dir.join("../data/dictionaries"),
        PathBuf::from("../../data/dictionaries"),
        PathBuf::from("../data/dictionaries"),
        PathBuf::from("data/dictionaries"),
    ];
    for p in dict_candidates {
        if p.exists() {
            let _ = sugg.load_from_dir(&p);
            break;
        }
    }

    sugg
}

/// Returns a process-wide shared `PhoneticSuggestion` instance initialized once
/// with the workspace Avro layout and dictionary directory.
pub fn shared_engine() -> &'static Mutex<PhoneticSuggestion> {
    SHARED_ENGINE.get_or_init(|| Mutex::new(build_engine()))
}
