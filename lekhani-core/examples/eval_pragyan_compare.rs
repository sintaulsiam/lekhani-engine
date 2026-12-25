use hashbrown::HashSet;
use lekhani_core::phonetic::pragyan::PragyanEngine;
use lekhani_core::session::ShiftOrigin;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

fn eval_model(label: &str, model_path: &Path, pairs: &[(String, String)]) {
    let t_load = Instant::now();
    let empty: Arc<HashSet<String>> = Arc::new(HashSet::new());
    let engine =
        match PragyanEngine::load_from_file(model_path, Arc::clone(&empty), Arc::clone(&empty)) {
            Ok(e) => e,
            Err(err) => {
                eprintln!("{label}: FAILED TO LOAD ({err})");
                return;
            }
        };
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let mut top1 = 0usize;
    let mut top5 = 0usize;
    let t0 = Instant::now();
    for (bn, lat) in pairs {
        let cands = engine.suggest(lat, ShiftOrigin::AutoCapitalize);
        if cands.first().map(String::as_str) == Some(bn.as_str()) {
            top1 += 1;
        }
        if cands.iter().take(5).any(|c| c == bn) {
            top5 += 1;
        }
    }
    let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / pairs.len() as f64;
    let n = pairs.len() as f64;
    println!(
        "{label:<22} | load={load_ms:>6.1} ms | Top-1={top1:>4}/{} ({:>5.2}%) | Top-5={top5:>4}/{} ({:>5.2}%) | avg={avg_ms:.3} ms",
        pairs.len(),
        top1 as f64 * 100.0 / n,
        pairs.len(),
        top5 as f64 * 100.0 / n,
    );
}

fn main() {
    let eval_path = Path::new("data/corpus/master/eval_5k.tsv");
    let reader = BufReader::new(File::open(eval_path).expect("eval_5k.tsv missing"));
    let pairs: Vec<(String, String)> = reader
        .lines()
        .map_while(Result::ok)
        .filter_map(|line| {
            let mut it = line.split('\t');
            let bn = it.next()?.trim().to_string();
            let lat = it.next()?.trim().to_string();
            if bn.is_empty() || lat.is_empty() {
                None
            } else {
                Some((bn, lat))
            }
        })
        .take(2000)
        .collect();
    println!(
        "Evaluating on {} leak-free Dakshina test pairs (beam=8, no trie):",
        pairs.len()
    );
    eval_model(
        "old pragyan_unit_lm",
        Path::new("data/dictionaries/pragyan_unit_lm.bin"),
        &pairs,
    );
    eval_model(
        "new pragyan_unit_lm_v2",
        Path::new("data/dictionaries/pragyan_unit_lm_v2.bin"),
        &pairs,
    );
}
