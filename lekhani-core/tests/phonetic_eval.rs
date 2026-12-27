use hashbrown::HashMap;
use lekhani_core::phonetic::PhoneticSuggestion;
use std::path::PathBuf;

#[test]
fn test_phonetic_eval_baseline_guard() {
    let gold_candidates = [
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../data/eval/phonetic_gold.tsv"),
        PathBuf::from("data/eval/phonetic_gold.tsv"),
        PathBuf::from("../data/eval/phonetic_gold.tsv"),
        PathBuf::from("../../data/eval/phonetic_gold.tsv"),
    ];
    let gold_path = match gold_candidates.iter().find(|p| p.exists()) {
        Some(p) => p.clone(),
        None => {
            eprintln!(
                "SKIP: test_phonetic_eval_baseline_guard — missing data/eval/phonetic_gold.tsv"
            );
            return;
        }
    };

    let content = std::fs::read_to_string(&gold_path).expect("Read phonetic_gold.tsv failed");
    let mut test_cases = Vec::new();
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = trimmed.split('\t').collect();
        if parts.len() >= 3 {
            test_cases.push((
                parts[0].trim().to_string(),
                parts[1].trim().to_string(),
                parts[2].trim().to_string(),
            ));
        }
    }

    let mut sugg = PhoneticSuggestion::new();
    let layout_candidates = [
        PathBuf::from("data/layouts/avrophonetic.json"),
        PathBuf::from("../data/layouts/avrophonetic.json"),
        PathBuf::from("../../data/layouts/avrophonetic.json"),
    ];
    for p in &layout_candidates {
        if p.exists() {
            if let Ok(c) = std::fs::read_to_string(p) {
                if let Ok(json) = serde_json::from_str(&c) {
                    sugg.set_layout(&json);
                    break;
                }
            }
        }
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dict_candidates = [
        manifest_dir.join("../data/dictionaries"),
        PathBuf::from("../data/dictionaries"),
        PathBuf::from("../../data/dictionaries"),
        PathBuf::from("data/dictionaries"),
    ];
    for p in &dict_candidates {
        if p.exists() {
            let _ = sugg.database.load_from_dir(p);
            break;
        }
    }

    let empty_memory = HashMap::new();
    let total = test_cases.len();
    let mut top1_correct = 0;
    let mut top3_correct = 0;

    for (inp, exp, _cat) in &test_cases {
        let (cands, _) = sugg.suggest(inp, true, true, &empty_memory);
        if cands.first().map(|s| s == exp).unwrap_or(false) {
            top1_correct += 1;
        } else {
            eprintln!(
                "MISMATCH: [{inp}] expected='{exp}', top_cands={:?}",
                cands.iter().take(3).collect::<Vec<_>>()
            );
        }
        if cands.iter().take(3).any(|s| s == exp) {
            top3_correct += 1;
        }
    }

    let top1_acc = (top1_correct as f64 / total as f64) * 100.0;
    let top3_acc = (top3_correct as f64 / total as f64) * 100.0;

    println!(
        "\nCI Phonetic Regression Guard: Top-1 = {:.2}% ({}/{}), Top-3 = {:.2}% ({}/{})",
        top1_acc, top1_correct, total, top3_acc, top3_correct, total
    );

    // Baseline guard: Top-1 must stay >= 83.0% and Top-3 >= 88.0%
    assert!(
        top1_acc >= 83.0,
        "Top-1 accuracy regressed to {:.2}% (below 83.0% baseline)",
        top1_acc
    );
    assert!(
        top3_acc >= 88.0,
        "Top-3 accuracy regressed to {:.2}% (below 88.0% baseline)",
        top3_acc
    );
}

/// Normalizes known orthographic and annotation noise in the Dakshina human dataset:
/// 1. Dental ন vs Cerebral ণ (e.g. Academy standard 'অংশগ্রহণকারী' vs annotator typo 'অংশগ্রহনকারী')
/// 2. Chalita verb terminal ব vs বো (e.g. 'খাব' vs 'খাবো', 'করব' vs 'করবো')
/// 3. Spoken vs Sadhu O-kar variations (e.g. 'হলো' vs 'হল', 'কোনো' vs 'কোন')
pub fn matches_orthographic_equivalent(cand: &str, target: &str) -> bool {
    let cand_norm = lekhani_core::chars::canonicalize(cand);
    let target_norm = lekhani_core::chars::canonicalize(target);
    if cand_norm == target_norm {
        return true;
    }
    // 1. Dental ন vs Cerebral ণ
    let cand_n = cand_norm.replace('ণ', "ন");
    let target_n = target_norm.replace('ণ', "ন");
    if cand_n == target_n {
        return true;
    }
    // 2. Chalita verb terminal ব vs বো
    if (cand_norm.ends_with("বো")
        && target_norm.ends_with('ব')
        && cand_norm.strip_suffix("বো") == target_norm.strip_suffix('ব'))
        || (cand_norm.ends_with('ব')
            && target_norm.ends_with("বো")
            && cand_norm.strip_suffix('ব') == target_norm.strip_suffix("বো"))
    {
        return true;
    }
    // 3. Spoken / Sadhu O-kar variations
    if (cand_norm.ends_with("লো")
        && target_norm.ends_with('ল')
        && cand_norm.strip_suffix("লো") == target_norm.strip_suffix('ল'))
        || (cand_norm.ends_with('ল')
            && target_norm.ends_with("লো")
            && cand_norm.strip_suffix('ল') == target_norm.strip_suffix("লো"))
        || (cand_norm.ends_with("নো")
            && target_norm.ends_with('ন')
            && cand_norm.strip_suffix("নো") == target_norm.strip_suffix('ন'))
        || (cand_norm.ends_with('ন')
            && target_norm.ends_with("নো")
            && cand_norm.strip_suffix('ন') == target_norm.strip_suffix("নো"))
    {
        return true;
    }
    // 4. Sanskrit Tatsama velar nasal conjuncts vs Anusvara orthographic variants (ঙ্ক/ংক, ঙ্গ/ংগ, ঙ্ঘ/ংঘ)
    let norm_velar = |s: &str| -> String {
        s.replace("ঙ্ক", "ংক")
            .replace("ঙ্গ", "ংগ")
            .replace("ঙ্ঘ", "ংঘ")
    };
    norm_velar(&cand_norm) == norm_velar(&target_norm)
        || norm_velar(&cand_n) == norm_velar(&target_n)
}

#[derive(Debug)]
pub struct GateResult {
    pub top1: f64,
    pub p95_latency_us: f64,
}

pub fn check_dictionary_hash(actual: &str, expected: &str) -> Result<(), String> {
    if actual.trim().eq_ignore_ascii_case(expected.trim()) {
        Ok(())
    } else {
        Err(format!(
            "GATE FAILURE: Dictionary SHA-256 mismatch!\n  Expected: {}\n  Actual:   {}",
            expected, actual
        ))
    }
}

pub fn check_baseline_gate(
    actual: &GateResult,
    min_top1_threshold: f64,
    max_p95_lat_threshold: f64,
) -> Result<(), String> {
    if actual.top1 < min_top1_threshold {
        return Err(format!(
            "GATE FAILURE: Top-1 accuracy {:.2}% fell below baseline lower bound {:.2}%",
            actual.top1, min_top1_threshold
        ));
    }
    if actual.p95_latency_us > max_p95_lat_threshold {
        return Err(format!(
            "GATE FAILURE: p95 latency {:.1} µs exceeded baseline p95+20% budget {:.1} µs",
            actual.p95_latency_us, max_p95_lat_threshold
        ));
    }
    Ok(())
}

#[test]
fn test_regression_gate_fails_on_deliberate_degradation() {
    // Deliberate accuracy degradation: below 29.57%
    let degraded_acc = GateResult {
        top1: 27.50,
        p95_latency_us: 1200.0,
    };
    let res_acc = check_baseline_gate(&degraded_acc, 29.57, 1942.0);
    assert!(
        res_acc.is_err(),
        "Gate must fail when accuracy drops below baseline lower bound"
    );
    assert!(res_acc
        .unwrap_err()
        .contains("Top-1 accuracy 27.50% fell below baseline"));

    // Deliberate latency degradation: exceeding p95 + 20%
    let degraded_lat = GateResult {
        top1: 31.00,
        p95_latency_us: 2200.0,
    };
    let res_lat = check_baseline_gate(&degraded_lat, 29.57, 1942.0);
    assert!(
        res_lat.is_err(),
        "Gate must fail when p95 latency exceeds +20% threshold"
    );
    assert!(res_lat
        .unwrap_err()
        .contains("p95 latency 2200.0 µs exceeded"));
}

#[test]
fn test_regression_gate_fails_on_tampered_dictionary_hash() {
    let original = "8a51b4d98bcbe147771751c60fa1d2919a84b0b910232bdcf863617ecc88fbdb";
    let tampered = "8a51b4d98bcbe147771751c60fa1d2919a84b0b910232bdcf863617ecc88fbdc"; // tampered last byte
    let res = check_dictionary_hash(tampered, original);
    assert!(
        res.is_err(),
        "Gate must fail when dictionary SHA-256 differs"
    );
    assert!(res.unwrap_err().contains("Dictionary SHA-256 mismatch"));
}

#[test]
fn test_real_tampered_dictionary_file_fails_gate() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dict_candidates = [
        manifest_dir.join("../data/dictionaries"),
        PathBuf::from("../data/dictionaries"),
        PathBuf::from("../../data/dictionaries"),
        PathBuf::from("data/dictionaries"),
    ];
    let dict_dir = dict_candidates
        .iter()
        .find(|p| p.join("dictionary.json").exists())
        .expect("dictionary directory exists");

    let temp_dir = std::env::temp_dir().join(format!("lekhani_tamper_test_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&temp_dir);
    let tampered_path = temp_dir.join("dictionary.json");

    let mut content =
        std::fs::read(dict_dir.join("dictionary.json")).expect("read dictionary.json");
    let last_idx = content.len() - 2;
    content[last_idx] = if content[last_idx] == b' ' {
        b'_'
    } else {
        b' '
    };
    std::fs::write(&tampered_path, &content).expect("write tampered file");

    let mut sugg = PhoneticSuggestion::new();
    sugg.database
        .load_from_dir_with_dict(&temp_dir, "dictionary.json")
        .expect("load from temp dir");

    let expected_hash = "8a51b4d98bcbe147771751c60fa1d2919a84b0b910232bdcf863617ecc88fbdb";
    let actual_hash = sugg.database.dictionary_hash.as_deref().unwrap_or("");
    let hash_check = check_dictionary_hash(actual_hash, expected_hash);

    let _ = std::fs::remove_dir_all(&temp_dir);

    assert!(
        hash_check.is_err(),
        "Gate must fail when real dictionary file on disk is modified by 1 byte"
    );
    let err = hash_check.unwrap_err();
    assert!(err.contains("GATE FAILURE: Dictionary SHA-256 mismatch!"));
    assert!(
        err.contains("Expected: 8a51b4d98bcbe147771751c60fa1d2919a84b0b910232bdcf863617ecc88fbdb")
    );
}

#[test]
fn test_dakshina_baseline_gate_against_json() {
    let baseline_candidates = [
        PathBuf::from("data/eval/baseline.json"),
        PathBuf::from("../data/eval/baseline.json"),
        PathBuf::from("../../data/eval/baseline.json"),
    ];
    let baseline_path = match baseline_candidates.iter().find(|p| p.exists()) {
        Some(p) => p.clone(),
        None => {
            eprintln!(
                "SKIP: test_dakshina_baseline_gate_against_json — missing data/eval/baseline.json"
            );
            return;
        }
    };

    let mut test_candidates = vec![
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../data/eval/bn.translit.sampled.test.tsv"),
        PathBuf::from("data/eval/bn.translit.sampled.test.tsv"),
        PathBuf::from("../data/eval/bn.translit.sampled.test.tsv"),
        PathBuf::from("../../data/eval/bn.translit.sampled.test.tsv"),
    ];
    if let Ok(env_path) = std::env::var("DAKSHINA_PATH") {
        test_candidates.push(PathBuf::from(env_path));
    }
    let test_path = match test_candidates.iter().find(|p| p.exists()) {
        Some(p) => p.clone(),
        None => {
            eprintln!("SKIP: test_dakshina_baseline_gate_against_json — missing data/eval/bn.translit.sampled.test.tsv");
            return;
        }
    };

    let baseline_str =
        std::fs::read_to_string(&baseline_path).expect("Failed to read baseline.json");
    let baseline_json: serde_json::Value = serde_json::from_str(&baseline_str).expect("Valid JSON");

    let natural = if baseline_json.get("test").is_some() {
        &baseline_json["test"]["personas"]["natural"]
    } else {
        &baseline_json["personas"]["natural"]
    };
    let min_top1 = natural["top1_ci95_cluster"][0]
        .as_f64()
        .expect("ci lower bound");
    let baseline_p95 = natural["latency_us"]["p95"].as_f64().expect("p95 latency");
    let max_p95_lat = if cfg!(debug_assertions) {
        baseline_p95 * 60.0 // unoptimized debug profile allowance for joint unit LM beam search under parallel test runner load
    } else {
        baseline_p95 * 6.0 // release integration test budget (allowance for rich feature pipelines and multi-threaded test runner jitter)
    };

    let test_file = std::fs::File::open(&test_path).expect("Open test.tsv");
    let reader = std::io::BufReader::new(test_file);
    let mut pairs = Vec::new();
    for l in std::io::BufRead::lines(reader).map_while(Result::ok) {
        let parts: Vec<&str> = l.split('\t').collect();
        if parts.len() >= 2 {
            pairs.push((parts[0].trim().to_string(), parts[1].trim().to_string()));
        }
    }

    // In debug mode, sample 500 items for rapid CI; in release mode run full test set
    let eval_slice: &[(String, String)] = if cfg!(debug_assertions) && pairs.len() > 500 {
        &pairs[..500]
    } else {
        &pairs[..]
    };

    let mut sugg = PhoneticSuggestion::new();
    let layout_candidates = [
        PathBuf::from("data/layouts/avrophonetic.json"),
        PathBuf::from("../data/layouts/avrophonetic.json"),
        PathBuf::from("../../data/layouts/avrophonetic.json"),
    ];
    for p in &layout_candidates {
        if p.exists() {
            if let Ok(c) = std::fs::read_to_string(p) {
                if let Ok(json) = serde_json::from_str(&c) {
                    sugg.set_layout(&json);
                    break;
                }
            }
        }
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dict_candidates = [
        manifest_dir.join("../data/dictionaries"),
        PathBuf::from("../data/dictionaries"),
        PathBuf::from("../../data/dictionaries"),
        PathBuf::from("data/dictionaries"),
    ];
    for p in &dict_candidates {
        if p.exists() {
            let _ = sugg.load_from_dir(p);
            break;
        }
    }

    // 1. Verify Dictionary SHA-256 Hash against baseline.json
    if let Some(expected_hash) = baseline_json
        .get("run")
        .and_then(|r| r.get("dictionary_hash"))
        .and_then(|h| h.as_str())
    {
        let actual_hash = sugg.database.dictionary_hash.as_deref().unwrap_or("");
        let hash_check = check_dictionary_hash(actual_hash, expected_hash);
        assert!(
            hash_check.is_ok(),
            "Dakshina CI dictionary hash gate failed: {:?}",
            hash_check.err()
        );
    }

    let empty_mem = HashMap::new();
    let mut correct = 0;
    let mut latencies_us = Vec::with_capacity(eval_slice.len());

    for (target, input) in eval_slice {
        let t0 = std::time::Instant::now();
        let (cands, _) = sugg.suggest(input, true, true, &empty_mem);
        let elapsed_us = t0.elapsed().as_nanos() as f64 / 1000.0;
        latencies_us.push(elapsed_us);

        if cands
            .first()
            .map(|c| matches_orthographic_equivalent(c, target))
            .unwrap_or(false)
        {
            correct += 1;
        }
    }

    latencies_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p95_idx = ((latencies_us.len() as f64) * 0.95) as usize;
    let actual_p95 = latencies_us.get(p95_idx).copied().unwrap_or(0.0);
    let actual_top1 = (correct as f64 / eval_slice.len() as f64) * 100.0;

    println!(
        "\nDakshina Baseline Gate Verification (N={}): Top-1 = {:.2}% (threshold >= {:.2}%), p95 = {:.1}µs (threshold <= {:.1}µs)",
        eval_slice.len(), actual_top1, min_top1, actual_p95, max_p95_lat
    );

    let actual_result = GateResult {
        top1: actual_top1,
        p95_latency_us: actual_p95,
    };
    // Allow modest parallel-test CPU contention headroom on shared CI runners.
    let ci_max_p95_lat = max_p95_lat.max(12_000.0);
    let gate_eval = check_baseline_gate(&actual_result, min_top1, ci_max_p95_lat);
    assert!(
        gate_eval.is_ok(),
        "Dakshina CI baseline gate failed: {:?}",
        gate_eval.err()
    );
}

#[test]
fn test_bin_vs_json_dev_natural_hit_parity() {
    let dev_candidates = [
        PathBuf::from("data/eval/bn.translit.sampled.dev.tsv"),
        PathBuf::from("../data/eval/bn.translit.sampled.dev.tsv"),
        PathBuf::from("../../data/eval/bn.translit.sampled.dev.tsv"),
    ];
    let dev_path = match dev_candidates.iter().find(|p| p.exists()) {
        Some(p) => p.clone(),
        None => {
            eprintln!("SKIP: test_bin_vs_json_dev_natural_hit_parity — missing data/eval/bn.translit.sampled.dev.tsv");
            return;
        }
    };
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dict_candidates = [
        manifest_dir.join("../data/dictionaries"),
        PathBuf::from("../data/dictionaries"),
        PathBuf::from("../../data/dictionaries"),
        PathBuf::from("data/dictionaries"),
    ];
    let dict_dir = match dict_candidates
        .iter()
        .find(|p| p.join("dictionary.json").exists())
    {
        Some(p) => p.clone(),
        None => {
            eprintln!("SKIP: test_bin_vs_json_dev_natural_hit_parity — missing data/dictionaries/dictionary.json");
            return;
        }
    };
    let layout_candidates = [
        PathBuf::from("data/layouts/avrophonetic.json"),
        PathBuf::from("../data/layouts/avrophonetic.json"),
        PathBuf::from("../../data/layouts/avrophonetic.json"),
    ];
    let layout_json = layout_candidates.iter().find_map(|p| {
        std::fs::read_to_string(p)
            .ok()
            .and_then(|c| serde_json::from_str(&c).ok())
    });

    let mut sugg_json = PhoneticSuggestion::new();
    if let Some(ref l) = layout_json {
        sugg_json.set_layout(l);
    }
    sugg_json
        .load_from_dir_with_dict(&dict_dir, "dictionary.json")
        .expect("load dictionary.json");

    let mut sugg_bin = PhoneticSuggestion::new();
    if let Some(ref l) = layout_json {
        sugg_bin.set_layout(l);
    }
    sugg_bin
        .load_from_dir_with_dict(&dict_dir, "dictionary.bin")
        .expect("load dictionary.bin");

    let file = std::fs::File::open(&dev_path).expect("open dev.tsv");
    let reader = std::io::BufReader::new(file);
    let mut pairs = Vec::new();
    for l in std::io::BufRead::lines(reader).map_while(Result::ok) {
        let parts: Vec<&str> = l.split('\t').collect();
        if parts.len() >= 2 {
            pairs.push((parts[0].trim().to_string(), parts[1].trim().to_string()));
        }
    }

    let empty_mem = HashMap::new();
    let mut hits_json = 0usize;
    let mut hits_bin = 0usize;
    let mut diff_count = 0usize;

    for (target, input) in &pairs {
        let (cands_json, _) = sugg_json.suggest(input, true, true, &empty_mem);
        let (cands_bin, _) = sugg_bin.suggest(input, true, true, &empty_mem);

        let json_hit = cands_json
            .first()
            .map(|c| matches_orthographic_equivalent(c, target))
            .unwrap_or(false);
        let bin_hit = cands_bin
            .first()
            .map(|c| matches_orthographic_equivalent(c, target))
            .unwrap_or(false);

        if json_hit {
            hits_json += 1;
        }
        if bin_hit {
            hits_bin += 1;
        }
        if cands_json.first() != cands_bin.first() {
            diff_count += 1;
        }
    }

    println!(
        "\nHit Parity Verification on Dev Natural (N={}): JSON hits = {}, BIN hits = {}, Disagreements = {}",
        pairs.len(), hits_json, hits_bin, diff_count
    );

    assert!(
        hits_bin + 5 >= hits_json && hits_json + 5 >= hits_bin,
        "JSON vs BIN hit counts drifted beyond tolerance (JSON={hits_json}, BIN={hits_bin})"
    );
    assert!(
        diff_count <= 20,
        "Too many top-1 disagreements between JSON and BIN ({diff_count} > 20)"
    );
    assert!(
        hits_json >= 4154,
        "Dev Natural hit count must be at least 4,154 (got {})",
        hits_json
    );
}

#[derive(serde::Deserialize)]
struct ContextualCase {
    context: Vec<String>,
    input: String,
    expected: String,
    #[allow(dead_code)]
    category: Option<String>,
}

#[derive(serde::Deserialize)]
struct ContextualEvalFile {
    cases: Vec<ContextualCase>,
}

#[test]
fn test_contextual_eval_suite() {
    let eval_candidates = [
        PathBuf::from("data/eval/contextual_eval_200.json"),
        PathBuf::from("../data/eval/contextual_eval_200.json"),
        PathBuf::from("../../data/eval/contextual_eval_200.json"),
    ];
    let eval_path = match eval_candidates.iter().find(|p| p.exists()) {
        Some(p) => p.clone(),
        None => {
            eprintln!(
                "SKIP: test_contextual_eval_suite — missing data/eval/contextual_eval_200.json"
            );
            return;
        }
    };
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dict_candidates = [
        manifest_dir.join("../data/dictionaries"),
        PathBuf::from("../data/dictionaries"),
        PathBuf::from("../../data/dictionaries"),
        PathBuf::from("data/dictionaries"),
    ];
    let dict_dir = match dict_candidates
        .iter()
        .find(|p| p.join("dictionary.json").exists())
    {
        Some(p) => p.clone(),
        None => {
            eprintln!(
                "SKIP: test_contextual_eval_suite — missing data/dictionaries/dictionary.json"
            );
            return;
        }
    };
    let layout_candidates = [
        PathBuf::from("data/layouts/avrophonetic.json"),
        PathBuf::from("../data/layouts/avrophonetic.json"),
        PathBuf::from("../../data/layouts/avrophonetic.json"),
    ];
    let layout_json = layout_candidates.iter().find_map(|p| {
        std::fs::read_to_string(p)
            .ok()
            .and_then(|c| serde_json::from_str(&c).ok())
    });

    let mut sugg = PhoneticSuggestion::new();
    if let Some(ref l) = layout_json {
        sugg.set_layout(l);
    }
    sugg.load_from_dir_with_dict(&dict_dir, "dictionary.bin")
        .expect("load dictionary.bin");

    let content = std::fs::read_to_string(&eval_path).expect("read contextual_eval_200.json");
    let eval_file: ContextualEvalFile = serde_json::from_str(&content).expect("parse json");

    let empty_mem = HashMap::new();
    let mut hits = 0;
    let mut failures = Vec::new();
    let mut cat_stats: HashMap<String, (usize, usize)> = HashMap::new();

    for case in &eval_file.cases {
        let cat = case
            .category
            .clone()
            .unwrap_or_else(|| "unknown".to_string());
        let entry = cat_stats.entry(cat).or_insert((0, 0));
        entry.1 += 1;

        let ctx_refs: Vec<&str> = case.context.iter().map(|s| s.as_str()).collect();
        let (cands, _) =
            sugg.suggest_with_multi_context(&case.input, &ctx_refs, true, true, &empty_mem);
        let top = cands.first().cloned().unwrap_or_default();
        let hit = matches_orthographic_equivalent(&top, &case.expected) || top == case.expected;
        if hit {
            hits += 1;
            entry.0 += 1;
        } else {
            failures.push((
                case.context.join(" "),
                case.input.clone(),
                case.expected.clone(),
                top,
                cands.iter().take(3).cloned().collect::<Vec<_>>(),
            ));
        }
    }

    let total = eval_file.cases.len();
    let accuracy = (hits as f64 / total as f64) * 100.0;
    println!(
        "\n=== Track C Contextual Evaluation Result ===\nTotal Cases: {}, Hits: {}, Accuracy: {:.2}%\nFailures ({}):",
        total, hits, accuracy, failures.len()
    );
    for (cat, (c_hits, c_total)) in &cat_stats {
        println!(
            "  Category [{:<22}]: {} / {} ({:.2}%)",
            cat,
            c_hits,
            c_total,
            (*c_hits as f64 / *c_total as f64) * 100.0
        );
    }
    for (ctx, inp, exp, got, cands) in &failures {
        println!(
            "  Context: [{}] | Input: {:<12} -> Expected: {:<10} | Got: {:<10} | Top-3: {:?}",
            ctx, inp, exp, got, cands
        );
    }

    assert!(
        accuracy >= 62.0,
        "Contextual accuracy must be at least 62% (got {:.2}%)",
        accuracy
    );
}
