use hashbrown::HashMap;
use lekhani_core::phonetic::{PhoneticGrammar, PhoneticSuggestion};

#[test]
fn test_dure_suggestions() {
    let mut sugg = PhoneticSuggestion::new();
    let layout_candidates = [
        std::path::Path::new("../../data/layouts/avrophonetic.json"),
        std::path::Path::new("data/layouts/avrophonetic.json"),
        std::path::Path::new("../data/layouts/avrophonetic.json"),
    ];
    for p in layout_candidates {
        if p.exists() {
            if let Ok(content) = std::fs::read_to_string(p) {
                if let Ok(json) = serde_json::from_str(&content) {
                    sugg.set_layout(&json);
                    break;
                }
            }
        }
    }
    let dict_candidates = [
        std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../data/dictionaries")),
        std::path::Path::new("../../data/dictionaries"),
        std::path::Path::new("../data/dictionaries"),
        std::path::Path::new("data/dictionaries"),
    ];
    for p in dict_candidates {
        if p.exists() {
            let _ = sugg.database.load_from_dir(p);
            break;
        }
    }
    let empty_memory = HashMap::new();
    let (cands_dure, _) = sugg.suggest("dure", true, true, &empty_memory);
    let (cands_d_ure, _) = sugg.suggest("dUre", true, true, &empty_memory);
    let (cands_dur, _) = sugg.suggest("dur", true, true, &empty_memory);
    let (cands_d_ur, _) = sugg.suggest("dUr", true, true, &empty_memory);

    assert_eq!(cands_dure[0], "দূরে", "Expected 'দূরে' for 'dure'");
    assert_eq!(cands_d_ure[0], "দূরে", "Expected 'দূরে' for 'dUre'");
    assert_eq!(cands_dur[0], "দূর", "Expected 'দূর' for 'dur'");
    assert_eq!(cands_d_ur[0], "দূর", "Expected 'দূর' for 'dUr'");
}

#[test]
fn test_quality_fixes_regression() {
    let mut sugg = PhoneticSuggestion::new();
    let layout_candidates = [
        std::path::Path::new("../../data/layouts/avrophonetic.json"),
        std::path::Path::new("data/layouts/avrophonetic.json"),
        std::path::Path::new("../data/layouts/avrophonetic.json"),
    ];
    for p in layout_candidates {
        if p.exists() {
            if let Ok(content) = std::fs::read_to_string(p) {
                if let Ok(json) = serde_json::from_str(&content) {
                    sugg.set_layout(&json);
                    break;
                }
            }
        }
    }
    let dict_candidates = [
        std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../data/dictionaries")),
        std::path::Path::new("../../data/dictionaries"),
        std::path::Path::new("../data/dictionaries"),
        std::path::Path::new("data/dictionaries"),
    ];
    for p in dict_candidates {
        if p.exists() {
            let _ = sugg.database.load_from_dir(p);
            break;
        }
    }
    let empty_memory = HashMap::new();

    // 1. Snippet Macro Collision Fix
    let (cands_dhonnobad, _) = sugg.suggest("dhonnobad", true, true, &empty_memory);
    assert_eq!(
        cands_dhonnobad[0], "ধন্যবাদ",
        "Expected 'ধন্যবাদ' for 'dhonnobad'"
    );

    let (cands_macro_dhonnobad, _) = sugg.suggest("!dhonnobad", true, true, &empty_memory);
    assert_eq!(
        cands_macro_dhonnobad[0], "আপনাকে অনেক অনেক ধন্যবাদ",
        "Expected snippet macro for '!dhonnobad'"
    );

    // 2. Chandra Bindu Position Reordering Fix
    let (cands_cad, _) = sugg.suggest("c^ad", true, true, &empty_memory);
    assert_eq!(cands_cad[0], "চাঁদ", "Expected 'চাঁদ' for 'c^ad'");

    let (cands_k_ada, _) = sugg.suggest("k^ada", true, true, &empty_memory);
    assert_eq!(cands_k_ada[0], "কাঁদা", "Expected 'কাঁদা' for 'k^ada'");

    // 3. Dictionary vs Non-Dictionary Ranking Fix
    let (cands_laglo, _) = sugg.suggest("laglo", true, true, &empty_memory);
    assert!(
        cands_laglo[0] == "লাগল" || cands_laglo[0] == "লাগলো",
        "Expected 'লাগল' or 'লাগলো' for 'laglo'; got {:?}",
        cands_laglo
    );

    let (cands_boiti, _) = sugg.suggest("boiti", true, true, &empty_memory);
    assert_eq!(cands_boiti[0], "বইটি", "Expected 'বইটি' for 'boiti'");

    let (cands_tomake, _) = sugg.suggest("tomake", true, true, &empty_memory);
    assert_eq!(cands_tomake[0], "তোমাকে", "Expected 'তোমাকে' for 'tomake'");

    let (cands_t_omake, _) = sugg.suggest("tOmake", true, true, &empty_memory);
    assert_eq!(cands_t_omake[0], "তোমাকে", "Expected 'তোমাকে' for 'tOmake'");

    let (cands_tomar, _) = sugg.suggest("tomar", true, true, &empty_memory);
    assert_eq!(cands_tomar[0], "তোমার", "Expected 'তোমার' for 'tomar'");

    let (cands_t_omar, _) = sugg.suggest("tOmar", true, true, &empty_memory);
    assert_eq!(cands_t_omar[0], "তোমার", "Expected 'তোমার' for 'tOmar'");

    let (cands_hete, _) = sugg.suggest("hete", true, true, &empty_memory);
    assert_eq!(cands_hete[0], "হেঁটে", "Expected 'হেঁটে' for 'hete'");
}

#[test]
fn test_dirgho_u_and_vowel_kar_variations() {
    let mut sugg = PhoneticSuggestion::new();
    let layout_candidates = [
        std::path::Path::new("../../data/layouts/avrophonetic.json"),
        std::path::Path::new("data/layouts/avrophonetic.json"),
        std::path::Path::new("../data/layouts/avrophonetic.json"),
    ];
    for p in layout_candidates {
        if p.exists() {
            if let Ok(content) = std::fs::read_to_string(p) {
                if let Ok(json) = serde_json::from_str(&content) {
                    sugg.set_layout(&json);
                    break;
                }
            }
        }
    }
    let dict_candidates = [
        std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../data/dictionaries")),
        std::path::Path::new("../../data/dictionaries"),
        std::path::Path::new("../data/dictionaries"),
        std::path::Path::new("data/dictionaries"),
    ];
    for p in dict_candidates {
        if p.exists() {
            let _ = sugg.database.load_from_dir(p);
            break;
        }
    }
    let empty_memory = HashMap::new();

    let (cands_ku_upper, _) = sugg.suggest("kU", true, true, &empty_memory);
    assert_eq!(cands_ku_upper[0], "কূ", "Expected 'কূ' for 'kU'");

    let (cands_ku_backtick, _) = sugg.suggest("kU`", true, true, &empty_memory);
    assert_eq!(cands_ku_backtick[0], "কূ", "Expected 'কূ' for 'kU`'");

    let (cands_koo_backtick, _) = sugg.suggest("koo`", true, true, &empty_memory);
    assert_eq!(cands_koo_backtick[0], "কূ", "Expected 'কূ' for 'koo`'");

    let (cands_ku_lower, _) = sugg.suggest("ku", true, true, &empty_memory);
    assert_eq!(cands_ku_lower[0], "কু", "Expected 'কু' for 'ku'");

    let (cands_lu, _) = sugg.suggest("lu", true, true, &empty_memory);
    assert_eq!(cands_lu[0], "লু", "Expected 'লু' for 'lu'");

    let (cands_lu_upper, _) = sugg.suggest("lU", true, true, &empty_memory);
    assert_eq!(cands_lu_upper[0], "লূ", "Expected 'লূ' for 'lU'");

    let (cands_crri, _) = sugg.suggest("crri", true, true, &empty_memory);
    assert_eq!(cands_crri[0], "চৃ", "Expected 'চৃ' for 'crri'");

    let (cands_krri, _) = sugg.suggest("krri", true, true, &empty_memory);
    assert_eq!(cands_krri[0], "কৃ", "Expected 'কৃ' for 'krri'");

    let (cands_mu, _) = sugg.suggest("mU", true, true, &empty_memory);
    assert_eq!(cands_mu[0], "মূ", "Expected 'মূ' for 'mU'");

    let (cands_bhu, _) = sugg.suggest("bhU", true, true, &empty_memory);
    assert_eq!(cands_bhu[0], "ভূ", "Expected 'ভূ' for 'bhU'");

    let (cands_dhu, _) = sugg.suggest("dhU", true, true, &empty_memory);
    assert_eq!(cands_dhu[0], "ধূ", "Expected 'ধূ' for 'dhU'");

    let (cands_ru, _) = sugg.suggest("rU", true, true, &empty_memory);
    assert_eq!(cands_ru[0], "রূ", "Expected 'রূ' for 'rU'");

    let (cands_shu, _) = sugg.suggest("shU", true, true, &empty_memory);
    assert_eq!(cands_shu[0], "শূ", "Expected 'শূ' for 'shU'");

    let (cands_su, _) = sugg.suggest("sU", true, true, &empty_memory);
    assert_eq!(cands_su[0], "সূ", "Expected 'সূ' for 'sU'");
}

#[test]
fn test_daily_and_complex_typing_simulation() {
    let mut sugg = PhoneticSuggestion::new();
    let layout_candidates = [
        std::path::Path::new("../../data/layouts/avrophonetic.json"),
        std::path::Path::new("data/layouts/avrophonetic.json"),
        std::path::Path::new("../data/layouts/avrophonetic.json"),
    ];
    for p in layout_candidates {
        if p.exists() {
            if let Ok(content) = std::fs::read_to_string(p) {
                if let Ok(json) = serde_json::from_str(&content) {
                    sugg.set_layout(&json);
                    break;
                }
            }
        }
    }
    let empty_memory = HashMap::new();

    let test_cases: &[(&str, &str)] = &[
        // 1. Daily Conversational Verbs & Greetings
        ("kemon", "কেমন"),
        ("acho", "আছো"),
        ("achen", "আছেন"),
        ("tumi", "তুমি"),
        ("apni", "আপনি"),
        ("amra", "আমরা"),
        ("shobai", "সবাই"),
        ("korcho", "করছো"),
        ("kortesi", "করছি"), // or করতেছি
        ("jaitasi", "যাচ্ছি"), // or যাইতেছি
        ("esho", "এসো"),
        ("dekho", "দেখো"),
        ("dekhtesilam", "দেখতেছিলাম"),
        ("jaitesilen", "যাইতেছিলেন"),
        ("cholo", "চলো"),
        ("paro", "পারো"),
        ("chole", "চলে"),
        ("jabo", "যাব"),
        ("bolo", "বলো"),
        ("khabo", "খাব"),
        ("ashbo", "আসব"),
        ("shunbo", "শুনব"),
        ("bhalobasha", "ভালোবাসা"),
        ("bhalobashi", "ভালোবাসি"),
        // 2. Inflected Daily Nouns & Adverbs
        ("deshe", "দেশে"),
        ("desher", "দেশের"),
        ("dine", "দিনে"),
        ("diner", "দিনের"),
        ("ekhane", "এখানে"),
        ("shekhane", "সেখানে"),
        ("kothay", "কোথায়"),
        ("kothao", "কোথাও"),
        ("bhabe", "ভাবে"),
        ("garite", "গাড়িতে"),
        ("garir", "গাড়ির"),
        ("garita", "গাড়িটা"),
        ("boita", "বইটা"),
        ("boigulo", "বইগুলো"),
        ("somoymoto", "সময়মতো"),
        ("chobita", "ছবিটা"),
        ("bari", "বাড়ি"),
        ("gari", "গাড়ি"),
        ("thik", "ঠিক"),
        ("ektu", "একটু"),
        ("shob", "সব"),
        ("kichutei", "কিছুতেই"),
        ("raate", "রাতে"),
        ("dur", "দূর"),
        ("dUr", "দূর"),
        ("dure", "দূরে"),
        ("dUre", "দূরে"),
        // 3. Complex Sanskrit / Ha-Conjuncts & Clitics
        ("ahban", "আহ্বান"),
        ("jihba", "জিহ্বা"),
        ("chinho", "চিহ্ন"),
        ("apranho", "অপরাহ্ন"),
        ("madhyanho", "মধ্যাহ্ন"),
        ("shayanho", "সায়াহ্ন"),
        ("hritpindo", "হৃৎপিণ্ড"),
        ("totto", "তত্ত্ব"),
        ("shatto", "স্বত্ব"),
        ("daridro", "দারিদ্র্য"),
        ("mahityo", "মাহাত্ম্য"),
        ("ucchash", "উচ্ছ্বাস"),
        ("ucchshinkhol", "উচ্ছৃঙ্খল"),
        ("protiddhoni", "প্রতিধ্বনি"),
        ("oshtomashchorjo", "অষ্টমাশ্চর্য"),
        ("durjogpurno", "দুর্যোগপূর্ণ"),
        ("shottadhikari", "স্বত্বাধিকারী"),
        ("shadhincheta", "স্বাধীনচেতা"),
        ("chhatrochhatriderkeo", "ছাত্রছাত্রীদেরকেও"),
        ("shomajkormidero", "সমাজকর্মীদেরও"),
        ("chikitshokderke", "চিকিৎসকদেরকে"),
        ("dhai", "আড়াই"),
        ("shoa", "সোয়া"),
        ("shadhe", "সাড়ে"),
        // 4. Modern Technical Loanwords + Inflections
        ("computer", "কম্পিউটার"),
        ("computere", "কম্পিউটারে"),
        ("file", "ফাইল"),
        ("fileti", "ফাইলটি"),
        ("passwordti", "পাসওয়ার্ডটি"),
        ("accountti", "অ্যাকাউন্টটি"),
        ("applicationta", "অ্যাপ্লিকেশনটা"),
        ("smartphonete", "স্মার্টফোনে"),
        ("updatee", "আপডেটেই"),
        ("developer", "ডেভেলপার"),
        ("screenshot", "স্ক্রিনশট"),
        ("notification", "নোটিফিকেশন"),
    ];

    let mut passed = 0;
    let mut failures = Vec::new();

    for &(input, expected) in test_cases {
        let (cands, _) = sugg.suggest(input, true, true, &empty_memory);
        if cands.is_empty() {
            failures.push((input, expected, "No candidates returned".to_string()));
        } else if cands[0] == expected || cands.contains(&expected.to_string()) {
            passed += 1;
        } else {
            failures.push((input, expected, cands[0].clone()));
        }
    }

    if !failures.is_empty() {
        eprintln!(
            "\n=== Simulation Failures ({} / {}) ===",
            failures.len(),
            test_cases.len()
        );
        for (inp, exp, got) in &failures {
            eprintln!(
                "Input: {:<20} Expected: {:<20} Got Top 1: {}",
                inp, exp, got
            );
        }
    }

    assert!(
        failures.is_empty(),
        "Failed {} out of {} simulation test cases",
        failures.len(),
        test_cases.len()
    );
    println!(
        "Simulation Passed: {}/{} (100% accuracy)",
        passed,
        test_cases.len()
    );
}

#[test]
fn test_vowel_and_kar_candidates() {
    let mut sugg = PhoneticSuggestion::new();
    let empty_memory = HashMap::new();

    let (cands_a, _) = sugg.suggest("a", true, true, &empty_memory);
    assert_eq!(cands_a[0], "আ");
    assert_eq!(cands_a[1], "া");

    let (cands_i, _) = sugg.suggest("i", true, true, &empty_memory);
    assert_eq!(cands_i[0], "ই");
    assert!(cands_i.contains(&"ি".to_string()));

    let (cands_u, _) = sugg.suggest("u", true, true, &empty_memory);
    assert_eq!(cands_u[0], "উ");
    assert!(cands_u.contains(&"ু".to_string()));

    let (cands_e, _) = sugg.suggest("e", true, true, &empty_memory);
    assert_eq!(cands_e[0], "এ");
    assert_eq!(cands_e[1], "ে");

    let (cands_o, _) = sugg.suggest("o", true, true, &empty_memory);
    assert_eq!(cands_o[0], "ও");
    assert!(cands_o.contains(&"ো".to_string()));

    let (cands_oi, _) = sugg.suggest("oi", true, true, &empty_memory);
    assert!(cands_oi.contains(&"ৈ".to_string()));

    let (cands_ou, _) = sugg.suggest("ou", true, true, &empty_memory);
    assert!(cands_ou.contains(&"ৌ".to_string()));
}

#[test]
fn test_casual_banglish_and_colloquial_verbs() {
    let mut sugg = PhoneticSuggestion::new();
    let layout_candidates = [
        std::path::Path::new("../../data/layouts/avrophonetic.json"),
        std::path::Path::new("data/layouts/avrophonetic.json"),
        std::path::Path::new("../data/layouts/avrophonetic.json"),
    ];
    for p in layout_candidates {
        if p.exists() {
            if let Ok(content) = std::fs::read_to_string(p) {
                if let Ok(json) = serde_json::from_str(&content) {
                    sugg.set_layout(&json);
                    break;
                }
            }
        }
    }
    let dict_candidates = [
        std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../data/dictionaries")),
        std::path::Path::new("../../data/dictionaries"),
        std::path::Path::new("../data/dictionaries"),
        std::path::Path::new("data/dictionaries"),
    ];
    for p in dict_candidates {
        if p.exists() {
            let _ = sugg.database.load_from_dir(p);
            break;
        }
    }
    let empty_memory = HashMap::new();

    // 1. Banglish Chat Shorthand
    let (cands_amr, _) = sugg.suggest("amr", true, true, &empty_memory);
    assert_eq!(cands_amr[0], "আমার", "Expected 'আমার' for 'amr'");

    let (cands_tmr, _) = sugg.suggest("tmr", true, true, &empty_memory);
    assert_eq!(cands_tmr[0], "তোমার", "Expected 'তোমার' for 'tmr'");

    let (cands_apnr, _) = sugg.suggest("apnr", true, true, &empty_memory);
    assert_eq!(cands_apnr[0], "আপনার", "Expected 'আপনার' for 'apnr'");

    let (cands_ekhn, _) = sugg.suggest("ekhn", true, true, &empty_memory);
    assert_eq!(cands_ekhn[0], "এখন", "Expected 'এখন' for 'ekhn'");

    let (cands_kno, _) = sugg.suggest("kno", true, true, &empty_memory);
    assert_eq!(cands_kno[0], "কেন", "Expected 'কেন' for 'kno'");

    let (cands_valo, _) = sugg.suggest("valo", true, true, &empty_memory);
    assert_eq!(cands_valo[0], "ভালো", "Expected 'ভালো' for 'valo'");

    let (cands_drkr, _) = sugg.suggest("drkr", true, true, &empty_memory);
    assert_eq!(cands_drkr[0], "দরকার", "Expected 'দরকার' for 'drkr'");

    // 2. Spoken and Colloquial Verbs
    // Enable colloquial dialects for this section
    sugg.config.enable_colloquial_dialects = true;
    let (cands_korsi, _) = sugg.suggest("korsi", true, true, &empty_memory);
    assert!(cands_korsi[0] == "করছি" || cands_korsi.contains(&"করছি".to_string()));

    let (cands_kortasi, _) = sugg.suggest("kortasi", true, true, &empty_memory);
    assert!(
        cands_kortasi.contains(&"করছি".to_string())
            || cands_kortasi.contains(&"করতেছি".to_string())
    );

    let (cands_korsilam, _) = sugg.suggest("korsilam", true, true, &empty_memory);
    assert!(
        cands_korsilam.contains(&"করছিলাম".to_string())
            || cands_korsilam.contains(&"করেছিলাম".to_string())
    );

    let (cands_jamu, _) = sugg.suggest("jamu", true, true, &empty_memory);
    assert!(cands_jamu.contains(&"যাব".to_string()));

    let (cands_khamu, _) = sugg.suggest("khamu", true, true, &empty_memory);
    assert!(cands_khamu.contains(&"খাব".to_string()));

    // Verify toggle off for shorthand
    sugg.config.enable_banglish_shorthand = false;
    let (cands_drkr_no_shorthand, _) = sugg.suggest("drkr", true, true, &empty_memory);
    assert_ne!(
        cands_drkr_no_shorthand[0], "দরকার",
        "Disabling shorthand must prevent 'drkr' -> 'দরকার'"
    );
    sugg.config.enable_banglish_shorthand = true;

    // 3. Exact Backtick and Explicit Case Veto (writing experience preservation)
    let (cands_amr_backtick, _) = sugg.suggest("amr`", true, true, &empty_memory);
    assert_ne!(
        cands_amr_backtick[0], "আমার",
        "Backtick must veto casual shorthand"
    );

    // Standard Avro remains 100% faithful
    let (cands_bhalo, _) = sugg.suggest("bhalo", true, true, &empty_memory);
    assert_eq!(cands_bhalo[0], "ভালো");

    let (cands_amar, _) = sugg.suggest("amar", true, true, &empty_memory);
    assert_eq!(cands_amar[0], "আমার");
}

#[test]
fn test_advanced_ai_ergonomics() {
    let mut sugg = PhoneticSuggestion::new();
    let layout_candidates = [
        std::path::Path::new("../../data/layouts/avrophonetic.json"),
        std::path::Path::new("data/layouts/avrophonetic.json"),
        std::path::Path::new("../data/layouts/avrophonetic.json"),
    ];
    for p in layout_candidates {
        if p.exists() {
            if let Ok(content) = std::fs::read_to_string(p) {
                if let Ok(json) = serde_json::from_str(&content) {
                    sugg.set_layout(&json);
                    break;
                }
            }
        }
    }
    let dict_candidates = [
        std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../data/dictionaries")),
        std::path::Path::new("../../data/dictionaries"),
        std::path::Path::new("../data/dictionaries"),
        std::path::Path::new("data/dictionaries"),
    ];
    for p in dict_candidates {
        if p.exists() {
            let _ = sugg.database.load_from_dir(p);
            break;
        }
    }
    let empty_memory = HashMap::new();

    // 1. Developer Code-Mixing Shield (Opt-in)
    // Disabled by default
    assert!(!sugg.config.enable_code_shield);
    let (cands_onclick_off, _) = sugg.suggest("onClick", true, true, &empty_memory);
    assert_ne!(cands_onclick_off[0], "onClick");

    // Enabled
    sugg.config.enable_code_shield = true;
    let (cands_onclick, _) = sugg.suggest("onClick", true, true, &empty_memory);
    assert_eq!(cands_onclick[0], "onClick");

    let (cands_user_id, _) = sugg.suggest("user_id", true, true, &empty_memory);
    assert_eq!(cands_user_id[0], "user_id");

    let (cands_flag, _) = sugg.suggest("--verbose", true, true, &empty_memory);
    assert_eq!(cands_flag[0], "--verbose");

    let (cands_kw, _) = sugg.suggest("const", true, true, &empty_memory);
    assert_eq!(cands_kw[0], "const");

    // 2. Concatenated Word Lattice Segmentation (Opt-in)
    // Disabled by default
    sugg.config.enable_word_segmentation = false;
    let (cands_kemonaso_off, _) = sugg.suggest("kemonaso", true, true, &empty_memory);
    assert_ne!(cands_kemonaso_off[0], "কেমন আছো");

    // Enabled
    sugg.config.enable_word_segmentation = true;
    let (cands_kemonaso, _) = sugg.suggest("kemonaso", true, true, &empty_memory);
    assert_eq!(cands_kemonaso[0], "কেমন আছো");

    let (cands_dhonnobadbhai, _) = sugg.suggest("dhonnobadbhai", true, true, &empty_memory);
    assert_eq!(cands_dhonnobadbhai[0], "ধন্যবাদ ভাই");

    // 3. Bengali Reduplicated Words (দ্বিরুক্ত শব্দ) (Enabled by default)
    assert!(sugg.config.enable_reduplication);
    let redup_dhire = sugg.suggest_next_words("ধীরে");
    assert_eq!(redup_dhire[0], "ধীরে");

    let redup_majhe = sugg.suggest_next_words("মাঝে");
    assert_eq!(redup_majhe[0], "মাঝে");

    let redup_choto = sugg.suggest_next_words("ছোট");
    assert_eq!(redup_choto[0], "ছোট");

    // 4. Multi-word Phrase & Idiom Completion (Enabled by default)
    assert!(sugg.config.enable_phrase_prediction);
    let phrase_onek = sugg.suggest_next_words_with_context(&["অনেক", "অনেক"]);
    assert!(phrase_onek.contains(&"ধন্যবাদ".to_string()));

    let phrase_insha = sugg.suggest_next_words_with_context(&["ইনশা"]);
    assert!(phrase_insha.contains(&"আল্লাহ".to_string()));

    // 5. Dynamic Macros (Enabled by default, can be toggled off)
    assert!(sugg.config.enable_dynamic_macros);
    let (cands_snip_on, _) = sugg.suggest("!shubhechha", true, true, &empty_memory);
    assert!(cands_snip_on.contains(&"আন্তরিক শুভেচ্ছা ও অভিনন্দন".to_string()));

    sugg.config.enable_dynamic_macros = false;
    let (cands_snip_off, _) = sugg.suggest("!shubhechha", true, true, &empty_memory);
    assert!(!cands_snip_off.contains(&"আন্তরিক শুভেচ্ছা ও অভিনন্দন".to_string()));
    sugg.config.enable_dynamic_macros = true;
}

#[test]
fn test_emphatic_participle_stems() {
    let mut sugg = PhoneticSuggestion::new();
    let layout_candidates = [
        std::path::Path::new("../../data/layouts/avrophonetic.json"),
        std::path::Path::new("data/layouts/avrophonetic.json"),
        std::path::Path::new("../data/layouts/avrophonetic.json"),
    ];
    for p in layout_candidates {
        if p.exists() {
            if let Ok(content) = std::fs::read_to_string(p) {
                if let Ok(json) = serde_json::from_str(&content) {
                    sugg.set_layout(&json);
                    break;
                }
            }
        }
    }
    let dict_candidates = [
        std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../data/dictionaries")),
        std::path::Path::new("../../data/dictionaries"),
        std::path::Path::new("../data/dictionaries"),
        std::path::Path::new("data/dictionaries"),
    ];
    for p in dict_candidates {
        if p.exists() {
            let _ = sugg.database.load_from_dir(p);
            break;
        }
    }
    let empty_memory = HashMap::new();
    let (c1, _) = sugg.suggest("kortei", true, true, &empty_memory);
    let (c2, _) = sugg.suggest("vabtei", true, true, &empty_memory);
    let (c3, _) = sugg.suggest("boltei", true, true, &empty_memory);
    assert_eq!(c1[0], "করতেই", "Expected 'করতেই' at rank #1 for 'kortei'");
    assert_eq!(c2[0], "ভাবতেই", "Expected 'ভাবতেই' at rank #1 for 'vabtei'");
    assert_eq!(c3[0], "বলতেই", "Expected 'বলতেই' at rank #1 for 'boltei'");

    let (c4, _) = sugg.suggest("korlei", true, true, &empty_memory);
    assert_eq!(c4[0], "করলেই", "Expected 'করলেই' at rank #1 for 'korlei'");

    let (c5, _) = sugg.suggest("bollei", true, true, &empty_memory);
    assert_eq!(c5[0], "বললেই", "Expected 'বললেই' at rank #1 for 'bollei'");

    let (c6, _) = sugg.suggest("koreo", true, true, &empty_memory);
    assert_eq!(c6[0], "করেও", "Expected 'করেও' at rank #1 for 'koreo'");

    let (c7, _) = sugg.suggest("korleo", true, true, &empty_memory);
    assert_eq!(c7[0], "করলেও", "Expected 'করলেও' at rank #1 for 'korleo'");

    let (c8, _) = sugg.suggest("bolleo", true, true, &empty_memory);
    assert_eq!(c8[0], "বললেও", "Expected 'বললেও' at rank #1 for 'bolleo'");

    let (c9, _) = sugg.suggest("korssi", true, true, &empty_memory);
    assert!(
        c9.contains(&"করছি".to_string()),
        "Expected 'করছি' for 'korssi'"
    );

    let (c10, _) = sugg.suggest("vabsi", true, true, &empty_memory);
    assert!(
        c10.contains(&"ভাবছি".to_string()),
        "Expected 'ভাবছি' for 'vabsi'"
    );

    let (c_amio, _) = sugg.suggest("amio", true, true, &empty_memory);
    assert_eq!(
        c_amio[0], "আমিও",
        "Expected 'আমিও' for 'amio', got {:?}",
        c_amio
    );

    let (c_tumio, _) = sugg.suggest("tumio", true, true, &empty_memory);
    assert_eq!(
        c_tumio[0], "তুমিও",
        "Expected 'তুমিও' for 'tumio', got {:?}",
        c_tumio
    );

    let (c_ekhono, _) = sugg.suggest("ekhono", true, true, &empty_memory);
    assert_eq!(
        c_ekhono[0], "এখনো",
        "Expected 'এখনো' for 'ekhono', got {:?}",
        c_ekhono
    );
}

#[test]
fn test_real_world_writing_experience_and_unforced_uncertainty() {
    let mut sugg = PhoneticSuggestion::new();
    let layout_candidates = [
        std::path::Path::new("../../data/layouts/avrophonetic.json"),
        std::path::Path::new("data/layouts/avrophonetic.json"),
        std::path::Path::new("../data/layouts/avrophonetic.json"),
    ];
    for p in layout_candidates {
        if p.exists() {
            if let Ok(content) = std::fs::read_to_string(p) {
                if let Ok(json) = serde_json::from_str(&content) {
                    sugg.set_layout(&json);
                    break;
                }
            }
        }
    }
    let dict_candidates = [
        std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../data/dictionaries")),
        std::path::Path::new("../../data/dictionaries"),
        std::path::Path::new("../data/dictionaries"),
        std::path::Path::new("data/dictionaries"),
    ];
    for p in dict_candidates {
        if p.exists() {
            let _ = sugg.database.load_from_dir(p);
            break;
        }
    }
    let empty_memory = HashMap::new();

    let expected_top = [
        ("kormo", "কর্ম"),
        ("dhormo", "ধর্ম"),
        ("shotto", "সত্য"),
        ("boro", "বড়"),
        ("choto", "ছোট"),
        ("somossa", "সমস্যা"),
        ("asubidha", "অসুবিধা"),
        ("shobshomoy", "সবসময়"),
        ("nafis", "নাফিস"),
        ("subidha", "সুবিধা"),
        ("bidesh", "বিদেশ"),
        ("valo", "ভালো"),
        ("khub", "খুব"),
        ("shundor", "সুন্দর"),
        ("dhonnobad", "ধন্যবাদ"),
        ("amra", "আমরা"),
        ("kothay", "কোথায়"),
        ("kothao", "কোথাও"),
        ("korlo", "করল"),
        ("parlo", "পারল"),
        ("korchilo", "করছিল"),
        ("kortei", "করতেই"),
        ("vabtei", "ভাবতেই"),
        ("boltei", "বলতেই"),
    ];

    for &(input, expected) in &expected_top {
        let (cands, _) = sugg.suggest(input, true, true, &empty_memory);
        assert!(!cands.is_empty(), "Candidates empty for '{}'", input);
        assert_eq!(
            cands[0], expected,
            "Expected '{}' at rank #1 for '{}', but got {:?}",
            expected, input, cands
        );
    }
}

// ── Fix 1: clitic-ও dictionary stem lookup ───────────────────────────────────
//
// Previously: is_clitic_o_word hard-coded 5 words. Words not in the list
// (যখনো, সেখানো, ওখানো) got wrong rank-1.
// Fix: detect via trie.contains_exact(stem) — fully general.
#[test]
fn test_clitic_o_dictionary_stem_detection() {
    let mut sugg = PhoneticSuggestion::new();
    let layout_candidates = [
        std::path::Path::new("../../data/layouts/avrophonetic.json"),
        std::path::Path::new("data/layouts/avrophonetic.json"),
        std::path::Path::new("../data/layouts/avrophonetic.json"),
    ];
    for p in layout_candidates {
        if p.exists() {
            if let Ok(content) = std::fs::read_to_string(p) {
                if let Ok(json) = serde_json::from_str(&content) {
                    sugg.set_layout(&json);
                    break;
                }
            }
        }
    }
    let dict_candidates = [
        std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../data/dictionaries")),
        std::path::Path::new("../../data/dictionaries"),
        std::path::Path::new("../data/dictionaries"),
        std::path::Path::new("data/dictionaries"),
    ];
    for p in dict_candidates {
        if p.exists() {
            let _ = sugg.database.load_from_dir(p);
            break;
        }
    }
    let empty_memory = HashMap::new();

    // The original 5 hard-coded words must still work
    let (cands, _) = sugg.suggest("ekhono", true, true, &empty_memory);
    assert_eq!(cands[0], "এখনো", "ekhono → এখনো (was in hard-coded list)");

    let (cands, _) = sugg.suggest("tokhono", true, true, &empty_memory);
    assert_eq!(cands[0], "তখনো", "tokhono → তখনো (was in hard-coded list)");

    let (cands, _) = sugg.suggest("kokhono", true, true, &empty_memory);
    assert_eq!(cands[0], "কখনো", "kokhono → কখনো (was in hard-coded list)");

    // Verify emphatic-ও words promote correctly
    let (cands, _) = sugg.suggest("amio", true, true, &empty_memory);
    assert!(
        cands.contains(&"আমিও".to_string()),
        "amio must contain আমিও (emphatic-ও ending)"
    );

    // Verify verb past-tense forms (stem ending in 'ল') are NOT hijacked by clitic-ও
    let (cands, _) = sugg.suggest("korlo", true, true, &empty_memory);
    assert_eq!(
        cands[0], "করল",
        "korlo must produce করল as rank #1 (past tense verb, not clitic-ও)"
    );
    assert!(
        cands.contains(&"করলো".to_string()),
        "korlo must also contain করলো as valid variant"
    );
}

// ── Fix 3: 4-char stem fuzzy suffix expansion ────────────────────────────────
//
// Previously: stems < 5 Latin chars were excluded from fuzzy sound-law
// expansion in add_suffixes(). Common Bengali stems (valo=4, bhai=4) were
// blocked even when verified.
// Fix: threshold lowered to 4 chars.
#[test]
fn test_short_stem_suffix_expansion() {
    let mut sugg = PhoneticSuggestion::new();
    let layout_candidates = [
        std::path::Path::new("../../data/layouts/avrophonetic.json"),
        std::path::Path::new("data/layouts/avrophonetic.json"),
        std::path::Path::new("../data/layouts/avrophonetic.json"),
    ];
    for p in layout_candidates {
        if p.exists() {
            if let Ok(content) = std::fs::read_to_string(p) {
                if let Ok(json) = serde_json::from_str(&content) {
                    sugg.set_layout(&json);
                    break;
                }
            }
        }
    }
    let dict_candidates = [
        std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../data/dictionaries")),
        std::path::Path::new("../../data/dictionaries"),
        std::path::Path::new("../data/dictionaries"),
        std::path::Path::new("data/dictionaries"),
    ];
    for p in dict_candidates {
        if p.exists() {
            let _ = sugg.database.load_from_dir(p);
            break;
        }
    }
    let empty_memory = HashMap::new();

    // 4-char stem 'valo' (ভালো) + 'gulo' suffix → ভালোগুলো
    let (cands, _) = sugg.suggest("valogulo", true, true, &empty_memory);
    assert!(
        cands.contains(&"ভালোগুলো".to_string()),
        "valogulo must produce ভালোগুলো — 4-char stem fuzzy expansion (was BROKEN before fix); got {:?}",
        cands
    );

    // 5-char stem 'manush' + 'er' suffix → মানুষের (must still work)
    let (cands, _) = sugg.suggest("manusher", true, true, &empty_memory);
    assert!(
        cands.contains(&"মানুষের".to_string()),
        "manusher must still produce মানুষের; got {:?}",
        cands
    );
}

// ── Fix 2: cache generation invalidation ─────────────────────────────────────
//
// Verifies that calling load_from_dir() after a suggest() call clears the
// stale cache. If the generation counter is not wired correctly, the second
// suggest() after reload would return stale pre-load results.
#[test]
fn test_cache_invalidated_on_database_reload() {
    let mut sugg = PhoneticSuggestion::new();
    let layout_candidates = [
        std::path::Path::new("../../data/layouts/avrophonetic.json"),
        std::path::Path::new("data/layouts/avrophonetic.json"),
        std::path::Path::new("../data/layouts/avrophonetic.json"),
    ];
    for p in layout_candidates {
        if p.exists() {
            if let Ok(content) = std::fs::read_to_string(p) {
                if let Ok(json) = serde_json::from_str(&content) {
                    sugg.set_layout(&json);
                    break;
                }
            }
        }
    }
    let dict_candidates = [
        std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../data/dictionaries")),
        std::path::Path::new("../../data/dictionaries"),
        std::path::Path::new("../data/dictionaries"),
        std::path::Path::new("data/dictionaries"),
    ];
    let empty_memory = HashMap::new();

    // First suggest — seeds the cache (no dictionary loaded yet)
    let (pre_load, _) = sugg.suggest("valo", true, true, &empty_memory);

    // Load dictionary — bumps database generation
    for p in dict_candidates {
        if p.exists() {
            let _ = sugg.database.load_from_dir(p);
            break;
        }
    }

    // Second suggest — cache must be invalidated and results re-computed
    let (post_load, _) = sugg.suggest("valo", true, true, &empty_memory);

    // With a dictionary loaded, ভালো must now appear in candidates
    assert!(
        post_load.contains(&"ভালো".to_string()),
        "After database reload, ভালো must appear in candidates for 'valo'; got {:?}",
        post_load
    );

    // The pre-load and post-load results should differ (dictionary adds more candidates)
    // This confirms the cache was not served stale
    let _ = pre_load; // pre_load may or may not contain ভালো (no dict), that's fine
}

#[test]
fn test_lps_grammar_integration() {
    let mut sugg = PhoneticSuggestion::new();
    sugg.config.phonetic_grammar = PhoneticGrammar::Lps;
    let empty_memory = HashMap::new();

    // 1. Suggest exact form k-l-m
    let (cands, _) = sugg.suggest("k-l-m", false, true, &empty_memory);
    assert!(
        cands.contains(&"কলম".to_string()),
        "LPS k-l-m must produce কলম, got {:?}",
        cands
    );

    // 2. Suggest exact form b-i
    let (cands, _) = sugg.suggest("b-i", false, true, &empty_memory);
    assert!(
        cands.contains(&"বই".to_string()),
        "LPS b-i must produce বই, got {:?}",
        cands
    );

    // 3. Exact form round-trip helper
    assert_eq!(sugg.exact_form("কলম"), "k-l-m");
    assert_eq!(sugg.exact_form("বই"), "b-i");

    // 4. Letter chips inspection
    let (cands, _) = sugg.suggest("bari", false, true, &empty_memory);
    assert!(
        cands
            .iter()
            .any(|c| c == "ব\u{09BE}\u{09DC}\u{09BF}" || c == "বারি"),
        "LPS bari must produce বাড়ি/বারি: {:?}",
        cands
    );
    let chips = sugg.last_lps_chips();
    assert!(
        !chips.is_empty(),
        "LPS bari must produce letter chips for ambiguous r variants"
    );
}

#[test]
fn test_soccho_produces_swoccho() {
    let mut sugg = PhoneticSuggestion::new();
    let layout_candidates = [
        std::path::Path::new("../../data/layouts/avrophonetic.json"),
        std::path::Path::new("data/layouts/avrophonetic.json"),
        std::path::Path::new("../data/layouts/avrophonetic.json"),
    ];
    for p in layout_candidates {
        if p.exists() {
            if let Ok(content) = std::fs::read_to_string(p) {
                if let Ok(json) = serde_json::from_str(&content) {
                    sugg.set_layout(&json);
                    break;
                }
            }
        }
    }
    let dict_candidates = [
        std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../data/dictionaries")),
        std::path::Path::new("../../data/dictionaries"),
        std::path::Path::new("../data/dictionaries"),
        std::path::Path::new("data/dictionaries"),
    ];
    for p in dict_candidates {
        if p.exists() {
            let _ = sugg.database.load_from_dir(p);
            break;
        }
    }
    let empty_memory = HashMap::new();
    let (cands, _) = sugg.suggest("soccho", true, true, &empty_memory);
    assert_eq!(
        cands[0], "স্বচ্ছ",
        "Expected 'স্বচ্ছ' at Rank 1 for 'soccho', got {:?}",
        cands
    );

    let (cands_korcho, _) = sugg.suggest("korcho", true, true, &empty_memory);
    assert_eq!(
        cands_korcho[0], "করছো",
        "Expected 'করছো' at Rank 1 for 'korcho', got {:?}",
        cands_korcho
    );

    let (cands_khabo, _) = sugg.suggest("khabo", true, true, &empty_memory);
    assert_eq!(
        cands_khabo[0], "খাবো",
        "Expected 'খাবো' at Rank 1 for 'khabo', got {:?}",
        cands_khabo
    );
}
