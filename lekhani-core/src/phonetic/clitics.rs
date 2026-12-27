//! Dependency-injected bilingual clitic resolution for Avro/Phonetic engines.
//!
//! Shared across Android, Linux, and Windows frontends without coupling to
//! platform-specific globals or asset loaders.

use super::PhoneticDatabase;
use lekhani_parser::has_explicit_avro_intent;

/// Returns true when a Bengali stem ends in a vowel sign, independent vowel, or anusvara
/// so `-e`/`-er` enclitics select the euphonic `য়`-glide (`য়ে`/`য়ের`).
#[inline]
pub fn ends_with_bengali_vowel_or_anusvara(s: &str) -> bool {
    s.chars().last().is_some_and(|c| {
        matches!(
            c,
            'া' | 'ি'
                | 'ী'
                | 'ু'
                | 'ূ'
                | 'ৃ'
                | 'ে'
                | 'ৈ'
                | 'ো'
                | 'ৌ'
                | 'আ'
                | 'ই'
                | 'ঈ'
                | 'উ'
                | 'ঊ'
                | 'ঋ'
                | 'এ'
                | 'ঐ'
                | 'ও'
                | 'ঔ'
                | 'ং'
        )
    })
}

/// Resolves bilingual hyphenated enclitics attached to Latin words (e.g. `"Facebook-e"` → `"Facebook-এ"`).
pub fn resolve_bilingual_hyphen_clitic(
    input: &str,
    is_english_word: impl Fn(&str) -> bool,
    convert_raw: impl Fn(&str) -> String,
    transliterate: impl Fn(&str) -> (String, Vec<String>),
) -> Option<(String, Vec<String>)> {
    if !input.contains('-') || input.starts_with('-') || input.ends_with('-') {
        return None;
    }

    let dash_idx = input.rfind('-')?;
    let (base, suffix_with_dash) = input.split_at(dash_idx);
    let suffix = &suffix_with_dash[1..];

    if base.is_empty()
        || suffix.is_empty()
        || !base
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return None;
    }

    if has_explicit_avro_intent(base) && !is_english_word(base) {
        return None;
    }

    let lower_suffix = suffix.to_lowercase();

    // If suffix itself is a recognized English word, the whole token is a hyphenated English compound.
    if is_english_word(suffix) {
        return Some((input.to_string(), vec![input.to_string()]));
    }

    let b_clitic = match lower_suffix.as_str() {
        "e" => "-এ",
        "te" => "-তে",
        "r" => "-র",
        "er" => "-এর",
        "ta" => "-টা",
        "ti" => "-টি",
        "ke" => "-কে",
        "gulo" => "-গুলো",
        "gulor" => "-গুলোর",
        "der" => "-দের",
        "o" => "-ও",
        "i" => "-ই",
        "bhittik" => "-ভিত্তিক",
        "shongkranto" => "-সংক্রান্ত",
        _ => {
            let is_base_latin = base.contains('-')
                || base.chars().any(|c| c.is_ascii_uppercase())
                || is_english_word(base);
            if !is_base_latin {
                return None;
            }
            let suffix_conv = convert_raw(suffix);
            if !suffix_conv.is_empty() {
                let in_flight_primary = format!("{}-{}", base, suffix_conv);
                let in_flight_cands = vec![in_flight_primary.clone(), input.to_string()];
                return Some((in_flight_primary, in_flight_cands));
            }
            return None;
        }
    };

    let primary = format!("{}{}", base, b_clitic);
    let mut candidates = vec![primary.clone(), input.to_string()];

    let (base_bn, _) = transliterate(base);
    let effective_base_bn = if !base_bn.is_empty() && base_bn != base {
        base_bn
    } else {
        let base_conv = convert_raw(base);
        if !base_conv.is_empty() && base_conv != base {
            base_conv
        } else {
            String::new()
        }
    };

    if !effective_base_bn.is_empty() {
        let hyphen_cand = format!("{}{}", effective_base_bn, b_clitic);
        if !candidates.contains(&hyphen_cand) {
            candidates.push(hyphen_cand);
        }

        let unified_clitic = match lower_suffix.as_str() {
            "e" => {
                if ends_with_bengali_vowel_or_anusvara(&effective_base_bn) {
                    "য়ে"
                } else {
                    "ে"
                }
            }
            "er" => {
                if ends_with_bengali_vowel_or_anusvara(&effective_base_bn) {
                    "য়ের"
                } else {
                    "ের"
                }
            }
            "r" => "র",
            "te" => "তে",
            "ta" => "টা",
            "ti" => "টি",
            "ke" => "কে",
            "gulo" => "গুলো",
            "gulor" => "গুলোর",
            "der" => "দের",
            "bhittik" => "ভিত্তিক",
            "shongkranto" => "সংক্রান্ত",
            "i" => "ই",
            "o" => "ও",
            _ => "",
        };

        if !unified_clitic.is_empty() {
            let unified_cand = format!("{}{}", effective_base_bn, unified_clitic);
            if !candidates.contains(&unified_cand) {
                candidates.push(unified_cand.clone());
            }

            let is_romanized_bengali_compound = [
                "varsity", "ma", "ghotona", "baba", "bhai", "bon", "bari", "gari", "rasta",
                "kotha", "aj",
            ]
            .contains(&base.to_lowercase().as_str())
                && !base.chars().next().is_some_and(|c| c.is_uppercase());

            if is_romanized_bengali_compound {
                candidates.retain(|c| c != &unified_cand);
                candidates.insert(0, unified_cand.clone());
                return Some((unified_cand, candidates));
            } else {
                return Some((primary, candidates));
            }
        }
    }

    Some((primary, candidates))
}

/// Resolves unhyphenated bilingual enclitics attached to Latin words
/// (e.g. `"WhatsAppe"` → `"WhatsApp-এ"`, `"Meetinger"` → `"Meeting-এর"`).
pub fn resolve_unhyphenated_bilingual_clitic(
    input: &str,
    db: &PhoneticDatabase,
    has_override: impl Fn(&str) -> bool,
    is_english_word: impl Fn(&str) -> bool,
    convert_raw: impl Fn(&str) -> String,
    transliterate: impl Fn(&str) -> (String, Vec<String>),
) -> Option<(String, Vec<String>)> {
    if input.is_empty() || !input.is_ascii() || input.contains('-') || input.len() < 3 {
        return None;
    }

    let lower = input.to_lowercase();
    if has_override(input) || has_override(&lower) {
        return None;
    }

    let def_conv = convert_raw(input);
    let def_lower_conv = convert_raw(&lower);

    // If the entire token already resolves to an exact valid Bengali dictionary word, do not decouple.
    if (!def_conv.is_empty()
        && (db.is_exact_dictionary_word(&def_conv) || db.trie.contains_exact(&def_conv)))
        || (!def_lower_conv.is_empty()
            && (db.is_exact_dictionary_word(&def_lower_conv)
                || db.trie.contains_exact(&def_lower_conv)))
    {
        return None;
    }

    const CLITIC_SUFFIXES: &[(&str, &str)] = &[
        ("gulor", "-গুলোর"),
        ("gulote", "-গুলোতে"),
        ("gulo", "-গুলো"),
        ("gula", "-গুলা"),
        ("guli", "-গুলি"),
        ("derke", "-দেরকে"),
        ("der", "-দের"),
        ("marse", " মারছে"),
        ("marlam", " মারলাম"),
        ("kora", " করা"),
        ("kore", " করে"),
        ("koro", " করো"),
        ("bhittik", "-ভিত্তিক"),
        ("shongkranto", "-সংক্রান্ত"),
        ("er", "-এর"),
        ("te", "-তে"),
        ("ta", "-টা"),
        ("ti", "-টি"),
        ("ke", "-কে"),
        ("ra", "-রা"),
        ("re", "-রে"),
        ("e", "-এ"),
        ("o", "-ও"),
        ("i", "-ই"),
    ];

    for &(suf, b_clitic) in CLITIC_SUFFIXES {
        if lower.ends_with(suf) && input.len() > suf.len() {
            let base = &input[..input.len() - suf.len()];
            if base.is_empty() || !base.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                continue;
            }

            if has_explicit_avro_intent(base) {
                continue;
            }

            let is_all_upper_acronym =
                base.len() >= 2 && base.chars().all(|c| c.is_ascii_uppercase());
            let is_camel_or_title = base.len() >= 3
                && base.chars().next().is_some_and(|c| c.is_ascii_uppercase())
                && base.chars().skip(1).all(|c| c.is_ascii_lowercase());
            let is_recognized_english = base.len() >= 3 && is_english_word(base);
            let is_known_brand_or_tech = matches!(
                base.to_lowercase().as_str(),
                "whatsapp"
                    | "facebook"
                    | "google"
                    | "youtube"
                    | "instagram"
                    | "twitter"
                    | "tiktok"
                    | "zoom"
                    | "skype"
                    | "android"
                    | "windows"
                    | "linux"
                    | "apple"
                    | "microsoft"
                    | "bkash"
                    | "nagad"
                    | "rocket"
                    | "upay"
                    | "uber"
                    | "pathao"
                    | "daraz"
                    | "foodpanda"
                    | "netflix"
                    | "spotify"
                    | "telegram"
                    | "signal"
                    | "gmail"
                    | "yahoo"
                    | "wifi"
                    | "bluetooth"
                    | "laptop"
                    | "desktop"
                    | "monitor"
                    | "server"
                    | "cloud"
                    | "bug"
                    | "meeting"
                    | "post"
                    | "link"
                    | "call"
                    | "group"
                    | "chat"
                    | "message"
                    | "status"
                    | "story"
                    | "video"
                    | "audio"
                    | "photo"
                    | "camera"
                    | "file"
                    | "app"
                    | "code"
                    | "commit"
                    | "branch"
                    | "repo"
                    | "issue"
                    | "pr"
                    | "merge"
                    | "test"
                    | "fail"
                    | "pass"
                    | "click"
                    | "share"
                    | "like"
                    | "comment"
                    | "feed"
                    | "stream"
                    | "cash"
                    | "bank"
                    | "card"
                    | "bill"
                    | "offer"
            );

            let clean_base_lower = base.to_lowercase();
            let has_loanword =
                PhoneticDatabase::get_bilingual_loanword(&clean_base_lower).is_some();
            let is_valid_stem = if suf.len() == 1 {
                is_all_upper_acronym || is_camel_or_title || is_known_brand_or_tech || has_loanword
            } else {
                is_all_upper_acronym
                    || is_camel_or_title
                    || is_recognized_english
                    || is_known_brand_or_tech
                    || has_loanword
            };

            if is_valid_stem {
                let code_mix_primary = format!("{}{}", base, b_clitic);
                let mut primary = code_mix_primary.clone();
                let mut candidates = vec![code_mix_primary];

                if let Some((bn_loan, _)) =
                    PhoneticDatabase::get_bilingual_loanword(&clean_base_lower)
                {
                    let unified_clitic = match suf {
                        "e" => {
                            if ends_with_bengali_vowel_or_anusvara(bn_loan) {
                                "য়ে"
                            } else {
                                "ে"
                            }
                        }
                        "er" => {
                            if ends_with_bengali_vowel_or_anusvara(bn_loan) {
                                "য়ের"
                            } else {
                                "ের"
                            }
                        }
                        "te" => "তে",
                        "ta" => "টা",
                        "ti" => "টি",
                        "ke" => "কে",
                        "gulo" => "গুলো",
                        "gulor" => "গুলোর",
                        "der" => "দের",
                        "ra" => "রা",
                        "i" => "ই",
                        "o" => "ও",
                        _ => "",
                    };
                    if !unified_clitic.is_empty() {
                        let bn_cand = format!("{}{}", bn_loan, unified_clitic);
                        if base.chars().all(|c| c.is_lowercase()) && !is_all_upper_acronym {
                            primary = bn_cand.clone();
                            if !candidates.contains(&bn_cand) {
                                candidates.insert(0, bn_cand);
                            }
                        } else if !candidates.contains(&bn_cand) {
                            candidates.push(bn_cand);
                        }
                    }
                    let bn_hyphen_cand =
                        format!("{}-{}", bn_loan, b_clitic.trim_start_matches('-').trim());
                    if !candidates.contains(&bn_hyphen_cand) {
                        candidates.push(bn_hyphen_cand);
                    }
                }

                let (base_bn, _) = transliterate(base);
                if !base_bn.is_empty() && base_bn != base {
                    let avro_cand = format!("{}{}", base_bn, b_clitic);
                    if !candidates.contains(&avro_cand) {
                        candidates.push(avro_cand);
                    }
                }

                if !candidates.contains(&input.to_string()) {
                    candidates.push(input.to_string());
                }

                return Some((primary, candidates));
            }
        }
    }

    None
}
