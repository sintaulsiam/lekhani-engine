//! Pure-Rust Bengali fixed/Probaho layout helpers.
//!
//! Shared across Android, Linux, and Windows frontends for vowel/consonant
//! classification, kar promotion/demotion, dynamic conjunct suggestions after
//! Hasanta (`্`), and agglutinative inflectional suffix generation.

/// Returns true if the character is a Bengali vowel (independent or dependent Kar).
#[inline]
pub fn is_bengali_vowel(c: char) -> bool {
    matches!(c,
        '\u{0985}'..='\u{0994}' // Independent vowels: অ..ঔ
        | '\u{09BE}'..='\u{09CC}' // Dependent vowel signs (Kars): া..ৌ
        | '\u{09E0}'..='\u{09E1}' // ৠ, ৡ
    )
}

/// Returns true if the character is a Bengali consonant or consonant modifier (Virama/Hasanta, Nukta).
#[inline]
pub fn is_bengali_consonant_or_modifier(c: char) -> bool {
    matches!(c,
        '\u{0995}'..='\u{09B9}' // Consonants: ক..হ
        | '\u{09CE}'             // Khanda Ta: ৎ
        | '\u{09DC}'..='\u{09DF}' // ড়, ঢ়, য়
        | '\u{09CD}'             // Virama / Hasanta: ্
        | '\u{09BC}'             // Nukta: ়
    )
}

/// Returns true if the character is a delimiter, whitespace, or punctuation.
#[inline]
pub fn is_bengali_punctuation_or_space(c: char) -> bool {
    c.is_whitespace()
        || matches!(
            c,
            '।' | '॥'
                | ','
                | ';'
                | ':'
                | '?'
                | '!'
                | '.'
                | '"'
                | '\''
                | '('
                | ')'
                | '['
                | ']'
                | '{'
                | '}'
                | '-'
                | '—'
                | '–'
                | '/'
                | '\\'
        )
}

/// Promotes a vowel modifier (Kar) to its corresponding independent vowel when
/// typed at the beginning of a word, after whitespace/punctuation, or following
/// another vowel.
pub fn promote_kar_if_needed(kar: &str, should_promote: bool) -> String {
    if !should_promote {
        return kar.to_string();
    }

    match kar {
        "া" => "আ".to_string(),
        "ি" => "ই".to_string(),
        "ী" => "ঈ".to_string(),
        "ু" => "উ".to_string(),
        "ূ" => "ঊ".to_string(),
        "ৃ" => "ঋ".to_string(),
        "ে" => "এ".to_string(),
        "ৈ" => "ঐ".to_string(),
        "ো" => "ও".to_string(),
        "ৌ" => "ঔ".to_string(),
        _ => kar.to_string(),
    }
}

/// Converts proxy vowels lacking a dedicated unshifted Kar key (`ঋ`, `ঔ`, `আ`)
/// into their Kar sign when preceded by a consonant.
///
/// Independent vowels `ই`, `ও`, `উ`, `এ`, `ঈ`, `ঊ`, `ঐ` are intentionally NOT
/// demoted after a consonant because Bengali has high-frequency words such as
/// কই, বই, কও, বউ, হই, হও, সই, দই, নই.
pub fn demote_vowel_to_kar_if_preceded_by_consonant(
    vowel: &str,
    preceded_by_consonant: bool,
) -> String {
    if !preceded_by_consonant {
        return vowel.to_string();
    }

    match vowel {
        "ঋ" => "ৃ".to_string(),
        "ঔ" => "ৌ".to_string(),
        "আ" => "া".to_string(),
        _ => vowel.to_string(),
    }
}

/// Returns dynamic conjunct suggestions when Hasanta (`্`) is typed after `last_consonant`.
pub fn get_conjunct_suggestions(last_consonant: char) -> Vec<String> {
    if last_consonant == 'র' {
        return vec![
            "র\u{200D}্য".to_string(),
            "র্য".to_string(),
            "র্ম".to_string(),
            "র্ক".to_string(),
            "র্ষ".to_string(),
            "র্ত".to_string(),
            "র্দ".to_string(),
            "র্ব".to_string(),
            "র্থ".to_string(),
            "র্জ".to_string(),
            "র্ণ".to_string(),
            "র্শ".to_string(),
            "র্গ".to_string(),
            "র্ধ".to_string(),
            "র্প".to_string(),
            "র্ভ".to_string(),
            "র্স".to_string(),
            "র্ঘ".to_string(),
            "র্চ".to_string(),
            "র্ন".to_string(),
            "র্হ".to_string(),
        ];
    }
    let prefix = format!("{} + ্", last_consonant);
    let mut results: Vec<String> = crate::conjuncts::ConjunctCatalog::all()
        .into_iter()
        .filter(|info| info.breakdown.starts_with(&prefix))
        .map(|info| info.conjunct)
        .collect();

    let is_eligible = is_bengali_consonant_or_modifier(last_consonant)
        && !matches!(
            last_consonant,
            'র' | '্' | 'ৎ' | 'ড়' | 'ঢ়' | '়' | 'ং' | 'ঃ' | 'ঁ'
        );

    if is_eligible {
        // 1. R-phola (্র)
        if last_consonant != 'য়' {
            let rphola = format!("{}্র", last_consonant);
            if !results.contains(&rphola) {
                results.push(rphola);
            }
        }

        // 2. Ya-phola (্য)
        let yaphola = format!("{}্য", last_consonant);
        if !results.contains(&yaphola) {
            results.push(yaphola);
        }

        // 3. Ba-phola (্ব)
        if matches!(
            last_consonant,
            'শ' | 'দ'
                | 'ত'
                | 'স'
                | 'ধ'
                | 'হ'
                | 'ম'
                | 'ব'
                | 'জ'
                | 'ক'
                | 'খ'
                | 'গ'
                | 'ল'
        ) {
            let baphola = format!("{}্ব", last_consonant);
            if !results.contains(&baphola) {
                results.push(baphola);
            }
        }

        // 4. Ma-phola (্ম)
        if matches!(
            last_consonant,
            'ত' | 'দ' | 'স' | 'শ' | 'হ' | 'ম' | 'ল' | 'গ' | 'ষ' | 'ক' | 'ণ' | 'ন'
        ) {
            let maphola = format!("{}্ম", last_consonant);
            if !results.contains(&maphola) {
                results.push(maphola);
            }
        }

        // 5. La-phola (্ল)
        if matches!(
            last_consonant,
            'শ' | 'প' | 'ক' | 'গ' | 'ব' | 'ম' | 'ফ' | 'হ' | 'স'
        ) {
            let laphola = format!("{}্ল", last_consonant);
            if !results.contains(&laphola) {
                results.push(laphola);
            }
        }

        // 6. Geminate conjunct (e.g. ক্ক, ত্ত, ব্ব, ল্ল, প্প, ম্ম, ন্ন, চ্চ, জ্জ, দ্দ, স্স, ট্ট, ড্ড)
        if matches!(
            last_consonant,
            'ক' | 'গ'
                | 'চ'
                | 'জ'
                | 'ট'
                | 'ড'
                | 'ণ'
                | 'ত'
                | 'দ'
                | 'ন'
                | 'প'
                | 'ব'
                | 'ম'
                | 'ল'
                | 'শ'
                | 'ষ'
                | 'স'
        ) {
            let geminate = format!("{}{}{}", last_consonant, '্', last_consonant);
            if !results.contains(&geminate) {
                results.push(geminate);
            }
        }

        // 7. Special primary conjunct promotions
        match last_consonant {
            'ক' => {
                if !results.contains(&"ক্ষ".to_string()) {
                    results.push("ক্ষ".to_string());
                }
            }
            'জ' => {
                if !results.contains(&"জ্ঞ".to_string()) {
                    results.push("জ্ঞ".to_string());
                }
            }
            'ঞ' => {
                if !results.contains(&"ঞ্চ".to_string()) {
                    results.push("ঞ্চ".to_string());
                }
                if !results.contains(&"ঞ্জ".to_string()) {
                    results.push("ঞ্জ".to_string());
                }
            }
            'দ' => {
                if !results.contains(&"দ্ধ".to_string()) {
                    results.push("দ্ধ".to_string());
                }
            }
            'গ' => {
                if !results.contains(&"গ্ধ".to_string()) {
                    results.push("গ্ধ".to_string());
                }
            }
            'স' => {
                if !results.contains(&"স্ত".to_string()) {
                    results.push("স্ত".to_string());
                }
                if !results.contains(&"স্থ".to_string()) {
                    results.push("স্থ".to_string());
                }
                if !results.contains(&"স্প".to_string()) {
                    results.push("স্প".to_string());
                }
                if !results.contains(&"স্ফ".to_string()) {
                    results.push("স্ফ".to_string());
                }
            }
            'ষ' => {
                if !results.contains(&"ষ্ট".to_string()) {
                    results.push("ষ্ট".to_string());
                }
                if !results.contains(&"ষ্ঠ".to_string()) {
                    results.push("ষ্ঠ".to_string());
                }
                if !results.contains(&"ষ্ণ".to_string()) {
                    results.push("ষ্ণ".to_string());
                }
            }
            'হ' => {
                if !results.contains(&"হ্ন".to_string()) {
                    results.push("হ্ন".to_string());
                }
                if !results.contains(&"হ্ম".to_string()) {
                    results.push("হ্ম".to_string());
                }
                if !results.contains(&"হ্ল".to_string()) {
                    results.push("হ্ল".to_string());
                }
                if !results.contains(&"হৃ".to_string()) {
                    results.push("হৃ".to_string());
                }
            }
            _ => {}
        }

        // 8. Reph on this consonant
        if matches!(last_consonant, 'ক'..='হ' | 'ড়'..='ঢ়') && last_consonant != 'র' {
            let reph = format!("র্{}", last_consonant);
            if !results.contains(&reph) {
                results.push(reph);
            }
        }
    }

    // Prioritize R-phola and Ya-phola at index 0 & 1 if present
    if is_eligible {
        let rphola = format!("{}্র", last_consonant);
        if let Some(pos) = results.iter().position(|r| r == &rphola) {
            let item = results.remove(pos);
            results.insert(0, item);
        }
        let yaphola = format!("{}্য", last_consonant);
        if let Some(pos) = results.iter().position(|r| r == &yaphola) {
            let item = results.remove(pos);
            let idx = if !results.is_empty() { 1 } else { 0 };
            results.insert(idx, item);
        }
    }

    results
}

/// Generates high-frequency agglutinative inflectional suffixes for a base word.
pub fn generate_inflectional_suffixes(root: &str) -> Vec<String> {
    if root.is_empty() || root.chars().count() < 2 {
        return Vec::new();
    }

    let last_ch = match root.chars().last() {
        Some(c) => c,
        None => return Vec::new(),
    };

    if matches!(last_ch, '্' | 'ং' | 'ঃ' | 'ঁ' | 'ৎ' | '।' | ',' | '?' | '!') {
        return Vec::new();
    }

    let is_vowel = is_bengali_vowel(last_ch);
    let mut inflected = Vec::with_capacity(8);

    if is_vowel {
        match last_ch {
            'া' | 'আ' => {
                inflected.push(format!("{}র", root));
                inflected.push(format!("{}য়", root));
                inflected.push(format!("{}টি", root));
                inflected.push(format!("{}গুলো", root));
                inflected.push(format!("{}কে", root));
                inflected.push(format!("{}তে", root));
                inflected.push(format!("{}টা", root));
            }
            'ি' | 'ই' | 'ী' | 'ঈ' => {
                if matches!(last_ch, 'ই' | 'ঈ') {
                    inflected.push(format!("{}য়ের", root));
                    inflected.push(format!("{}য়ে", root));
                } else {
                    inflected.push(format!("{}র", root));
                    inflected.push(format!("{}তে", root));
                }
                inflected.push(format!("{}টি", root));
                inflected.push(format!("{}গুলো", root));
                inflected.push(format!("{}কে", root));
                inflected.push(format!("{}টা", root));
            }
            'ে' | 'এ' | 'ো' | 'ও' => {
                inflected.push(format!("{}র", root));
                inflected.push(format!("{}তে", root));
                inflected.push(format!("{}টি", root));
                inflected.push(format!("{}গুলো", root));
                inflected.push(format!("{}কে", root));
                inflected.push(format!("{}টা", root));
            }
            _ => {
                inflected.push(format!("{}র", root));
                inflected.push(format!("{}তে", root));
                inflected.push(format!("{}টি", root));
                inflected.push(format!("{}গুলো", root));
                inflected.push(format!("{}কে", root));
            }
        }
    } else {
        inflected.push(format!("{}ের", root));
        inflected.push(format!("{}ে", root));
        inflected.push(format!("{}কে", root));
        inflected.push(format!("{}গুলো", root));
        inflected.push(format!("{}টি", root));
        inflected.push(format!("{}টা", root));
        inflected.push(format!("{}দের", root));
    }

    let synthesizer = crate::morpheme::RupmulGraphSynthesizer::new();
    for form in synthesizer.synthesize_agglutinations(root) {
        if !inflected.contains(&form) {
            inflected.push(form);
        }
    }

    inflected
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kar_promotion_and_vowel_demotion() {
        assert_eq!(promote_kar_if_needed("া", true), "আ");
        assert_eq!(promote_kar_if_needed("া", false), "া");
        assert_eq!(demote_vowel_to_kar_if_preceded_by_consonant("ঋ", true), "ৃ");
        assert_eq!(demote_vowel_to_kar_if_preceded_by_consonant("ই", true), "ই");
    }

    #[test]
    fn test_conjunct_suggestions_and_inflections() {
        let ra = get_conjunct_suggestions('র');
        assert!(ra.contains(&"র্ম".to_string()));
        let ka = get_conjunct_suggestions('ক');
        assert_eq!(ka.first().map(String::as_str), Some("ক্র"));
        assert!(ka.contains(&"ক্ষ".to_string()));

        let inf = generate_inflectional_suffixes("মানুষ");
        assert!(inf.contains(&"মানুষের".to_string()));
        assert!(inf.contains(&"মানুষগুলো".to_string()));
    }
}
