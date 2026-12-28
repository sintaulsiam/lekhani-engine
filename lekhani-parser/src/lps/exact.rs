//! LPS v1.0 Section 12: Exactness Guarantee and Canonical Exact-Form Generator
//!
//! Generates the canonical exact Latin form for any arbitrary Bengali text such that
//! `exact(text)` is deterministic, unique, and round-trips without dictionaries or scoring.

/// Generates the canonical exact LPS Latin form for the given Bengali text.
pub fn exact(text: &str) -> String {
    let mut out = String::with_capacity(text.len() * 2);
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();

    let mut i = 0;
    while i < n {
        let ch = chars[i];
        let next_ch = if i + 1 < n { Some(chars[i + 1]) } else { None };

        // 1. ZWJ / ZWNJ
        if ch == '\u{200D}' {
            out.push_str(r"\w");
            i += 1;
            continue;
        }
        if ch == '\u{200C}' {
            out.push_str(r"\z");
            i += 1;
            continue;
        }

        // 2. Marks and Modifiers
        if ch == 'ঁ' {
            out.push('^');
            // If chandrabindu sits directly on a bare consonant before another consonant or vowel
            // (e.g. সঁপ, চঁওকি, পঁইছন), emit '-' so stage2 flushes ঁ immediately instead of merging/deferring.
            let prev_is_cons = i > 0 && is_consonant(chars[i - 1]);
            if prev_is_cons
                && next_ch.is_some_and(|nxt| is_consonant(nxt) || is_independent_vowel(nxt))
            {
                out.push('-');
            }
            i += 1;
            continue;
        }
        if ch == 'ং' {
            out.push_str("ng''");
            i += 1;
            continue;
        }
        if ch == 'ঃ' {
            out.push_str("h'");
            if next_ch.is_some_and(is_independent_vowel) {
                out.push('-');
            }
            i += 1;
            continue;
        }
        if ch == 'ৎ' {
            out.push_str("t''");
            if next_ch.is_some_and(|nxt| nxt == 'র' || nxt == 'ঋ') {
                out.push('-');
            }
            i += 1;
            continue;
        }

        // 3. Vowel Signs (Kars)
        let kar_latin = match ch {
            'া' => Some("a"),
            'ি' => Some("i"),
            'ী' => Some("ii"),
            'ু' => Some("u"),
            'ূ' => Some("uu"),
            'ৃ' => Some("ri'"),
            'ে' => Some("e"),
            'ৈ' => Some("oi'"),
            'ো' => Some("oo"),
            'ৌ' => Some("ou'"),
            _ => None,
        };
        if let Some(kl) = kar_latin {
            out.push_str(kl);
            if next_ch.is_some_and(is_independent_vowel) {
                out.push('-');
            }
            i += 1;
            continue;
        }

        // 4. Independent Vowels
        let ind_vowel_latin = match ch {
            'অ' => Some("o'"),
            'আ' => Some("a"),
            'ই' => Some("i"),
            'ঈ' => Some("ii"),
            'উ' => Some("u"),
            'ঊ' => Some("uu"),
            'ঋ' => Some("ri'"),
            'এ' => Some("e"),
            'ঐ' => Some("oi'"),
            'ও' => Some("oo"),
            'ঔ' => Some("ou'"),
            _ => None,
        };
        if let Some(iv) = ind_vowel_latin {
            out.push_str(iv);
            // Prevent adjacent independent vowels from merging into digraphs (e.g. আ+এ -> a-e, not ae/অ্যা)
            if next_ch.is_some_and(is_independent_vowel) {
                out.push('-');
            }
            i += 1;
            continue;
        }

        // 5. Consonants (handle NFC decomposed nukta pairs: ড+়, ঢ+়, য+়)
        if next_ch == Some('\u{09BC}') {
            let nukta_latin = match ch {
                'ড' => Some("r'"),
                'ঢ' => Some("rh"),
                'য' => Some("y'"),
                _ => None,
            };
            if let Some(nl) = nukta_latin {
                out.push_str(nl);
                let after = chars.get(i + 2).copied();
                if let Some(nxt) = after {
                    if nxt == '্' {
                        out.push('+');
                        i += 3;
                        continue;
                    } else if is_consonant(nxt) || is_independent_vowel(nxt) {
                        out.push('-');
                    }
                }
                i += 2;
                continue;
            }
        }

        let consonant_latin = match ch {
            'ক' => Some("k"),
            'খ' => Some("kh"),
            'গ' => Some("g"),
            'ঘ' => Some("gh"),
            'ঙ' => Some("ng'"),
            'চ' => Some("ch"),
            'ছ' => Some("chh"),
            'জ' => Some("j"),
            'ঝ' => Some("jh"),
            'ঞ' => Some("ny"),
            'ট' => Some("t'"),
            'ঠ' => Some("th'"),
            'ড' => Some("d'"),
            'ঢ' => Some("dh'"),
            'ণ' => Some("n'"),
            'ত' => Some("t"),
            'থ' => Some("th"),
            'দ' => Some("d"),
            'ধ' => Some("dh"),
            'ন' => Some("n"),
            'প' => Some("p"),
            'ফ' => Some("ph"),
            'ব' => Some("b"),
            'ভ' => Some("bh"),
            'ম' => Some("m"),
            'য' => Some("j'"),
            'র' => Some("r"),
            'ল' => Some("l"),
            'শ' => Some("sh"),
            'ষ' => Some("s'"),
            'স' => Some("s"),
            'হ' => Some("h"),
            'ড়' => Some("r'"),
            'ঢ়' => Some("rh"),
            'য়' => Some("y'"),
            _ => None,
        };

        if let Some(cl) = consonant_latin {
            out.push_str(cl);

            // Lookahead after consonant:
            // - Hasanta: '+'
            // - Followed directly by another consonant or independent vowel without kar: '-'
            if let Some(next) = next_ch {
                if next == '্' {
                    out.push('+');
                    i += 2; // consume consonant and hasanta
                    continue;
                } else if next == 'ঃ' || is_consonant(next) || is_independent_vowel(next) {
                    // Split before visarga (ঃ -> h') so t + ঃ emits t-h', not th' (ঠ)
                    out.push('-');
                }
            } else {
                // Word-final bare consonant without sign: needs '-' to prevent inherent 'o' or cluster
                // but by spec section 12.1: "A consonant with no sign that is followed by another consonant
                // or an independent vowel is always written with - or +."
            }
            i += 1;
            continue;
        }

        // 6. Hasanta standalone at word end
        if ch == '্' {
            out.push('+');
            i += 1;
            continue;
        }

        // 7. ASCII / Latin / Punctuation
        if ch.is_ascii() {
            out.push(ch);
            i += 1;
            continue;
        }

        // 8. Anything else: \u{hex}
        out.push_str(&format!(r"\u{{{:04X}}}", ch as u32));
        i += 1;
    }

    out
}

fn is_consonant(ch: char) -> bool {
    matches!(ch, 'ক'..='হ' | 'ড়' | 'ঢ়' | 'য়' | 'ৎ')
}

fn is_independent_vowel(ch: char) -> bool {
    matches!(ch, 'অ'..='ঔ')
}

#[cfg(test)]
mod tests {
    use super::exact;

    #[test]
    fn exact_handles_nfc_decomposed_nukta_pairs() {
        // Unicode NFC forms: ড+়, ঢ+়, য+়
        assert_eq!(exact("\u{09A1}\u{09BC}"), "r'");
        assert_eq!(exact("\u{09A2}\u{09BC}"), "rh");
        assert_eq!(exact("\u{09AF}\u{09BC}"), "y'");
        // Inside words without falling back to \u{09BC}
        assert_eq!(exact("বা\u{09A1}\u{09BC}ি"), "bar'i");
        assert_eq!(exact("দৃ\u{09A2}\u{09BC}"), "dri'rh");
        assert_eq!(exact("মা\u{09AF}\u{09BC}া"), "may'a");
        // Precomposed compatibility forms match identically
        assert_eq!(exact("\u{09DC}"), "r'");
        assert_eq!(exact("\u{09DD}"), "rh");
        assert_eq!(exact("\u{09DF}"), "y'");
    }

    #[test]
    fn exact_splits_adjacent_independent_vowels() {
        assert_eq!(exact("আএ"), "a-e");
        assert_eq!(exact("অই"), "o'-i");
        assert_eq!(exact("অউ"), "o'-u");
        assert_eq!(exact("আই"), "a-i");
    }

    #[test]
    fn lps_zwj_hal_y_and_single_hyphen() {
        let engine = super::super::LpsEngine::new();
        let (cands, _) = engine.parse("r\\w+yaab");
        assert_eq!(cands[0].text, "র\u{200D}্যাব");
        let (dash, _) = engine.parse("-");
        assert_eq!(dash[0].text, "-");
    }

    #[test]
    fn exact_round_trips_rii_and_split_ri() {
        let engine = super::super::LpsEngine::new();
        let ex = exact("পরীক্ষা");
        assert_eq!(ex, "p-riik+s'a");
        let (cands, _) = engine.parse(&ex);
        assert_eq!(cands[0].text, "পরীক্ষা");
        let (cands2, _) = engine.parse("p-ri");
        assert_eq!(cands2[0].text, "পরি");
    }

    #[test]
    fn lps_kkh_maps_to_ksha() {
        let engine = super::super::LpsEngine::new();
        let (cands, _) = engine.parse("odhyokkho");
        assert_eq!(cands[0].text, "অধ্যক্ষ");
        let (cands2, _) = engine.parse("shikkha");
        assert_eq!(cands2[0].text, "শিক্ষা");
        let (cands3, _) = engine.parse("lokkho");
        assert_eq!(cands3[0].text, "লক্ষ");
    }
}
