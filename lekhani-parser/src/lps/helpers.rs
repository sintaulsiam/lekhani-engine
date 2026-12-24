//! Shared pure-Rust helpers for the Lekhani Phonetic Standard (LPS).
//!
//! Used by Android, Linux, and Windows frontends so Shift shortcuts, orthographic
//! alternate groups, chip script-class alignment, and licit-cluster conjunct
//! promotion stay identical across all platforms.

use std::borrow::Cow;

use super::stage2::is_licit_cluster;

/// Expands LPS Shift shortcuts (`T`, `D`, `N`, `S`, `R`, `J`, `Y`, `I`, `U`)
/// into their canonical explicit Latin forms (`t'`, `d'`, `n'`, `s'`, `r'`, `j'`, `y'`, `ii`, `uu`).
///
/// Leaves all-uppercase/digit tokens (acronyms like `NASA`, `BTRC`, `HTTP2`) untouched.
pub fn expand_lps_shift_shortcuts(input: &str) -> Cow<'_, str> {
    let has_shortcut = input.bytes().any(|b| {
        matches!(
            b,
            b'T' | b'D' | b'N' | b'S' | b'R' | b'J' | b'Y' | b'I' | b'U'
        )
    });
    if !has_shortcut
        || (input.len() >= 2
            && input
                .bytes()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit()))
    {
        return Cow::Borrowed(input);
    }

    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len() + 4);
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        let next = bytes.get(i + 1).copied();
        match b {
            b'T' if matches!(next, Some(b'h' | b'H')) => {
                out.push_str("th'");
                i += 2;
            }
            b'D' if matches!(next, Some(b'h' | b'H')) => {
                out.push_str("dh'");
                i += 2;
            }
            b'T' => {
                out.push_str("t'");
                i += 1;
            }
            b'D' => {
                out.push_str("d'");
                i += 1;
            }
            b'N' => {
                out.push_str("n'");
                i += 1;
            }
            b'S' => {
                out.push_str("s'");
                i += 1;
            }
            b'R' => {
                out.push_str("r'");
                i += 1;
            }
            b'J' => {
                out.push_str("j'");
                i += 1;
            }
            b'Y' => {
                out.push_str("y'");
                i += 1;
            }
            b'I' => {
                out.push_str("ii");
                i += 1;
            }
            b'U' => {
                out.push_str("uu");
                i += 1;
            }
            _ => {
                if b.is_ascii() {
                    out.push(b as char);
                    i += 1;
                } else {
                    let rest = &input[i..];
                    if let Some(ch) = rest.chars().next() {
                        out.push(ch);
                        i += ch.len_utf8();
                    } else {
                        break;
                    }
                }
            }
        }
    }
    Cow::Owned(out)
}

/// Returns the symmetric Bengali orthographic alternates for a single character.
pub fn lps_ortho_alts(ch: char) -> &'static [char] {
    match ch {
        'ি' => &['ী'],
        'ী' => &['ি'],
        'ু' => &['ূ'],
        'ূ' => &['ু'],
        'ন' => &['ণ'],
        'ণ' => &['ন'],
        'ত' => &['ট', 'ৎ'],
        'ট' => &['ত'],
        'ৎ' => &['ত'],
        'থ' => &['ঠ'],
        'ঠ' => &['থ'],
        'দ' => &['ড'],
        'ড' => &['দ'],
        'ধ' => &['ঢ'],
        'ঢ' => &['ধ'],
        'র' => &['ড়'],
        'ড়' => &['র'],
        'শ' => &['ষ', 'স'],
        'ষ' => &['শ', 'স'],
        'স' => &['শ', 'ষ'],
        'জ' => &['য'],
        'য' => &['জ'],
        'ং' => &['ঙ'],
        'ঙ' => &['ং'],
        _ => &[],
    }
}

/// Verifies that a Stage-2 letter chip aligns with the character actually sitting at
/// `base_chars[char_index]`. Prevents consonant chips (e.g. `দ`/`ড` from `কাণ্ড`) from
/// attaching to vowel signs/marks (e.g. `ো` in equal-length `কাঁদো`).
pub fn is_lps_chip_class_aligned(base_ch: char, chip_active: &str, siblings: &[String]) -> bool {
    let mut active_buf = [0u8; 4];
    let active_str = base_ch.encode_utf8(&mut active_buf);
    if siblings.iter().any(|s| s == active_str) {
        return true;
    }
    ('\u{0995}'..='\u{09B9}').contains(&base_ch)
        && chip_active
            .chars()
            .next()
            .is_some_and(|ac| ('\u{0995}'..='\u{09B9}').contains(&ac))
}

/// When replacing `base_chars[idx]` with `replacement` immediately after another bare
/// consonant that forms a licit Bengali cluster (e.g. `কাণদ` + `ড` -> `কাণ্ড`,
/// `কষত` + `ট` -> `কষ্ট`), returns the joined conjunct string (`prefix + '্' + replacement + suffix`).
/// Returns `None` if `idx == 0` or the pair is not a licit cluster.
pub fn build_licit_conjunct_variant(
    base_chars: &[char],
    idx: usize,
    replacement: &str,
) -> Option<String> {
    if idx == 0 || idx >= base_chars.len() || replacement.is_empty() {
        return None;
    }
    let mut prev_buf = [0u8; 4];
    let prev_str = base_chars[idx - 1].encode_utf8(&mut prev_buf);
    let mut next_buf = [0u8; 4];
    let first_rep = replacement.chars().next()?;
    let next_str = first_rep.encode_utf8(&mut next_buf);
    if !is_licit_cluster(prev_str, next_str) {
        return None;
    }
    let mut conj = String::with_capacity(base_chars.len() * 3 + replacement.len() + 3);
    for (i, &ch) in base_chars.iter().enumerate() {
        if i == idx {
            conj.push('্');
            conj.push_str(replacement);
        } else {
            conj.push(ch);
        }
    }
    Some(conj)
}

/// Returns `true` if `input` contains any explicit LPS disambiguation operator
/// (`-`, `` ` ``, `'`, `+`, `^`, `\`).
#[inline]
pub fn has_lps_explicit_operator(input: &str) -> bool {
    input
        .bytes()
        .any(|b| matches!(b, b'-' | b'`' | b'\'' | b'+' | b'^' | b'\\'))
}

/// Returns `true` when the raw Latin buffer should be hidden from candidate lists because
/// it contains synthetic `exact()` operators introduced by a chip/Alt edit or backspace
/// rather than typed directly by the user.
#[inline]
pub fn should_hide_synthetic_exact(from_chip: bool, input: &str) -> bool {
    from_chip && has_lps_explicit_operator(input)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_expand_lps_shift_shortcuts() {
        assert_eq!(expand_lps_shift_shortcuts("brishTi").as_ref(), "brisht'i");
        assert_eq!(expand_lps_shift_shortcuts("kaNdo").as_ref(), "kan'do");
        assert_eq!(expand_lps_shift_shortcuts("aTh").as_ref(), "ath'");
        assert_eq!(expand_lps_shift_shortcuts("Thik").as_ref(), "th'ik");
        assert_eq!(expand_lps_shift_shortcuts("Dhaka").as_ref(), "dh'aka");
        assert_eq!(expand_lps_shift_shortcuts("NASA").as_ref(), "NASA");
        assert_eq!(expand_lps_shift_shortcuts("HTTP2").as_ref(), "HTTP2");
        assert!(matches!(
            expand_lps_shift_shortcuts("plain"),
            Cow::Borrowed("plain")
        ));
    }

    #[test]
    fn test_lps_ortho_alts_symmetry() {
        assert!(lps_ortho_alts('ন').contains(&'ণ'));
        assert!(lps_ortho_alts('ণ').contains(&'ন'));
        assert!(lps_ortho_alts('দ').contains(&'ড'));
        assert!(lps_ortho_alts('ড').contains(&'দ'));
        assert!(lps_ortho_alts('শ').contains(&'ষ'));
        assert!(lps_ortho_alts('ং').contains(&'ঙ'));
        assert!(lps_ortho_alts('ক').is_empty());
    }

    #[test]
    fn test_is_lps_chip_class_aligned() {
        let cons_sibs = vec!["ড".to_string(), "দ".to_string()];
        assert!(is_lps_chip_class_aligned('দ', "ড", &cons_sibs));
        assert!(is_lps_chip_class_aligned('ক', "ড", &cons_sibs));
        assert!(!is_lps_chip_class_aligned('ো', "ড", &cons_sibs));
        assert!(!is_lps_chip_class_aligned('া', "ত", &["ট".to_string()]));
    }

    #[test]
    fn test_build_licit_conjunct_variant() {
        let kand: Vec<char> = "কাণদ".chars().collect();
        assert_eq!(
            build_licit_conjunct_variant(&kand, 3, "ড").as_deref(),
            Some("কাণ্ড")
        );
        let koshot: Vec<char> = "কষত".chars().collect();
        assert_eq!(
            build_licit_conjunct_variant(&koshot, 2, "ট").as_deref(),
            Some("কষ্ট")
        );
        assert_eq!(build_licit_conjunct_variant(&kand, 0, "ড"), None);
        assert_eq!(build_licit_conjunct_variant(&kand, 3, "া"), None);
    }

    #[test]
    fn test_synthetic_exact_helpers() {
        assert!(has_lps_explicit_operator("kan'd"));
        assert!(has_lps_explicit_operator("kan'+d"));
        assert!(!has_lps_explicit_operator("kand"));
        assert!(should_hide_synthetic_exact(true, "kan'd"));
        assert!(!should_hide_synthetic_exact(false, "kan'd"));
        assert!(!should_hide_synthetic_exact(true, "kand"));
    }

    #[test]
    fn test_unjoined_double_and_colloquial_stem_helpers() {
        assert!(has_unjoined_double_consonant("দিছছি"));
        assert!(has_unjoined_double_consonant("সততো"));
        assert!(has_unjoined_double_consonant("ডাববা"));
        assert!(!has_unjoined_double_consonant("দিচ্ছি"));
        assert!(!has_unjoined_double_consonant("ছারা"));
        assert!(is_colloquial_ch_verb_stem("bol"));
        assert!(is_colloquial_ch_verb_stem("par"));
        assert!(!is_colloquial_ch_verb_stem("gl"));
        assert!(!is_colloquial_ch_verb_stem("glas"));
    }
}

/// Returns `true` if `word` contains an unjoined doubled Bengali consonant pair
/// (such as `ছছ`, `চচ`, `তত`, `টট`, `দদ`, `বব`, etc.) typically emitted as
/// stemmer or beam artifacts when a verified conjunct word exists in the trie.
pub fn has_unjoined_double_consonant(word: &str) -> bool {
    const UNJOINED_DOUBLES: [&str; 29] = [
        "চচ", "ছছ", "ছচ", "চছ", "তত", "টট", "ডড", "দদ", "ধধ", "থথ", "ঠঠ", "ঢঢ", "কক", "খখ", "গগ",
        "ঘঘ", "পপ", "ফফ", "বব", "ভভ", "লল", "মম", "নন", "ণণ", "জজ", "ঝঝ", "সস", "শশ", "ষষ",
    ];
    UNJOINED_DOUBLES.iter().any(|p| word.contains(p))
}

/// Returns `true` if a stripped Latin stem is eligible for Banglish colloquial
/// `s -> ছ` verb expansion (`-si`/`-so`/`-se` -> `-ছি`/`-ছো`/`-ছে`).
/// Excludes short stems and stems ending in `s` (e.g. `glasse` -> `glas` + `se`).
pub fn is_colloquial_ch_verb_stem(stem: &str) -> bool {
    stem.len() >= 3 && !stem.ends_with('s')
}
