//! Phonetic text normalization, Chandra Bindu ordering, and punctuation splitting utilities.

use crate::chars::BengaliCharExt;

/// Normalize caret position in Latin phonetic input (e.g. "ch^ad" -> "cha^d", "k^ada" -> "ka^da")
pub fn normalize_chandra_latin(input: &str) -> String {
    if !input.contains('^') {
        return input.to_string();
    }
    let chars: Vec<char> = input.chars().collect();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '^' && i + 1 < chars.len() {
            let next = chars[i + 1];
            if is_latin_vowel(next) {
                let mut v_end = i + 1;
                while v_end < chars.len() && is_latin_vowel(chars[v_end]) {
                    v_end += 1;
                }
                for v in &chars[i + 1..v_end] {
                    out.push(*v);
                }
                out.push('^');
                i = v_end;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

#[inline]
fn is_latin_vowel(c: char) -> bool {
    matches!(
        c,
        'a' | 'e' | 'i' | 'o' | 'u' | 'A' | 'E' | 'I' | 'O' | 'U' | 'y' | 'Y' | '`'
    )
}

#[inline(always)]
pub fn fix_chandra_bindu_position(text: &str) -> String {
    let mut res = text.to_string();
    if res.contains('\u{09BC}') {
        res = res.replace("\u{09AF}\u{09BC}", "য়");
        res = res.replace("\u{09A1}\u{09BC}", "ড়");
        res = res.replace("\u{09A2}\u{09BC}", "ঢ়");
    }
    if !res.contains('ঁ') {
        return res;
    }
    res = res.replace("ঁআ", "াঁ");
    res = res.replace("ঁা", "াঁ");
    res = res.replace("ঁএ", "েঁ");
    res = res.replace("ঁে", "েঁ");
    res = res.replace("ঁই", "িঁ");
    res = res.replace("ঁি", "িঁ");
    res = res.replace("ঁউ", "ুঁ");
    res = res.replace("ঁু", "ুঁ");
    res = res.replace("ঁও", "োঁ");
    res = res.replace("ঁো", "োঁ");
    res = res.replace("ঁঈ", "ীঁ");
    res = res.replace("ঁী", "ীঁ");
    res = res.replace("ঁঊ", "ূঁ");
    res = res.replace("ঁূ", "ূঁ");
    res = res.replace("ঁঋ", "ৃঁ");
    res = res.replace("ঁৃ", "ৃঁ");
    res = res.replace("ঁঐ", "ৈঁ");
    res = res.replace("ঁৈ", "ৈঁ");
    res = res.replace("ঁঔ", "ৌঁ");
    res = res.replace("ঁৌ", "ৌঁ");
    res
}

/// Returns true if `s` is a single Bengali vowel, consonant, or consonant+kar CV syllable.
pub fn is_atomic_cv_syllable(s: &str) -> bool {
    let chars: Vec<char> = s.chars().collect();
    if chars.is_empty() {
        return false;
    }
    if chars.len() == 1 {
        return chars[0].is_vowel() || chars[0].is_consonant();
    }
    if chars.len() == 2 {
        return chars[0].is_consonant() && chars[1].is_kar();
    }
    false
}

#[inline(always)]
pub fn split_word_punct(input: &str) -> (&str, &str, &str) {
    if input.is_empty() {
        return ("", "", "");
    }

    // Preserve Avro escape sequences like ".`", ":`", ",`", etc.
    if input.ends_with('`') && input.len() == 2 && is_punct_byte(input.as_bytes()[0]) {
        return (input, "", "");
    }

    let bytes = input.as_bytes();
    let mut start = 0;
    let mut end = input.len();

    while start < bytes.len() && is_punct_byte(bytes[start]) {
        start += 1;
    }
    while end > start && is_punct_byte(bytes[end - 1]) {
        end -= 1;
    }

    (&input[..start], &input[start..end], &input[end..])
}

#[inline]
fn is_punct_byte(b: u8) -> bool {
    b.is_ascii_punctuation() && b != b'`'
}

#[inline]
fn is_ascii_consonant(b: u8) -> bool {
    b.is_ascii_alphabetic() && !matches!(b.to_ascii_lowercase(), b'a' | b'e' | b'i' | b'o' | b'u')
}

#[inline]
fn is_single_aspirate_digraph(prev: u8, curr: u8) -> bool {
    curr.eq_ignore_ascii_case(&b'h')
        && matches!(
            prev.to_ascii_lowercase(),
            b'c' | b'k' | b'g' | b'j' | b't' | b'd' | b'p' | b'b' | b's'
        )
}

/// Generates up to 2 unmerged consonant-cluster variants (e.g. `sintaul` -> `sin`taul` -> `সিনতাউল`)
/// for OOV words so users can pick the unmerged form in one tap/keystroke without typing a separator.
pub fn collect_split_conjunct_candidates<F>(
    input: &str,
    base_norm: &str,
    convert_nfc: F,
) -> Vec<String>
where
    F: Fn(&str) -> String,
{
    if !input.is_ascii()
        || input.len() < 4
        || input.contains('`')
        || !base_norm.contains('\u{09CD}')
    {
        return Vec::new();
    }
    let bytes = input.as_bytes();
    let base_viramas = base_norm.matches('\u{09CD}').count();
    let mut out = Vec::with_capacity(2);
    let mut buf = String::with_capacity(input.len() + 1);

    for i in 1..bytes.len() {
        if !is_ascii_consonant(bytes[i - 1]) || !is_ascii_consonant(bytes[i]) {
            continue;
        }
        if is_single_aspirate_digraph(bytes[i - 1], bytes[i]) {
            continue;
        }
        buf.clear();
        buf.push_str(&input[..i]);
        buf.push('`');
        buf.push_str(&input[i..]);
        let converted = convert_nfc(&buf);
        if !converted.is_empty()
            && converted != base_norm
            && converted.matches('\u{09CD}').count() < base_viramas
            && !out.contains(&converted)
        {
            out.push(converted);
            if out.len() >= 2 {
                break;
            }
        }
    }
    out
}

/// Collapses repeated characters (3+ identical consecutive characters, ASCII case-insensitive)
/// in expressive chat typing. E.g. `"haaa"` -> `"ha"`, `"oneeeek"` -> `"onek"`, `"plzzz"` -> `"plz"`.
pub fn collapse_elongation(input: &str) -> Option<String> {
    let chars: Vec<char> = input.chars().collect();
    if chars.len() < 3 {
        return None;
    }

    let mut has_elongation = false;
    let mut collapsed = String::with_capacity(input.len());
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        let mut count = 1;
        while i + count < chars.len() && chars[i + count].eq_ignore_ascii_case(&ch) {
            count += 1;
        }

        if count >= 3 {
            has_elongation = true;
            collapsed.push(ch);
        } else {
            for c in &chars[i..i + count] {
                collapsed.push(*c);
            }
        }
        i += count;
    }

    if has_elongation {
        Some(collapsed)
    } else {
        None
    }
}

/// Detects social media mentions (`@user`) and hashtags (`#tag`) to preserve verbatim handles
/// while still providing phonetic transliterations as secondary candidates.
pub fn resolve_social_mention_or_hashtag<F>(
    input: &str,
    transliterate: F,
) -> Option<(String, Vec<String>)>
where
    F: Fn(&str) -> (String, Vec<String>),
{
    if !input.starts_with('@') && !input.starts_with('#') {
        return None;
    }
    let prefix = &input[..1];
    let remainder = &input[1..];
    if remainder.is_empty() {
        return Some((input.to_string(), vec![input.to_string()]));
    }
    let (b_primary, b_cands) = transliterate(remainder);
    let mut candidates = Vec::with_capacity(b_cands.len() + 2);
    candidates.push(input.to_string());
    if !b_primary.is_empty() && b_primary != remainder {
        candidates.push(format!("{}{}", prefix, b_primary));
    }
    for c in b_cands {
        if c != remainder {
            let cand = format!("{}{}", prefix, c);
            if !candidates.contains(&cand) {
                candidates.push(cand);
            }
        }
    }
    Some((input.to_string(), candidates))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_collapse_elongation() {
        assert_eq!(collapse_elongation("haaa"), Some("ha".to_string()));
        assert_eq!(collapse_elongation("oneeeek"), Some("onek".to_string()));
        assert_eq!(collapse_elongation("PlZZz"), Some("PlZ".to_string()));
        assert_eq!(collapse_elongation("hello"), None);
        assert_eq!(collapse_elongation("aa"), None);
    }

    #[test]
    fn test_resolve_social_mention_or_hashtag() {
        assert_eq!(
            resolve_social_mention_or_hashtag("bangla", |_| ("বাংলা".into(), vec![])),
            None
        );
        assert_eq!(
            resolve_social_mention_or_hashtag("@", |_| ("".into(), vec![])),
            Some(("@".into(), vec!["@".into()]))
        );
        assert_eq!(
            resolve_social_mention_or_hashtag("#bangla", |_| (
                "বাংলা".into(),
                vec!["বাংলা".into(), "বাঙলা".into()]
            )),
            Some((
                "#bangla".into(),
                vec!["#bangla".into(), "#বাংলা".into(), "#বাঙলা".into()]
            ))
        );
    }
}
