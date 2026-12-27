//! Zero-Allocation High-Speed Phonetic Parsing Engine

use super::compiler::CompiledLayout;
use super::rule::{ConditionScope, MatchType};
use super::tables::*;
use std::borrow::Cow;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct LekhaniParser {
    pub layout: Arc<CompiledLayout>,
}

impl LekhaniParser {
    pub fn new(layout: Arc<CompiledLayout>) -> Self {
        Self { layout }
    }

    /// Convert input string into Unicode Bengali, writing directly into `output`.
    /// Zero heap allocations on the hot path.
    #[inline]
    pub fn convert_into(&self, input: &str, output: &mut String) {
        crate::pipeline::TransliterationPipeline::new(self).process(input, output);
    }

    /// Convert input string using pure raw grammar rules without extra diacritic reordering.
    /// Exactly matches the raw Avro grammar specification.
    #[inline]
    pub fn convert_raw_into(&self, input: &str, output: &mut String) {
        crate::pipeline::TransliterationPipeline::new(self).process_raw(input, output);
    }

    /// Low-level grammar transliteration choosing fast-path ASCII or mixed parser.
    #[inline]
    pub(crate) fn transliterate_grammar(&self, input: &str, output: &mut String) -> bool {
        if input.is_ascii() {
            self.convert_ascii_into(input, output)
        } else {
            self.convert_mixed_into(input, output)
        }
    }

    /// Convert input string into Unicode Bengali, returning a newly allocated String.
    pub fn convert(&self, input: &str) -> String {
        let mut out = String::with_capacity(input.len() * 3);
        self.convert_into(input, &mut out);
        out
    }

    /// Convert input string using raw rules, returning a newly allocated String.
    pub fn convert_raw(&self, input: &str) -> String {
        let mut out = String::with_capacity(input.len() * 3);
        self.convert_raw_into(input, &mut out);
        out
    }

    /// Fast path for pure ASCII input. Returns whether any combining marks were emitted.
    fn convert_ascii_into(&self, input: &str, output: &mut String) -> bool {
        let in_bytes = input.as_bytes();
        let len = in_bytes.len();

        // Stack-allocated case-normalized buffer for up to 128 bytes only if normalization needed
        let mut stack_buf = [0u8; 128];
        let heap_buf: Vec<u8>;
        let fixed: &[u8] = if in_bytes.iter().any(|&b| needs_avro_norm(b)) {
            if len <= 128 {
                for i in 0..len {
                    stack_buf[i] = normalize_avro_byte(in_bytes[i]);
                }
                &stack_buf[..len]
            } else {
                heap_buf = in_bytes.iter().map(|&b| normalize_avro_byte(b)).collect();
                &heap_buf
            }
        } else {
            in_bytes
        };

        let mut has_combining = false;
        let mut cur = 0;
        while cur < len {
            if let Some((pat_idx, match_len)) = self.layout.trie.longest_match(fixed, cur) {
                let pat = &self.layout.patterns[pat_idx as usize];
                if pat.may_have_combining {
                    has_combining = true;
                }
                let start = cur as isize;
                let end = (cur + match_len) as isize;
                let mut matched_rule = false;

                for rule in &pat.rules {
                    let mut conditions_met = true;

                    for cond in &rule.conditions {
                        let is_neg = cond.is_negative;
                        let chk = match cond.match_type {
                            MatchType::Prefix => start - 1,
                            MatchType::Suffix => end,
                        };

                        let cond_result = match cond.scope {
                            ConditionScope::Punctuation => {
                                if (cond.match_type == MatchType::Prefix && chk < 0)
                                    || (cond.match_type == MatchType::Suffix && chk >= len as isize)
                                {
                                    true
                                } else if chk >= 0 && (chk as usize) < len {
                                    is_punctuation_byte(fixed[chk as usize])
                                } else {
                                    false
                                }
                            }
                            ConditionScope::Vowel => {
                                if chk >= 0 && (chk as usize) < len {
                                    is_vowel_byte(fixed[chk as usize])
                                } else {
                                    false
                                }
                            }
                            ConditionScope::Consonant => {
                                if chk >= 0 && (chk as usize) < len {
                                    is_consonant_byte(fixed[chk as usize])
                                } else {
                                    false
                                }
                            }
                            ConditionScope::Number => {
                                if chk >= 0 && (chk as usize) < len {
                                    is_number_byte(fixed[chk as usize])
                                } else {
                                    false
                                }
                            }
                            ConditionScope::Exact => {
                                let needle = cond.exact_value.as_bytes();
                                let n_len = needle.len() as isize;
                                let (s, e) = match cond.match_type {
                                    MatchType::Prefix => (start - n_len, start),
                                    MatchType::Suffix => (end, end + n_len),
                                };

                                if s >= 0 && e <= len as isize {
                                    &fixed[s as usize..e as usize] == needle
                                } else {
                                    false
                                }
                            }
                        };

                        if cond_result == is_neg {
                            conditions_met = false;
                            break;
                        }
                    }

                    if conditions_met {
                        output.push_str(&rule.replace);
                        cur += match_len;
                        matched_rule = true;
                        break;
                    }
                }

                if !matched_rule {
                    output.push_str(&pat.default_replace);
                    cur += match_len;
                }
            } else {
                output.push(fixed[cur] as char);
                cur += 1;
            }
        }
        has_combining
    }

    /// Mixed ASCII / non-ASCII path: segments ASCII chunks and passes Unicode directly
    fn convert_mixed_into(&self, input: &str, output: &mut String) -> bool {
        let mut has_combining = false;
        let mut ascii_start: Option<usize> = None;

        for (byte_idx, ch) in input.char_indices() {
            if ch.is_ascii() {
                if ascii_start.is_none() {
                    ascii_start = Some(byte_idx);
                }
            } else {
                if let Some(start) = ascii_start.take() {
                    if self.convert_ascii_into(&input[start..byte_idx], output) {
                        has_combining = true;
                    }
                }
                output.push(ch);
            }
        }

        if let Some(start) = ascii_start {
            if self.convert_ascii_into(&input[start..], output) {
                has_combining = true;
            }
        }
        has_combining
    }
}

/// Normalizes Latin caret (^) placement: e.g. "c^ad" -> "ca^d"
pub(crate) fn normalize_chandra_latin(text: &str) -> Cow<'_, str> {
    let bytes = text.as_bytes();
    if !bytes.contains(&b'^') {
        return Cow::Borrowed(text);
    }

    let len = bytes.len();
    let mut out: Option<String> = None;
    let mut last_copied = 0;
    let mut i = 0;

    while i < len {
        if bytes[i] == b'^' && i + 1 < len && is_latin_vowel_byte(bytes[i + 1]) {
            let mut v_end = i + 2;
            while v_end < len && is_latin_vowel_byte(bytes[v_end]) {
                v_end += 1;
            }
            let buf = out.get_or_insert_with(|| String::with_capacity(len));
            buf.push_str(&text[last_copied..i]);
            buf.push_str(&text[i + 1..v_end]);
            buf.push('^');
            last_copied = v_end;
            i = v_end;
            continue;
        }
        i += 1;
    }

    match out {
        Some(mut buf) => {
            buf.push_str(&text[last_copied..]);
            Cow::Owned(buf)
        }
        None => Cow::Borrowed(text),
    }
}

#[inline(always)]
fn is_latin_vowel_byte(b: u8) -> bool {
    matches!(
        b,
        b'a' | b'e' | b'i' | b'o' | b'u' | b'A' | b'E' | b'I' | b'O' | b'U' | b'y' | b'Y' | b'`'
    )
}

/// Canonicalize Bengali Unicode combining sequences to true Unicode NFC:
/// - Composition-excluded nukta characters `ড়` (U+09DC), `ঢ়` (U+09DD), `য়` (U+09DF)
///   are decomposed to their base + nukta forms (`ড+়`, `ঢ+়`, `য+়`).
/// - Chandrabindu (`ঁ`) is reordered after dependent vowel signs (`ঁা` → `াঁ`).
pub(crate) fn canonicalize_combining_marks(text: &mut String) {
    let needs_work = text.contains('\u{09DC}')
        || text.contains('\u{09DD}')
        || text.contains('\u{09DF}')
        || text.contains('\u{0981}');
    if !needs_work {
        return;
    }

    let mut iter = text.char_indices().peekable();
    let mut out: Option<String> = None;
    let mut last_copied = 0;

    while let Some((idx, ch)) = iter.next() {
        match ch {
            '\u{09DC}' | '\u{09DD}' | '\u{09DF}' => {
                let base = match ch {
                    '\u{09DC}' => '\u{09A1}',
                    '\u{09DD}' => '\u{09A2}',
                    _ => '\u{09AF}',
                };
                let end = idx + ch.len_utf8();
                let buf = out.get_or_insert_with(|| String::with_capacity(text.len() + 6));
                buf.push_str(&text[last_copied..idx]);
                buf.push(base);
                buf.push('\u{09BC}');
                last_copied = end;
            }
            '\u{0981}' => {
                if let Some(&(next_idx, next_ch)) = iter.peek() {
                    if matches!(next_ch, 'া' | 'ে' | 'ি' | 'ু' | 'ো' | 'ৈ' | 'ৌ' | 'ৃ')
                    {
                        let end = next_idx + next_ch.len_utf8();
                        iter.next();
                        let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
                        buf.push_str(&text[last_copied..idx]);
                        buf.push(next_ch);
                        buf.push('\u{0981}');
                        last_copied = end;
                    }
                }
            }
            _ => {}
        }
    }

    if let Some(mut buf) = out {
        buf.push_str(&text[last_copied..]);
        *text = buf;
    }
}
