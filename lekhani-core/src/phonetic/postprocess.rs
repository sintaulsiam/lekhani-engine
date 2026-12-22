//! Shared phonetic post-processing utilities for Android, Linux, and Windows.
//!
//! Provides:
//! - [`IncrementalPrefixCursor`]: 24-frame "phone-book bookmark" stack for O(1) Backspace
//!   and RAM-only narrowing on extending prefixes.
//! - [`prune_unreduced_duplicate_noise`]: drops raw unreduced twin/duplicate Bengali
//!   spellings (e.g. `বিদদু`, `বিদদুত`) when a cleaner conjunct form exists in the dictionary.

use crate::phonetic::PhoneticDatabase;

type PrefixFrame = (String, usize, bool, Vec<(String, u32)>);

/// Lightweight incremental prefix cursor ("phone-book bookmark") for active composing words.
///
/// When a new prefix extends the previous one (`new.starts_with(prev)`), and the previous
/// trie query returned fewer than `limit` entries (meaning it was exhaustive), we narrow the
/// previous result set directly in RAM instead of re-traversing the trie from root.
/// On Backspace, we step straight back to the matching saved frame in O(1).
#[derive(Debug, Default, Clone)]
pub struct IncrementalPrefixCursor {
    frames: Vec<PrefixFrame>,
}

impl IncrementalPrefixCursor {
    pub const MAX_FRAMES: usize = 24;

    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.frames.clear();
    }

    pub fn len(&self) -> usize {
        self.frames.len()
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    pub fn lookup_or_query(
        &mut self,
        db: &PhoneticDatabase,
        stem: &str,
        limit: usize,
    ) -> Vec<(String, u32)> {
        // 1. Exact frame hit (e.g. Backspace stepped back onto a previously queried stem).
        if let Some(pos) = self
            .frames
            .iter()
            .rposition(|(k, l, _, _)| k == stem && *l == limit)
        {
            self.frames.truncate(pos + 1);
            return self.frames[pos].3.clone();
        }

        // 2. Incremental narrowing: if previous frame was exhaustive (`!truncated`) and `stem`
        //    extends it, filter its hits directly in RAM without touching the trie root.
        if let Some((prev_stem, prev_limit, truncated, prev_hits)) = self.frames.last() {
            if !*truncated && *prev_limit >= limit && stem.starts_with(prev_stem.as_str()) {
                let narrowed: Vec<(String, u32)> = prev_hits
                    .iter()
                    .filter(|(w, _)| w.starts_with(stem))
                    .take(limit)
                    .cloned()
                    .collect();
                if self.frames.len() >= Self::MAX_FRAMES {
                    self.frames.remove(0);
                }
                self.frames
                    .push((stem.to_string(), limit, false, narrowed.clone()));
                return narrowed;
            }
        }

        // 3. Different word / jump / paste: start a fresh bookmark frame.
        if !self
            .frames
            .last()
            .is_some_and(|(prev, _, _, _)| stem.starts_with(prev.as_str()))
        {
            self.frames.clear();
        }
        let fresh: Vec<(String, u32)> = db
            .trie
            .find_prefix_entries(stem, limit)
            .into_iter()
            .map(|(w, f)| (w.to_string(), f))
            .collect();
        let truncated = fresh.len() >= limit;
        if self.frames.len() >= Self::MAX_FRAMES {
            self.frames.remove(0);
        }
        self.frames
            .push((stem.to_string(), limit, truncated, fresh.clone()));
        fresh
    }
}

/// Drops non-dictionary candidates containing unreduced repeated base consonants
/// (e.g. `বিদদু`, `বিদদুত`, `বিদডু`, `বিদডুত`) whenever at least one clean conjunct
/// dictionary candidate is already present in `candidates`.
pub fn prune_unreduced_duplicate_noise(db: &PhoneticDatabase, candidates: &mut Vec<String>) {
    let has_conjunct_dict = candidates.iter().any(|c| {
        !c.is_ascii()
            && c.contains('্')
            && (db.is_exact_dictionary_word(c) || db.trie.contains_exact(c))
    });
    if !has_conjunct_dict {
        return;
    }
    candidates.retain(|c| {
        if c.is_ascii() || db.is_exact_dictionary_word(c) || db.trie.contains_exact(c) {
            return true;
        }
        let chars: Vec<char> = c.chars().collect();
        let has_unreduced_twin = chars.windows(2).any(|w| {
            let a = w[0];
            let b = w[1];
            ('\u{0995}'..='\u{09B9}').contains(&a)
                && ('\u{0995}'..='\u{09B9}').contains(&b)
                && (a == b || matches!((a, b), ('দ', 'ড') | ('ড', 'দ') | ('ত', 'ট') | ('ট', 'ত')))
        });
        !has_unreduced_twin
    });
}
