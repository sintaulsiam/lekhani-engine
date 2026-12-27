//! Autonomous Unsupervised Dictionary Learner Engine
//!
//! Automatically discovers new vocabulary, proper nouns, and technical jargon
//! from the user's typing stream and indexes them into the active trie.

use bincode::Options;
use hashbrown::{HashMap, HashSet};
use serde::{Deserialize, Serialize};
use std::path::Path;

use super::ranking::{RankFeatures, RankWeights};
use crate::chars;
use crate::trie::PrefixTrie;
use std::borrow::Cow;

#[inline]
fn canonicalize_cow(s: &str) -> Cow<'_, str> {
    if chars::is_canonical(s) {
        Cow::Borrowed(s)
    } else {
        Cow::Owned(chars::canonicalize(s))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutonomousLearner {
    pub observed_counts: HashMap<String, u32>,
    pub learned_words: HashSet<String>,
    #[serde(default)]
    pub custom_user_words: HashSet<String>,
    #[serde(default = "default_threshold")]
    pub auto_learn_threshold: u32,
    #[serde(default)]
    pub user_bigrams: HashMap<String, u32>,
    #[serde(default)]
    pub last_committed_word: Option<String>,
    #[serde(default)]
    pub candidate_memory: HashMap<String, String>,
    #[serde(default)]
    pub candidate_selection_counts: HashMap<String, u32>,
    #[serde(default)]
    pub input_error_map: HashMap<String, String>,
    #[serde(default)]
    pub input_error_counts: HashMap<String, u32>,
    #[serde(default)]
    pub last_decay_timestamp: u64,
    #[serde(default)]
    pub rank_weights: RankWeights,
    #[serde(skip)]
    pub dirty: bool,
}

fn default_threshold() -> u32 {
    3
}

/// Returns true for Bengali dependent vowel signs (kars), virama (hasanta), and combining marks
/// that cannot legally start a standalone word.
fn is_bengali_dependent_sign(c: char) -> bool {
    matches!(
        c,
        '\u{0981}'..='\u{0983}' // chandrabindu, anusvara, visarga
            | '\u{09BC}'        // nukta
            | '\u{09BE}'..='\u{09CC}' // vowel signs (kars)
            | '\u{09CD}'        // virama (hasanta)
            | '\u{09D7}'        // au length mark
    )
}

/// Returns true if a Bengali string contains two consecutive dependent vowel signs (e.g. "ফলিিংস").
fn has_consecutive_bengali_kars(s: &str) -> bool {
    let mut prev_kar = false;
    for c in s.chars() {
        let is_kar = matches!(c, '\u{09BE}'..='\u{09CC}' | '\u{09D7}');
        if is_kar && prev_kar {
            return true;
        }
        prev_kar = is_kar;
    }
    false
}

fn is_sentence_break_char(c: char) -> bool {
    matches!(c, '।' | '॥' | '.' | '?' | '!' | ',' | ';' | ':')
}

fn strip_edge_punctuation(s: &str) -> &str {
    s.trim().trim_matches(|c: char| {
        c.is_ascii_punctuation()
            || matches!(
                c,
                '।' | '॥' | '—' | '–' | '‘' | '’' | '“' | '”' | '…' | ',' | '?' | '!'
            )
    })
}

fn is_valid_learner_token(s: &str) -> bool {
    let clean = s.trim();
    if clean.is_empty() || clean.contains(char::is_whitespace) || clean.contains([',', ';', '।'])
    {
        return false;
    }
    if clean.chars().count() < 2 {
        return false;
    }
    // Reject orphan stems/fragments that begin with a dependent Bengali sign or virama
    if let Some(first) = clean.chars().next() {
        if is_bengali_dependent_sign(first) {
            return false;
        }
    }
    // Reject UI keycap glyphs leaking into learner (e.g. "⇧য়া")
    if clean
        .chars()
        .any(|c| matches!(c, '⇧' | '⌫' | '↵' | '⇥' | '◀' | '▶' | '⌥' | '⌘' | '⎵'))
    {
        return false;
    }
    // Reject corrupted double-kar typos (e.g. "ফলিিংস") and consecutive hasanta ("কি্্্")
    if has_consecutive_bengali_kars(clean) || clean.contains("্্") {
        return false;
    }
    // Must contain at least one letter or digit (filters pure emojis & punctuation)
    clean.chars().any(|c| {
        c.is_alphanumeric()
            || matches!(c, '\u{0985}'..='\u{09B9}' | '\u{09DC}'..='\u{09DF}' | '\u{09CE}')
    })
}

/// Returns true when both inputs are non-ASCII Bengali and `cand` is strictly a completion of `raw`.
fn is_bengali_prefix_completion(raw: &str, cand: &str) -> bool {
    !raw.is_ascii() && !cand.is_ascii() && raw != cand && cand.starts_with(raw)
}

impl Default for AutonomousLearner {
    fn default() -> Self {
        Self::new()
    }
}

impl AutonomousLearner {
    pub const BINARY_MAGIC: &'static [u8; 4] = b"LLRN";
    pub const BINARY_VERSION: u32 = 4;

    pub fn new() -> Self {
        Self {
            observed_counts: HashMap::new(),
            learned_words: HashSet::new(),
            custom_user_words: HashSet::new(),
            auto_learn_threshold: 3,
            user_bigrams: HashMap::new(),
            last_committed_word: None,
            candidate_memory: HashMap::new(),
            candidate_selection_counts: HashMap::new(),
            input_error_map: HashMap::new(),
            input_error_counts: HashMap::new(),
            last_decay_timestamp: 0,
            rank_weights: RankWeights::default(),
            dirty: false,
        }
    }

    /// Record a committed word pair transition to personalize future ranking
    pub fn observe_committed_pair(&mut self, prev_word: &str, current_word: &str) {
        let raw_prev = prev_word.trim();
        // Break bigram chain across sentence/clause punctuation
        if raw_prev.chars().last().is_some_and(is_sentence_break_char) {
            let last_curr = current_word
                .split_whitespace()
                .map(strip_edge_punctuation)
                .rfind(|t| is_valid_learner_token(t));
            if let Some(c) = last_curr {
                self.last_committed_word = Some(c.to_string());
            }
            return;
        }
        // Take the last word of prev and first word of current if either is a multi-word phrase
        let raw_prev_tok = raw_prev
            .split_whitespace()
            .last()
            .map(strip_edge_punctuation)
            .unwrap_or("");
        let raw_curr_tok = current_word
            .split_whitespace()
            .next()
            .map(strip_edge_punctuation)
            .unwrap_or("");
        let clean_prev = canonicalize_cow(raw_prev_tok);
        let clean_curr = canonicalize_cow(raw_curr_tok);
        if !is_valid_learner_token(&clean_prev)
            || !is_valid_learner_token(&clean_curr)
            || clean_prev == clean_curr
        {
            return;
        }
        let total_len = clean_prev.len() + 1 + clean_curr.len();
        if total_len <= 256 {
            let mut buf = [0u8; 256];
            buf[..clean_prev.len()].copy_from_slice(clean_prev.as_bytes());
            buf[clean_prev.len()] = b'\t';
            buf[clean_prev.len() + 1..total_len].copy_from_slice(clean_curr.as_bytes());
            let key_str = unsafe { std::str::from_utf8_unchecked(&buf[..total_len]) };
            if let Some(count) = self.user_bigrams.get_mut(key_str) {
                *count = (*count + 1).min(1000);
            } else {
                self.user_bigrams.insert(key_str.to_string(), 1);
            }
        } else {
            let key = format!("{}\t{}", clean_prev, clean_curr);
            let count = self.user_bigrams.entry(key).or_insert(0);
            *count = (*count + 1).min(1000);
        }
        self.last_committed_word = Some(clean_curr.into_owned());
        self.dirty = true;
        if self.user_bigrams.len() > 8500 {
            self.prune_if_needed();
        }
    }

    /// Retrieve the personalized candidate score boost for a word following a previous word
    pub fn get_user_bigram_boost(&self, prev_word: &str, candidate: &str) -> i32 {
        let clean_prev = canonicalize_cow(prev_word.trim());
        let clean_cand = canonicalize_cow(candidate.trim());
        if clean_prev.is_empty() || clean_cand.is_empty() {
            return 0;
        }
        let total_len = clean_prev.len() + 1 + clean_cand.len();
        if total_len <= 256 {
            let mut buf = [0u8; 256];
            buf[..clean_prev.len()].copy_from_slice(clean_prev.as_bytes());
            buf[clean_prev.len()] = b'\t';
            buf[clean_prev.len() + 1..total_len].copy_from_slice(clean_cand.as_bytes());
            if let Ok(key_str) = std::str::from_utf8(&buf[..total_len]) {
                if let Some(&count) = self.user_bigrams.get(key_str) {
                    return (1500 + count.min(6) as i32 * 500).min(4500);
                }
            }
        } else {
            let key = format!("{}\t{}", clean_prev, clean_cand);
            if let Some(&count) = self.user_bigrams.get(&key) {
                return (1500 + count.min(6) as i32 * 500).min(4500);
            }
        }
        0
    }

    /// Record user's candidate selection override with smart frequency threshold.
    /// Requires at least 2 manual selections for inputs > 2 characters before pinning to candidate_memory,
    /// preventing accidental tap poisoning.
    /// Short inputs (<= 2 characters) like "oi", "k", "kn", "to", "na" are immune from candidate memory.
    pub fn record_candidate_selection(&mut self, buffer: &str, candidate: &str) {
        self.record_candidate_selection_with_threshold(buffer, candidate, 2);
    }

    /// Explicitly record a candidate selection override directly bypassing frequency threshold
    pub fn record_candidate_selection_direct(&mut self, buffer: &str, candidate: &str) {
        let clean_buf = canonicalize_cow(buffer.trim());
        let clean_cand = canonicalize_cow(candidate.trim());
        if clean_buf.is_empty() || clean_cand.is_empty() {
            return;
        }
        // Never allow verbatim Latin selections or invalid Bengali orthography to poison memory
        if clean_buf.eq_ignore_ascii_case(&clean_cand)
            || (clean_cand.is_ascii() && !clean_buf.is_empty())
            || has_consecutive_bengali_kars(&clean_cand)
        {
            return;
        }
        if !clean_cand.contains(char::is_whitespace) && !is_valid_learner_token(&clean_cand) {
            return;
        }
        let lower = clean_buf.to_ascii_lowercase();
        let cand_owned = clean_cand.into_owned();
        if lower != clean_buf.as_ref() {
            let lower_key = format!("{}\t{}", lower, cand_owned);
            *self
                .candidate_selection_counts
                .entry(lower_key)
                .or_insert(0) += 1;
            self.candidate_memory.insert(lower, cand_owned.clone());
        }
        let count_key = format!("{}\t{}", clean_buf, cand_owned);
        *self
            .candidate_selection_counts
            .entry(count_key)
            .or_insert(0) += 1;
        self.candidate_memory
            .insert(clean_buf.into_owned(), cand_owned);
        self.dirty = true;
        if self.candidate_memory.len() > 2200 {
            self.prune_if_needed();
        }
    }

    /// Record candidate selection with explicit frequency threshold
    pub fn record_candidate_selection_with_threshold(
        &mut self,
        buffer: &str,
        candidate: &str,
        threshold: u32,
    ) {
        let clean_buf = canonicalize_cow(buffer.trim());
        let clean_cand = canonicalize_cow(candidate.trim());
        if clean_buf.is_empty() || clean_cand.is_empty() {
            return;
        }

        // Never allow verbatim Latin selections or invalid Bengali orthography to poison memory
        if clean_buf.eq_ignore_ascii_case(&clean_cand)
            || (clean_cand.is_ascii() && !clean_buf.is_empty())
            || has_consecutive_bengali_kars(&clean_cand)
        {
            return;
        }
        if !clean_cand.contains(char::is_whitespace) && !is_valid_learner_token(&clean_cand) {
            return;
        }

        // Short inputs (<= 2 characters) like "oi", "k", "to", "na" are immune from sticky memory
        if clean_buf.chars().count() <= 2 {
            self.dirty = true;
            return;
        }

        let key = format!("{}\t{}", clean_buf, clean_cand);
        let count = self.candidate_selection_counts.entry(key).or_insert(0);
        *count += 1;
        self.dirty = true;

        if *count >= threshold {
            self.candidate_memory
                .insert(clean_buf.into_owned(), clean_cand.into_owned());
            if self.candidate_memory.len() > 2200 {
                self.prune_if_needed();
            }
        }
    }

    /// Explicitly record personal error pattern directly bypassing frequency threshold
    pub fn record_input_error_direct(&mut self, raw_input: &str, candidate: &str) {
        let clean_raw = chars::canonicalize(&raw_input.trim().to_lowercase());
        let clean_cand = canonicalize_cow(candidate.trim());
        if clean_raw.is_empty()
            || clean_cand.is_empty()
            || clean_raw == clean_cand.as_ref()
            || clean_cand.is_ascii()
            || has_consecutive_bengali_kars(&clean_cand)
            || is_bengali_prefix_completion(&clean_raw, &clean_cand)
        {
            return;
        }
        if !clean_cand.contains(char::is_whitespace) && !is_valid_learner_token(&clean_cand) {
            return;
        }
        self.input_error_map
            .insert(clean_raw, clean_cand.into_owned());
        self.dirty = true;
        if self.input_error_map.len() > 2200 {
            self.prune_if_needed();
        }
    }

    /// Record user's personal typo / error pattern (e.g. typing "bhlao" and selecting "ভালো").
    /// Requires at least 2 manual selections for inputs > 2 characters before pinning to input_error_map,
    /// preventing accidental tap poisoning.
    pub fn record_input_error(&mut self, raw_input: &str, candidate: &str) {
        self.record_input_error_with_threshold(raw_input, candidate, 2);
    }

    /// Record personal error pattern with explicit frequency threshold
    pub fn record_input_error_with_threshold(
        &mut self,
        raw_input: &str,
        candidate: &str,
        threshold: u32,
    ) {
        let clean_raw = chars::canonicalize(&raw_input.trim().to_lowercase());
        let clean_cand = canonicalize_cow(candidate.trim());
        if clean_raw.is_empty()
            || clean_cand.is_empty()
            || clean_raw == clean_cand.as_ref()
            || clean_cand.is_ascii()
            || has_consecutive_bengali_kars(&clean_cand)
            || is_bengali_prefix_completion(&clean_raw, &clean_cand)
        {
            return;
        }
        if !clean_cand.contains(char::is_whitespace) && !is_valid_learner_token(&clean_cand) {
            return;
        }

        // Short inputs (<= 2 characters) like "oi", "k", "to", "na" are immune
        if clean_raw.chars().count() <= 2 {
            self.dirty = true;
            return;
        }

        let key = format!("{}\t{}", clean_raw, clean_cand);
        let count = self.input_error_counts.entry(key).or_insert(0);
        *count += 1;
        self.dirty = true;

        if *count >= threshold {
            self.input_error_map
                .insert(clean_raw, clean_cand.into_owned());
            if self.input_error_map.len() > 2200 {
                self.prune_if_needed();
            }
        }
    }

    /// Lookup a learned personal error/typo override for the given raw input.
    pub fn lookup_input_error(&self, raw_input: &str) -> Option<&str> {
        let clean_raw = chars::canonicalize(&raw_input.trim().to_lowercase());
        self.input_error_map.get(&clean_raw).map(|s| s.as_str())
    }

    /// Update ranking weights online based on candidate selection override
    pub fn update_rank_weights(&mut self, chosen: &RankFeatures, rejected: &RankFeatures) {
        self.rank_weights.update_online(chosen, rejected, 35.0);
        self.dirty = true;
    }

    /// Retrieve top user-learned continuations following `prev_word` for next-word prediction
    pub fn get_top_user_continuations(&self, prev_word: &str, limit: usize) -> Vec<String> {
        let clean_prev = canonicalize_cow(prev_word.trim());
        if clean_prev.is_empty() {
            return Vec::new();
        }
        let prefix = format!("{}\t", clean_prev);
        let mut matches: Vec<(&str, u32)> = Vec::new();
        for (k, &count) in &self.user_bigrams {
            if let Some(next_word) = k.strip_prefix(&prefix) {
                if !next_word.is_empty() {
                    matches.push((next_word, count));
                }
            }
        }
        matches.sort_unstable_by_key(|a| std::cmp::Reverse(a.1));
        matches
            .into_iter()
            .take(limit)
            .map(|(w, _)| w.to_string())
            .collect()
    }

    /// Penalize an accidental commit or typo that was immediately erased by rapid backspace
    pub fn penalize_mistake(&mut self, prev_word: Option<&str>, committed_word: &str) {
        let clean_curr = canonicalize_cow(committed_word.trim());
        if clean_curr.is_empty() {
            return;
        }

        // 1. Decrement observed counts
        if let Some(count) = self.observed_counts.get_mut(clean_curr.as_ref()) {
            if *count > 1 {
                *count -= 1;
            } else {
                self.observed_counts.remove(clean_curr.as_ref());
                self.learned_words.remove(clean_curr.as_ref());
            }
            self.dirty = true;
        }

        // 2. Decrement or remove user bigram transition
        if let Some(prev) = prev_word {
            let clean_prev = canonicalize_cow(prev.trim());
            if !clean_prev.is_empty() {
                let key = format!("{}\t{}", clean_prev, clean_curr);
                if let Some(bcount) = self.user_bigrams.get_mut(&key) {
                    if *bcount > 1 {
                        *bcount -= 1;
                    } else {
                        self.user_bigrams.remove(&key);
                    }
                    self.dirty = true;
                }
            }
        }

        // 3. Decrement candidate_selection_counts and prune accidental candidate_memory
        let suffix = format!("\t{}", clean_curr);
        let mut keys_to_remove = Vec::new();
        for (key, count) in self.candidate_selection_counts.iter_mut() {
            if key.ends_with(&suffix) {
                if *count > 1 {
                    *count -= 1;
                } else {
                    keys_to_remove.push(key.clone());
                }
                self.dirty = true;
            }
        }
        for k in keys_to_remove {
            self.candidate_selection_counts.remove(&k);
            if let Some(buf) = k.split('\t').next() {
                if self.candidate_memory.get(buf).map(|s| s.as_str()) == Some(clean_curr.as_ref()) {
                    self.candidate_memory.remove(buf);
                    self.dirty = true;
                }
            }
        }
        // Also remove direct 1-shot candidate_memory entries matching this mistakenly committed candidate
        let direct_keys: Vec<String> = self
            .candidate_memory
            .iter()
            .filter(|(_, v)| v.as_str() == clean_curr.as_ref())
            .map(|(k, _)| k.clone())
            .collect();
        for k in direct_keys {
            self.candidate_memory.remove(&k);
            self.dirty = true;
        }

        if self.last_committed_word.as_deref() == Some(clean_curr.as_ref()) {
            self.last_committed_word = None;
        }
    }

    /// Prune low-frequency and excess entries to maintain bounded memory and fast serialization
    pub fn prune_if_needed(&mut self) {
        const MAX_BIGRAMS: usize = 8000;
        const MAX_OBSERVED: usize = 4000;
        const MAX_CANDIDATES: usize = 2000;

        if self.user_bigrams.len() > MAX_BIGRAMS {
            self.user_bigrams.retain(|_, &mut count| count > 1);
            if self.user_bigrams.len() > MAX_BIGRAMS {
                let mut entries: Vec<(String, u32)> = self.user_bigrams.drain().collect();
                entries.sort_unstable_by_key(|a| std::cmp::Reverse(a.1));
                entries.truncate(MAX_BIGRAMS - 1000);
                self.user_bigrams = entries.into_iter().collect();
            }
        }

        if self.observed_counts.len() > MAX_OBSERVED {
            self.observed_counts.retain(|_, &mut count| count > 1);
            if self.observed_counts.len() > MAX_OBSERVED {
                let mut entries: Vec<(String, u32)> = self.observed_counts.drain().collect();
                entries.sort_unstable_by_key(|a| std::cmp::Reverse(a.1));
                entries.truncate(MAX_OBSERVED - 500);
                self.observed_counts = entries.into_iter().collect();
            }
        }

        if self.candidate_memory.len() > MAX_CANDIDATES {
            let mut entries: Vec<(String, String)> = self.candidate_memory.drain().collect();
            // Sort by selection count descending so highest-selected entries are retained
            entries.sort_unstable_by(|a, b| {
                let key_a = format!("{}\t{}", a.0, a.1);
                let key_b = format!("{}\t{}", b.0, b.1);
                let count_a = self
                    .candidate_selection_counts
                    .get(&key_a)
                    .copied()
                    .unwrap_or(1);
                let count_b = self
                    .candidate_selection_counts
                    .get(&key_b)
                    .copied()
                    .unwrap_or(1);
                count_b.cmp(&count_a)
            });
            entries.truncate(MAX_CANDIDATES - 200);
            self.candidate_memory = entries.into_iter().collect();
        }

        const MAX_INPUT_ERRORS: usize = 2000;
        if self.input_error_map.len() > MAX_INPUT_ERRORS {
            let mut entries: Vec<(String, String)> = self.input_error_map.drain().collect();
            entries.truncate(MAX_INPUT_ERRORS - 200);
            self.input_error_map = entries.into_iter().collect();
        }
    }

    /// Clear all user-learned data and reset baseline
    pub fn clear_user_data(&mut self) {
        self.observed_counts.clear();
        self.learned_words.clear();
        self.custom_user_words.clear();
        self.candidate_memory.clear();
        self.candidate_selection_counts.clear();
        self.input_error_map.clear();
        self.input_error_counts.clear();
        self.user_bigrams.clear();
        self.rank_weights = RankWeights::default();
        self.last_committed_word = None;
        self.dirty = true;
        self.pretrain_baseline();
    }

    /// Process a committed word and auto-learn new intact vocabulary (without storing broken stems)
    pub fn observe_and_learn(&mut self, committed_word: &str, trie: &PrefixTrie) -> Vec<String> {
        let mut newly_learned = Vec::new();
        for raw_tok in committed_word.split_whitespace() {
            let clean = strip_edge_punctuation(raw_tok);
            // Only learn valid Bengali non-trivial intact terms
            if clean.is_ascii() || !is_valid_learner_token(clean) {
                continue;
            }

            let word = chars::canonicalize(clean);
            if self.learned_words.contains(&word) || self.custom_user_words.contains(&word) {
                let count = self.observed_counts.entry(word).or_insert(0);
                *count = (*count + 1).min(10000);
                self.dirty = true;
                continue;
            }

            // Skip built-in dictionary words so they never pollute observed_counts,
            // display as stuck counts (e.g. "8/3"), or evict real new words at MAX_OBSERVED.
            if trie.contains_exact(&word) {
                continue;
            }

            let count = self.observed_counts.entry(word.clone()).or_insert(0);
            *count += 1;
            self.dirty = true;

            if *count >= self.auto_learn_threshold
                && is_valid_bengali_orthography(&word)
                && !is_probable_spelling_mistake(&word, trie)
            {
                self.learned_words.insert(word.clone());
                self.dirty = true;
                newly_learned.push(word);
            }
        }

        if self.observed_counts.len() > 4200 {
            self.prune_if_needed();
        }

        newly_learned
    }

    /// Apply recency decay to prevent stale vocabulary and outdated candidate overrides
    /// from remaining permanently pinned in memory.
    pub fn apply_recency_decay(&mut self, factor: f32) {
        let f = factor.clamp(0.1, 0.99);

        // 1. Decay candidate selection counts & prune zero counts
        self.candidate_selection_counts.retain(|_, count| {
            *count = ((*count as f32) * f).round() as u32;
            *count >= 1
        });

        // 2. Prune candidate_memory if backing count dropped below 1
        self.candidate_memory.retain(|buf, cand| {
            let key = format!("{}\t{}", buf, cand);
            self.candidate_selection_counts.contains_key(&key)
        });

        // 3. Decay input error counts
        self.input_error_counts.retain(|_, count| {
            *count = ((*count as f32) * f).round() as u32;
            *count >= 1
        });

        // 4. Prune input_error_map if backing count dropped below 1
        self.input_error_map.retain(|raw, cand| {
            let key = format!("{}\t{}", raw, cand);
            self.input_error_counts.contains_key(&key)
        });

        // 5. Decay observed word frequencies
        self.observed_counts.retain(|word, count| {
            *count = ((*count as f32) * f).round() as u32;
            *count >= 1
                || self.learned_words.contains(word)
                || self.custom_user_words.contains(word)
        });

        // 6. Decay bigram frequencies
        self.user_bigrams.retain(|_, count| {
            *count = ((*count as f32) * f).round() as u32;
            *count >= 1
        });

        self.dirty = true;
    }

    /// Check elapsed time and apply recency decay if at least 24 hours (86,400s) have passed
    pub fn decay_if_needed(&mut self, current_epoch_seconds: u64) {
        if self.last_decay_timestamp == 0 {
            self.last_decay_timestamp = current_epoch_seconds;
            return;
        }
        if current_epoch_seconds > self.last_decay_timestamp {
            let elapsed = current_epoch_seconds - self.last_decay_timestamp;
            let days = elapsed / 86_400;
            if days >= 1 {
                let factor = (0.85f32).powf((days as f32) / 30.0);
                self.apply_recency_decay(factor);
                self.last_decay_timestamp = current_epoch_seconds;
            }
        }
    }

    /// Pre-trained high-frequency conversational word pairs and idioms for instant warm-start
    pub fn pretrain_baseline(&mut self) {
        for &(w1, w2, count) in PRETRAINED_CONVERSATIONAL_BIGRAMS {
            let key = format!("{}\t{}", w1, w2);
            self.user_bigrams.insert(key, count);
            self.learned_words.insert(w1.to_string());
            self.learned_words.insert(w2.to_string());
            *self.observed_counts.entry(w1.to_string()).or_insert(0) += count;
            *self.observed_counts.entry(w2.to_string()).or_insert(0) += count;
        }
        self.dirty = true;
    }

    /// Ingest a raw Bengali text corpus to train both vocabulary and word pair transitions
    pub fn train_text(&mut self, text: &str) {
        let mut prev_word: Option<String> = None;
        for token in text.split_whitespace() {
            let clean: String = token
                .chars()
                .filter(|c| {
                    !c.is_ascii_punctuation()
                        && *c != '।'
                        && *c != '—'
                        && *c != ','
                        && *c != '"'
                        && *c != '\''
                        && *c != '‘'
                        && *c != '’'
                        && *c != '“'
                        && *c != '”'
                })
                .collect();
            let clean = clean.trim();
            if clean.chars().count() >= 2 && !clean.is_ascii() {
                self.learned_words.insert(clean.to_string());
                *self.observed_counts.entry(clean.to_string()).or_insert(0) += 1;
                self.dirty = true;
                if let Some(ref prev) = prev_word {
                    self.observe_committed_pair(prev, clean);
                }
                prev_word = Some(clean.to_string());
            }
            if token.contains('।') || token.contains('?') || token.contains('!') {
                prev_word = None;
            }
        }
    }

    /// Merge another learner instance into this one
    pub fn merge(&mut self, other: &AutonomousLearner) {
        for word in &other.learned_words {
            self.learned_words.insert(word.clone());
        }
        for word in &other.custom_user_words {
            self.custom_user_words.insert(word.clone());
        }
        for (word, &count) in &other.observed_counts {
            let entry = self.observed_counts.entry(word.clone()).or_insert(0);
            *entry = (*entry).max(count).min(10000);
        }
        for (key, &count) in &other.user_bigrams {
            let entry = self.user_bigrams.entry(key.clone()).or_insert(0);
            *entry = (*entry).max(count).min(1000);
        }
        for (k, v) in &other.candidate_memory {
            self.candidate_memory.insert(k.clone(), v.clone());
        }
        for (k, &count) in &other.candidate_selection_counts {
            let entry = self
                .candidate_selection_counts
                .entry(k.clone())
                .or_insert(0);
            *entry = (*entry).max(count).min(100);
        }
        self.dirty = true;
        self.prune_if_needed();
    }

    /// Explicitly add a user word with high initial frequency boost
    pub fn add_user_word(&mut self, word: &str) {
        let clean = chars::canonicalize(word.trim());
        if clean.chars().count() >= 2 {
            self.custom_user_words.insert(clean.clone());
            self.learned_words.insert(clean.clone());
            let count = self.observed_counts.entry(clean).or_insert(0);
            *count = (*count + 10).max(10);
            self.dirty = true;
        }
    }

    /// Delete a user word from learned vocabulary and memory
    pub fn delete_user_word(&mut self, word: &str) -> bool {
        let clean = canonicalize_cow(word.trim());
        let r0 = self.custom_user_words.remove(clean.as_ref());
        let r1 = self.learned_words.remove(clean.as_ref());
        let r2 = self.observed_counts.remove(clean.as_ref()).is_some();
        let r3 = self.candidate_memory.remove(clean.as_ref()).is_some();
        if r0 || r1 || r2 || r3 {
            self.dirty = true;
            true
        } else {
            false
        }
    }

    /// Retrieve personal custom user words (clean, explicitly added or imported) sorted alphabetically
    pub fn get_user_words(&self) -> Vec<String> {
        let mut words: Vec<String> = if !self.custom_user_words.is_empty() {
            self.custom_user_words.iter().cloned().collect()
        } else {
            // Fallback for legacy state before custom_user_words separation:
            // exclude pre-trained baseline words from display
            let baseline: HashSet<&str> = PRETRAINED_CONVERSATIONAL_BIGRAMS
                .iter()
                .flat_map(|&(w1, w2, _)| vec![w1, w2])
                .collect();
            self.learned_words
                .iter()
                .filter(|w| !baseline.contains(w.as_str()))
                .cloned()
                .collect()
        };
        words.sort();
        words
    }

    /// Clear background auto-learned words while preserving explicit user-added words
    pub fn clear_learned_history(&mut self) {
        self.learned_words = self.custom_user_words.clone();
        self.observed_counts
            .retain(|k, _| self.custom_user_words.contains(k));
        self.user_bigrams.clear();
        self.dirty = true;
        self.pretrain_baseline();
    }

    /// Retrieve count of auto-learned words
    pub fn get_learned_words_count(&self) -> usize {
        self.learned_words
            .len()
            .saturating_sub(self.custom_user_words.len())
    }

    /// Import a list of raw words (e.g. from Ridmik Keyboard or Avro export)
    pub fn import_word_list(&mut self, words: &[String]) -> u32 {
        let mut count = 0;
        for w in words {
            let clean = w.trim();
            if clean.chars().count() >= 2 {
                self.add_user_word(clean);
                count += 1;
            }
        }
        count
    }

    /// Export learned dictionary as formatted JSON for inspection or backup
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    /// Import learned dictionary from JSON
    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }

    /// Save learned dictionary to a compact binary file safely using atomic rename.
    /// Skips disk I/O immediately if dirty flag is false.
    pub fn save_to_path<P: AsRef<Path>>(&mut self, path: P) -> Result<(), std::io::Error> {
        if !self.dirty {
            return Ok(());
        }
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let payload = bincode::serialize(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
        let mut buf = Vec::with_capacity(8 + payload.len());
        buf.extend_from_slice(Self::BINARY_MAGIC);
        buf.extend_from_slice(&Self::BINARY_VERSION.to_le_bytes());
        buf.extend_from_slice(&payload);

        let res = crate::fs::atomic_write_secure(path, &buf);

        if res.is_ok() {
            self.dirty = false;
        }
        res
    }

    /// Load learned dictionary from a compact binary file, automatically seeding baseline if file doesn't exist
    pub fn load_from_path<P: AsRef<Path>>(path: P) -> Self {
        const MAX_LEARNER_BYTES: u64 = 16 * 1024 * 1024;
        let bincode_opts = bincode::options()
            .with_limit(MAX_LEARNER_BYTES)
            .with_fixint_encoding()
            .allow_trailing_bytes();
        let path = path.as_ref();
        if path.exists() {
            if let Ok(bytes) = std::fs::read(path) {
                if bytes.len() >= 8 && &bytes[0..4] == Self::BINARY_MAGIC {
                    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap_or([0; 4]));
                    if version == Self::BINARY_VERSION {
                        if let Ok(mut learner) =
                            bincode_opts.deserialize::<AutonomousLearner>(&bytes[8..])
                        {
                            learner
                                .candidate_memory
                                .retain(|k, _| k.chars().count() > 2);
                            learner.input_error_map.retain(|k, _| k.chars().count() > 2);
                            learner.dirty = false;
                            return learner;
                        }
                    } else if version == 3 {
                        #[derive(Deserialize)]
                        struct AutonomousLearnerV3 {
                            observed_counts: HashMap<String, u32>,
                            learned_words: HashSet<String>,
                            custom_user_words: HashSet<String>,
                            auto_learn_threshold: u32,
                            user_bigrams: HashMap<String, u32>,
                            last_committed_word: Option<String>,
                            candidate_memory: HashMap<String, String>,
                            candidate_selection_counts: HashMap<String, u32>,
                            input_error_map: HashMap<String, String>,
                            input_error_counts: HashMap<String, u32>,
                            rank_weights: RankWeights,
                        }
                        if let Ok(old) =
                            bincode_opts.deserialize::<AutonomousLearnerV3>(&bytes[8..])
                        {
                            let mut learner = Self::new();
                            learner.observed_counts = old.observed_counts;
                            learner.learned_words = old.learned_words;
                            learner.custom_user_words = old.custom_user_words;
                            learner.auto_learn_threshold = old.auto_learn_threshold;
                            learner.user_bigrams = old.user_bigrams;
                            learner.last_committed_word = old.last_committed_word;
                            learner.candidate_memory = old.candidate_memory;
                            learner.candidate_selection_counts = old.candidate_selection_counts;
                            learner.input_error_map = old.input_error_map;
                            learner.input_error_counts = old.input_error_counts;
                            learner.rank_weights = old.rank_weights;
                            learner
                                .candidate_memory
                                .retain(|k, _| k.chars().count() > 2);
                            learner.input_error_map.retain(|k, _| k.chars().count() > 2);
                            learner.dirty = true;
                            return learner;
                        }
                    } else if version == 2 {
                        #[derive(Deserialize)]
                        struct AutonomousLearnerV2 {
                            observed_counts: HashMap<String, u32>,
                            learned_words: HashSet<String>,
                            custom_user_words: HashSet<String>,
                            auto_learn_threshold: u32,
                            user_bigrams: HashMap<String, u32>,
                            last_committed_word: Option<String>,
                            candidate_memory: HashMap<String, String>,
                            candidate_selection_counts: HashMap<String, u32>,
                            rank_weights: RankWeights,
                        }
                        if let Ok(old) =
                            bincode_opts.deserialize::<AutonomousLearnerV2>(&bytes[8..])
                        {
                            let mut learner = Self::new();
                            learner.observed_counts = old.observed_counts;
                            learner.learned_words = old.learned_words;
                            learner.custom_user_words = old.custom_user_words;
                            learner.auto_learn_threshold = old.auto_learn_threshold;
                            learner.user_bigrams = old.user_bigrams;
                            learner.last_committed_word = old.last_committed_word;
                            learner.candidate_memory = old.candidate_memory;
                            learner.candidate_selection_counts = old.candidate_selection_counts;
                            learner.rank_weights = old.rank_weights;
                            learner
                                .candidate_memory
                                .retain(|k, _| k.chars().count() > 2);
                            learner.dirty = true;
                            return learner;
                        }
                    }
                } else if let Ok(mut learner) = serde_json::from_slice::<AutonomousLearner>(&bytes)
                {
                    learner
                        .candidate_memory
                        .retain(|k, _| k.chars().count() > 2);
                    learner.input_error_map.retain(|k, _| k.chars().count() > 2);
                    learner.dirty = true;
                    return learner;
                }
            }
        }
        let mut learner = Self::new();
        learner.pretrain_baseline();
        learner.dirty = true;
        let _ = learner.save_to_path(path);
        learner
    }

    /// Load pre-trained rank weights from a JSON file at the given path.
    /// If the file does not exist or fails to parse, silently keeps the current weights.
    /// Called during PhoneticDatabase initialization to warm-start the ranker for fresh installs.
    pub fn load_pretrained_rank_weights<P: AsRef<Path>>(&mut self, path: P) {
        let path = path.as_ref();
        if !path.exists() {
            return;
        }
        if let Ok(data) = std::fs::read_to_string(path) {
            if let Ok(weights) = serde_json::from_str::<RankWeights>(&data) {
                // Only apply pre-trained weights on a fresh install (i.e., weights are still default).
                // If the user has already adapted their weights, we do not override them.
                let default_weights = RankWeights::default();
                if (self.rank_weights.lm_score - default_weights.lm_score).abs() < 1.0 {
                    self.rank_weights = weights;
                    self.dirty = true;
                }
            }
        }
    }
}

/// Pre-trained high-frequency Bengali conversational word pairs
pub const PRETRAINED_CONVERSATIONAL_BIGRAMS: &[(&str, &str, u32)] = &[
    ("কেমন", "আছো", 20),
    ("কেমন", "আছেন", 20),
    ("ভালো", "আছি", 20),
    ("ভালো", "আছেন", 18),
    ("ভালো", "থেকো", 15),
    ("অনেক", "ধন্যবাদ", 20),
    ("অসংখ্য", "ধন্যবাদ", 16),
    ("শুভ", "সকাল", 15),
    ("শুভ", "রাত্রি", 15),
    ("শুভ", "কামনা", 14),
    ("শুভ", "জন্মদিন", 18),
    ("চা", "খাব", 16),
    ("চা", "খাচ্ছি", 14),
    ("ভাত", "খাব", 16),
    ("ভাত", "খাচ্ছি", 16),
    ("পানি", "খাব", 14),
    ("বাসায়", "যাব", 18),
    ("বাসায়", "যাচ্ছি", 18),
    ("বাসায়", "আছি", 16),
    ("অফিসে", "আছি", 16),
    ("অফিসে", "যাব", 16),
    ("দেরি", "হবে", 18),
    ("দেরি", "হচ্ছে", 16),
    ("দেখা", "হবে", 18),
    ("কথা", "বলব", 16),
    ("কথা", "বলছি", 16),
    ("ফোন", "দাও", 15),
    ("ফোন", "দিচ্ছি", 16),
    ("ফোন", "করেছি", 14),
    ("সমস্যা", "নাই", 20),
    ("সমস্যা", "নেই", 18),
    ("প্যারা", "নাই", 20),
    ("কোথায়", "যাচ্ছ", 16),
    ("কোথায়", "আছো", 18),
    ("কোথায়", "তুমি", 16),
    ("কী", "খবর", 18),
    ("কী", "করছ", 18),
    ("কী", "করছেন", 16),
    ("সব", "ঠিক", 18),
    ("ঠিক", "আছে", 20),
    ("একটু", "পরে", 18),
    ("একটু", "দেরি", 16),
    ("জরুরি", "কাজ", 16),
    ("জরুরি", "কথা", 16),
    ("আজকে", "বৃষ্টি", 15),
    ("আজকে", "যাব", 15),
    ("কালকে", "দেখা", 16),
    ("বই", "পড়া", 20),
    ("শার্ট", "পরা", 20),
    ("জুতা", "পরা", 18),
    ("গান", "শুনব", 16),
    ("গান", "শুনছি", 16),
    ("ছবি", "দেখব", 16),
    ("ছবি", "দেখছি", 16),
    ("খুব", "সুন্দর", 18),
    ("দারুণ", "হয়েছে", 18),
    ("অভিনন্দন", "জানাই", 16),
    ("খোদা", "হাফেজ", 18),
    ("আল্লাহ", "হাফেজ", 18),
    ("ইনশাআল্লাহ", "হবে", 18),
    ("আলহামদুলিল্লাহ", "ভালো", 20),
    ("মাশাল্লাহ", "সুন্দর", 16),
    ("ঘুম", "পাচ্ছে", 16),
    ("ঘুমাব", "এখন", 16),
    ("বাইরে", "যাচ্ছি", 16),
    ("দ্রুত", "আসো", 16),
    ("তাড়াতাড়ি", "করো", 16),
    ("কোথাও", "যাব", 14),
    ("কিছু", "বলব", 14),
    ("মনে", "পড়ছে", 16),
    ("মনে", "হচ্ছে", 18),
    ("মনে", "রাখব", 16),
    ("কাজ", "করছি", 16),
    ("কাজ", "শেষ", 18),
];

/// Validate Bengali orthographical legality:
/// - No orphaned dependent vowel signs (kars) at start of word
/// - No consecutive dependent vowel signs
/// - No orphaned Hasanta at word start, no consecutive Hasanta (্্), and no Hasanta directly followed by Kar
/// - No Chandra-bindu (ঁ), Anusvara (ং), Visarga (ঃ) at word start or repeated consecutive
#[inline]
pub fn is_valid_bengali_orthography(word: &str) -> bool {
    if word.is_empty() {
        return false;
    }
    let chars: Vec<char> = word.chars().collect();
    if chars.is_empty() {
        return false;
    }

    let is_kar = |c: char| matches!(c, 'া' | 'ি' | 'ী' | 'ু' | 'ূ' | 'ৃ' | 'ে' | 'ৈ' | 'ো' | 'ৌ');
    let is_modifier = |c: char| matches!(c, 'ঁ' | 'ং' | 'ঃ');

    // First char cannot be a Kar, Hasanta, or modifier
    if is_kar(chars[0]) || chars[0] == '্' || is_modifier(chars[0]) {
        return false;
    }

    for i in 0..chars.len() {
        let c = chars[i];
        if i + 1 < chars.len() {
            let next = chars[i + 1];
            // Consecutive Kars
            if is_kar(c) && is_kar(next) {
                return false;
            }
            // Consecutive Hasanta
            if c == '্' && next == '্' {
                return false;
            }
            // Hasanta followed directly by Kar without intervening consonant
            if c == '্' && is_kar(next) {
                return false;
            }
            // Consecutive modifiers
            if is_modifier(c) && is_modifier(next) {
                return false;
            }
        }
    }
    true
}

/// Sound-law typo proximity filter:
/// Checks if an unrecognized candidate is an edit-distance-1 permutation of a high-frequency
/// dictionary word differing by common Bengali orthographic confusion pairs (ি/ী, ু/ূ, শ/স/ষ, ন/ণ, র/ড়/ঢ়, ত/ৎ, জ/য).
/// If so, marks it as a probable spelling mistake (e.g. পরিক্ষা -> পরীক্ষা, মুহুর্ত -> মুহূর্ত)
/// to prevent polluting the learned dictionary.
pub fn is_probable_spelling_mistake(word: &str, trie: &PrefixTrie) -> bool {
    if trie.get_frequency(word) >= 5000 {
        return false;
    }

    const CONFUSION_PAIRS: &[(char, &[char])] = &[
        ('ি', &['ী']),
        ('ী', &['ি']),
        ('ু', &['ূ']),
        ('ূ', &['ু']),
        ('শ', &['স', 'ষ']),
        ('স', &['শ', 'ষ']),
        ('ষ', &['শ', 'স']),
        ('ন', &['ণ']),
        ('ণ', &['ন']),
        ('র', &['ড়', 'ঢ়']),
        ('ড়', &['র', 'ঢ়']),
        ('ঢ়', &['ড়', 'র']),
        ('ত', &['ৎ']),
        ('ৎ', &['ত']),
        ('জ', &['য']),
        ('য', &['জ']),
    ];

    let chars: Vec<char> = word.chars().collect();
    for i in 0..chars.len() {
        let ch = chars[i];
        for &(target, replacements) in CONFUSION_PAIRS {
            if ch == target {
                for &rep in replacements {
                    let mut candidate = chars.clone();
                    candidate[i] = rep;
                    let candidate_str: String = candidate.into_iter().collect();
                    if trie.get_frequency(&candidate_str) >= 3000 {
                        return true;
                    }
                }
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_autonomous_learning() {
        let mut learner = AutonomousLearner::new();
        let trie = PrefixTrie::new();

        assert!(!trie.contains_exact("কুয়েট"));

        // 1st observation: count = 1 (< 3, no learning)
        let l1 = learner.observe_and_learn("কুয়েট", &trie);
        assert!(l1.is_empty());
        assert!(!learner.learned_words.contains("কুয়েট"));

        // 2nd observation: count = 2 (< 3, no learning)
        let l2 = learner.observe_and_learn("কুয়েট", &trie);
        assert!(l2.is_empty());

        // 3rd observation: count = 3 (>= threshold, learned!)
        let l3 = learner.observe_and_learn("কুয়েট", &trie);
        assert_eq!(l3, vec![chars::canonicalize("কুয়েট")]);
        assert!(learner.learned_words.contains(&chars::canonicalize("কুয়েট")));
    }

    #[test]
    fn test_binary_roundtrip_and_dirty_flag() {
        let mut learner = AutonomousLearner::new();
        learner.observe_committed_pair("বাংলা", "ভাষা");
        learner.record_candidate_selection_direct("amr", "আমার");
        assert!(learner.dirty);

        let temp_dir = std::env::temp_dir();
        let temp_path = temp_dir.join("lekhani_test_learner_bin_roundtrip.bin");

        learner
            .save_to_path(&temp_path)
            .expect("Binary save must succeed");
        assert!(!learner.dirty);

        let loaded = AutonomousLearner::load_from_path(&temp_path);
        assert_eq!(
            loaded.get_user_bigram_boost("বাংলা", "ভাষা"),
            learner.get_user_bigram_boost("বাংলা", "ভাষা")
        );
        assert_eq!(loaded.candidate_memory.get("amr"), Some(&"আমার".to_string()));
        assert!(!loaded.dirty);

        let _ = std::fs::remove_file(&temp_path);
    }

    #[test]
    fn test_merge() {
        let mut l1 = AutonomousLearner::new();
        l1.observe_committed_pair("আমি", "ভাত");
        l1.record_candidate_selection_direct("tui", "তুই");

        let mut l2 = AutonomousLearner::new();
        l2.observe_committed_pair("আমি", "চা");
        l2.record_candidate_selection_direct("apni", "আপনি");

        l1.merge(&l2);
        assert!(l1.user_bigrams.contains_key("আমি\tভাত"));
        assert!(l1.user_bigrams.contains_key("আমি\tচা"));
        assert_eq!(l1.candidate_memory.get("tui"), Some(&"তুই".to_string()));
        assert_eq!(l1.candidate_memory.get("apni"), Some(&"আপনি".to_string()));
        assert!(l1.dirty);
    }

    #[test]
    fn test_load_from_json_fallback() {
        let mut original = AutonomousLearner::new();
        original.observe_committed_pair("বাংলা", "আমার");
        original.learned_words.insert("মুক্তিযুদ্ধ".to_string());

        let json = serde_json::to_string(&original).unwrap();
        let temp_dir = std::env::temp_dir();
        let temp_path = temp_dir.join("lekhani_test_import_from_json.json");
        std::fs::write(&temp_path, json).unwrap();

        let loaded = AutonomousLearner::load_from_path(&temp_path);
        assert!(loaded.learned_words.contains("মুক্তিযুদ্ধ"));
        assert!(loaded.user_bigrams.contains_key("বাংলা\tআমার"));

        let _ = std::fs::remove_file(&temp_path);
    }

    #[test]
    fn test_user_bigram_adaptation() {
        let mut learner = AutonomousLearner::new();
        assert_eq!(learner.get_user_bigram_boost("আমি", "খাব"), 0);

        learner.observe_committed_pair("আমি", "খাব");
        let boost1 = learner.get_user_bigram_boost("আমি", "খাব");
        assert!(boost1 >= 1500);

        learner.observe_committed_pair("আমি", "খাব");
        let boost2 = learner.get_user_bigram_boost("আমি", "খাব");
        assert!(boost2 > boost1);
    }

    #[test]
    fn test_pretrain_baseline_and_serialization() {
        let mut learner = AutonomousLearner::new();
        learner.pretrain_baseline();

        assert!(learner.learned_words.len() > 50);
        assert!(learner.user_bigrams.len() > 50);
        assert!(learner.get_user_bigram_boost("কেমন", "আছো") >= 1500);
        assert!(learner.get_user_bigram_boost("প্যারা", "নাই") >= 1500);

        // Verify JSON serialization and deserialization
        let json = serde_json::to_string(&learner).expect("JSON serialization must succeed");
        let deserialized: AutonomousLearner =
            serde_json::from_str(&json).expect("JSON deserialization must succeed");

        assert_eq!(
            deserialized.learned_words.len(),
            learner.learned_words.len()
        );
        assert_eq!(deserialized.user_bigrams.len(), learner.user_bigrams.len());
    }

    #[test]
    fn test_candidate_selection_memory() {
        let mut learner = AutonomousLearner::new();

        // 1st selection: count = 1 (< 2 threshold), protects from accidental tap!
        learner.record_candidate_selection("kormo", "কর্ম");
        assert_eq!(learner.candidate_memory.get("kormo"), None);

        // 2nd selection: count = 2 (>= 2 threshold), now remembered!
        learner.record_candidate_selection("kormo", "কর্ম");
        assert_eq!(
            learner.candidate_memory.get("kormo"),
            Some(&"কর্ম".to_string())
        );

        // Short token immunity: "oi" (<= 2 chars) must NEVER be pinned even after multiple selections
        learner.record_candidate_selection("oi", "ঐ");
        learner.record_candidate_selection("oi", "ঐ");
        learner.record_candidate_selection("oi", "ঐ");
        assert_eq!(learner.candidate_memory.get("oi"), None);

        let json = serde_json::to_string(&learner).expect("JSON serialization must succeed");
        let deserialized: AutonomousLearner = serde_json::from_str(&json).unwrap();
        assert_eq!(
            deserialized.candidate_memory.get("kormo"),
            Some(&"কর্ম".to_string())
        );
        assert_eq!(deserialized.candidate_memory.get("oi"), None);
    }

    #[test]
    fn test_top_user_continuations() {
        let mut learner = AutonomousLearner::new();
        learner.observe_committed_pair("আমি", "ভাত");
        learner.observe_committed_pair("আমি", "ভাত");
        learner.observe_committed_pair("আমি", "চা");

        let continuations = learner.get_top_user_continuations("আমি", 2);
        assert_eq!(continuations, vec!["ভাত".to_string(), "চা".to_string()]);
    }

    #[test]
    fn test_clear_user_data() {
        let mut learner = AutonomousLearner::new();
        learner.observe_committed_pair("কাস্টম", "শব্দ");
        learner.record_candidate_selection_direct("test", "টেস্ট");
        learner.clear_user_data();

        assert_eq!(learner.candidate_memory.len(), 0);
        assert_eq!(learner.candidate_selection_counts.len(), 0);
        assert!(!learner.user_bigrams.is_empty()); // baseline re-seeded
        assert!(learner.get_user_bigram_boost("কেমন", "আছো") >= 1500);
    }

    #[test]
    fn test_dictionary_management() {
        let mut learner = AutonomousLearner::new();
        learner.add_user_word("স্মার্টফোন");
        assert!(learner.get_user_words().contains(&"স্মার্টফোন".to_string()));

        let imported = learner.import_word_list(&["ল্যাপটপ".into(), "ট্যাবলেট".into()]);
        assert_eq!(imported, 2);
        assert!(learner.get_user_words().contains(&"ল্যাপটপ".to_string()));

        let deleted = learner.delete_user_word("স্মার্টফোন");
        assert!(deleted);
        assert!(!learner.get_user_words().contains(&"স্মার্টফোন".to_string()));
    }

    #[test]
    fn test_penalize_mistake() {
        let mut learner = AutonomousLearner::new();
        learner.add_user_word("টাইপো");
        learner.observe_committed_pair("একটি", "টাইপো");
        assert_eq!(*learner.observed_counts.get("টাইপো").unwrap(), 10);
        assert!(learner.user_bigrams.contains_key("একটি\tটাইপো"));

        // Mistake penalty applied
        learner.penalize_mistake(Some("একটি"), "টাইপো");
        assert_eq!(*learner.observed_counts.get("টাইপো").unwrap(), 9);
        assert!(!learner.user_bigrams.contains_key("একটি\tটাইপো")); // count was 1, so removed
    }

    #[test]
    fn test_personal_error_pattern_learning() {
        let mut learner = AutonomousLearner::new();

        // 1st selection for typo "bhlao" -> "ভালো": count = 1 (< 2 threshold), not pinned yet
        learner.record_input_error("bhlao", "ভালো");
        assert_eq!(learner.lookup_input_error("bhlao"), None);

        // 2nd selection: count = 2 (>= 2 threshold), now remembered!
        learner.record_input_error("bhlao", "ভালো");
        assert_eq!(learner.lookup_input_error("bhlao"), Some("ভালো"));

        // Case insensitivity: "Bhlao" should also find "ভালো"
        assert_eq!(learner.lookup_input_error("Bhlao"), Some("ভালো"));

        // Short typo immunity: "oi" (<= 2 chars) must NEVER be pinned
        learner.record_input_error("oi", "ঐ");
        learner.record_input_error("oi", "ঐ");
        assert_eq!(learner.lookup_input_error("oi"), None);

        // Serialization check
        let json = serde_json::to_string(&learner).expect("JSON serialization must succeed");
        let deserialized: AutonomousLearner = serde_json::from_str(&json).unwrap();
        assert_eq!(deserialized.lookup_input_error("bhlao"), Some("ভালো"));
    }

    #[test]
    fn test_pretrained_weights_load_and_apply() {
        let dir = std::env::temp_dir().join("lekhani_test_pretrain");
        let _ = std::fs::create_dir_all(&dir);
        let weights_path = dir.join("rank_weights_v2.json");

        // Write a custom weights JSON
        let custom = RankWeights {
            lm_score: 6000.0,
            ..RankWeights::default()
        };
        let json = serde_json::to_string(&custom).unwrap();
        std::fs::write(&weights_path, json).unwrap();

        // Load learner from scratch and apply pre-trained weights
        let mut learner = AutonomousLearner::new();
        learner.load_pretrained_rank_weights(&weights_path);
        assert_eq!(learner.rank_weights.lm_score, 6000.0);

        // Ensure existing adapted weights are NOT overwritten
        let mut adapted = AutonomousLearner::new();
        adapted.rank_weights.lm_score = 7500.0; // user has already adapted
        adapted.load_pretrained_rank_weights(&weights_path);
        assert_eq!(
            adapted.rank_weights.lm_score, 7500.0,
            "Must not overwrite adapted weights"
        );
    }

    #[test]
    fn test_learner_hygiene_and_decay() {
        let mut trie = PrefixTrie::new();
        trie.insert_weighted("পরীক্ষা".to_string(), 9000);
        trie.insert_weighted("মুহূর্ত".to_string(), 8500);

        // 1. Orthographical legality
        assert!(is_valid_bengali_orthography("কুয়েট"));
        assert!(is_valid_bengali_orthography("পরীক্ষা"));
        assert!(!is_valid_bengali_orthography("াভাত")); // orphan Kar at start
        assert!(!is_valid_bengali_orthography("ভাাাত")); // consecutive Kars
        assert!(!is_valid_bengali_orthography("্ভাত")); // orphan Hasanta at start

        // 2. Typo proximity check
        assert!(is_probable_spelling_mistake("পরিক্ষা", &trie));
        assert!(is_probable_spelling_mistake("মুহুর্ত", &trie));
        assert!(!is_probable_spelling_mistake("কুয়েট", &trie));

        // 3. observe_and_learn rejection of typos vs acceptance of new genuine words
        let mut learner = AutonomousLearner::new();
        learner.auto_learn_threshold = 2;

        // Typos should never be learned into learned_words
        for _ in 0..5 {
            learner.observe_and_learn("পরিক্ষা", &trie);
        }
        assert!(
            !learner.learned_words.contains("পরিক্ষা"),
            "Typo must not be learned"
        );

        // Genuinely new vocabulary should be learned
        for _ in 0..2 {
            learner.observe_and_learn("কুয়েট", &trie);
        }
        assert!(
            learner.learned_words.contains(&chars::canonicalize("কুয়েট")),
            "Valid new word must be learned"
        );

        // 4. Recency decay
        learner.record_candidate_selection_direct("Kothay", "কোথায়");
        assert_eq!(
            learner.candidate_memory.get("kothay"),
            Some(&chars::canonicalize("কোথায়"))
        );

        // Apply decay with low factor (simulating 60 days without use)
        learner.apply_recency_decay(0.0); // complete decay of zero-frequency entries
        assert_eq!(
            learner.candidate_memory.get("kothay"),
            None,
            "Decayed entry must be pruned"
        );
    }

    #[test]
    fn test_real_backup_sanitization_regressions() {
        let mut learner = AutonomousLearner::new();
        let trie = PrefixTrie::new();

        // 1. Orphan fragments & leading-kar tokens must never enter observed_counts or bigrams
        for bad in ["াম", "েই", "িছিলা", "িস", "ুর", "োনটার", "ফলিিংস", "🥵", "।"]
        {
            learner.observe_and_learn(bad, &trie);
            learner.observe_committed_pair("ভালো", bad);
            learner.observe_committed_pair(bad, "ভালো");
        }
        assert!(learner.observed_counts.is_empty());
        assert!(learner.user_bigrams.is_empty());

        // 2. Sentence punctuation breaks bigram chains
        learner.observe_committed_pair("না।", "বলে");
        learner.observe_committed_pair("হুম।", "মেয়েরা");
        learner.observe_committed_pair("কেমন,", "কি");
        assert!(learner.user_bigrams.is_empty());

        // 3. Multi-word phrase splits cleanly into individual words
        learner.observe_and_learn("ঠিক আছে", &trie);
        assert!(learner.observed_counts.contains_key("ঠিক"));
        assert!(learner.observed_counts.contains_key("আছে"));
        assert!(!learner.observed_counts.contains_key("ঠিক আছে"));

        // 4. Invalid double-kar typo & Bengali prefix completions must not poison input_error_map
        learner.record_input_error_direct("fleeings", "ফলিিংস");
        learner.record_input_error_direct("সম্পর", "সম্পর্ক");
        learner.record_input_error_direct("সমস", "সমস্যা");
        assert!(learner.input_error_map.is_empty());

        // 5. Single accidental tap must not lock in under thresholded API
        learner.record_candidate_selection("tai", "টাই");
        learner.record_input_error("tai", "টাই");
        assert!(!learner.candidate_memory.contains_key("tai"));
        assert!(!learner.input_error_map.contains_key("tai"));
        assert_eq!(learner.candidate_selection_counts.get("tai\tটাই"), Some(&1));
        assert_eq!(learner.input_error_counts.get("tai\tটাই"), Some(&1));

        // 2nd intentional selection locks it in
        learner.record_candidate_selection("tai", "টাই");
        learner.record_input_error("tai", "টাই");
        assert_eq!(learner.candidate_memory.get("tai"), Some(&"টাই".to_string()));
        assert_eq!(learner.input_error_map.get("tai"), Some(&"টাই".to_string()));
    }

    #[test]
    fn test_canonicalized_keys_do_not_split_learner_counts() {
        let mut learner = AutonomousLearner::new();
        let trie = PrefixTrie::new();

        // Atomic ড় vs decomposed ড+়
        let composed_word = "পাড়া"; // প + া + ড় + া
        let decomposed_word = "পা\u{09A1}\u{09BC}া"; // প + া + ড + ় + া
        let canonical_word = chars::canonicalize(composed_word);
        assert_eq!(canonical_word, decomposed_word);

        learner.observe_and_learn(composed_word, &trie);
        learner.observe_and_learn(decomposed_word, &trie);
        assert_eq!(learner.observed_counts.len(), 1);
        assert_eq!(learner.observed_counts.get(&canonical_word), Some(&2));

        // Chandrabindu misordered vs canonical
        learner.observe_committed_pair("চ\u{0981}াদ", "ওঠে");
        learner.observe_committed_pair("চাঁদ", "ওঠে");
        assert_eq!(learner.user_bigrams.len(), 1);
        assert_eq!(learner.user_bigrams.get("চাঁদ\tওঠে"), Some(&2));
        assert!(learner.get_user_bigram_boost("চ\u{0981}াদ", "ওঠে") > 0);
        assert_eq!(
            learner.get_user_bigram_boost("চ\u{0981}াদ", "ওঠে"),
            learner.get_user_bigram_boost("চাঁদ", "ওঠে")
        );

        // User word add/delete across variants
        learner.add_user_word("বাড়ি");
        assert!(learner.delete_user_word("বা\u{09A1}\u{09BC}ি"));
    }
}
