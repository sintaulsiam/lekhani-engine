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

/// Bounded, thread-safe `(prev_word, input_lower) -> chosen_word` personal bigram memory.
///
/// Shared across Android, Linux, and Windows so contextual homophone preferences persist
/// in `user_bigram_memory.json` beside `user_learned.json` without unbounded RAM growth.
pub struct BigramMemoryStore {
    max_entries: usize,
    entries: std::sync::RwLock<hashbrown::HashMap<String, String>>,
    dirty: std::sync::atomic::AtomicBool,
}

impl Default for BigramMemoryStore {
    fn default() -> Self {
        Self::new(Self::DEFAULT_MAX_ENTRIES)
    }
}

impl BigramMemoryStore {
    pub const DEFAULT_MAX_ENTRIES: usize = 512;

    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            entries: std::sync::RwLock::new(hashbrown::HashMap::new()),
            dirty: std::sync::atomic::AtomicBool::new(false),
        }
    }

    pub fn is_dirty(&self) -> bool {
        self.dirty.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn make_key(prev_word: &str, input_lower: &str) -> String {
        let mut k = String::with_capacity(prev_word.len() + 1 + input_lower.len());
        k.push_str(prev_word);
        k.push('\u{0000}');
        k.push_str(input_lower);
        k
    }

    /// Records `(prev_word, raw_input) -> choice`, evicting an entry if at capacity.
    pub fn record(&self, prev_word: &str, raw_input: &str, choice: &str) {
        if prev_word.is_empty() || raw_input.is_empty() || choice.is_empty() {
            return;
        }
        let lower = raw_input.to_lowercase();
        let key = Self::make_key(prev_word, &lower);
        if let Ok(mut map) = self.entries.write() {
            if map.len() >= self.max_entries && !map.contains_key(&key) {
                if let Some(evict_key) = map.keys().next().cloned() {
                    map.remove(&evict_key);
                }
            }
            map.insert(key, crate::chars::canonicalize(choice));
            self.dirty.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Looks up a context-scoped preference for `(prev_word, input_lower)`.
    pub fn lookup(
        &self,
        prev_word: Option<&str>,
        raw_input: &str,
        lower_input: &str,
    ) -> Option<String> {
        let prev = prev_word?;
        if prev.is_empty() || raw_input.is_empty() {
            return None;
        }
        let key = Self::make_key(prev, lower_input);
        self.entries
            .read()
            .ok()
            .and_then(|map| map.get(&key).cloned())
    }

    pub fn clear(&self) {
        if let Ok(mut map) = self.entries.write() {
            map.clear();
            self.dirty
                .store(false, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Persists entries atomically to `user_bigram_memory.json` beside `learner_path`.
    pub fn save_beside(&self, learner_path: &str) {
        let parent = std::path::Path::new(learner_path)
            .parent()
            .unwrap_or_else(|| std::path::Path::new("."));
        let target = parent.join("user_bigram_memory.json");
        let snapshot: Vec<(String, String)> = match self.entries.read() {
            Ok(map) => map.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
            Err(_) => return,
        };
        if let Ok(json) = serde_json::to_string(&snapshot) {
            let tmp = parent.join("user_bigram_memory.json.tmp");
            if std::fs::write(&tmp, json).is_ok() && std::fs::rename(&tmp, &target).is_ok() {
                self.dirty
                    .store(false, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }

    /// Loads entries from `user_bigram_memory.json` beside `learner_path`.
    pub fn load_beside(&self, learner_path: &str) {
        let parent = std::path::Path::new(learner_path)
            .parent()
            .unwrap_or_else(|| std::path::Path::new("."));
        let target = parent.join("user_bigram_memory.json");
        let Ok(raw) = std::fs::read_to_string(&target) else {
            return;
        };
        let Ok(snapshot) = serde_json::from_str::<Vec<(String, String)>>(&raw) else {
            return;
        };
        if let Ok(mut map) = self.entries.write() {
            map.clear();
            for (k, v) in snapshot.into_iter().take(self.max_entries) {
                if !k.is_empty() && !v.is_empty() {
                    map.insert(k, v);
                }
            }
            self.dirty
                .store(false, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bigram_memory_store_record_lookup_and_bound() {
        let store = BigramMemoryStore::new(2);
        assert!(!store.is_dirty());
        store.record("আমি", "Bhalo", "ভালো");
        assert!(store.is_dirty());
        assert_eq!(
            store.lookup(Some("আমি"), "Bhalo", "bhalo"),
            Some("ভালো".to_string())
        );
        assert_eq!(store.lookup(Some("তুমি"), "Bhalo", "bhalo"), None);

        store.record("তুমি", "kemon", "কেমন");
        store.record("সে", "ase", "আসে");
        assert_eq!(
            store.entries.read().ok().map(|m| m.len()),
            Some(2),
            "store must remain bounded at max_entries"
        );
        store.clear();
        assert!(!store.is_dirty());
        assert_eq!(store.lookup(Some("আমি"), "Bhalo", "bhalo"), None);
    }

    #[test]
    fn test_bigram_memory_store_roundtrip() {
        let dir = std::env::temp_dir().join(format!("lekhani_bigram_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let learner_path = dir.join("user_learned.json");
        let learner_str = learner_path.to_string_lossy().to_string();

        let store = BigramMemoryStore::default();
        store.record("আজ", "khobor", "খবর");
        store.save_beside(&learner_str);
        assert!(!store.is_dirty());

        let reloaded = BigramMemoryStore::default();
        reloaded.load_beside(&learner_str);
        assert_eq!(
            reloaded.lookup(Some("আজ"), "khobor", "khobor"),
            Some("খবর".to_string())
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
