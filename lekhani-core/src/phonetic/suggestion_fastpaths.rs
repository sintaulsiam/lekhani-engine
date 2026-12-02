use hashbrown::HashMap;

use super::PhoneticSuggestion;

impl PhoneticSuggestion {
    pub(super) fn try_fast_path(
        &mut self,
        term: &str,
        cache_key: &str,
        include_english: bool,
        candidate_memory: &HashMap<String, String>,
    ) -> Option<(Vec<String>, usize)> {
        // 1. Instant Fast-Path: Smart Typography, Punctuation & Vowel Signs (Zero Allocations)
        match term {
            ".." if self.config.auto_dari => {
                let mut cands = vec!["।".to_string()];
                if include_english {
                    cands.push("..".to_string());
                }
                return Some((cands, 0));
            }
            "--" => {
                let mut cands = vec!["—".to_string()];
                if include_english {
                    cands.push("--".to_string());
                }
                return Some((cands, 0));
            }
            "..." => {
                let mut cands = vec!["…".to_string()];
                if include_english {
                    cands.push("...".to_string());
                }
                return Some((cands, 0));
            }
            "* " => {
                let mut cands = vec!["• ".to_string()];
                if include_english {
                    cands.push("* ".to_string());
                }
                return Some((cands, 0));
            }
            "a" | "A" => {
                let mut cands = vec!["আ".to_string(), "া".to_string()];
                if include_english {
                    cands.push(term.to_string());
                }
                return Some((cands, 0));
            }
            "i" => {
                let mut cands = vec![
                    "ই".to_string(),
                    "ি".to_string(),
                    "ঈ".to_string(),
                    "ী".to_string(),
                ];
                if include_english {
                    cands.push(term.to_string());
                }
                return Some((cands, 0));
            }
            "I" => {
                let mut cands = vec![
                    "ঈ".to_string(),
                    "ী".to_string(),
                    "ই".to_string(),
                    "ি".to_string(),
                ];
                if include_english {
                    cands.push(term.to_string());
                }
                return Some((cands, 0));
            }
            "u" => {
                let mut cands = vec![
                    "উ".to_string(),
                    "ু".to_string(),
                    "ঊ".to_string(),
                    "ূ".to_string(),
                ];
                if include_english {
                    cands.push(term.to_string());
                }
                return Some((cands, 0));
            }
            "U" => {
                let mut cands = vec![
                    "ঊ".to_string(),
                    "ূ".to_string(),
                    "উ".to_string(),
                    "ু".to_string(),
                ];
                if include_english {
                    cands.push(term.to_string());
                }
                return Some((cands, 0));
            }
            "e" | "E" => {
                let mut cands = vec!["এ".to_string(), "ে".to_string()];
                if include_english {
                    cands.push(term.to_string());
                }
                return Some((cands, 0));
            }
            "o" | "O" => {
                let mut cands = vec!["ও".to_string(), "অ".to_string(), "ো".to_string()];
                if include_english {
                    cands.push(term.to_string());
                }
                return Some((cands, 0));
            }
            "rri" | "RRI" => {
                let mut cands = vec!["ঋ".to_string(), "ৃ".to_string()];
                if include_english {
                    cands.push(term.to_string());
                }
                return Some((cands, 0));
            }
            "oi" => {
                let mut cands = vec!["ওই".to_string(), "ঐ".to_string(), "ৈ".to_string()];
                if include_english {
                    cands.push(term.to_string());
                }
                return Some((cands, 0));
            }
            "OI" => {
                let mut cands = vec!["ঐ".to_string(), "ৈ".to_string(), "ওই".to_string()];
                if include_english {
                    cands.push(term.to_string());
                }
                return Some((cands, 0));
            }
            "ou" => {
                let mut cands = vec!["ঔ".to_string(), "ৌ".to_string(), "ওউ".to_string()];
                if include_english {
                    cands.push(term.to_string());
                }
                return Some((cands, 0));
            }
            "OU" => {
                let mut cands = vec!["ঔ".to_string(), "ৌ".to_string()];
                if include_english {
                    cands.push(term.to_string());
                }
                return Some((cands, 0));
            }
            _ => {}
        }

        if !self.is_reranking {
            if let Some((cached_cands, cached_feats, cached_chips)) = self.cache.get(cache_key) {
                self.last_computed_features = cached_feats.clone();
                self.last_computed_candidates = cached_cands.clone();
                self.last_lps_chips = cached_chips.clone();
                let selected_index = if let Some(fav) = candidate_memory
                    .get(term)
                    .or_else(|| candidate_memory.get(cache_key))
                {
                    cached_cands
                        .iter()
                        .position(|c| c == fav || c.contains(fav))
                        .unwrap_or(0)
                } else {
                    0
                };
                return Some((cached_cands.clone(), selected_index));
            }
        }

        // 2. Direct whole-term special matches (Math `=125*8`, Currency `#usd50`, Snippets `!shubhechha`, Exact Emojis `:smile:`, `:)`, `$$`, `*taka*`)
        if self.config.enable_dynamic_macros || !term.starts_with('!') {
            let literals = self.database.search_special_literals(term);
            if !literals.is_empty() {
                self.last_computed_features.clear();
                self.last_computed_candidates.clear();
                let mut cands = literals;
                if include_english && !cands.iter().any(|c| c == term) {
                    cands.push(term.to_string());
                }
                return Some((cands, 0));
            }
        }

        // 3. Live Snippet / Emoji / Symbol prefix autocompletion (e.g. "!sh", ":sm", "*t", ":bhalo")
        if (term.starts_with(':') || term.starts_with('*')) && term.len() >= 2 {
            let prefix_emojis = self.database.search_emojis_prefix(term, 8);
            if !prefix_emojis.is_empty() {
                self.last_computed_features.clear();
                self.last_computed_candidates.clear();
                let mut cands = prefix_emojis;
                if include_english && !cands.iter().any(|c| c == term) {
                    cands.push(term.to_string());
                }
                return Some((cands, 0));
            }
        }
        if self.config.enable_dynamic_macros && term.starts_with('!') && term.len() >= 2 {
            let prefix_snippets = self.database.search_snippets_prefix(term, 8);
            if !prefix_snippets.is_empty() {
                self.last_computed_features.clear();
                self.last_computed_candidates.clear();
                let mut cands = prefix_snippets;
                if include_english && !cands.iter().any(|c| c == term) {
                    cands.push(term.to_string());
                }
                return Some((cands, 0));
            }
        }
        None
    }
}
