use hashbrown::HashMap;

use super::{AiProfile, PhoneticSuggestion, RankFeatures};
use crate::chars::BengaliCharExt;
use crate::phonetic::{fuzzy, morphology, reduplication};

impl PhoneticSuggestion {
    /// Backwards compatible suggest calling suggest_with_context without previous word
    pub fn suggest(
        &mut self,
        term: &str,
        include_english: bool,
        use_dictionary: bool,
        candidate_memory: &HashMap<String, String>,
    ) -> (Vec<String>, usize) {
        self.suggest_with_multi_context(
            term,
            &[],
            include_english,
            use_dictionary,
            candidate_memory,
        )
    }

    /// Convenience forwarder for single previous word context
    pub fn suggest_with_context(
        &mut self,
        term: &str,
        previous_word: Option<&str>,
        include_english: bool,
        use_dictionary: bool,
        candidate_memory: &HashMap<String, String>,
    ) -> (Vec<String>, usize) {
        if let Some(p) = previous_word {
            self.suggest_with_multi_context(
                term,
                &[p],
                include_english,
                use_dictionary,
                candidate_memory,
            )
        } else {
            self.suggest_with_multi_context(
                term,
                &[],
                include_english,
                use_dictionary,
                candidate_memory,
            )
        }
    }

    /// Score homophone pairs based on semantic preceding context using the statistical language model
    pub fn score_contextual_homophone(previous_word: Option<&str>, candidate: &str) -> i32 {
        let prev = match previous_word {
            Some(p) if !p.trim().is_empty() => p.trim(),
            _ => return 0,
        };

        static DEFAULT_LM: std::sync::OnceLock<lekhani_ai::LanguageModel> =
            std::sync::OnceLock::new();
        let lm = DEFAULT_LM.get_or_init(lekhani_ai::LanguageModel::new);

        let score = lm.score_candidate(None, Some(prev), candidate);
        if score > -0.5 {
            1200
        } else if score > -1.0 {
            1000
        } else if score > -2.0 {
            600
        } else if score > -3.0 {
            250
        } else {
            0
        }
    }

    /// Observe a committed word and preceding context to learn personalization and new vocabulary
    pub fn observe_committed(
        &mut self,
        previous_word: Option<&str>,
        committed_word: &str,
    ) -> Vec<String> {
        self.record_commit_feedback(previous_word, committed_word, None)
    }

    /// Record full commit feedback with a single write lock acquisition
    pub fn record_commit_feedback(
        &mut self,
        previous_word: Option<&str>,
        committed_word: &str,
        selection_override: Option<(&str, Option<RankFeatures>, Option<RankFeatures>)>,
    ) -> Vec<String> {
        if let Ok(mut l) = self.database.learner.write() {
            if let Some((buffer, chosen_f, rejected_f)) = selection_override {
                l.record_candidate_selection_direct(buffer, committed_word);
                if let (Some(chosen), Some(rejected)) = (chosen_f, rejected_f) {
                    l.update_rank_weights(&chosen, &rejected);
                }
            }
            if let Some(prev) = previous_word {
                l.observe_committed_pair(prev, committed_word);
            }
            l.observe_and_learn(committed_word, &self.database.trie)
        } else {
            Vec::new()
        }
    }

    /// Predict next probable Bengali words for zero-preedit state using the statistical language model
    pub fn suggest_next_words(&self, previous_word: &str) -> Vec<String> {
        let prev = previous_word.trim();
        if prev.is_empty() {
            return Vec::new();
        }

        self.suggest_next_words_with_context(&[prev])
    }

    /// Predict next words given multi-word sentence context (up to trigrams)
    pub fn suggest_next_words_with_context(&self, context: &[&str]) -> Vec<String> {
        if context.is_empty()
            || self.config.ai_profile == AiProfile::Off
            || !self.config.enable_phrase_prediction
        {
            return Vec::new();
        }
        let mut predictions = self.ai_predictor.predict_next_with_options(
            context,
            8,
            self.config.enable_phrase_prediction,
        );

        // Personalized user-learned continuations promotion
        if let Some(&last_word) = context.last() {
            let clean_last = last_word.trim_matches(|c: char| {
                c.is_ascii_punctuation() || c == '।' || c == '—' || c == ','
            });
            let user_conts = if let Ok(l) = self.database.learner.try_read() {
                l.get_top_user_continuations(clean_last, 4)
            } else {
                Vec::new()
            };
            for cont in user_conts.into_iter().rev() {
                if let Some(pos) = predictions.iter().position(|p| p == &cont) {
                    predictions.remove(pos);
                }
                predictions.insert(0, cont);
            }
        }

        // Instant Bengali Reduplication (দ্বিরুক্ত শব্দ) promotion
        if self.config.enable_reduplication {
            if let Some(&last_word) = context.last() {
                let clean_last = last_word.trim_matches(|c: char| {
                    c.is_ascii_punctuation() || c == '।' || c == '—' || c == ','
                });
                if reduplication::is_reduplicative_word(clean_last) {
                    let redup_str = clean_last.to_string();
                    if let Some(pos) = predictions.iter().position(|p| p == &redup_str) {
                        predictions.remove(pos);
                    }
                    predictions.insert(0, redup_str);
                }
            }
        }

        predictions.truncate(8);
        predictions
    }

    /// Transliterate a full phrase or sentence using global AI Beam Search sequence decoding
    pub fn transliterate_phrase_or_sentence(&mut self, text: &str) -> String {
        if text.is_empty() {
            return String::new();
        }

        // Tokenize by word while preserving delimiters
        let mut tokens = Vec::new();
        let mut cur_word = String::new();

        for ch in text.chars() {
            if ch.is_whitespace() {
                if !cur_word.is_empty() {
                    tokens.push((true, cur_word.clone()));
                    cur_word.clear();
                }
                tokens.push((false, ch.to_string()));
            } else {
                cur_word.push(ch);
            }
        }
        if !cur_word.is_empty() {
            tokens.push((true, cur_word));
        }

        let empty_memory = HashMap::new();
        let mut word_cands: Vec<Vec<String>> = Vec::new();
        let mut word_indices: Vec<usize> = Vec::new();
        let mut prev_words: Vec<String> = Vec::new();

        for (idx, (is_word, tok)) in tokens.iter().enumerate() {
            if *is_word {
                let ctx_refs: Vec<&str> = prev_words.iter().map(|s| s.as_str()).collect();
                let (cands, _) =
                    self.suggest_with_multi_context(tok, &ctx_refs, false, true, &empty_memory);
                if !cands.is_empty() {
                    prev_words.push(cands[0].clone());
                    word_cands.push(cands);
                } else {
                    let conv = self.convert_phonetic(tok);
                    prev_words.push(conv.clone());
                    word_cands.push(vec![conv]);
                }
                word_indices.push(idx);
            }
        }

        let optimal_path = if !word_cands.is_empty() {
            self.ai_decoder.decode(&word_cands)
        } else {
            Vec::new()
        };

        let mut result = String::with_capacity(text.len() * 2);
        let mut opt_idx = 0;

        for (is_word, tok) in tokens {
            if is_word {
                if let Some(decoded) = optimal_path.get(opt_idx) {
                    result.push_str(decoded);
                } else {
                    result.push_str(&self.convert_phonetic(&tok));
                }
                opt_idx += 1;
            } else {
                result.push_str(&tok);
            }
        }

        result
    }

    pub(super) fn add_suffixes(&self, middle: &str, _phonetic: &str) -> Vec<String> {
        let mut list = Vec::new();

        if middle.chars().count() > 2 {
            let has_whole_word_equiv = !self
                .database
                .suggest_phonetic_equivalences(middle, |k| self.convert_phonetic(k), 1)
                .is_empty()
                || self.database.lookup_skeleton(middle).any(|w| {
                    (w.ends_with("তা") || w.ends_with("তি") || w.ends_with("ন্তর"))
                        && (self.database.is_exact_dictionary_word(w)
                            || self.database.trie.contains_exact(w))
                });
            for (i, _) in middle.char_indices().skip(1) {
                // Suffix split point cannot cut strictly inside an atomic layout digraph
                if fuzzy::cuts_layout_digraph(middle, i) {
                    continue;
                }
                let suffix_key = &middle[i..];
                if has_whole_word_equiv && matches!(suffix_key, "ta" | "tar" | "ti" | "i" | "o") {
                    continue;
                }
                if suffix_key == "tar" && middle.to_ascii_lowercase().ends_with("antar") {
                    continue;
                }
                if suffix_key == "i" {
                    let direct_i = self.convert_phonetic(middle);
                    if self.database.is_exact_dictionary_word(&direct_i)
                        || self.database.trie.contains_exact(&direct_i)
                        || self.database.lookup_override(middle).is_some()
                    {
                        continue;
                    }
                }
                if suffix_key == "ta" {
                    let lower_mid = middle.to_ascii_lowercase();
                    if lower_mid.ends_with("ota")
                        || lower_mid.ends_with("ita")
                        || lower_mid.ends_with("nta")
                        || lower_mid.ends_with("sta")
                    {
                        continue;
                    }
                    let direct_ta = self.convert_phonetic(middle);
                    if self.database.is_exact_dictionary_word(&direct_ta)
                        || self.database.trie.contains_exact(&direct_ta)
                    {
                        continue;
                    }
                }
                if let Some(suffix) = self.database.find_suffix(suffix_key) {
                    let base_key = &middle[..i];
                    let mut base_candidates = Vec::new();
                    let mut has_verified_base = false;

                    if let Some(ac) = self.database.get_autocorrect_raw_filtered(
                        base_key,
                        self.config.enable_banglish_shorthand,
                    ) {
                        let conv = if ac.chars().any(|c| c.is_bengali()) {
                            ac
                        } else {
                            self.convert_phonetic(&ac)
                        };
                        if !conv.is_empty() && !base_candidates.contains(&conv) {
                            base_candidates.push(conv);
                            has_verified_base = true;
                        }
                    }

                    let base_phonetic = self.convert_phonetic(base_key);
                    let is_base_dict = self.database.is_exact_dictionary_word(&base_phonetic);
                    if is_base_dict {
                        has_verified_base = true;
                    }
                    let is_base_aa = base_phonetic.starts_with('আ');
                    let is_base_oo = base_phonetic.starts_with('ও');
                    let base_aa_tail = if is_base_aa {
                        base_phonetic['আ'.len_utf8()..].to_string()
                    } else {
                        String::new()
                    };
                    let base_oo_tail = if is_base_oo {
                        base_phonetic['ও'.len_utf8()..].to_string()
                    } else {
                        String::new()
                    };
                    if !base_candidates.contains(&base_phonetic) {
                        base_candidates.push(base_phonetic);
                    }

                    // Initial 'a' -> 'o' stem support for suffixed words (e.g. "anchal" in "anchale" -> "অঞ্চল" -> "অঞ্চলে")
                    let is_base_a_initial = base_key.len() >= 2
                        && (base_key.starts_with('a') || base_key.starts_with('A'))
                        && !base_key.starts_with("aa")
                        && !base_key.starts_with("Aa")
                        && !base_key.starts_with("aA")
                        && !base_key.starts_with("AA");

                    if is_base_a_initial {
                        let base_o_latin = format!("o{}", &base_key[1..]);
                        let conv_o = self.convert_phonetic(&base_o_latin);
                        if (self.database.is_exact_dictionary_word(&conv_o)
                            || self.database.trie.contains_exact(&conv_o))
                            && !base_candidates.contains(&conv_o)
                        {
                            base_candidates.push(conv_o);
                            has_verified_base = true;
                        }
                        if is_base_aa {
                            let conv_o_cand = format!("অ{}", base_aa_tail);
                            if (self.database.is_exact_dictionary_word(&conv_o_cand)
                                || self.database.trie.contains_exact(&conv_o_cand))
                                && !base_candidates.contains(&conv_o_cand)
                            {
                                base_candidates.push(conv_o_cand);
                                has_verified_base = true;
                            }
                        }
                    }

                    // Initial 'o' -> 'অ' stem support for suffixed words (e.g. "onchol" in "oncholke" -> "অঞ্চল" -> "অঞ্চলকে", "okkhorke" -> "অক্ষরকে")
                    let is_base_o_initial = base_key.len() >= 2
                        && (base_key.starts_with('o') || base_key.starts_with('O'))
                        && !base_key.starts_with("oo")
                        && !base_key.starts_with("Oo")
                        && !base_key.starts_with("oO")
                        && !base_key.starts_with("OO")
                        && !base_key.starts_with("oi")
                        && !base_key.starts_with("ou");

                    if is_base_o_initial {
                        let base_a_latin = format!("a{}", &base_key[1..]);
                        let conv_a = self.convert_phonetic(&base_a_latin);
                        if (self.database.is_exact_dictionary_word(&conv_a)
                            || self.database.trie.contains_exact(&conv_a))
                            && !base_candidates.contains(&conv_a)
                        {
                            base_candidates.push(conv_a.clone());
                            has_verified_base = true;
                        }
                        if conv_a.starts_with('আ') || conv_a.starts_with('এ') {
                            let p_len = if conv_a.starts_with('আ') {
                                'আ'.len_utf8()
                            } else {
                                'এ'.len_utf8()
                            };
                            let conv_a_o_cand = format!("অ{}", &conv_a[p_len..]);
                            if (self.database.is_exact_dictionary_word(&conv_a_o_cand)
                                || self.database.trie.contains_exact(&conv_a_o_cand))
                                && !base_candidates.contains(&conv_a_o_cand)
                            {
                                base_candidates.push(conv_a_o_cand);
                                has_verified_base = true;
                            }
                        }
                        if is_base_oo {
                            let conv_o_to_a = format!("অ{}", base_oo_tail);
                            if (self.database.is_exact_dictionary_word(&conv_o_to_a)
                                || self.database.trie.contains_exact(&conv_o_to_a))
                                && !base_candidates.contains(&conv_o_to_a)
                            {
                                base_candidates.push(conv_o_to_a);
                                has_verified_base = true;
                            }
                        }
                    }

                    // Supervised phonetic override stem support (e.g. "bristi" in "bristite" -> "বৃষ্টি")
                    if let Some(ov) = self.database.lookup_override(base_key) {
                        for (stem, _) in ov {
                            if !base_candidates.iter().any(|c| c == stem) {
                                base_candidates.push(stem.to_string());
                                has_verified_base = true;
                            }
                        }
                    }

                    // Apply stem-level sound-laws (e.g. "manush" in "manusher" -> "মানুষ")
                    // Permit fuzzy expansion if base is verified or >= 4 chars (covers common
                    // 4-letter Bengali stems: valo, bhai, maro, gelo, dhoro, etc.)
                    if has_verified_base || base_key.chars().count() >= 4 {
                        let is_bk_a = base_key.starts_with('a') || base_key.starts_with('A');
                        let is_bk_o = base_key.starts_with('o') || base_key.starts_with('O');
                        for fz in fuzzy::generate_phonetic_variants(base_key) {
                            let conv = self.convert_phonetic(&fz);
                            if self.database.is_exact_dictionary_word(&conv)
                                && !base_candidates.contains(&conv)
                            {
                                base_candidates.push(conv.clone());
                            }
                            if is_bk_a || is_bk_o {
                                if conv.starts_with('আ') {
                                    let o_cand = format!("অ{}", &conv['আ'.len_utf8()..]);
                                    if self.database.is_exact_dictionary_word(&o_cand)
                                        && !base_candidates.contains(&o_cand)
                                    {
                                        base_candidates.push(o_cand);
                                    }
                                } else if conv.starts_with('ও') {
                                    let o_cand = format!("অ{}", &conv['ও'.len_utf8()..]);
                                    if self.database.is_exact_dictionary_word(&o_cand)
                                        && !base_candidates.contains(&o_cand)
                                    {
                                        base_candidates.push(o_cand);
                                    }
                                }
                            }
                        }
                    }

                    let mut suffixes_to_try = vec![suffix];
                    if suffix_key == "ta" {
                        suffixes_to_try.push("তা");
                    } else if suffix_key == "ti" || suffix_key == "tee" || suffix_key == "Tee" {
                        suffixes_to_try.push("তি");
                    } else if suffix_key == "ey" {
                        if suffix == "ে" {
                            suffixes_to_try.push("েই");
                        } else {
                            suffixes_to_try.push("ে");
                        }
                    }

                    for base in &base_candidates {
                        for sfx in &suffixes_to_try {
                            let word = morphology::apply_sandhi_join(base, sfx);
                            if (self.database.is_exact_dictionary_word(&word)
                                || self.database.is_exact_dictionary_word(base))
                                && !list.iter().any(|item| item == &word)
                            {
                                list.push(word);
                            }
                        }
                    }

                    if suffix_key == "o" {
                        for base in &base_candidates {
                            if self.database.is_exact_dictionary_word(base)
                                && !list.iter().any(|item| item == base)
                            {
                                list.push(base.clone());
                            }
                        }
                    }
                }
            }
        }

        list
    }

    /// Decompose an inflected input into stem with supervised override + morphological suffix
    pub(super) fn decompose_stem_suffix_override(&self, middle: &str) -> Option<String> {
        if middle.chars().count() <= 3 {
            return None;
        }
        for (i, _) in middle.char_indices().skip(2) {
            if fuzzy::cuts_layout_digraph(middle, i) {
                continue;
            }
            let suffix_key = &middle[i..];
            if let Some(suffix) = self.database.find_suffix(suffix_key) {
                let base_key = &middle[..i];
                if let Some(ov) = self.database.lookup_override(base_key) {
                    for (stem, conf) in ov {
                        if conf >= 0.70 {
                            let joined = morphology::apply_sandhi_join(stem, suffix);
                            if self.database.is_exact_dictionary_word(&joined) {
                                return Some(joined);
                            }
                        }
                    }
                }
                if let Some(ac) = self
                    .database
                    .get_autocorrect_raw_filtered(base_key, self.config.enable_banglish_shorthand)
                {
                    let base_stem = if ac.chars().any(|c| c.is_bengali()) {
                        ac
                    } else {
                        self.convert_phonetic(&ac)
                    };
                    let joined = morphology::apply_sandhi_join(&base_stem, suffix);
                    if self.database.is_exact_dictionary_word(&joined) {
                        return Some(joined);
                    }
                }
                let base_bn = self.convert_phonetic(base_key);
                if self.database.is_exact_dictionary_word(&base_bn) {
                    let joined = morphology::apply_sandhi_join(&base_bn, suffix);
                    if self.database.is_exact_dictionary_word(&joined) {
                        return Some(joined);
                    }
                }
            }
        }
        None
    }

    pub(super) fn add_colloquial_verbs(&self, middle: &str) -> Vec<String> {
        let mut list = Vec::new();
        for &(suffix_key, expansions) in morphology::COLLOQUIAL_VERBAL_PATTERNS {
            if middle.ends_with(suffix_key) && middle.len() > suffix_key.len() {
                let stem_latin = &middle[..middle.len() - suffix_key.len()];
                if stem_latin.chars().count() >= 2 {
                    let stem_bn = self.convert_phonetic(stem_latin);
                    for &exp in expansions {
                        let combined = match stem_latin {
                            "jai" | "jawa" | "ja" => match exp {
                                "ছি" => "যাচ্ছি".to_string(),
                                "ছো" => "যাচ্ছ".to_string(),
                                "ছে" => "যাচ্ছে".to_string(),
                                "ছেন" => "যাচ্ছেন".to_string(),
                                "ছিলাম" => "যাচ্ছিলাম".to_string(),
                                "ছিলা" => "যাচ্ছিলা".to_string(),
                                "ছিল" => "যাচ্ছিল".to_string(),
                                "ছিলেন" => "যাচ্ছিলেন".to_string(),
                                "ব" => "যাব".to_string(),
                                "বা" => "যাবা".to_string(),
                                _ => format!("যা{}", exp),
                            },
                            "khai" | "khawa" | "kha" => match exp {
                                "ছি" => "খাচ্ছি".to_string(),
                                "ছো" => "খাচ্ছ".to_string(),
                                "ছে" => "খাচ্ছে".to_string(),
                                "ছেন" => "খাচ্ছেন".to_string(),
                                "ছিলাম" => "খাচ্ছিলাম".to_string(),
                                "ছিলা" => "খাচ্ছিলা".to_string(),
                                "ছিল" => "খাচ্ছিল".to_string(),
                                "ছিলেন" => "খাচ্ছিলেন".to_string(),
                                "ব" => "খাব".to_string(),
                                "বা" => "খাবা".to_string(),
                                _ => format!("খা{}", exp),
                            },
                            "de" | "di" => match exp {
                                "ছি" => "দিচ্ছি".to_string(),
                                "ছো" => "দিচ্ছ".to_string(),
                                "ছে" => "দিচ্ছে".to_string(),
                                "ছেন" => "দিচ্ছেন".to_string(),
                                "ছিলাম" => "দিচ্ছিলাম".to_string(),
                                "ছিল" => "দিচ্ছিল".to_string(),
                                "ব" => "দেব".to_string(),
                                _ => format!("দি{}", exp),
                            },
                            "ne" | "ni" => match exp {
                                "ছি" => "নিচ্ছি".to_string(),
                                "ছো" => "নিচ্ছ".to_string(),
                                "ছে" => "নিচ্ছে".to_string(),
                                "ছেন" => "নিচ্ছেন".to_string(),
                                "ছিলাম" => "নিচ্ছিলাম".to_string(),
                                "ছিল" => "নিচ্ছিল".to_string(),
                                "ব" => "নেব".to_string(),
                                _ => format!("নি{}", exp),
                            },
                            "ge" => match exp {
                                "ছি" => "গেছি".to_string(),
                                "েছি" => "গিয়েছি".to_string(),
                                "ছিলাম" => "গেছিলাম".to_string(),
                                "েছিলাম" => "গিয়েছিলাম".to_string(),
                                "ছিল" => "গেছিল".to_string(),
                                "েছিল" => "গিয়েছিল".to_string(),
                                _ => format!("গে{}", exp),
                            },
                            "bhab" | "vab" => match exp {
                                "ছি" | "চ্ছি" => "ভাবছি".to_string(),
                                "েছি" => "ভেবেছি".to_string(),
                                "ছিলাম" | "চ্ছিলাম" => "ভাবছিলাম".to_string(),
                                "েছিলাম" => "ভেবেছিলাম".to_string(),
                                "ব" => "ভাবব".to_string(),
                                _ => format!("ভাব{}", exp),
                            },
                            "bujh" => match exp {
                                "ছি" | "চ্ছি" => "বুঝছি".to_string(),
                                "েছি" => "বুঝেছি".to_string(),
                                "ছিলাম" | "চ্ছিলাম" => "বুঝছিলাম".to_string(),
                                "েছিলাম" => "বুঝেছিলাম".to_string(),
                                "ব" => "বুঝব".to_string(),
                                _ => format!("বুঝ{}", exp),
                            },
                            "ash" | "as" => match exp {
                                "ছি" | "চ্ছি" => "আসছি".to_string(),
                                "েছি" => "এসেছি".to_string(),
                                "ছিলাম" | "চ্ছিলাম" => "আসছিলাম".to_string(),
                                "েছিলাম" => "এসেছিলাম".to_string(),
                                "ব" => "আসব".to_string(),
                                _ => format!("আস{}", exp),
                            },
                            "bol" => match exp {
                                "ছি" | "চ্ছি" => "বলছি".to_string(),
                                "ছে" | "চ্ছে" => "বলছে".to_string(),
                                "ছো" | "চ্ছো" => "বলছো".to_string(),
                                "েছি" => "বলেছি".to_string(),
                                "ছিলাম" | "চ্ছিলাম" => "বলছিলাম".to_string(),
                                "েছিলাম" => "বলেছিলাম".to_string(),
                                "ছিল" | "চ্ছিল" => "বলছিল".to_string(),
                                "েছিল" => "বলেছিল".to_string(),
                                "ছেন" | "চ্ছেন" => "বলছেন".to_string(),
                                "েছেন" => "বলেছেন".to_string(),
                                "ব" => "বলব".to_string(),
                                _ => format!("বল{}", exp),
                            },
                            "kor" => match exp {
                                "ছি" | "চ্ছি" => "করছি".to_string(),
                                "ছে" | "চ্ছে" => "করছে".to_string(),
                                "ছো" | "চ্ছো" => "করছো".to_string(),
                                "েছি" => "করেছি".to_string(),
                                "ছিলাম" | "চ্ছিলাম" => "করছিলাম".to_string(),
                                "েছিলাম" => "করেছিলাম".to_string(),
                                "ছিল" | "চ্ছিল" => "করছিল".to_string(),
                                "েছিল" => "করেছিল".to_string(),
                                "ছিলা" | "চ্ছিলা" => "করছিলা".to_string(),
                                "েছিলা" => "করেছিলা".to_string(),
                                "ছেন" | "চ্ছেন" => "করছেন".to_string(),
                                "েছেন" => "করেছেন".to_string(),
                                "ব" => "করব".to_string(),
                                "বা" => "করবা".to_string(),
                                _ => format!("কর{}", exp),
                            },
                            "dekh" | "dek" => match exp {
                                "ছি" => "দেখছি".to_string(),
                                "েছি" => "দেখেছি".to_string(),
                                "ছিলাম" => "দেখছিলাম".to_string(),
                                "েছিলাম" => "দেখেছিলাম".to_string(),
                                "ব" => "দেখব".to_string(),
                                _ => format!("দেখ{}", exp),
                            },
                            "shun" | "sun" => match exp {
                                "ছি" => "শুনছি".to_string(),
                                "েছি" => "শুনেছি".to_string(),
                                "ছিলাম" => "শুনছিলাম".to_string(),
                                "েছিলাম" => "শুনেছিলাম".to_string(),
                                "ব" => "শুনব".to_string(),
                                _ => format!("শুন{}", exp),
                            },
                            _ => format!("{}{}", stem_bn, exp),
                        };
                        if !list.contains(&combined) {
                            list.push(combined);
                        }
                    }
                }
            }
        }
        list
    }
}
