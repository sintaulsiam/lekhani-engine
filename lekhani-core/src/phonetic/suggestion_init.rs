use std::sync::Arc;

use hashbrown::HashMap;
use lekhani_parser::{CompiledLayout, LekhaniParser};
use serde_json::Value;

use super::{
    probe_neural_predictor, probe_pragyan_engine, probe_seq2seq, probe_seq2seq_in_dir,
    PhoneticDatabase, PhoneticGrammar, PhoneticSuggestion, PhoneticSuggestionConfig, RankFeatures,
};

impl PhoneticSuggestion {
    /// Load or reload Seq2Seq weights (`seq2seq_transliterator_int8.bin` or `.bin`) from an explicit directory.
    pub fn load_seq2seq_from_dir(&mut self, dir: &std::path::Path) -> bool {
        if let Some((s2s, scratch)) = probe_seq2seq_in_dir(dir) {
            self.seq2seq = Some(s2s);
            self.seq2seq_scratch = Some(scratch);
            true
        } else {
            false
        }
    }

    /// Load the optional Pro Language Pack Transformer (`LKTR` v1) from an explicit file path.
    pub fn load_pro_transformer_from_path(&mut self, path: &std::path::Path) -> Result<(), String> {
        let model = lekhani_neural::TransformerTransliterator::from_file(path)?;
        let scratch = model.create_scratch();
        self.pro_transformer = Some(Arc::new(model));
        self.pro_transformer_scratch = Some(scratch);
        self.cache.clear();
        Ok(())
    }

    /// Unload the optional Pro Language Pack Transformer and fall back to bundled Seq2Seq.
    pub fn unload_pro_transformer(&mut self) {
        self.pro_transformer = None;
        self.pro_transformer_scratch = None;
        self.cache.clear();
    }

    /// Reuses the loaded INT8 Pro Transformer (if installed) or bundled Seq2Seq transducer
    /// for OOV/colloquial fallback (shared by Avro and LPS) without reloading weights.
    pub fn predict_seq2seq_oov(
        &mut self,
        latin: &str,
        reference: &str,
        max_results: usize,
    ) -> Vec<String> {
        if latin.len() < 3 || latin.len() > 16 || !latin.is_ascii() || max_results == 0 {
            return Vec::new();
        }
        // Prefer optional Pro Language Pack Transformer when installed.
        // Uses beam=4 (74.6% Top-4 recall on Dakshina) and prioritizes dictionary-verified words.
        if let (Some(tr), Some(tr_scratch)) = (
            self.pro_transformer.as_ref(),
            self.pro_transformer_scratch.as_mut(),
        ) {
            let beam_cands = tr.transliterate_beam(latin, 4, tr_scratch);
            if !beam_cands.is_empty() {
                let ref_chars = reference.chars().count();
                let mut verified: Vec<(String, u32, f32)> = Vec::with_capacity(beam_cands.len());
                let mut unverified: Vec<(String, f32)> = Vec::with_capacity(beam_cands.len());
                for (cand, score) in beam_cands {
                    let ok = reference.is_empty()
                        || (crate::phonetic::ranking::grapheme_edit_distance(reference, &cand)
                            <= 3
                            && cand.chars().count().abs_diff(ref_chars) <= 2);
                    if !ok {
                        continue;
                    }
                    if self.database.trie.contains_exact(&cand) {
                        let freq = self.database.get_frequency(&cand);
                        verified.push((cand, freq, score));
                    } else {
                        unverified.push((cand, score));
                    }
                }
                // Dictionary-verified beam candidates first, breaking ties by freq then beam score.
                verified.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.2.total_cmp(&a.2)));
                let mut out: Vec<String> = Vec::with_capacity(max_results);
                for (cand, _, _) in verified {
                    if out.len() >= max_results {
                        break;
                    }
                    if !out.contains(&cand) {
                        out.push(cand);
                    }
                }
                for (cand, _) in unverified {
                    if out.len() >= max_results {
                        break;
                    }
                    if !out.contains(&cand) {
                        out.push(cand);
                    }
                }
                if !out.is_empty() {
                    return out;
                }
            }
        }
        if latin.len() > 10 {
            return Vec::new();
        }
        let (Some(s2s), Some(scratch)) = (self.seq2seq.as_ref(), self.seq2seq_scratch.as_mut())
        else {
            return Vec::new();
        };
        let trie = &self.database.trie;
        let root_chars = &self.database.root_next_chars;
        let word_filter = |w: &str| trie.contains_exact(w);
        let next_chars = |p: &str| {
            if p.is_empty() && !root_chars.is_empty() {
                Some(root_chars.as_ref().clone())
            } else {
                Some(trie.get_next_chars(p))
            }
        };
        let mut s2s_cands = s2s.transliterate_constrained_with_next_chars(
            latin,
            1,
            scratch,
            None,
            Some(&word_filter),
            Some(&next_chars),
        );
        if s2s_cands.is_empty() && latin.len() <= 7 {
            s2s_cands = s2s.transliterate(latin, 1, scratch);
        }
        let ref_chars = reference.chars().count();
        let mut out = Vec::with_capacity(max_results.min(s2s_cands.len()));
        for cand in s2s_cands {
            if out.len() >= max_results {
                break;
            }
            if !reference.is_empty()
                && (crate::phonetic::ranking::grapheme_edit_distance(reference, &cand) > 2
                    || cand.chars().count().abs_diff(ref_chars) > 1)
            {
                continue;
            }
            if !out.contains(&cand) {
                out.push(cand);
            }
        }
        out
    }

    pub fn new() -> Self {
        let lm = lekhani_ai::LanguageModel::new();
        let mut sugg = Self {
            database: PhoneticDatabase::new(),
            phonetic_parser: Some(Arc::new(lekhani_parser::default_avro_parser())),
            cache: HashMap::new(),
            ai_context: lekhani_ai::ContextScorer::with_language_model(lm.clone()),
            ai_predictor: lekhani_ai::NextWordPredictor::with_language_model(lm.clone()),
            ai_decoder: lekhani_ai::BeamSearchDecoder::with_language_model(lm, 4),
            config: PhoneticSuggestionConfig::default(),
            neural_predictor: probe_neural_predictor(),
            pragyan_engine: probe_pragyan_engine(),
            seq2seq: None,
            seq2seq_scratch: None,
            pro_transformer: None,
            pro_transformer_scratch: None,
            cache_generation: 0,
            last_computed_features: Vec::new(),
            last_computed_candidates: Vec::new(),
            last_lps_chips: Vec::new(),
            is_reranking: false,
            last_neural_ctx_hash: 0,
            last_neural_predictions: Vec::new(),
        };
        // Lazy-probe seq2seq after struct is built (avoids startup cost if model absent)
        if let Some((s2s, scratch)) = probe_seq2seq() {
            sugg.seq2seq = Some(s2s);
            sugg.seq2seq_scratch = Some(scratch);
        }
        sugg.sync_pragyan_dictionary();
        sugg
    }

    pub fn set_neural_predictor(&mut self, predictor: Arc<lekhani_neural::NeuralContextPredictor>) {
        self.neural_predictor = Some(predictor);
        self.cache.clear();
    }

    pub fn with_neural_predictor(
        mut self,
        predictor: Arc<lekhani_neural::NeuralContextPredictor>,
    ) -> Self {
        self.neural_predictor = Some(predictor);
        self
    }

    pub fn set_pragyan_engine(&mut self, engine: Arc<crate::phonetic::pragyan::PragyanEngine>) {
        self.pragyan_engine = Some(engine);
        self.sync_pragyan_dictionary();
        self.cache.clear();
    }

    /// Loads `pragyan_unit_lm.bin` (Order-4 Joint Unit LM) from an explicit directory
    /// without duplicating `dictionary.bin` in memory (`suggest_scored_with_trie` reads `self.database.trie`).
    pub fn load_pragyan_from_dir(&mut self, dir: &std::path::Path) -> bool {
        let p_model = dir.join("pragyan_unit_lm.bin");
        if !p_model.is_file() {
            return false;
        }
        let Ok(engine) = crate::phonetic::pragyan::PragyanEngine::load_from_file(
            &p_model,
            Arc::new(hashbrown::HashSet::new()),
            Arc::new(hashbrown::HashSet::new()),
        ) else {
            return false;
        };
        self.pragyan_engine = Some(Arc::new(engine));
        self.cache.clear();
        true
    }

    /// Returns `true` when an ASCII phonetic buffer is too long or resembles keyboard mash /
    /// mixed alphanumeric text, so heavy beam/neural/fuzzy recovery should be skipped.
    pub fn is_likely_gibberish_or_too_long(input: &str) -> bool {
        const MAX_HEAVY_LEN: usize = 22;
        if input.len() > MAX_HEAVY_LEN {
            return true;
        }
        let mut has_alpha = false;
        let mut has_digit = false;
        let mut consonant_run = 0u8;
        for b in input.bytes() {
            if b.is_ascii_digit() {
                has_digit = true;
                consonant_run = 0;
            } else if b.is_ascii_alphabetic() {
                has_alpha = true;
                let low = b.to_ascii_lowercase();
                if matches!(low, b'a' | b'e' | b'i' | b'o' | b'u' | b'y') {
                    consonant_run = 0;
                } else {
                    consonant_run = consonant_run.saturating_add(1);
                    if consonant_run >= 8 {
                        return true;
                    }
                }
            } else {
                consonant_run = 0;
            }
        }
        has_alpha && has_digit
    }

    /// Runs the loaded Pragyan Order-4 Joint Unit LM directly against `self.database.trie`.
    pub fn predict_pragyan_candidates(
        &self,
        latin: &str,
        max_results: usize,
    ) -> Vec<(String, f64)> {
        if max_results == 0
            || latin.len() < 3
            || !latin.is_ascii()
            || Self::is_likely_gibberish_or_too_long(latin)
        {
            return Vec::new();
        }
        let Some(ref engine) = self.pragyan_engine else {
            return Vec::new();
        };
        let trie_opt = if !self.database.trie.is_empty() {
            Some(self.database.trie.as_ref())
        } else {
            None
        };
        engine
            .suggest_scored_with_trie(latin, crate::session::ShiftOrigin::AutoCapitalize, trie_opt)
            .into_iter()
            .take(max_results)
            .collect()
    }

    pub fn with_pragyan_engine(
        mut self,
        engine: Arc<crate::phonetic::pragyan::PragyanEngine>,
    ) -> Self {
        self.pragyan_engine = Some(engine);
        self.sync_pragyan_dictionary();
        self
    }

    pub fn sync_pragyan_dictionary(&mut self) {
        if let Some(ref mut engine) = self.pragyan_engine {
            let mut new_engine = (**engine).clone();
            new_engine.sync_dictionary(&self.database.trie);
            *engine = Arc::new(new_engine);
        }
    }

    pub fn load_from_dir<P: AsRef<std::path::Path>>(
        &mut self,
        dir: P,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let res = self.database.load_from_dir(dir);
        self.sync_pragyan_dictionary();
        self.cache.clear();
        res
    }

    pub fn load_from_dir_with_dict<P: AsRef<std::path::Path>>(
        &mut self,
        dir: P,
        dict_name: &str,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let res = self.database.load_from_dir_with_dict(dir, dict_name);
        self.sync_pragyan_dictionary();
        self.cache.clear();
        res
    }

    /// Check if a layout JSON structure contains valid phonetic patterns
    pub fn is_valid_phonetic_layout(layout_json: &Value) -> bool {
        let layout_obj = if let Some(l) = layout_json.get("layout") {
            l
        } else {
            layout_json
        };
        layout_obj.is_object() && layout_obj.get("patterns").is_some_and(|p| p.is_array())
    }

    pub fn with_layout(layout_json: &Value) -> Self {
        let layout_obj = if let Some(l) = layout_json.get("layout") {
            l
        } else {
            layout_json
        };
        let parser = if Self::is_valid_phonetic_layout(layout_json) {
            CompiledLayout::from_json(layout_obj)
                .ok()
                .map(|c| Arc::new(LekhaniParser::new(Arc::new(c))))
        } else {
            None
        };
        let lm = lekhani_ai::LanguageModel::new();
        let mut sugg = Self {
            database: PhoneticDatabase::new(),
            phonetic_parser: parser,
            cache: HashMap::new(),
            ai_context: lekhani_ai::ContextScorer::with_language_model(lm.clone()),
            ai_predictor: lekhani_ai::NextWordPredictor::with_language_model(lm.clone()),
            ai_decoder: lekhani_ai::BeamSearchDecoder::with_language_model(lm, 4),
            config: PhoneticSuggestionConfig::default(),
            neural_predictor: probe_neural_predictor(),
            pragyan_engine: probe_pragyan_engine(),
            seq2seq: None,
            seq2seq_scratch: None,
            pro_transformer: None,
            pro_transformer_scratch: None,
            cache_generation: 0,
            last_computed_features: Vec::new(),
            last_computed_candidates: Vec::new(),
            last_lps_chips: Vec::new(),
            is_reranking: false,
            last_neural_ctx_hash: 0,
            last_neural_predictions: Vec::new(),
        };
        if let Some((s2s, scratch)) = probe_seq2seq() {
            sugg.seq2seq = Some(s2s);
            sugg.seq2seq_scratch = Some(scratch);
        }
        sugg.sync_pragyan_dictionary();
        sugg
    }

    pub fn set_layout(&mut self, layout_json: &Value) -> bool {
        let layout_obj = if let Some(l) = layout_json.get("layout") {
            l
        } else {
            layout_json
        };
        if Self::is_valid_phonetic_layout(layout_json) {
            if let Ok(compiled) = CompiledLayout::from_json(layout_obj) {
                self.phonetic_parser = Some(Arc::new(LekhaniParser::new(Arc::new(compiled))));
                self.cache.clear();
                return true;
            }
        }
        false
    }

    pub fn update_config(&mut self, config: PhoneticSuggestionConfig) {
        self.config = config;
        self.cache.clear();
    }

    pub fn get_config(&self) -> PhoneticSuggestionConfig {
        self.config
    }

    /// Clear cached candidate suggestions
    pub fn clear_cache(&mut self) {
        self.cache.clear();
    }

    /// Releases ephemeral caches and optional heavy secondary models (Pragyan LM)
    /// under OS memory pressure (`onTrimMemory(TRIM_MEMORY_UI_HIDDEN)` / idle timeout).
    /// Call `load_pragyan_from_dir` lazily when re-entering active typing if needed.
    pub fn trim_caches(&mut self) {
        self.cache.clear();
        self.cache.shrink_to_fit();
        self.last_computed_features.clear();
        self.last_computed_features.shrink_to_fit();
        self.last_computed_candidates.clear();
        self.last_computed_candidates.shrink_to_fit();
        self.pragyan_engine = None;
    }

    pub fn get_last_computed_features(&self) -> &[RankFeatures] {
        &self.last_computed_features
    }

    pub fn get_last_computed_candidates(&self) -> &[String] {
        &self.last_computed_candidates
    }

    /// Returns the letter-level disambiguation chips computed from the most recent LPS parse.
    pub fn last_lps_chips(&self) -> &[lekhani_parser::lps::LpsLetterChip] {
        &self.last_lps_chips
    }

    /// Generates canonical exact LPS Latin form for given Bengali text (Section 12 exactness guarantee).
    pub fn exact_form(&self, text: &str) -> String {
        lekhani_parser::lps::exact(text)
    }

    /// Parses text directly through the LPS v1.0 engine, returning candidates and diagnostics.
    pub fn parse_lps(
        &self,
        text: &str,
    ) -> (
        Vec<lekhani_parser::lps::LpsCandidate>,
        Vec<lekhani_parser::lps::LpsWarning>,
    ) {
        lekhani_parser::lps::LpsEngine::new().parse(text)
    }

    pub fn dictionary_path(&self) -> Option<&std::path::Path> {
        self.database.dictionary_path.as_deref()
    }

    pub fn dictionary_hash(&self) -> Option<&str> {
        self.database.dictionary_hash.as_deref()
    }

    /// Transliterate directly using Avro phonetic rules
    pub fn convert_phonetic(&self, text: &str) -> String {
        if text.is_empty() {
            return String::new();
        }

        if text.contains('-') && text.len() >= 3 && text.split('-').all(|p| p.len() <= 2) {
            let parts: Vec<String> = text
                .split('-')
                .map(|part| match part {
                    "o" => "ও".to_string(),
                    "a" => "আ".to_string(),
                    "i" => "ই".to_string(),
                    "e" => "এ".to_string(),
                    "u" => "উ".to_string(),
                    _ if !part.is_empty() => {
                        if let Some(ref parser) = self.phonetic_parser {
                            parser.convert(part)
                        } else {
                            part.to_string()
                        }
                    }
                    _ => String::new(),
                })
                .collect();
            return parts.join("-");
        }

        if self.config.phonetic_grammar == PhoneticGrammar::Lps {
            let (cands, _) = lekhani_parser::lps::LpsEngine::new().parse(text);
            if let Some(first) = cands.first() {
                return first.text.clone();
            }
        }

        if let Some(ref parser) = self.phonetic_parser {
            return parser.convert(text);
        }
        text.to_string()
    }
}
