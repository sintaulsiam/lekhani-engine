//! Phonetic Suggestion Generation Engine

use hashbrown::HashMap;
use lekhani_parser::LekhaniParser;

use super::database::PhoneticDatabase;
use super::ranking::{extract_candidate_features, CandidateContext, RankFeatures};
use crate::chars::BengaliCharExt;

use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CandidateSource {
    PhoneticOverride,
    Autocorrect,
    Loanword,
    ExactDictionary,
    FuzzySoundLaw,
    MorphologicalInflection,
    TriePrefixAutocomplete,
    DirectTransliteration,
    TypoFallback,
    EmojiKeyword,
    CodeShield,
    SegmentedLattice,
    PragyanBeam,
    LpsLattice,
    NeuralTransducer,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhoneticGrammar {
    #[default]
    AvroClassic,
    Lps,
}

#[derive(Debug, Clone)]
pub struct CandidateHypothesis {
    pub text: String,
    pub source: CandidateSource,
    pub initial_boost: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AiProfile {
    #[default]
    Balanced,
    Lite,
    Off,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PhoneticSuggestionConfig {
    pub ai_profile: AiProfile,
    pub use_dictionary: bool,
    pub include_english: bool,
    pub enable_code_shield: bool,
    pub enable_word_segmentation: bool,
    pub enable_colloquial_dialects: bool,
    pub enable_banglish_shorthand: bool,
    pub enable_reduplication: bool,
    pub enable_phrase_prediction: bool,
    pub enable_dynamic_macros: bool,
    pub auto_dari: bool,
    pub enable_bilingual_clitic: bool,
    pub strict_avro_mode: bool,
    pub enable_pragyan: bool,
    pub phonetic_grammar: PhoneticGrammar,
}

impl Default for PhoneticSuggestionConfig {
    fn default() -> Self {
        Self {
            ai_profile: AiProfile::default(),
            use_dictionary: true,
            include_english: true,
            enable_code_shield: false,
            enable_word_segmentation: false,
            enable_colloquial_dialects: true,
            enable_banglish_shorthand: true,
            enable_reduplication: true,
            enable_phrase_prediction: true,
            enable_dynamic_macros: true,
            auto_dari: true,
            enable_bilingual_clitic: true,
            strict_avro_mode: false,
            enable_pragyan: true,
            phonetic_grammar: PhoneticGrammar::default(),
        }
    }
}

pub type CachedSuggestion = (
    Vec<String>,
    Vec<RankFeatures>,
    Vec<lekhani_parser::lps::LpsLetterChip>,
);

#[derive(Clone)]
pub struct PhoneticSuggestion {
    pub database: PhoneticDatabase,
    phonetic_parser: Option<Arc<LekhaniParser>>,
    cache: HashMap<String, CachedSuggestion>,
    pub ai_context: lekhani_ai::ContextScorer,
    pub ai_predictor: lekhani_ai::NextWordPredictor,
    pub ai_decoder: lekhani_ai::BeamSearchDecoder,
    pub config: PhoneticSuggestionConfig,
    pub neural_predictor: Option<Arc<lekhani_neural::NeuralContextPredictor>>,
    pub pragyan_engine: Option<Arc<crate::phonetic::pragyan::PragyanEngine>>,
    /// Seq2Seq character-level transliterator safety net (INT8 or F32)
    pub seq2seq: Option<Arc<lekhani_neural::Seq2SeqModel>>,
    /// Pre-allocated inference buffers for seq2seq (avoids per-call heap allocation)
    seq2seq_scratch: Option<lekhani_neural::InferenceScratch>,
    /// Optional Pro Language Pack INT8 char-level Transformer (`LKTR` v1).
    pub pro_transformer: Option<Arc<lekhani_neural::TransformerTransliterator>>,
    /// Pre-allocated KV-cache workspace for `pro_transformer`.
    pro_transformer_scratch: Option<lekhani_neural::TransformerScratch>,
    /// Generation number mirroring database.generation. When they diverge the
    /// local cache is stale and must be cleared before the next lookup.
    cache_generation: u64,
    /// Features computed for the most recently ranked candidates
    last_computed_features: Vec<RankFeatures>,
    /// Candidates computed for the most recently ranked candidates
    last_computed_candidates: Vec<String>,
    /// Letter chips computed from the most recent LPS parse
    pub last_lps_chips: Vec<lekhani_parser::lps::LpsLetterChip>,
    /// Prevents recursion during internal calls from compound splitter or reranker
    pub is_reranking: bool,
    /// Cached FNV-1a hash of the context used for `last_neural_predictions`
    last_neural_ctx_hash: u64,
    /// Cached GRU neural predictions for `last_neural_ctx_hash` (avoids re-running GRU on every keystroke of a word)
    last_neural_predictions: Vec<lekhani_neural::NeuralCandidate>,
}

fn probe_neural_predictor() -> Option<Arc<lekhani_neural::NeuralContextPredictor>> {
    let mut candidate_dirs: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(env_dir) = std::env::var("LEKHANI_MODELS_DIR") {
        candidate_dirs.push(std::path::PathBuf::from(env_dir));
    }
    candidate_dirs.extend([
        std::path::PathBuf::from("data/dictionaries"),
        std::path::PathBuf::from("../data/dictionaries"),
        std::path::PathBuf::from("../../data/dictionaries"),
        std::path::PathBuf::from("/usr/local/share/lekhani/dictionaries"),
        std::path::PathBuf::from("/usr/share/lekhani/dictionaries"),
    ]);

    for dir in &candidate_dirs {
        let p_model = dir.join("bengali_gru_v2.bin");
        let p_vocab = dir.join("bengali_vocab_v2.json");
        if p_model.exists() && p_vocab.exists() {
            if let (Ok(model), Ok(vocab)) = (
                lekhani_neural::MicroGruModel::load_binary(&p_model),
                lekhani_neural::BpeVocabulary::load_json(&p_vocab),
            ) {
                if model.vocab_size() == vocab.len() {
                    if let Ok(pred) = lekhani_neural::NeuralContextPredictor::try_new(
                        Arc::new(model),
                        Arc::new(vocab),
                    ) {
                        return Some(Arc::new(pred));
                    }
                }
            }
        }
    }
    None
}

fn probe_pragyan_engine() -> Option<Arc<crate::phonetic::pragyan::PragyanEngine>> {
    crate::phonetic::pragyan::PragyanEngine::probe()
}

fn probe_seq2seq_in_dir(
    dir: &std::path::Path,
) -> Option<(
    Arc<lekhani_neural::Seq2SeqModel>,
    lekhani_neural::InferenceScratch,
)> {
    for filename in [
        "seq2seq_transliterator_int8.bin",
        "seq2seq_transliterator.bin",
    ] {
        let p = dir.join(filename);
        if p.exists() {
            if let Ok(model) = lekhani_neural::Seq2SeqModel::load(&p) {
                let scratch = model.create_scratch();
                return Some((Arc::new(model), scratch));
            }
        }
    }
    None
}

fn probe_seq2seq() -> Option<(
    Arc<lekhani_neural::Seq2SeqModel>,
    lekhani_neural::InferenceScratch,
)> {
    let mut candidate_dirs: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(env_dir) = std::env::var("LEKHANI_MODELS_DIR") {
        candidate_dirs.push(std::path::PathBuf::from(env_dir));
    }
    candidate_dirs.extend([
        std::path::PathBuf::from("data/dictionaries"),
        std::path::PathBuf::from("../data/dictionaries"),
        std::path::PathBuf::from("../../data/dictionaries"),
        std::path::PathBuf::from("/usr/local/share/lekhani/dictionaries"),
        std::path::PathBuf::from("/usr/share/lekhani/dictionaries"),
    ]);
    for dir in &candidate_dirs {
        if let Some(found) = probe_seq2seq_in_dir(dir) {
            return Some(found);
        }
    }
    None
}

impl std::fmt::Debug for PhoneticSuggestion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PhoneticSuggestion")
            .field("database", &self.database)
            .field("has_parser", &self.phonetic_parser.is_some())
            .field("cache", &self.cache)
            .finish()
    }
}

pub use super::text_utils::{
    fix_chandra_bindu_position, is_atomic_cv_syllable, normalize_chandra_latin, split_word_punct,
};

impl Default for PhoneticSuggestion {
    fn default() -> Self {
        Self::new()
    }
}

impl PhoneticSuggestion {
    /// Generate ranked candidates for typed term with multi-token preceding context
    pub fn suggest_with_multi_context(
        &mut self,
        term: &str,
        context: &[&str],
        include_english: bool,
        use_dictionary: bool,
        candidate_memory: &HashMap<String, String>,
    ) -> (Vec<String>, usize) {
        self.suggest_with_multi_context_bidirectional(
            term,
            context,
            None,
            include_english,
            use_dictionary,
            candidate_memory,
        )
    }

    /// Generate ranked candidates for typed term with bidirectional context (preceding + optional following word)
    pub fn suggest_with_multi_context_bidirectional(
        &mut self,
        term: &str,
        context: &[&str],
        right_word: Option<&str>,
        include_english: bool,
        use_dictionary: bool,
        candidate_memory: &HashMap<String, String>,
    ) -> (Vec<String>, usize) {
        if term.is_empty() {
            return (Vec::new(), 0);
        }

        self.last_lps_chips.clear();

        // Invalidate stale cache if the database was mutated since our last call.
        // One relaxed atomic load per keystroke — no mutex, no contention.
        let db_gen = self
            .database
            .generation
            .load(std::sync::atomic::Ordering::Relaxed);
        if db_gen != self.cache_generation {
            self.cache.clear();
            self.cache_generation = db_gen;
        }

        // Fast Memoization Cache check (avoid context.join allocation when context is empty)
        let cfg_mask = (self.config.enable_code_shield as u32)
            | ((self.config.enable_word_segmentation as u32) << 1)
            | ((self.config.enable_colloquial_dialects as u32) << 2)
            | ((self.config.enable_banglish_shorthand as u32) << 3)
            | ((self.config.enable_dynamic_macros as u32) << 4)
            | ((self.config.strict_avro_mode as u32) << 5)
            | (((self.config.phonetic_grammar as u32) & 0x3) << 6);

        let mut ctx_hash: u64 = 0;
        let cache_key = if context.is_empty() {
            format!(
                "{}:{}:{}:{}",
                term, include_english, use_dictionary, cfg_mask
            )
        } else {
            ctx_hash = 0xcbf29ce484222325;
            for w in context {
                for b in w.as_bytes() {
                    ctx_hash ^= *b as u64;
                    ctx_hash = ctx_hash.wrapping_mul(0x100000001b3);
                }
                ctx_hash ^= 0xff;
                ctx_hash = ctx_hash.wrapping_mul(0x100000001b3);
            }
            format!(
                "{}:{:016x}:{}:{}:{}",
                term, ctx_hash, include_english, use_dictionary, cfg_mask
            )
        };
        if let Some(hit) = self.try_fast_path(term, &cache_key, include_english, candidate_memory) {
            return hit;
        }

        // In LPS mode, explicit escapes (\e, \u{...}, \w, \z), hard joins (+), and splits (-)
        // represent unambiguous user intent and must not be mangled by split_word_punct or AI/fuzzy overrides.
        if self.config.phonetic_grammar == PhoneticGrammar::Lps
            && (term.contains('\\') || term.contains('+') || term.contains('-'))
            && !term.contains("://")
            && !term.starts_with("www.")
            && !term.contains('@')
        {
            let (lps_cands, _) = lekhani_parser::lps::LpsEngine::new().parse(term);
            if !lps_cands.is_empty() {
                self.last_lps_chips = lps_cands[0].chips.clone();
                let mut seen_out = hashbrown::HashSet::new();
                let out: Vec<String> = lps_cands
                    .into_iter()
                    .map(|c| c.text)
                    .filter(|t| !t.is_empty() && seen_out.insert(t.clone()))
                    .take(10)
                    .collect();
                if !out.is_empty() {
                    self.last_computed_candidates = out.clone();
                    return (out, 0);
                }
            }
        }

        let (pre, mut middle_raw, mut post) = split_word_punct(term);
        // In LPS, trailing apostrophes (t'', s', n', r') and '+' (k+, jhot'+) are phonetic operators, not punctuation.
        if self.config.phonetic_grammar == PhoneticGrammar::Lps
            && !middle_raw.is_empty()
            && (post.starts_with('\'') || post.starts_with('+'))
        {
            let op_len = post
                .bytes()
                .take_while(|&b| b == b'\'' || b == b'+')
                .count();
            let combined_end = pre.len() + middle_raw.len() + op_len;
            middle_raw = &term[pre.len()..combined_end];
            post = &post[op_len..];
        }
        let middle_norm = if middle_raw.contains('^') {
            normalize_chandra_latin(middle_raw)
        } else {
            middle_raw.to_string()
        };
        let middle = middle_norm.as_str();

        if middle.is_empty() {
            self.last_computed_features.clear();
            self.last_computed_candidates.clear();
            let lonely = format!(
                "{}{}{}",
                self.convert_phonetic(pre),
                self.convert_phonetic(middle),
                self.convert_phonetic(post)
            );
            return (vec![lonely], 0);
        }

        let phonetic = self.convert_phonetic(middle);
        let mut raw_candidates: Vec<CandidateHypothesis> = Vec::with_capacity(32);
        let mut seen = hashbrown::HashSet::new();

        let add_cand = |mut text: String,
                        source: CandidateSource,
                        initial_boost: i32,
                        raw_candidates: &mut Vec<CandidateHypothesis>,
                        seen: &mut hashbrown::HashSet<String>| {
            text = fix_chandra_bindu_position(&text);
            if !text.is_empty() {
                if seen.insert(text.clone()) {
                    raw_candidates.push(CandidateHypothesis {
                        text,
                        source,
                        initial_boost,
                    });
                } else if source == CandidateSource::Autocorrect
                    || source == CandidateSource::PhoneticOverride
                    || source == CandidateSource::MorphologicalInflection
                    || source == CandidateSource::ExactDictionary
                    || source == CandidateSource::PragyanBeam
                    || source == CandidateSource::NeuralTransducer
                {
                    if let Some(existing) = raw_candidates.iter_mut().find(|c| c.text == text) {
                        let can_upgrade = match source {
                            CandidateSource::Autocorrect | CandidateSource::PhoneticOverride => {
                                true
                            }
                            _ => matches!(
                                existing.source,
                                CandidateSource::DirectTransliteration
                                    | CandidateSource::TypoFallback
                                    | CandidateSource::PragyanBeam
                                    | CandidateSource::NeuralTransducer
                                    | CandidateSource::FuzzySoundLaw
                            ),
                        };
                        if can_upgrade {
                            if matches!(
                                source,
                                CandidateSource::Autocorrect | CandidateSource::PhoneticOverride
                            ) || (source == CandidateSource::MorphologicalInflection
                                && (existing.source == CandidateSource::PragyanBeam
                                    || existing.source == CandidateSource::NeuralTransducer
                                    || existing.source == CandidateSource::FuzzySoundLaw))
                            {
                                existing.source = source;
                                existing.initial_boost = existing.initial_boost.max(initial_boost);
                            } else if initial_boost > existing.initial_boost {
                                existing.source = source;
                                existing.initial_boost = initial_boost;
                            }
                        }
                    }
                }
            }
        };

        // 3b. Developer Code-Mixing Shield (e.g. "onClick", "user_id", "--help", "const", "https://...", "CCA")
        let is_tech_acronym = crate::bilingual::is_common_tech_acronym(term);

        let is_code = if self.config.enable_code_shield {
            (super::code_shield::is_code_token(term)
                || super::code_shield::is_code_token(middle)
                || is_tech_acronym)
                && !self.database.is_exact_dictionary_word(&phonetic)
                && !is_atomic_cv_syllable(&phonetic)
        } else if is_tech_acronym {
            !self.database.is_exact_dictionary_word(&phonetic) && !is_atomic_cv_syllable(&phonetic)
        } else {
            false
        };
        if is_code {
            add_cand(
                term.to_string(),
                CandidateSource::CodeShield,
                30000,
                &mut raw_candidates,
                &mut seen,
            );
        }

        // 3a. Pragyan Statistical Phonetic Decoding (Mode 2: Smart Adaptive)
        // Confidence gate: skip the Order-4 beam when deterministic Avro already produced an
        // unambiguous, high-frequency dictionary word (cuts p50 latency ~2-3x with negligible recall loss).
        let phonetic_freq = if self.database.is_exact_dictionary_word(&phonetic) {
            self.database.get_frequency(&phonetic)
        } else {
            0
        };
        let has_ambig_override = self
            .database
            .lookup_override(middle)
            .is_some_and(|ov| ov.len() > 1);
        let skip_pragyan_fastpath = phonetic_freq >= 2000 && !has_ambig_override;
        let explicit_trailing_o = middle.ends_with('o') || middle.ends_with('O');
        let skip_heavy_recovery = Self::is_likely_gibberish_or_too_long(middle);
        if !self.config.strict_avro_mode
            && self.config.enable_pragyan
            && !is_code
            && !skip_heavy_recovery
            && !skip_pragyan_fastpath
        {
            if let Some(ref engine) = self.pragyan_engine {
                let trie_opt = if !self.database.trie.is_empty() {
                    Some(self.database.trie.as_ref())
                } else {
                    None
                };
                let pragyan_cands = engine.suggest_scored_with_trie(
                    middle,
                    crate::session::ShiftOrigin::AutoCapitalize,
                    trie_opt,
                );
                let top_pragyan_score = pragyan_cands.first().map(|(_, s)| *s).unwrap_or(0.0);
                // When deterministic Avro is OOV, trust the Order-4 Pragyan beam strongly (parity with LPS);
                // when deterministic Avro is already a valid dict word, keep muscle-memory conservative.
                let base_boost = if phonetic_freq == 0 { 6600 } else { 5500 };
                let score_scale = if phonetic_freq == 0 { 800.0 } else { 400.0 };
                for (cand, p_score) in pragyan_cands.into_iter().take(6) {
                    let delta =
                        ((p_score - top_pragyan_score) * score_scale).clamp(-4000.0, 0.0) as i32;
                    let boost = base_boost + delta;
                    if cand.ends_with('ও') && cand.chars().count() >= 4 {
                        let stripped = &cand[..cand.len() - 'ও'.len_utf8()];
                        if self.database.is_exact_dictionary_word(stripped) {
                            let stripped_boost = if explicit_trailing_o {
                                boost - 100
                            } else {
                                boost + 200
                            };
                            add_cand(
                                stripped.to_string(),
                                CandidateSource::PragyanBeam,
                                stripped_boost,
                                &mut raw_candidates,
                                &mut seen,
                            );
                        }
                    }
                    add_cand(
                        cand,
                        CandidateSource::PragyanBeam,
                        boost,
                        &mut raw_candidates,
                        &mut seen,
                    );
                }
            }
        }

        // 3a-2.5. O(1) Phonetic Skeleton Dictionary Recovery (with English loanword relaxation)
        if !self.config.strict_avro_mode && !is_code && !skip_heavy_recovery && middle.len() >= 4 {
            let g_len =
                unicode_segmentation::UnicodeSegmentation::graphemes(phonetic.as_str(), true)
                    .count();
            let max_ed = if g_len >= 5 { 2 } else { 1 };
            let skel_hits = self.database.lookup_skeleton_relaxed(middle);
            for (idx, word) in skel_hits.into_iter().enumerate() {
                if super::ranking::grapheme_edit_distance(&phonetic, word) > max_ed {
                    continue;
                }
                let boost = 2400 - (idx as i32 * 120);
                add_cand(
                    word.to_string(),
                    CandidateSource::FuzzySoundLaw,
                    boost,
                    &mut raw_candidates,
                    &mut seen,
                );
            }
        }

        // 3a-3. Lexicon-Constrained Neural Transducer (Seq2Seq)
        let primary_in_dict = self.database.is_exact_dictionary_word(&phonetic);
        // 3a-2.8. O(N) Damerau-Levenshtein adjacent-transposition & dropped-char override recovery
        // (e.g. "bhlao" -> "bhalo" -> "ভালো", "krote" -> "korte" -> "করতে", "jnte" -> "jante" -> "জানতে").
        // Strictly gated on OOV primary without an existing override so valid typing pays zero cost.
        if !self.config.strict_avro_mode
            && !is_code
            && !skip_heavy_recovery
            && !primary_in_dict
            && middle.is_ascii()
            && middle.len() >= 4
            && middle.len() <= 14
            && self.database.lookup_override(middle).is_none()
        {
            let lower_bytes = middle.to_ascii_lowercase().into_bytes();
            let mut best_typo: Option<(String, f32, u32)> = None;
            let consider_probe_with_floor =
                |probe: &str, dict_floor: f32, best: &mut Option<(String, f32, u32)>| {
                    if let Some((bn, _)) = PhoneticDatabase::get_bilingual_loanword(probe) {
                        let freq = self.database.get_frequency(bn);
                        let conf = 0.95f32;
                        let better = best
                            .as_ref()
                            .is_none_or(|(_, bc, bf)| (conf, freq) > (*bc, *bf));
                        if better {
                            *best = Some((bn.to_string(), conf, freq));
                        }
                        return;
                    }
                    if let Some(ov) = self.database.lookup_override(probe) {
                        if let Some((word, conf)) = ov.first() {
                            let min_conf = if self.database.is_exact_dictionary_word(word) {
                                dict_floor
                            } else {
                                0.85
                            };
                            if conf >= min_conf {
                                let freq = self.database.get_frequency(word);
                                let better = best
                                    .as_ref()
                                    .is_none_or(|(_, bc, bf)| (conf, freq) > (*bc, *bf));
                                if better {
                                    *best = Some((word.to_string(), conf, freq));
                                }
                            }
                        }
                    }
                };
            let consider_probe = |probe: &str, best: &mut Option<(String, f32, u32)>| {
                consider_probe_with_floor(probe, 0.70, best);
            };

            let mut swap_buf = lower_bytes.clone();
            for i in 0..swap_buf.len().saturating_sub(1) {
                if swap_buf[i] == swap_buf[i + 1] {
                    continue;
                }
                swap_buf.swap(i, i + 1);
                if let Ok(s) = std::str::from_utf8(&swap_buf) {
                    consider_probe(s, &mut best_typo);
                }
                swap_buf.swap(i, i + 1);
            }

            if best_typo.is_none() {
                let mut ins_buf = String::with_capacity(lower_bytes.len() + 1);
                for &ins_ch in b"ahy" {
                    for pos in 1..lower_bytes.len() {
                        ins_buf.clear();
                        if let (Ok(left), Ok(right)) = (
                            std::str::from_utf8(&lower_bytes[..pos]),
                            std::str::from_utf8(&lower_bytes[pos..]),
                        ) {
                            ins_buf.push_str(left);
                            ins_buf.push(ins_ch as char);
                            ins_buf.push_str(right);
                            consider_probe(&ins_buf, &mut best_typo);
                        }
                    }
                }
            }

            // English-spelling equivalence probes for loanwords typed phonetically
            // (e.g. "konsert" -> "concert", "senter" -> "center", "meting" -> "meeting",
            // "vidio" -> "video", "fon" -> "phone").
            if best_typo.is_none() {
                let lower_str = std::str::from_utf8(&lower_bytes).unwrap_or("");
                let mut variants: Vec<String> = Vec::with_capacity(16);
                let mut push_variant = |v: String| {
                    if !v.is_empty() && v != lower_str && !variants.contains(&v) {
                        variants.push(v);
                    }
                };
                if lower_str.contains('k') {
                    push_variant(lower_str.replace('k', "c"));
                }
                if lower_str.contains('s') {
                    push_variant(lower_str.replacen('s', "c", 1));
                    if lower_str.contains('k') {
                        let kc = lower_str.replace('k', "c");
                        push_variant(kc.replacen('s', "c", 1));
                        push_variant(kc.replace('s', "c"));
                    }
                }
                if lower_str.contains('f') {
                    let fph = lower_str.replacen('f', "ph", 1);
                    push_variant(fph.clone());
                    if !fph.ends_with('e') {
                        push_variant(format!("{}e", fph));
                    }
                }
                if lower_str.contains('z') {
                    push_variant(lower_str.replace('z', "s"));
                }
                // Trailing silent 'e' for English loanwords (e.g. "mobil" -> "mobile", "onlin" -> "online").
                if let Some(last) = lower_str.as_bytes().last() {
                    if !matches!(last, b'a' | b'e' | b'i' | b'o' | b'u' | b'y') {
                        push_variant(format!("{}e", lower_str));
                    }
                }
                // Single-vowel doubling ("meting" -> "meeting", "scool" already handled, "fod" -> "food").
                let vbytes = lower_str.as_bytes();
                for i in 1..vbytes.len().saturating_sub(1) {
                    if matches!(vbytes[i], b'e' | b'o')
                        && vbytes[i - 1] != vbytes[i]
                        && vbytes[i + 1] != vbytes[i]
                    {
                        let mut dbl = String::with_capacity(lower_str.len() + 1);
                        dbl.push_str(&lower_str[..=i]);
                        dbl.push(vbytes[i] as char);
                        dbl.push_str(&lower_str[i + 1..]);
                        push_variant(dbl);
                    }
                }
                // High-confidence single vowel substitution ("vidio" -> "video").
                let mut best_strict: Option<(String, f32, u32)> = None;
                for v in &variants {
                    consider_probe_with_floor(v, 0.50, &mut best_typo);
                }
                if best_typo.is_none() {
                    for i in 1..vbytes.len().saturating_sub(1) {
                        let repl: &[u8] = match vbytes[i] {
                            b'i' => b"e",
                            b'e' => b"ai",
                            b'a' => b"e",
                            b'u' => b"o",
                            _ => continue,
                        };
                        for &r in repl {
                            let mut sw = lower_bytes.clone();
                            sw[i] = r;
                            if let Ok(s) = std::str::from_utf8(&sw) {
                                if let Some(ov) = self.database.lookup_override(s) {
                                    if let Some((word, conf)) = ov.first() {
                                        if conf >= 0.90
                                            && self.database.is_exact_dictionary_word(word)
                                        {
                                            let freq = self.database.get_frequency(word);
                                            let better =
                                                best_strict.as_ref().is_none_or(|(_, bc, bf)| {
                                                    (conf, freq) > (*bc, *bf)
                                                });
                                            if better {
                                                best_strict = Some((word.to_string(), conf, freq));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if best_strict.is_some() {
                        best_typo = best_strict;
                    }
                }
            }

            if let Some((recovered, _, _)) = best_typo {
                add_cand(
                    recovered,
                    CandidateSource::PhoneticOverride,
                    11500,
                    &mut raw_candidates,
                    &mut seen,
                );
            }
        }
        // Short 3-char English loanword phonetic probe (e.g. "fon" -> "phone" -> "ফোন").
        if !self.config.strict_avro_mode
            && !is_code
            && !skip_heavy_recovery
            && !primary_in_dict
            && middle.is_ascii()
            && middle.len() == 3
            && self.database.lookup_override(middle).is_none()
        {
            let lower_s = middle.to_ascii_lowercase();
            if lower_s.contains('f') {
                let fph = lower_s.replacen('f', "ph", 1);
                for probe in [fph.clone(), format!("{}e", fph)] {
                    if let Some(ov) = self.database.lookup_override(&probe) {
                        if let Some((word, conf)) = ov.first() {
                            if conf >= 0.90 && self.database.is_exact_dictionary_word(word) {
                                add_cand(
                                    word.to_string(),
                                    CandidateSource::PhoneticOverride,
                                    11500,
                                    &mut raw_candidates,
                                    &mut seen,
                                );
                                break;
                            }
                        }
                    }
                }
            }
        }
        let is_vowelless_shorthand =
            !middle.contains(['a', 'e', 'i', 'o', 'u', 'A', 'E', 'I', 'O', 'U', 'y', 'Y']);
        let allow_s2s = self.config.enable_banglish_shorthand || !is_vowelless_shorthand;
        if !self.config.strict_avro_mode
            && !is_code
            && !skip_heavy_recovery
            && allow_s2s
            && !self.database.trie.is_empty()
            && !primary_in_dict
            && !raw_candidates
                .iter()
                .any(|c| self.database.is_exact_dictionary_word(&c.text))
            && middle.len() >= 4
            && middle.len() <= 14
            && self
                .database
                .trie
                .find_prefix_entries(&phonetic, 1)
                .is_empty()
        {
            if let Some(ref s2s) = self.seq2seq {
                if let Some(ref mut scratch) = self.seq2seq_scratch {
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
                        middle,
                        1,
                        scratch,
                        None,
                        Some(&word_filter),
                        Some(&next_chars),
                    );
                    if s2s_cands.is_empty() && middle.len() <= 7 {
                        s2s_cands = s2s.transliterate(middle, 1, scratch);
                    }
                    for (idx, cand) in s2s_cands.into_iter().enumerate() {
                        let cand_in_dict = self.database.is_exact_dictionary_word(&cand);
                        let max_ed = if cand_in_dict { 3 } else { 2 };
                        let max_len_diff = if cand_in_dict { 2 } else { 1 };
                        if super::ranking::grapheme_edit_distance(&phonetic, &cand) > max_ed
                            || cand.chars().count().abs_diff(phonetic.chars().count())
                                > max_len_diff
                        {
                            continue;
                        }
                        let boost = 5500 - (idx as i32 * 250);
                        if cand.ends_with('ও') && cand.chars().count() >= 4 {
                            let stripped = &cand[..cand.len() - 'ও'.len_utf8()];
                            if self.database.is_exact_dictionary_word(stripped) {
                                let stripped_boost = if explicit_trailing_o {
                                    boost - 100
                                } else {
                                    boost + 100
                                };
                                add_cand(
                                    stripped.to_string(),
                                    CandidateSource::NeuralTransducer,
                                    stripped_boost,
                                    &mut raw_candidates,
                                    &mut seen,
                                );
                            }
                        }
                        add_cand(
                            cand,
                            CandidateSource::NeuralTransducer,
                            boost,
                            &mut raw_candidates,
                            &mut seen,
                        );
                    }
                }
            }
        }

        // 3a-2. LPS Grammar Engine (Lekhani Phonetic Standard v1.0)
        if self.config.phonetic_grammar == PhoneticGrammar::Lps && !is_code {
            let (lps_cands, _) = lekhani_parser::lps::LpsEngine::new().parse(middle);
            let is_classic =
                self.config.strict_avro_mode || self.config.ai_profile == AiProfile::Off;
            let lps_texts: Vec<String> = lps_cands.iter().map(|c| c.text.clone()).collect();
            let lps_top = lps_texts.first().cloned().unwrap_or_default();
            for (idx, cand) in lps_cands.into_iter().enumerate() {
                if self.last_lps_chips.is_empty() && !cand.chips.is_empty() {
                    self.last_lps_chips = cand.chips.clone();
                }
                let boost = 6000 - (cand.rule_cost as i32 * 500) - (idx as i32 * 150);
                add_cand(
                    cand.text,
                    CandidateSource::LpsLattice,
                    boost,
                    &mut raw_candidates,
                    &mut seen,
                );
            }
            if !lps_top.is_empty() {
                for (text, src, boost) in collect_lps_ortho_and_inflected_hits(
                    middle,
                    &lps_top,
                    &lps_texts,
                    &self.database,
                    is_classic,
                ) {
                    add_cand(text, src, boost, &mut raw_candidates, &mut seen);
                }
                enrich_lps_chips(middle, &lps_top, &mut self.last_lps_chips);
            }
        }

        // 3c. Supervised Phonetic Overrides (e.g. colloquialisms, texting slang, proper nouns)
        let is_shorthand = self.database.shorthand.contains_key(middle)
            || self.database.shorthand.contains_key(&middle.to_lowercase());
        let allow_override = if is_shorthand {
            self.config.enable_banglish_shorthand && !post.contains('`') && !term.contains('`')
        } else {
            !post.contains('`') && !term.contains('`')
        };

        let mut preferred_override = None;
        let mut is_contextual_override = false;
        if allow_override {
            let ov_opt = self.database.lookup_override(middle).or_else(|| {
                let lower = middle.to_lowercase();
                if lower != middle {
                    let is_title_case = middle.len() >= 3
                        && middle.chars().next().is_some_and(|c| c.is_uppercase())
                        && middle
                            .chars()
                            .skip(1)
                            .all(|c| c.is_lowercase() || !c.is_alphabetic());
                    if is_title_case {
                        self.database.lookup_override(&lower)
                    } else {
                        None
                    }
                } else {
                    None
                }
            });
            if let Some(overrides) = ov_opt {
                if let Some((top_ov, top_conf)) = overrides.first() {
                    let is_valid_override = top_conf >= 0.70
                        || (top_conf >= 0.50
                            && (self.database.is_exact_dictionary_word(top_ov)
                                || self.database.trie.contains_exact(top_ov))
                            && !self.database.is_exact_dictionary_word(&phonetic));
                    if is_valid_override {
                        preferred_override = Some(top_ov.to_string());
                    }
                }
                for (ov_cand, conf) in overrides {
                    let boost = (7000.0 * conf) as i32;
                    add_cand(
                        ov_cand.to_string(),
                        CandidateSource::PhoneticOverride,
                        boost,
                        &mut raw_candidates,
                        &mut seen,
                    );
                }
            }
        }

        // 3d. Project "অন্বয়" (Anvaya) — Dynamic Concordant Verb Synthesis
        let anvaya_state = lekhani_ai::AnvayaAgreementEngine::extract_state(context);
        let mut concordant_verb_str: Option<String> = None;
        if anvaya_state.honorific_tier != lekhani_ai::HonorificRegister::Neutral {
            if let Some(concordant_verb) =
                lekhani_ai::AnvayaAgreementEngine::synthesize_concordant_verb(
                    middle,
                    anvaya_state.honorific_tier,
                )
            {
                concordant_verb_str = Some(concordant_verb.to_string());
                add_cand(
                    concordant_verb.to_string(),
                    CandidateSource::ExactDictionary,
                    8500,
                    &mut raw_candidates,
                    &mut seen,
                );
            }
        }

        // 3e. Project "রূপমূল" (Rupmul) — Multi-Tier Agglutinative DAG Verification
        if preferred_override.is_none() {
            let rupmul_synth = crate::morpheme::RupmulGraphSynthesizer::new();
            if let Some(decomp) = rupmul_synth.decompose_dag(&phonetic) {
                if decomp.root.chars().count() >= 2
                    && (self.database.is_exact_dictionary_word(&decomp.root)
                        || self.database.trie.contains_exact(&decomp.root))
                {
                    add_cand(
                        phonetic.clone(),
                        CandidateSource::MorphologicalInflection,
                        4000,
                        &mut raw_candidates,
                        &mut seen,
                    );
                }
            }
        }

        // 4. Bilingual Loanword Code-Mixing (e.g. "meeting" -> "মিটিং", "meeting")
        let mut preferred_loanword = None;
        let mut is_tech_collocation = false;
        let loan_opt = PhoneticDatabase::get_bilingual_loanword(middle).or_else(|| {
            if middle.contains('-') && middle.len() >= 3 && !middle.split('-').all(|p| p.len() <= 1)
            {
                let unhyphenated = middle.replace('-', "");
                PhoneticDatabase::get_bilingual_loanword(&unhyphenated)
            } else {
                None
            }
        });
        if let Some((bn_loan, en_loan)) = loan_opt {
            is_tech_collocation = if let Some(&last_ctx) = context.last() {
                crate::bilingual::is_english_tech_collocation(last_ctx, middle)
            } else {
                false
            };

            if is_tech_collocation {
                // Add English form as CodeShield-level candidate so it wins slot 0 and passes the
                // term-exclusion filter in the final assembly (line: `c == term && !is_code`).
                add_cand(
                    en_loan.to_string(),
                    CandidateSource::CodeShield,
                    60000,
                    &mut raw_candidates,
                    &mut seen,
                );
                add_cand(
                    bn_loan.to_string(),
                    CandidateSource::Loanword,
                    7000,
                    &mut raw_candidates,
                    &mut seen,
                );
                preferred_loanword = Some(en_loan.to_string());
                preferred_override = Some(en_loan.to_string());
                is_contextual_override = true;
            } else {
                let is_bengali_tech_collocation = if let Some(&last_ctx) = context.last() {
                    crate::bilingual::is_bengali_tech_collocation(last_ctx, middle)
                } else {
                    false
                };
                let boost = if is_bengali_tech_collocation {
                    15000
                } else {
                    6500
                };
                add_cand(
                    bn_loan.to_string(),
                    CandidateSource::Loanword,
                    boost,
                    &mut raw_candidates,
                    &mut seen,
                );
                preferred_loanword = Some(bn_loan.to_string());
                if is_bengali_tech_collocation {
                    preferred_override = Some(bn_loan.to_string());
                    is_contextual_override = true;
                }
                if include_english {
                    add_cand(
                        en_loan.to_string(),
                        CandidateSource::Loanword,
                        -1500,
                        &mut raw_candidates,
                        &mut seen,
                    );
                }
            }
        } else {
            // Suffix decomposition on loanwords (e.g. "computere" -> "কম্পিউটার" + "ে" -> "কম্পিউটারে", "fileti" -> "ফাইলটি")
            const LOANWORD_SUFFIXES: &[(&str, &str)] = &[
                ("developerder", "দের"),
                ("developerra", "রা"),
                ("notificationgulo", "গুলো"),
                ("guloteo", "গুলোতেও"),
                ("gulateo", "গুলাতেও"),
                ("gulotei", "গুলোতেই"),
                ("gulatei", "গুলাতেই"),
                ("derkeo", "দেরকেও"),
                ("derkei", "দেরকেই"),
                ("gulote", "গুলোতে"),
                ("gulate", "গুলাতে"),
                ("gulor", "গুলোর"),
                ("gular", "গুলার"),
                ("derke", "দেরকে"),
                ("titeo", "টিতেও"),
                ("tateo", "টাতেও"),
                ("titei", "টিতেই"),
                ("tatei", "টাতেই"),
                ("tiro", "টিরও"),
                ("taro", "টারও"),
                ("gulo", "গুলো"),
                ("gula", "গুলা"),
                ("guli", "গুলি"),
                ("deri", "দেরই"),
                ("dero", "দেরও"),
                ("der", "দের"),
                ("tai", "টাই"),
                ("tao", "টাও"),
                ("tio", "টিও"),
                ("tii", "টিই"),
                ("tay", "টায়"),
                ("ete", "েতে"),
                ("ero", "েরও"),
                ("eri", "েরই"),
                ("tei", "তেই"),
                ("rei", "রেই"),
                ("ta", "টা"),
                ("ti", "টি"),
                ("te", "তে"),
                ("er", "ের"),
                ("re", "রে"),
                ("ke", "কে"),
                ("ra", "রা"),
                ("ei", "েই"),
                ("eo", "েও"),
                ("ey", "ে"),
                ("ye", "য়ে"),
                ("ay", "ায়"),
                ("e", "ে"),
                ("r", "র"),
            ];

            let clean_middle = if middle.contains('-') && middle.len() >= 3 {
                middle.replace('-', "")
            } else {
                middle.to_string()
            };

            for &(suf_en, suf_bn) in LOANWORD_SUFFIXES {
                if clean_middle.len() > suf_en.len() && clean_middle.ends_with(suf_en) {
                    let base_en = &clean_middle[..clean_middle.len() - suf_en.len()];
                    if let Some((bn_loan, en_loan)) =
                        PhoneticDatabase::get_bilingual_loanword(base_en)
                    {
                        let actual_suffix = if suf_bn == "র"
                            && !bn_loan
                                .chars()
                                .last()
                                .is_some_and(|c| c.is_kar() || c.is_vowel())
                        {
                            "ের"
                        } else {
                            suf_bn
                        };
                        let combined_bn =
                            super::morphology::apply_sandhi_join(bn_loan, actual_suffix);
                        add_cand(
                            combined_bn.clone(),
                            CandidateSource::Loanword,
                            6000,
                            &mut raw_candidates,
                            &mut seen,
                        );
                        preferred_loanword = Some(combined_bn);
                        if include_english {
                            add_cand(
                                format!("{}{}", en_loan, suf_en),
                                CandidateSource::Loanword,
                                -1600,
                                &mut raw_candidates,
                                &mut seen,
                            );
                        }
                        break;
                    }
                }
            }
        }

        // 4b. Generalized Bilingual Light-Verb & State Agreement (LVC Syntax: Foreign Noun + Light Verb)
        if let Some(&last_ctx) = context.last() {
            let is_foreign_or_loan = (last_ctx.len() >= 2
                && last_ctx.chars().all(|c| c.is_ascii_alphabetic()))
                || PhoneticDatabase::get_bilingual_loanword(last_ctx).is_some()
                || matches!(
                    last_ctx,
                    "ইমেইল"
                        | "মেইল"
                        | "মেসেজ"
                        | "ফাইল"
                        | "লিংক"
                        | "ফটো"
                        | "ভিডিও"
                        | "ওয়াইফাই"
                        | "ব্লুটুথ"
                        | "নেট"
                        | "ডাটা"
                );
            if is_foreign_or_loan {
                let middle_lower = middle.to_lowercase();
                if let Some(light_verb) = match middle_lower.as_str() {
                    "koro" => Some("করো"),
                    "koren" => Some("করেন"),
                    "koris" => Some("করিস"),
                    "pathaw" | "pathao" => Some("পাঠাও"),
                    "dao" => Some("দাও"),
                    "den" => Some("দেন"),
                    "nen" => Some("নেন"),
                    "on" => Some("অন"),
                    "off" => Some("অফ"),
                    _ => None,
                } {
                    add_cand(
                        light_verb.to_string(),
                        CandidateSource::ExactDictionary,
                        9500,
                        &mut raw_candidates,
                        &mut seen,
                    );
                    preferred_override = Some(light_verb.to_string());
                    is_contextual_override = true;
                }
            }
        }
        if middle.eq_ignore_ascii_case("pathaw") {
            add_cand(
                "পাঠাও".to_string(),
                CandidateSource::PhoneticOverride,
                8800,
                &mut raw_candidates,
                &mut seen,
            );
        }

        // 5. Special literal matches on middle portion (e.g. (:smile:), (=12+5))
        let middle_literals = self.database.search_special_literals(middle);
        for special in middle_literals {
            add_cand(
                special,
                CandidateSource::Autocorrect,
                6000,
                &mut raw_candidates,
                &mut seen,
            );
        }

        // 5b. Bilingual Digit-Units, Hyphenated Clitics & Unhyphenated Clitics
        if let Some((digit_primary, digit_cands)) =
            crate::bilingual::resolve_digit_unit_candidates(middle)
        {
            add_cand(
                digit_primary,
                CandidateSource::PhoneticOverride,
                9500,
                &mut raw_candidates,
                &mut seen,
            );
            for c in digit_cands {
                add_cand(
                    c,
                    CandidateSource::PhoneticOverride,
                    8500,
                    &mut raw_candidates,
                    &mut seen,
                );
            }
        }
        if self.config.enable_bilingual_clitic {
            if let Some((hyphen_primary, hyphen_cands)) =
                crate::bilingual::resolve_bilingual_hyphen_clitic(middle)
            {
                add_cand(
                    hyphen_primary,
                    CandidateSource::PhoneticOverride,
                    9500,
                    &mut raw_candidates,
                    &mut seen,
                );
                for c in hyphen_cands {
                    add_cand(
                        c,
                        CandidateSource::PhoneticOverride,
                        8500,
                        &mut raw_candidates,
                        &mut seen,
                    );
                }
            }
            if let Some((unhyphen_primary, unhyphen_cands)) =
                crate::bilingual::resolve_unhyphenated_bilingual_clitic(middle)
            {
                add_cand(
                    unhyphen_primary,
                    CandidateSource::PhoneticOverride,
                    9500,
                    &mut raw_candidates,
                    &mut seen,
                );
                for c in unhyphen_cands {
                    add_cand(
                        c,
                        CandidateSource::PhoneticOverride,
                        8500,
                        &mut raw_candidates,
                        &mut seen,
                    );
                }
            }
        }

        // 6. Autocorrect / Common Overrides / Loanwords / Verbal Decomposition / Elongation Collapse
        let resolve_ac = |raw: &str| -> String {
            if raw.chars().any(|c| c.is_bengali()) {
                raw.to_string()
            } else {
                self.convert_phonetic(raw)
            }
        };

        let learner_fav = self.database.learner.try_read().ok().and_then(|l| {
            l.candidate_memory
                .get(term)
                .cloned()
                .or_else(|| l.candidate_memory.get(middle).cloned())
        });
        let preferred_word = if let Some(fav) = candidate_memory
            .get(term)
            .or_else(|| candidate_memory.get(middle))
            .or(learner_fav.as_ref())
        {
            Some(fav.clone())
        } else if is_contextual_override && preferred_override.is_some() {
            preferred_override.clone()
        } else if is_tech_collocation
            && preferred_loanword
                .as_ref()
                .map(|l| !l.chars().any(|c| c.is_bengali()))
                .unwrap_or(false)
        {
            Some(preferred_loanword.as_ref().unwrap().clone())
        } else if let Some(raw_ac) = self
            .database
            .get_autocorrect_raw_filtered(middle, self.config.enable_banglish_shorthand)
        {
            let converted_ac = resolve_ac(&raw_ac);
            if !converted_ac.is_empty() {
                add_cand(
                    converted_ac.clone(),
                    CandidateSource::Autocorrect,
                    6500,
                    &mut raw_candidates,
                    &mut seen,
                );
                Some(converted_ac)
            } else {
                None
            }
        } else if let Some(ref ov_pref) = preferred_override {
            let ov_conf = self
                .database
                .lookup_override(middle)
                .and_then(|ovs| ovs.first().map(|(_, c)| c))
                .unwrap_or(0.0);
            if is_contextual_override
                || ov_conf >= 0.95
                || !self.database.is_exact_dictionary_word(&phonetic)
            {
                Some(ov_pref.clone())
            } else {
                None
            }
        } else if let Some(ref loan_pref) = preferred_loanword {
            Some(loan_pref.clone())
        } else if let Some(morph_pref) =
            if use_dictionary && !self.database.is_exact_dictionary_word(&phonetic) {
                self.decompose_stem_suffix_override(middle)
            } else {
                None
            }
        {
            add_cand(
                morph_pref.clone(),
                CandidateSource::ExactDictionary,
                6400,
                &mut raw_candidates,
                &mut seen,
            );
            Some(morph_pref)
        } else if let Some(verbal_word) = if self.config.enable_colloquial_dialects {
            super::morphology::decompose_verbal_form(middle)
        } else {
            None
        } {
            add_cand(
                verbal_word.clone(),
                CandidateSource::ExactDictionary,
                5500,
                &mut raw_candidates,
                &mut seen,
            );
            Some(verbal_word)
        } else if let Some((dialect_hyp, compound_hyp)) = if self.config.enable_colloquial_dialects
            && !self
                .database
                .is_exact_dictionary_word(&self.convert_phonetic(middle))
        {
            let resolve_stem = |stem: &str| -> Option<String> {
                if stem.len() >= 3 {
                    if let Some((bn_loan, _)) =
                        super::database::PhoneticDatabase::get_bilingual_loanword(stem)
                    {
                        return Some(bn_loan.to_string());
                    }
                }
                if let Some(ov) = self.database.lookup_override(stem) {
                    if let Some((w, _)) = ov.first() {
                        return Some(w.to_string());
                    }
                }
                let conv = self.convert_phonetic(stem);
                if !conv.is_empty()
                    && (self.database.is_exact_dictionary_word(&conv)
                        || self.database.trie.contains_exact(&conv)
                        || self.database.get_frequency(&conv) > 0)
                {
                    return Some(conv);
                }
                if let Some(eq) = self
                    .database
                    .suggest_phonetic_equivalences(stem, |k| self.convert_phonetic(k), 1)
                    .into_iter()
                    .next()
                {
                    return Some(eq);
                }
                let mut ctx_probe = Vec::with_capacity(1);
                super::contextual_rules::apply_contextual_homophone_rules(
                    stem,
                    &[],
                    "",
                    "",
                    false,
                    false,
                    &mut ctx_probe,
                );
                ctx_probe.into_iter().next()
            };
            let has_whole_dict_equiv = !self
                .database
                .suggest_phonetic_equivalences(middle, |k| self.convert_phonetic(k), 1)
                .is_empty();
            let d = super::morphology::decompose_dialect_verbal_token(middle, resolve_stem);
            let c = if has_whole_dict_equiv {
                None
            } else {
                super::morphology::decompose_compound_token(middle, resolve_stem)
            };
            if d.is_some() || c.is_some() {
                Some((d, c))
            } else {
                None
            }
        } else {
            None
        } {
            let mut top = None;
            if let Some(d) = dialect_hyp {
                add_cand(
                    d.dialect.clone(),
                    CandidateSource::ExactDictionary,
                    6500,
                    &mut raw_candidates,
                    &mut seen,
                );
                if d.standard != d.dialect {
                    add_cand(
                        d.standard,
                        CandidateSource::ExactDictionary,
                        5500,
                        &mut raw_candidates,
                        &mut seen,
                    );
                }
                top = Some(d.dialect);
            }
            if let Some(c) = compound_hyp {
                add_cand(
                    c.unified.clone(),
                    CandidateSource::ExactDictionary,
                    6500,
                    &mut raw_candidates,
                    &mut seen,
                );
                if let Some(hyphenated) = c.hyphenated {
                    if hyphenated != c.unified {
                        add_cand(
                            hyphenated,
                            CandidateSource::ExactDictionary,
                            6000,
                            &mut raw_candidates,
                            &mut seen,
                        );
                    }
                }
                if top.is_none() {
                    top = Some(c.unified);
                }
            }
            top
        } else {
            let mut found_collapsed = None;
            for collapsed in super::fuzzy::collapse_elongated_runs(middle) {
                if let Some(raw_ac) = self
                    .database
                    .get_autocorrect_raw_filtered(&collapsed, self.config.enable_banglish_shorthand)
                {
                    let converted_ac = resolve_ac(&raw_ac);
                    if !converted_ac.is_empty() {
                        add_cand(
                            converted_ac.clone(),
                            CandidateSource::Autocorrect,
                            6000,
                            &mut raw_candidates,
                            &mut seen,
                        );
                        found_collapsed = Some(converted_ac);
                        break;
                    }
                } else if let Some(ov) = self.database.lookup_override(&collapsed) {
                    if let Some((top_ov, _)) = ov.first() {
                        let top_ov_str = top_ov.to_string();
                        add_cand(
                            top_ov_str.clone(),
                            CandidateSource::PhoneticOverride,
                            6000,
                            &mut raw_candidates,
                            &mut seen,
                        );
                        found_collapsed = Some(top_ov_str);
                        break;
                    }
                }
            }
            if found_collapsed.is_none() {
                for collapsed in super::fuzzy::collapse_elongated_runs(middle) {
                    let direct_collapsed = self.convert_phonetic(&collapsed);
                    if self.database.is_exact_dictionary_word(&direct_collapsed) {
                        add_cand(
                            direct_collapsed.clone(),
                            CandidateSource::ExactDictionary,
                            3800,
                            &mut raw_candidates,
                            &mut seen,
                        );
                        found_collapsed = Some(direct_collapsed);
                        break;
                    }
                }
            }
            found_collapsed
        };

        let primary_raw = preferred_word.as_deref().unwrap_or(&phonetic);
        let primary_norm = fix_chandra_bindu_position(primary_raw);
        let primary = primary_norm.as_str();
        let is_primary_in_dict =
            self.database.is_exact_dictionary_word(primary) || preferred_word.is_some();

        // 7. Direct Transliterations
        let has_double_consonant = middle.contains("cc")
            || middle.contains("kk")
            || middle.contains("tt")
            || middle.contains("dd")
            || middle.contains("bb")
            || middle.contains("pp")
            || middle.contains("mm")
            || middle.contains("nn")
            || middle.contains("ll")
            || middle.contains("ss")
            || middle.contains("jj")
            || middle.contains("gg");
        let is_explicit_geminate = has_double_consonant && primary.contains('্');

        if is_primary_in_dict || is_explicit_geminate {
            add_cand(
                primary.to_string(),
                if is_primary_in_dict {
                    CandidateSource::ExactDictionary
                } else {
                    CandidateSource::DirectTransliteration
                },
                4200,
                &mut raw_candidates,
                &mut seen,
            );
        } else {
            add_cand(
                primary.to_string(),
                CandidateSource::DirectTransliteration,
                1500,
                &mut raw_candidates,
                &mut seen,
            );
        }

        if primary != phonetic {
            if self.database.is_exact_dictionary_word(&phonetic) {
                add_cand(
                    phonetic.clone(),
                    CandidateSource::ExactDictionary,
                    2600,
                    &mut raw_candidates,
                    &mut seen,
                );
            } else {
                add_cand(
                    phonetic.clone(),
                    CandidateSource::DirectTransliteration,
                    1200,
                    &mut raw_candidates,
                    &mut seen,
                );
            }
        }

        // 7b. Initial Vowel 'a' -> 'অ' Ambiguity Resolution (Natural Banglish Digraph Invariant)
        // Natural romanization frequently uses 'a' for both 'আ' and 'অ' (e.g. anurodh -> অনুরোধ,
        // anchale -> অঞ্চলে, akkhar -> অক্ষর, artho -> অর্থ).
        let is_a_initial = middle.len() >= 2
            && (middle.starts_with('a') || middle.starts_with('A'))
            && !middle.starts_with("aa")
            && !middle.starts_with("Aa")
            && !middle.starts_with("aA")
            && !middle.starts_with("AA");

        if is_a_initial && !self.config.strict_avro_mode {
            let o_latin = format!("o{}", &middle[1..]);
            let o_phonetic = self.convert_phonetic(&o_latin);
            let is_o_phon_dict = self.database.is_exact_dictionary_word(&o_phonetic)
                || self.database.trie.contains_exact(&o_phonetic);
            if is_o_phon_dict {
                add_cand(
                    o_phonetic.clone(),
                    CandidateSource::ExactDictionary,
                    3900,
                    &mut raw_candidates,
                    &mut seen,
                );
            }

            let has_a_or_e = phonetic.starts_with('আ') || phonetic.starts_with('এ');
            if has_a_or_e {
                let p_len = if phonetic.starts_with('আ') {
                    'আ'.len_utf8()
                } else {
                    'এ'.len_utf8()
                };
                let o_cand = format!("অ{}", &phonetic[p_len..]);
                if (self.database.is_exact_dictionary_word(&o_cand)
                    || self.database.trie.contains_exact(&o_cand))
                    && o_cand != o_phonetic
                {
                    add_cand(
                        o_cand,
                        CandidateSource::ExactDictionary,
                        3900,
                        &mut raw_candidates,
                        &mut seen,
                    );
                }
            }
        }

        // 7b-ii. Initial Vowel 'o' -> 'অ' Ambiguity Resolution (Natural Banglish Romanization)
        // Natural romanization overwhelmingly uses 'o' for 'অ' (e.g. onek -> অনেক, onno -> অন্য,
        // okhondo -> অখণ্ড, onurodh -> অনুরোধ, otithi -> অতিথি, odbhut -> অদ্ভুত, ongkush -> অঙ্কুশ).
        let is_o_initial = middle.len() >= 2
            && (middle.starts_with('o') || middle.starts_with('O'))
            && !middle.starts_with("oo")
            && !middle.starts_with("Oo")
            && !middle.starts_with("oO")
            && !middle.starts_with("OO")
            && !middle.starts_with("oi")
            && !middle.starts_with("ou");

        if is_o_initial && !self.config.strict_avro_mode {
            let a_latin = format!("a{}", &middle[1..]);
            let a_phonetic = self.convert_phonetic(&a_latin);
            let is_a_phon_dict = self.database.is_exact_dictionary_word(&a_phonetic)
                || self.database.trie.contains_exact(&a_phonetic);
            if is_a_phon_dict {
                add_cand(
                    a_phonetic.clone(),
                    CandidateSource::ExactDictionary,
                    3900,
                    &mut raw_candidates,
                    &mut seen,
                );
            }

            if phonetic.starts_with('ও') {
                let o_tail = &phonetic['ও'.len_utf8()..];
                let o_to_a_cand = format!("অ{}", o_tail);
                if (self.database.is_exact_dictionary_word(&o_to_a_cand)
                    || self.database.trie.contains_exact(&o_to_a_cand))
                    && o_to_a_cand != a_phonetic
                {
                    add_cand(
                        o_to_a_cand,
                        CandidateSource::ExactDictionary,
                        3900,
                        &mut raw_candidates,
                        &mut seen,
                    );
                }
            }
            if a_phonetic.starts_with('আ') || a_phonetic.starts_with('এ') {
                let p_len = if a_phonetic.starts_with('আ') {
                    'আ'.len_utf8()
                } else {
                    'এ'.len_utf8()
                };
                let a_tail = &a_phonetic[p_len..];
                let a_to_o_cand = format!("অ{}", a_tail);
                if (self.database.is_exact_dictionary_word(&a_to_o_cand)
                    || self.database.trie.contains_exact(&a_to_o_cand))
                    && a_to_o_cand != a_phonetic
                {
                    add_cand(
                        a_to_o_cand,
                        CandidateSource::ExactDictionary,
                        3900,
                        &mut raw_candidates,
                        &mut seen,
                    );
                }
            }
        }

        // 7c. Natural Consonant Inherent-Vowel & Digraph Sound Law
        // In natural Bengali transliteration, typists write 'a' for the inherent vowel 'অ'
        // (Hunterian/ITRANS: chalaman -> চলমান, badan -> বদন, upanibeshbad -> উপনিবেশবাদ,
        // ekkhando -> একখণ্ড, khunna -> ক্ষুণ্ণ, durgata -> দুর্গত, parishodhita -> পরিশোধিত).
        if !self.config.strict_avro_mode && middle.len() >= 3 && use_dictionary {
            let mut inherent_variants = Vec::with_capacity(16);

            let has_aa = middle.contains("aa");
            let a_indices: Vec<usize> = middle
                .match_indices('a')
                .map(|(i, _)| i)
                .filter(|&i| {
                    if has_aa {
                        (i == 0 || middle.as_bytes()[i - 1] != b'a')
                            && (i + 1 == middle.len() || middle.as_bytes()[i + 1] != b'a')
                    } else {
                        true
                    }
                })
                .collect();

            if !a_indices.is_empty() && a_indices.len() <= 4 {
                // Single replacement for each 'a'
                for &idx in &a_indices {
                    let mut s = middle.to_string();
                    s.replace_range(idx..idx + 1, "o");
                    inherent_variants.push(s);
                }
                if a_indices.len() > 1 {
                    // All 'a' -> 'o'
                    let mut s = middle.to_string();
                    for &idx in a_indices.iter().rev() {
                        s.replace_range(idx..idx + 1, "o");
                    }
                    inherent_variants.push(s);

                    // All non-final 'a' -> 'o'
                    let mut s_non_final = middle.to_string();
                    for &idx in a_indices[..a_indices.len() - 1].iter().rev() {
                        s_non_final.replace_range(idx..idx + 1, "o");
                    }
                    inherent_variants.push(s_non_final);
                }
            }

            // Collapse accidental/phonetic doubled 'aa' after consonants (kaaraabhog -> karabhog, daakotaa -> dakota)
            if has_aa {
                inherent_variants.push(middle.replace("aa", "a"));
            }

            // Digraph combinations: 'ch' -> 'c', 'kh' -> 'kkh', 'sh' -> 's', 'st' -> 'sT', 'rj' -> 'ry'
            let mut expanded = Vec::with_capacity(inherent_variants.len() * 3 + 12);
            for k in &inherent_variants {
                if k.contains("ch") {
                    expanded.push(k.replace("ch", "c"));
                }
                if k.contains("kh") && !k.contains("kkh") {
                    expanded.push(k.replace("kh", "kkh"));
                }
                if k.contains("sh") {
                    expanded.push(k.replace("sh", "s"));
                }
                if k.contains("st") {
                    expanded.push(k.replace("st", "sT"));
                }
                if k.contains("rj") {
                    expanded.push(k.replace("rj", "ry"));
                }
            }
            if middle.contains("ch") {
                expanded.push(middle.replace("ch", "c"));
            }
            if middle.contains("kh") && !middle.contains("kkh") {
                expanded.push(middle.replace("kh", "kkh"));
            }
            if middle.contains("sh") {
                expanded.push(middle.replace("sh", "s"));
            }
            if middle.contains("st") {
                expanded.push(middle.replace("st", "sT"));
            }
            if middle.contains("rj") {
                expanded.push(middle.replace("rj", "ry"));
            }
            if is_a_initial {
                let o_init = format!("o{}", &middle[1..]);
                expanded.push(o_init.clone());
                if o_init.contains("ch") {
                    expanded.push(o_init.replace("ch", "c"));
                }
                if o_init.contains("kh") && !o_init.contains("kkh") {
                    expanded.push(o_init.replace("kh", "kkh"));
                }
                if o_init.contains("sh") {
                    expanded.push(o_init.replace("sh", "s"));
                }
                if o_init.contains("st") {
                    expanded.push(o_init.replace("st", "sT"));
                }
            }

            // Trailing inherent vowel peeling (Hunterian/ITRANS inherent 'o' or Tatsama '-ita'/'-ta'/'-pto')
            if middle.len() >= 4 && (middle.ends_with('o') || middle.ends_with('O')) {
                let peeled = &middle[..middle.len() - 1];
                expanded.push(peeled.to_string());
                if is_o_initial {
                    expanded.push(format!("a{}", &peeled[1..]));
                }
            }
            if middle.len() >= 5
                && (middle.ends_with("ita")
                    || middle.ends_with("pta")
                    || middle.ends_with("kta")
                    || middle.ends_with("dha"))
            {
                let peeled = &middle[..middle.len() - 1];
                expanded.push(peeled.to_string());
            }

            inherent_variants.extend(expanded);

            for key in inherent_variants {
                let cand = self.convert_phonetic(&key);
                if self.database.is_exact_dictionary_word(&cand)
                    || self.database.trie.contains_exact(&cand)
                {
                    let score = if is_primary_in_dict { 3700 } else { 4100 };
                    add_cand(
                        cand,
                        CandidateSource::FuzzySoundLaw,
                        score,
                        &mut raw_candidates,
                        &mut seen,
                    );
                }
            }
        }

        if use_dictionary {
            // 8. Natural Linguistic & Grammatical Inflections
            if let Some(inflections) = PhoneticDatabase::get_common_inflections(middle) {
                for &inf in inflections {
                    add_cand(
                        inf.to_string(),
                        CandidateSource::MorphologicalInflection,
                        2400,
                        &mut raw_candidates,
                        &mut seen,
                    );
                }
            }

            // 9. Suffix-decomposed forms (when Latin string contains stem + suffix)
            let suffixed_matches = self.add_suffixes(middle, primary);
            for item in suffixed_matches {
                let boost = if item.ends_with('ও') {
                    if middle.ends_with('o') || middle.ends_with('O') {
                        5300
                    } else {
                        2800
                    }
                } else if self.database.is_exact_dictionary_word(&item) {
                    if middle.ends_with('o') || middle.ends_with('O') {
                        3500
                    } else {
                        5300
                    }
                } else {
                    3500
                };
                add_cand(
                    item,
                    CandidateSource::MorphologicalInflection,
                    boost,
                    &mut raw_candidates,
                    &mut seen,
                );
            }

            // 9b. Colloquial & Spoken continuous verb forms (e.g. kortesi -> করছি, করতেছি)
            if self.config.enable_colloquial_dialects {
                let colloquial_matches = self.add_colloquial_verbs(middle);
                for item in colloquial_matches {
                    add_cand(
                        item,
                        CandidateSource::MorphologicalInflection,
                        3300,
                        &mut raw_candidates,
                        &mut seen,
                    );
                }
            }

            // 10. Exact Fuzzy Spelling Variants & Sound Laws (Homophones / Orthographic variants & Juktoborno)
            let mut valid_fuzzy_stems = Vec::new();
            if !(middle.len() >= 4 && is_primary_in_dict && raw_candidates.len() >= 5) {
                let fuzzy_variants = super::fuzzy::generate_phonetic_variants(middle);
                let variant_limit =
                    if middle.len() >= 4 && (is_primary_in_dict || raw_candidates.len() >= 5) {
                        6
                    } else {
                        14
                    };
                let is_init_a = middle.starts_with('a') || middle.starts_with('A');
                let is_init_o = middle.starts_with('o') || middle.starts_with('O');

                for variant in fuzzy_variants.iter().take(variant_limit) {
                    let var_phonetic = self.convert_phonetic(variant);
                    let mut cands_to_test = Vec::with_capacity(2);
                    cands_to_test.push(var_phonetic.clone());

                    if is_init_a || is_init_o {
                        if var_phonetic.starts_with('আ') {
                            cands_to_test.push(format!("অ{}", &var_phonetic['আ'.len_utf8()..]));
                        } else if var_phonetic.starts_with('ও') {
                            cands_to_test.push(format!("অ{}", &var_phonetic['ও'.len_utf8()..]));
                        }
                    }

                    for cand_text in cands_to_test {
                        if self.database.is_exact_dictionary_word(&cand_text) {
                            let len_diff = (cand_text.chars().count() as isize
                                - phonetic.chars().count() as isize)
                                .abs();
                            if len_diff <= 3 {
                                if !valid_fuzzy_stems.contains(&cand_text) {
                                    valid_fuzzy_stems.push(cand_text.clone());
                                }
                                add_cand(
                                    cand_text,
                                    CandidateSource::FuzzySoundLaw,
                                    3200,
                                    &mut raw_candidates,
                                    &mut seen,
                                );
                            }
                        } else if middle.chars().count() <= 3
                            && !is_primary_in_dict
                            && !cand_text.is_empty()
                            && cand_text.chars().all(|c| c.is_bengali())
                        {
                            add_cand(
                                cand_text,
                                CandidateSource::FuzzySoundLaw,
                                1800,
                                &mut raw_candidates,
                                &mut seen,
                            );
                        }
                    }
                }

                // 10b. Project "ধ্বনি-সেতু" (Dhvani-Setu) — Phonological Acoustic Recovery
                if self.config.enable_banglish_shorthand && raw_candidates.len() < 6 {
                    for ac_variant in
                        super::fuzzy::DhvaniSetuEngine::generate_acoustic_variants(middle)
                    {
                        let ac_phonetic = self.convert_phonetic(&ac_variant);
                        if self.database.is_exact_dictionary_word(&ac_phonetic) {
                            add_cand(
                                ac_phonetic,
                                CandidateSource::FuzzySoundLaw,
                                3100,
                                &mut raw_candidates,
                                &mut seen,
                            );
                        }
                    }
                }
            }

            if middle.contains('-') && middle.len() >= 3 && !middle.split('-').all(|p| p.len() <= 1)
            {
                let unhyphenated = middle.replace('-', "");
                let unhyphenated_conv = self.convert_phonetic(&unhyphenated);
                if self.database.is_exact_dictionary_word(&unhyphenated_conv) {
                    if !valid_fuzzy_stems.contains(&unhyphenated_conv) {
                        valid_fuzzy_stems.push(unhyphenated_conv.clone());
                    }
                    add_cand(
                        unhyphenated_conv,
                        CandidateSource::FuzzySoundLaw,
                        3200,
                        &mut raw_candidates,
                        &mut seen,
                    );
                }
                for fz in super::fuzzy::generate_phonetic_variants(&unhyphenated) {
                    let fz_conv = self.convert_phonetic(&fz);
                    if self.database.is_exact_dictionary_word(&fz_conv) {
                        if !valid_fuzzy_stems.contains(&fz_conv) {
                            valid_fuzzy_stems.push(fz_conv.clone());
                        }
                        add_cand(
                            fz_conv,
                            CandidateSource::FuzzySoundLaw,
                            3200,
                            &mut raw_candidates,
                            &mut seen,
                        );
                    }
                }
            }

            // 10c. Curated Phonetic Equivalences & Sound Laws (Reph doubling, retroflex stops, geminates)
            for eq_cand in
                self.database
                    .suggest_phonetic_equivalences(middle, |k| self.convert_phonetic(k), 8)
            {
                if !valid_fuzzy_stems.contains(&eq_cand) {
                    valid_fuzzy_stems.push(eq_cand.clone());
                }
                add_cand(
                    eq_cand,
                    CandidateSource::FuzzySoundLaw,
                    3800,
                    &mut raw_candidates,
                    &mut seen,
                );
            }

            // 11. Sound-Law Aware Trie Prefix Autocompletion
            let mut prefix_search_roots = vec![primary.to_string()];
            for stem in valid_fuzzy_stems.iter().take(3) {
                if !prefix_search_roots.contains(stem) {
                    prefix_search_roots.push(stem.clone());
                }
            }

            for root in &prefix_search_roots {
                let limit = if is_primary_in_dict { 3 } else { 5 };
                let prefix_exts = self.database.search_dictionary(root, limit);
                for ext in prefix_exts {
                    if ext != *root {
                        add_cand(
                            ext,
                            CandidateSource::TriePrefixAutocomplete,
                            1600,
                            &mut raw_candidates,
                            &mut seen,
                        );
                    }
                }
            }

            // 12. Physical QWERTY Typo & Transposition Fallback
            // Only skip when the direct phonetic output is already a common dict word or Pragyan
            // matched it with 0 grapheme edit distance (so QWERTY slips like bhslo -> ভালো still recover).
            let is_direct_dict = self.database.is_exact_dictionary_word(&phonetic)
                && self.database.get_frequency(&phonetic) >= 1000;
            let has_exact_pragyan_match = raw_candidates.iter().any(|c| {
                c.source == CandidateSource::PragyanBeam
                    && super::ranking::grapheme_edit_distance(&phonetic, &c.text) == 0
                    && self.database.is_exact_dictionary_word(&c.text)
            });
            if !is_direct_dict
                && !has_exact_pragyan_match
                && middle.chars().count() >= 3
                && middle.chars().count() <= 12
            {
                let mut typo_matches: Vec<String> = Vec::new();

                // 12a. Physical QWERTY key adjacency slips and adjacent transpositions
                let qwerty_variants = super::fuzzy::generate_qwerty_typo_variants(middle);
                for qv in qwerty_variants.iter().take(16) {
                    if let Some(ov) = self.database.lookup_override(qv) {
                        for (w, _) in ov {
                            let w_str = w.to_string();
                            if !typo_matches.contains(&w_str) {
                                typo_matches.push(w_str);
                            }
                        }
                    } else if let Some(ac) = self
                        .database
                        .get_autocorrect_raw_filtered(qv, self.config.enable_banglish_shorthand)
                    {
                        let ac_str = if ac.chars().any(|c| c.is_bengali()) {
                            ac
                        } else {
                            self.convert_phonetic(&ac)
                        };
                        if !typo_matches.contains(&ac_str) {
                            typo_matches.push(ac_str);
                        }
                    } else {
                        let conv = self.convert_phonetic(qv);
                        if self.database.is_exact_dictionary_word(&conv)
                            && !typo_matches.contains(&conv)
                        {
                            typo_matches.push(conv);
                        }
                    }
                }

                // 12b. Single deletion typo fallback
                if typo_matches.is_empty() {
                    for (i, ch) in middle.char_indices() {
                        let mut del = String::with_capacity(middle.len());
                        del.push_str(&middle[..i]);
                        del.push_str(&middle[i + ch.len_utf8()..]);
                        let del_conv = self.convert_phonetic(&del);
                        if self.database.is_exact_dictionary_word(&del_conv)
                            && !typo_matches.contains(&del_conv)
                        {
                            typo_matches.push(del_conv);
                        }
                    }
                }

                typo_matches.sort_by(|a, b| {
                    let dist_a = super::fuzzy::damerau_levenshtein(middle, a);
                    let dist_b = super::fuzzy::damerau_levenshtein(middle, b);
                    dist_a.cmp(&dist_b).then_with(|| {
                        self.database
                            .get_frequency(b)
                            .cmp(&self.database.get_frequency(a))
                    })
                });
                for tm in typo_matches.into_iter().take(4) {
                    let freq = self.database.get_frequency(&tm);
                    let boost = if freq >= 1000 { 3800 } else { 2000 };
                    add_cand(
                        tm,
                        CandidateSource::TypoFallback,
                        boost,
                        &mut raw_candidates,
                        &mut seen,
                    );
                }
            }
        }

        // 12c. Concatenated Word Lattice Segmentation (e.g. "kemonaso" -> "কেমন আছো", "dhonnobadbhai" -> "ধন্যবাদ ভাই")
        let mut best_segmented: Option<String> = None;
        if self.config.enable_word_segmentation && middle.len() >= 6 && !middle.contains(' ') {
            let has_exact_single_word = is_primary_in_dict
                || raw_candidates.iter().any(|c| {
                    !matches!(
                        c.source,
                        CandidateSource::SegmentedLattice
                            | CandidateSource::TypoFallback
                            | CandidateSource::FuzzySoundLaw
                            | CandidateSource::PragyanBeam
                            | CandidateSource::NeuralTransducer
                    ) && !c.text.contains(' ')
                        && (self.database.trie.contains_exact(&c.text)
                            || self.database.is_exact_dictionary_word(&c.text)
                            || c.source == CandidateSource::Loanword
                            || c.source == CandidateSource::Autocorrect
                            || c.source == CandidateSource::PhoneticOverride)
                })
                || preferred_loanword.is_some()
                || PhoneticDatabase::get_bilingual_loanword(middle).is_some()
                || self.database.get_autocorrect_raw(middle).is_some();
            if !has_exact_single_word
                && self
                    .database
                    .trie
                    .find_prefix_entries(&phonetic, 1)
                    .is_empty()
            {
                let segmented =
                    super::segmenter::segment_concatenated_token(middle, &self.database, |s| {
                        self.convert_phonetic(s)
                    });
                best_segmented = segmented.first().map(|s| s.text.clone());
                for seg in segmented {
                    add_cand(
                        seg.text,
                        CandidateSource::SegmentedLattice,
                        6000 + (seg.score.min(2000)),
                        &mut raw_candidates,
                        &mut seen,
                    );
                }
            }
        }

        // 13. Contextual Emoji / Symbol Keywords (Demoted so they sit trailing)
        let mut kw_emojis = self.database.lookup_emoji_keywords(middle);
        for em in self.database.lookup_emoji_keywords(primary) {
            if !kw_emojis.contains(&em) {
                kw_emojis.push(em);
            }
        }
        if phonetic != *primary {
            for em in self.database.lookup_emoji_keywords(&phonetic) {
                if !kw_emojis.contains(&em) {
                    kw_emojis.push(em);
                }
            }
        }
        for em in &kw_emojis {
            add_cand(
                em.clone(),
                CandidateSource::EmojiKeyword,
                -2000,
                &mut raw_candidates,
                &mut seen,
            );
        }

        // 14. Original English Fallback
        if include_english {
            add_cand(
                term.to_string(),
                CandidateSource::DirectTransliteration,
                -3000,
                &mut raw_candidates,
                &mut seen,
            );
        }

        // 15. Global Multi-Factor Probabilistic Scoring & Ranker
        let has_explicit_intent = lekhani_parser::has_explicit_avro_intent(middle)
            || lekhani_parser::has_explicit_avro_intent(term);
        let has_backtick = middle.contains('`') || term.contains('`');
        let has_explicit_casing = middle.chars().any(|c| c.is_ascii_uppercase() && c != 'K');
        let has_explicit_rri_digraph = middle.contains("rri") || term.contains("rri");
        let is_atomic_syllable = is_atomic_cv_syllable(&phonetic);
        let is_short_token = middle.chars().count() <= 3;

        let has_dominant_homophone = raw_candidates.iter().any(|c| {
            c.source != CandidateSource::DirectTransliteration
                && c.source != CandidateSource::SegmentedLattice
                && c.source != CandidateSource::TypoFallback
                && c.source != CandidateSource::TriePrefixAutocomplete
                && c.text != phonetic
                && (c.source == CandidateSource::Autocorrect
                    || c.source == CandidateSource::Loanword
                    || c.source == CandidateSource::PhoneticOverride
                    || (!is_primary_in_dict && self.database.is_exact_dictionary_word(&c.text))
                    || self.database.get_frequency(&c.text) >= 1000)
        });

        // A word is an emphatic clitic-ও form when:
        //   (a) it ends in the emphatic particle ও (excluding basic verbs like খাও, যাও, দাও, পাও, হও), OR
        //   (b) it is one of the Bengali adverbial clitic-o forms (এখনো, তখনো, কখনো, এমনো, কোনো).
        let is_clitic_o_word = |w: &str| -> bool {
            (w.ends_with('ও')
                && w != "খাও"
                && w != "যাও"
                && w != "দাও"
                && w != "পাও"
                && w != "হও"
                && w != "নেও"
                && w != "দেও")
                || w == "এখনো"
                || w == "তখনো"
                || w == "কখনো"
                || w == "এমনো"
                || w == "কোনো"
        };

        let ends_in_geminate_o = middle.len() >= 4 && {
            let b = middle.as_bytes();
            let n = b.len();
            b[n - 1] == b'o' && b[n - 2] == b[n - 3] && b[n - 2].is_ascii_alphabetic()
        };
        let has_clitic_o_candidate = middle.ends_with('o')
            && !(middle.ends_with("yo") && raw_candidates.iter().any(|c| c.text.ends_with("্য")))
            && !(middle.ends_with("rjo") || middle.ends_with("rzo") || middle.ends_with("jo"))
            && !raw_candidates.iter().any(|c| {
                c.text.ends_with('ো')
                    && (self.database.is_exact_dictionary_word(&c.text)
                        || self.database.trie.contains_exact(&c.text))
            })
            && !(ends_in_geminate_o
                && raw_candidates.iter().any(|c| {
                    !is_clitic_o_word(&c.text) && self.database.is_exact_dictionary_word(&c.text)
                }))
            && raw_candidates.iter().any(|c| {
                is_clitic_o_word(&c.text)
                    && self.database.is_exact_dictionary_word(&c.text)
                    && c.source != CandidateSource::TriePrefixAutocomplete
                    && c.source != CandidateSource::TypoFallback
            });

        let has_clitic_i_candidate = !has_explicit_rri_digraph
            && middle.ends_with('i')
            && !raw_candidates.iter().any(|c| {
                c.text.ends_with('ি')
                    && (self.database.is_exact_dictionary_word(&c.text)
                        || self.database.trie.contains_exact(&c.text))
            })
            && raw_candidates.iter().any(|c| {
                c.text.ends_with('ই')
                    && self.database.is_exact_dictionary_word(&c.text)
                    && c.source != CandidateSource::TriePrefixAutocomplete
                    && c.source != CandidateSource::TypoFallback
            });

        let has_ke_suffix_candidate = middle.len() >= 5
            && (middle.ends_with("ke") || middle.ends_with("Ke"))
            && raw_candidates.iter().any(|c| {
                c.text.ends_with("কে")
                    && self.database.is_exact_dictionary_word(&c.text)
                    && c.source != CandidateSource::TriePrefixAutocomplete
                    && c.source != CandidateSource::TypoFallback
            });

        let clitic_o_targets: Vec<String> = if has_clitic_o_candidate {
            raw_candidates
                .iter()
                .filter(|c| is_clitic_o_word(&c.text))
                .map(|c| c.text.clone())
                .collect()
        } else {
            Vec::new()
        };

        let clitic_i_targets: Vec<String> = if has_clitic_i_candidate {
            raw_candidates
                .iter()
                .filter(|c| c.text.ends_with('ই'))
                .map(|c| c.text.clone())
                .collect()
        } else {
            Vec::new()
        };

        // Phase 3: Formal Vocabulary Segmented Beam Expansion for Long Words (>= 8 chars)
        // For inputs >= 8 characters where candidate coverage is thin, test compound/sandhi splits
        // to discover formal words composed of prefix/root or root/suffix (e.g. চিকিৎসা+বিজ্ঞান, পরিবর্তন+শীলতা).
        if middle.len() >= 8 && raw_candidates.len() < 5 {
            let min_split = 3;
            let max_split = middle.len().saturating_sub(3);
            for split_idx in min_split..=max_split {
                if !middle.is_char_boundary(split_idx) {
                    continue;
                }
                let part1 = &middle[..split_idx];
                let part2 = &middle[split_idx..];
                let conv1 = self.convert_phonetic(part1);
                let conv2 = self.convert_phonetic(part2);

                let composite = format!("{}{}", conv1, conv2);
                if self.database.is_exact_dictionary_word(&composite) {
                    add_cand(
                        composite,
                        CandidateSource::ExactDictionary,
                        3000,
                        &mut raw_candidates,
                        &mut seen,
                    );
                }

                let sandhi_joined = crate::phonetic::morphology::apply_sandhi_join(&conv1, &conv2);
                if sandhi_joined != format!("{}{}", conv1, conv2)
                    && self.database.is_exact_dictionary_word(&sandhi_joined)
                {
                    add_cand(
                        sandhi_joined,
                        CandidateSource::MorphologicalInflection,
                        3200,
                        &mut raw_candidates,
                        &mut seen,
                    );
                }
            }
        }

        if !is_primary_in_dict && !has_explicit_intent {
            let split_cands = crate::phonetic::text_utils::collect_split_conjunct_candidates(
                middle,
                primary,
                |s| self.convert_phonetic(s),
            );
            for split_cand in split_cands {
                add_cand(
                    split_cand,
                    CandidateSource::DirectTransliteration,
                    1500,
                    &mut raw_candidates,
                    &mut seen,
                );
            }
        }

        let mut scored_candidates: Vec<(String, i32, RankFeatures)> =
            Vec::with_capacity(raw_candidates.len());
        let mut s2s_scratch = self.seq2seq.as_ref().map(|m| m.create_scratch());
        let learner_guard = self.database.learner.try_read().ok();
        let weights = learner_guard
            .as_ref()
            .map(|l| l.rank_weights)
            .unwrap_or_default();

        let flat_context: Vec<&str> = context.iter().flat_map(|s| s.split_whitespace()).collect();

        let prev = if self.config.ai_profile != AiProfile::Off && !flat_context.is_empty() {
            flat_context.last().copied()
        } else {
            None
        };
        let prev_prev = if self.config.ai_profile == AiProfile::Balanced && flat_context.len() >= 2
        {
            flat_context.get(flat_context.len() - 2).copied()
        } else {
            None
        };
        let prev_3 = if self.config.ai_profile == AiProfile::Balanced && flat_context.len() >= 3 {
            flat_context.get(flat_context.len() - 3).copied()
        } else {
            None
        };

        // Extended context fields ────────────────────────────────────────────
        //
        // is_sentence_initial: true when context is empty (start of text) OR the
        // last committed word ends with a sentence boundary marker (।, !, ?).
        let is_sentence_initial = context.is_empty()
            || context.last().copied().is_some_and(|w: &str| {
                let w = w.trim_end();
                w.ends_with('।') || w.ends_with('!') || w.ends_with('?')
            });

        // is_formal_register_context: true when the last committed word is a known
        // Bengali formal/academic discourse connector.
        const FORMAL_DISCOURSE_HEADS: &[&str] = &[
            "প্রসঙ্গত",
            "উল্লেখ্য",
            "উল্লেখযোগ্য",
            "বিবেচনায়",
            "বিবেচনা",
            "পরিপ্রেক্ষিতে",
            "প্রেক্ষাপটে",
            "সংক্ষেপে",
            "তদুপরি",
            "অন্যদিকে",
            "পাশাপাশি",
            "তবে",
            "যদিও",
            "তথাপি",
            "অর্থাৎ",
            "যেমন",
            "এতদসত্ত্বেও",
            "তাছাড়া",
            "এমনকি",
            "যেহেতু",
            "সেহেতু",
        ];
        let is_formal_register_context = context
            .last()
            .copied()
            .is_some_and(|w: &str| FORMAL_DISCOURSE_HEADS.contains(&w.trim_matches('।')));

        const CASUAL_DISCOURSE_HEADS: &[&str] = &[
            "রে",
            "মামা",
            "ব্রো",
            "দোস্ত",
            "কিরে",
            "নাকি",
            "আরে",
            "ভাই",
            "vai",
            "bro",
            "boss",
            "বস",
        ];
        let is_casual_register_context = context.iter().any(|&w| {
            let clean = w.trim_matches(|c: char| c.is_ascii_punctuation() || c == '।' || c == ',');
            CASUAL_DISCOURSE_HEADS.contains(&clean)
        });

        // neural_alpha: adaptive blending weight based on N-gram LM confidence and context.
        // Computed once here so it can be used both in ranking and as a feature.
        let ngram_top_log = prev.map(|p| self.ai_context.lm().score_candidate(prev_prev, None, p));
        let neural_alpha = if self.config.ai_profile == AiProfile::Balanced {
            lekhani_neural::compute_neural_alpha(ngram_top_log.unwrap_or(-6.0), true, context.len())
        } else {
            0.0
        };

        // Predict semantic candidates once per context using neural model (cached across keystrokes of a word)
        let neural_predictions: &[lekhani_neural::NeuralCandidate] =
            if let Some(ref np) = self.neural_predictor {
                if !context.is_empty() && self.config.ai_profile == AiProfile::Balanced {
                    if self.last_neural_ctx_hash != ctx_hash {
                        let joined = context.join(" ");
                        self.last_neural_predictions = np.predict_candidates(&joined, 16);
                        self.last_neural_ctx_hash = ctx_hash;
                    }
                    &self.last_neural_predictions
                } else {
                    &[]
                }
            } else {
                &[]
            };
        // ─────────────────────────────────────────────────────────────────────

        let candidate_ctx = CandidateContext {
            phonetic: &phonetic,
            primary,
            middle,
            term,
            has_dominant_homophone,
            has_explicit_intent,
            has_explicit_casing,
            has_backtick,
            has_explicit_rri_digraph,
            is_atomic_syllable,
            is_primary_in_dict,
            is_short_token,
            has_clitic_o_candidate,
            has_clitic_i_candidate,
            has_ke_suffix_candidate,
            clitic_o_targets: &clitic_o_targets,
            clitic_i_targets: &clitic_i_targets,
            lm_score: None,
            user_bigram_boost: 0,
            is_user_favored: false,
            is_user_learned: false,
            // Extended
            context_lm_score: None,
            gru_log_prob: None,
            neural_alpha,
            is_sentence_initial,
            is_formal_register_context,
            is_casual_register_context,
        };

        let has_exact_single_word = is_primary_in_dict
            || raw_candidates.iter().any(|c| {
                c.source != CandidateSource::SegmentedLattice
                    && !c.text.contains(' ')
                    && self.database.trie.contains_exact(&c.text)
            });

        let s2s_batch_scores: Vec<(usize, f32)> =
            if let (Some(s2s), Some(scratch)) = (self.seq2seq.as_ref(), s2s_scratch.as_mut()) {
                if !self.config.strict_avro_mode
                    && !has_explicit_intent
                    && !is_primary_in_dict
                    && term.len() >= 4
                    && term.len() <= 10
                    && raw_candidates.len() >= 2
                {
                    let mut batch_indices: Vec<usize> = Vec::with_capacity(2);
                    let mut batch_targets: Vec<&str> = Vec::with_capacity(2);
                    for (idx, c) in raw_candidates.iter().enumerate() {
                        if !c.text.is_ascii()
                            && !c.text.contains(' ')
                            && !matches!(
                                c.source,
                                CandidateSource::EmojiKeyword
                                    | CandidateSource::CodeShield
                                    | CandidateSource::SegmentedLattice
                                    | CandidateSource::TriePrefixAutocomplete
                                    | CandidateSource::TypoFallback
                            )
                            && c.text.chars().count() <= 12
                        {
                            batch_indices.push(idx);
                            batch_targets.push(&c.text);
                            if batch_indices.len() == 2 {
                                break;
                            }
                        }
                    }
                    if batch_targets.len() >= 2
                        || batch_indices
                            .iter()
                            .any(|&i| raw_candidates[i].source == CandidateSource::NeuralTransducer)
                    {
                        let scores = s2s.score_sequences_batch(term, &batch_targets, scratch);
                        batch_indices.into_iter().zip(scores).collect()
                    } else {
                        Vec::new()
                    }
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            };

        for (cand_idx, cand) in raw_candidates.iter().enumerate() {
            if cand.source == CandidateSource::CodeShield {
                scored_candidates.push((cand.text.clone(), 60000, RankFeatures::default()));
                continue;
            }
            if cand.source == CandidateSource::SegmentedLattice {
                let boost = if has_exact_single_word
                    || has_dominant_homophone
                    || preferred_loanword.is_some()
                {
                    cand.initial_boost.min(2500)
                } else {
                    cand.initial_boost + 6000
                };
                let feats = RankFeatures {
                    is_in_dict: 1.0,
                    ..Default::default()
                };
                scored_candidates.push((cand.text.clone(), boost, feats));
                continue;
            }

            let morph_analyzer = crate::morpheme::BengaliMorphAnalyzer::new();
            let is_in_dict = self.database.is_exact_dictionary_word(&cand.text);
            let mut freq = self.database.get_frequency(&cand.text);
            let trie_contains = self.database.trie.contains_exact(&cand.text);
            let is_clitic_o = is_clitic_o_word(&cand.text);

            let decomp = morph_analyzer.decompose(&cand.text);

            if freq == 0 {
                if let Some(ref d) = decomp {
                    let root_freq = self.database.get_frequency(d.root);
                    if root_freq > 0 {
                        freq = (root_freq * 3 / 4).max(50);
                    }
                }
            }

            let lm_score = if cand.source != CandidateSource::EmojiKeyword && !cand.text.is_ascii()
            {
                let direct_score = self
                    .ai_context
                    .lm()
                    .score_candidate(prev_prev, prev, &cand.text);
                if let Some(ref d) = decomp {
                    let root_score = self
                        .ai_context
                        .lm()
                        .score_candidate(prev_prev, prev, d.root);
                    let inflected_score =
                        morph_analyzer.estimate_inflected_score(root_score, d.category);
                    Some(direct_score.max(inflected_score))
                } else {
                    Some(direct_score)
                }
            } else {
                None
            };

            // Replace noisy dictionary.json frequencies with real corpus LM unigram signal:
            // - Unattested low-band entries (freq <= 150, lm <= -5.9) are demoted to 1.
            // - Attested corpus words use corpus unigram log-prob to derive clean frequency,
            //   preventing stale dictionary.json counts (e.g. আসব: 9500) from overriding context/phonetics.
            let corpus_uni =
                if cand.source != CandidateSource::EmojiKeyword && !cand.text.is_ascii() {
                    let u = if prev.is_none() && prev_prev.is_none() {
                        lm_score.unwrap_or(-6.0)
                    } else {
                        self.ai_context.lm().score_candidate(None, None, &cand.text)
                    };
                    Some(u)
                } else {
                    None
                };
            if let Some(u) = corpus_uni {
                if u <= -5.9 {
                    if freq > 0 && freq <= 150 {
                        freq = 1;
                    }
                } else {
                    // Map log10 unigram [-5.9, -1.5] -> [10, 65535]
                    let scaled = ((u + 6.0).clamp(0.0, 4.8) / 4.8) * 16.0;
                    freq = (2.0_f32.powf(scaled) as u32).clamp(10, 65535);
                }
            }

            // Context-conditioned LM score using 3-word context (fourgram) for extended feature.
            let context_lm_score = if prev.is_some()
                && self.config.ai_profile == AiProfile::Balanced
                && cand.source != CandidateSource::EmojiKeyword
            {
                let s = self
                    .ai_context
                    .lm()
                    .score_candidate_fourgram(prev_3, prev_prev, prev, &cand.text);
                Some(s)
            } else {
                None
            };

            let user_bigram_boost = if let (Some(p), Some(l)) = (prev, learner_guard.as_ref()) {
                l.get_user_bigram_boost(p, &cand.text)
            } else {
                0
            };

            let is_user_favored = candidate_memory
                .get(term)
                .or_else(|| candidate_memory.get(middle))
                .or_else(|| candidate_memory.get(&phonetic))
                .or_else(|| {
                    learner_guard
                        .as_ref()
                        .and_then(|l| l.candidate_memory.get(term))
                })
                .or_else(|| {
                    learner_guard
                        .as_ref()
                        .and_then(|l| l.candidate_memory.get(middle))
                })
                .or_else(|| {
                    learner_guard
                        .as_ref()
                        .and_then(|l| l.candidate_memory.get(&phonetic))
                })
                == Some(&cand.text);

            let is_user_learned = learner_guard
                .as_ref()
                .is_some_and(|l| l.learned_words.contains(&cand.text));

            let s2s_log_prob = s2s_batch_scores
                .iter()
                .find(|&&(i, _)| i == cand_idx)
                .map(|&(_, s)| s);

            let cand_gru_log_prob = match (
                if !neural_predictions.is_empty() {
                    neural_predictions
                        .iter()
                        .find(|nc| nc.word == cand.text)
                        .map(|nc| nc.log_prob)
                } else {
                    None
                },
                s2s_log_prob,
            ) {
                (Some(g), Some(s)) => Some(0.5 * (g + s)),
                (Some(g), None) => Some(g),
                (None, Some(s)) => Some(s),
                (None, None) => None,
            };

            let per_cand_ctx = CandidateContext {
                lm_score,
                user_bigram_boost,
                is_user_favored,
                is_user_learned,
                context_lm_score,
                gru_log_prob: cand_gru_log_prob,
                ..candidate_ctx
            };

            let features = extract_candidate_features(
                cand,
                is_in_dict,
                freq,
                trie_contains,
                &per_cand_ctx,
                is_clitic_o,
            );
            let score = cand.initial_boost + weights.compute_score(&features);
            scored_candidates.push((cand.text.clone(), score, features));
        }

        scored_candidates.sort_by_key(|a| std::cmp::Reverse(a.1));
        // When explicit Avro syntax/casing is detected, strict_avro_mode is active,
        // or an explicit geminate was collapsed by dictionary/fuzzy,
        // ensure the direct transliteration candidate (phonetic) is locked at Slot 0 and protected against LM demotion.
        let should_lock_direct = !is_tech_collocation
            && (has_explicit_intent
                || self.config.strict_avro_mode
                || self.config.ai_profile == AiProfile::Off
                || (is_explicit_geminate
                    && scored_candidates
                        .first()
                        .map(|(t, _, _)| !t.contains('্'))
                        .unwrap_or(false)));

        let mut preferred_slot0_locked = should_lock_direct;
        if should_lock_direct {
            if let Some(pos) = scored_candidates
                .iter()
                .position(|(t, _, _)| t == &phonetic)
            {
                if pos > 0 {
                    let direct = scored_candidates.remove(pos);
                    scored_candidates.insert(0, direct);
                }
            }
        } else if let Some(ref pref) = preferred_word {
            // Supervised override, autocorrect, or remembered candidate takes Slot 0
            if let Some(pos) = scored_candidates.iter().position(|(t, _, _)| t == pref) {
                let is_memory_or_ac = candidate_memory.get(term).is_some()
                    || candidate_memory.get(middle).is_some()
                    || learner_guard.as_ref().is_some_and(|l| {
                        l.candidate_memory.contains_key(term)
                            || l.candidate_memory.contains_key(middle)
                    })
                    || self
                        .database
                        .get_autocorrect_raw_filtered(middle, self.config.enable_banglish_shorthand)
                        .is_some()
                    || preferred_override.as_ref().is_some_and(|o| o == pref)
                    || preferred_loanword.as_ref().is_some_and(|l| l == pref);
                if is_memory_or_ac {
                    preferred_slot0_locked = true;
                }
                if pos > 0 {
                    let top_score = scored_candidates[0].1;
                    let pref_score = scored_candidates[pos].1;
                    if is_memory_or_ac || pref_score + 1000 >= top_score {
                        let mut fav = scored_candidates.remove(pos);
                        fav.2.is_exact_phonetic = 1.0;
                        scored_candidates.insert(0, fav);
                    }
                }
            }
        } else if let Some(ref seg_top) = best_segmented {
            if !is_primary_in_dict && preferred_word.is_none() {
                if let Some(pos) = scored_candidates.iter().position(|(t, _, _)| t == seg_top) {
                    if pos > 0 {
                        let seg_item = scored_candidates.remove(pos);
                        scored_candidates.insert(0, seg_item);
                    }
                    preferred_slot0_locked = true;
                }
            }
        }
        drop(learner_guard);

        // Explicit verbal inflection fidelity: If the user explicitly typed an inflection ending in
        // 'cho', prioritize the 'ো'-inflected form over un-inflected dictionary stems
        // (e.g. korcho->করছো), and purge nonsensical trailing 'বও' / 'ছও' artifacts.
        let is_explicit_o_ending = (middle.ends_with("bo")
            || (middle.ends_with("cho") && middle != "accho"))
            && !middle.contains('`');
        let mut explicit_o_promoted = false;
        if is_explicit_o_ending {
            scored_candidates.retain(|(t, _, _)| !t.ends_with("বও") && !t.ends_with("ছও"));
            if middle.ends_with("cho") && !preferred_slot0_locked && preferred_override.is_none() {
                let morph_analyzer = crate::morpheme::BengaliMorphAnalyzer::new();
                if let Some(pos) = scored_candidates.iter().position(|(t, _, _)| {
                    t.ends_with('ো')
                        && (self.database.is_exact_dictionary_word(t)
                            || self.database.trie.contains_exact(t)
                            || morph_analyzer
                                .decompose(t)
                                .is_some_and(|d| self.database.is_exact_dictionary_word(d.root)))
                }) {
                    if pos > 0 {
                        let o_cand = scored_candidates.remove(pos);
                        scored_candidates.insert(0, o_cand);
                    }
                    explicit_o_promoted = true;
                }
            }
        }

        // Honorific Agreement Invariant: Concordant verbs sit at Slot 1 (index 1) when there is an honorific clash,
        // NEVER overriding Slot 0. If the typed input is already concordant or an orthographic variant of the concordant
        // verb (e.g. khaben -> খাবেন, jaben -> যাবেন), concordant verb stays at Slot 0.
        if let Some(ref conc) = concordant_verb_str {
            let typed_verb = preferred_override.as_deref().unwrap_or(&phonetic);
            if typed_verb == conc {
                // Typed verb IS the concordant verb: ensure it sits at Slot 0.
                if let Some(pos) = scored_candidates.iter().position(|(t, _, _)| t == conc) {
                    if pos != 0 {
                        let item = scored_candidates.remove(pos);
                        scored_candidates.insert(0, item);
                    }
                }
            } else if lekhani_ai::AnvayaAgreementEngine::is_honorific_shift(typed_verb, conc) {
                // Genuine honorific register clash (e.g. 'aso' [Familiar] after 'আপনি' [Formal]):
                // Slot 0 strictly retains typed verb; concordant verb sits at Slot 1.
                if let Some(pos) = scored_candidates
                    .iter()
                    .position(|(t, _, _)| t == typed_verb)
                {
                    if pos != 0 {
                        let item = scored_candidates.remove(pos);
                        scored_candidates.insert(0, item);
                    }
                }
                if let Some(pos) = scored_candidates.iter().position(|(t, _, _)| t == conc) {
                    if pos != 1 {
                        let item = scored_candidates.remove(pos);
                        scored_candidates.insert(1.min(scored_candidates.len()), item);
                    }
                }
            } else {
                // Not an honorific shift (e.g. Banglish digraph 'jaben' -> 'যাবেন' vs 'জাবেন').
                // If concordant verb is in dictionary and typed_verb is not, promote concordant verb to Slot 0.
                let typed_in_dict = self.database.is_exact_dictionary_word(typed_verb);
                let conc_in_dict = self.database.is_exact_dictionary_word(conc);
                let typed_is_verb =
                    lekhani_ai::AnvayaAgreementEngine::classify_verb_tier(typed_verb)
                        != lekhani_ai::VerbConjugationTier::Neutral;
                let conc_better_lm = if let Some(last_tok) = context.last() {
                    let score_conc =
                        self.ai_context
                            .lm()
                            .score_candidate(None, Some(last_tok), conc);
                    let score_typed =
                        self.ai_context
                            .lm()
                            .score_candidate(None, Some(last_tok), typed_verb);
                    score_conc > score_typed + 0.3
                } else {
                    false
                };
                if conc_in_dict && (!typed_in_dict || !typed_is_verb || conc_better_lm) {
                    if let Some(pos) = scored_candidates.iter().position(|(t, _, _)| t == conc) {
                        if pos != 0 {
                            let item = scored_candidates.remove(pos);
                            scored_candidates.insert(0, item);
                        }
                    }
                }
            }
        }

        // Reading-context disambiguation: "por*" after a reading noun ("বই", "পত্রিকা", etc.)
        // means "পড়-" (to read), not "পর-" (to wear).
        let mut reading_context_promoted = false;
        if middle.starts_with("por")
            && context.iter().any(|c| {
                matches!(
                    *c,
                    "বই" | "পত্রিকা"
                        | "খবর"
                        | "গল্প"
                        | "কবিতা"
                        | "উপন্যাস"
                        | "পড়া"
                        | "ক্লাস"
                        | "পাঠ"
                )
            })
        {
            let prefer_o = middle.ends_with("cho");
            let pos = if prefer_o {
                scored_candidates
                    .iter()
                    .position(|(t, _, _)| t.starts_with("পড়") && t.ends_with('ো'))
                    .or_else(|| {
                        scored_candidates
                            .iter()
                            .position(|(t, _, _)| t.starts_with("পড়"))
                    })
            } else {
                scored_candidates
                    .iter()
                    .position(|(t, _, _)| t.starts_with("পড়"))
            };
            if let Some(pos) = pos {
                if pos > 0 {
                    let read_cand = scored_candidates.remove(pos);
                    scored_candidates.insert(0, read_cand);
                }
                reading_context_promoted = true;
            }
        }

        // (moved contextual homophone & collocation disambiguation after reranker for zero-alloc & finality)

        // Phase 1a: Initial Vowel Statistical Reranker (A2)
        // When top candidate starts with 'আ' and user typed ambiguous single 'a',
        // check whether an 'অ'-prefixed form exists in candidates or dictionary.
        let is_a_ambiguous = middle.len() >= 2
            && (middle.starts_with('a') || middle.starts_with('A'))
            && !middle.starts_with("aa")
            && !middle.starts_with("Aa")
            && !middle.starts_with("aA")
            && !middle.starts_with("AA")
            && !should_lock_direct
            && !self.config.strict_avro_mode
            && preferred_override.is_none()
            && !scored_candidates.is_empty();

        if is_a_ambiguous {
            let top_cand_vowel_prefix = if scored_candidates[0].0.starts_with('আ') {
                Some('আ'.len_utf8())
            } else if scored_candidates[0].0.starts_with('এ') {
                Some('এ'.len_utf8())
            } else {
                None
            };
            if let Some(prefix_len) = top_cand_vowel_prefix {
                let top_cand = scored_candidates[0].0.clone();
                let tail = &top_cand[prefix_len..];
                let o_equivalent = format!("অ{}", tail);

                let o_pos = scored_candidates
                    .iter()
                    .position(|(t, _, _)| t == &o_equivalent);
                let o_in_dict = self.database.is_exact_dictionary_word(&o_equivalent)
                    || self.database.trie.contains_exact(&o_equivalent);
                let top_in_dict = self.database.is_exact_dictionary_word(&top_cand)
                    || self.database.trie.contains_exact(&top_cand)
                    || (top_cand.ends_with('ও')
                        && self.database.is_exact_dictionary_word(
                            &top_cand[..top_cand.len() - 'ও'.len_utf8()],
                        ));

                let should_promote_o = if !top_in_dict && o_in_dict {
                    true
                } else if top_in_dict && o_in_dict {
                    let prev1 = context.last().copied();
                    let prev2 = if context.len() >= 2 {
                        Some(context[context.len() - 2])
                    } else {
                        None
                    };
                    let prev3 = if context.len() >= 3 {
                        Some(context[context.len() - 3])
                    } else {
                        None
                    };

                    let score_top = self
                        .ai_context
                        .lm()
                        .score_candidate_fourgram(prev3, prev2, prev1, &top_cand);
                    let score_o = self.ai_context.lm().score_candidate_fourgram(
                        prev3,
                        prev2,
                        prev1,
                        &o_equivalent,
                    );

                    if (score_o - score_top).abs() < 1e-4 {
                        let freq_o = self.database.get_frequency(&o_equivalent);
                        let freq_top = self.database.get_frequency(&top_cand);
                        freq_o >= (freq_top as f32 * 1.5) as u32 || (freq_top == 0 && freq_o > 0)
                    } else {
                        score_o > score_top
                    }
                } else {
                    false
                };

                if should_promote_o {
                    if let Some(pos) = o_pos {
                        if pos > 0 {
                            let item = scored_candidates.remove(pos);
                            scored_candidates.insert(0, item);
                        }
                    } else if o_in_dict {
                        let freq = self.database.get_frequency(&o_equivalent);
                        let per_cand_ctx = CandidateContext {
                            lm_score: None,
                            user_bigram_boost: 0,
                            is_user_favored: false,
                            is_user_learned: false,
                            context_lm_score: None,
                            gru_log_prob: None,
                            ..candidate_ctx
                        };
                        let features = extract_candidate_features(
                            &CandidateHypothesis {
                                text: o_equivalent.clone(),
                                source: CandidateSource::ExactDictionary,
                                initial_boost: 4200,
                            },
                            true,
                            freq,
                            true,
                            &per_cand_ctx,
                            false,
                        );
                        let score = 4200 + weights.compute_score(&features);
                        scored_candidates.insert(0, (o_equivalent, score, features));
                    }
                } else if !top_in_dict {
                    // If top candidate is unverified non-dictionary text, see if any candidate starting with 'অ' is in dict
                    if let Some(pos) = scored_candidates.iter().position(|(t, _, _)| {
                        t.starts_with('অ')
                            && (self.database.is_exact_dictionary_word(t)
                                || self.database.trie.contains_exact(t))
                    }) {
                        if pos > 0 {
                            let item = scored_candidates.remove(pos);
                            scored_candidates.insert(0, item);
                        }
                    }
                }
            }
        }

        // Phase 1: Context-Gated Bidirectional LM Re-sort Pass
        //
        // If we have preceding context AND there are ≥2 dictionary candidates competing
        // (i.e. potential homophones), run a final pass through ContextScorer which applies
        // a richer bidirectional LM model + personal overlay — both of which are NOT
        // captured by the per-candidate `lm_score` feature baked into the initial sort.
        //
        // This re-sort is zero-allocation (in-place) and runs only when it can make
        // a meaningful difference: ≥2 non-trivial candidates with context available.
        //
        // Note: Explicit Avro intent and Anvaya-governed concordant pairs completely bypass this pass.
        let has_english_tech_passthrough = preferred_loanword
            .as_deref()
            .map(|l| !l.chars().any(|c| c.is_bengali()))
            .unwrap_or(false);

        let top_is_override = preferred_override.as_ref().is_some_and(|ov| {
            let matches_top = scored_candidates
                .first()
                .map(|(t, _, _)| t == ov)
                .unwrap_or(false);
            let has_homophone_competitor = scored_candidates
                .iter()
                .take(3)
                .skip(1)
                .any(|(t, _, _)| lekhani_ai::are_bengali_homophones(ov, t));
            matches_top && !has_homophone_competitor
        });

        if self.config.ai_profile != AiProfile::Off
            && !has_explicit_intent
            && !self.config.strict_avro_mode
            && concordant_verb_str.is_none()
            && !top_is_override
            && !is_explicit_geminate
            && !context.is_empty()
            && scored_candidates.len() >= 2
            && !is_contextual_override
            && !reading_context_promoted
            && !explicit_o_promoted
            && !has_english_tech_passthrough
        {
            let top_is_exact = scored_candidates[0].2.is_exact_phonetic > 0.5;
            let top_is_exact_dict = top_is_exact && scored_candidates[0].2.is_in_dict > 0.5;
            let top_text = &scored_candidates[0].0;
            let rerank_limit = scored_candidates.len().min(8);
            let mut top_texts: Vec<String> = scored_candidates[..rerank_limit]
                .iter()
                .filter(|(t, _, f)| {
                    if top_is_exact_dict {
                        f.is_exact_phonetic > 0.5
                            || (f.is_in_dict > 0.5
                                && (has_ambig_override
                                    || lekhani_ai::are_bengali_homophones(top_text, t)))
                    } else {
                        !top_is_exact
                            || f.is_exact_phonetic > 0.5
                            || (f.is_in_dict > 0.5
                                && f.source_weight >= 0.0
                                && f.phonetic_similarity >= -1.0)
                    }
                })
                .map(|(t, _, _)| t.clone())
                .collect();

            if top_texts.len() >= 2 {
                self.ai_context.rank_candidates_in_place_bidirectional(
                    context,
                    right_word,
                    &mut top_texts,
                );

                let mut reordered = Vec::with_capacity(top_texts.len());
                for text in &top_texts {
                    if let Some(pos) = scored_candidates.iter().position(|(t, _, _)| t == text) {
                        reordered.push(scored_candidates.remove(pos));
                    }
                }
                for item in reordered.into_iter().rev() {
                    scored_candidates.insert(0, item);
                }
            }
        }

        let mut candidates: Vec<(String, RankFeatures)> = Vec::with_capacity(8);
        let has_english = include_english && scored_candidates.iter().any(|(c, _, _)| c == term);
        let has_emoji = scored_candidates
            .iter()
            .any(|(c, _, _)| kw_emojis.contains(c));
        let first_emoji = scored_candidates
            .iter()
            .find(|(c, _, _)| kw_emojis.contains(c))
            .map(|(c, _, f)| (c.clone(), *f));

        let text_target_len = match (has_english, has_emoji) {
            (true, true) => 6,
            (true, false) | (false, true) => 7,
            (false, false) => 8,
        };

        let mut text_cands = Vec::with_capacity(8);
        for (c, _, f) in &scored_candidates {
            if (c == term
                && !is_code
                && (!is_tech_collocation || preferred_word.as_deref() != Some(c.as_str())))
                || kw_emojis.contains(c)
            {
                continue;
            }
            if text_cands.len() < text_target_len {
                text_cands.push((c.clone(), *f));
            }
        }

        if let Some((em, em_f)) = first_emoji {
            let insert_pos = 3.min(text_cands.len());
            for (idx, (c, f)) in text_cands.into_iter().enumerate() {
                if idx == insert_pos {
                    candidates.push((em.clone(), em_f));
                }
                candidates.push((c, f));
            }
            if candidates.len() <= insert_pos && !candidates.iter().any(|(c, _)| c == &em) {
                candidates.push((em, em_f));
            }
        } else {
            candidates.extend(text_cands);
        }

        if has_english && !candidates.iter().any(|(c, _)| c == term) {
            candidates.push((term.to_string(), RankFeatures::default()));
        }

        // Apply pre and post punctuation to candidates
        let mut final_candidates = Vec::with_capacity(candidates.len());
        let mut final_features = Vec::with_capacity(candidates.len());
        let pre_converted = self.convert_phonetic(pre);
        let post_converted = self.convert_phonetic(post);

        for (cand, feat) in candidates {
            let norm_cand = fix_chandra_bindu_position(&cand);
            if (pre.is_empty() && post.is_empty()) || norm_cand == term {
                final_candidates.push(norm_cand);
            } else {
                final_candidates.push(format!("{}{}{}", pre_converted, norm_cand, post_converted));
            }
            final_features.push(feat);
        }

        self.last_computed_features = final_features;

        // ── Seq2Seq Safety-Net Fallback ─────────────────────────────────────────
        if final_candidates.is_empty() && middle.len() >= 3 {
            if let (Some(s2s), Some(scratch)) = (
                self.seq2seq.as_ref().map(Arc::clone),
                self.seq2seq_scratch.as_mut(),
            ) {
                let s2s_cands = s2s.transliterate(middle, 2, scratch);
                for sc in s2s_cands {
                    if !sc.is_empty() && !final_candidates.contains(&sc) {
                        final_candidates.push(sc);
                    }
                }
            }
        }
        // ──────────────────────────────────────────────────────────────────────

        // ── BangalUni Intelligent Compound Lattice & Reranker Engine ───────────
        if !self.config.strict_avro_mode
            && !has_explicit_intent
            && !is_code
            && !is_tech_collocation
            && !has_english_tech_passthrough
            && !is_contextual_override
            && !reading_context_promoted
            && !explicit_o_promoted
            && preferred_loanword.is_none()
            && !self.is_reranking
            && pre.is_empty()
            && post.is_empty()
            && !final_candidates.is_empty()
        {
            self.is_reranking = true;
            let lower_term = middle.to_ascii_lowercase();

            // 1. Exact dictionary match lockout:
            // If the current top candidate is already an exact dictionary or trie word,
            // never allow compound splitting to prepend a longer word ahead of it!
            let top_is_dict_word = final_candidates
                .first()
                .map(|w| {
                    self.database.is_exact_dictionary_word(w)
                        || self.database.trie.contains_exact(w)
                })
                .unwrap_or(false);

            // 2. Unspaced 2-stem compound candidates (avoid overriding explicit supervised overrides or exact dictionary words)
            let has_override = self.database.lookup_override(&lower_term).is_some();
            if !has_override {
                let compounds =
                    super::compound::CompoundSplitter::split_compound(&lower_term, self);
                if !compounds.is_empty() {
                    for comp in compounds.into_iter().rev() {
                        final_candidates.retain(|c| c != &comp.word);
                        if !top_is_dict_word {
                            final_candidates.insert(0, comp.word);
                        } else {
                            let insert_pos = 1.min(final_candidates.len());
                            final_candidates.insert(insert_pos, comp.word);
                        }
                    }
                }
            }

            // 3. English Loanword Initial 'au' -> 'o' resolution (auxfordey -> oxfordey -> অক্সফোর্ডে)
            if !has_override && lower_term.starts_with("au") && lower_term.len() >= 4 {
                let o_form = lower_term.replacen("au", "o", 1);
                let empty_mem = hashbrown::HashMap::new();
                let (o_cands, _) = self.suggest(&o_form, false, true, &empty_mem);
                if let Some(first_o) = o_cands.first() {
                    if self.database.is_exact_dictionary_word(first_o)
                        || self.database.trie.contains_exact(first_o)
                    {
                        final_candidates.retain(|c| c != first_o);
                        final_candidates.insert(0, first_o.clone());
                    }
                }
            }

            // 4. Intelligent Contextual Reranker (do not override explicit user favorite in candidate_memory)
            let has_user_favorite = candidate_memory.contains_key(term)
                || candidate_memory.contains_key(middle)
                || candidate_memory.contains_key(&phonetic)
                || candidate_memory.contains_key(&lower_term);
            if !has_user_favorite {
                super::reranker::CandidateReranker::rerank(
                    &lower_term,
                    &mut final_candidates,
                    self,
                );
            }

            self.is_reranking = false;
        }
        // ──────────────────────────────────────────────────────────────────────

        // Contextual homophone & collocation disambiguation (zero-alloc, bidirectional)
        super::contextual_rules::apply_contextual_homophone_rules_with_right(
            middle,
            context,
            right_word,
            pre,
            post,
            self.config.strict_avro_mode,
            has_explicit_intent,
            &mut final_candidates,
        );

        // Non-destructive Bengali spelling suggestion boost:
        // If Slot 0 matches a known wrong spelling, surface its canonical form
        // right behind it (Slot 1) without overwriting the user's literal input.
        if !self.database.spellfix.is_empty()
            && !candidate_memory.contains_key(term)
            && !candidate_memory.contains_key(middle)
            && !candidate_memory.contains_key(&phonetic)
        {
            if let Some(correction) = final_candidates
                .first()
                .and_then(|c| self.database.lookup_spellfix(c))
            {
                if let Some(existing_idx) = final_candidates.iter().position(|c| c == correction) {
                    if existing_idx > 1 {
                        let word = final_candidates.remove(existing_idx);
                        final_candidates.insert(1, word);
                    }
                } else {
                    let insert_at = 1.min(final_candidates.len());
                    final_candidates.insert(insert_at, correction.to_string());
                }
            }
        }

        self.last_computed_candidates = final_candidates.clone();

        // Cache the computed candidates for instant sub-millisecond retrieval (bounded to 128 entries)
        // Only cache final top-level suggestions, never internal probe queries during reranking
        if !self.is_reranking {
            if self.cache.len() >= 128 {
                self.cache.clear();
            }
            self.cache.insert(
                cache_key,
                (
                    final_candidates.clone(),
                    self.last_computed_features.clone(),
                    self.last_lps_chips.clone(),
                ),
            );
        }

        // Determine previously selected candidate index
        let selected_index = if let Some(fav) = candidate_memory
            .get(term)
            .or_else(|| candidate_memory.get(middle))
            .or_else(|| candidate_memory.get(&phonetic))
        {
            final_candidates.iter().position(|c| c == fav).unwrap_or(0)
        } else {
            0
        };

        (final_candidates, selected_index)
    }
}

#[path = "suggestion_helpers.rs"]
mod helpers;

fn is_bengali_consonant_char(ch: char) -> bool {
    ('\u{0995}'..='\u{09B9}').contains(&ch)
        || ('\u{09DC}'..='\u{09DF}').contains(&ch)
        || ch == '\u{09CE}'
}

fn collect_lps_ortho_and_inflected_hits(
    middle: &str,
    lps_top: &str,
    lps_texts: &[String],
    database: &PhoneticDatabase,
    is_classic: bool,
) -> Vec<(String, CandidateSource, i32)> {
    let mut out = Vec::with_capacity(6);
    if lps_top.is_empty() || lps_top.is_ascii() {
        return out;
    }
    let hit_source = if is_classic {
        CandidateSource::LpsLattice
    } else {
        CandidateSource::PhoneticOverride
    };
    let hit_boost = if is_classic { 4600 } else { 12000 };

    let mut push_if_dict = |probe: String| {
        if (database.is_exact_dictionary_word(&probe) || database.trie.contains_exact(&probe))
            && probe != lps_top
            && !out.iter().any(|(w, _, _)| w == &probe)
        {
            out.push((probe, hit_source, hit_boost));
        }
    };

    if lps_top.contains('খ') {
        push_if_dict(lps_top.replacen('খ', "ক্ষ", 1));
    }
    if lps_top.contains("ক্ষ") {
        push_if_dict(lps_top.replacen("ক্ষ", "খ", 1));
    }

    let chars: Vec<char> = lps_top.chars().collect();
    for (idx, &ch) in chars.iter().enumerate() {
        if is_bengali_consonant_char(ch)
            && idx + 1 < chars.len()
            && (matches!(chars[idx + 1], 'া' | 'ে') || is_bengali_consonant_char(chars[idx + 1]))
        {
            let mut probe = Vec::with_capacity(chars.len() + 2);
            probe.extend_from_slice(&chars[..=idx]);
            probe.push('্');
            probe.push('য');
            probe.extend_from_slice(&chars[idx + 1..]);
            push_if_dict(probe.iter().collect());
            if chars[idx + 1] == 'া' {
                let mut probe_drop_aa = Vec::with_capacity(chars.len() + 1);
                probe_drop_aa.extend_from_slice(&chars[..=idx]);
                probe_drop_aa.push('্');
                probe_drop_aa.push('য');
                probe_drop_aa.extend_from_slice(&chars[idx + 2..]);
                push_if_dict(probe_drop_aa.iter().collect());
            }
        }
        if ch == 'র' && idx + 1 < chars.len() && is_bengali_consonant_char(chars[idx + 1]) {
            let mut probe = Vec::with_capacity(chars.len() + 1);
            probe.extend_from_slice(&chars[..=idx]);
            probe.push('্');
            probe.extend_from_slice(&chars[idx + 1..]);
            push_if_dict(probe.iter().collect());
        }
        // Probe Ref -> R-phola metathesis (e.g. পরথম/পর্থম -> প্রথম).
        if idx > 0
            && is_bengali_consonant_char(chars[idx - 1])
            && ch == 'র'
            && chars.get(idx + 1) == Some(&'্')
        {
            let mut probe = Vec::with_capacity(chars.len());
            probe.extend_from_slice(&chars[..idx]);
            probe.push('্');
            probe.push('র');
            probe.extend_from_slice(&chars[idx + 2..]);
            push_if_dict(probe.iter().collect());
        }
        if is_bengali_consonant_char(ch)
            && ch != 'র'
            && idx + 1 < chars.len()
            && chars[idx + 1] == 'র'
        {
            let mut probe = Vec::with_capacity(chars.len() + 1);
            probe.extend_from_slice(&chars[..=idx]);
            probe.push('্');
            probe.extend_from_slice(&chars[idx + 1..]);
            push_if_dict(probe.iter().collect());
        }
    }

    // Inflected stem recovery when lps_top is not itself an exact dictionary word
    if !(database.is_exact_dictionary_word(lps_top) || database.trie.contains_exact(lps_top)) {
        const SUFFIXES: &[(&str, &str)] = &[
            ("গুলো", "গুলো"),
            ("গুলা", "গুলা"),
            ("দের", "দের"),
            ("টার", "টার"),
            ("টির", "টির"),
            ("তার", "টার"),
            ("তির", "টির"),
            ("টায়", "টায়"),
            ("টিতে", "টিতে"),
            ("তে", "তে"),
            ("কে", "কে"),
            ("ের", "ের"),
            ("টা", "টা"),
            ("টি", "টি"),
            ("তা", "টা"),
            ("তি", "টি"),
            ("রা", "রা"),
            ("য়", "য়"),
            ("ে", "ে"),
        ];
        for base in lps_texts.iter().take(4) {
            for &(raw_suf, out_suf) in SUFFIXES {
                if let Some(stem) = base.strip_suffix(raw_suf) {
                    if stem.chars().count() < 3 {
                        continue;
                    }
                    let stem_chars: Vec<char> = stem.chars().collect();
                    let mut check_stem = |probe_stem: String| {
                        if database.is_exact_dictionary_word(&probe_stem)
                            || database.trie.contains_exact(&probe_stem)
                        {
                            let inflected = format!("{probe_stem}{out_suf}");
                            if !out.iter().any(|(w, _, _)| w == &inflected) {
                                out.push((inflected, hit_source, hit_boost - 100));
                            }
                        }
                    };
                    if stem.contains('খ') {
                        check_stem(stem.replacen('খ', "ক্ষ", 1));
                    }
                    for (idx, &ch) in stem_chars.iter().enumerate() {
                        if is_bengali_consonant_char(ch)
                            && idx + 1 < stem_chars.len()
                            && (matches!(stem_chars[idx + 1], 'া' | 'ে')
                                || is_bengali_consonant_char(stem_chars[idx + 1]))
                        {
                            let mut probe = Vec::with_capacity(stem_chars.len() + 2);
                            probe.extend_from_slice(&stem_chars[..=idx]);
                            probe.push('্');
                            probe.push('য');
                            probe.extend_from_slice(&stem_chars[idx + 1..]);
                            check_stem(probe.iter().collect());
                        }
                        if ch == 'র'
                            && idx + 1 < stem_chars.len()
                            && is_bengali_consonant_char(stem_chars[idx + 1])
                        {
                            let mut probe = Vec::with_capacity(stem_chars.len() + 1);
                            probe.extend_from_slice(&stem_chars[..=idx]);
                            probe.push('্');
                            probe.extend_from_slice(&stem_chars[idx + 1..]);
                            check_stem(probe.iter().collect());
                        }
                    }
                    if !out.is_empty() {
                        break;
                    }
                }
            }
            if !out.is_empty() {
                break;
            }
        }
    }

    // Preserve o = অ at Slot 0 while offering ো-kar fallback in Slots 1..5
    if (middle.ends_with('o') || middle.ends_with('O'))
        && chars
            .last()
            .is_some_and(|&last| is_bengali_consonant_char(last))
    {
        let okar = format!("{lps_top}ো");
        if !out.iter().any(|(w, _, _)| w == &okar) {
            out.push((okar, CandidateSource::LpsLattice, 4400));
        }
    }
    out
}

fn enrich_lps_chips(
    middle: &str,
    lps_top: &str,
    chips: &mut Vec<lekhani_parser::lps::LpsLetterChip>,
) {
    if lps_top.is_empty() || lps_top.is_ascii() {
        return;
    }
    let has_latin_o = middle.bytes().any(|b| b == b'o' || b == b'O');
    let base_chars: Vec<char> = lps_top.chars().collect();
    for (idx, &ch) in base_chars.iter().enumerate() {
        let next_ch = base_chars.get(idx + 1).copied();
        let next_bare = !matches!(
            next_ch,
            Some('া' | 'ি' | 'ী' | 'ু' | 'ূ' | 'ৃ' | 'ে' | 'ৈ' | 'ো' | 'ৌ' | '্')
        );
        let is_cons = is_bengali_consonant_char(ch);
        let mut alts: Vec<String> = Vec::new();
        if ch == 'ং' {
            alts.push("ঙ".to_string());
        } else if ch == 'ঙ' {
            alts.push("ং".to_string());
        }
        if has_latin_o && is_cons && next_bare {
            alts.push(format!("{ch}ো"));
        }
        if is_cons && matches!(next_ch, Some('া' | 'ে')) {
            alts.push(format!("{ch}্য"));
        }
        if alts.is_empty() {
            continue;
        }
        if let Some(existing) = chips.iter_mut().find(|c| c.char_index == idx) {
            for a in alts {
                if !existing.siblings.contains(&a) {
                    existing.siblings.push(a);
                }
            }
        } else {
            let mut sibs = vec![ch.to_string()];
            sibs.extend(alts);
            chips.push(lekhani_parser::lps::LpsLetterChip {
                char_index: idx,
                active: ch.to_string(),
                siblings: sibs,
            });
        }
    }
}

#[cfg(test)]
#[path = "suggestion_tests.rs"]
mod tests;

#[path = "suggestion_init.rs"]
mod init;

#[path = "suggestion_fastpaths.rs"]
mod fastpaths;
