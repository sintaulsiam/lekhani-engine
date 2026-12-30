//! Avro Phonetic Engine Module

pub mod clitics;
pub mod code_shield;
pub mod compound;
pub mod contextual_rules;
pub mod database;
pub mod fuzzy;
pub mod learner;
pub mod method;
pub mod morphology;
pub mod overrides;
pub mod postprocess;
pub mod pragyan;
pub mod ranking;
pub mod reduplication;
pub mod reranker;
pub mod segmenter;
pub mod spellfix;
pub mod suggestion;
pub mod text_utils;

pub use clitics::{
    ends_with_bengali_vowel_or_anusvara, resolve_bilingual_hyphen_clitic,
    resolve_unhyphenated_bilingual_clitic,
};
pub use compound::CompoundSplitter;
pub use database::PhoneticDatabase;
pub use learner::AutonomousLearner;
pub use method::PhoneticMethod;
pub use overrides::{OverrideCandidate, OverrideEntry, ZeroCopyOverrides};
pub use postprocess::{
    apply_emoji_hint_hygiene, are_phonetically_compatible, ascii_lower_cow, is_emoji_candidate,
    prune_unreduced_duplicate_noise, BigramMemoryStore, IncrementalPrefixCursor,
};
pub use pragyan::{JointUnitLM, PragyanConfig, PragyanEngine, UnitVocab};
pub use ranking::{extract_candidate_features, CandidateContext, RankFeatures, RankWeights};
pub use reranker::CandidateReranker;
pub use spellfix::ZeroCopySpellfix;
pub use suggestion::{PhoneticGrammar, PhoneticSuggestion, PhoneticSuggestionConfig};
