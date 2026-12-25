//! Lekhani Neural Language Model & Semantic Prediction Engine
//!
//! Provides asynchronous 2-layer INT8 GRU inference for long-range intent-driven
//! next-word prediction and bilingual Bengali-English code-mixing.
#![allow(clippy::all)]

pub mod model;
pub mod predictor;
pub mod seq2seq;
pub mod transformer_seq2seq;
pub mod vocab;

pub use model::{GruLayerWeights, MicroGruModel};
pub use predictor::{compute_neural_alpha, NeuralCandidate, NeuralContextPredictor};
pub use seq2seq::{
    dot_i8_f32, quantize_weights, CharVocab, InferenceScratch, QuantizedS2SGruCell, Seq2SeqGrad,
    Seq2SeqModel, Seq2SeqQuantized, Seq2SeqTransliterator, BOS_ID, EOS_ID, PAD_ID, UNK_ID,
};
pub use transformer_seq2seq::{
    TransformerActivation, TransformerConfig, TransformerScratch, TransformerTransliterator,
    LKTR_MAGIC, LKTR_VERSION,
};
pub use vocab::{
    BpeVocabulary, BOS_TOKEN, BOS_TOKEN_ID, EOS_TOKEN, EOS_TOKEN_ID, PAD_TOKEN, PAD_TOKEN_ID,
    UNK_TOKEN, UNK_TOKEN_ID,
};
