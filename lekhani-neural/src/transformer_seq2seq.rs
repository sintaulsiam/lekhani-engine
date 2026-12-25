//! Pure-Rust INT8 Character-Level Encoder-Decoder Transformer (`LKTR` v1)
//!
//! Designed for the optional downloadable Pro Bengali Language Pack (~10–15 MB).
//! Zero external runtime dependencies (no ONNX / C++), strict bounds validation on
//! load (no `.unwrap()` / `.expect()`), and pre-allocated KV-cache scratch buffers
//! for fast autoregressive decoding on mobile ARM64 CPUs.
//!
//! ## `LKTR` v1 Binary Layout (Little-Endian)
//! ```text
//! [0..4]   magic       = b"LKTR"
//! [4..8]   version     = 1u32
//! [8..12]  src_vocab   = u32 (includes PAD=0, BOS=1, EOS=2, UNK=3)
//! [12..16] tgt_vocab   = u32 (includes PAD=0, BOS=1, EOS=2, UNK=3)
//! [16..20] d_model     = u32
//! [20..24] n_heads     = u32 (must divide d_model)
//! [24..28] d_ff        = u32
//! [28..32] n_enc       = u32
//! [32..36] n_dec       = u32
//! [36..40] max_seq_len = u32
//! [40..44] activation  = u32 (0 = ReLU, 1 = GELU)
//! [44..48] flags       = u32 (reserved, must be 0)
//!
//! Vocab tables:
//!   src_chars_count: u32, followed by UTF-8 bytes (len = src_byte_len: u32)
//!   tgt_chars_count: u32, followed by UTF-8 bytes (len = tgt_byte_len: u32)
//!
//! Tensors (in fixed deterministic order):
//!   src_embed:     QuantizedTensor(src_vocab, d_model)
//!   tgt_embed:     QuantizedTensor(tgt_vocab, d_model)
//!   For each encoder layer 0..n_enc:
//!     ln1:         weight[d_model] f32, bias[d_model] f32
//!     self_attn:   wq, wk, wv, wo (each QuantizedLinear(d_model, d_model))
//!     ln2:         weight[d_model] f32, bias[d_model] f32
//!     ffn:         w1 QuantizedLinear(d_model, d_ff), w2 QuantizedLinear(d_ff, d_model)
//!   enc_norm:      weight[d_model] f32, bias[d_model] f32
//!   For each decoder layer 0..n_dec:
//!     ln1:         weight[d_model] f32, bias[d_model] f32
//!     self_attn:   wq, wk, wv, wo (each QuantizedLinear(d_model, d_model))
//!     ln2:         weight[d_model] f32, bias[d_model] f32
//!     cross_attn:  wq, wk, wv, wo (each QuantizedLinear(d_model, d_model))
//!     ln3:         weight[d_model] f32, bias[d_model] f32
//!     ffn:         w1 QuantizedLinear(d_model, d_ff), w2 QuantizedLinear(d_ff, d_model)
//!   dec_norm:      weight[d_model] f32, bias[d_model] f32
//!   lm_head:       QuantizedLinear(d_model, tgt_vocab)
//!
//! QuantizedTensor(rows, cols):
//!   scales:  rows * f32 (per-row symmetric scale)
//!   weights: rows * cols * i8
//!
//! QuantizedLinear(in_dim, out_dim):
//!   weight:  QuantizedTensor(out_dim, in_dim)
//!   has_bias: u8 (0 or 1)
//!   bias:    if has_bias == 1, out_dim * f32
//! ```

use std::path::Path;

use crate::seq2seq::{CharVocab, BOS_ID, EOS_ID, SPECIAL_COUNT};

pub const LKTR_MAGIC: &[u8; 4] = b"LKTR";
pub const LKTR_VERSION: u32 = 1;
const HEADER_LEN: usize = 48;

/// Conservative upper bounds to reject malformed/corrupt files before allocation.
const MAX_VOCAB_SIZE: usize = 4096;
const MAX_D_MODEL: usize = 1024;
const MAX_D_FF: usize = 4096;
const MAX_LAYERS: usize = 12;
const MAX_SEQ_LEN: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransformerActivation {
    Relu,
    Gelu,
}

#[derive(Debug, Clone)]
pub struct TransformerConfig {
    pub src_vocab_size: usize,
    pub tgt_vocab_size: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub d_ff: usize,
    pub n_enc_layers: usize,
    pub n_dec_layers: usize,
    pub max_seq_len: usize,
    pub activation: TransformerActivation,
}

impl TransformerConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.src_vocab_size <= SPECIAL_COUNT || self.src_vocab_size > MAX_VOCAB_SIZE {
            return Err(format!("invalid src_vocab_size: {}", self.src_vocab_size));
        }
        if self.tgt_vocab_size <= SPECIAL_COUNT || self.tgt_vocab_size > MAX_VOCAB_SIZE {
            return Err(format!("invalid tgt_vocab_size: {}", self.tgt_vocab_size));
        }
        if self.d_model == 0 || self.d_model > MAX_D_MODEL {
            return Err(format!("invalid d_model: {}", self.d_model));
        }
        if self.n_heads == 0 || self.d_model % self.n_heads != 0 {
            return Err(format!(
                "n_heads ({}) must divide d_model ({})",
                self.n_heads, self.d_model
            ));
        }
        if self.d_ff == 0 || self.d_ff > MAX_D_FF {
            return Err(format!("invalid d_ff: {}", self.d_ff));
        }
        if self.n_enc_layers == 0 || self.n_enc_layers > MAX_LAYERS {
            return Err(format!("invalid n_enc_layers: {}", self.n_enc_layers));
        }
        if self.n_dec_layers == 0 || self.n_dec_layers > MAX_LAYERS {
            return Err(format!("invalid n_dec_layers: {}", self.n_dec_layers));
        }
        if self.max_seq_len == 0 || self.max_seq_len > MAX_SEQ_LEN {
            return Err(format!("invalid max_seq_len: {}", self.max_seq_len));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct QuantizedTensor {
    pub rows: usize,
    pub cols: usize,
    pub scales: Vec<f32>,
    pub weights: Vec<i8>,
}

impl QuantizedTensor {
    #[inline]
    pub fn dequant_row_into(&self, row: usize, dst: &mut [f32]) {
        let scale = self.scales[row];
        let start = row * self.cols;
        let src = &self.weights[start..start + self.cols];
        for (d, &w) in dst.iter_mut().zip(src.iter()) {
            *d = (w as f32) * scale;
        }
    }

    #[inline]
    pub fn dot_row(&self, row: usize, input: &[f32]) -> f32 {
        let scale = self.scales[row];
        let start = row * self.cols;
        let src = &self.weights[start..start + self.cols];
        // 8-wide unrolled accumulators let LLVM emit NEON/AVX2 vector ops cleanly.
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        let mut a4 = 0.0f32;
        let mut a5 = 0.0f32;
        let mut a6 = 0.0f32;
        let mut a7 = 0.0f32;
        let mut i = 0usize;
        let len = src.len().min(input.len());
        while i + 8 <= len {
            a0 += (src[i] as f32) * input[i];
            a1 += (src[i + 1] as f32) * input[i + 1];
            a2 += (src[i + 2] as f32) * input[i + 2];
            a3 += (src[i + 3] as f32) * input[i + 3];
            a4 += (src[i + 4] as f32) * input[i + 4];
            a5 += (src[i + 5] as f32) * input[i + 5];
            a6 += (src[i + 6] as f32) * input[i + 6];
            a7 += (src[i + 7] as f32) * input[i + 7];
            i += 8;
        }
        let mut acc = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
        while i < len {
            acc += (src[i] as f32) * input[i];
            i += 1;
        }
        acc * scale
    }
}

#[derive(Debug, Clone)]
pub struct QuantizedLinear {
    pub in_dim: usize,
    pub out_dim: usize,
    pub weight: QuantizedTensor,
    pub bias: Option<Vec<f32>>,
}

impl QuantizedLinear {
    #[inline]
    pub fn forward_into(&self, input: &[f32], output: &mut [f32]) {
        debug_assert_eq!(input.len(), self.in_dim);
        debug_assert_eq!(output.len(), self.out_dim);
        if let Some(ref b) = self.bias {
            for (row, (out, &bias)) in output.iter_mut().zip(b.iter()).enumerate() {
                *out = self.weight.dot_row(row, input) + bias;
            }
        } else {
            for (row, out) in output.iter_mut().enumerate() {
                *out = self.weight.dot_row(row, input);
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct LayerNormParams {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl LayerNormParams {
    #[inline]
    pub fn forward_into(&self, input: &[f32], output: &mut [f32]) {
        let n = input.len() as f32;
        let mut mean = 0.0f32;
        for &v in input {
            mean += v;
        }
        mean /= n;
        let mut var = 0.0f32;
        for &v in input {
            let d = v - mean;
            var += d * d;
        }
        let inv_std = 1.0f32 / ((var / n) + 1e-5f32).sqrt();
        for i in 0..input.len() {
            output[i] = (input[i] - mean) * inv_std * self.weight[i] + self.bias[i];
        }
    }
}

#[derive(Debug, Clone)]
pub struct MultiHeadAttn {
    pub wq: QuantizedLinear,
    pub wk: QuantizedLinear,
    pub wv: QuantizedLinear,
    pub wo: QuantizedLinear,
}

#[derive(Debug, Clone)]
pub struct FeedForward {
    pub w1: QuantizedLinear,
    pub w2: QuantizedLinear,
}

#[derive(Debug, Clone)]
pub struct EncoderLayer {
    pub ln1: LayerNormParams,
    pub self_attn: MultiHeadAttn,
    pub ln2: LayerNormParams,
    pub ffn: FeedForward,
}

#[derive(Debug, Clone)]
pub struct DecoderLayer {
    pub ln1: LayerNormParams,
    pub self_attn: MultiHeadAttn,
    pub ln2: LayerNormParams,
    pub cross_attn: MultiHeadAttn,
    pub ln3: LayerNormParams,
    pub ffn: FeedForward,
}

/// Pre-allocated workspace for zero-churn autoregressive decoding.
#[derive(Debug, Clone)]
pub struct TransformerScratch {
    /// Encoder hidden states per position: [src_len * d_model]
    pub enc_out: Vec<f32>,
    /// Encoder ping-pong buffer: [src_len * d_model]
    pub enc_tmp: Vec<f32>,
    /// Encoder Q/K/V projections: [src_len * d_model]
    pub enc_q: Vec<f32>,
    pub enc_k: Vec<f32>,
    pub enc_v: Vec<f32>,
    /// Cached cross-attention K/V per decoder layer: [n_dec][src_len * d_model]
    pub cross_k_cache: Vec<Vec<f32>>,
    pub cross_v_cache: Vec<Vec<f32>>,
    /// Decoder self-attention KV cache per layer: [n_dec][max_seq_len * d_model]
    pub dec_k_cache: Vec<Vec<f32>>,
    pub dec_v_cache: Vec<Vec<f32>>,
    /// Single-step vectors
    pub vec_a: Vec<f32>,
    pub vec_b: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub ffn_buf: Vec<f32>,
    pub scores: Vec<f32>,
    pub logits: Vec<f32>,
}

impl TransformerScratch {
    pub fn new(cfg: &TransformerConfig) -> Self {
        let max_buf = cfg.max_seq_len * cfg.d_model;
        Self {
            enc_out: vec![0.0; max_buf],
            enc_tmp: vec![0.0; max_buf],
            enc_q: vec![0.0; max_buf],
            enc_k: vec![0.0; max_buf],
            enc_v: vec![0.0; max_buf],
            cross_k_cache: (0..cfg.n_dec_layers).map(|_| vec![0.0; max_buf]).collect(),
            cross_v_cache: (0..cfg.n_dec_layers).map(|_| vec![0.0; max_buf]).collect(),
            dec_k_cache: (0..cfg.n_dec_layers).map(|_| vec![0.0; max_buf]).collect(),
            dec_v_cache: (0..cfg.n_dec_layers).map(|_| vec![0.0; max_buf]).collect(),
            vec_a: vec![0.0; cfg.d_model],
            vec_b: vec![0.0; cfg.d_model],
            q: vec![0.0; cfg.d_model],
            k: vec![0.0; cfg.d_model],
            v: vec![0.0; cfg.d_model],
            attn_out: vec![0.0; cfg.d_model],
            ffn_buf: vec![0.0; cfg.d_ff],
            scores: vec![0.0; cfg.max_seq_len],
            logits: vec![0.0; cfg.tgt_vocab_size],
        }
    }
}

#[derive(Debug, Clone)]
pub struct TransformerTransliterator {
    pub config: TransformerConfig,
    pub src_vocab: CharVocab,
    pub tgt_vocab: CharVocab,
    pub src_embed: QuantizedTensor,
    pub tgt_embed: QuantizedTensor,
    /// Precomputed sinusoidal positional encoding: [max_seq_len * d_model]
    pub pos_enc: Vec<f32>,
    pub enc_layers: Vec<EncoderLayer>,
    pub enc_norm: LayerNormParams,
    pub dec_layers: Vec<DecoderLayer>,
    pub dec_norm: LayerNormParams,
    pub lm_head: QuantizedLinear,
}

#[inline]
fn build_sinusoidal_pos_enc(max_seq_len: usize, d_model: usize) -> Vec<f32> {
    let mut table = vec![0.0f32; max_seq_len * d_model];
    for pos in 0..max_seq_len {
        for i in (0..d_model).step_by(2) {
            let div = (10000.0f32).powf(i as f32 / d_model as f32);
            let angle = pos as f32 / div;
            table[pos * d_model + i] = angle.sin();
            if i + 1 < d_model {
                table[pos * d_model + i + 1] = angle.cos();
            }
        }
    }
    table
}

#[inline]
fn apply_activation(x: f32, act: TransformerActivation) -> f32 {
    match act {
        TransformerActivation::Relu => x.max(0.0),
        TransformerActivation::Gelu => {
            // Tanh approximation of GELU (fast & matches PyTorch approximate='tanh')
            let c = 0.797_884_6_f32; // sqrt(2/pi)
            0.5 * x * (1.0 + (c * (x + 0.044_715 * x * x * x)).tanh())
        }
    }
}

#[inline]
fn softmax_in_place(slice: &mut [f32]) {
    if slice.is_empty() {
        return;
    }
    let mut max_v = slice[0];
    for &v in &slice[1..] {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum = 0.0f32;
    for v in slice.iter_mut() {
        let e = (*v - max_v).exp();
        *v = e;
        sum += e;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for v in slice.iter_mut() {
            *v *= inv;
        }
    }
}

// ─── Binary Reader Helpers (no unwrap/expect) ────────────────────────────────

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "LKTR offset overflow".to_string())?;
        if end > self.data.len() {
            return Err(format!(
                "LKTR unexpected EOF: need {} bytes at offset {}, total {}",
                n,
                self.pos,
                self.data.len()
            ));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f32_vec(&mut self, count: usize) -> Result<Vec<f32>, String> {
        let byte_len = count
            .checked_mul(4)
            .ok_or_else(|| "LKTR f32 vec overflow".to_string())?;
        let bytes = self.take(byte_len)?;
        let mut out = Vec::with_capacity(count);
        for chunk in bytes.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }

    fn read_i8_vec(&mut self, count: usize) -> Result<Vec<i8>, String> {
        let bytes = self.take(count)?;
        Ok(bytes.iter().map(|&b| b as i8).collect())
    }

    fn read_vocab(&mut self, expected_total: usize) -> Result<CharVocab, String> {
        let char_count = self.read_u32()? as usize;
        let byte_len = self.read_u32()? as usize;
        let raw = self.take(byte_len)?;
        let text =
            std::str::from_utf8(raw).map_err(|e| format!("LKTR invalid UTF-8 vocab: {}", e))?;
        let chars: Vec<char> = text.chars().collect();
        if chars.len() != char_count {
            return Err(format!(
                "LKTR vocab char count mismatch: header {}, decoded {}",
                char_count,
                chars.len()
            ));
        }
        if chars.len() + SPECIAL_COUNT != expected_total {
            return Err(format!(
                "LKTR vocab size mismatch: expected {}, got {}",
                expected_total,
                chars.len() + SPECIAL_COUNT
            ));
        }
        Ok(CharVocab::new(chars))
    }

    fn read_qtensor(&mut self, rows: usize, cols: usize) -> Result<QuantizedTensor, String> {
        let scales = self.read_f32_vec(rows)?;
        let total = rows
            .checked_mul(cols)
            .ok_or_else(|| "LKTR tensor shape overflow".to_string())?;
        let weights = self.read_i8_vec(total)?;
        Ok(QuantizedTensor {
            rows,
            cols,
            scales,
            weights,
        })
    }

    fn read_qlinear(&mut self, in_dim: usize, out_dim: usize) -> Result<QuantizedLinear, String> {
        let weight = self.read_qtensor(out_dim, in_dim)?;
        let has_bias = self.read_u8()?;
        let bias = match has_bias {
            0 => None,
            1 => Some(self.read_f32_vec(out_dim)?),
            v => return Err(format!("LKTR invalid has_bias flag: {}", v)),
        };
        Ok(QuantizedLinear {
            in_dim,
            out_dim,
            weight,
            bias,
        })
    }

    fn read_layernorm(&mut self, d_model: usize) -> Result<LayerNormParams, String> {
        let weight = self.read_f32_vec(d_model)?;
        let bias = self.read_f32_vec(d_model)?;
        Ok(LayerNormParams { weight, bias })
    }

    fn read_mha(&mut self, d_model: usize) -> Result<MultiHeadAttn, String> {
        Ok(MultiHeadAttn {
            wq: self.read_qlinear(d_model, d_model)?,
            wk: self.read_qlinear(d_model, d_model)?,
            wv: self.read_qlinear(d_model, d_model)?,
            wo: self.read_qlinear(d_model, d_model)?,
        })
    }

    fn read_ffn(&mut self, d_model: usize, d_ff: usize) -> Result<FeedForward, String> {
        Ok(FeedForward {
            w1: self.read_qlinear(d_model, d_ff)?,
            w2: self.read_qlinear(d_ff, d_model)?,
        })
    }
}

impl TransformerTransliterator {
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("failed to read LKTR file {:?}: {}", path, e))?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < HEADER_LEN {
            return Err("LKTR file too small for header".to_string());
        }
        let mut r = Reader::new(bytes);
        let magic = r.take(4)?;
        if magic != LKTR_MAGIC {
            return Err("invalid LKTR magic header".to_string());
        }
        let version = r.read_u32()?;
        if version != LKTR_VERSION {
            return Err(format!("unsupported LKTR version: {}", version));
        }
        let src_vocab_size = r.read_u32()? as usize;
        let tgt_vocab_size = r.read_u32()? as usize;
        let d_model = r.read_u32()? as usize;
        let n_heads = r.read_u32()? as usize;
        let d_ff = r.read_u32()? as usize;
        let n_enc_layers = r.read_u32()? as usize;
        let n_dec_layers = r.read_u32()? as usize;
        let max_seq_len = r.read_u32()? as usize;
        let act_id = r.read_u32()?;
        let flags = r.read_u32()?;
        if flags != 0 {
            return Err(format!("unsupported LKTR flags: {}", flags));
        }
        let activation = match act_id {
            0 => TransformerActivation::Relu,
            1 => TransformerActivation::Gelu,
            v => return Err(format!("unsupported LKTR activation id: {}", v)),
        };

        let config = TransformerConfig {
            src_vocab_size,
            tgt_vocab_size,
            d_model,
            n_heads,
            head_dim: if n_heads > 0 { d_model / n_heads } else { 0 },
            d_ff,
            n_enc_layers,
            n_dec_layers,
            max_seq_len,
            activation,
        };
        config.validate()?;

        let src_vocab = r.read_vocab(src_vocab_size)?;
        let tgt_vocab = r.read_vocab(tgt_vocab_size)?;
        let src_embed = r.read_qtensor(src_vocab_size, d_model)?;
        let tgt_embed = r.read_qtensor(tgt_vocab_size, d_model)?;

        let mut enc_layers = Vec::with_capacity(n_enc_layers);
        for _ in 0..n_enc_layers {
            enc_layers.push(EncoderLayer {
                ln1: r.read_layernorm(d_model)?,
                self_attn: r.read_mha(d_model)?,
                ln2: r.read_layernorm(d_model)?,
                ffn: r.read_ffn(d_model, d_ff)?,
            });
        }
        let enc_norm = r.read_layernorm(d_model)?;

        let mut dec_layers = Vec::with_capacity(n_dec_layers);
        for _ in 0..n_dec_layers {
            dec_layers.push(DecoderLayer {
                ln1: r.read_layernorm(d_model)?,
                self_attn: r.read_mha(d_model)?,
                ln2: r.read_layernorm(d_model)?,
                cross_attn: r.read_mha(d_model)?,
                ln3: r.read_layernorm(d_model)?,
                ffn: r.read_ffn(d_model, d_ff)?,
            });
        }
        let dec_norm = r.read_layernorm(d_model)?;
        let lm_head = r.read_qlinear(d_model, tgt_vocab_size)?;

        if r.pos != bytes.len() {
            return Err(format!(
                "LKTR trailing bytes: consumed {}, total {}",
                r.pos,
                bytes.len()
            ));
        }

        let pos_enc = build_sinusoidal_pos_enc(max_seq_len, d_model);
        Ok(Self {
            config,
            src_vocab,
            tgt_vocab,
            src_embed,
            tgt_embed,
            pos_enc,
            enc_layers,
            enc_norm,
            dec_layers,
            dec_norm,
            lm_head,
        })
    }

    pub fn create_scratch(&self) -> TransformerScratch {
        TransformerScratch::new(&self.config)
    }

    /// Encode input character IDs and populate encoder outputs + cross-attention K/V cache.
    fn encode_into(&self, src_ids: &[u32], scratch: &mut TransformerScratch) -> usize {
        let d = self.config.d_model;
        let n_heads = self.config.n_heads;
        let head_dim = self.config.head_dim;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let seq_len = src_ids.len().min(self.config.max_seq_len);
        let embed_scale = (d as f32).sqrt();

        // Token embedding * sqrt(d_model) + sinusoidal positional encoding
        for (pos, &tok) in src_ids[..seq_len].iter().enumerate() {
            let row = (tok as usize).min(self.config.src_vocab_size - 1);
            let out_slice = &mut scratch.enc_out[pos * d..(pos + 1) * d];
            self.src_embed.dequant_row_into(row, out_slice);
            let pe = &self.pos_enc[pos * d..(pos + 1) * d];
            for i in 0..d {
                out_slice[i] = out_slice[i] * embed_scale + pe[i];
            }
        }

        for layer in &self.enc_layers {
            // Pre-LN + Q/K/V projections for every source position
            for pos in 0..seq_len {
                let x = &scratch.enc_out[pos * d..(pos + 1) * d];
                layer.ln1.forward_into(x, &mut scratch.vec_a);
                layer
                    .self_attn
                    .wq
                    .forward_into(&scratch.vec_a, &mut scratch.enc_q[pos * d..(pos + 1) * d]);
                layer
                    .self_attn
                    .wk
                    .forward_into(&scratch.vec_a, &mut scratch.enc_k[pos * d..(pos + 1) * d]);
                layer
                    .self_attn
                    .wv
                    .forward_into(&scratch.vec_a, &mut scratch.enc_v[pos * d..(pos + 1) * d]);
            }

            // Multi-head self-attention + residual
            for pos in 0..seq_len {
                scratch.attn_out.fill(0.0);
                for h in 0..n_heads {
                    let h_off = h * head_dim;
                    let q_slice = &scratch.enc_q[pos * d + h_off..pos * d + h_off + head_dim];
                    for kpos in 0..seq_len {
                        let k_slice = &scratch.enc_k[kpos * d + h_off..kpos * d + h_off + head_dim];
                        let mut dot = 0.0f32;
                        for j in 0..head_dim {
                            dot += q_slice[j] * k_slice[j];
                        }
                        scratch.scores[kpos] = dot * scale;
                    }
                    softmax_in_place(&mut scratch.scores[..seq_len]);
                    for kpos in 0..seq_len {
                        let w = scratch.scores[kpos];
                        let v_slice = &scratch.enc_v[kpos * d + h_off..kpos * d + h_off + head_dim];
                        let dst = &mut scratch.attn_out[h_off..h_off + head_dim];
                        for j in 0..head_dim {
                            dst[j] += w * v_slice[j];
                        }
                    }
                }
                layer
                    .self_attn
                    .wo
                    .forward_into(&scratch.attn_out, &mut scratch.vec_b);
                let dst = &mut scratch.enc_tmp[pos * d..(pos + 1) * d];
                let src = &scratch.enc_out[pos * d..(pos + 1) * d];
                for i in 0..d {
                    dst[i] = src[i] + scratch.vec_b[i];
                }
            }

            // Pre-LN + FFN + residual
            for pos in 0..seq_len {
                let x = &scratch.enc_tmp[pos * d..(pos + 1) * d];
                layer.ln2.forward_into(x, &mut scratch.vec_a);
                layer
                    .ffn
                    .w1
                    .forward_into(&scratch.vec_a, &mut scratch.ffn_buf);
                for v in scratch.ffn_buf.iter_mut() {
                    *v = apply_activation(*v, self.config.activation);
                }
                layer
                    .ffn
                    .w2
                    .forward_into(&scratch.ffn_buf, &mut scratch.vec_b);
                let dst = &mut scratch.enc_out[pos * d..(pos + 1) * d];
                for i in 0..d {
                    dst[i] = x[i] + scratch.vec_b[i];
                }
            }
        }

        // Final encoder norm
        for pos in 0..seq_len {
            let x = &scratch.enc_out[pos * d..(pos + 1) * d];
            self.enc_norm.forward_into(x, &mut scratch.vec_a);
            scratch.enc_out[pos * d..(pos + 1) * d].copy_from_slice(&scratch.vec_a);
        }

        // Precompute cross-attention K/V for each decoder layer
        for (l_idx, layer) in self.dec_layers.iter().enumerate() {
            for pos in 0..seq_len {
                let enc_slice = &scratch.enc_out[pos * d..(pos + 1) * d];
                layer.cross_attn.wk.forward_into(
                    enc_slice,
                    &mut scratch.cross_k_cache[l_idx][pos * d..(pos + 1) * d],
                );
                layer.cross_attn.wv.forward_into(
                    enc_slice,
                    &mut scratch.cross_v_cache[l_idx][pos * d..(pos + 1) * d],
                );
            }
        }

        seq_len
    }

    /// Run a single autoregressive decoder step at `step` (0-indexed), filling `scratch.logits`.
    fn decode_step_into(
        &self,
        tok_id: u32,
        step: usize,
        src_len: usize,
        scratch: &mut TransformerScratch,
    ) {
        let d = self.config.d_model;
        let n_heads = self.config.n_heads;
        let head_dim = self.config.head_dim;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let embed_scale = (d as f32).sqrt();

        let row = (tok_id as usize).min(self.config.tgt_vocab_size - 1);
        self.tgt_embed.dequant_row_into(row, &mut scratch.vec_a);
        let pe = &self.pos_enc[step * d..(step + 1) * d];
        for i in 0..d {
            scratch.vec_a[i] = scratch.vec_a[i] * embed_scale + pe[i];
        }

        let kv_len = step + 1;
        for (l_idx, layer) in self.dec_layers.iter().enumerate() {
            // 1. Masked self-attention (cached K/V)
            layer.ln1.forward_into(&scratch.vec_a, &mut scratch.vec_b);
            layer
                .self_attn
                .wq
                .forward_into(&scratch.vec_b, &mut scratch.q);
            layer.self_attn.wk.forward_into(
                &scratch.vec_b,
                &mut scratch.dec_k_cache[l_idx][step * d..(step + 1) * d],
            );
            layer.self_attn.wv.forward_into(
                &scratch.vec_b,
                &mut scratch.dec_v_cache[l_idx][step * d..(step + 1) * d],
            );

            scratch.attn_out.fill(0.0);
            for h in 0..n_heads {
                let h_off = h * head_dim;
                let q_slice = &scratch.q[h_off..h_off + head_dim];
                for kpos in 0..kv_len {
                    let k_slice =
                        &scratch.dec_k_cache[l_idx][kpos * d + h_off..kpos * d + h_off + head_dim];
                    let mut dot = 0.0f32;
                    for j in 0..head_dim {
                        dot += q_slice[j] * k_slice[j];
                    }
                    scratch.scores[kpos] = dot * scale;
                }
                softmax_in_place(&mut scratch.scores[..kv_len]);
                for kpos in 0..kv_len {
                    let w = scratch.scores[kpos];
                    let v_slice =
                        &scratch.dec_v_cache[l_idx][kpos * d + h_off..kpos * d + h_off + head_dim];
                    let dst = &mut scratch.attn_out[h_off..h_off + head_dim];
                    for j in 0..head_dim {
                        dst[j] += w * v_slice[j];
                    }
                }
            }
            layer
                .self_attn
                .wo
                .forward_into(&scratch.attn_out, &mut scratch.vec_b);
            for i in 0..d {
                scratch.vec_a[i] += scratch.vec_b[i];
            }

            // 2. Cross-attention (using precomputed encoder K/V cache)
            layer.ln2.forward_into(&scratch.vec_a, &mut scratch.vec_b);
            layer
                .cross_attn
                .wq
                .forward_into(&scratch.vec_b, &mut scratch.q);
            scratch.attn_out.fill(0.0);
            for h in 0..n_heads {
                let h_off = h * head_dim;
                let q_slice = &scratch.q[h_off..h_off + head_dim];
                for kpos in 0..src_len {
                    let k_slice = &scratch.cross_k_cache[l_idx]
                        [kpos * d + h_off..kpos * d + h_off + head_dim];
                    let mut dot = 0.0f32;
                    for j in 0..head_dim {
                        dot += q_slice[j] * k_slice[j];
                    }
                    scratch.scores[kpos] = dot * scale;
                }
                softmax_in_place(&mut scratch.scores[..src_len]);
                for kpos in 0..src_len {
                    let w = scratch.scores[kpos];
                    let v_slice = &scratch.cross_v_cache[l_idx]
                        [kpos * d + h_off..kpos * d + h_off + head_dim];
                    let dst = &mut scratch.attn_out[h_off..h_off + head_dim];
                    for j in 0..head_dim {
                        dst[j] += w * v_slice[j];
                    }
                }
            }
            layer
                .cross_attn
                .wo
                .forward_into(&scratch.attn_out, &mut scratch.vec_b);
            for i in 0..d {
                scratch.vec_a[i] += scratch.vec_b[i];
            }

            // 3. FFN
            layer.ln3.forward_into(&scratch.vec_a, &mut scratch.vec_b);
            layer
                .ffn
                .w1
                .forward_into(&scratch.vec_b, &mut scratch.ffn_buf);
            for v in scratch.ffn_buf.iter_mut() {
                *v = apply_activation(*v, self.config.activation);
            }
            layer
                .ffn
                .w2
                .forward_into(&scratch.ffn_buf, &mut scratch.vec_b);
            for i in 0..d {
                scratch.vec_a[i] += scratch.vec_b[i];
            }
        }

        self.dec_norm
            .forward_into(&scratch.vec_a, &mut scratch.vec_b);
        self.lm_head
            .forward_into(&scratch.vec_b, &mut scratch.logits);
    }

    /// Greedy autoregressive transliteration (fast path for mobile OOV fallback).
    pub fn transliterate_greedy(
        &self,
        latin: &str,
        scratch: &mut TransformerScratch,
    ) -> Option<String> {
        if latin.is_empty() {
            return None;
        }
        let mut src_ids = self.src_vocab.encode_str_with_eos(latin);
        if src_ids.len() > self.config.max_seq_len {
            src_ids.truncate(self.config.max_seq_len);
        }
        let src_len = self.encode_into(&src_ids, scratch);
        let max_out = (latin.len() * 3 + 4).min(self.config.max_seq_len);
        let mut out_ids = Vec::with_capacity(max_out);
        let mut prev_tok = BOS_ID;

        for step in 0..max_out {
            self.decode_step_into(prev_tok, step, src_len, scratch);
            let mut best_id = EOS_ID;
            let mut best_val = f32::NEG_INFINITY;
            for (id, &val) in scratch.logits.iter().enumerate() {
                if id == BOS_ID as usize || id == 0 {
                    continue;
                }
                if val > best_val {
                    best_val = val;
                    best_id = id as u32;
                }
            }
            if best_id == EOS_ID {
                break;
            }
            out_ids.push(best_id);
            prev_tok = best_id;
        }

        let decoded = self.tgt_vocab.decode_str(&out_ids);
        if decoded.is_empty() {
            None
        } else {
            Some(decoded)
        }
    }

    /// Beam-search autoregressive transliteration returning `(text, length_normalized_score)`
    /// sorted best-first. Encodes the input once and shares encoder cross-attention KV cache.
    pub fn transliterate_beam(
        &self,
        latin: &str,
        beam_width: usize,
        scratch: &mut TransformerScratch,
    ) -> Vec<(String, f32)> {
        if latin.is_empty() || beam_width == 0 {
            return Vec::new();
        }
        if beam_width == 1 {
            return self
                .transliterate_greedy(latin, scratch)
                .map(|s| vec![(s, 0.0)])
                .unwrap_or_default();
        }

        let mut src_ids = self.src_vocab.encode_str_with_eos(latin);
        if src_ids.len() > self.config.max_seq_len {
            src_ids.truncate(self.config.max_seq_len);
        }
        let src_len = self.encode_into(&src_ids, scratch);
        let d = self.config.d_model;
        let n_dec = self.config.n_dec_layers;
        let max_out = (latin.len() * 3 + 4).min(self.config.max_seq_len);
        let step_buf = max_out * d;

        #[derive(Clone)]
        struct BeamHyp {
            tokens: Vec<u32>,
            log_prob: f32,
            finished: bool,
            dec_k: Vec<Vec<f32>>,
            dec_v: Vec<Vec<f32>>,
        }

        let mut beams: Vec<BeamHyp> = Vec::with_capacity(beam_width);
        beams.push(BeamHyp {
            tokens: vec![BOS_ID],
            log_prob: 0.0,
            finished: false,
            dec_k: (0..n_dec).map(|_| vec![0.0; step_buf]).collect(),
            dec_v: (0..n_dec).map(|_| vec![0.0; step_buf]).collect(),
        });

        let mut log_probs = vec![0.0f32; self.config.tgt_vocab_size];

        for step in 0..max_out {
            if beams.iter().all(|b| b.finished) {
                break;
            }
            let mut next_candidates: Vec<(usize, u32, f32, bool)> =
                Vec::with_capacity(beam_width * beam_width);

            for b_idx in 0..beams.len() {
                if beams[b_idx].finished {
                    next_candidates.push((b_idx, EOS_ID, beams[b_idx].log_prob, true));
                    continue;
                }
                // Restore beam's KV cache for positions 0..step
                if step > 0 {
                    let prefix = step * d;
                    for l_idx in 0..n_dec {
                        scratch.dec_k_cache[l_idx][..prefix]
                            .copy_from_slice(&beams[b_idx].dec_k[l_idx][..prefix]);
                        scratch.dec_v_cache[l_idx][..prefix]
                            .copy_from_slice(&beams[b_idx].dec_v[l_idx][..prefix]);
                    }
                }
                let prev_tok = *beams[b_idx].tokens.last().unwrap_or(&BOS_ID);
                let parent_lp = beams[b_idx].log_prob;
                self.decode_step_into(prev_tok, step, src_len, scratch);

                // Compute log-softmax into `log_probs`
                let mut max_v = f32::NEG_INFINITY;
                for (id, &val) in scratch.logits.iter().enumerate() {
                    if id == 0 || id == BOS_ID as usize {
                        continue;
                    }
                    if val > max_v {
                        max_v = val;
                    }
                }
                let mut sum_exp = 0.0f32;
                for (id, &val) in scratch.logits.iter().enumerate() {
                    if id == 0 || id == BOS_ID as usize {
                        continue;
                    }
                    sum_exp += (val - max_v).exp();
                }
                let log_z = max_v + sum_exp.ln();
                for (id, &val) in scratch.logits.iter().enumerate() {
                    log_probs[id] = if id == 0 || id == BOS_ID as usize {
                        f32::NEG_INFINITY
                    } else {
                        val - log_z
                    };
                }

                // Keep top `beam_width` token extensions for this beam
                let mut top_toks: Vec<(u32, f32)> = Vec::with_capacity(beam_width);
                for (id, &lp) in log_probs.iter().enumerate() {
                    if lp == f32::NEG_INFINITY {
                        continue;
                    }
                    if top_toks.len() < beam_width {
                        top_toks.push((id as u32, lp));
                        top_toks.sort_by(|a, b| b.1.total_cmp(&a.1));
                    } else if lp > top_toks[beam_width - 1].1 {
                        top_toks[beam_width - 1] = (id as u32, lp);
                        top_toks.sort_by(|a, b| b.1.total_cmp(&a.1));
                    }
                }
                for (tok, lp) in top_toks {
                    next_candidates.push((b_idx, tok, parent_lp + lp, tok == EOS_ID));
                }

                // Persist newly written KV slice for `step` back into parent beam
                let s_off = step * d;
                let e_off = (step + 1) * d;
                if e_off <= step_buf {
                    for l_idx in 0..n_dec {
                        beams[b_idx].dec_k[l_idx][s_off..e_off]
                            .copy_from_slice(&scratch.dec_k_cache[l_idx][s_off..e_off]);
                        beams[b_idx].dec_v[l_idx][s_off..e_off]
                            .copy_from_slice(&scratch.dec_v_cache[l_idx][s_off..e_off]);
                    }
                }
            }

            next_candidates.sort_by(|a, b| b.2.total_cmp(&a.2));
            next_candidates.truncate(beam_width);

            let mut new_beams = Vec::with_capacity(next_candidates.len());
            for (b_idx, tok, lp, fin) in next_candidates {
                let mut child = beams[b_idx].clone();
                if !beams[b_idx].finished && tok != EOS_ID {
                    child.tokens.push(tok);
                }
                child.log_prob = lp;
                child.finished = fin;
                new_beams.push(child);
            }
            beams = new_beams;
        }

        let mut results: Vec<(String, f32)> = Vec::with_capacity(beams.len());
        for beam in beams {
            let text = self.tgt_vocab.decode_str(&beam.tokens[1..]);
            if text.is_empty() {
                continue;
            }
            let norm_len = (beam.tokens.len().saturating_sub(1).max(1)) as f32;
            let norm_score = beam.log_prob / norm_len.powf(0.6);
            if !results.iter().any(|(t, _)| t == &text) {
                results.push((text, norm_score));
            }
        }
        results.sort_by(|a, b| b.1.total_cmp(&a.1));
        results
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_u32(buf: &mut Vec<u8>, v: u32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn push_f32(buf: &mut Vec<u8>, v: f32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn push_qtensor(buf: &mut Vec<u8>, rows: usize, cols: usize, val: i8, scale: f32) {
        for _ in 0..rows {
            push_f32(buf, scale);
        }
        buf.extend(std::iter::repeat_n(val as u8, rows * cols));
    }

    fn push_qlinear(buf: &mut Vec<u8>, in_dim: usize, out_dim: usize, val: i8, scale: f32) {
        push_qtensor(buf, out_dim, in_dim, val, scale);
        buf.push(1); // has_bias
        for _ in 0..out_dim {
            push_f32(buf, 0.0);
        }
    }

    fn push_layernorm(buf: &mut Vec<u8>, d_model: usize) {
        for _ in 0..d_model {
            push_f32(buf, 1.0);
        }
        for _ in 0..d_model {
            push_f32(buf, 0.0);
        }
    }

    fn push_mha(buf: &mut Vec<u8>, d_model: usize) {
        for _ in 0..4 {
            push_qlinear(buf, d_model, d_model, 1, 0.01);
        }
    }

    fn build_tiny_lktr() -> Vec<u8> {
        let src_chars = "abc";
        let tgt_chars = "কখগ";
        let src_vocab = src_chars.chars().count() + SPECIAL_COUNT;
        let tgt_vocab = tgt_chars.chars().count() + SPECIAL_COUNT;
        let d_model = 8usize;
        let n_heads = 2usize;
        let d_ff = 16usize;
        let n_enc = 1usize;
        let n_dec = 1usize;
        let max_seq = 16usize;

        let mut buf = Vec::new();
        buf.extend_from_slice(LKTR_MAGIC);
        push_u32(&mut buf, LKTR_VERSION);
        push_u32(&mut buf, src_vocab as u32);
        push_u32(&mut buf, tgt_vocab as u32);
        push_u32(&mut buf, d_model as u32);
        push_u32(&mut buf, n_heads as u32);
        push_u32(&mut buf, d_ff as u32);
        push_u32(&mut buf, n_enc as u32);
        push_u32(&mut buf, n_dec as u32);
        push_u32(&mut buf, max_seq as u32);
        push_u32(&mut buf, 1); // GELU
        push_u32(&mut buf, 0); // flags

        // src vocab
        push_u32(&mut buf, src_chars.chars().count() as u32);
        push_u32(&mut buf, src_chars.len() as u32);
        buf.extend_from_slice(src_chars.as_bytes());
        // tgt vocab
        push_u32(&mut buf, tgt_chars.chars().count() as u32);
        push_u32(&mut buf, tgt_chars.len() as u32);
        buf.extend_from_slice(tgt_chars.as_bytes());

        // embeddings
        push_qtensor(&mut buf, src_vocab, d_model, 2, 0.05);
        push_qtensor(&mut buf, tgt_vocab, d_model, 2, 0.05);

        // encoder
        for _ in 0..n_enc {
            push_layernorm(&mut buf, d_model);
            push_mha(&mut buf, d_model);
            push_layernorm(&mut buf, d_model);
            push_qlinear(&mut buf, d_model, d_ff, 1, 0.01);
            push_qlinear(&mut buf, d_ff, d_model, 1, 0.01);
        }
        push_layernorm(&mut buf, d_model);

        // decoder
        for _ in 0..n_dec {
            push_layernorm(&mut buf, d_model);
            push_mha(&mut buf, d_model);
            push_layernorm(&mut buf, d_model);
            push_mha(&mut buf, d_model);
            push_layernorm(&mut buf, d_model);
            push_qlinear(&mut buf, d_model, d_ff, 1, 0.01);
            push_qlinear(&mut buf, d_ff, d_model, 1, 0.01);
        }
        push_layernorm(&mut buf, d_model);

        // lm_head with strong bias on token 4 ('ক') so greedy deterministically emits 'ক'
        push_qtensor(&mut buf, tgt_vocab, d_model, 0, 0.01);
        buf.push(1);
        for i in 0..tgt_vocab {
            push_f32(&mut buf, if i == 4 { 5.0 } else { -1.0 });
        }

        buf
    }

    #[test]
    fn test_lktr_roundtrip_and_greedy_decode() {
        let bytes = build_tiny_lktr();
        let model = TransformerTransliterator::from_bytes(&bytes).expect("valid LKTR");
        let mut scratch = model.create_scratch();
        let out = model.transliterate_greedy("abc", &mut scratch);
        assert!(out.is_some());
        let s = out.unwrap();
        assert!(s.chars().all(|c| c == 'ক'), "unexpected output: {}", s);

        let beam = model.transliterate_beam("abc", 3, &mut scratch);
        assert!(!beam.is_empty(), "expected non-empty beam results");
        assert!(model.transliterate_beam("", 3, &mut scratch).is_empty());
        assert!(model.transliterate_beam("abc", 0, &mut scratch).is_empty());
    }

    #[test]
    fn test_lktr_rejects_corrupt_and_truncated() {
        assert!(TransformerTransliterator::from_bytes(b"BAD!").is_err());
        let mut bytes = build_tiny_lktr();
        bytes.truncate(bytes.len() - 10);
        assert!(TransformerTransliterator::from_bytes(&bytes).is_err());
        let mut trailing = build_tiny_lktr();
        trailing.push(0);
        assert!(TransformerTransliterator::from_bytes(&trailing).is_err());
    }
}
