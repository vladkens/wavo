// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Gemma 4 text decoder for translation models (`gemma4` GGUF): alternating sliding-window and
//! full attention (with proportional RoPE on the full layers), shared K/V for the last layers,
//! per-layer input embeddings (PLE), GeGLU feed-forward blocks and a softcapped LM head.

#![allow(dead_code)]

use half::f16;

use crate::cpu::gemm::{Linear as CpuLinear, gemm as cpu_gemm, gemv as cpu_gemv, gemv_argmax};
use crate::cpu::ops::{head_norm as cpu_head_norm, rms_norm as cpu_rms_norm};
use crate::error::{Result, bail};
use crate::gguf::{Gguf, Tensor, Type};
use crate::gpu::{Buffer, Channels, Epilogue, Gpu, Groups, Linear as GpuLinear, Pass};
use crate::transformer::parallel;

/// The GGUF architecture name this module reads.
pub(crate) const ARCH: &str = "gemma4";

/// Separates the system and user messages in a prompt handed to [`encode_chat`].
pub(crate) const PROMPT_SPLIT: char = '\u{0}';

/// Floats of one row of the widest activation (the PLE projection is `layers * ple_dim`).
const MAX_HEAD: usize = 1024;

// ============================================================================
// Configuration
// ============================================================================

#[derive(Clone, Debug)]
pub(crate) struct Config {
  pub layers: usize,
  pub d: usize,
  /// The widest feed-forward block (buffers are sized for it).
  pub d_ff: usize,
  /// Per-layer feed-forward width: shared layers are double wide in this family.
  pub ffn: Vec<usize>,
  pub heads: usize,
  pub kv_heads: usize,
  /// Head width of sliding-window layers.
  pub hd_swa: usize,
  /// Head width of full-attention layers.
  pub hd_full: usize,
  pub rope_theta_swa: f32,
  pub rope_theta_full: f32,
  pub sliding_window: usize,
  /// Per layer: `true` for sliding-window attention, `false` for full attention.
  pub sliding: Vec<bool>,
  pub shared_kv_layers: usize,
  pub ple_dim: usize,
  pub rms_eps: f32,
  pub softcap: f32,
  pub vocab: usize,
  pub max_pos: usize,
  pub bos: u32,
  pub eos: u32,
  pub turn_start: u32,
  pub turn_end: u32,
}

impl Config {
  pub fn load(g: &Gguf) -> Result<Self> {
    g.check("general.architecture", &[ARCH])?;
    g.check("tokenizer.ggml.model", &[ARCH])?;
    let u = |k: &str| -> Result<usize> { Ok(g.get::<u32>(&format!("gemma4.{k}"))? as usize) };
    let layers = u("block_count")?;
    let d = u("embedding_length")?;
    let ffn: Vec<usize> =
      g.array::<u32>("gemma4.feed_forward_length")?.into_iter().map(|n| n as usize).collect();
    let d_ff = ffn.iter().copied().max().unwrap_or(0);
    let heads = u("attention.head_count")?;
    let kv_heads = u("attention.head_count_kv")?;
    let hd_full = u("attention.key_length")?;
    let hd_swa = u("attention.key_length_swa")?;
    let v_full = u("attention.value_length")?;
    let v_swa = u("attention.value_length_swa")?;
    if hd_full != v_full || hd_swa != v_swa {
      bail!("gemma4 key_length ({hd_full}/{hd_swa}) != value_length ({v_full}/{v_swa})");
    }
    let (rd_full, rd_swa) = (u("rope.dimension_count")?, u("rope.dimension_count_swa")?);
    if rd_full != hd_full || rd_swa != hd_swa {
      bail!("gemma4 rope dimensions ({rd_full}/{rd_swa}) != head widths ({hd_full}/{hd_swa})");
    }
    let rope_theta_full = g.get::<f32>("gemma4.rope.freq_base")?;
    let rope_theta_swa = g.get::<f32>("gemma4.rope.freq_base_swa")?;
    let rms_eps = g.get::<f32>("gemma4.attention.layer_norm_rms_epsilon")?;
    let sliding_window = u("attention.sliding_window")?;
    let shared_kv_layers =
      g.get::<u32>("gemma4.attention.shared_kv_layers").map_or(0, |n| n as usize);
    let ple_dim = u("embedding_length_per_layer_input")?;
    let max_pos = u("context_length")?;
    let softcap = g.get::<f32>("gemma4.final_logit_softcapping").unwrap_or(0.0);

    let pattern = g.optional_array::<bool>("gemma4.attention.sliding_window_pattern")?;
    let sliding = if pattern.len() >= layers {
      pattern[..layers].to_vec()
    } else if pattern.is_empty() {
      // Default 5:1 pattern: every fifth layer attends fully.
      (0..layers).map(|i| i % 5 != 4).collect()
    } else {
      bail!("gemma4.attention.sliding_window_pattern has {} entries, need {layers}", pattern.len());
    };

    let tokens = g.array::<&str>("tokenizer.ggml.tokens")?;
    let find = |piece: &str| {
      tokens
        .iter()
        .position(|t| *t == piece)
        .map(|i| i as u32)
        .ok_or_else(|| crate::Error::Model(format!("gemma4 vocabulary lacks {piece:?}")))
    };
    let bos = match g.get::<u32>("tokenizer.ggml.bos_token_id") {
      Ok(id) => id,
      Err(_) => find("<bos>")?,
    };
    let eos = match g.get::<u32>("tokenizer.ggml.eos_token_id") {
      Ok(id) => id,
      Err(_) => find("<turn|>")?,
    };
    let turn_start = find("<|turn>")?;
    let turn_end = find("<turn|>")?;

    let cfg = Self {
      layers,
      d,
      d_ff,
      ffn,
      heads,
      kv_heads,
      hd_swa,
      hd_full,
      rope_theta_swa,
      rope_theta_full,
      sliding_window,
      sliding,
      shared_kv_layers,
      ple_dim,
      rms_eps,
      softcap,
      vocab: tokens.len(),
      max_pos,
      bos,
      eos,
      turn_start,
      turn_end,
    };
    cfg.validate()?;
    Ok(cfg)
  }

  pub fn validate(&self) -> Result<()> {
    if self.layers == 0 || self.sliding.len() != self.layers {
      bail!("invalid gemma4 layer count ({})", self.layers);
    }
    if self.d == 0 || !self.d.is_multiple_of(32) || self.d_ff == 0 || !self.d_ff.is_multiple_of(32)
    {
      bail!("gemma4 hidden ({}) and ffn ({}) must be positive multiples of 32", self.d, self.d_ff);
    }
    if self.ffn.len() != self.layers || self.ffn.iter().any(|&n| n == 0 || !n.is_multiple_of(32)) {
      bail!(
        "gemma4 feed_forward_length needs {layers} positive multiples of 32",
        layers = self.layers
      );
    }
    if self.heads == 0 || self.kv_heads == 0 || !self.heads.is_multiple_of(self.kv_heads) {
      bail!("invalid gemma4 attention heads: {}Q, {}KV", self.heads, self.kv_heads);
    }
    for (name, hd) in [("key_length", self.hd_full), ("key_length_swa", self.hd_swa)] {
      if hd == 0 || !hd.is_multiple_of(2) || hd > MAX_HEAD {
        bail!("unsupported gemma4 {name}: {hd}");
      }
    }
    if self.sliding_window == 0 {
      bail!("gemma4 sliding_window must be positive");
    }
    if self.shared_kv_layers >= self.layers {
      bail!(
        "gemma4 shared_kv_layers ({}) leaves no layer with its own K/V ({})",
        self.shared_kv_layers,
        self.layers
      );
    }
    if self.shared_kv_layers > 0 && self.layers - self.shared_kv_layers < 2 {
      bail!("gemma4 needs at least two layers with their own K/V to share them");
    }
    if self.shared_kv_layers > 0 {
      let start = self.layers - self.shared_kv_layers;
      for i in start..self.layers {
        let src = start - if self.sliding[i] { 2 } else { 1 };
        if self.hd(src) != self.hd(i) {
          bail!("gemma4 shared K/V layer {i} reads layer {src} of another head width");
        }
      }
    }
    if self.ple_dim == 0 || !self.ple_dim.is_multiple_of(4) {
      bail!("unsupported gemma4 embedding_length_per_layer_input: {}", self.ple_dim);
    }
    for (name, v) in [
      ("rms_epsilon", self.rms_eps),
      ("rope_theta", self.rope_theta_full),
      ("rope_theta_swa", self.rope_theta_swa),
    ] {
      if !v.is_finite() || v <= 0.0 {
        bail!("invalid gemma4 {name}: {v}");
      }
    }
    if !self.softcap.is_finite() || self.softcap < 0.0 {
      bail!("invalid gemma4 final_logit_softcapping: {}", self.softcap);
    }
    for (name, id) in [
      ("bos", self.bos),
      ("eos", self.eos),
      ("<|turn>", self.turn_start),
      ("<turn|>", self.turn_end),
    ] {
      if id as usize >= self.vocab {
        bail!("gemma4 {name} token ({id}) out of vocab range ({})", self.vocab);
      }
    }
    Ok(())
  }

  /// The head width of layer `i`.
  pub fn hd(&self, i: usize) -> usize {
    if self.sliding[i] { self.hd_swa } else { self.hd_full }
  }

  /// Whether layer `i` reads its K/V from an earlier layer's cache.
  pub fn is_shared(&self, i: usize) -> bool {
    self.shared_kv_layers > 0 && i >= self.layers - self.shared_kv_layers
  }

  /// The layer whose K/V cache layer `i` reads: itself, or the last layer of its own kind before
  /// the sharing starts (`start - 2` for a sliding layer, `start - 1` for a full one).
  pub fn kv_source(&self, i: usize) -> usize {
    if !self.is_shared(i) {
      return i;
    }
    let start = self.layers - self.shared_kv_layers;
    start - if self.sliding[i] { 2 } else { 1 }
  }

  pub fn group(&self) -> usize {
    self.heads / self.kv_heads
  }

  pub fn is_stop(&self, id: u32) -> bool {
    id == self.eos || id == self.turn_end
  }

  /// A rotary table of `positions` rows, `hd` floats each: `hd/2` cosines, then as many sines.
  /// `factors` divides each pair's frequency (proportional RoPE), as the model's `rope_freqs`.
  pub fn rope_table(
    &self,
    theta: f32,
    hd: usize,
    positions: usize,
    factors: Option<&[f32]>,
  ) -> Vec<f32> {
    let half = hd / 2;
    let inv: Vec<f64> = (0..half)
      .map(|j| {
        let f = factors.and_then(|f| f.get(j)).copied().unwrap_or(1.0) as f64;
        (theta as f64).powf(-((2 * j) as f64) / hd as f64) / f
      })
      .collect();
    let mut out = Vec::with_capacity(positions * hd);
    for pos in 0..positions {
      let angles = inv.iter().map(|f| pos as f64 * f);
      let (cos, sin): (Vec<f32>, Vec<f32>) =
        angles.map(|a| (a.cos() as f32, a.sin() as f32)).unzip();
      out.extend_from_slice(&cos);
      out.extend_from_slice(&sin);
    }
    out
  }
}

// ============================================================================
// Prompt
// ============================================================================

fn language_name(code: &str) -> &str {
  match code {
    "en" => "English",
    "ru" => "Russian",
    "zh" => "Chinese",
    "ja" => "Japanese",
    "ko" => "Korean",
    "de" => "German",
    "fr" => "French",
    "es" => "Spanish",
    "pt" => "Portuguese",
    "it" => "Italian",
    "nl" => "Dutch",
    "he" => "Hebrew",
    "ar" => "Arabic",
    "uk" => "Ukrainian",
    "pl" => "Polish",
    "tr" => "Turkish",
    "vi" => "Vietnamese",
    "th" => "Thai",
    "id" => "Indonesian",
    "hi" => "Hindi",
    "fa" => "Persian",
    other => other,
  }
}

/// The system message: the task, optional rules (glossary) and the fixed subtitle constraints.
pub(crate) fn system_prompt(
  source: Option<&str>,
  target: &str,
  glossary: &[(String, String)],
) -> String {
  let src = source.map(str::trim).filter(|s| !s.is_empty());
  let task = match src {
    Some(src) => {
      format!("TASK: Translate {} subtitles into {}.", language_name(src), language_name(target))
    }
    None => format!("TASK: Translate subtitles into {}.", language_name(target)),
  };
  let mut out = task;
  let terms = glossary
    .iter()
    .map(|(a, b)| format!("{}={}", a.trim(), b.trim()))
    .collect::<Vec<_>>()
    .join("; ");
  if !terms.is_empty() {
    out.push_str(&format!("\nRULES: Terminology: {terms}."));
  }
  out.push_str(
    "\nTranslate only CURRENT_SOURCE. PREVIOUS_SOURCE and PREVIOUS_TRANSLATION are context only. \
     Preserve meaning, tone, slang, profanity, uncertainty, repetitions and incomplete speech. \
     Return only the final translation without labels or commentary.",
  );
  out
}

/// The user message: optional previous source text, then the segment to translate.
pub(crate) fn user_prompt(text: &str, context: Option<&str>) -> String {
  let ctx = context.map(str::trim).filter(|s| !s.is_empty());
  match ctx {
    Some(ctx) => format!("[PREVIOUS_SOURCE]\n{ctx}\n\n[CURRENT_SOURCE]\n{text}"),
    None => format!("[CURRENT_SOURCE]\n{text}"),
  }
}

/// `system` and `user` joined by [`PROMPT_SPLIT`], as the engine's prompt string carries them.
pub(crate) fn format_prompt(
  text: &str,
  source: Option<&str>,
  target: &str,
  context: Option<&str>,
  glossary: &[(String, String)],
) -> String {
  format!("{}{PROMPT_SPLIT}{}", system_prompt(source, target, glossary), user_prompt(text, context))
}

// ============================================================================
// Tokenizer
// ============================================================================

pub(crate) struct Tokenizer {
  vocab: Vec<String>,
  ids: std::collections::HashMap<String, u32>,
  /// `(left, right) -> (rank, merged_id)` from `tokenizer.ggml.merges`.
  merges: std::collections::HashMap<(u32, u32), (u32, u32)>,
  /// `<0xXX>` byte-fallback token IDs.
  byte_ids: [Option<u32>; 256],
  /// Control and user-defined pieces (`<bos>`, `<|turn>`, ...), skipped when decoding.
  special: Vec<bool>,
}

impl Tokenizer {
  pub fn load(g: &Gguf) -> Result<Self> {
    let tokens = g.array::<&str>("tokenizer.ggml.tokens")?;
    let types = g.array::<i32>("tokenizer.ggml.token_type")?;
    let merges_raw = g.array::<&str>("tokenizer.ggml.merges")?;
    if types.len() != tokens.len() {
      bail!("gemma4 tokenizer: {} tokens, {} types", tokens.len(), types.len());
    }
    let mut vocab = Vec::with_capacity(tokens.len());
    let mut ids = std::collections::HashMap::with_capacity(tokens.len());
    let mut byte_ids = [None; 256];
    for (i, &t) in tokens.iter().enumerate() {
      let id = i as u32;
      vocab.push(t.to_owned());
      ids.entry(t.to_owned()).or_insert(id);
      if let Some(hex) = t.strip_prefix("<0x").and_then(|s| s.strip_suffix('>'))
        && hex.len() == 2
        && let Ok(b) = u8::from_str_radix(hex, 16)
      {
        byte_ids[b as usize] = Some(id);
      }
    }
    let mut merges = std::collections::HashMap::with_capacity(merges_raw.len());
    for (rank, m) in merges_raw.iter().enumerate() {
      let Some((a, b)) = m.split_once(' ') else { continue };
      let (Some(&la), Some(&lb)) = (ids.get(a), ids.get(b)) else { continue };
      let mut joined = String::with_capacity(a.len() + b.len());
      joined.push_str(a);
      joined.push_str(b);
      if let Some(&mid) = ids.get(&joined) {
        merges.entry((la, lb)).or_insert((rank as u32, mid));
      }
    }
    Ok(Self {
      vocab,
      ids,
      merges,
      byte_ids,
      special: types.iter().map(|&t| matches!(t, 3 | 4)).collect(),
    })
  }

  pub fn encode(&self, text: &str) -> Vec<u32> {
    if text.is_empty() {
      return Vec::new();
    }
    let mut seq = Vec::with_capacity(text.len());
    let mut buf = [0u8; 4];
    for ch in text.chars() {
      let ch = if ch == ' ' { '▁' } else { ch };
      let s = ch.encode_utf8(&mut buf);
      if let Some(&id) = self.ids.get(s) {
        seq.push(id);
      } else {
        for &by in s.as_bytes() {
          if let Some(id) = self.byte_ids[by as usize] {
            seq.push(id);
          }
        }
      }
    }
    while seq.len() >= 2 {
      let mut best: Option<(u32, usize, u32)> = None;
      for i in 0..seq.len() - 1 {
        if let Some(&(rank, mid)) = self.merges.get(&(seq[i], seq[i + 1]))
          && best.is_none_or(|(br, _, _)| rank < br)
        {
          best = Some((rank, i, mid));
        }
      }
      let Some((_, i, mid)) = best else { break };
      seq[i] = mid;
      seq.remove(i + 1);
    }
    seq
  }

  pub fn decode(&self, ids: &[u32]) -> String {
    let mut bytes = Vec::new();
    for &id in ids {
      let i = id as usize;
      if i >= self.vocab.len() || self.special[i] {
        continue;
      }
      let p = &self.vocab[i];
      if let Some(hex) = p.strip_prefix("<0x").and_then(|s| s.strip_suffix('>'))
        && hex.len() == 2
        && let Ok(b) = u8::from_str_radix(hex, 16)
      {
        bytes.push(b);
        continue;
      }
      bytes.extend_from_slice(p.replace('▁', " ").as_bytes());
    }
    String::from_utf8_lossy(&bytes).into_owned()
  }

  /// The chat template: `<bos><|turn>system\n…<turn|>\n<|turn>user\n…<turn|>\n<|turn>model\n`,
  /// with `prompt` split into system and user by [`PROMPT_SPLIT`].
  pub fn encode_chat(&self, cfg: &Config, prompt: &str) -> Vec<u32> {
    let (system, user) = prompt.split_once(PROMPT_SPLIT).unwrap_or(("", prompt));
    let mut ids = Vec::with_capacity(prompt.len() + 16);
    ids.push(cfg.bos);
    ids.push(cfg.turn_start);
    ids.extend(self.encode(&format!("system\n{}", system.trim())));
    ids.push(cfg.turn_end);
    ids.extend(self.encode("\n"));
    ids.push(cfg.turn_start);
    ids.extend(self.encode(&format!("user\n{}", user.trim())));
    ids.push(cfg.turn_end);
    ids.extend(self.encode("\n"));
    ids.push(cfg.turn_start);
    ids.extend(self.encode("model\n"));
    ids
  }
}

// ============================================================================
// Numeric helpers
// ============================================================================

/// GELU in the tanh form (`gelu_pytorch_tanh`), as `gemma4.wgsl` computes it.
fn gelu_tanh(x: f32) -> f32 {
  let k = 0.797_884_6;
  0.5 * x * (1.0 + (k * (x + 0.044715 * x * x * x)).tanh())
}

/// The final logit softcap: `cap · tanh(x / cap)`, or `x` without one.
pub(crate) fn softcap(x: f32, cap: f32) -> f32 {
  if cap > 0.0 { cap * (x / cap).tanh() } else { x }
}

fn rms_inv(x: &[f32], eps: f32) -> f32 {
  let sum: f32 = x.iter().map(|v| v * v).sum();
  1.0 / (sum / x.len() as f32 + eps).sqrt()
}

// ============================================================================
// CPU model
// ============================================================================

/// A vocabulary-sized embedding read row by row from the file's raw bytes, so the packed table
/// (the PLE token embedding is `layers * ple_dim` wide) never expands to F32 as a whole.
struct Rows {
  data: Vec<u8>,
  ty: Type,
  row_bytes: usize,
  row_len: usize,
}

impl Rows {
  fn load(t: &Tensor) -> Result<Self> {
    let ty = t.ty;
    if !matches!(
      ty,
      Type::F32 | Type::F16 | Type::BF16 | Type::Q8_0 | Type::Q4_K | Type::Q5_K | Type::Q6_K
    ) {
      bail!("gemma4 per-layer token embedding: unsupported type {ty:?}");
    }
    let row_len = t.len() / t.dims.last().unwrap();
    let mut data = Vec::new();
    t.read(1 << 20, |_, piece| data.extend_from_slice(piece))?;
    let row_bytes = data.len() / t.dims.last().unwrap();
    Ok(Self { data, ty, row_bytes, row_len })
  }

  fn row_into(&self, id: usize, out: &mut [f32]) {
    let out = &mut out[..self.row_len];
    let row = &self.data[id * self.row_bytes..][..self.row_bytes];
    match self.ty {
      Type::F32 => {
        for (o, c) in out.iter_mut().zip(row.as_chunks::<4>().0) {
          *o = f32::from_le_bytes(*c);
        }
      }
      Type::F16 => {
        for (o, c) in out.iter_mut().zip(row.as_chunks::<2>().0) {
          *o = f16::from_le_bytes(*c).to_f32();
        }
      }
      Type::BF16 => {
        for (o, c) in out.iter_mut().zip(row.as_chunks::<2>().0) {
          *o = f32::from_bits((u16::from_le_bytes(*c) as u32) << 16);
        }
      }
      Type::Q8_0 => {
        for (o, b) in out.as_chunks_mut::<32>().0.iter_mut().zip(row.as_chunks::<34>().0) {
          let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
          for (o, &q) in o.iter_mut().zip(&b[2..]) {
            *o = q as i8 as f32 * d;
          }
        }
      }
      Type::Q4_K | Type::Q5_K => {
        let (size, five) = if self.ty == Type::Q4_K { (144, false) } else { (176, true) };
        for (o, b) in out.as_chunks_mut::<256>().0.iter_mut().zip(row.chunks_exact(size)) {
          let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
          let min = f16::from_le_bytes([b[2], b[3]]).to_f32();
          let scales: &[u8; 12] = b[4..16].try_into().unwrap();
          let codes = if five {
            crate::gguf::q5k_codes(b.try_into().unwrap())
          } else {
            crate::gguf::q4k_codes(b[16..].try_into().unwrap())
          };
          for j in 0..8 {
            let (sc, m) = crate::gguf::scale_min_k4(scales, j);
            let (d1, m1) = (d * sc as f32, min * m as f32);
            for l in 0..32 {
              o[j * 32 + l] = d1 * codes[j * 32 + l] as f32 - m1;
            }
          }
        }
      }
      Type::Q6_K => {
        for (o, b) in out.as_chunks_mut::<256>().0.iter_mut().zip(row.as_chunks::<210>().0) {
          let d = f16::from_le_bytes([b[208], b[209]]).to_f32();
          let scales: &[u8; 16] = b[192..208].try_into().unwrap();
          let codes = crate::gguf::q6k_codes(b);
          for i in 0..256 {
            o[i] = d * scales[i / 16] as i8 as f32 * codes[i] as f32;
          }
        }
      }
      _ => unreachable!(),
    }
  }
}

struct CpuLayer {
  hd: usize,
  sliding: bool,
  attn_norm: Vec<f32>,
  q: CpuLinear,
  k: Option<CpuLinear>,
  v: Option<CpuLinear>,
  q_norm: Vec<f32>,
  k_norm: Option<Vec<f32>>,
  o: CpuLinear,
  post_attn_norm: Vec<f32>,
  ffn_norm: Vec<f32>,
  gate: CpuLinear,
  up: CpuLinear,
  down: CpuLinear,
  post_ffw_norm: Vec<f32>,
  inp_gate: CpuLinear,
  proj: CpuLinear,
  post_norm: Vec<f32>,
  out_scale: f32,
}

struct CpuState {
  /// Per layer with its own K/V: `[cols][kv_heads * hd]` f32.
  k: Vec<Option<Vec<f32>>>,
  v: Vec<Option<Vec<f32>>>,
  cols: usize,
}

pub(crate) struct CpuModel {
  cfg: Config,
  layers: Vec<CpuLayer>,
  norm: Vec<f32>,
  embed: CpuLinear,
  ple_model_proj: CpuLinear,
  ple_proj_norm: Vec<f32>,
  ple_tok: Rows,
  rope_freqs: Vec<f32>,
}

impl CpuModel {
  pub fn load(g: &Gguf, cfg: Config) -> Result<Self> {
    let (d, heads, kv_heads) = (cfg.d, cfg.heads, cfg.kv_heads);
    let layer = |i: usize| {
      let w = |n: &str, dims: &[usize]| g.tensor(&format!("blk.{i}.{n}"), dims);
      let hd = cfg.hd(i);
      let ffn = cfg.ffn[i];
      let q_dim = heads * hd;
      let kv = kv_heads * hd;
      let own = !cfg.is_shared(i);
      let (k, v, k_norm) = if own {
        (
          Some(CpuLinear::new(&[w("attn_k.weight", &[d, kv])?], Vec::new())?),
          Some(CpuLinear::new(&[w("attn_v.weight", &[d, kv])?], Vec::new())?),
          Some(w("attn_k_norm.weight", &[hd])?.to_f32()?),
        )
      } else {
        (None, None, None)
      };
      Ok(CpuLayer {
        hd,
        sliding: cfg.sliding[i],
        attn_norm: w("attn_norm.weight", &[d])?.to_f32()?,
        q: CpuLinear::new(&[w("attn_q.weight", &[d, q_dim])?], Vec::new())?,
        k,
        v,
        q_norm: w("attn_q_norm.weight", &[hd])?.to_f32()?,
        k_norm,
        o: CpuLinear::new(&[w("attn_output.weight", &[q_dim, d])?], Vec::new())?,
        post_attn_norm: w("post_attention_norm.weight", &[d])?.to_f32()?,
        ffn_norm: w("ffn_norm.weight", &[d])?.to_f32()?,
        gate: CpuLinear::new(&[w("ffn_gate.weight", &[d, ffn])?], Vec::new())?,
        up: CpuLinear::new(&[w("ffn_up.weight", &[d, ffn])?], Vec::new())?,
        down: CpuLinear::new(&[w("ffn_down.weight", &[ffn, d])?], Vec::new())?,
        post_ffw_norm: w("post_ffw_norm.weight", &[d])?.to_f32()?,
        inp_gate: CpuLinear::new(&[w("inp_gate.weight", &[d, cfg.ple_dim])?], Vec::new())?,
        proj: CpuLinear::new(&[w("proj.weight", &[cfg.ple_dim, d])?], Vec::new())?,
        post_norm: w("post_norm.weight", &[d])?.to_f32()?,
        out_scale: w("layer_output_scale.weight", &[1])?.to_f32()?[0],
      })
    };
    let total_ple = cfg.layers * cfg.ple_dim;
    let (layers, embed, ple_model_proj, ple_tok) = std::thread::scope(|s| {
      let layers = s.spawn(|| parallel(cfg.layers, layer));
      let embed = CpuLinear::new(&[g.tensor("token_embd.weight", &[d, cfg.vocab])?], Vec::new());
      let proj =
        CpuLinear::new(&[g.tensor("per_layer_model_proj.weight", &[d, total_ple])?], Vec::new());
      let tok = Rows::load(&g.tensor("per_layer_token_embd.weight", &[total_ple, cfg.vocab])?);
      Ok::<_, crate::Error>((layers.join().unwrap()?, embed?, proj?, tok?))
    })?;
    let norm = g.tensor("output_norm.weight", &[d])?.to_f32()?;
    // Scaling `per_layer_model_proj` by 1/√d before RMSNorm cancels out of the numerator and
    // denominator, leaving only `eps * d` inside the square root; `ple_proj_norm` stays unscaled.
    let ple_proj_norm = g.tensor("per_layer_proj_norm.weight", &[cfg.ple_dim])?.to_f32()?;
    let rope_freqs = g.tensor("rope_freqs.weight", &[cfg.hd_full / 2])?.to_f32()?;
    Ok(Self { cfg, layers, norm, embed, ple_model_proj, ple_proj_norm, ple_tok, rope_freqs })
  }

  fn new_state(&self, cols: usize) -> CpuState {
    let c = &self.cfg;
    let (mut k, mut v) = (Vec::new(), Vec::new());
    for i in 0..c.layers {
      if c.is_shared(i) {
        k.push(None);
        v.push(None);
      } else {
        let n = cols * c.kv_heads * c.hd(i);
        k.push(Some(vec![0.0; n]));
        v.push(Some(vec![0.0; n]));
      }
    }
    CpuState { k, v, cols }
  }

  fn tables(&self, cols: usize) -> (Vec<f32>, Vec<f32>) {
    let c = &self.cfg;
    (
      c.rope_table(c.rope_theta_swa, c.hd_swa, cols, None),
      c.rope_table(c.rope_theta_full, c.hd_full, cols, Some(self.rope_freqs.as_slice())),
    )
  }

  /// The PLE rows of `ids`, `[rows][layers * ple_dim]`, from the (scaled) embeddings `x`.
  fn ple_rows(&self, x: &[f32], ids: &[u32], rows: usize) -> Vec<f32> {
    let c = &self.cfg;
    let (ple, total) = (c.ple_dim, c.layers * c.ple_dim);
    let mut ctx = vec![0.0; rows * total];
    if rows == 1 {
      cpu_gemv(x, &self.ple_model_proj, &mut ctx, Epilogue::Bias);
    } else {
      cpu_gemm(x, &self.ple_model_proj, &mut ctx, rows, Epilogue::Bias);
    }
    let mut normed = vec![0.0; ple];
    let eps = c.rms_eps * c.d as f32;
    for row in ctx.chunks_exact_mut(ple) {
      cpu_rms_norm(row, &self.ple_proj_norm, &mut normed, eps);
      row.copy_from_slice(&normed);
    }
    let mut tok = vec![0.0; total];
    let tok_scale = (ple as f32).sqrt();
    let mix = std::f32::consts::FRAC_1_SQRT_2;
    for (r, &id) in ids.iter().enumerate() {
      self.ple_tok.row_into(id as usize, &mut tok);
      for (i, &t) in tok.iter().enumerate().take(total) {
        let at = r * total + i;
        ctx[at] = (ctx[at] + t * tok_scale) * mix;
      }
    }
    ctx
  }

  #[allow(clippy::too_many_arguments)]
  fn attend_row(
    &self,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    o: &mut [f32],
    pos: usize,
    window: usize,
    scores: &mut Vec<f32>,
  ) {
    let c = &self.cfg;
    let (heads, kv_heads, hd, group) = (c.heads, c.kv_heads, q.len() / c.heads, c.group());
    let start = if window == 0 { 0 } else { (pos + 1).saturating_sub(window) };
    let count = pos + 1 - start;
    if scores.len() < count {
      scores.resize(count, 0.0);
    }
    let scores = &mut scores[..count];
    for h in 0..heads {
      let kh = h / group;
      let qh = &q[h * hd..][..hd];
      for (t, s) in scores.iter_mut().enumerate() {
        let kb = ((start + t) * kv_heads + kh) * hd;
        *s = qh.iter().zip(&k[kb..][..hd]).map(|(a, b)| a * b).sum();
      }
      let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
      let mut sum = 0.0;
      for s in scores.iter_mut() {
        *s = (*s - max).exp();
        sum += *s;
      }
      let inv = 1.0 / sum;
      let oh = &mut o[h * hd..][..hd];
      oh.fill(0.0);
      for (t, &w) in scores.iter().enumerate() {
        let vb = ((start + t) * kv_heads + kh) * hd;
        let w = w * inv;
        for i in 0..hd {
          oh[i] += w * v[vb + i];
        }
      }
    }
  }

  #[allow(clippy::too_many_arguments)]
  fn forward_rows(
    &self,
    state: &mut CpuState,
    ids: &[u32],
    pos: usize,
    rope_swa: &[f32],
    rope_full: &[f32],
    need_argmax: bool,
  ) -> u32 {
    let c = &self.cfg;
    let rows = ids.len();
    let d = c.d;
    let total_ple = c.layers * c.ple_dim;
    let sqrt_d = (d as f32).sqrt();

    let mut x = vec![0.0; rows * d];
    for (&id, dst) in ids.iter().zip(x.chunks_exact_mut(d)) {
      self.embed.row_into(id as usize, dst);
      for v in dst.iter_mut() {
        *v *= sqrt_d;
      }
    }
    let ple = self.ple_rows(&x, ids, rows);

    let q_max = c.heads * c.hd_full;
    let kv_max = c.kv_heads * c.hd_full;
    let mut y = vec![0.0; rows * d];
    let mut q = vec![0.0; rows * q_max];
    let mut k = vec![0.0; rows * kv_max];
    let mut v = vec![0.0; rows * kv_max];
    let mut att = vec![0.0; rows * q_max];
    let mut h = vec![0.0; rows * c.d_ff];
    let mut f = vec![0.0; rows * c.d_ff];
    let mut p = vec![0.0; rows * c.ple_dim];
    let mut o = vec![0.0; rows * d];
    let mut scores = Vec::new();

    let mm = |a: &[f32], l: &CpuLinear, out: &mut [f32]| {
      if rows == 1 {
        cpu_gemv(a, l, out, Epilogue::Bias);
      } else {
        cpu_gemm(a, l, out, rows, Epilogue::Bias);
      }
    };

    for (li, layer) in self.layers.iter().enumerate() {
      let hd = layer.hd;
      let q_dim = c.heads * hd;
      let kv = c.kv_heads * hd;
      let own = !c.is_shared(li);
      let rope = if layer.sliding { rope_swa } else { rope_full };

      cpu_rms_norm(&x, &layer.attn_norm, &mut y, c.rms_eps);
      mm(&y, &layer.q, &mut q[..rows * q_dim]);
      if own {
        mm(&y, layer.k.as_ref().unwrap(), &mut k[..rows * kv]);
        mm(&y, layer.v.as_ref().unwrap(), &mut v[..rows * kv]);
      }
      cpu_head_norm(
        &mut q[..rows * q_dim],
        [q_dim, 0, c.heads],
        &layer.q_norm,
        c.rms_eps,
        Some(&rope[pos * hd..]),
      );
      if own {
        cpu_head_norm(
          &mut k[..rows * kv],
          [kv, 0, c.kv_heads],
          layer.k_norm.as_ref().unwrap(),
          c.rms_eps,
          Some(&rope[pos * hd..]),
        );
        let ones = vec![1.0; hd];
        cpu_head_norm(&mut v[..rows * kv], [kv, 0, c.kv_heads], &ones, c.rms_eps, None);
        let kc = state.k[li].as_mut().unwrap();
        let vc = state.v[li].as_mut().unwrap();
        for r in 0..rows {
          let at = (pos + r) * kv;
          kc[at..][..kv].copy_from_slice(&k[r * kv..][..kv]);
          vc[at..][..kv].copy_from_slice(&v[r * kv..][..kv]);
        }
      }
      let src = c.kv_source(li);
      let (kc, vc) = (state.k[src].as_ref().unwrap(), state.v[src].as_ref().unwrap());
      let window = if layer.sliding { c.sliding_window } else { 0 };
      for r in 0..rows {
        let base = r * q_dim;
        let (q_row, o_row) = (&q[base..][..q_dim], &mut att[base..][..q_dim]);
        self.attend_row(q_row, kc, vc, o_row, pos + r, window, &mut scores);
      }
      mm(&att[..rows * q_dim], &layer.o, &mut o);
      cpu_rms_norm(&o, &layer.post_attn_norm, &mut y, c.rms_eps);
      for i in 0..rows * d {
        x[i] += y[i];
      }

      let ffn = c.ffn[li];
      cpu_rms_norm(&x, &layer.ffn_norm, &mut y, c.rms_eps);
      mm(&y, &layer.gate, &mut h[..rows * ffn]);
      mm(&y, &layer.up, &mut f[..rows * ffn]);
      for (g, u) in h[..rows * ffn].iter_mut().zip(&f[..rows * ffn]) {
        *g = gelu_tanh(*g) * u;
      }
      mm(&h[..rows * ffn], &layer.down, &mut o);
      cpu_rms_norm(&o, &layer.post_ffw_norm, &mut y, c.rms_eps);
      for i in 0..rows * d {
        x[i] += y[i];
      }

      mm(&x, &layer.inp_gate, &mut p);
      for r in 0..rows {
        let off = r * total_ple + li * c.ple_dim;
        for i in 0..c.ple_dim {
          p[r * c.ple_dim + i] = gelu_tanh(p[r * c.ple_dim + i]) * ple[off + i];
        }
      }
      mm(&p, &layer.proj, &mut o);
      cpu_rms_norm(&o, &layer.post_norm, &mut y, c.rms_eps);
      for i in 0..rows * d {
        x[i] = (x[i] + y[i]) * layer.out_scale;
      }
    }

    if !need_argmax {
      return 0;
    }
    let last = &x[(rows - 1) * d..];
    cpu_rms_norm(last, &self.norm, &mut y[..d], c.rms_eps);
    gemv_argmax(&y[..d], &self.embed)
  }

  pub fn generate(&self, prompt: &[u32], max_new: usize) -> Vec<u32> {
    let cols = prompt.len() + max_new;
    let (rope_swa, rope_full) = self.tables(cols);
    let mut state = self.new_state(cols);
    let mut out = Vec::new();
    let prefill = prompt.len();
    let mut next = self.forward_rows(&mut state, prompt, 0, &rope_swa, &rope_full, true);
    for step in 0..max_new {
      if self.cfg.is_stop(next) {
        break;
      }
      out.push(next);
      if step + 1 == max_new {
        break;
      }
      next = self.forward_rows(&mut state, &[next], prefill + step, &rope_swa, &rope_full, true);
    }
    out
  }
}

// ============================================================================
// GPU model
// ============================================================================

struct GpuLayer {
  hd: usize,
  sliding: bool,
  attn_norm: Channels,
  q: GpuLinear,
  k: Option<GpuLinear>,
  v: Option<GpuLinear>,
  q_norm: Buffer,
  k_norm: Option<Buffer>,
  o: GpuLinear,
  post_attn_norm: Channels,
  ffn_norm: Channels,
  gate: GpuLinear,
  up: GpuLinear,
  down: GpuLinear,
  post_ffw_norm: Channels,
  inp_gate: GpuLinear,
  proj: GpuLinear,
  post_norm: Channels,
  out_scale: f32,
}

pub(crate) struct GpuModel {
  cfg: Config,
  layers: Vec<GpuLayer>,
  norm: Channels,
  embed: GpuLinear,
  ple_model_proj: GpuLinear,
  ple_tok: Rows,
  ple_norm: Channels,
  rope_freqs: Vec<f32>,
  /// Reusable KV caches, activations, bind groups and PLE scratch, grown on demand.
  cache: std::sync::Mutex<Option<GpuCache>>,
}

/// The state one translation keeps between its prompt and its decode steps, and across calls
/// while they fit: every cue otherwise reallocates 15 layers of KV cache and re-uploads the RoPE
/// tables, and the bind groups cache saves rebinding each dispatch.
pub(crate) struct GpuCache {
  pub buffers: GpuBuffers,
  pub pre_groups: Groups,
  pub step_groups: Groups,
  /// The per-layer token embedding rows of the token(s) being run, `rows * layers * ple_dim`.
  pub ple: Vec<f32>,
}

#[derive(Clone)]
pub(crate) struct GpuBuffers {
  rows: usize,
  cols: usize,
  x: Buffer,
  y: Buffer,
  scratch: Buffer,
  q: Buffer,
  k: Buffer,
  v: Buffer,
  att: Buffer,
  out: Buffer,
  h: Buffer,
  f: Buffer,
  act: Buffer,
  ple_ctx: Buffer,
  ple_tok: Buffer,
  ple: Buffer,
  ple_gate: Buffer,
  ple_act: Buffer,
  pub logits: Buffer,
  zeros: Buffer,
  ones: Buffer,
  k_cache: Vec<Option<Buffer>>,
  v_cache: Vec<Option<Buffer>>,
  rope_swa: Buffer,
  rope_full: Buffer,
}

impl GpuModel {
  pub fn load(gpu: &Gpu, g: &Gguf, cfg: Config) -> Result<Self> {
    let (d, heads, kv_heads) = (cfg.d, cfg.heads, cfg.kv_heads);
    let channels = |name: &str| {
      let w = g.tensor(name, &[d])?.to_f32()?;
      gpu.channels(&w, &vec![0.0; d])
    };
    let layer = |i: usize| {
      let w = |n: &str, dims: &[usize]| g.tensor(&format!("blk.{i}.{n}"), dims);
      let hd = cfg.hd(i);
      let ffn = cfg.ffn[i];
      let q_dim = heads * hd;
      let kv = kv_heads * hd;
      let own = !cfg.is_shared(i);
      let (k, v, k_norm) = if own {
        (
          Some(gpu.linear(&[w("attn_k.weight", &[d, kv])?], &[])?),
          Some(gpu.linear(&[w("attn_v.weight", &[d, kv])?], &[])?),
          Some(gpu.upload(&w("attn_k_norm.weight", &[hd])?.to_f32()?)?),
        )
      } else {
        (None, None, None)
      };
      Ok(GpuLayer {
        hd,
        sliding: cfg.sliding[i],
        attn_norm: channels(&format!("blk.{i}.attn_norm.weight"))?,
        q: gpu.linear(&[w("attn_q.weight", &[d, q_dim])?], &[])?,
        k,
        v,
        q_norm: gpu.upload(&w("attn_q_norm.weight", &[hd])?.to_f32()?)?,
        k_norm,
        o: gpu.linear(&[w("attn_output.weight", &[q_dim, d])?], &[])?,
        post_attn_norm: channels(&format!("blk.{i}.post_attention_norm.weight"))?,
        ffn_norm: channels(&format!("blk.{i}.ffn_norm.weight"))?,
        gate: gpu.linear(&[w("ffn_gate.weight", &[d, ffn])?], &[])?,
        up: gpu.linear(&[w("ffn_up.weight", &[d, ffn])?], &[])?,
        down: gpu.linear(&[w("ffn_down.weight", &[ffn, d])?], &[])?,
        post_ffw_norm: channels(&format!("blk.{i}.post_ffw_norm.weight"))?,
        inp_gate: gpu.linear(&[w("inp_gate.weight", &[d, cfg.ple_dim])?], &[])?,
        proj: gpu.linear(&[w("proj.weight", &[cfg.ple_dim, d])?], &[])?,
        post_norm: channels(&format!("blk.{i}.post_norm.weight"))?,
        out_scale: w("layer_output_scale.weight", &[1])?.to_f32()?[0],
      })
    };
    let total_ple = cfg.layers * cfg.ple_dim;
    let (layers, embed, ple_model_proj, ple_tok) = std::thread::scope(|s| {
      let layers = s.spawn(|| parallel(cfg.layers, layer));
      let embed = gpu.linear(&[g.tensor("token_embd.weight", &[d, cfg.vocab])?], &[]);
      let proj = gpu.linear(&[g.tensor("per_layer_model_proj.weight", &[d, total_ple])?], &[]);
      let tok = Rows::load(&g.tensor("per_layer_token_embd.weight", &[total_ple, cfg.vocab])?);
      Ok::<_, crate::Error>((layers.join().unwrap()?, embed?, proj?, tok?))
    })?;
    let norm = gpu.channels(&g.tensor("output_norm.weight", &[d])?.to_f32()?, &vec![0.0; d])?;
    let ple_norm_w = g.tensor("per_layer_proj_norm.weight", &[cfg.ple_dim])?.to_f32()?;
    let ple_norm = gpu.channels(&ple_norm_w, &vec![0.0; cfg.ple_dim])?;
    let rope_freqs = g.tensor("rope_freqs.weight", &[cfg.hd_full / 2])?.to_f32()?;
    Ok(Self {
      cfg,
      layers,
      norm,
      embed,
      ple_model_proj,
      ple_tok,
      ple_norm,
      rope_freqs,
      cache: std::sync::Mutex::new(None),
    })
  }

  pub fn cache(
    &self,
    gpu: &Gpu,
    rows: usize,
    cols: usize,
  ) -> std::sync::MutexGuard<'_, Option<GpuCache>> {
    let mut guard = self.cache.lock().unwrap_or_else(|e| e.into_inner());
    let fits = guard.as_ref().is_some_and(|c| c.buffers.rows >= rows && c.buffers.cols >= cols);
    if !fits {
      *guard = Some(GpuCache {
        buffers: self.alloc_buffers(gpu, rows, cols),
        pre_groups: Groups::new(),
        step_groups: Groups::new(),
        ple: Vec::new(),
      });
    }
    guard
  }

  fn alloc_buffers(&self, gpu: &Gpu, rows: usize, cols: usize) -> GpuBuffers {
    let c = &self.cfg;
    let (d, heads, kv_heads) = (c.d, c.heads, c.kv_heads);
    let total_ple = c.layers * c.ple_dim;
    let q_max = heads * c.hd_full;
    let kv_max = kv_heads * c.hd_full;
    let mut k_cache = Vec::new();
    let mut v_cache = Vec::new();
    for i in 0..c.layers {
      if c.is_shared(i) {
        k_cache.push(None);
        v_cache.push(None);
      } else {
        // K/V are cached as F16 pairs in one word each: half the words, half the bytes.
        let n = cols * kv_heads * c.hd(i) / 2;
        k_cache.push(Some(gpu.buffer(n)));
        v_cache.push(Some(gpu.buffer(n)));
      }
    }
    let rope_swa = gpu.buffer(cols * c.hd_swa);
    let rope_full = gpu.buffer(cols * c.hd_full);
    gpu.write(&rope_swa, &c.rope_table(c.rope_theta_swa, c.hd_swa, cols, None));
    gpu.write(
      &rope_full,
      &c.rope_table(c.rope_theta_full, c.hd_full, cols, Some(self.rope_freqs.as_slice())),
    );
    let zeros = gpu.buffer(d.max(total_ple));
    let ones = gpu.buffer(c.hd_full);
    gpu.write(&ones, &vec![1.0; c.hd_full]);
    GpuBuffers {
      rows,
      cols,
      x: gpu.buffer(rows * d),
      y: gpu.buffer(rows * d),
      scratch: gpu.buffer(rows * d),
      q: gpu.buffer(rows * q_max),
      k: gpu.buffer(rows * kv_max),
      v: gpu.buffer(rows * kv_max),
      att: gpu.buffer(rows * q_max),
      out: gpu.buffer(rows * d),
      h: gpu.buffer(rows * c.d_ff),
      f: gpu.buffer(rows * c.d_ff),
      act: gpu.buffer(rows * c.d_ff),
      ple_ctx: gpu.buffer(rows * total_ple),
      ple_tok: gpu.buffer(rows * total_ple),
      ple: gpu.buffer(rows * total_ple),
      ple_gate: gpu.buffer(rows * c.ple_dim),
      ple_act: gpu.buffer(rows * c.ple_dim),
      logits: gpu.buffer(c.vocab),
      zeros,
      ones,
      k_cache,
      v_cache,
      rope_swa,
      rope_full,
    }
  }

  fn mm(p: &mut Pass, a: &Buffer, l: &GpuLinear, c: &Buffer, rows: usize, e: Epilogue) {
    if rows == 1 {
      p.gemv(a, l, c, e, 0);
    } else {
      p.gemm(a, l, c, rows, e);
    }
  }

  /// Writes the per-layer token embedding rows for `ids` into `b.ple_tok`.
  /// Keeping this 2.35B-weight table on the CPU avoids a >2 GiB GPU weight buffer.
  pub fn fill_ple_tok(&self, gpu: &Gpu, b: &GpuBuffers, ids: &[u32], scratch: &mut Vec<f32>) {
    let total = self.cfg.layers * self.cfg.ple_dim;
    let need = ids.len() * total;
    scratch.resize(need, 0.0);
    for (r, &id) in ids.iter().enumerate() {
      self.ple_tok.row_into(id as usize, &mut scratch[r * total..(r + 1) * total]);
    }
    gpu.write(&b.ple_tok, scratch);
  }

  fn record_ple(&self, p: &mut Pass, b: &GpuBuffers, rows: usize) {
    let c = &self.cfg;
    let total = c.layers * c.ple_dim;
    Self::mm(p, &b.x, &self.ple_model_proj, &b.ple_ctx, rows, Epilogue::Bias);
    let eps = c.rms_eps * c.d as f32;
    p.rms_norm(&b.ple_ctx, &self.ple_norm, &b.ple, None, rows * c.layers, c.ple_dim, eps);
    p.g4_ple(
      &b.ple,
      &b.ple_tok,
      &b.ple_ctx,
      rows * total,
      ((c.ple_dim as f32).sqrt(), std::f32::consts::FRAC_1_SQRT_2),
    );
  }

  #[allow(clippy::too_many_arguments)]
  fn record_layer(&self, p: &mut Pass, b: &GpuBuffers, li: usize, rows: usize, pos: usize) {
    let c = &self.cfg;
    let l = &self.layers[li];
    let (d, hd) = (c.d, l.hd);
    let q_dim = c.heads * hd;
    let kv = c.kv_heads * hd;
    let own = !c.is_shared(li);
    let rope = if l.sliding { (&b.rope_swa, pos) } else { (&b.rope_full, pos) };

    p.rms_norm(&b.x, &l.attn_norm, &b.y, None, rows, d, c.rms_eps);
    Self::mm(p, &b.y, &l.q, &b.q, rows, Epilogue::Bias);
    if own {
      Self::mm(p, &b.y, l.k.as_ref().unwrap(), &b.k, rows, Epilogue::Bias);
      Self::mm(p, &b.y, l.v.as_ref().unwrap(), &b.v, rows, Epilogue::Bias);
    }
    p.head_norm(&b.q, (&l.q_norm, 0), rows, [q_dim, 0, c.heads, hd], c.rms_eps, Some(rope));
    if own {
      p.head_norm(
        &b.k,
        (l.k_norm.as_ref().unwrap(), 0),
        rows,
        [kv, 0, c.kv_heads, hd],
        c.rms_eps,
        Some(rope),
      );
      p.head_norm(&b.v, (&b.ones, 0), rows, [kv, 0, c.kv_heads, hd], c.rms_eps, None);
      let kc = b.k_cache[li].as_ref().unwrap();
      let vc = b.v_cache[li].as_ref().unwrap();
      p.g4_pack(&b.k, kc, kv, rows, pos);
      p.g4_pack(&b.v, vc, kv, rows, pos);
    }
    let src = c.kv_source(li);
    let (kc, vc) = (b.k_cache[src].as_ref().unwrap(), b.v_cache[src].as_ref().unwrap());
    let window = if l.sliding { c.sliding_window } else { 0 };
    p.g4_attend(&b.q, kc, vc, &b.att, [c.heads, c.kv_heads, hd], b.cols, pos, window, rows);
    Self::mm(p, &b.att, &l.o, &b.out, rows, Epilogue::Bias);
    p.g4_rms_add_scale(&b.out, &l.post_attn_norm, &b.x, &b.scratch, rows, d, c.rms_eps, 1.0);

    let ffn = c.ffn[li];
    p.rms_norm(&b.scratch, &l.ffn_norm, &b.y, None, rows, d, c.rms_eps);
    Self::mm(p, &b.y, &l.gate, &b.h, rows, Epilogue::Bias);
    Self::mm(p, &b.y, &l.up, &b.f, rows, Epilogue::Bias);
    p.g4_gelu_mul(&b.h, &b.f, &b.act, (rows, ffn), (ffn, 0));
    Self::mm(p, &b.act, &l.down, &b.out, rows, Epilogue::Bias);
    p.g4_rms_add_scale(&b.out, &l.post_ffw_norm, &b.scratch, &b.y, rows, d, c.rms_eps, 1.0);

    Self::mm(p, &b.y, &l.inp_gate, &b.ple_gate, rows, Epilogue::Bias);
    let total = c.layers * c.ple_dim;
    p.g4_gelu_mul(&b.ple_gate, &b.ple_ctx, &b.ple_act, (rows, c.ple_dim), (total, li * c.ple_dim));
    Self::mm(p, &b.ple_act, &l.proj, &b.out, rows, Epilogue::Bias);
    p.g4_rms_add_scale(&b.out, &l.post_norm, &b.y, &b.x, rows, d, c.rms_eps, l.out_scale);
  }

  /// Records the prompt rows `ids[i..i + rows]` at positions `pos..`, leaving the residual stream
  /// in `b.x` (no logits).
  pub fn record_rows(
    &self,
    p: &mut Pass,
    b: &GpuBuffers,
    (ids, i): (&Buffer, usize),
    rows: usize,
    pos: usize,
  ) {
    let c = &self.cfg;
    p.embed_rows(&self.embed, &b.zeros, (&b.x, 0), (ids, i), rows, 0);
    p.scale2(&b.x, &b.scratch, rows * c.d, (c.d as f32).sqrt(), 0.0);
    self.record_ple(p, b, rows);
    let items: Vec<usize> = (0..c.layers).collect();
    p.layers(&items, |p, &li| {
      self.record_layer(p, b, li, rows, pos);
      &b.x
    });
  }

  /// Records one token `ids[i]` at position `pos`, its logits into `b.logits`.
  pub fn record_step(&self, p: &mut Pass, b: &GpuBuffers, token: (&Buffer, usize), pos: usize) {
    let c = &self.cfg;
    p.embed(&self.embed, &b.zeros, &b.x, token, 0);
    p.scale2(&b.x, &b.scratch, c.d, (c.d as f32).sqrt(), 0.0);
    self.record_ple(p, b, 1);
    for li in 0..c.layers {
      self.record_layer(p, b, li, 1, pos);
    }
    p.rms_norm(&b.x, &self.norm, &b.y, None, 1, c.d, c.rms_eps);
    // Greedy decode argmaxes the logits, and the softcap is strictly monotonic: skip it.
    p.gemv(&b.y, &self.embed, &b.logits, Epilogue::Bias, 0);
  }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
  use super::*;

  fn config(layers: usize, shared: usize) -> Config {
    Config {
      layers,
      d: 64,
      d_ff: 128,
      ffn: vec![128; layers],
      heads: 4,
      kv_heads: 1,
      hd_swa: 16,
      hd_full: 32,
      rope_theta_swa: 10_000.0,
      rope_theta_full: 1_000_000.0,
      sliding_window: 8,
      sliding: (0..layers).map(|i| i % 5 != 4).collect(),
      shared_kv_layers: shared,
      ple_dim: 8,
      rms_eps: 1e-6,
      softcap: 30.0,
      vocab: 128,
      max_pos: 64,
      bos: 2,
      eos: 1,
      turn_start: 3,
      turn_end: 4,
    }
  }

  #[test]
  fn config_validation_rejects_bad_geometry() {
    assert!(config(10, 5).validate().is_ok());
    let mut c = config(10, 4);
    c.heads = 3;
    c.kv_heads = 2;
    assert!(c.validate().is_err());
    let mut c = config(10, 10);
    c.shared_kv_layers = 10;
    assert!(c.validate().is_err());
    let mut c = config(10, 0);
    c.sliding.clear();
    assert!(c.validate().is_err());
  }

  #[test]
  fn shared_kv_reads_the_last_own_layer_of_each_kind() {
    // Pattern 4 sliding then 1 full: layers 0..14 own K/V (last sliding 13, last full 14).
    let c = config(35, 20);
    for i in 15..35 {
      let want = if c.sliding[i] { 13 } else { 14 };
      assert_eq!(c.kv_source(i), want, "layer {i}");
      assert!(c.is_shared(i));
    }
    assert_eq!(c.kv_source(13), 13);
    assert_eq!(c.kv_source(14), 14);
    assert!(!c.is_shared(12));
  }

  #[test]
  fn softcap_is_symmetric_and_bounded() {
    assert_eq!(softcap(0.0, 30.0), 0.0);
    assert!((softcap(30.0, 30.0) - 30.0 * 1.0f32.tanh()).abs() < 1e-6);
    assert!(softcap(1.0e9, 30.0) <= 30.0);
    assert!(softcap(-1.0e9, 30.0) >= -30.0);
    assert_eq!(softcap(2.5, 0.0), 2.5);
  }

  #[test]
  fn proportional_rope_zeroes_the_unrotated_pairs() {
    let c = config(5, 0);
    let factors: Vec<f32> = (0..16).map(|j| if j < 8 { 1.0 } else { 1e30 }).collect();
    let table = c.rope_table(1_000_000.0, 32, 2, Some(factors.as_slice()));
    let row = &table[32..64];
    for j in 8..16 {
      assert!((row[j] - 1.0).abs() < 1e-6, "cos {j}");
      assert!(row[16 + j].abs() < 1e-6, "sin {j}");
    }
    // The rotated pairs match the plain formula.
    let plain = c.rope_table(1_000_000.0, 32, 2, None);
    for j in 0..8 {
      assert!((row[j] - plain[32 + j]).abs() < 1e-6);
    }
  }

  #[test]
  fn prompt_has_the_subtitle_blocks_and_template() {
    let s = system_prompt(Some("en"), "ru", &[]);
    assert!(s.starts_with("TASK: Translate English subtitles into Russian."));
    assert!(s.contains("CURRENT_SOURCE"));
    assert!(s.contains("no labels or commentary") || s.contains("without labels or commentary"));
    assert_eq!(user_prompt("Hi", None), "[CURRENT_SOURCE]\nHi");
    assert_eq!(
      user_prompt("Hi", Some(" Previous line ")),
      "[PREVIOUS_SOURCE]\nPrevious line\n\n[CURRENT_SOURCE]\nHi"
    );
    let p = format_prompt("Hi", Some("en"), "ru", None, &[("cat".into(), "кот".into())]);
    let (sys, user) = p.split_once(PROMPT_SPLIT).unwrap();
    assert!(sys.contains("Terminology: cat=кот."));
    assert_eq!(user, "[CURRENT_SOURCE]\nHi");
  }
}
