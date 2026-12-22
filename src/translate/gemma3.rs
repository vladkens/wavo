// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Gemma 3 decoder (`TranslateGemma-4B`): pre- and post-norm transformer blocks with GeGLU
//! feed-forward, Q/K head RMS norm, NeoX RoPE over the full head, and alternating local
//! (sliding-window) and global attention layers, every sixth layer global.

#![allow(dead_code)]

use std::collections::HashMap;

use half::f16;

use crate::cpu::gemm::{Linear as CpuLinear, Out, gemm as cpu_gemm, gemv as cpu_gemv, gemv_argmax};
use crate::cpu::ops::{head_norm_order, rms_norm as cpu_rms_norm, softmax_row};
use crate::cpu::{f16_to_f32, f32_to_f16, par_range};
use crate::error::{Result, bail};
use crate::gguf::Gguf;
use crate::gpu::{Buffer, Channels, Epilogue, Gpu, Groups, Linear as GpuLinear, Pass, attend_len};
use crate::transformer::{parallel, rope_table};

/// Layers per sliding-window pattern: `layer % 6 == 5` is global, the rest local.
const SWA_PATTERN: usize = 6;
/// Floats of attention scratch at most, unless a single step needs more.
const PART: usize = 1 << 24;
/// Default RoPE base of the local (sliding-window) layers, as `llama.cpp` uses when the GGUF
/// carries no `gemma3.rope.freq_base_swa`.
const ROPE_THETA_LOCAL: f32 = 10_000.0;

/// The geometry and token ids of a Gemma 3 translation model.
#[derive(Clone, Debug)]
pub(crate) struct Config {
  pub layers: usize,
  pub d: usize,
  pub d_ff: usize,
  pub heads: usize,
  pub kv_heads: usize,
  pub hd: usize,
  pub rope_theta: f32,
  pub rope_theta_local: f32,
  pub rms_eps: f32,
  pub max_pos: usize,
  pub vocab_size: usize,
  pub sliding_window: usize,
  pub bos: u32,
  pub eos: u32,
  pub start_of_turn: u32,
  pub end_of_turn: u32,
}

impl Config {
  /// Reads and validates a `gemma3` GGUF's metadata.
  pub fn load(g: &Gguf) -> Result<Self> {
    g.check("general.architecture", &["gemma3"])?;
    g.check("tokenizer.ggml.model", &["llama"])?;
    let u = |k: &str| Ok::<usize, crate::Error>(g.get::<u32>(&format!("gemma3.{k}"))? as usize);
    let layers = u("block_count")?;
    let d = u("embedding_length")?;
    let d_ff = u("feed_forward_length")?;
    let heads = u("attention.head_count")?;
    let kv_heads = u("attention.head_count_kv")?;
    let hd = u("attention.key_length")?;
    let value_dim = u("attention.value_length")?;
    let max_pos = u("context_length")?;
    let sliding_window = g.get::<u32>("gemma3.attention.sliding_window").unwrap_or(0) as usize;
    let rms_eps = g.get::<f32>("gemma3.attention.layer_norm_rms_epsilon")?;
    let rope_theta = g.get::<f32>("gemma3.rope.freq_base")?;
    let rope_theta_local = g.get::<f32>("gemma3.rope.freq_base_swa").unwrap_or(ROPE_THETA_LOCAL);

    let tokens = g.array::<&str>("tokenizer.ggml.tokens")?;
    let vocab_size = tokens.len();
    let find = |piece: &str| {
      tokens
        .iter()
        .position(|t| *t == piece)
        .map(|id| id as u32)
        .ok_or_else(|| crate::Error::Model(format!("gemma3 vocabulary lacks {piece:?}")))
    };
    let bos = g.get::<u32>("tokenizer.ggml.bos_token_id").unwrap_or(2);
    let eos = g.get::<u32>("tokenizer.ggml.eos_token_id")?;
    let start_of_turn = find("<start_of_turn>")?;
    let end_of_turn = find("<end_of_turn>")?;

    let cfg = Self {
      layers,
      d,
      d_ff,
      heads,
      kv_heads,
      hd,
      rope_theta,
      rope_theta_local,
      rms_eps,
      max_pos,
      vocab_size,
      sliding_window,
      bos,
      eos,
      start_of_turn,
      end_of_turn,
    };
    cfg.validate(value_dim)?;
    Ok(cfg)
  }

  /// Checks the geometry the kernels assume.
  pub fn validate(&self, value_dim: usize) -> Result<()> {
    if self.layers == 0 {
      bail!("invalid gemma3 layer count (0)");
    }
    if self.d == 0 || !self.d.is_multiple_of(32) || self.d_ff == 0 || !self.d_ff.is_multiple_of(32)
    {
      bail!("gemma3 hidden ({}) and ffn ({}) must be positive multiples of 32", self.d, self.d_ff);
    }
    if self.hd != value_dim {
      bail!("gemma3 key_length ({}) != value_length ({value_dim})", self.hd);
    }
    if self.heads == 0 || self.kv_heads == 0 || !self.heads.is_multiple_of(self.kv_heads) {
      bail!("invalid gemma3 attention heads: {}Q, {}KV", self.heads, self.kv_heads);
    }
    if self.hd == 0 || self.hd > 256 || !self.hd.is_multiple_of(2) {
      bail!("unsupported gemma3 head_dim: {}", self.hd);
    }
    if !self.rms_eps.is_finite()
      || self.rms_eps <= 0.0
      || !self.rope_theta.is_finite()
      || self.rope_theta <= 0.0
      || !self.rope_theta_local.is_finite()
      || self.rope_theta_local <= 0.0
    {
      bail!(
        "invalid gemma3 rms_eps ({}) or rope bases ({}, {})",
        self.rms_eps,
        self.rope_theta,
        self.rope_theta_local
      );
    }
    if self.bos as usize >= self.vocab_size
      || self.eos as usize >= self.vocab_size
      || self.start_of_turn as usize >= self.vocab_size
      || self.end_of_turn as usize >= self.vocab_size
    {
      bail!("gemma3 token id out of vocab range ({})", self.vocab_size);
    }
    Ok(())
  }

  /// Whether `layer` attends globally (every sixth layer) rather than in its sliding window.
  pub fn is_global(&self, layer: usize) -> bool {
    (layer + 1).is_multiple_of(SWA_PATTERN)
  }

  /// The window of `layer`: 0 for global layers, which attend over every key.
  pub fn window(&self, layer: usize) -> usize {
    if self.is_global(layer) { 0 } else { self.sliding_window }
  }

  pub fn q_dim(&self) -> usize {
    self.heads * self.hd
  }

  pub fn kv_dim(&self) -> usize {
    self.kv_heads * self.hd
  }

  pub fn pairs(&self) -> usize {
    self.hd / 2
  }

  pub fn group(&self) -> usize {
    self.heads / self.kv_heads
  }

  pub fn is_stop(&self, id: u32) -> bool {
    id == self.eos || id == self.end_of_turn
  }
}

/// GELU, tanh approximation (`gelu_pytorch_tanh`), as Gemma 3's activation.
pub(crate) fn gelu_tanh(x: f32) -> f32 {
  let k = (2.0 / std::f32::consts::PI).sqrt();
  0.5 * x * (1.0 + (k * (x + 0.044_715 * x * x * x)).tanh())
}

/// GeGLU: `gelu(gate) · up`.
pub(crate) fn geglu(up: f32, gate: f32) -> f32 {
  up * gelu_tanh(gate)
}

// ============================================================================
// Tokenizer (SentencePiece unigram with byte fallback)
// ============================================================================

/// One Viterbi step: the score up to a boundary, the piece's id, where it started, and whether
/// it is the byte-fallback span.
#[derive(Clone, Copy)]
struct Best {
  score: f32,
  id: u32,
  from: usize,
  unknown: bool,
}

/// A `tokenizer.ggml.model == "llama"` vocabulary: unigram Viterbi over normalized text, with
/// byte tokens for characters no piece covers.
pub(crate) struct Tokenizer {
  tokens: Vec<String>,
  types: Vec<i32>,
  scores: Vec<f32>,
  /// Spellable pieces (normal and user-defined) and their ids.
  ids: HashMap<Box<str>, u32>,
  /// The id of each byte's `<0xHH>` token.
  bytes: [u32; 256],
  /// The longest spellable piece, in characters.
  longest: usize,
  /// The score of the unknown fallback: below every real piece.
  unk_score: f32,
}

impl Tokenizer {
  pub fn load(g: &Gguf) -> Result<Self> {
    let tokens = g.array::<&str>("tokenizer.ggml.tokens")?;
    let scores = g.array::<f32>("tokenizer.ggml.scores")?;
    let types = g.array::<i32>("tokenizer.ggml.token_type")?;
    Self::from_parts(&tokens, scores, types)
  }

  fn from_parts(tokens: &[&str], scores: Vec<f32>, types: Vec<i32>) -> Result<Self> {
    if scores.len() != tokens.len() || types.len() != tokens.len() {
      bail!(
        "gemma3 tokenizer has {} tokens, {} scores and {} types",
        tokens.len(),
        scores.len(),
        types.len()
      );
    }
    let tokens: Vec<String> = tokens.iter().map(|s| (*s).to_owned()).collect();
    let mut ids: HashMap<Box<str>, u32> = HashMap::new();
    let mut bytes = [u32::MAX; 256];
    let mut longest = 0;
    for (id, (piece, &ty)) in tokens.iter().zip(&types).enumerate() {
      match ty {
        1 | 4 => {
          longest = longest.max(piece.chars().count());
          ids.entry(piece.as_str().into()).or_insert(id as u32);
        }
        6 => {
          if let Some(byte) = piece
            .strip_prefix("<0x")
            .and_then(|h| h.strip_suffix('>'))
            .and_then(|h| u8::from_str_radix(h, 16).ok())
          {
            bytes[byte as usize] = id as u32;
          }
        }
        _ => {}
      }
    }
    if bytes.contains(&u32::MAX) {
      bail!("gemma3 tokenizer lacks a complete byte fallback set");
    }
    let min = scores.iter().copied().fold(f32::INFINITY, f32::min);
    Ok(Self { tokens, types, scores, ids, bytes, longest, unk_score: min - 10.0 })
  }

  /// The id of the piece spelled `s`, if the vocabulary has it.
  pub fn id_of(&self, s: &str) -> Option<u32> {
    self.ids.get(s).copied()
  }

  /// Encodes `text`: spaces escaped as `▁` (Gemma's `add_space_prefix` is false, so no dummy
  /// prefix), then the best-scoring unigram segmentation, unknown characters emitted as their
  /// UTF-8 byte tokens.
  pub fn encode(&self, text: &str) -> Vec<u32> {
    let text = text.replace(' ', "\u{2581}");
    if text.is_empty() {
      return Vec::new();
    }
    let bounds: Vec<usize> = text.char_indices().map(|(i, _)| i).chain([text.len()]).collect();
    let n = bounds.len() - 1;
    let mut best: Vec<Option<Best>> = vec![None; n + 1];
    best[0] = Some(Best { score: 0.0, id: 0, from: 0, unknown: false });
    for i in 0..n {
      let Some(cur) = best[i] else { continue };
      for j in i + 1..=n.min(i + self.longest) {
        let Some(&id) = self.ids.get(&text[bounds[i]..bounds[j]]) else { continue };
        let score = cur.score + self.scores[id as usize];
        if best[j].is_none_or(|b| score > b.score) {
          best[j] = Some(Best { score, id, from: i, unknown: false });
        }
      }
      let score = cur.score + self.unk_score;
      if best[i + 1].is_none_or(|b| score > b.score) {
        best[i + 1] = Some(Best { score, id: 0, from: i, unknown: true });
      }
    }

    let mut out = Vec::new();
    let mut j = n;
    while j > 0 {
      let Some(b) = best[j] else { return out };
      if b.unknown {
        // Pushed backwards, since the whole list is reversed below.
        for &byte in text.as_bytes()[bounds[b.from]..bounds[j]].iter().rev() {
          out.push(self.bytes[byte as usize]);
        }
      } else {
        out.push(b.id);
      }
      j = b.from;
    }
    out.reverse();
    out
  }

  /// The text of `ids`: normal and user-defined pieces (`▁` as a space), byte tokens as their
  /// byte; control, unused and unknown tokens print nothing.
  pub fn decode(&self, ids: &[u32]) -> String {
    let mut bytes = Vec::new();
    for &id in ids {
      let i = id as usize;
      let ty = self.types.get(i).copied().unwrap_or(-1);
      match (ty, self.tokens.get(i)) {
        (1 | 4, Some(piece)) => {
          for c in piece.chars() {
            if c == '\u{2581}' {
              bytes.push(b' ');
            } else {
              let mut buf = [0u8; 4];
              bytes.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
            }
          }
        }
        (6, Some(piece)) => {
          if let Some(b) = piece
            .strip_prefix("<0x")
            .and_then(|h| h.strip_suffix('>'))
            .and_then(|h| u8::from_str_radix(h, 16).ok())
          {
            bytes.push(b);
          }
        }
        _ => {}
      }
    }
    String::from_utf8_lossy(&bytes).into_owned()
  }

  /// The ids of the Gemma turn template: `bos start "user\n" prompt end "\n" start "model\n"`.
  pub fn encode_chat(&self, prompt: &str, bos: u32, start: u32, end: u32) -> Vec<u32> {
    let mut ids = vec![bos, start];
    ids.extend(self.encode("user\n"));
    ids.extend(self.encode(prompt));
    ids.push(end);
    ids.extend(self.encode("\n"));
    ids.push(start);
    ids.extend(self.encode("model\n"));
    ids
  }
}

/// `llama.cpp`'s SPM path escapes spaces as `▁` and leaves the rest of the text alone: Gemma's
/// GGUF carries no normalizer and sets `add_space_prefix` false, so there is no dummy prefix and
/// no `nmt_nfkc` folding (its `\n` runs are user-defined tokens matched literally).
fn normalize(text: &str) -> String {
  text.replace(' ', "\u{2581}")
}

// ============================================================================
// CPU Model
// ============================================================================

struct CpuLayer {
  norm_attn: Vec<f32>,
  q: CpuLinear,
  q_norm: Vec<f32>,
  k: CpuLinear,
  k_norm: Vec<f32>,
  v: CpuLinear,
  out: CpuLinear,
  post_attn: Vec<f32>,
  norm_ffn: Vec<f32>,
  up: CpuLinear,
  gate: CpuLinear,
  down: CpuLinear,
  post_ffw: Vec<f32>,
}

pub(crate) struct CpuModel {
  pub cfg: Config,
  layers: Vec<CpuLayer>,
  norm: Vec<f32>,
  embed: CpuLinear,
  /// The local-layer RoPE table, `[max_pos][hd]`, from the local base.
  rope_local: Vec<f32>,
}

/// Per-layer F16 K/V caches `[kv_heads][cols * hd]`.
type KvPair = (Vec<Vec<f16>>, Vec<Vec<f16>>);

struct CpuState {
  kv: Vec<KvPair>,
  cols: usize,
}

impl CpuModel {
  pub fn load(g: &Gguf, cfg: Config) -> Result<Self> {
    let (d, f) = (cfg.d, cfg.d_ff);
    let (q_dim, kv_dim, hd) = (cfg.q_dim(), cfg.kv_dim(), cfg.hd);
    let layer = |i: usize| {
      let w = |n: &str, dims: &[usize]| g.tensor(&format!("blk.{i}.{n}"), dims);
      let norm_attn = w("attn_norm.weight", &[d])?.to_f32()?;
      let q = CpuLinear::new(&[w("attn_q.weight", &[d, q_dim])?], Vec::new())?;
      let q_norm = w("attn_q_norm.weight", &[hd])?.to_f32()?;
      let k = CpuLinear::new(&[w("attn_k.weight", &[d, kv_dim])?], Vec::new())?;
      let k_norm = w("attn_k_norm.weight", &[hd])?.to_f32()?;
      let v = CpuLinear::new(&[w("attn_v.weight", &[d, kv_dim])?], Vec::new())?;
      let out = CpuLinear::new(&[w("attn_output.weight", &[q_dim, d])?], Vec::new())?;
      let post_attn = w("post_attention_norm.weight", &[d])?.to_f32()?;
      let norm_ffn = w("ffn_norm.weight", &[d])?.to_f32()?;
      let up = CpuLinear::new(&[w("ffn_up.weight", &[d, f])?], Vec::new())?;
      let gate = CpuLinear::new(&[w("ffn_gate.weight", &[d, f])?], Vec::new())?;
      let down = CpuLinear::new(&[w("ffn_down.weight", &[f, d])?], Vec::new())?;
      let post_ffw = w("post_ffw_norm.weight", &[d])?.to_f32()?;
      Ok(CpuLayer {
        norm_attn,
        q,
        q_norm,
        k,
        k_norm,
        v,
        out,
        post_attn,
        norm_ffn,
        up,
        gate,
        down,
        post_ffw,
      })
    };
    let layers = parallel(cfg.layers, layer)?;
    let embed = CpuLinear::new(&[g.tensor("token_embd.weight", &[d, cfg.vocab_size])?], vec![])?;
    let norm = g.tensor("output_norm.weight", &[d])?.to_f32()?;
    let rope_local = rope_table(cfg.rope_theta_local, hd, cfg.max_pos.min(super::MAX_CTX));
    Ok(Self { cfg, layers, norm, embed, rope_local })
  }

  fn new_state(&self, cols: usize) -> CpuState {
    let c = &self.cfg;
    let kv = (0..c.layers)
      .map(|_| {
        let k = (0..c.kv_heads).map(|_| vec![f16::ZERO; cols * c.hd]).collect();
        let v = (0..c.kv_heads).map(|_| vec![f16::ZERO; cols * c.hd]).collect();
        (k, v)
      })
      .collect();
    CpuState { kv, cols }
  }

  #[allow(clippy::too_many_arguments)]
  fn forward_rows(
    &self,
    state: &mut CpuState,
    ids: &[u32],
    pos: usize,
    rope: &[f32],
    need_argmax: bool,
  ) -> u32 {
    let c = &self.cfg;
    let rows = ids.len();
    let (d, f, hd) = (c.d, c.d_ff, c.hd);
    let (q_dim, kv_dim) = (c.q_dim(), c.kv_dim());
    let scale_d = (d as f32).sqrt();
    assert!(pos + rows <= state.cols);

    let mut x = vec![0.0f32; rows * d];
    for (&id, dst) in ids.iter().zip(x.chunks_exact_mut(d)) {
      self.embed.row_into(id as usize, dst);
      dst.iter_mut().for_each(|v| *v *= scale_d);
    }
    let mut y = vec![0.0f32; rows * d];
    let mut t = vec![0.0f32; rows * d];
    let mut q = vec![0.0f32; rows * q_dim];
    let mut k = vec![0.0f32; rows * kv_dim];
    let mut v = vec![0.0f32; rows * kv_dim];
    let mut att = vec![0.0f32; rows * q_dim];
    let mut up = vec![0.0f32; rows * f];
    let mut gate = vec![0.0f32; rows * f];

    let mm = |a: &[f32], l: &CpuLinear, out: &mut [f32], e: Epilogue| match rows {
      1 => cpu_gemv(a, l, out, e),
      _ => cpu_gemm(a, l, out, rows, e),
    };

    for (li, layer) in self.layers.iter().enumerate() {
      let rope_t = if c.is_global(li) { rope } else { &self.rope_local };
      let window = c.window(li);

      cpu_rms_norm(&x, &layer.norm_attn, &mut y, c.rms_eps);
      mm(&y, &layer.q, &mut q, Epilogue::Bias);
      mm(&y, &layer.k, &mut k, Epilogue::Bias);
      mm(&y, &layer.v, &mut v, Epilogue::Bias);
      head_norm_order(
        &mut q,
        [q_dim, 0, c.heads],
        &layer.q_norm,
        c.rms_eps,
        Some(&rope_t[pos * hd..]),
        false,
      );
      head_norm_order(
        &mut k,
        [kv_dim, 0, c.kv_heads],
        &layer.k_norm,
        c.rms_eps,
        Some(&rope_t[pos * hd..]),
        false,
      );

      let (k_cache, v_cache) = &mut state.kv[li];
      for r in 0..rows {
        let at = (pos + r) * hd;
        for kh in 0..c.kv_heads {
          let src = r * kv_dim + kh * hd;
          f32_to_f16(&k[src..][..hd], &mut k_cache[kh][at..][..hd]);
          f32_to_f16(&v[src..][..hd], &mut v_cache[kh][at..][..hd]);
        }
      }

      let group = c.group();
      let att_scale = 1.0 / (hd as f32).sqrt();
      let att_ptr = Out(att.as_mut_ptr());
      let q_ref = &q;
      par_range(
        rows * c.heads,
        || (vec![0.0f32; pos + rows], vec![0.0f32; hd]),
        |(scores, tmp), job| {
          let r = job / c.heads;
          let h = job % c.heads;
          let kh = h / group;
          let keys = pos + r + 1;
          let start = if window == 0 { 0 } else { keys.saturating_sub(window) };
          let q_h = &q_ref[r * q_dim + h * hd..][..hd];
          let k_buf = &k_cache[kh][..keys * hd];
          let v_buf = &v_cache[kh][..keys * hd];
          for t in start..keys {
            f16_to_f32(&k_buf[t * hd..][..hd], tmp);
            let mut dot = 0.0f32;
            for (q, k) in q_h.iter().zip(tmp.iter()) {
              dot += q * k;
            }
            scores[t - start] = dot;
          }
          softmax_row(&mut scores[..keys - start], att_scale);
          // SAFETY: each `(r, h)` owns the disjoint `[r * q_dim + h * hd .. + hd]` slice.
          let o = unsafe { att_ptr.slice_mut(r * q_dim + h * hd, hd) };
          o.fill(0.0);
          for (i, t) in (start..keys).enumerate() {
            let s = scores[i];
            f16_to_f32(&v_buf[t * hd..][..hd], tmp);
            for (o, v) in o.iter_mut().zip(tmp.iter()) {
              *o += s * v;
            }
          }
        },
      );

      mm(&att, &layer.out, &mut t, Epilogue::Bias);
      cpu_rms_norm(&t, &layer.post_attn, &mut y, c.rms_eps);
      x.iter_mut().zip(&y).for_each(|(a, b)| *a += b);

      cpu_rms_norm(&x, &layer.norm_ffn, &mut y, c.rms_eps);
      mm(&y, &layer.up, &mut up, Epilogue::Bias);
      mm(&y, &layer.gate, &mut gate, Epilogue::Bias);
      for (u, g) in up.iter_mut().zip(&gate) {
        *u = geglu(*u, *g);
      }
      mm(&up, &layer.down, &mut t, Epilogue::Bias);
      cpu_rms_norm(&t, &layer.post_ffw, &mut y, c.rms_eps);
      x.iter_mut().zip(&y).for_each(|(a, b)| *a += b);
    }

    if !need_argmax {
      return 0;
    }
    let last = &x[(rows - 1) * d..];
    cpu_rms_norm(last, &self.norm, &mut y[..d], c.rms_eps);
    gemv_argmax(&y[..d], &self.embed)
  }

  /// Greedy decode from `prompt`, stopping at `<eos>` or `<end_of_turn>`.
  pub fn generate(&self, prompt: &[u32], max_new: usize, rope: &[f32]) -> Vec<u32> {
    let mut state = self.new_state(prompt.len() + max_new + 1);
    let mut out = Vec::new();
    let prefill = prompt.len();
    let mut next = self.forward_rows(&mut state, prompt, 0, rope, true);
    for step in 0..max_new {
      if self.cfg.is_stop(next) {
        break;
      }
      out.push(next);
      if step + 1 == max_new {
        break;
      }
      next = self.forward_rows(&mut state, &[next], prefill + step, rope, true);
    }
    out
  }
}

// ============================================================================
// GPU Model
// ============================================================================

struct GpuLayer {
  norm_attn: Channels,
  q: GpuLinear,
  q_norm: Buffer,
  k: GpuLinear,
  k_norm: Buffer,
  v: GpuLinear,
  out: GpuLinear,
  post_attn: Channels,
  norm_ffn: Channels,
  up: GpuLinear,
  gate: GpuLinear,
  down: GpuLinear,
  post_ffw: Channels,
}

pub(crate) struct GpuModel {
  pub cfg: Config,
  layers: Vec<GpuLayer>,
  norm: Channels,
  embed: GpuLinear,
  /// `sqrt(hidden)`: Gemma scales the input embedding by it.
  scale_d: f32,
  /// The local-layer RoPE table, `[max_pos][hd]`, from the local base.
  rope_local: Vec<f32>,
}

pub(crate) struct GpuBuffers {
  pub cols: usize,
  pub rows: usize,
  /// Decode lanes whose K/V caches `kv` holds (1 for single-cue runs).
  pub lanes: usize,
  pub x: Buffer,
  y: Buffer,
  t: Buffer,
  q: Buffer,
  k: Buffer,
  v: Buffer,
  att: Buffer,
  up: Buffer,
  gate: Buffer,
  act: Buffer,
  part: Buffer,
  part_len: usize,
  pub logits: Buffer,
  zeros: Buffer,
  rope_global: Buffer,
  rope_local: Buffer,
  /// Per-lane F16 K/V cache, `[lane][layer]`, K then V by position.
  kv: Vec<Vec<Buffer>>,
  /// One K and one V row, for packing one lane of a batched step.
  k_row: Buffer,
  v_row: Buffer,
}

impl GpuModel {
  pub fn load(gpu: &Gpu, g: &Gguf, cfg: Config) -> Result<Self> {
    let (d, f, hd) = (cfg.d, cfg.d_ff, cfg.hd);
    let (q_dim, kv_dim) = (cfg.q_dim(), cfg.kv_dim());
    let channels = |name: &str| gpu.channels(&g.tensor(name, &[d])?.to_f32()?, &vec![0.0; d]);
    let layer = |i: usize| {
      let w = |n: &str, dims: &[usize]| g.tensor(&format!("blk.{i}.{n}"), dims);
      let norm_attn = channels(&format!("blk.{i}.attn_norm.weight"))?;
      let q = gpu.linear(&[w("attn_q.weight", &[d, q_dim])?], &[])?;
      let q_norm = gpu.upload(&w("attn_q_norm.weight", &[hd])?.to_f32()?)?;
      let k = gpu.linear(&[w("attn_k.weight", &[d, kv_dim])?], &[])?;
      let k_norm = gpu.upload(&w("attn_k_norm.weight", &[hd])?.to_f32()?)?;
      let v = gpu.linear(&[w("attn_v.weight", &[d, kv_dim])?], &[])?;
      let out = gpu.linear(&[w("attn_output.weight", &[q_dim, d])?], &[])?;
      let post_attn = channels(&format!("blk.{i}.post_attention_norm.weight"))?;
      let norm_ffn = channels(&format!("blk.{i}.ffn_norm.weight"))?;
      let up = gpu.linear(&[w("ffn_up.weight", &[d, f])?], &[])?;
      let gate = gpu.linear(&[w("ffn_gate.weight", &[d, f])?], &[])?;
      let down = gpu.linear(&[w("ffn_down.weight", &[f, d])?], &[])?;
      let post_ffw = channels(&format!("blk.{i}.post_ffw_norm.weight"))?;
      Ok(GpuLayer {
        norm_attn,
        q,
        q_norm,
        k,
        k_norm,
        v,
        out,
        post_attn,
        norm_ffn,
        up,
        gate,
        down,
        post_ffw,
      })
    };
    let (layers, embed) = std::thread::scope(|s| {
      let layers = s.spawn(|| parallel(cfg.layers, layer));
      let embed = gpu.linear(&[g.tensor("token_embd.weight", &[d, cfg.vocab_size])?], &[]);
      Ok::<_, crate::Error>((layers.join().unwrap()?, embed?))
    })?;
    let norm = channels("output_norm.weight")?;
    let rope_local = rope_table(cfg.rope_theta_local, hd, cfg.max_pos.min(super::MAX_CTX));
    Ok(Self { cfg, layers, norm, embed, scale_d: (d as f32).sqrt(), rope_local })
  }

  pub fn buffers(&self, gpu: &Gpu, rows: usize, cols: usize, table: &[f32]) -> GpuBuffers {
    self.buffers_n(gpu, 1, rows, cols, table)
  }

  /// Buffers for `lanes` concurrent decode lanes, each with its own K/V cache.
  pub fn batch_buffers(
    &self,
    gpu: &Gpu,
    lanes: usize,
    rows: usize,
    cols: usize,
    table: &[f32],
  ) -> GpuBuffers {
    self.buffers_n(gpu, lanes.max(1), rows, cols, table)
  }

  fn buffers_n(
    &self,
    gpu: &Gpu,
    lanes: usize,
    rows: usize,
    cols: usize,
    table: &[f32],
  ) -> GpuBuffers {
    let c = &self.cfg;
    let r = rows.next_multiple_of(64);
    let (d, f, hd) = (c.d, c.d_ff, c.hd);
    let (q_dim, kv_dim) = (c.q_dim(), c.kv_dim());
    let part_len = attend_len(cols, c.heads, hd);
    let part_len = (rows * part_len).min(PART).max(part_len);
    let rope_global = gpu.buffer(cols * hd);
    gpu.write(&rope_global, &table[..cols * hd]);
    let rope_local = gpu.buffer(cols * hd);
    gpu.write(&rope_local, &self.rope_local[..cols * hd]);
    let cache = || gpu.buffer(2 * cols * c.kv_heads * c.pairs());
    let kv: Vec<Vec<Buffer>> =
      (0..lanes).map(|_| (0..c.layers).map(|_| cache()).collect()).collect();
    GpuBuffers {
      cols,
      rows,
      lanes,
      x: gpu.buffer(r * d),
      y: gpu.buffer(r * d),
      t: gpu.buffer(r * d),
      q: gpu.buffer(r * q_dim),
      k: gpu.buffer(r * kv_dim),
      v: gpu.buffer(r * kv_dim),
      att: gpu.buffer(r * q_dim),
      up: gpu.buffer(r * f),
      gate: gpu.buffer(r * f),
      act: gpu.buffer(r * f),
      part: gpu.buffer(part_len),
      part_len,
      logits: gpu.buffer(lanes * self.embed.width()),
      zeros: gpu.buffer(d),
      rope_global,
      rope_local,
      kv,
      k_row: gpu.buffer(kv_dim),
      v_row: gpu.buffer(kv_dim),
    }
  }

  pub fn record_embed(
    &self,
    p: &mut Pass,
    b: &GpuBuffers,
    (ids, i): (&Buffer, usize),
    n: usize,
    row: usize,
  ) {
    p.embed_rows(&self.embed, &b.zeros, (&b.x, row), (ids, i), n, 0);
    p.g3_scale(&b.x, row * self.cfg.d, n * self.cfg.d, self.scale_d);
  }

  pub fn record_rows(&self, p: &mut Pass, b: &GpuBuffers, rows: usize, pos: usize) {
    self.record_rows_kv(p, b, &b.kv[0], rows, pos);
  }

  /// [`record_rows`](Self::record_rows) into the given per-layer K/V cache, one lane's.
  fn record_rows_kv(&self, p: &mut Pass, b: &GpuBuffers, kv: &[Buffer], rows: usize, pos: usize) {
    let c = &self.cfg;
    let (d, f, hd) = (c.d, c.d_ff, c.hd);
    let (q_dim, kv_dim) = (c.q_dim(), c.kv_dim());
    let group = c.group();
    let items: Vec<usize> = (0..self.layers.len()).collect();
    p.layers(&items, |p, &li| {
      let l = &self.layers[li];
      let rope = if c.is_global(li) { &b.rope_global } else { &b.rope_local };
      let window = c.window(li);
      p.rms_norm(&b.x, &l.norm_attn, &b.y, None, rows, d, c.rms_eps);
      p.gemm(&b.y, &l.q, &b.q, rows, Epilogue::Bias);
      p.gemm(&b.y, &l.k, &b.k, rows, Epilogue::Bias);
      p.gemm(&b.y, &l.v, &b.v, rows, Epilogue::Bias);
      p.head_norm(
        &b.q,
        (&l.q_norm, 0),
        rows,
        [q_dim, 0, c.heads, hd],
        c.rms_eps,
        Some((rope, pos)),
      );
      p.head_norm(
        &b.k,
        (&l.k_norm, 0),
        rows,
        [kv_dim, 0, c.kv_heads, hd],
        c.rms_eps,
        Some((rope, pos)),
      );
      p.g3_kv_pack(&b.k, &b.v, &kv[li], rows, pos, c.kv_heads, hd, b.cols);
      p.g3_attend(
        &b.q,
        &kv[li],
        (&b.part, b.part_len),
        &b.att,
        [pos + rows, b.cols],
        [rows, q_dim],
        [c.heads, hd, group],
        window,
      );
      p.gemm(&b.att, &l.out, &b.t, rows, Epilogue::Bias);
      p.g3_rms_add(&b.x, &b.t, &l.post_attn, rows, d, 0, c.rms_eps);
      p.rms_norm(&b.x, &l.norm_ffn, &b.y, None, rows, d, c.rms_eps);
      p.gemm(&b.y, &l.up, &b.up, rows, Epilogue::Bias);
      p.gemm(&b.y, &l.gate, &b.gate, rows, Epilogue::Bias);
      p.g3_geglu(&b.up, &b.gate, &b.act, rows, f);
      p.gemm(&b.act, &l.down, &b.t, rows, Epilogue::Bias);
      p.g3_rms_add(&b.x, &b.t, &l.post_ffw, rows, d, 0, c.rms_eps);
      &b.x
    });
  }

  pub fn record_step(&self, p: &mut Pass, b: &GpuBuffers, token: (&Buffer, usize), pos: usize) {
    self.record_step_kv(p, b, &b.kv[0], token, pos);
  }

  /// [`record_step`](Self::record_step) into the given per-layer K/V cache, one lane's.
  fn record_step_kv(
    &self,
    p: &mut Pass,
    b: &GpuBuffers,
    kv: &[Buffer],
    token: (&Buffer, usize),
    pos: usize,
  ) {
    let c = &self.cfg;
    let (d, f, hd) = (c.d, c.d_ff, c.hd);
    let (q_dim, kv_dim) = (c.q_dim(), c.kv_dim());
    let group = c.group();
    p.embed(&self.embed, &b.zeros, &b.x, token, 0);
    p.g3_scale(&b.x, 0, d, self.scale_d);
    for (li, l) in self.layers.iter().enumerate() {
      let rope = if c.is_global(li) { &b.rope_global } else { &b.rope_local };
      let window = c.window(li);
      p.rms_norm(&b.x, &l.norm_attn, &b.y, None, 1, d, c.rms_eps);
      p.gemv(&b.y, &l.q, &b.q, Epilogue::Bias, 0);
      p.gemv(&b.y, &l.k, &b.k, Epilogue::Bias, 0);
      p.gemv(&b.y, &l.v, &b.v, Epilogue::Bias, 0);
      p.head_norm(&b.q, (&l.q_norm, 0), 1, [q_dim, 0, c.heads, hd], c.rms_eps, Some((rope, pos)));
      p.head_norm(
        &b.k,
        (&l.k_norm, 0),
        1,
        [kv_dim, 0, c.kv_heads, hd],
        c.rms_eps,
        Some((rope, pos)),
      );
      p.g3_kv_pack(&b.k, &b.v, &kv[li], 1, pos, c.kv_heads, hd, b.cols);
      p.g3_attend(
        &b.q,
        &kv[li],
        (&b.part, b.part_len),
        &b.att,
        [pos + 1, b.cols],
        [1, q_dim],
        [c.heads, hd, group],
        window,
      );
      p.gemv(&b.att, &l.out, &b.t, Epilogue::Bias, 0);
      p.g3_rms_add(&b.x, &b.t, &l.post_attn, 1, d, 0, c.rms_eps);
      p.rms_norm(&b.x, &l.norm_ffn, &b.y, None, 1, d, c.rms_eps);
      p.gemv(&b.y, &l.up, &b.up, Epilogue::Bias, 0);
      p.gemv(&b.y, &l.gate, &b.gate, Epilogue::Bias, 0);
      p.g3_geglu(&b.up, &b.gate, &b.act, 1, f);
      p.gemv(&b.act, &l.down, &b.t, Epilogue::Bias, 0);
      p.g3_rms_add(&b.x, &b.t, &l.post_ffw, 1, d, 0, c.rms_eps);
    }
    p.rms_norm(&b.x, &self.norm, &b.y, None, 1, d, c.rms_eps);
    p.gemv(&b.y, &self.embed, &b.logits, Epilogue::Bias, 0);
  }

  /// Records one batched decode step for `lanes` rows: lane `r` reads its token from
  /// `tokens.0[tokens.1 + r]`, attends over its own cache `b.kv[r]` at `pos[r]`, and writes its
  /// argmax token to `out.0[out.1 + r]`. Lanes past their stop still run, frozen at their last
  /// position, and their output is ignored by the caller.
  fn record_step_batch(
    &self,
    p: &mut Pass,
    b: &GpuBuffers,
    lanes: usize,
    tokens: (&Buffer, usize),
    pos: &[usize],
    out: (&Buffer, usize),
  ) {
    let c = &self.cfg;
    let (d, f, hd) = (c.d, c.d_ff, c.hd);
    let (q_dim, kv_dim) = (c.q_dim(), c.kv_dim());
    let group = c.group();
    assert!(lanes <= b.lanes && pos.len() >= lanes, "batch lanes fit the buffers");
    p.embed_rows(&self.embed, &b.zeros, (&b.x, 0), tokens, lanes, 0);
    p.g3_scale(&b.x, 0, lanes * d, self.scale_d);
    for (li, l) in self.layers.iter().enumerate() {
      let rope = if c.is_global(li) { &b.rope_global } else { &b.rope_local };
      let window = c.window(li);
      p.rms_norm(&b.x, &l.norm_attn, &b.y, None, lanes, d, c.rms_eps);
      p.gemv_batch(&b.y, &l.q, &b.q, lanes, Epilogue::Bias);
      p.gemv_batch(&b.y, &l.k, &b.k, lanes, Epilogue::Bias);
      p.gemv_batch(&b.y, &l.v, &b.v, lanes, Epilogue::Bias);
      for r in 0..lanes {
        let lane = r * q_dim;
        let k_lane = r * kv_dim;
        p.head_norm(
          &b.q,
          (&l.q_norm, 0),
          1,
          [q_dim, lane, c.heads, hd],
          c.rms_eps,
          Some((rope, pos[r])),
        );
        p.head_norm(
          &b.k,
          (&l.k_norm, 0),
          1,
          [kv_dim, k_lane, c.kv_heads, hd],
          c.rms_eps,
          Some((rope, pos[r])),
        );
        p.copy_rows(&b.k, &b.k_row, &[(r, 0, 1)], kv_dim);
        p.copy_rows(&b.v, &b.v_row, &[(r, 0, 1)], kv_dim);
        p.g3_kv_pack(&b.k_row, &b.v_row, &b.kv[r][li], 1, pos[r], c.kv_heads, hd, b.cols);
        p.g3_attend_lane(
          &b.q,
          &b.kv[r][li],
          &b.part,
          &b.att,
          [pos[r] + 1, b.cols],
          [r, q_dim],
          [c.heads, hd, group],
          window,
        );
      }
      p.gemv_batch(&b.att, &l.out, &b.t, lanes, Epilogue::Bias);
      p.g3_rms_add(&b.x, &b.t, &l.post_attn, lanes, d, 0, c.rms_eps);
      p.rms_norm(&b.x, &l.norm_ffn, &b.y, None, lanes, d, c.rms_eps);
      p.gemv_batch(&b.y, &l.up, &b.up, lanes, Epilogue::Bias);
      p.gemv_batch(&b.y, &l.gate, &b.gate, lanes, Epilogue::Bias);
      p.g3_geglu(&b.up, &b.gate, &b.act, lanes, f);
      p.gemv_batch(&b.act, &l.down, &b.t, lanes, Epilogue::Bias);
      p.g3_rms_add(&b.x, &b.t, &l.post_ffw, lanes, d, 0, c.rms_eps);
    }
    p.rms_norm(&b.x, &self.norm, &b.y, None, lanes, d, c.rms_eps);
    p.gemv_batch(&b.y, &self.embed, &b.logits, lanes, Epilogue::Bias);
    let (vocab, stride) = (c.vocab_size, self.embed.width());
    for r in 0..lanes {
      p.argmax_at(&b.logits, r * stride, (out.0, out.1 + r), vocab);
    }
  }

  /// Greedy decode of independent prompts in up to `max_lanes` parallel lanes, each with its own
  /// F16 K/V cache, returning tokens in caller order.
  ///
  /// Prompts are scheduled longest first in groups of at most `max_lanes`; a group prefills each
  /// lane, then decodes all its lanes in lockstep so every weight matrix is read once per step.
  /// A lane stops at `is_stop`, its cap or its context, while the group's other lanes continue.
  /// `table` is the global-layer RoPE table (`[max_pos][hd]`), as for single-cue runs.
  pub fn generate_batch_stream(
    &self,
    gpu: &Gpu,
    prompts: &[&[u32]],
    max_new_per_prompt: &[usize],
    max_lanes: usize,
    is_stop: impl Fn(u32) -> bool,
    table: &[f32],
  ) -> Result<Vec<Vec<u32>>> {
    assert_eq!(prompts.len(), max_new_per_prompt.len(), "one cap per prompt");
    let n_prompts = prompts.len();
    let mut out: Vec<Vec<u32>> = vec![Vec::new(); n_prompts];
    let max_ctx = self.cfg.max_pos.min(super::MAX_CTX);
    let limits: Vec<usize> = (0..n_prompts)
      .map(|i| max_new_per_prompt[i].min(max_ctx.saturating_sub(prompts[i].len())))
      .collect();
    let runnable = |i: usize| !prompts[i].is_empty() && limits[i] > 0;

    let order: Vec<usize> = schedule_order(prompts).into_iter().filter(|&i| runnable(i)).collect();
    if order.is_empty() {
      return Ok(out);
    }
    let max_cols = order.iter().map(|&i| prompts[i].len() + limits[i]).max().unwrap().min(max_ctx);
    let max_prefill = order.iter().map(|&i| prompts[i].len() - 1).max().unwrap_or(0);
    let lanes = max_lanes.clamp(1, 8).min(order.len());
    let rows = max_prefill.max(lanes).max(1);
    let b = self.batch_buffers(gpu, lanes, rows, max_cols, table);

    const AHEAD: usize = 4;
    let chain = gpu.buffer((AHEAD + 1) * lanes);
    let read = gpu.readback((AHEAD + 1) * lanes);
    let mut groups = Groups::new();
    let mut tok = vec![0u32; lanes];
    let mut pos = vec![0usize; lanes];
    let mut limit = vec![0usize; lanes];
    let mut owner = vec![None; lanes];

    for group in order.chunks(lanes) {
      let b_len = group.len();
      // Prefill every lane's own cache (all but its last token) in one call.
      let mut pre_ids: Vec<f32> = Vec::new();
      let mut ranges: Vec<(usize, usize, usize)> = Vec::new();
      for (r, &i) in group.iter().enumerate() {
        let ids = prompts[i];
        let last = ids.len() - 1;
        let start = pre_ids.len();
        pre_ids.extend(ids[..last].iter().map(|&id| f32::from_bits(id)));
        ranges.push((r, start, last));
        owner[r] = Some(i);
        tok[r] = ids[last];
        pos[r] = last;
        limit[r] = limits[i];
      }
      let id_buf = gpu.buffer(pre_ids.len().max(1));
      if !pre_ids.is_empty() {
        gpu.write(&id_buf, &pre_ids);
      }
      let _ = gpu.run(&mut groups, &b.x, &read, 1, |pass| {
        for &(r, start, n) in &ranges {
          if n > 0 {
            self.record_embed(pass, &b, (&id_buf, start), n, 0);
            self.record_rows_kv(pass, &b, &b.kv[r], n, 0);
          }
        }
      })?;

      let mut done = vec![false; b_len];
      let mut left = b_len;
      gpu.write(&chain, &(0..b_len).map(|r| f32::from_bits(tok[r])).collect::<Vec<_>>());
      while left > 0 {
        let max_pos = (0..b_len).filter(|&r| !done[r]).map(|r| pos[r]).max().unwrap();
        let steps = AHEAD.min(max_cols - max_pos);
        if steps == 0 {
          break;
        }
        let step_pos: Vec<Vec<usize>> = (0..steps)
          .map(|i| (0..b_len).map(|r| if done[r] { pos[r] } else { pos[r] + i }).collect())
          .collect();
        let data = gpu.run(&mut groups, &chain, &read, (steps + 1) * b_len, |pass| {
          for (i, pos_i) in step_pos.iter().enumerate().take(steps) {
            self.record_step_batch(
              pass,
              &b,
              b_len,
              (&chain, i * b_len),
              pos_i,
              (&chain, (i + 1) * b_len),
            );
          }
        })?;
        for r in 0..b_len {
          if done[r] {
            continue;
          }
          let generated = &mut out[owner[r].unwrap()];
          for i in 0..steps {
            let t = data[(i + 1) * b_len + r].to_bits();
            if !accept_token(generated, t, limit[r], &is_stop) {
              done[r] = true;
              left -= 1;
              break;
            }
            pos[r] += 1;
            tok[r] = t;
          }
        }
        gpu.write(&chain, &(0..b_len).map(|r| f32::from_bits(tok[r])).collect::<Vec<_>>());
      }
    }
    Ok(out)
  }
}

/// Appends `token` to `out` unless it stops the lane (`is_stop`, or `out` already at `cap`);
/// returns whether the lane continues.
fn accept_token(
  out: &mut Vec<u32>,
  token: u32,
  cap: usize,
  is_stop: &impl Fn(u32) -> bool,
) -> bool {
  if is_stop(token) || out.len() >= cap {
    return false;
  }
  out.push(token);
  true
}

/// Indices of `prompts` longest first, ties by index: lanes of one group then run similar lengths.
fn schedule_order(prompts: &[&[u32]]) -> Vec<usize> {
  let mut order: Vec<usize> = (0..prompts.len()).collect();
  order.sort_by(|&a, &b| prompts[b].len().cmp(&prompts[a].len()).then(a.cmp(&b)));
  order
}

#[cfg(test)]
mod tests {
  use super::*;

  fn test_config() -> Config {
    Config {
      layers: 12,
      d: 64,
      d_ff: 128,
      heads: 4,
      kv_heads: 2,
      hd: 16,
      rope_theta: 1_000_000.0,
      rope_theta_local: ROPE_THETA_LOCAL,
      rms_eps: 1e-6,
      max_pos: 2048,
      vocab_size: 32,
      sliding_window: 8,
      bos: 2,
      eos: 1,
      start_of_turn: 4,
      end_of_turn: 5,
    }
  }

  /// The word pieces of the small test vocabulary, before the 256 byte tokens.
  const WORDS: &[&str] = &[
    "<pad>",
    "<eos>",
    "<bos>",
    "<unk>",
    "<start_of_turn>",
    "<end_of_turn>",
    "\u{2581}",
    "user",
    "model",
    "\n",
    "Hello",
    "\u{2581}world",
    "!",
    "H",
    "e",
    "l",
    "o",
    "w",
    "r",
    "d",
  ];

  /// A small llama-style vocabulary: word pieces, a space piece, byte fallback and control
  /// tokens, with scores that prefer whole words.
  fn test_tokenizer() -> Tokenizer {
    let mut tokens: Vec<String> = WORDS.iter().map(|s| (*s).to_owned()).collect();
    tokens.extend((0..256).map(|b| format!("<0x{b:02X}>")));
    let tokens: Vec<&str> = tokens.iter().map(String::as_str).collect();
    let types: Vec<i32> = tokens
      .iter()
      .map(|t| match *t {
        "<pad>" | "<eos>" | "<bos>" | "<unk>" | "<start_of_turn>" | "<end_of_turn>" => 3,
        t if t.starts_with("<0x") => 6,
        _ => 1,
      })
      .collect();
    let scores: Vec<f32> = (0..tokens.len()).map(|i| -(i as f32) * 0.5).collect();
    Tokenizer::from_parts(&tokens, scores, types).unwrap()
  }

  /// The id of the byte token `<0xHH>`.
  fn byte_id(b: u8) -> u32 {
    (WORDS.len() + b as usize) as u32
  }

  #[test]
  fn config_validation_rejects_bad_geometry() {
    let mut cfg = test_config();
    assert!(cfg.validate(cfg.hd).is_ok());
    cfg.heads = 5; // not a multiple of kv_heads
    assert!(cfg.validate(cfg.hd).is_err());
    let cfg = test_config();
    assert!(cfg.validate(cfg.hd + 8).is_err(), "key and value dims must match");
    let mut cfg = test_config();
    cfg.hd = 258;
    assert!(cfg.validate(258).is_err(), "head_dim above 256");
    let cfg = test_config();
    assert!(!cfg.is_global(0));
    assert!(cfg.is_global(5));
    assert!(cfg.is_global(11));
    assert_eq!(cfg.window(0), 8);
    assert_eq!(cfg.window(5), 0);
  }

  #[test]
  fn chat_template_wraps_user_and_model_turns() {
    let t = test_tokenizer();
    let ids = t.encode_chat("Hello world", 2, 4, 5);
    let mut want = vec![2, 4];
    want.extend(t.encode("user\n"));
    want.extend(t.encode("Hello world"));
    want.push(5);
    want.extend(t.encode("\n"));
    want.push(4);
    want.extend(t.encode("model\n"));
    assert_eq!(ids, want);
    // The prefix is the documented Gemma turn layout.
    assert_eq!(&ids[..2], &[2, 4]);
    assert_eq!(ids[ids.len() - 3..], [4, 8, 9], "start_of_turn, model, newline");
  }

  #[test]
  fn unigram_picks_the_best_segmentation() {
    let t = test_tokenizer();
    // Whole words score above their letters, and there is no dummy prefix.
    assert_eq!(t.encode("Hello world"), vec![10, 11]);
    assert_eq!(t.encode(""), Vec::<u32>::new());
    // A word break keeps one space per input space.
    assert_eq!(t.encode("Hello  world"), vec![10, 6, 11]);
    // Unknown characters fall back to their UTF-8 byte tokens.
    assert_eq!(t.encode("?"), vec![byte_id(b'?')]);
    assert_eq!(t.decode(&[10, 11, byte_id(b'?')]), "Hello world?");
    assert_eq!(t.decode(&[4, 7, 9, 5]), "user\n");
  }

  #[test]
  fn geglu_is_gelu_gate_times_up() {
    // PyTorch's `gelu(approximate="tanh")` reference values.
    for (x, want) in [(0.0f32, 0.0f32), (1.0, 0.841_192), (-1.0, -0.158_808), (2.0, 1.954_598)] {
      assert!((gelu_tanh(x) - want).abs() < 1e-5, "x={x}");
    }
    assert!((geglu(2.0, 1.0) - 2.0 * gelu_tanh(1.0)).abs() < 1e-6);
  }

  #[test]
  fn schedules_longest_prompts_first() {
    let p = [vec![1u32], vec![1, 2, 3], vec![1, 2], vec![1, 2, 3]];
    let refs: Vec<&[u32]> = p.iter().map(Vec::as_slice).collect();
    assert_eq!(schedule_order(&refs), vec![1, 3, 2, 0]);
    assert!(schedule_order(&[]).is_empty());
  }

  #[test]
  fn chain_accepts_until_stop_or_cap() {
    let stop = |t: u32| t == 5;
    let mut out = Vec::new();
    assert!(accept_token(&mut out, 3, 8, &stop));
    assert!(accept_token(&mut out, 4, 8, &stop));
    assert!(!accept_token(&mut out, 5, 8, &stop), "a stop token ends the lane");
    assert_eq!(out, vec![3, 4]);

    let mut out = Vec::new();
    for t in [7, 8, 9] {
      accept_token(&mut out, t, 2, &stop);
    }
    assert_eq!(out, vec![7, 8], "the cap ends the lane without an extra token");
  }

  /// Lanes of one call each reproduce what the same prompt gets alone in one lane (set
  /// `WAVO_GEMMA3_TEST_GGUF` to a model file to run it).
  #[test]
  fn batch_lanes_match_a_single_lane() {
    let Ok(gpu) = Gpu::new(false, None) else { return };
    let Some(path) = std::env::var_os("WAVO_GEMMA3_TEST_GGUF") else { return };
    let g = Gguf::open(std::path::Path::new(&path)).unwrap();
    let cfg = Config::load(&g).unwrap();
    let model = GpuModel::load(&gpu, &g, cfg.clone()).unwrap();
    let max_ctx = cfg.max_pos.min(super::super::MAX_CTX);
    let table = rope_table(cfg.rope_theta, cfg.hd, max_ctx);
    let prompts: Vec<Vec<u32>> = vec![
      vec![2, 4, 6, 7, 8, 5],
      vec![2, 4, 9],
      vec![2, 4, 6, 7, 8, 9, 10, 11, 5],
      vec![2, 4, 12],
    ];
    let caps = [4usize, 3, 5, 2];
    let refs: Vec<&[u32]> = prompts.iter().map(Vec::as_slice).collect();
    let stop = |t: u32| t == cfg.eos || t == cfg.end_of_turn;
    let batch = model.generate_batch_stream(&gpu, &refs, &caps, 4, stop, &table).unwrap();
    for (i, prompt) in prompts.iter().enumerate() {
      let one = model
        .generate_batch_stream(&gpu, &[prompt.as_slice()], &[caps[i]], 1, stop, &table)
        .unwrap();
      assert_eq!(batch[i], one[0], "prompt {i} differs between 4 lanes and 1");
    }
  }
}
