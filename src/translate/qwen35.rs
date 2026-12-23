// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Qwen3.5 hybrid decoder (`Index-Translate-2B` et al.): interleaved Gated DeltaNet recurrent
//! layers and gated full-attention layers with partial NeoX RoPE (`head_dim = 256`,
//! `rope_dim = 64`), skipping trailing MTP (`nextn_predict_layers`) blocks.

#![allow(dead_code)]

use std::sync::{Mutex, PoisonError};

use half::f16;

use super::lanes;
use crate::cpu::gemm::{Linear as CpuLinear, Out, gemm as cpu_gemm, gemv as cpu_gemv, gemv_argmax};
use crate::cpu::ops::{rms_norm as cpu_rms_norm, softmax_row, swiglu as cpu_swiglu};
use crate::cpu::{f16_to_f32, f32_to_f16, par_range};
use crate::error::{Result, bail};
use crate::gguf::Gguf;
use crate::gpu::{
  Api, Buffer, Channels, DeviceKind, Epilogue, Gpu, Groups, Linear as GpuLinear, Pass,
  StackedLinear, attend_len,
};
use crate::transformer::parallel;
use crate::whisper::tokenizer::is_letter;

/// Floats of prompt attention scratch at most, unless a single step needs more.
const PART: usize = 1 << 24;

#[derive(Clone, Debug)]
pub(crate) struct Config {
  pub layers: usize,
  pub recurrent: Vec<bool>,
  pub d: usize,
  pub d_ff: usize,
  pub heads: usize,
  pub kv_heads: usize,
  pub hd: usize,
  pub rope_dim: usize,
  pub rope_theta: f32,
  pub rms_eps: f32,
  pub max_pos: usize,
  pub vocab_size: usize,
  pub conv_k: usize,
  pub head_k_dim: usize,
  pub num_k_heads: usize,
  pub num_v_heads: usize,
  pub eos: u32,
  pub im_start: u32,
  pub im_end: u32,
  pub think_start: u32,
  pub think_end: u32,
  pub special_from: u32,
}

impl Config {
  pub fn load(g: &Gguf) -> Result<Self> {
    g.check("general.architecture", &["qwen35"])?;
    g.check("tokenizer.ggml.model", &["gpt2"])?;
    g.check("tokenizer.ggml.pre", &["qwen35"])?;

    let u = |k: &str| Ok::<usize, crate::Error>(g.get::<u32>(&format!("qwen35.{k}"))? as usize);
    let block_count = u("block_count")?;
    let nextn = g.get::<u32>("qwen35.nextn_predict_layers").unwrap_or(0) as usize;
    if block_count == 0 || nextn >= block_count {
      bail!("invalid qwen35 block_count ({block_count}) / nextn_predict_layers ({nextn})");
    }
    let layers = block_count - nextn;

    let recurrent = if let Ok(flags) = g.array::<bool>("qwen35.attention.recurrent_layers") {
      if flags.len() < layers {
        bail!("qwen35.attention.recurrent_layers has {} entries, need >= {layers}", flags.len());
      }
      flags[..layers].to_vec()
    } else {
      let interval = g.get::<u32>("qwen35.full_attention_interval").unwrap_or(4) as usize;
      if interval == 0 {
        bail!("qwen35.full_attention_interval must be positive");
      }
      (0..layers).map(|i| !(i + 1).is_multiple_of(interval)).collect()
    };

    let d = u("embedding_length")?;
    let d_ff = u("feed_forward_length")?;
    let heads = u("attention.head_count")?;
    let kv_heads = u("attention.head_count_kv")?;
    let hd = u("attention.key_length")?;
    let value_dim = u("attention.value_length")?;
    let rope_dim = u("rope.dimension_count")?;
    let max_pos = u("context_length")?;
    let rms_eps = g.get::<f32>("qwen35.attention.layer_norm_rms_epsilon")?;
    let rope_theta = g.get::<f32>("qwen35.rope.freq_base")?;

    let conv_k = u("ssm.conv_kernel")?;
    let head_k_dim = u("ssm.state_size")?;
    let num_k_heads = u("ssm.group_count")?;
    let num_v_heads = u("ssm.time_step_rank")?;
    let d_inner = u("ssm.inner_size")?;

    let tokens = g.array::<&str>("tokenizer.ggml.tokens")?;
    let vocab_size = tokens.len();
    let eos = g.get::<u32>("tokenizer.ggml.eos_token_id")?;
    let find = |piece: &str| {
      tokens
        .iter()
        .rposition(|&t| t == piece)
        .map(|id| id as u32)
        .ok_or_else(|| crate::Error::Model(format!("qwen35 vocabulary lacks {piece:?}")))
    };
    let im_start = find("<|im_start|>")?;
    let im_end = find("<|im_end|>")?;
    let think_start = find("<think>")?;
    let think_end = find("</think>")?;
    let special_from = eos.min(im_start).min(im_end);

    let cfg = Self {
      layers,
      recurrent,
      d,
      d_ff,
      heads,
      kv_heads,
      hd,
      rope_dim,
      rope_theta,
      rms_eps,
      max_pos,
      vocab_size,
      conv_k,
      head_k_dim,
      num_k_heads,
      num_v_heads,
      eos,
      im_start,
      im_end,
      think_start,
      think_end,
      special_from,
    };
    cfg.validate(value_dim, d_inner)?;
    Ok(cfg)
  }

  pub fn validate(&self, value_dim: usize, d_inner: usize) -> Result<()> {
    if self.layers == 0 || self.recurrent.len() != self.layers {
      bail!("invalid qwen35 layer count ({})", self.layers);
    }
    if self.d == 0 || !self.d.is_multiple_of(32) || self.d_ff == 0 || !self.d_ff.is_multiple_of(32)
    {
      bail!("qwen35 hidden ({}) and ffn ({}) must be positive multiples of 32", self.d, self.d_ff);
    }
    if self.hd != value_dim {
      bail!("qwen35 key_length ({}) != value_length ({value_dim})", self.hd);
    }
    if self.heads == 0 || self.kv_heads == 0 || !self.heads.is_multiple_of(self.kv_heads) {
      bail!("invalid qwen35 attention heads: {}Q, {}KV", self.heads, self.kv_heads);
    }
    if self.hd == 0 || self.hd > 256 || !self.hd.is_multiple_of(2) {
      bail!("unsupported qwen35 head_dim: {}", self.hd);
    }
    if self.rope_dim == 0 || self.rope_dim > self.hd || !self.rope_dim.is_multiple_of(2) {
      bail!("unsupported qwen35 rope_dim: {} (hd {})", self.rope_dim, self.hd);
    }
    if !self.rms_eps.is_finite()
      || self.rms_eps <= 0.0
      || !self.rope_theta.is_finite()
      || self.rope_theta <= 0.0
    {
      bail!("invalid qwen35 rms_eps ({}) or rope_theta ({})", self.rms_eps, self.rope_theta);
    }
    if self.conv_k == 0 || self.conv_k > 16 {
      bail!("unsupported qwen35 ssm.conv_kernel: {}", self.conv_k);
    }
    if self.head_k_dim == 0
      || self.num_k_heads == 0
      || self.num_v_heads == 0
      || !self.num_v_heads.is_multiple_of(self.num_k_heads)
    {
      bail!(
        "invalid qwen35 ssm geometry: state={}, groups={}, dt_rank={}",
        self.head_k_dim,
        self.num_k_heads,
        self.num_v_heads
      );
    }
    if d_inner != self.num_v_heads * self.head_k_dim {
      bail!(
        "unsupported qwen35 ssm.inner_size ({d_inner}) != dt_rank * state_size ({})",
        self.num_v_heads * self.head_k_dim
      );
    }
    if self.eos as usize >= self.vocab_size {
      bail!("qwen35 eos token ({}) out of vocab range ({})", self.eos, self.vocab_size);
    }
    Ok(())
  }

  pub fn key_dim(&self) -> usize {
    self.num_k_heads * self.head_k_dim
  }

  pub fn val_dim(&self) -> usize {
    self.num_v_heads * self.head_k_dim
  }

  pub fn conv_dim(&self) -> usize {
    2 * self.key_dim() + self.val_dim()
  }

  pub fn qkvz_dim(&self) -> usize {
    self.conv_dim() + self.val_dim()
  }

  pub fn attn_q_dim(&self) -> usize {
    self.heads * self.hd
  }

  pub fn attn_q_total(&self) -> usize {
    self.heads * 2 * self.hd
  }

  pub fn attn_kv_dim(&self) -> usize {
    self.kv_heads * self.hd
  }

  pub fn attn_qkv_stride(&self) -> usize {
    self.attn_q_total() + 2 * self.attn_kv_dim()
  }

  pub fn is_stop(&self, id: u32) -> bool {
    id == self.eos || id == self.im_end
  }
}

/// Hand-rolled `qwen35` pre-tokenizer matching `llama.cpp`'s `LLAMA_VOCAB_PRE_TYPE_QWEN35`:
///
/// ```text
/// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
/// ```
pub(crate) fn qwen35_pieces(text: &str) -> Vec<&str> {
  let c: Vec<(usize, char)> = text.char_indices().collect();
  let at = |i: usize| c.get(i).map(|x| x.1);
  let lm = |i: usize| at(i).is_some_and(|ch| is_letter(ch) || is_mark(ch));
  let other = |x: char| !x.is_whitespace() && !is_letter(x) && !is_mark(x) && !x.is_numeric();
  let newline = |x: char| x == '\r' || x == '\n';
  let mut out = Vec::new();
  let mut i = 0;
  while i < c.len() {
    let x = c[i].1;
    let lower = |j: usize| at(j).map(|x| x.to_ascii_lowercase());
    let end = match x {
      '\'' if matches!(lower(i + 1), Some('s' | 't' | 'm' | 'd')) => i + 2,
      '\''
        if matches!(
          (lower(i + 1), lower(i + 2)),
          (Some('r' | 'v'), Some('e')) | (Some('l'), Some('l'))
        ) =>
      {
        i + 3
      }
      _ if lm(i) || (!newline(x) && !is_letter(x) && !x.is_numeric() && lm(i + 1)) => {
        let mut j = if lm(i) { i + 1 } else { i + 2 };
        while lm(j) {
          j += 1;
        }
        j
      }
      _ if x.is_numeric() => i + 1,
      _ if other(x) || (x == ' ' && at(i + 1).is_some_and(other)) => {
        let mut j = i + 1;
        while at(j).is_some_and(other) {
          j += 1;
        }
        while at(j).is_some_and(newline) {
          j += 1;
        }
        j
      }
      _ => {
        let mut j = i;
        while at(j).is_some_and(char::is_whitespace) {
          j += 1;
        }
        match (i..j).rev().find(|&k| newline(c[k].1)) {
          Some(k) => k + 1,
          None if j == c.len() || j - i == 1 => j,
          None => j - 1,
        }
      }
    };
    let to = c.get(end).map_or(text.len(), |x| x.0);
    out.push(&text[c[i].0..to]);
    i = end;
  }
  out
}

/// Whether `c` is a Unicode Mark (`\p{M}`, general categories Mn, Mc, Me).
fn is_mark(c: char) -> bool {
  let runs = MARKS.as_chunks::<2>().0;
  let i = runs.partition_point(|r| r[1] < c as u32);
  runs.get(i).is_some_and(|r| r[0] <= c as u32)
}

/// `\p{M}`: first and last code point of each contiguous run of Unicode marks (Mn/Mc/Me).
const MARKS: &[u32] = &[
  0x300, 0x36F, 0x483, 0x489, 0x591, 0x5BD, 0x5BF, 0x5BF, 0x5C1, 0x5C2, 0x5C4, 0x5C5, 0x5C7, 0x5C7,
  0x610, 0x61A, 0x64B, 0x65F, 0x670, 0x670, 0x6D6, 0x6DC, 0x6DF, 0x6E4, 0x6E7, 0x6E8, 0x6EA, 0x6ED,
  0x711, 0x711, 0x730, 0x74A, 0x7A6, 0x7B0, 0x7EB, 0x7F3, 0x7FD, 0x7FD, 0x816, 0x819, 0x81B, 0x823,
  0x825, 0x827, 0x829, 0x82D, 0x859, 0x85B, 0x897, 0x89F, 0x8CA, 0x8E1, 0x8E3, 0x903, 0x93A, 0x93C,
  0x93E, 0x94F, 0x951, 0x957, 0x962, 0x963, 0x981, 0x983, 0x9BC, 0x9BC, 0x9BE, 0x9C4, 0x9C7, 0x9C8,
  0x9CB, 0x9CD, 0x9D7, 0x9D7, 0x9E2, 0x9E3, 0x9FE, 0x9FE, 0xA01, 0xA03, 0xA3C, 0xA3C, 0xA3E, 0xA42,
  0xA47, 0xA48, 0xA4B, 0xA4D, 0xA51, 0xA51, 0xA70, 0xA71, 0xA75, 0xA75, 0xA81, 0xA83, 0xABC, 0xABC,
  0xABE, 0xAC5, 0xAC7, 0xAC9, 0xACB, 0xACD, 0xAE2, 0xAE3, 0xAFA, 0xAFF, 0xB01, 0xB03, 0xB3C, 0xB3C,
  0xB3E, 0xB44, 0xB47, 0xB48, 0xB4B, 0xB4D, 0xB55, 0xB57, 0xB62, 0xB63, 0xB82, 0xB82, 0xBBE, 0xBC2,
  0xBC6, 0xBC8, 0xBCA, 0xBCD, 0xBD7, 0xBD7, 0xC00, 0xC04, 0xC3C, 0xC3C, 0xC3E, 0xC44, 0xC46, 0xC48,
  0xC4A, 0xC4D, 0xC55, 0xC56, 0xC62, 0xC63, 0xC81, 0xC83, 0xCBC, 0xCBC, 0xCBE, 0xCC4, 0xCC6, 0xCC8,
  0xCCA, 0xCCD, 0xCD5, 0xCD6, 0xCE2, 0xCE3, 0xCF3, 0xCF3, 0xD00, 0xD03, 0xD3B, 0xD3C, 0xD3E, 0xD44,
  0xD46, 0xD48, 0xD4A, 0xD4D, 0xD57, 0xD57, 0xD62, 0xD63, 0xD81, 0xD83, 0xDCA, 0xDCA, 0xDCF, 0xDD4,
  0xDD6, 0xDD6, 0xDD8, 0xDDF, 0xDF2, 0xDF3, 0xE31, 0xE31, 0xE34, 0xE3A, 0xE47, 0xE4E, 0xEB1, 0xEB1,
  0xEB4, 0xEBC, 0xEC8, 0xECE, 0xF18, 0xF19, 0xF35, 0xF35, 0xF37, 0xF37, 0xF39, 0xF39, 0xF3E, 0xF3F,
  0xF71, 0xF84, 0xF86, 0xF87, 0xF8D, 0xF97, 0xF99, 0xFBC, 0xFC6, 0xFC6, 0x102B, 0x103E, 0x1056,
  0x1059, 0x105E, 0x1060, 0x1062, 0x1064, 0x1067, 0x106D, 0x1071, 0x1074, 0x1082, 0x108D, 0x108F,
  0x108F, 0x109A, 0x109D, 0x135D, 0x135F, 0x1712, 0x1715, 0x1732, 0x1734, 0x1752, 0x1753, 0x1772,
  0x1773, 0x17B4, 0x17D3, 0x17DD, 0x17DD, 0x180B, 0x180D, 0x180F, 0x180F, 0x1885, 0x1886, 0x18A9,
  0x18A9, 0x1920, 0x192B, 0x1930, 0x193B, 0x1A17, 0x1A1B, 0x1A55, 0x1A5E, 0x1A60, 0x1A7C, 0x1A7F,
  0x1A7F, 0x1AB0, 0x1ACE, 0x1B00, 0x1B04, 0x1B34, 0x1B44, 0x1B6B, 0x1B73, 0x1B80, 0x1B82, 0x1BA1,
  0x1BAD, 0x1BE6, 0x1BF3, 0x1C24, 0x1C37, 0x1CD0, 0x1CD2, 0x1CD4, 0x1CE8, 0x1CED, 0x1CED, 0x1CF4,
  0x1CF4, 0x1CF7, 0x1CF9, 0x1DC0, 0x1DFF, 0x20D0, 0x20F0, 0x2CEF, 0x2CF1, 0x2D7F, 0x2D7F, 0x2DE0,
  0x2DFF, 0x302A, 0x302F, 0x3099, 0x309A, 0xA66F, 0xA672, 0xA674, 0xA67D, 0xA69E, 0xA69F, 0xA6F0,
  0xA6F1, 0xA802, 0xA802, 0xA806, 0xA806, 0xA80B, 0xA80B, 0xA823, 0xA827, 0xA82C, 0xA82C, 0xA880,
  0xA881, 0xA8B4, 0xA8C5, 0xA8E0, 0xA8F1, 0xA8FF, 0xA8FF, 0xA926, 0xA92D, 0xA947, 0xA953, 0xA980,
  0xA983, 0xA9B3, 0xA9C0, 0xA9E5, 0xA9E5, 0xAA29, 0xAA36, 0xAA43, 0xAA43, 0xAA4C, 0xAA4D, 0xAA7B,
  0xAA7D, 0xAAB0, 0xAAB0, 0xAAB2, 0xAAB4, 0xAAB7, 0xAAB8, 0xAABE, 0xAABF, 0xAAC1, 0xAAC1, 0xAAEB,
  0xAAEF, 0xAAF5, 0xAAF6, 0xABE3, 0xABEA, 0xABEC, 0xABED, 0xFB1E, 0xFB1E, 0xFE00, 0xFE0F, 0xFE20,
  0xFE2F, 0x101FD, 0x101FD, 0x102E0, 0x102E0, 0x10376, 0x1037A, 0x10A01, 0x10A03, 0x10A05, 0x10A06,
  0x10A0C, 0x10A0F, 0x10A38, 0x10A3A, 0x10A3F, 0x10A3F, 0x10AE5, 0x10AE6, 0x10D24, 0x10D27,
  0x10D69, 0x10D6D, 0x10EAB, 0x10EAC, 0x10EFC, 0x10EFF, 0x10F46, 0x10F50, 0x10F82, 0x10F85,
  0x11000, 0x11002, 0x11038, 0x11046, 0x11070, 0x11070, 0x11073, 0x11074, 0x1107F, 0x11082,
  0x110B0, 0x110BA, 0x110C2, 0x110C2, 0x11100, 0x11102, 0x11127, 0x11134, 0x11145, 0x11146,
  0x11173, 0x11173, 0x11180, 0x11182, 0x111B3, 0x111C0, 0x111C9, 0x111CC, 0x111CE, 0x111CF,
  0x1122C, 0x11237, 0x1123E, 0x1123E, 0x11241, 0x11241, 0x112DF, 0x112EA, 0x11300, 0x11303,
  0x1133B, 0x1133C, 0x1133E, 0x11344, 0x11347, 0x11348, 0x1134B, 0x1134D, 0x11357, 0x11357,
  0x11362, 0x11363, 0x11366, 0x1136C, 0x11370, 0x11374, 0x113B8, 0x113C0, 0x113C2, 0x113C2,
  0x113C5, 0x113C5, 0x113C7, 0x113CA, 0x113CC, 0x113D0, 0x113D2, 0x113D2, 0x113E1, 0x113E2,
  0x11435, 0x11446, 0x1145E, 0x1145E, 0x114B0, 0x114C3, 0x115AF, 0x115B5, 0x115B8, 0x115C0,
  0x115DC, 0x115DD, 0x11630, 0x11640, 0x116AB, 0x116B7, 0x1171D, 0x1172B, 0x1182C, 0x1183A,
  0x11930, 0x11935, 0x11937, 0x11938, 0x1193B, 0x1193E, 0x11940, 0x11940, 0x11942, 0x11943,
  0x119D1, 0x119D7, 0x119DA, 0x119E0, 0x119E4, 0x119E4, 0x11A01, 0x11A0A, 0x11A33, 0x11A39,
  0x11A3B, 0x11A3E, 0x11A47, 0x11A47, 0x11A51, 0x11A5B, 0x11A8A, 0x11A99, 0x11C2F, 0x11C36,
  0x11C38, 0x11C3F, 0x11C92, 0x11CA7, 0x11CA9, 0x11CB6, 0x11D31, 0x11D36, 0x11D3A, 0x11D3A,
  0x11D3C, 0x11D3D, 0x11D3F, 0x11D45, 0x11D47, 0x11D47, 0x11D8A, 0x11D8E, 0x11D90, 0x11D91,
  0x11D93, 0x11D97, 0x11EF3, 0x11EF6, 0x11F00, 0x11F01, 0x11F03, 0x11F03, 0x11F34, 0x11F3A,
  0x11F3E, 0x11F42, 0x11F5A, 0x11F5A, 0x13440, 0x13440, 0x13447, 0x13455, 0x1611E, 0x1612F,
  0x16AF0, 0x16AF4, 0x16B30, 0x16B36, 0x16F4F, 0x16F4F, 0x16F51, 0x16F87, 0x16F8F, 0x16F92,
  0x16FE4, 0x16FE4, 0x16FF0, 0x16FF1, 0x1BC9D, 0x1BC9E, 0x1CF00, 0x1CF2D, 0x1CF30, 0x1CF46,
  0x1D165, 0x1D169, 0x1D16D, 0x1D172, 0x1D17B, 0x1D182, 0x1D185, 0x1D18B, 0x1D1AA, 0x1D1AD,
  0x1D242, 0x1D244, 0x1DA00, 0x1DA36, 0x1DA3B, 0x1DA6C, 0x1DA75, 0x1DA75, 0x1DA84, 0x1DA84,
  0x1DA9B, 0x1DA9F, 0x1DAA1, 0x1DAAF, 0x1E000, 0x1E006, 0x1E008, 0x1E018, 0x1E01B, 0x1E021,
  0x1E023, 0x1E024, 0x1E026, 0x1E02A, 0x1E08F, 0x1E08F, 0x1E130, 0x1E136, 0x1E2AE, 0x1E2AE,
  0x1E2EC, 0x1E2EF, 0x1E4EC, 0x1E4EF, 0x1E5EE, 0x1E5EF, 0x1E8D0, 0x1E8D6, 0x1E944, 0x1E94A,
  0xE0100, 0xE01EF,
];

#[inline(always)]
fn silu(x: f32) -> f32 {
  x / (1.0 + (-x).exp())
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
  1.0 / (1.0 + (-x).exp())
}

#[inline(always)]
fn softplus(x: f32) -> f32 {
  if x > 0.0 { x + (-x).exp().ln_1p() } else { x.exp().ln_1p() }
}

// ============================================================================
// Pure-Rust CPU primitives (shared with unit tests for GPU parity checks)
// ============================================================================

/// Causal depthwise conv1d + SiLU over `rows` rows of `input` (`[rows][in_stride]`), updating
/// `state` (`[conv_dim][conv_k - 1]`) and writing `out` (`[rows][conv_dim]`).
pub(crate) fn cpu_conv_silu(
  input: &[f32],
  weight: &[f32],
  state: &mut [f32],
  out: &mut [f32],
  rows: usize,
  [conv_dim, conv_k, in_stride]: [usize; 3],
) {
  let st_len = conv_k - 1;
  for c in 0..conv_dim {
    let w = &weight[c * conv_k..][..conv_k];
    let st = &mut state[c * st_len..][..st_len];
    for r in 0..rows {
      let x = input[r * in_stride + c];
      let mut y = x * w[st_len];
      for i in 0..st_len {
        y += st[i] * w[i];
      }
      out[r * conv_dim + c] = silu(y);
      if st_len > 0 {
        st.copy_within(1..st_len, 0);
        st[st_len - 1] = x;
      }
    }
  }
}

/// L2-normalizes Q and K heads in `qkv` (`x / sqrt(sum(x^2) + eps)`) and computes `g` and `beta`
/// in place in `ba`.
pub(crate) fn cpu_gdn_prep(
  qkv: &mut [f32],
  ba: &mut [f32],
  dt_bias: &[f32],
  ssm_a: &[f32],
  rows: usize,
  [conv_dim, num_k_heads, head_k_dim, num_v_heads, ba_stride]: [usize; 5],
  eps: f32,
) {
  for r in 0..rows {
    let row = &mut qkv[r * conv_dim..][..conv_dim];
    for h in 0..2 * num_k_heads {
      let head = &mut row[h * head_k_dim..][..head_k_dim];
      let sum_sq: f32 = head.iter().map(|&v| v * v).sum();
      let inv = 1.0 / (sum_sq + eps).sqrt();
      for v in head {
        *v *= inv;
      }
    }
    let b_row = &mut ba[r * ba_stride..][..2 * num_v_heads];
    for h in 0..num_v_heads {
      let alpha = b_row[h];
      let beta_raw = b_row[num_v_heads + h];
      b_row[h] = ssm_a[h] * softplus(alpha + dt_bias[h]);
      b_row[num_v_heads + h] = sigmoid(beta_raw);
    }
  }
}

/// Gated DeltaNet recurrence over `rows` tokens on CPU. `state` layout is `[H_v][S_v][S_k]`
/// (transposed: `state[h][j][i] = S[h][i][j]`).
pub(crate) fn cpu_gdn_recur(
  qkv: &[f32],
  ba: &[f32],
  state: &mut [f32],
  out: &mut [f32],
  rows: usize,
  [conv_dim, num_k_heads, hd, num_v_heads, ba_stride]: [usize; 5],
) {
  let key_dim = num_k_heads * hd;
  let val_dim = num_v_heads * hd;
  let scale = 1.0 / (hd as f32).sqrt();
  let state_ptr = Out(state.as_mut_ptr());
  let out_ptr = Out(out.as_mut_ptr());
  par_range(
    num_v_heads,
    || (),
    |_, hv| {
      let hk = hv % num_k_heads;
      // SAFETY: each `hv` owns disjoint `[hv * hd * hd .. (hv + 1) * hd * hd]` state slice.
      let m = unsafe { state_ptr.slice_mut(hv * hd * hd, hd * hd) };
      for r in 0..rows {
        let q = &qkv[r * conv_dim + hk * hd..][..hd];
        let k = &qkv[r * conv_dim + key_dim + hk * hd..][..hd];
        let v = &qkv[r * conv_dim + 2 * key_dim + hv * hd..][..hd];
        let dec = ba[r * ba_stride + hv].exp();
        let beta = ba[r * ba_stride + num_v_heads + hv];
        // SAFETY: each `hv` owns disjoint `[r * val_dim + hv * hd .. + hd]` output slice.
        let o = unsafe { out_ptr.slice_mut(r * val_dim + hv * hd, hd) };
        for j in 0..hd {
          let row_m = &mut m[j * hd..][..hd];
          let mut pred = 0.0f32;
          for i in 0..hd {
            let mv = row_m[i] * dec;
            row_m[i] = mv;
            pred += mv * k[i];
          }
          let delta = (v[j] - pred) * beta;
          let mut acc = 0.0f32;
          for i in 0..hd {
            let mv = row_m[i] + delta * k[i];
            row_m[i] = mv;
            acc += mv * q[i];
          }
          o[j] = acc * scale;
        }
      }
    },
  );
}

/// Per-head gated RMSNorm in place on `x` (`[rows][H_v * hd]`) using `z` at offset `conv_dim`
/// inside `qkvz` (`[rows][qkvz_stride]`).
pub(crate) fn cpu_norm_gated(
  x: &mut [f32],
  qkvz: &[f32],
  weight: &[f32],
  rows: usize,
  [num_v_heads, hd, qkvz_stride, conv_dim]: [usize; 4],
  eps: f32,
) {
  let val_dim = num_v_heads * hd;
  for r in 0..rows {
    for h in 0..num_v_heads {
      let xh = &mut x[r * val_dim + h * hd..][..hd];
      let zh = &qkvz[r * qkvz_stride + conv_dim + h * hd..][..hd];
      let sum_sq: f32 = xh.iter().map(|&v| v * v).sum();
      let inv = 1.0 / (sum_sq / hd as f32 + eps).sqrt();
      for i in 0..hd {
        xh[i] = xh[i] * inv * weight[i] * silu(zh[i]);
      }
    }
  }
}

/// Per-head RMSNorm + partial NeoX RoPE on the first `rope_dim` elements of a single head vector.
pub(crate) fn cpu_head_norm_partial_rope(
  head: &mut [f32],
  weight: &[f32],
  rope_row: &[f32],
  rope_dim: usize,
  eps: f32,
) {
  let hd = head.len();
  let half_rot = rope_dim / 2;
  let sum_sq: f32 = head.iter().map(|&v| v * v).sum();
  let inv = 1.0 / (sum_sq / hd as f32 + eps).sqrt();
  for i in 0..half_rot {
    let x0 = head[i] * inv * weight[i];
    let x1 = head[half_rot + i] * inv * weight[half_rot + i];
    let cs = rope_row[i];
    let sn = rope_row[half_rot + i];
    head[i] = x0 * cs - x1 * sn;
    head[half_rot + i] = x1 * cs + x0 * sn;
  }
  for i in rope_dim..hd {
    head[i] = head[i] * inv * weight[i];
  }
}

// ============================================================================
// CPU Model & Runtime
// ============================================================================

enum CpuLayerKind {
  Recurrent {
    state_idx: usize,
    qkvz: CpuLinear,
    ba: CpuLinear,
    conv_w: Vec<f32>,
    dt_bias: Vec<f32>,
    ssm_a: Vec<f32>,
    ssm_norm: Vec<f32>,
    ssm_out: CpuLinear,
  },
  FullAttn {
    state_idx: usize,
    qkv: CpuLinear,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    out: CpuLinear,
  },
}

struct CpuLayer {
  norm_attn: Vec<f32>,
  kind: CpuLayerKind,
  norm_ffn: Vec<f32>,
  up: CpuLinear,
  down: CpuLinear,
}

pub(crate) struct CpuModel {
  pub cfg: Config,
  layers: Vec<CpuLayer>,
  norm: Vec<f32>,
  embed: CpuLinear,
  lm_head: Option<CpuLinear>,
}

type KvPair = (Vec<Vec<f16>>, Vec<Vec<f16>>);

pub(crate) struct CpuState {
  /// Dense recurrent-layer state: `[conv_dim][conv_k - 1]` and `[H_v][S_v][S_k]`.
  recr: Vec<(Vec<f32>, Vec<f32>)>,
  /// Dense full-attention KV cache: `k[kv_heads][cols * hd]`, `v[kv_heads][cols * hd]`.
  kv: Vec<KvPair>,
  cols: usize,
  hd: usize,
}

impl CpuState {
  fn ensure(&mut self, need: usize) {
    if need <= self.cols {
      return;
    }
    let new_cols = need.max(self.cols.saturating_mul(2)).next_multiple_of(256);
    let len = new_cols * self.hd;
    for slot in &mut self.kv {
      for b in slot.0.iter_mut().chain(&mut slot.1) {
        b.resize(len, f16::ZERO);
      }
    }
    self.cols = new_cols;
  }
}

impl CpuModel {
  pub fn load(g: &Gguf, cfg: Config) -> Result<Self> {
    let (d, f) = (cfg.d, cfg.d_ff);
    let layer = |i: usize| {
      let w = |n: &str, dims: &[usize]| g.tensor(&format!("blk.{i}.{n}"), dims);
      let norm_attn = w("attn_norm.weight", &[d])?.to_f32()?;
      let is_r = cfg.recurrent[i];
      let state_idx = cfg.recurrent[..i].iter().filter(|&&r| r == is_r).count();
      let kind = if is_r {
        let qkvz = CpuLinear::new(
          &[
            w("attn_qkv.weight", &[d, cfg.conv_dim()])?,
            w("attn_gate.weight", &[d, cfg.val_dim()])?,
          ],
          Vec::new(),
        )?;
        let ba = CpuLinear::new(
          &[
            w("ssm_alpha.weight", &[d, cfg.num_v_heads])?,
            w("ssm_beta.weight", &[d, cfg.num_v_heads])?,
          ],
          Vec::new(),
        )?;
        CpuLayerKind::Recurrent {
          state_idx,
          qkvz,
          ba,
          conv_w: w("ssm_conv1d.weight", &[cfg.conv_k, cfg.conv_dim()])?.to_f32()?,
          dt_bias: w("ssm_dt.bias", &[cfg.num_v_heads])?.to_f32()?,
          ssm_a: w("ssm_a", &[cfg.num_v_heads])?.to_f32()?,
          ssm_norm: w("ssm_norm.weight", &[cfg.head_k_dim])?.to_f32()?,
          ssm_out: CpuLinear::new(&[w("ssm_out.weight", &[cfg.val_dim(), d])?], Vec::new())?,
        }
      } else {
        let qkv = CpuLinear::new(
          &[
            w("attn_q.weight", &[d, cfg.attn_q_total()])?,
            w("attn_k.weight", &[d, cfg.attn_kv_dim()])?,
            w("attn_v.weight", &[d, cfg.attn_kv_dim()])?,
          ],
          Vec::new(),
        )?;
        CpuLayerKind::FullAttn {
          state_idx,
          qkv,
          q_norm: w("attn_q_norm.weight", &[cfg.hd])?.to_f32()?,
          k_norm: w("attn_k_norm.weight", &[cfg.hd])?.to_f32()?,
          out: CpuLinear::new(&[w("attn_output.weight", &[cfg.attn_q_dim(), d])?], Vec::new())?,
        }
      };
      let norm_ffn = w("post_attention_norm.weight", &[d])?.to_f32()?;
      let up = CpuLinear::new(
        &[w("ffn_up.weight", &[d, f])?, w("ffn_gate.weight", &[d, f])?],
        Vec::new(),
      )?;
      let down = CpuLinear::new(&[w("ffn_down.weight", &[f, d])?], Vec::new())?;
      Ok(CpuLayer { norm_attn, kind, norm_ffn, up, down })
    };
    let (layers, embed, lm_head) = std::thread::scope(|s| {
      let layers = s.spawn(|| parallel(cfg.layers, layer));
      let embed = CpuLinear::new(&[g.tensor("token_embd.weight", &[d, cfg.vocab_size])?], vec![]);
      let lm_head = if g.dims("output.weight").is_ok() {
        Some(CpuLinear::new(&[g.tensor("output.weight", &[d, cfg.vocab_size])?], vec![]))
      } else {
        None
      };
      let lm_head = lm_head.transpose()?;
      Ok::<_, crate::Error>((layers.join().unwrap()?, embed?, lm_head))
    })?;
    let norm = g.tensor("output_norm.weight", &[d])?.to_f32()?;
    Ok(Self { cfg, layers, norm, embed, lm_head })
  }

  fn new_state(&self, cols: usize) -> CpuState {
    let c = &self.cfg;
    let n_recr = c.recurrent.iter().filter(|&&r| r).count();
    let n_kv = c.layers - n_recr;
    let recr = (0..n_recr)
      .map(|_| {
        (
          vec![0.0f32; c.conv_dim() * (c.conv_k - 1)],
          vec![0.0f32; c.num_v_heads * c.head_k_dim * c.head_k_dim],
        )
      })
      .collect();
    let kv = (0..n_kv)
      .map(|_| {
        let k = (0..c.kv_heads).map(|_| vec![f16::ZERO; cols * c.hd]).collect();
        let v = (0..c.kv_heads).map(|_| vec![f16::ZERO; cols * c.hd]).collect();
        (k, v)
      })
      .collect();
    CpuState { recr, kv, cols, hd: c.hd }
  }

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
    let (d, f) = (c.d, c.d_ff);
    state.ensure(pos + rows);

    let mut x = vec![0.0f32; rows * d];
    for (&id, dst) in ids.iter().zip(x.chunks_exact_mut(d)) {
      self.embed.row_into(id as usize, dst);
    }
    let mut y = vec![0.0f32; rows * d];
    let qkv_cap = c.qkvz_dim().max(c.attn_qkv_stride());
    let mut qkv = vec![0.0f32; rows * qkv_cap];
    let mut qkv_conv = vec![0.0f32; rows * c.conv_dim()];
    let mut ba = vec![0.0f32; rows * 2 * c.num_v_heads];
    let att_cap = c.val_dim().max(c.attn_q_dim());
    let mut att = vec![0.0f32; rows * att_cap];
    let mut h = vec![0.0f32; rows * 2 * f];
    let mut g = vec![0.0f32; rows * f];

    let mm = |a: &[f32], l: &CpuLinear, out: &mut [f32], e: Epilogue| match rows {
      1 => cpu_gemv(a, l, out, e),
      _ => cpu_gemm(a, l, out, rows, e),
    };

    for layer in &self.layers {
      cpu_rms_norm(&x, &layer.norm_attn, &mut y, c.rms_eps);
      match &layer.kind {
        CpuLayerKind::Recurrent {
          state_idx,
          qkvz,
          ba: ba_lin,
          conv_w,
          dt_bias,
          ssm_a,
          ssm_norm,
          ssm_out,
        } => {
          let qkvz_len = rows * c.qkvz_dim();
          mm(&y, qkvz, &mut qkv[..qkvz_len], Epilogue::Bias);
          let ba_len = rows * 2 * c.num_v_heads;
          mm(&y, ba_lin, &mut ba[..ba_len], Epilogue::Bias);
          let (conv_st, ssm_st) = &mut state.recr[*state_idx];
          cpu_conv_silu(
            &qkv[..qkvz_len],
            conv_w,
            conv_st,
            &mut qkv_conv,
            rows,
            [c.conv_dim(), c.conv_k, c.qkvz_dim()],
          );
          cpu_gdn_prep(
            &mut qkv_conv,
            &mut ba[..ba_len],
            dt_bias,
            ssm_a,
            rows,
            [c.conv_dim(), c.num_k_heads, c.head_k_dim, c.num_v_heads, 2 * c.num_v_heads],
            c.rms_eps,
          );
          let out_len = rows * c.val_dim();
          cpu_gdn_recur(
            &qkv_conv,
            &ba[..ba_len],
            ssm_st,
            &mut att[..out_len],
            rows,
            [c.conv_dim(), c.num_k_heads, c.head_k_dim, c.num_v_heads, 2 * c.num_v_heads],
          );
          cpu_norm_gated(
            &mut att[..out_len],
            &qkv[..qkvz_len],
            ssm_norm,
            rows,
            [c.num_v_heads, c.head_k_dim, c.qkvz_dim(), c.conv_dim()],
            c.rms_eps,
          );
          mm(&att[..out_len], ssm_out, &mut x, Epilogue::Residual(1.0));
        }
        CpuLayerKind::FullAttn { state_idx, qkv: qkv_lin, q_norm, k_norm, out } => {
          let stride = c.attn_qkv_stride();
          let q_total = c.attn_q_total();
          let kv_dim = c.attn_kv_dim();
          let qkv_len = rows * stride;
          mm(&y, qkv_lin, &mut qkv[..qkv_len], Epilogue::Bias);
          let (k_cache, v_cache) = &mut state.kv[*state_idx];
          for r in 0..rows {
            let row = &mut qkv[r * stride..][..stride];
            let rope_row = &rope[(pos + r) * c.rope_dim..][..c.rope_dim];
            for hh in 0..c.heads {
              cpu_head_norm_partial_rope(
                &mut row[hh * 2 * c.hd..][..c.hd],
                q_norm,
                rope_row,
                c.rope_dim,
                c.rms_eps,
              );
            }
            for kh in 0..c.kv_heads {
              let k_head = &mut row[q_total + kh * c.hd..][..c.hd];
              cpu_head_norm_partial_rope(k_head, k_norm, rope_row, c.rope_dim, c.rms_eps);
              let dst_off = (pos + r) * c.hd;
              f32_to_f16(k_head, &mut k_cache[kh][dst_off..][..c.hd]);
              f32_to_f16(
                &row[q_total + kv_dim + kh * c.hd..][..c.hd],
                &mut v_cache[kh][dst_off..][..c.hd],
              );
            }
          }
          let group = c.heads / c.kv_heads;
          let scale = 1.0 / (c.hd as f32).sqrt();
          let att_len = rows * c.attn_q_dim();
          let att_ptr = Out(att.as_mut_ptr());
          let qkv_ref = &qkv[..qkv_len];
          par_range(
            rows * c.heads,
            || (vec![0.0f32; pos + rows], vec![0.0f32; c.hd]),
            |(scores, tmp), job| {
              let r = job / c.heads;
              let hh = job % c.heads;
              let kh = hh / group;
              let keys = pos + r + 1;
              let q_off = r * stride + hh * 2 * c.hd;
              let q_h = &qkv_ref[q_off..][..c.hd];
              let g_h = &qkv_ref[q_off + c.hd..][..c.hd];
              let k_buf = &k_cache[kh][..keys * c.hd];
              let v_buf = &v_cache[kh][..keys * c.hd];
              for t in 0..keys {
                f16_to_f32(&k_buf[t * c.hd..][..c.hd], tmp);
                let mut dot = 0.0f32;
                for i in 0..c.hd {
                  dot += q_h[i] * tmp[i];
                }
                scores[t] = dot;
              }
              softmax_row(&mut scores[..keys], scale);
              // SAFETY: each `(r, hh)` owns disjoint `[r * q_dim + hh * hd .. + hd]`.
              let o = unsafe { att_ptr.slice_mut(r * c.attn_q_dim() + hh * c.hd, c.hd) };
              o.fill(0.0);
              for t in 0..keys {
                let s = scores[t];
                f16_to_f32(&v_buf[t * c.hd..][..c.hd], tmp);
                for i in 0..c.hd {
                  o[i] += s * tmp[i];
                }
              }
              for i in 0..c.hd {
                o[i] *= sigmoid(g_h[i]);
              }
            },
          );
          mm(&att[..att_len], out, &mut x, Epilogue::Residual(1.0));
        }
      }
      cpu_rms_norm(&x, &layer.norm_ffn, &mut y, c.rms_eps);
      mm(&y, &layer.up, &mut h, Epilogue::Bias);
      cpu_swiglu(&h, &mut g, f);
      mm(&g, &layer.down, &mut x, Epilogue::Residual(1.0));
    }

    if !need_argmax {
      return 0;
    }
    let last = &x[(rows - 1) * d..];
    cpu_rms_norm(last, &self.norm, &mut y[..d], c.rms_eps);
    let head = self.lm_head.as_ref().unwrap_or(&self.embed);
    gemv_argmax(&y[..d], head)
  }

  pub fn generate(&self, prompt: &[u32], max_new: usize, rope: &[f32]) -> Vec<u32> {
    let mut state = self.new_state(prompt.len() + max_new);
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
// GPU Model & Runtime
// ============================================================================

struct GpuRecurrent {
  state_idx: usize,
  /// Stacked `[attn_qkv | attn_gate | ssm_alpha | ssm_beta]` (`conv_dim + val_dim + 2 *
  /// num_v_heads`).
  qkvz: StackedLinear,
  conv_w: Buffer,
  dt_a: Buffer,
  ssm_norm: Buffer,
  ssm_out: GpuLinear,
}

struct GpuFullAttn {
  state_idx: usize,
  qkv: StackedLinear,
  heads: Buffer,
  out: GpuLinear,
}

enum GpuLayerKind {
  Recurrent(Box<GpuRecurrent>),
  FullAttn(Box<GpuFullAttn>),
}

struct GpuLayer {
  norm_attn: Channels,
  kind: GpuLayerKind,
  norm_ffn: Channels,
  up: GpuLinear,
  down: GpuLinear,
}

pub(crate) struct GpuModel {
  pub cfg: Config,
  layers: Vec<GpuLayer>,
  norm: Channels,
  embed: GpuLinear,
  lm_head: Option<GpuLinear>,
  qkvz_stride: usize,
  attn_qkv_stride: usize,
  /// Largest stacked-projection scratch width per row when any layer mixes quant types (`0` else).
  qkv_scratch_width: usize,
  /// Reusable batched prefill + decode buffers (grown on demand, never shrunk).
  batch_cache: Mutex<Option<GpuBatchBuffers>>,
}

pub(crate) struct GpuBuffers {
  pub cols: usize,
  #[allow(dead_code)]
  pub rows: usize,
  pub x: Buffer,
  pub y: Buffer,
  qkvz: Buffer,
  qkv_scratch: Buffer,
  qkv_conv: Buffer,
  att: Buffer,
  h: Buffer,
  f: Buffer,
  part: Buffer,
  part_len: usize,
  pub logits: Buffer,
  zeros: Buffer,
  rope: Buffer,
  /// Dense recurrent-layer `(conv_state, ssm_state)`.
  recr: Vec<(Buffer, Buffer)>,
  /// Dense full-attention F16 KV cache.
  kv: Vec<Buffer>,
}

/// Buffers for batched single-step decode across `batch` independent cues (`1..=32`).
///
/// Each lane keeps its own recurrent `(conv_state, ssm_state)` and F16 KV slice packed flat at
/// `lane * slice_len`, so all linear projections run through `gemv_batch`, reading quantized
/// weights once per group of up to 8 rows per decode step.
pub(crate) struct GpuBatchBuffers {
  pub batch: usize,
  pub rows: usize,
  pub cols: usize,
  x: Buffer,
  y: Buffer,
  qkvz: Buffer,
  qkv_scratch: Buffer,
  qkv_conv: Buffer,
  att: Buffer,
  h: Buffer,
  f: Buffer,
  part: Buffer,
  part_len: usize,
  logits: Buffer,
  argmax_scratch: Buffer,
  zeros: Buffer,
  rope: Buffer,
  recr: Vec<(Buffer, Buffer)>,
  kv: Vec<Buffer>,
}

/// Batched decode lanes at most: the active masks are one `u32`.
const MAX_LANES: usize = 32;

/// Compact-to-physical lane map for up to 32 decode lanes, packed as one 32-bit bitmask matching
/// `qwen3_batch.wgsl::lane_phys` and `qwen35.wgsl::lane_phys`: compact row `i` is the `i`-th set
/// bit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct LaneMask(u32);

impl LaneMask {
  /// The mask of the active `slots`.
  fn from_slots(slots: &[Option<lanes::ActiveLane>]) -> Self {
    assert!(slots.len() <= MAX_LANES, "qwen35 lane map supports at most {MAX_LANES} lanes");
    Self(lanes::active_mask(slots))
  }

  /// The mask of `len` consecutive lanes, which a direct dispatch uses.
  fn identity(len: usize) -> Self {
    assert!(len <= MAX_LANES, "qwen35 lane map supports at most {MAX_LANES} lanes");
    Self(((1u64 << len) - 1) as u32)
  }

  #[cfg(test)]
  fn from_lanes(lanes: &[usize]) -> Self {
    Self(crate::gpu::pack_lane_mask(lanes))
  }

  fn len(self) -> usize {
    self.0.count_ones() as usize
  }

  /// Bits of the compact rows `0..len`.
  fn compact_mask(self) -> u32 {
    ((1u64 << self.len()) - 1) as u32
  }

  /// Bits of the physical lanes the map covers.
  fn physical_mask(self) -> u32 {
    self.0
  }

  fn for_each_lane(self, mut f: impl FnMut(usize, usize)) {
    let mut m = self.0;
    let mut row = 0usize;
    while m != 0 {
      let lane = m.trailing_zeros() as usize;
      f(row, lane);
      m &= m - 1;
      row += 1;
    }
  }
}

/// Lanes batched decode may run: capped by both `max_lanes` (clamped to `1..=MAX_LANES`) and the
/// adapter's dedicated VRAM tier (8 lanes up to 11 GiB, unknown, or uncertain, then 12/16/24/32 at
/// 12/16/24/32 GiB).
fn batch_lanes(vram: crate::gpu::Vram, max_lanes: usize) -> usize {
  let gib = match vram {
    crate::gpu::Vram::Known(b) => b >> 30,
    crate::gpu::Vram::AtMost(_) | crate::gpu::Vram::Unknown => 0,
  };
  let vram_cap = match gib {
    12..=15 => 12,
    16..=23 => 16,
    24..=31 => 24,
    32.. => 32,
    _ => 8,
  };
  max_lanes.clamp(1, MAX_LANES).min(vram_cap)
}

/// Shrinks `lanes` so every packed-prefill buffer (`r * max_row_elems`, `r` rounded up to 64) and
/// every per-lane buffer (`lanes * max_lane_elems`) fits within `max_binding_bytes`. Stops at `1`
/// without validating whether a single lane alone exceeds `max_binding_bytes`.
fn cap_lanes_for_binding(
  lens_desc: &[usize],
  mut lanes: usize,
  max_row_elems: usize,
  max_lane_elems: usize,
  max_binding_bytes: u64,
) -> usize {
  let max_elems = (max_binding_bytes / 4) as usize;
  while lanes > 1 {
    let need_rows_sum: usize = lens_desc.iter().take(lanes).sum();
    let r = need_rows_sum.max(lanes).next_multiple_of(64);
    let rows_ok = r.checked_mul(max_row_elems).is_some_and(|n| n <= max_elems);
    let lanes_ok = lanes.checked_mul(max_lane_elems).is_some_and(|n| n <= max_elems);
    if rows_ok && lanes_ok {
      break;
    }
    lanes -= 1;
  }
  lanes
}

/// Speculative decode steps recorded past a readback: the work of one submission grows with the
/// lane count, so fewer steps are recorded as lanes grow (four at 8, two at 12-16, one from 17).
/// A non-discrete or DX12 adapter, where Windows' ~2 s display watchdog can reset a long
/// submission, keeps one step past 8 lanes.
fn decode_ahead(lanes: usize, slow: bool) -> usize {
  if slow && lanes > 8 {
    return 1;
  }
  (32 / lanes.max(1)).clamp(1, 4)
}

impl GpuModel {
  pub fn load(gpu: &Gpu, g: &Gguf, cfg: Config) -> Result<Self> {
    let (d, f) = (cfg.d, cfg.d_ff);
    let channels = |name: &str| gpu.channels(&g.tensor(name, &[d])?.to_f32()?, &vec![0.0; d]);
    let layer = |i: usize| {
      let w = |n: &str, dims: &[usize]| g.tensor(&format!("blk.{i}.{n}"), dims);
      let norm_attn = channels(&format!("blk.{i}.attn_norm.weight"))?;
      let is_r = cfg.recurrent[i];
      let state_idx = cfg.recurrent[..i].iter().filter(|&&r| r == is_r).count();
      let kind = if is_r {
        let qkvz = gpu.linear_grouped(&[
          w("attn_qkv.weight", &[d, cfg.conv_dim()])?,
          w("attn_gate.weight", &[d, cfg.val_dim()])?,
          w("ssm_alpha.weight", &[d, cfg.num_v_heads])?,
          w("ssm_beta.weight", &[d, cfg.num_v_heads])?,
        ])?;
        let conv_w =
          gpu.upload(&w("ssm_conv1d.weight", &[cfg.conv_k, cfg.conv_dim()])?.to_f32()?)?;
        let dt_a_data = [
          w("ssm_dt.bias", &[cfg.num_v_heads])?.to_f32()?,
          w("ssm_a", &[cfg.num_v_heads])?.to_f32()?,
        ]
        .concat();
        let dt_a = gpu.upload(&dt_a_data)?;
        let ssm_norm = gpu.upload(&w("ssm_norm.weight", &[cfg.head_k_dim])?.to_f32()?)?;
        let ssm_out = gpu.linear(&[w("ssm_out.weight", &[cfg.val_dim(), d])?], &[])?;
        GpuLayerKind::Recurrent(Box::new(GpuRecurrent {
          state_idx,
          qkvz,
          conv_w,
          dt_a,
          ssm_norm,
          ssm_out,
        }))
      } else {
        let qkv = gpu.linear_grouped(&[
          w("attn_q.weight", &[d, cfg.attn_q_total()])?,
          w("attn_k.weight", &[d, cfg.attn_kv_dim()])?,
          w("attn_v.weight", &[d, cfg.attn_kv_dim()])?,
        ])?;
        let heads_data = [
          w("attn_q_norm.weight", &[cfg.hd])?.to_f32()?,
          w("attn_k_norm.weight", &[cfg.hd])?.to_f32()?,
        ]
        .concat();
        let heads = gpu.upload(&heads_data)?;
        let out = gpu.linear(&[w("attn_output.weight", &[cfg.attn_q_dim(), d])?], &[])?;
        GpuLayerKind::FullAttn(Box::new(GpuFullAttn { state_idx, qkv, heads, out }))
      };
      let norm_ffn = channels(&format!("blk.{i}.post_attention_norm.weight"))?;
      let up =
        gpu.linear_interleaved(&w("ffn_up.weight", &[d, f])?, &w("ffn_gate.weight", &[d, f])?)?;
      let down = gpu.linear(&[w("ffn_down.weight", &[f, d])?], &[])?;
      Ok(GpuLayer { norm_attn, kind, norm_ffn, up, down })
    };
    let (layers, embed, lm_head) = std::thread::scope(|s| {
      let layers = s.spawn(|| parallel(cfg.layers, layer));
      let embed = gpu.linear(&[g.tensor("token_embd.weight", &[d, cfg.vocab_size])?], &[]);
      let lm_head = if g.dims("output.weight").is_ok() {
        Some(gpu.linear(&[g.tensor("output.weight", &[d, cfg.vocab_size])?], &[]))
      } else {
        None
      };
      let lm_head = lm_head.transpose()?;
      Ok::<_, crate::Error>((layers.join().unwrap()?, embed?, lm_head))
    })?;
    let norm = channels("output_norm.weight")?;

    let mut qkvz_stride = cfg.qkvz_dim() + 2 * cfg.num_v_heads;
    let mut attn_qkv_stride = cfg.attn_qkv_stride();
    let mut qkv_scratch_width = 0usize;
    for l in &layers {
      match &l.kind {
        GpuLayerKind::Recurrent(r) => {
          qkvz_stride = r.qkvz.width();
          qkv_scratch_width = qkv_scratch_width.max(r.qkvz.scratch_width());
        }
        GpuLayerKind::FullAttn(a) => {
          attn_qkv_stride = a.qkv.width();
          qkv_scratch_width = qkv_scratch_width.max(a.qkv.scratch_width());
        }
      }
    }
    Ok(Self {
      cfg,
      layers,
      norm,
      embed,
      lm_head,
      qkvz_stride,
      attn_qkv_stride,
      qkv_scratch_width,
      batch_cache: Mutex::new(None),
    })
  }

  pub fn buffers(&self, gpu: &Gpu, rows: usize, cols: usize, table: &[f32]) -> GpuBuffers {
    let c = &self.cfg;
    let r = rows.next_multiple_of(64);
    let part_len = attend_len(cols, c.heads, c.hd);
    let part_len = (rows * part_len).min(PART).max(part_len);
    let rope = gpu.buffer(cols * c.rope_dim);
    gpu.write(&rope, &table[..cols * c.rope_dim]);
    let head = self.lm_head.as_ref().unwrap_or(&self.embed);
    let qkv_stride = self.qkvz_stride.max(self.attn_qkv_stride);
    let att_dim = c.val_dim().max(c.attn_q_dim());
    let n_recr = c.recurrent.iter().filter(|&&is_r| is_r).count();
    let n_kv = c.layers - n_recr;
    let recr = (0..n_recr)
      .map(|_| {
        (
          gpu.buffer(c.conv_dim() * (c.conv_k - 1)),
          gpu.buffer(c.num_v_heads * c.head_k_dim * c.head_k_dim),
        )
      })
      .collect();
    let kv = (0..n_kv).map(|_| gpu.buffer(cols * c.attn_kv_dim())).collect();
    GpuBuffers {
      cols,
      rows,
      x: gpu.buffer(r * c.d),
      y: gpu.buffer(r * c.d),
      qkvz: gpu.buffer(r * qkv_stride),
      qkv_scratch: gpu.buffer((r * self.qkv_scratch_width).max(1)),
      qkv_conv: gpu.buffer(r * c.conv_dim()),
      att: gpu.buffer(r * att_dim),
      h: gpu.buffer(r * 2 * c.d_ff),
      f: gpu.buffer(r * c.d_ff),
      part: gpu.buffer(part_len),
      part_len,
      logits: gpu.buffer(head.width()),
      zeros: gpu.buffer(c.d),
      rope,
      recr,
      kv,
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
  }

  pub fn record_rows(&self, p: &mut Pass, b: &GpuBuffers, rows: usize, pos: usize) {
    let c = &self.cfg;
    p.layers_range(self.layers.len(), |p, li| {
      let l = &self.layers[li];
      p.rms_norm(&b.x, &l.norm_attn, &b.y, None, rows, c.d, c.rms_eps);
      match &l.kind {
        GpuLayerKind::Recurrent(r) => {
          let (conv_state, ssm_state) = &b.recr[r.state_idx];
          let ba_off = c.qkvz_dim();
          p.gemm_stacked(
            &b.y,
            &r.qkvz,
            &b.qkvz,
            self.qkvz_stride,
            &b.qkv_scratch,
            rows,
            Epilogue::Bias,
          );
          p.q35_conv_silu(
            &b.qkvz,
            &r.conv_w,
            conv_state,
            &b.qkv_conv,
            rows,
            c.conv_dim(),
            c.conv_k,
            self.qkvz_stride,
          );
          p.q35_gdn_prep_at(
            &b.qkv_conv,
            &b.qkvz,
            &r.dt_a,
            rows,
            [c.conv_dim(), c.num_k_heads, c.head_k_dim, c.num_v_heads, self.qkvz_stride, ba_off],
            c.rms_eps,
          );
          p.q35_gdn_recur_at(
            &b.qkv_conv,
            &b.qkvz,
            ssm_state,
            &b.att,
            rows,
            [c.conv_dim(), c.num_k_heads, c.head_k_dim, c.num_v_heads, self.qkvz_stride, ba_off],
            0,
            0,
            false,
          );
          p.q35_norm_gated(
            &b.att,
            &b.qkvz,
            &r.ssm_norm,
            rows,
            [c.num_v_heads, c.head_k_dim, self.qkvz_stride, c.conv_dim()],
            c.rms_eps,
          );
          p.gemm(&b.att, &r.ssm_out, &b.x, rows, Epilogue::Residual(1.0));
        }
        GpuLayerKind::FullAttn(a) => {
          let cache = &b.kv[a.state_idx];
          p.gemm_stacked(
            &b.y,
            &a.qkv,
            &b.qkvz,
            self.attn_qkv_stride,
            &b.qkv_scratch,
            rows,
            Epilogue::Bias,
          );
          p.q35_attn_prep(
            &b.qkvz,
            &a.heads,
            &b.rope,
            cache,
            rows,
            [c.heads, c.kv_heads, c.hd, c.rope_dim, b.cols, pos, self.attn_qkv_stride],
            c.rms_eps,
          );
          let group = c.heads / c.kv_heads;
          p.q35_attend_gated(
            &b.qkvz,
            cache,
            (&b.part, b.part_len),
            &b.att,
            [pos + rows, b.cols],
            [rows, self.attn_qkv_stride],
            [c.heads, c.hd, group],
          );
          p.gemm(&b.att, &a.out, &b.x, rows, Epilogue::Residual(1.0));
        }
      }
      p.rms_norm(&b.x, &l.norm_ffn, &b.y, None, rows, c.d, c.rms_eps);
      p.gemm(&b.y, &l.up, &b.h, rows, Epilogue::Bias);
      p.swiglu_rows_layout(&b.h, &b.f, rows, c.d_ff, true);
      p.gemm(&b.f, &l.down, &b.x, rows, Epilogue::Residual(1.0));
      &b.x
    });
  }

  pub fn record_step(&self, p: &mut Pass, b: &GpuBuffers, token: (&Buffer, usize), pos: usize) {
    let c = &self.cfg;
    p.embed(&self.embed, &b.zeros, &b.x, token, 0);
    for l in &self.layers {
      match &l.kind {
        GpuLayerKind::Recurrent(r) => {
          let (conv_state, ssm_state) = &b.recr[r.state_idx];
          let ba_off = c.qkvz_dim();
          p.gemv_rms_stacked(&b.x, &l.norm_attn, &r.qkvz, &b.qkvz, c.rms_eps);
          p.q35_conv_silu(
            &b.qkvz,
            &r.conv_w,
            conv_state,
            &b.qkv_conv,
            1,
            c.conv_dim(),
            c.conv_k,
            self.qkvz_stride,
          );
          p.q35_gdn_prep_at(
            &b.qkv_conv,
            &b.qkvz,
            &r.dt_a,
            1,
            [c.conv_dim(), c.num_k_heads, c.head_k_dim, c.num_v_heads, self.qkvz_stride, ba_off],
            c.rms_eps,
          );
          p.q35_gdn_recur_at(
            &b.qkv_conv,
            &b.qkvz,
            ssm_state,
            &b.att,
            1,
            [c.conv_dim(), c.num_k_heads, c.head_k_dim, c.num_v_heads, self.qkvz_stride, ba_off],
            0,
            0,
            false,
          );
          p.q35_norm_gated(
            &b.att,
            &b.qkvz,
            &r.ssm_norm,
            1,
            [c.num_v_heads, c.head_k_dim, self.qkvz_stride, c.conv_dim()],
            c.rms_eps,
          );
          p.gemv(&b.att, &r.ssm_out, &b.x, Epilogue::Residual(1.0), 0);
        }
        GpuLayerKind::FullAttn(a) => {
          let cache = &b.kv[a.state_idx];
          p.gemv_rms_stacked(&b.x, &l.norm_attn, &a.qkv, &b.qkvz, c.rms_eps);
          p.q35_attn_prep(
            &b.qkvz,
            &a.heads,
            &b.rope,
            cache,
            1,
            [c.heads, c.kv_heads, c.hd, c.rope_dim, b.cols, pos, self.attn_qkv_stride],
            c.rms_eps,
          );
          let group = c.heads / c.kv_heads;
          p.q35_attend_gated(
            &b.qkvz,
            cache,
            (&b.part, b.part_len),
            &b.att,
            [pos + 1, b.cols],
            [1, self.attn_qkv_stride],
            [c.heads, c.hd, group],
          );
          p.gemv(&b.att, &a.out, &b.x, Epilogue::Residual(1.0), 0);
        }
      }
      p.gemv_rms(&b.x, &l.norm_ffn, &l.up, &b.f, c.rms_eps, true, 0);
      p.gemv(&b.f, &l.down, &b.x, Epilogue::Residual(1.0), 0);
    }
    p.rms_norm(&b.x, &self.norm, &b.y, None, 1, c.d, c.rms_eps);
    let head = self.lm_head.as_ref().unwrap_or(&self.embed);
    p.gemv(&b.y, head, &b.logits, Epilogue::Bias, 0);
  }

  /// Allocates flat per-lane state buffers for batched single-step decode across `batch` lanes.
  #[cfg(test)]
  pub fn batch_buffers(
    &self,
    gpu: &Gpu,
    batch: usize,
    cols: usize,
    table: &[f32],
  ) -> GpuBatchBuffers {
    self.batch_buffers_for(gpu, batch, batch, cols, table)
  }

  /// Allocates flat per-lane state buffers sized for both packed prefill (`rows` flattened rows)
  /// and batched single-step decode across `batch` lanes.
  pub fn batch_buffers_for(
    &self,
    gpu: &Gpu,
    batch: usize,
    rows: usize,
    cols: usize,
    table: &[f32],
  ) -> GpuBatchBuffers {
    assert!((1..=32).contains(&batch), "qwen35 batch size must be in 1..=32");
    let c = &self.cfg;
    let min_rows = rows.max(batch);
    let r = min_rows.next_multiple_of(64);
    let one_part = attend_len(cols, c.heads, c.hd);
    let part_len = (min_rows * one_part).min(PART).max(batch * one_part);
    let rope = gpu.buffer(cols * c.rope_dim);
    gpu.write(&rope, &table[..cols * c.rope_dim]);
    let head = self.lm_head.as_ref().unwrap_or(&self.embed);
    let qkv_stride = self.qkvz_stride.max(self.attn_qkv_stride);
    let att_dim = c.val_dim().max(c.attn_q_dim());
    let n_recr = c.recurrent.iter().filter(|&&is_r| is_r).count();
    let n_kv = c.layers - n_recr;
    let recr = (0..n_recr)
      .map(|_| {
        (
          gpu.buffer(batch * c.conv_dim() * (c.conv_k - 1)),
          gpu.buffer(batch * c.num_v_heads * c.head_k_dim * c.head_k_dim),
        )
      })
      .collect();
    let kv = (0..n_kv).map(|_| gpu.buffer(batch * cols * c.kv_heads * c.hd)).collect();
    GpuBatchBuffers {
      batch,
      rows: min_rows,
      cols,
      x: gpu.buffer(r * c.d),
      y: gpu.buffer(r * c.d),
      qkvz: gpu.buffer(r * qkv_stride),
      qkv_scratch: gpu.buffer((r * self.qkv_scratch_width).max(1)),
      qkv_conv: gpu.buffer(r * c.conv_dim()),
      att: gpu.buffer(r * att_dim),
      h: gpu.buffer(r * 2 * c.d_ff),
      f: gpu.buffer(r * c.d_ff),
      part: gpu.buffer(part_len),
      part_len,
      logits: gpu.buffer(batch * head.width()),
      argmax_scratch: gpu.buffer(batch * crate::gpu::Q35_ARGMAX_PARTS * 2),
      zeros: gpu.buffer(c.d),
      rope,
      recr,
      kv,
    }
  }

  /// Copies a single-lane prefill's recurrent and KV state into `lane` of `dst`.
  #[cfg(test)]
  pub fn record_copy_lane_state<'b>(
    &self,
    p: &mut Pass,
    src: &GpuBuffers,
    dst: &'b GpuBatchBuffers,
    lane: usize,
  ) -> &'b Buffer {
    assert_eq!(src.cols, dst.cols, "single and batch KV cols must match");
    assert!(lane < dst.batch);
    let c = &self.cfg;
    let conv_len = c.conv_dim() * (c.conv_k - 1);
    let ssm_len = c.num_v_heads * c.head_k_dim * c.head_k_dim;
    let kv_len = c.kv_heads * c.hd * src.cols;
    let mut last: &Buffer = &dst.x;
    for ((sc, ss), (dc, ds)) in src.recr.iter().zip(&dst.recr) {
      p.q35_copy_u32(sc, 0, dc, lane * conv_len, conv_len);
      p.q35_copy_u32(ss, 0, ds, lane * ssm_len, ssm_len);
      last = ds;
    }
    for (sk, dk) in src.kv.iter().zip(&dst.kv) {
      p.q35_copy_u32(sk, 0, dk, lane * kv_len, kv_len);
      last = dk;
    }
    last
  }

  /// Records one batched decode step for `rows` active rows, mapping compact row `i` to the
  /// `i`-th set bit of `lane_map`, reading input token IDs from `token_ids[token_off..token_off +
  /// rows]`, per-lane positions from `pos_buf`, and writing each active row's argmax token ID into
  /// `out_ids[out_off + i]`.
  #[allow(clippy::too_many_arguments)]
  pub fn record_step_batched_mapped(
    &self,
    p: &mut Pass,
    b: &GpuBatchBuffers,
    rows: usize,
    token_ids: &Buffer,
    token_off: usize,
    pos_buf: &Buffer,
    max_n: usize,
    active_mask: u32,
    lane_map: u32,
    out_ids: &Buffer,
    out_off: usize,
  ) {
    let c = &self.cfg;
    let ba_off = c.qkvz_dim();
    p.embed_rows(&self.embed, &b.zeros, (&b.x, 0), (token_ids, token_off), rows, 0);
    for l in &self.layers {
      match &l.kind {
        GpuLayerKind::Recurrent(r) => {
          let (conv_state, ssm_state) = &b.recr[r.state_idx];
          p.gemv_batch_rms_stacked(
            &b.x,
            &l.norm_attn,
            &r.qkvz,
            &b.qkvz,
            self.qkvz_stride,
            &b.qkv_scratch,
            rows,
            c.rms_eps,
          );
          p.q35_conv_silu_b(
            &b.qkvz,
            &r.conv_w,
            conv_state,
            &b.qkv_conv,
            rows,
            c.conv_dim(),
            c.conv_k,
            self.qkvz_stride,
            active_mask,
            lane_map,
          );
          p.q35_gdn_prep_at(
            &b.qkv_conv,
            &b.qkvz,
            &r.dt_a,
            rows,
            [c.conv_dim(), c.num_k_heads, c.head_k_dim, c.num_v_heads, self.qkvz_stride, ba_off],
            c.rms_eps,
          );
          p.q35_gdn_recur_b(
            &b.qkv_conv,
            &b.qkvz,
            ssm_state,
            &b.att,
            rows,
            [c.conv_dim(), c.num_k_heads, c.head_k_dim, c.num_v_heads, self.qkvz_stride, ba_off],
            active_mask,
            lane_map,
          );
          p.q35_norm_gated(
            &b.att,
            &b.qkvz,
            &r.ssm_norm,
            rows,
            [c.num_v_heads, c.head_k_dim, self.qkvz_stride, c.conv_dim()],
            c.rms_eps,
          );
          p.gemv_batch(&b.att, &r.ssm_out, &b.x, rows, Epilogue::Residual(1.0));
        }
        GpuLayerKind::FullAttn(a) => {
          let cache = &b.kv[a.state_idx];
          p.gemv_batch_rms_stacked(
            &b.x,
            &l.norm_attn,
            &a.qkv,
            &b.qkvz,
            self.attn_qkv_stride,
            &b.qkv_scratch,
            rows,
            c.rms_eps,
          );
          p.q35_attn_prep_b(
            &b.qkvz,
            &a.heads,
            &b.rope,
            cache,
            pos_buf,
            rows,
            [c.heads, c.kv_heads, c.hd, c.rope_dim, b.cols, self.attn_qkv_stride],
            c.rms_eps,
            active_mask,
            lane_map,
          );
          let group = c.heads / c.kv_heads;
          p.q35_attend_gated_b(
            &b.qkvz,
            cache,
            &b.part,
            &b.att,
            pos_buf,
            rows,
            [max_n, b.cols, self.attn_qkv_stride],
            [c.heads, c.hd, group],
            active_mask,
            lane_map,
          );
          p.gemv_batch(&b.att, &a.out, &b.x, rows, Epilogue::Residual(1.0));
        }
      }
      p.gemv_batch_rms(&b.x, &l.norm_ffn, &l.up, &b.f, rows, c.rms_eps, true);
      p.gemv_batch(&b.f, &l.down, &b.x, rows, Epilogue::Residual(1.0));
    }
    p.rms_norm(&b.x, &self.norm, &b.y, None, rows, c.d, c.rms_eps);
    let head = self.lm_head.as_ref().unwrap_or(&self.embed);
    p.gemv_batch(&b.y, head, &b.logits, rows, Epilogue::Bias);
    p.q35_argmax_b(
      &b.logits,
      &b.argmax_scratch,
      out_ids,
      rows,
      c.vocab_size,
      head.width(),
      out_off,
      active_mask,
    );
  }

  /// Uncompacted wrapper used by unit tests.
  #[cfg(test)]
  #[allow(clippy::too_many_arguments)]
  pub fn record_step_batched(
    &self,
    p: &mut Pass,
    b: &GpuBatchBuffers,
    token_ids: &Buffer,
    token_off: usize,
    pos_buf: &Buffer,
    max_n: usize,
    active_mask: u32,
    out_ids: &Buffer,
    out_off: usize,
  ) {
    self.record_step_batched_mapped(
      p,
      b,
      b.batch,
      token_ids,
      token_off,
      pos_buf,
      max_n,
      active_mask,
      LaneMask::identity(b.batch).physical_mask(),
      out_ids,
      out_off,
    );
  }

  /// Records a single packed, lane-isolated prefill across all prompts (`ranges` holds
  /// `(lane, start_row, len)` for non-empty prefixes; `zero_lanes` holds lanes with 0 prefix
  /// tokens that still need zeroed recurrent state). All linear projections, norms, and SwiGLU run
  /// once across `total_rows` while conv/GDN/attention write directly into each lane's batch slot.
  fn record_packed_prefill(
    &self,
    p: &mut Pass,
    b: &GpuBatchBuffers,
    id_buf: &Buffer,
    total_rows: usize,
    ranges: &[(usize, usize, usize)],
    zero_lanes: &[usize],
  ) {
    let c = &self.cfg;
    let conv_len = c.conv_dim() * (c.conv_k - 1);
    let ssm_len = c.num_v_heads * c.head_k_dim * c.head_k_dim;
    if total_rows > 0 {
      p.embed_rows(&self.embed, &b.zeros, (&b.x, 0), (id_buf, 0), total_rows, 0);
    }
    p.layers_range(self.layers.len(), |p, li| {
      let l = &self.layers[li];
      if total_rows == 0 {
        if let GpuLayerKind::Recurrent(r) = &l.kind {
          let (dc, ds) = &b.recr[r.state_idx];
          for &lane in zero_lanes {
            p.zero(dc, lane * conv_len, conv_len);
            p.zero(ds, lane * ssm_len, ssm_len);
          }
        }
        return &b.x;
      }
      p.rms_norm(&b.x, &l.norm_attn, &b.y, None, total_rows, c.d, c.rms_eps);
      match &l.kind {
        GpuLayerKind::Recurrent(r) => {
          let (conv_state, ssm_state) = &b.recr[r.state_idx];
          let ba_off = c.qkvz_dim();
          p.gemm_stacked(
            &b.y,
            &r.qkvz,
            &b.qkvz,
            self.qkvz_stride,
            &b.qkv_scratch,
            total_rows,
            Epilogue::Bias,
          );
          for &lane in zero_lanes {
            p.zero(conv_state, lane * conv_len, conv_len);
            p.zero(ssm_state, lane * ssm_len, ssm_len);
          }
          for &(lane, start, len) in ranges {
            p.q35_conv_silu_at(
              &b.qkvz,
              &r.conv_w,
              conv_state,
              &b.qkv_conv,
              len,
              c.conv_dim(),
              c.conv_k,
              self.qkvz_stride,
              start,
              lane * conv_len,
              true,
            );
          }
          p.q35_gdn_prep_at(
            &b.qkv_conv,
            &b.qkvz,
            &r.dt_a,
            total_rows,
            [c.conv_dim(), c.num_k_heads, c.head_k_dim, c.num_v_heads, self.qkvz_stride, ba_off],
            c.rms_eps,
          );
          for &(lane, start, len) in ranges {
            p.q35_gdn_recur_at(
              &b.qkv_conv,
              &b.qkvz,
              ssm_state,
              &b.att,
              len,
              [c.conv_dim(), c.num_k_heads, c.head_k_dim, c.num_v_heads, self.qkvz_stride, ba_off],
              start,
              lane,
              true,
            );
          }
          p.q35_norm_gated(
            &b.att,
            &b.qkvz,
            &r.ssm_norm,
            total_rows,
            [c.num_v_heads, c.head_k_dim, self.qkvz_stride, c.conv_dim()],
            c.rms_eps,
          );
          p.gemm(&b.att, &r.ssm_out, &b.x, total_rows, Epilogue::Residual(1.0));
        }
        GpuLayerKind::FullAttn(a) => {
          let cache = &b.kv[a.state_idx];
          let group = c.heads / c.kv_heads;
          p.gemm_stacked(
            &b.y,
            &a.qkv,
            &b.qkvz,
            self.attn_qkv_stride,
            &b.qkv_scratch,
            total_rows,
            Epilogue::Bias,
          );
          for &(lane, start, len) in ranges {
            p.q35_attn_prep_at(
              &b.qkvz,
              &a.heads,
              &b.rope,
              cache,
              len,
              [c.heads, c.kv_heads, c.hd, c.rope_dim, b.cols, 0, self.attn_qkv_stride],
              c.rms_eps,
              start,
              lane,
            );
            p.q35_attend_gated_at(
              &b.qkvz,
              cache,
              (&b.part, b.part_len),
              &b.att,
              [len, b.cols],
              [len, self.attn_qkv_stride],
              [c.heads, c.hd, group],
              start,
              lane,
            );
          }
          p.gemm(&b.att, &a.out, &b.x, total_rows, Epilogue::Residual(1.0));
        }
      }
      p.rms_norm(&b.x, &l.norm_ffn, &b.y, None, total_rows, c.d, c.rms_eps);
      p.gemm(&b.y, &l.up, &b.h, total_rows, Epilogue::Bias);
      p.swiglu_rows_layout(&b.h, &b.f, total_rows, c.d_ff, true);
      p.gemm(&b.f, &l.down, &b.x, total_rows, Epilogue::Residual(1.0));
      &b.x
    });
  }

  /// Generates up to `max_new` tokens for up to 32 independent prompts in parallel on GPU.
  ///
  /// All prompts are prefilled together in one packed, lane-isolated pass directly into the flat
  /// batch state/KV buffers (reading quantized weights once instead of once per prompt), then
  /// decoded step-by-step in lockstep with independent per-lane EOS stopping.
  pub fn generate_batch(
    &self,
    gpu: &Gpu,
    prompts: &[&[u32]],
    max_new: usize,
    is_stop: impl Fn(u32) -> bool,
    table: &[f32],
  ) -> Result<Vec<Vec<u32>>> {
    let caps = vec![max_new; prompts.len()];
    let max_lanes = prompts.len().clamp(1, 32);
    self.generate_batch_stream(gpu, prompts, &caps, max_lanes, is_stop, table)
  }

  #[allow(clippy::too_many_arguments)]
  fn refill_lanes(
    &self,
    gpu: &Gpu,
    batched: &GpuBatchBuffers,
    id_buf: &Buffer,
    read_pre: &Buffer,
    pre_groups: &mut Groups,
    prompts: &[&[u32]],
    max_new_per_prompt: &[usize],
    order: &[usize],
    next_sched: &mut usize,
    cols: usize,
    slots: &mut [Option<lanes::ActiveLane>],
    fill_ranges: &mut Vec<(usize, usize, usize)>,
    fill_zero: &mut Vec<usize>,
    fill_ids: &mut Vec<f32>,
  ) -> Result<bool> {
    fill_ranges.clear();
    fill_zero.clear();
    fill_ids.clear();
    let mut refilled = false;
    for (lane, slot) in slots.iter_mut().enumerate() {
      if slot.is_some() {
        continue;
      }
      while *next_sched < order.len() {
        let oi = order[*next_sched];
        *next_sched += 1;
        let prompt = prompts[oi];
        let limit = max_new_per_prompt[oi].min(cols.saturating_sub(prompt.len()));
        if prompt.is_empty() || prompt.len() >= cols || limit == 0 {
          continue;
        }
        let last_slot = prompt.len() - 1;
        if last_slot > 0 {
          let start = fill_ids.len();
          fill_ids.extend(prompt[..last_slot].iter().map(|&id| f32::from_bits(id)));
          fill_ranges.push((lane, start, last_slot));
        } else {
          fill_zero.push(lane);
        }
        *slot =
          Some(lanes::ActiveLane { item: oi, cur_tok: prompt[last_slot], pos: last_slot, limit });
        refilled = true;
        break;
      }
    }
    if refilled {
      let total_rows = fill_ids.len();
      if !fill_ids.is_empty() {
        gpu.write(id_buf, fill_ids);
      }
      let mark = if total_rows > 0 {
        &batched.x
      } else {
        batched.recr.last().map(|(_, s)| s).unwrap_or(&batched.x)
      };
      let _ = gpu.run(pre_groups, mark, read_pre, 1, |pass| {
        self.record_packed_prefill(pass, batched, id_buf, total_rows, fill_ranges, fill_zero);
      })?;
    }
    Ok(refilled)
  }

  /// Generates tokens for independent prompts with per-prompt caps and continuous slot refill.
  ///
  /// Prompts are scheduled longest-first (tie-break by original index). Up to `max_lanes`
  /// physical lanes run in parallel: `max_lanes` is clamped to `1..=32` and further capped by the
  /// adapter's dedicated VRAM tier ([`batch_lanes`]) and storage-buffer binding limit
  /// ([`cap_lanes_for_binding`]). When a lane finishes (EOS, cap, or repetition loop) its slot is
  /// refilled with the next pending prompt in one packed prefill pass without touching active
  /// lanes' recurrent/KV state. Results are returned in original caller order.
  pub fn generate_batch_stream(
    &self,
    gpu: &Gpu,
    prompts: &[&[u32]],
    max_new_per_prompt: &[usize],
    max_lanes: usize,
    is_stop: impl Fn(u32) -> bool,
    table: &[f32],
  ) -> Result<Vec<Vec<u32>>> {
    assert_eq!(prompts.len(), max_new_per_prompt.len());
    let n_prompts = prompts.len();
    if n_prompts == 0 {
      return Ok(Vec::new());
    }
    if prompts.iter().all(|p| p.is_empty()) && max_new_per_prompt.iter().all(|&m| m == 0) {
      return Ok(vec![Vec::new(); n_prompts]);
    }

    let max_need = prompts
      .iter()
      .zip(max_new_per_prompt.iter())
      .map(|(p, &m)| p.len().saturating_add(m))
      .max()
      .unwrap_or(0);
    if max_need == 0 {
      return Ok(vec![Vec::new(); n_prompts]);
    }
    let cols = max_need.min(table.len() / self.cfg.rope_dim);
    if cols == 0 {
      return Ok(vec![Vec::new(); n_prompts]);
    }

    let keys: Vec<usize> = prompts.iter().map(|p| p.len()).collect();
    let order: Vec<usize> = lanes::plan_lpt(&keys, n_prompts).into_iter().flatten().collect();

    // Sum of the `lanes` longest prompt lengths so any refill batch fits in id_buf / batched rows.
    let mut lens = keys;
    lens.sort_unstable_by(|a, b| b.cmp(a));
    let c = &self.cfg;
    let qkv_stride = self.qkvz_stride.max(self.attn_qkv_stride);
    let att_dim = c.val_dim().max(c.attn_q_dim());
    let head = self.lm_head.as_ref().unwrap_or(&self.embed);
    let max_row_elems =
      (2 * c.d_ff).max(qkv_stride).max(self.qkv_scratch_width).max(att_dim).max(c.d);
    let one_part = attend_len(cols, c.heads, c.hd);
    let max_lane_elems = (cols * c.kv_heads * c.hd)
      .max(c.conv_dim() * (c.conv_k - 1))
      .max(c.num_v_heads * c.head_k_dim * c.head_k_dim)
      .max(head.width())
      .max(one_part);
    let lanes = n_prompts.min(batch_lanes(gpu.vram_bytes(), max_lanes)).max(1);
    let lanes = cap_lanes_for_binding(
      &lens,
      lanes,
      max_row_elems,
      max_lane_elems,
      gpu.max_storage_binding_bytes(),
    );
    let need_rows_sum: usize = lens.iter().take(lanes).sum();
    let need_rows = need_rows_sum.max(lanes);

    let cached_batch = self.batch_cache.lock().unwrap_or_else(PoisonError::into_inner).take();
    let batched = match cached_batch {
      Some(b) if b.batch == lanes && b.cols >= cols && b.rows >= need_rows => b,
      _ => self.batch_buffers_for(gpu, lanes, need_rows, cols, table),
    };
    let id_buf = gpu.buffer(need_rows.max(1));
    let read_pre = gpu.readback(1);

    let mut out: Vec<Vec<u32>> = vec![Vec::new(); n_prompts];
    let mut slots: Vec<Option<lanes::ActiveLane>> = vec![None; lanes];
    let mut next_sched: usize = 0;

    let mut fill_ranges: Vec<(usize, usize, usize)> = Vec::new();
    let mut fill_zero: Vec<usize> = Vec::new();
    let mut fill_ids: Vec<f32> = Vec::new();
    let mut pre_groups = Groups::new();

    // Initial fill.
    self.refill_lanes(
      gpu,
      &batched,
      &id_buf,
      &read_pre,
      &mut pre_groups,
      prompts,
      max_new_per_prompt,
      &order,
      &mut next_sched,
      cols,
      &mut slots,
      &mut fill_ranges,
      &mut fill_zero,
      &mut fill_ids,
    )?;

    let slow = gpu.info().kind != DeviceKind::DiscreteGpu || gpu.info().api == Api::Dx12;
    let ahead = decode_ahead(lanes, slow);
    let out_bufs = [gpu.buffer((ahead + 1) * lanes), gpu.buffer((ahead + 1) * lanes)];
    let pos_bufs = [gpu.buffer(lanes), gpu.buffer(lanes)];
    let read_buf = gpu.readback((ahead + 1) * lanes);
    let mut fresh_groups = [Groups::new(), Groups::new()];
    let mut spec_groups = [Groups::new(), Groups::new()];
    let mut tok_bits = vec![0.0f32; lanes];
    let mut pos_bits = vec![0.0f32; lanes];
    let mut ping = 0usize;

    struct Pending {
      rec: crate::gpu::Recorded,
      n: usize,
      max_pos: usize,
      map: LaneMask,
      ping: usize,
    }
    let mut pending: Option<Pending> = None;

    let batch_budget = |slots: &[Option<lanes::ActiveLane>], out: &[Vec<u32>], after: usize| {
      slots
        .iter()
        .filter_map(|&s| s)
        .map(|st| {
          let rem = st.limit.saturating_sub(out[st.item].len() + after);
          let room = cols.saturating_sub(st.pos + after);
          rem.min(room)
        })
        .min()
        .map_or(0, |m| ahead.min(m))
    };

    loop {
      let cur_mask = lanes::active_mask(&slots);
      if cur_mask == 0 {
        let refilled = self.refill_lanes(
          gpu,
          &batched,
          &id_buf,
          &read_pre,
          &mut pre_groups,
          prompts,
          max_new_per_prompt,
          &order,
          &mut next_sched,
          cols,
          &mut slots,
          &mut fill_ranges,
          &mut fill_zero,
          &mut fill_ids,
        )?;
        pending = None;
        if refilled {
          continue;
        }
        break;
      }

      let (rec, cur_n, map, cur_ping) = if let Some(p) = pending.take() {
        (p.rec, p.n, p.map, p.ping)
      } else {
        let n = batch_budget(&slots, &out, 0);
        if n == 0 {
          for slot in &mut slots {
            if let Some(st) = *slot
              && (out[st.item].len() >= st.limit || st.pos >= cols)
            {
              *slot = None;
            }
          }
          continue;
        }
        let map = LaneMask::from_slots(&slots);
        let mut max_pos = 0usize;
        for (lane, &slot) in slots.iter().enumerate() {
          pos_bits[lane] = slot.map_or(0.0, |st| f32::from_bits(st.pos as u32));
        }
        map.for_each_lane(|col, lane| {
          if let Some(st) = slots[lane] {
            tok_bits[col] = f32::from_bits(st.cur_tok);
            max_pos = max_pos.max(st.pos);
          }
        });
        let rows = map.len();
        let step_mask = map.compact_mask();
        let rec_mask = map.physical_mask();
        gpu.write(&out_bufs[ping], &tok_bits[..rows]);
        gpu.write(&pos_bufs[ping], &pos_bits);
        let rec =
          gpu.record(&mut fresh_groups[ping], &out_bufs[ping], &read_buf, (n + 1) * rows, |pass| {
            for k in 0..n {
              let max_n = max_pos + 1 + k;
              self.record_step_batched_mapped(
                pass,
                &batched,
                rows,
                &out_bufs[ping],
                k * rows,
                &pos_bufs[ping],
                max_n,
                step_mask,
                rec_mask,
                &out_bufs[ping],
                (k + 1) * rows,
              );
              pass.q35_inc_pos(&pos_bufs[ping], lanes, rec_mask);
            }
          });
        (rec, n, map, ping)
      };

      let rows = map.len();
      let step_mask = map.compact_mask();
      let rec_mask = map.physical_mask();

      let mut next: Option<Pending> = None;
      let got = gpu.finish(rec, &read_buf, || {
        // Speculatively record next batch assuming no lane stops and full budget.
        let next_n = batch_budget(&slots, &out, cur_n);
        if next_n == 0 {
          return;
        }
        let mut next_max_pos = 0usize;
        for (lane, &slot) in slots.iter().enumerate() {
          match slot {
            Some(st) => {
              let pos_after = st.pos + cur_n;
              next_max_pos = next_max_pos.max(pos_after);
              pos_bits[lane] = f32::from_bits(pos_after as u32);
            }
            None => pos_bits[lane] = 0.0,
          }
        }
        let next_ping = 1 - cur_ping;
        gpu.write(&pos_bufs[next_ping], &pos_bits);
        let rec2 = gpu.record(
          &mut spec_groups[next_ping],
          &out_bufs[next_ping],
          &read_buf,
          (next_n + 1) * rows,
          |pass| {
            pass.q35_copy_u32(&out_bufs[cur_ping], cur_n * rows, &out_bufs[next_ping], 0, rows);
            for k in 0..next_n {
              let max_n = next_max_pos + 1 + k;
              self.record_step_batched_mapped(
                pass,
                &batched,
                rows,
                &out_bufs[next_ping],
                k * rows,
                &pos_bufs[next_ping],
                max_n,
                step_mask,
                rec_mask,
                &out_bufs[next_ping],
                (k + 1) * rows,
              );
              pass.q35_inc_pos(&pos_bufs[next_ping], lanes, rec_mask);
            }
          },
        );
        next = Some(Pending { rec: rec2, n: next_n, max_pos: next_max_pos, map, ping: next_ping });
      })?;

      let mut stopped_any = false;
      for k in 0..cur_n {
        map.for_each_lane(|col, lane| {
          let Some(mut st) = slots[lane].take() else { return };
          let id = got[(k + 1) * rows + col].to_bits();
          let prev_len = out[st.item].len();
          let keep = lanes::accept_token(&mut out[st.item], id, st.limit, &is_stop);
          if out[st.item].len() > prev_len
            && let Some(trim_to) = lanes::repeat_loop_trim(&out[st.item], 4, 12, 4)
          {
            out[st.item].truncate(trim_to);
            stopped_any = true;
            return;
          }
          if !keep {
            stopped_any = true;
            return;
          }
          st.cur_tok = id;
          st.pos += 1;
          slots[lane] = Some(st);
        });
      }

      // Refill freed lanes.
      let refilled_any = if next_sched < order.len() {
        self.refill_lanes(
          gpu,
          &batched,
          &id_buf,
          &read_pre,
          &mut pre_groups,
          prompts,
          max_new_per_prompt,
          &order,
          &mut next_sched,
          cols,
          &mut slots,
          &mut fill_ranges,
          &mut fill_zero,
          &mut fill_ids,
        )?
      } else {
        false
      };

      let after_mask = lanes::active_mask(&slots);
      if let Some(nr) = next {
        let max_pos2 = slots.iter().filter_map(|&s| s).map(|st| st.pos).max().unwrap_or(0);
        let n2 = batch_budget(&slots, &out, 0);
        if !stopped_any
          && !refilled_any
          && after_mask == nr.map.physical_mask()
          && after_mask != 0
          && n2 == nr.n
          && max_pos2 == nr.max_pos
          && n2 > 0
        {
          ping = nr.ping;
          pending = Some(nr);
        } else {
          drop(nr);
          ping = 1 - cur_ping;
        }
      } else {
        ping = 1 - cur_ping;
      }

      if after_mask == 0 && next_sched >= order.len() {
        break;
      }
    }

    *self.batch_cache.lock().unwrap_or_else(PoisonError::into_inner) = Some(batched);
    Ok(out)
  }
}

#[cfg(test)]
#[path = "qwen35_tests.rs"]
mod tests;
