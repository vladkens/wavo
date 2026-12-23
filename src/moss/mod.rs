// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! MOSS-Transcribe-Diarize 0.9B: Whisper 24-layer audio encoder, 4× temporal merge + `VQAdaptor`
//! MLP bridge (`Linear -> SiLU -> Linear -> LayerNorm(1e-6)`), and Qwen3-0.6B causal LM with
//! interleaved numeric time markers, outputting timestamped speaker-labeled segments parsed by
//! [`parse`].
//!
//! Targets the published Apache-2.0 weights converted to GGUF (MIT converter in
//! `localai-org/moss-transcribe.cpp`):
//! - repo: `mudler/moss-transcribe.cpp-gguf`
//! - revision: `54e4bbd17da3f84adf1c1bcf7791b9b9266f741e`
//! - file: `moss-transcribe-q8_0.gguf` (986881024 bytes, F32 + Q8_0 tensors only)
//! - sha256: `ed6c35d0d527c5d03171c3eb448e2150a42c76a51e3e73aa821e351c3da8307c`

use std::borrow::Cow;
use std::collections::VecDeque;
use std::ops::ControlFlow;
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError, TryLockError};
use std::time::Duration;

use crate::ane::{Backend, Target};
use crate::error::{Error, Result, bail};
use crate::gguf::Gguf;
use crate::gpu::{Buffer, Channels, DeviceKind, Epilogue, Gpu, Groups, Linear, Pass};
use crate::qwen3::lm::{Buffers as LmBuffers, Config as LmConfig, Lm, PrefillLane};
use crate::qwen3::{STOP, TRIM, repeating, trim};
use crate::transformer::{self, Block, Encoder as Blocks, parallel, rope_table};
use crate::whisper::frontend::{Frontend, HOP, N_FFT};
use crate::whisper::tokenizer::{self, Merges, Tokenizer};
use crate::{Device, Piece, Transcript};

pub mod ane;
mod cpu;
pub(crate) mod long;
pub(crate) mod parse;

fn lm_layer_name(i: usize, n: &str) -> String {
  let mapped = match n {
    "norm_attn" => "attn_norm.weight",
    "attn.q" => "attn_q.weight",
    "attn.k" => "attn_k.weight",
    "attn.v" => "attn_v.weight",
    "attn.q_norm" => "attn_q_norm.weight",
    "attn.k_norm" => "attn_k_norm.weight",
    "attn.o" => "attn_o.weight",
    "norm_ffn" => "ffn_norm.weight",
    "ffn.up" => "ffn_up.weight",
    "ffn.gate" => "ffn_gate.weight",
    "ffn.down" => "ffn_down.weight",
    other => other,
  };
  format!("qwen3.blk.{i}.{mapped}")
}

pub(crate) const ARCH: &str = "moss_transcribe_diarize";
/// Maximum single-window length for [`crate::Model::max_audio_ms`] (2 min: 4 encoder chunks).
pub(crate) const WINDOW_MS: u32 = 120_000;
/// Default multi-window length on GPU when audio exceeds [`WINDOW_MS`]: halves per-lane KV so
/// 6–8 windows decode together (~33–40% faster on long episodes/movies and safer on modest VRAM).
pub(crate) const GPU_LONG_WINDOW_MS: u32 = 60_000;
/// Peak amplitude below which a recording is treated as digital silence (~-80 dBFS).
const SILENCE_PEAK: f32 = 1e-4;
/// Maximum consecutive identical `(speaker, text)` segments kept before breaking a decode loop.
const MAX_REPEAT_SEGMENTS: usize = 3;

/// Languages MOSS-Transcribe-Diarize supports and their English names for prompt hints.
const LANGUAGE_NAMES: [(&str, &str); 32] = [
  ("zh", "Chinese"),
  ("en", "English"),
  ("yue", "Cantonese"),
  ("ar", "Arabic"),
  ("de", "German"),
  ("fr", "French"),
  ("es", "Spanish"),
  ("pt", "Portuguese"),
  ("id", "Indonesian"),
  ("it", "Italian"),
  ("ko", "Korean"),
  ("ru", "Russian"),
  ("th", "Thai"),
  ("vi", "Vietnamese"),
  ("ja", "Japanese"),
  ("tr", "Turkish"),
  ("hi", "Hindi"),
  ("ms", "Malay"),
  ("nl", "Dutch"),
  ("sv", "Swedish"),
  ("da", "Danish"),
  ("fi", "Finnish"),
  ("pl", "Polish"),
  ("cs", "Czech"),
  ("fil", "Filipino"),
  ("tl", "Tagalog"),
  ("fa", "Persian"),
  ("el", "Greek"),
  ("ro", "Romanian"),
  ("hu", "Hungarian"),
  ("mk", "Macedonian"),
  ("ur", "Urdu"),
];

pub(crate) const LANGUAGES: [&str; 32] = [
  "zh", "en", "yue", "ar", "de", "fr", "es", "pt", "id", "it", "ko", "ru", "th", "vi", "ja", "tr",
  "hi", "ms", "nl", "sv", "da", "fi", "pl", "cs", "fil", "tl", "fa", "el", "ro", "hu", "mk", "ur",
];

fn language_name(code: &str) -> &str {
  LANGUAGE_NAMES.iter().find(|&&(c, _)| c == code).map_or(code, |&(_, name)| name)
}

/// Decoder steps in one GPU pass, each reading the token chosen by the one before it.
const AHEAD: usize = 8;
/// Decoder steps in one GPU pass when at least [`AHEAD_WIDE_LANES`] lanes run together: a wider
/// pass amortizes the submission and readback over more work, so it pays fewer syncs per token.
const AHEAD_WIDE: usize = 12;
/// Active lanes from which [`AHEAD_WIDE`] is used.
const AHEAD_WIDE_LANES: u32 = 6;

/// Decoder steps to record in one pass for `active` live lanes (a bit per lane).
fn ahead_for(active: u32) -> usize {
  if active.count_ones() >= AHEAD_WIDE_LANES { AHEAD_WIDE } else { AHEAD }
}
/// GPU KV-cache context cap (112 KiB/token => ~1.8 GiB at 16,384 tokens, fits 8 GiB VRAM).
const MAX_GPU_CTX: usize = 16_384;
/// Minimum tokens reserved for generation after the prompt.
const MIN_GEN_RESERVE: usize = 128;
/// Windows decoded together at most: a 16-lane wave runs as two 8-row `gemv_b8` passes.
const MAX_LANES: usize = 16;
/// Bytes of KV cache batched window decoding may use when adapter VRAM is unknown.
const BATCH_KV_BUDGET: usize = 2 << 30;
/// Upper bound on batched KV cache when OS reports >= 16 GiB dedicated VRAM (fits ~14–16 60 s
/// windows together while leaving headroom for weights, encoder and co-resident translation
/// models). Cards at 8 GiB stay at the old 2.5 GiB and 8 lanes.
const MAX_DISCRETE_KV_BUDGET: usize = 5 << 30;
/// Lower bound on batched KV cache for small dedicated GPUs so at least 1–2 windows still run.
const MIN_KV_BUDGET: usize = 512 << 20;
/// KV cap below 16 GiB dedicated VRAM, unchanged from the 8-lane era so 8 GiB cards see no
/// memory change.
const EIGHT_LANE_KV_BUDGET: usize = 2560 << 20;
/// Headroom reserved out of reported dedicated VRAM for weights, encoder, desktop and translator.
const VRAM_RESERVE: u64 = 2560 << 20;

/// Whisper audio encoder dimensions from `mtd.audio.*`.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AudioConfig {
  pub mel_bins: usize,
  pub d_model: usize,
  pub layers: usize,
  pub heads: usize,
  pub ffn: usize,
  pub max_src_pos: usize,
  pub scale_embed: bool,
}

/// VQAdaptor bridge parameters from `mtd.adaptor_*` and `mtd.audio_merge_size`.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct AdaptorConfig {
  pub input_dim: usize,
  pub merge_size: usize,
  pub norm_eps: f32,
}

/// Qwen3 text LM dimensions from `mtd.text.*`.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct TextConfig {
  pub vocab_size: usize,
  pub hidden: usize,
  pub ffn: usize,
  pub layers: usize,
  pub heads: usize,
  pub kv_heads: usize,
  pub head_dim: usize,
  pub rms_eps: f32,
  pub rope_theta: f32,
  pub max_pos: usize,
  pub tied: bool,
}

/// Audio frontend parameters from `mtd.feat.*`.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct FrontendConfig {
  pub sample_rate: usize,
  pub n_fft: usize,
  pub hop: usize,
  pub feature_size: usize,
  pub n_samples: usize,
  pub nb_max_frames: usize,
  pub dither: f32,
}

/// Validated metadata for a `moss_transcribe_diarize` GGUF using `mtd.*` keys.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Config {
  pub audio: AudioConfig,
  pub adaptor: AdaptorConfig,
  pub text: TextConfig,
  pub frontend: FrontendConfig,
  pub audio_token_id: u32,
  pub eos_token_id: u32,
  pub pad_token_id: u32,
  pub audio_tokens_per_second: f32,
  pub time_marker_every_seconds: u32,
  pub enable_time_marker: bool,
  pub digit_token_ids: [u32; 10],
  pub default_max_new_tokens: u32,
  pub default_prompt: String,
}

#[allow(dead_code)]
impl Config {
  /// Reads and validates `mtd.*` metadata from an open GGUF.
  pub fn load(g: &Gguf) -> Result<Self> {
    g.check("general.architecture", &[ARCH])?;
    g.check("mtd.audio.act", &["gelu"])?;
    g.check("mtd.audio.scale_embed", &[false])?;
    g.check("mtd.text.tied", &[true])?;

    let u = |key: &str| g.get::<u32>(key).map(|v| v as usize);
    let audio = AudioConfig {
      mel_bins: u("mtd.audio.mel_bins")?,
      d_model: u("mtd.audio.d_model")?,
      layers: u("mtd.audio.n_layers")?,
      heads: u("mtd.audio.n_heads")?,
      ffn: u("mtd.audio.ffn")?,
      max_src_pos: u("mtd.audio.max_src_pos")?,
      scale_embed: g.get::<bool>("mtd.audio.scale_embed")?,
    };
    let adaptor = AdaptorConfig {
      input_dim: u("mtd.adaptor_input_dim")?,
      merge_size: u("mtd.audio_merge_size")?,
      norm_eps: g.get::<f32>("mtd.adaptor_norm_eps")?,
    };
    let text = TextConfig {
      vocab_size: u("mtd.text.vocab_size")?,
      hidden: u("mtd.text.hidden")?,
      ffn: u("mtd.text.ffn")?,
      layers: u("mtd.text.n_layers")?,
      heads: u("mtd.text.n_heads")?,
      kv_heads: u("mtd.text.n_kv_heads")?,
      head_dim: u("mtd.text.head_dim")?,
      rms_eps: g.get::<f32>("mtd.text.rms_eps")?,
      rope_theta: g.get::<f32>("mtd.text.rope_theta")?,
      max_pos: u("mtd.text.max_pos")?,
      tied: true,
    };
    let frontend = FrontendConfig {
      sample_rate: u("mtd.feat.sr")?,
      n_fft: u("mtd.feat.n_fft")?,
      hop: u("mtd.feat.hop")?,
      feature_size: u("mtd.feat.feature_size")?,
      n_samples: u("mtd.feat.n_samples")?,
      nb_max_frames: u("mtd.feat.nb_max_frames")?,
      dither: g.get::<f32>("mtd.feat.dither")?,
    };

    if frontend.sample_rate != 16_000 || frontend.n_fft != 400 || frontend.hop != 160 {
      bail!(
        "unsupported mtd.feat shape: sr={}, n_fft={}, hop={}",
        frontend.sample_rate,
        frontend.n_fft,
        frontend.hop
      );
    }
    if frontend.n_samples == 0
      || frontend.nb_max_frames == 0
      || frontend.n_samples != frontend.nb_max_frames.saturating_mul(frontend.hop)
    {
      bail!(
        "invalid mtd.feat window: n_samples={}, nb_max_frames={}, hop={}",
        frontend.n_samples,
        frontend.nb_max_frames,
        frontend.hop
      );
    }
    if !frontend.dither.is_finite() || frontend.dither != 0.0 {
      bail!("unsupported mtd.feat.dither: {}", frontend.dither);
    }
    if audio.max_src_pos == 0 || frontend.nb_max_frames != audio.max_src_pos.saturating_mul(2) {
      bail!(
        "mtd.feat.nb_max_frames ({}) does not match 2 * mtd.audio.max_src_pos ({})",
        frontend.nb_max_frames,
        audio.max_src_pos
      );
    }
    if audio.mel_bins == 0 || audio.mel_bins != frontend.feature_size {
      bail!(
        "mtd.audio.mel_bins ({}) does not match mtd.feat.feature_size ({})",
        audio.mel_bins,
        frontend.feature_size
      );
    }
    if audio.d_model == 0
      || !audio.d_model.is_multiple_of(32)
      || audio.heads == 0
      || !audio.d_model.is_multiple_of(audio.heads)
    {
      bail!("unsupported mtd.audio shape: d_model={}, heads={}", audio.d_model, audio.heads);
    }
    if adaptor.merge_size == 0
      || audio.max_src_pos < adaptor.merge_size
      || audio.d_model.checked_mul(adaptor.merge_size) != Some(adaptor.input_dim)
    {
      bail!(
        "mtd.adaptor_input_dim ({}) != d_model * audio_merge_size ({}) or max_src_pos ({}) < merge_size ({})",
        adaptor.input_dim,
        audio.d_model.saturating_mul(adaptor.merge_size),
        audio.max_src_pos,
        adaptor.merge_size
      );
    }
    if !adaptor.norm_eps.is_finite() || adaptor.norm_eps <= 0.0 {
      bail!("invalid mtd.adaptor_norm_eps: {}", adaptor.norm_eps);
    }
    if text.hidden == 0
      || !text.hidden.is_multiple_of(32)
      || text.heads == 0
      || text.kv_heads == 0
      || text.head_dim == 0
      || text.head_dim > 128
      || !text.head_dim.is_multiple_of(2)
      || !text.heads.is_multiple_of(text.kv_heads)
    {
      bail!(
        "unsupported mtd.text shape: hidden={}, heads={}, kv_heads={}, head_dim={}",
        text.hidden,
        text.heads,
        text.kv_heads,
        text.head_dim
      );
    }
    if !text.rms_eps.is_finite() || text.rms_eps <= 0.0 {
      bail!("invalid mtd.text.rms_eps: {}", text.rms_eps);
    }
    if !text.rope_theta.is_finite() || text.rope_theta <= 0.0 {
      bail!("invalid mtd.text.rope_theta: {}", text.rope_theta);
    }

    let audio_token_id = g.get::<u32>("mtd.audio_token_id")?;
    let eos_token_id = g.get::<u32>("mtd.eos_token_id")?;
    let pad_token_id = g.get::<u32>("mtd.pad_token_id")?;
    for (name, id) in [
      ("mtd.audio_token_id", audio_token_id),
      ("mtd.eos_token_id", eos_token_id),
      ("mtd.pad_token_id", pad_token_id),
    ] {
      if id as usize >= text.vocab_size {
        bail!("{name} ({id}) out of range for vocab_size {}", text.vocab_size);
      }
    }

    let audio_tokens_per_second = g.get::<f32>("mtd.audio_tokens_per_second")?;
    let time_marker_every_seconds = g.get::<u32>("mtd.time_marker_every_seconds")?;
    let enable_time_marker = g.get::<bool>("mtd.enable_time_marker")?;
    if !audio_tokens_per_second.is_finite() || audio_tokens_per_second <= 0.0 {
      bail!("invalid mtd.audio_tokens_per_second: {audio_tokens_per_second}");
    }
    if enable_time_marker && time_marker_every_seconds == 0 {
      bail!("mtd.time_marker_every_seconds must be > 0 when mtd.enable_time_marker is true");
    }

    let digit_vec = match g.array::<u32>("mtd.digit_token_ids") {
      Ok(v) => v,
      Err(_) => g
        .array::<i32>("mtd.digit_token_ids")?
        .into_iter()
        .map(|id| {
          u32::try_from(id).map_err(|_| Error::Model(format!("negative digit token id {id}")))
        })
        .collect::<Result<Vec<_>>>()?,
    };
    let digit_token_ids: [u32; 10] = digit_vec.try_into().map_err(|v: Vec<u32>| {
      Error::Model(format!("mtd.digit_token_ids must have 10 entries, got {}", v.len()))
    })?;
    if let Some(&bad) = digit_token_ids.iter().find(|&&id| id as usize >= text.vocab_size) {
      bail!("mtd.digit_token_ids contains {bad} >= vocab_size {}", text.vocab_size);
    }

    let default_max_new_tokens = g.get::<u32>("mtd.default_max_new_tokens")?;
    let default_prompt = g.get::<&str>("mtd.default_prompt")?.to_string();

    Ok(Self {
      audio,
      adaptor,
      text,
      frontend,
      audio_token_id,
      eos_token_id,
      pad_token_id,
      audio_tokens_per_second,
      time_marker_every_seconds,
      enable_time_marker,
      digit_token_ids,
      default_max_new_tokens,
      default_prompt,
    })
  }

  /// Checks the top-level `mudler` tensor names and shapes against this config.
  pub fn check_top_tensors(&self, g: &Gguf) -> Result<()> {
    let (mels, d, src) = (self.audio.mel_bins, self.audio.d_model, self.audio.max_src_pos);
    let (h, v, ain) = (self.text.hidden, self.text.vocab_size, self.adaptor.input_dim);
    let bins = self.frontend.n_fft / 2 + 1;
    let specs: &[(&str, &[usize])] = &[
      ("mel_filters", &[bins, mels]),
      ("enc.conv1.w", &[3, mels, d]),
      ("enc.conv1.b", &[d]),
      ("enc.conv2.w", &[3, d, d]),
      ("enc.conv2.b", &[d]),
      ("enc.pos_embd", &[d, src]),
      ("enc.ln_post.w", &[d]),
      ("enc.ln_post.b", &[d]),
      ("adaptor.fc1.w", &[ain, h]),
      ("adaptor.fc1.b", &[h]),
      ("adaptor.fc2.w", &[h, h]),
      ("adaptor.fc2.b", &[h]),
      ("adaptor.ln.w", &[h]),
      ("adaptor.ln.b", &[h]),
      ("token_embd.weight", &[h, v]),
      ("qwen3.output_norm.weight", &[h]),
    ];
    for &(name, dims) in specs {
      g.tensor(name, dims)?;
    }
    Ok(())
  }

  /// Checks the per-layer encoder and LM tensor names and shapes (used by header-only checks).
  pub fn check_layer_tensors(&self, g: &Gguf) -> Result<()> {
    let (d, f) = (self.audio.d_model, self.audio.ffn);
    for i in 0..self.audio.layers {
      let p = |n: &str| format!("enc.blk.{i}.{n}");
      for (n, dims) in [
        ("attn_ln.w", &[d][..]),
        ("attn_ln.b", &[d]),
        ("attn_q.w", &[d, d]),
        ("attn_q.b", &[d]),
        ("attn_k.w", &[d, d]),
        ("attn_v.w", &[d, d]),
        ("attn_v.b", &[d]),
        ("attn_out.w", &[d, d]),
        ("attn_out.b", &[d]),
        ("ffn_ln.w", &[d]),
        ("ffn_ln.b", &[d]),
        ("ffn_1.w", &[d, f]),
        ("ffn_1.b", &[f]),
        ("ffn_2.w", &[f, d]),
        ("ffn_2.b", &[d]),
      ] {
        g.tensor(&p(n), dims)?;
      }
    }
    let (h, q, kv, hd, lf) = (
      self.text.hidden,
      self.text.heads * self.text.head_dim,
      self.text.kv_heads * self.text.head_dim,
      self.text.head_dim,
      self.text.ffn,
    );
    for i in 0..self.text.layers {
      let p = |n: &str| format!("qwen3.blk.{i}.{n}");
      for (n, dims) in [
        ("attn_norm.weight", &[h][..]),
        ("attn_q.weight", &[h, q]),
        ("attn_k.weight", &[h, kv]),
        ("attn_v.weight", &[h, kv]),
        ("attn_q_norm.weight", &[hd]),
        ("attn_k_norm.weight", &[hd]),
        ("attn_o.weight", &[q, h]),
        ("ffn_norm.weight", &[h]),
        ("ffn_up.weight", &[h, lf]),
        ("ffn_gate.weight", &[h, lf]),
        ("ffn_down.weight", &[lf, h]),
      ] {
        g.tensor(&p(n), dims)?;
      }
    }
    Ok(())
  }

  /// Number of merged audio tokens emitted between consecutive numeric time markers.
  pub fn tokens_per_marker(&self) -> usize {
    (self.audio_tokens_per_second * self.time_marker_every_seconds as f32) as usize
  }
}

/// Whisper-style 24-layer audio encoder in `mudler`'s `enc.*` tensor layout.
struct AudioEncoder {
  conv1: Linear,
  conv2: Linear,
  pos_buf: Buffer,
  blocks: Blocks,
}

impl AudioEncoder {
  fn load(gpu: &Gpu, g: &Gguf, cfg: &AudioConfig) -> Result<Self> {
    let (mels, d, f, src) = (cfg.mel_bins, cfg.d_model, cfg.ffn, cfg.max_src_pos);
    let conv = |name: &str, ch: usize| {
      let bias = g.tensor(&format!("{name}.b"), &[d])?.to_f32()?;
      gpu.conv(g.tensor(&format!("{name}.w"), &[3, ch, d])?, &bias)
    };
    let ln = |name: &str| {
      gpu.channels(
        &g.tensor(&format!("{name}.w"), &[d])?.to_f32()?,
        &g.tensor(&format!("{name}.b"), &[d])?.to_f32()?,
      )
    };
    let block_cfg = transformer::Config {
      d,
      heads: cfg.heads,
      layers: cfg.layers,
      d_ff: f,
      bias: true,
      rot: 0,
      neox: false,
      gated: false,
      kv_heads: cfg.heads,
      rms: None,
    };
    let blocks = parallel(cfg.layers, |i| {
      let p = |n: &str| format!("enc.blk.{i}.{n}");
      let w = |n: &str, dims: &[usize]| g.tensor(&p(&format!("{n}.w")), dims);
      let b = |n: &str, dim: usize| g.tensor(&p(&format!("{n}.b")), &[dim])?.to_f32();
      let mut qkv_bias = Vec::with_capacity(3 * d);
      qkv_bias.extend(b("attn_q", d)?);
      qkv_bias.resize(2 * d, 0.0); // enc.blk.{i}.attn_k has no bias tensor.
      qkv_bias.extend(b("attn_v", d)?);
      Ok(Block {
        norm_attn: ln(&p("attn_ln"))?,
        qkv: gpu.linear(
          &[w("attn_q", &[d, d])?, w("attn_k", &[d, d])?, w("attn_v", &[d, d])?],
          &qkv_bias,
        )?,
        out: gpu.linear(&[w("attn_out", &[d, d])?], &b("attn_out", d)?)?,
        norm_ffn: ln(&p("ffn_ln"))?,
        fc1: gpu.linear(&[w("ffn_1", &[d, f])?], &b("ffn_1", f)?)?,
        fc2: gpu.linear(&[w("ffn_2", &[f, d])?], &b("ffn_2", d)?)?,
      })
    })?;
    Ok(Self {
      conv1: conv("enc.conv1", mels)?,
      conv2: conv("enc.conv2", d)?,
      pos_buf: {
        let pos = g.tensor("enc.pos_embd", &[d, src])?.to_f32()?;
        let buf = gpu.buffer(pos.len());
        gpu.write(&buf, &pos);
        buf
      },
      blocks: Blocks { cfg: block_cfg, blocks, norm: ln("enc.ln_post")? },
    })
  }

  fn record_conv(
    &self,
    p: &mut Pass,
    mel: &Buffer,
    t: &transformer::Buffers,
    out: &Buffer,
    mels: usize,
    frames: usize,
  ) {
    let d = self.blocks.cfg.d;
    p.im2col(mel, &t.qkv, 2 * frames, mels, [3, 1, 1]);
    p.gemm(&t.qkv, &self.conv1, &t.h, 2 * frames, Epilogue::Gelu);
    p.im2col(&t.h, &t.qkv, 2 * frames, d, [3, 2, 1]);
    p.gemm(&t.qkv, &self.conv2, out, frames, Epilogue::GeluResidual);
  }

  fn record(
    &self,
    p: &mut Pass,
    mel: &Buffer,
    t: &transformer::Buffers,
    mels: usize,
    frames: usize,
  ) {
    self.record_conv(p, mel, t, &t.x, mels, frames);
    self.blocks.record(p, t, frames, None);
  }
}

/// `VQAdaptor` bridge: `Linear(4*d -> h, SiLU) -> Linear(h -> h) -> LayerNorm(h, eps=1e-6)`.
struct Adaptor {
  fc1: Linear,
  fc2: Linear,
  ln: Channels,
  eps: f32,
}

impl Adaptor {
  fn load(gpu: &Gpu, g: &Gguf, cfg: &AdaptorConfig, hidden: usize) -> Result<Self> {
    let w = |n: &str, dims: &[usize]| g.tensor(&format!("adaptor.{n}.w"), dims);
    let b = |n: &str| g.tensor(&format!("adaptor.{n}.b"), &[hidden])?.to_f32();
    Ok(Self {
      fc1: gpu.linear(&[w("fc1", &[cfg.input_dim, hidden])?], &b("fc1")?)?,
      fc2: gpu.linear(&[w("fc2", &[hidden, hidden])?], &b("fc2")?)?,
      ln: gpu.channels(&w("ln", &[hidden])?.to_f32()?, &b("ln")?)?,
      eps: cfg.norm_eps,
    })
  }

  fn record(
    &self,
    p: &mut Pass,
    input: &Buffer,
    h: &Buffer,
    out: &Buffer,
    rows: usize,
    width: usize,
  ) {
    p.gemm(input, &self.fc1, h, rows, Epilogue::Silu);
    p.gemm(h, &self.fc2, out, rows, Epilogue::Bias);
    p.layer_norm_eps(out, &self.ln, h, (rows, width), None, self.eps);
  }
}

struct OnGpu {
  /// None with the encoder and adaptor on the Neural Engine.
  encoder: Option<AudioEncoder>,
  adaptor: Option<Adaptor>,
  lm: Lm,
  arena: Mutex<Option<Arena>>,
}

struct EncArena {
  /// Encoder activations for a single 30 s chunk (`1500` frames).
  enc_mel: Buffer,
  enc_t: transformer::Buffers,
  /// Stacked mel frames for all chunks (`chunks * 3000 * mels`).
  enc_mels: Buffer,
  enc_chunks: usize,
  /// Trimmed encoder rows concatenated across chunks (`[total_audio * merge][d]`).
  adaptor_in: Buffer,
  adaptor_out: Buffer,
}

struct Arena {
  enc: Option<EncArena>,
  adaptor_h: Buffer,
  max_audio: usize,
  /// Qwen3 LM buffers and prompt/step IDs.
  lm: LmBuffers,
  /// Single-lane F16 KV buffers kept alongside a batched Q8_0 `lm` so short calls don't drop
  /// and reallocate the batched arena.
  single: Option<LmBuffers>,
  ids: Buffer,
  ids_len: usize,
  read: Buffer,
  steps_groups: Groups,
  /// Persisted bind-group cache shared across `fresh`, `spec`, `refill`, and `mark` in waves.
  wave_groups: Groups,
  /// Persisted wave decode I/O buffers `(out_bufs, pos_bufs, read_fast, lanes_cap)`.
  wave_out: Option<([Buffer; 2], [Buffer; 2], Buffer, usize)>,
  /// Extra residual buffers (alongside `lm.x`) so grouped waves prefill several lanes in one
  /// `Lm::record_prefill` layer sweep instead of one sweep per lane.
  prefill_x: Vec<Buffer>,
}

enum AudioPart {
  Audio { start: usize, len: usize },
  Digit(u32),
}

#[derive(Clone)]
struct Plan {
  text_ids: Vec<u32>,
  /// `(ids_offset, lm_row, len)` for text/digit spans placed into `lm.x` before the last token.
  text_spans: Vec<(usize, usize, usize)>,
  /// `(adaptor_row, lm_row, len)` for audio slices copied into `lm.x`.
  audio_copies: Vec<(usize, usize, usize)>,
  prompt_len: usize,
}

/// Shared token- and segment-level decode stopping guard for GPU and CPU MOSS loops.
pub(super) struct DecodeGuard<'a> {
  tok: &'a Tokenizer,
  eos: u32,
  budget: usize,
  pending: Vec<u8>,
  parser: parse::StreamParser,
}

impl<'a> DecodeGuard<'a> {
  fn new(tok: &'a Tokenizer, eos: u32, budget: usize, max_duration_ms: Option<u32>) -> Self {
    let opts = parse::ParseOptions {
      max_duration_ms,
      max_repeats: Some(MAX_REPEAT_SEGMENTS),
      ..Default::default()
    };
    Self { tok, eos, budget, pending: Vec::new(), parser: parse::StreamParser::new(opts) }
  }

  /// Appends `next` to `out` and returns `true` when decoding should stop.
  pub(super) fn push(&mut self, out: &mut Vec<u32>, next: u32) -> bool {
    if next == self.eos {
      return true;
    }
    out.push(next);
    if let Some(block) = repeating(out, STOP) {
      out.truncate(trim(out, block));
      return true;
    }
    if (next as usize) < self.tok.len() {
      self.pending.extend_from_slice(self.tok.bytes(next as usize));
      loop {
        match std::str::from_utf8(&self.pending) {
          Ok(s) => {
            self.parser.feed(s);
            self.pending.clear();
            break;
          }
          Err(e) => {
            let valid = e.valid_up_to();
            if valid > 0 {
              let s = std::str::from_utf8(&self.pending[..valid]).unwrap();
              self.parser.feed(s);
              self.pending.drain(..valid);
            }
            if let Some(bad) = e.error_len() {
              self.pending.drain(..bad);
            } else {
              break;
            }
          }
        }
      }
      if self.parser.loop_detected() {
        return true;
      }
    }
    if out.len() >= self.budget {
      if let Some(block) = repeating(out, TRIM) {
        out.truncate(trim(out, block));
      }
      return true;
    }
    false
  }
}

pub struct Moss {
  cfg: Config,
  frontend: Frontend,
  tok: Tokenizer,
  merges: Option<Merges>,
  im_start: u32,
  im_end: u32,
  audio_end: u32,
  prefix: Vec<u32>,
  suffix: Vec<u32>,
  max_ctx: usize,
  backend: Backend<OnGpu, cpu::OnCpu>,
  /// Encoder and adaptor on the Neural Engine, Qwen3 LM on the GPU.
  ane: Option<crate::ane::Model>,
  /// Priority queue of language-detection probes that piggyback on active GPU waves.
  probes: ProbeQueue,
}

/// Priority queue of language-detection probes waiting to piggyback on an active GPU wave.
struct ProbeQueue {
  state: Mutex<ProbeState>,
  wake: Condvar,
}

#[derive(Default)]
struct ProbeState {
  /// Number of `on_gpu_group` waves currently polling `queue`.
  active_waves: usize,
  /// Number of incompatible or drained probes handed off to acquire `on.arena` directly.
  /// New `on_gpu_group` waves wait until this returns to zero so they cannot starve them.
  waiting_direct: usize,
  queue: VecDeque<ProbeJob>,
}

/// Result sent back to a queued language-detection probe caller.
enum ProbeOutcome {
  Done(Result<Transcript>),
  /// Returned when the last active wave exited before popping this job, so the caller can reuse
  /// its precomputed mel buffer without recomputing it. When `direct` is `true`, the caller holds
  /// one `waiting_direct` ticket and acquires `on.arena` directly.
  Retry {
    mel: Vec<f32>,
    direct: bool,
  },
  /// Returned when a piggybacked probe exhausted its scaled token budget without EOS, so the
  /// caller retries at `max_budget` while reusing its precomputed mel buffer.
  RetryFullBudget(Vec<f32>),
}

struct ProbeJob {
  mel: Vec<f32>,
  chunk_toks: Vec<usize>,
  plan: Plan,
  budget: usize,
  max_budget: usize,
  cols: usize,
  clip_ms: u32,
  max_duration_ms: u32,
  reply: SyncSender<ProbeOutcome>,
}

impl ProbeQueue {
  fn new() -> Self {
    Self { state: Mutex::new(ProbeState::default()), wake: Condvar::new() }
  }

  fn lock(&self) -> MutexGuard<'_, ProbeState> {
    self.state.lock().unwrap_or_else(PoisonError::into_inner)
  }

  /// Waits outside `on.arena` while a drained incompatible probe holds a direct handoff ticket.
  fn wait_turn(&self) {
    let state = self.lock();
    drop(self.wake.wait_while(state, |s| s.waiting_direct > 0));
  }

  /// Returns `true` when at least one drained probe still holds a direct handoff ticket.
  fn has_waiting_direct(&self) -> bool {
    self.lock().waiting_direct > 0
  }

  fn job_fits(
    job: &ProbeJob,
    max_enc_chunks: usize,
    max_audio: usize,
    max_rows: usize,
    cap: usize,
  ) -> bool {
    let chunks = job.chunk_toks.len();
    let audio: usize = job.chunk_toks.iter().sum();
    chunks <= max_enc_chunks
      && audio <= max_audio
      && job.plan.prompt_len.saturating_sub(1) <= max_rows
      && job.cols <= cap
  }

  /// Pops the first queued probe that fits inside the active wave's arena and slot capacities.
  fn pop_fitting(
    &self,
    max_enc_chunks: usize,
    max_audio: usize,
    max_rows: usize,
    cap: usize,
  ) -> Option<ProbeJob> {
    let mut state = self.lock();
    let pos = state
      .queue
      .iter()
      .position(|job| Self::job_fits(job, max_enc_chunks, max_audio, max_rows, cap))?;
    state.queue.remove(pos)
  }

  /// Returns `true` when at least one queued probe cannot fit this wave's arena or slot caps.
  fn has_incompatible(
    &self,
    max_enc_chunks: usize,
    max_audio: usize,
    max_rows: usize,
    cap: usize,
  ) -> bool {
    let state = self.lock();
    state.queue.iter().any(|job| !Self::job_fits(job, max_enc_chunks, max_audio, max_rows, cap))
  }
}

/// Releases one `waiting_direct` ticket once a handed-off probe acquires `on.arena` or unwinds.
struct DirectGuard<'a> {
  probes: &'a ProbeQueue,
  active: bool,
}

impl<'a> DirectGuard<'a> {
  fn new(probes: &'a ProbeQueue) -> Self {
    Self { probes, active: true }
  }

  fn release(&mut self) {
    if !self.active {
      return;
    }
    self.active = false;
    let mut state = self.probes.lock();
    state.waiting_direct = state.waiting_direct.saturating_sub(1);
    if state.waiting_direct == 0 {
      self.probes.wake.notify_all();
    }
  }
}

impl Drop for DirectGuard<'_> {
  fn drop(&mut self) {
    self.release();
  }
}

/// Marks one `on_gpu_group` wave as active and wakes waiting probes (clearing any unpopped jobs
/// with direct handoff tickets) when the last wave exits.
struct WaveGuard<'a>(&'a ProbeQueue);

impl<'a> WaveGuard<'a> {
  fn enter(probes: &'a ProbeQueue) -> Self {
    probes.lock().active_waves += 1;
    Self(probes)
  }
}

impl Drop for WaveGuard<'_> {
  fn drop(&mut self) {
    let mut state = self.0.lock();
    state.active_waves = state.active_waves.saturating_sub(1);
    if state.active_waves == 0 {
      while let Some(job) = state.queue.pop_front() {
        if job.reply.send(ProbeOutcome::Retry { mel: job.mel, direct: true }).is_ok() {
          state.waiting_direct += 1;
        }
      }
      self.0.wake.notify_all();
    }
  }
}

/// One window's inference result: its raw text, parsed segments and compact mel profiles.
type WindowOutput = (String, Vec<parse::Segment>, long::WindowProfiles);

/// One prepared window: its audio slice, chunk token counts, prompt plan and caps.
/// Its mel frames are computed lazily when it enters decode.
struct Prepared<'a> {
  pcm: &'a [f32],
  chunk_toks: Vec<usize>,
  plan: Plan,
  budget: usize,
  cols: usize,
  clip_ms: u32,
  max_duration_ms: u32,
}

/// One decoded window before its mel frames are collapsed into speaker profiles or dropped.
struct Decoded {
  clip_ms: u32,
  max_duration_ms: u32,
  mel: Vec<f32>,
  out: Vec<u32>,
}

/// Input for a `Pending` wave item: borrowed PCM from a transcription wave, or precomputed mel
/// frames owned by a piggybacked probe.
enum PendingInput<'a> {
  Pcm(&'a [f32]),
  Mel(Vec<f32>),
}

/// Lifecycle of one window inside a batched GPU wave:
/// `Pending` (queued PCM slice or precomputed mel) -> `Active` (mel frames and decode guard in a
/// slot) -> `Done` (mel frames dropped, compact speaker profiles stored).
enum WindowState<'a> {
  Pending(PendingInput<'a>),
  Active {
    mel: Vec<f32>,
    guard: DecodeGuard<'a>,
    out: Vec<u32>,
  },
  Done(WindowOutput),
  /// Scaled token budget filled without EOS; retry at `max_budget` after the wave exits.
  Retry,
  /// Transient placeholder while moving an owned `Mel` buffer out of `Pending` into `Active`.
  Empty,
}

/// One window slot in a batched GPU wave, pairing its plan metadata with its [`WindowState`].
struct WaveItem<'a> {
  chunk_toks: Vec<usize>,
  plan: Plan,
  budget: usize,
  max_budget: usize,
  clip_ms: u32,
  max_duration_ms: u32,
  state: WindowState<'a>,
  /// When `Some`, this slot holds a piggybacked language-detection probe whose transcript is sent
  /// straight to the caller instead of the wave's return vector.
  probe: Option<SyncSender<ProbeOutcome>>,
}

impl<'a> From<Prepared<'a>> for WaveItem<'a> {
  fn from(p: Prepared<'a>) -> Self {
    Self {
      chunk_toks: p.chunk_toks,
      plan: p.plan,
      budget: p.budget,
      max_budget: p.budget,
      clip_ms: p.clip_ms,
      max_duration_ms: p.max_duration_ms,
      state: WindowState::Pending(PendingInput::Pcm(p.pcm)),
      probe: None,
    }
  }
}

impl<'a> From<ProbeJob> for WaveItem<'a> {
  fn from(job: ProbeJob) -> Self {
    Self {
      chunk_toks: job.chunk_toks,
      plan: job.plan,
      budget: job.budget,
      max_budget: job.max_budget,
      clip_ms: job.clip_ms,
      max_duration_ms: job.max_duration_ms,
      state: WindowState::Pending(PendingInput::Mel(job.mel)),
      probe: Some(job.reply),
    }
  }
}

/// Inserts a probe into a recycled slot in `items`, avoiding unbounded `items` growth during
/// sustained probe traffic.
fn alloc_probe_item<'a>(
  items: &mut Vec<WaveItem<'a>>,
  free_probes: &mut Vec<usize>,
  job: ProbeJob,
) -> usize {
  if let Some(wi) = free_probes.pop() {
    items[wi] = WaveItem::from(job);
    wi
  } else {
    let wi = items.len();
    items.push(WaveItem::from(job));
    wi
  }
}

impl WaveItem<'_> {
  /// Remaining generation budget for an active wave item after `after` speculative steps.
  fn remaining_budget(&self, after: usize) -> usize {
    match &self.state {
      WindowState::Active { out, .. } => self.budget.saturating_sub(out.len() + after),
      WindowState::Pending(_) | WindowState::Done(_) | WindowState::Retry | WindowState::Empty => 0,
    }
  }
}

impl Moss {
  pub fn load(g: &Gguf, target: Target) -> Result<Self> {
    let cfg = Config::load(g)?;
    cfg.check_top_tensors(g)?;
    // On the Neural Engine the Qwen3 LM runs on the GPU wavo picks.
    let (target, ane) = match target {
      Target::Ane(model) => (Target::Gpu(None), Some(model)),
      target => (target, None),
    };
    let bins = cfg.frontend.n_fft / 2 + 1;
    let mel_tensor = g.tensor("mel_filters", &[bins, cfg.audio.mel_bins])?;
    let header_only = !mel_tensor.has_data();
    let filters = mel_tensor.to_f32()?;
    let window = periodic_hann(N_FFT);
    let frontend =
      Frontend::from_parts(cfg.audio.mel_bins, cfg.frontend.n_samples, window, filters);
    let max_ctx = cfg.text.max_pos.min(MAX_GPU_CTX);

    let lm_cfg = LmConfig {
      d: cfg.text.hidden,
      heads: cfg.text.heads,
      kv_heads: cfg.text.kv_heads,
      hd: cfg.text.head_dim,
      layers: cfg.text.layers,
      d_ff: cfg.text.ffn,
      eps: cfg.text.rms_eps,
      rope_first: false,
      qk_norm: true,
    };
    let load_tok = || {
      let tokens = g.array::<&str>("tokenizer.tokens")?;
      if tokens.len() > cfg.text.vocab_size {
        bail!(
          "tokenizer.tokens ({}) exceeds mtd.text.vocab_size ({})",
          tokens.len(),
          cfg.text.vocab_size
        );
      }
      let merges_raw = g.array::<&str>("tokenizer.merges")?;
      let tok = Tokenizer::from_tokens(&tokens)?;

      let find = |piece: &str| match tok.find(piece) {
        Some(id) => Ok(id as u32),
        None => bail!("MOSS vocabulary lacks {piece:?}"),
      };
      let [im_start, im_end, audio_start, audio_end] =
        ["<|im_start|>", "<|im_end|>", "<|audio_start|>", "<|audio_end|>"].map(find);
      let (im_start, im_end, audio_start, audio_end) =
        (im_start?, im_end?, audio_start?, audio_end?);

      if header_only {
        return Ok((tok, None, im_start, im_end, audio_end, Vec::new(), Vec::new()));
      }
      let merges = Merges::from_raw(&tokens, &merges_raw)?;

      let mut prefix = vec![im_start];
      prefix.extend(merges.encode("system\nYou are a helpful assistant."));
      prefix.push(im_end);
      prefix.extend(merges.encode("\n"));
      prefix.push(im_start);
      prefix.extend(merges.encode("user\n"));
      prefix.push(audio_start);

      let suffix = encode_suffix(&merges, audio_end, im_end, im_start, &cfg.default_prompt);
      Ok((tok, Some(merges), im_start, im_end, audio_end, prefix, suffix))
    };
    let gpu = |gpu: &Gpu| {
      let (enc_res, adaptor, lm) = std::thread::scope(|s| {
        let enc = s.spawn(|| {
          if ane.is_some() {
            return Ok::<_, Error>(None);
          }
          AudioEncoder::load(gpu, g, &cfg.audio).map(Some)
        });
        let adp = s.spawn(|| {
          if ane.is_some() {
            return Ok::<_, Error>(None);
          }
          Adaptor::load(gpu, g, &cfg.adaptor, cfg.text.hidden).map(Some)
        });
        let lm = Lm::load_with(
          gpu,
          g,
          lm_cfg,
          cfg.text.vocab_size,
          "token_embd.weight",
          "qwen3.output_norm.weight",
          lm_layer_name,
        );
        (enc.join().unwrap(), adp.join().unwrap(), lm)
      });
      Ok(OnGpu { encoder: enc_res?, adaptor: adaptor?, lm: lm?, arena: Mutex::new(None) })
    };
    let (tok_res, backend) = std::thread::scope(|s| {
      let tok = s.spawn(load_tok);
      let backend = Backend::new(target, gpu, || cpu::OnCpu::load(g, &cfg, lm_cfg, header_only));
      (tok.join().unwrap(), backend)
    });
    let (tok, merges, im_start, im_end, audio_end, prefix, suffix) = tok_res?;
    Ok(Self {
      cfg,
      frontend,
      tok,
      merges,
      im_start,
      im_end,
      audio_end,
      prefix,
      suffix,
      max_ctx,
      backend: backend?,
      ane,
      probes: ProbeQueue::new(),
    })
  }

  pub fn device(&self) -> &Device {
    match self.ane {
      Some(_) => crate::ane::device(),
      None => self.backend.device(),
    }
  }

  /// Transcribes 16 kHz mono PCM in one pass, returning speaker-attributed utterances and
  /// separated acoustic events.
  pub fn transcribe(
    &self,
    pcm: &[f32],
    language: Option<&str>,
    hotwords: &[String],
  ) -> Result<Transcript> {
    let (raw, segments) = self.infer_window(pcm, language, hotwords)?;
    Ok(self.transcript_from_window(raw, segments, (pcm.len() / 16) as u32, language))
  }

  /// Transcribes several single-window 16 kHz mono clips together in one GPU wave when the
  /// backend batches, returning one result per clip in input order. Silent clips and per-clip
  /// preparation errors (e.g. `AudioTooLong`) stay isolated from GPU errors in sibling clips.
  pub(crate) fn transcribe_batch(
    &self,
    clips: &[&[f32]],
    language: Option<&str>,
    hotwords: &[String],
  ) -> Vec<Result<Transcript>> {
    if clips.is_empty() {
      return Vec::new();
    }
    let mut results: Vec<Option<Result<Transcript>>> = (0..clips.len()).map(|_| None).collect();
    let mut active = Vec::new();
    let suffix = self.prompt_suffix(language, hotwords);
    for (idx, pcm) in clips.iter().enumerate() {
      match self.prepare_with_suffix(pcm, &suffix) {
        Ok(Some(prep)) => active.push((idx, prep)),
        Ok(None) => {
          results[idx] = Some(Ok(self.transcript_from_window(
            String::new(),
            Vec::new(),
            (pcm.len() / 16) as u32,
            language,
          )));
        }
        Err(e) => results[idx] = Some(Err(e)),
      }
    }

    let gpu = match &self.backend {
      Backend::Gpu(b) if self.gpu_batched() => Some((&b.0, &b.1)),
      _ => None,
    };
    const MAX_WAVE: usize = 64;
    if let Some((gpu, on)) = gpu {
      let mut rest = active;
      while !rest.is_empty() {
        let take = rest.len().min(MAX_WAVE);
        let tail = rest.split_off(take);
        let mut indices = Vec::with_capacity(rest.len());
        let mut preps = Vec::with_capacity(rest.len());
        for (idx, prep) in rest {
          indices.push(idx);
          preps.push(prep);
        }
        rest = tail;
        if preps.len() == 1 {
          let idx = indices[0];
          let prep = preps.pop().expect("len is 1");
          results[idx] = Some(self.decode_prepared(prep).map(|decoded| {
            let (raw, segments) =
              self.window_text(decoded.clip_ms, decoded.max_duration_ms, &decoded.out);
            self.transcript_from_window(raw, segments, decoded.clip_ms, language)
          }));
          continue;
        }
        match self.on_gpu_group(gpu, on, preps) {
          Ok(outputs) => {
            for (idx, (raw, segments, _)) in indices.into_iter().zip(outputs) {
              results[idx] = Some(Ok(self.transcript_from_window(
                raw,
                segments,
                (clips[idx].len() / 16) as u32,
                language,
              )));
            }
          }
          Err(e) => {
            let msg = e.to_string();
            for idx in indices {
              results[idx] = Some(Err(Error::Model(msg.clone())));
            }
          }
        }
      }
    } else {
      for (idx, prep) in active {
        results[idx] = Some(self.decode_prepared(prep).map(|decoded| {
          let (raw, segments) =
            self.window_text(decoded.clip_ms, decoded.max_duration_ms, &decoded.out);
          self.transcript_from_window(raw, segments, decoded.clip_ms, language)
        }));
      }
    }

    results.into_iter().map(|r| r.expect("every clip receives a result")).collect()
  }

  /// Transcribes a short language-detection probe window, piggybacking on an open lane of an
  /// active [`on_gpu_group`](Self::on_gpu_group) wave instead of waiting behind the whole wave.
  /// Computes mel frames once on the caller thread so no PCM copy is queued and the GPU-feeding
  /// thread does no FFT work during slot refill.
  pub(crate) fn probe_batched(&self, pcm: &[f32]) -> Result<Transcript> {
    if !self.gpu_batched() {
      return self.transcribe(pcm, None, &[]);
    }
    let Some(mut prep) = self.prepare(pcm, None, &[])? else {
      return Ok(Transcript::default());
    };
    let (gpu, on) = match &self.backend {
      Backend::Gpu(b) => (&b.0, &b.1),
      _ => unreachable!("gpu_batched() checked"),
    };
    let max_budget =
      (self.cfg.default_max_new_tokens as usize).min(self.max_ctx - prep.plan.prompt_len);
    let mut mel = Some(self.compute_window_mel(pcm));
    let mut direct: Option<DirectGuard<'_>> = None;
    loop {
      let guard = if direct.is_some() {
        let g = on.arena.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(mut dg) = direct.take() {
          dg.release();
        }
        Some(g)
      } else {
        match on.arena.try_lock() {
          Ok(guard) => Some(guard),
          Err(TryLockError::Poisoned(p)) => Some(p.into_inner()),
          Err(TryLockError::WouldBlock) => None,
        }
      };
      if let Some(guard) = guard {
        let mel = mel.take().unwrap();
        let decoded = self.decode_prepared_on_gpu(gpu, on, guard, prep, mel)?;
        let (raw, segments) =
          self.window_text(decoded.clip_ms, decoded.max_duration_ms, &decoded.out);
        return Ok(self.transcript_from_window(raw, segments, decoded.clip_ms, None));
      }
      let (tx, rx) = mpsc::sync_channel(1);
      let mut state = self.probes.lock();
      if state.active_waves == 0 {
        let _ = self.probes.wake.wait_timeout(state, Duration::from_millis(5));
        continue;
      }
      state.queue.push_back(ProbeJob {
        mel: mel.take().unwrap(),
        chunk_toks: prep.chunk_toks.clone(),
        plan: prep.plan.clone(),
        budget: prep.budget,
        max_budget,
        cols: prep.cols,
        clip_ms: prep.clip_ms,
        max_duration_ms: prep.max_duration_ms,
        reply: tx,
      });
      drop(state);
      match rx.recv() {
        Ok(ProbeOutcome::Done(res)) => return res,
        Ok(ProbeOutcome::Retry { mel: returned, direct: go_direct }) => {
          mel = Some(returned);
          if go_direct {
            direct = Some(DirectGuard::new(&self.probes));
          }
          continue;
        }
        Ok(ProbeOutcome::RetryFullBudget(returned)) => {
          mel = Some(returned);
          prep.budget = max_budget;
          prep.cols = (prep.plan.prompt_len + prep.budget).next_multiple_of(256).min(self.max_ctx);
          continue;
        }
        // In-flight wave errored out: run directly to surface the real GPU error.
        Err(_) => return self.transcribe(pcm, None, &[]),
      }
    }
  }

  fn transcript_from_window(
    &self,
    raw: String,
    segments: Vec<parse::Segment>,
    clip_ms: u32,
    language: Option<&str>,
  ) -> Transcript {
    let lang = language.map(str::to_string);
    if segments.is_empty() {
      let mut out = Transcript { language: lang, ..Default::default() };
      let trimmed = raw.trim();
      if !trimmed.is_empty() && !is_unstructured_artifact(trimmed) {
        long::append_fallback(&mut out, trimmed, 0, clip_ms);
      }
      return out;
    }
    parse::to_transcript_with(&segments, lang, true)
  }

  /// Transcribes audio of any length in overlapping windows centered on quiet pauses, stitching
  /// speaker IDs across window boundaries.
  pub fn transcribe_long(
    &self,
    pcm: &[f32],
    window_ms: u32,
    language: Option<&str>,
    hotwords: &[String],
    on_piece: impl FnMut(Piece<'_>) -> ControlFlow<()>,
  ) -> Result<Transcript> {
    long::transcribe_long(self, pcm, window_ms, language, hotwords, on_piece)
  }

  /// Transcribes pre-segmented VAD pieces while reconciling speaker IDs across pieces and mapping
  /// timestamps back into the original audio.
  pub fn transcribe_pieces(
    &self,
    pcm: &[f32],
    pieces: &[Vec<std::ops::Range<usize>>],
    language: Option<&str>,
    hotwords: &[String],
    on_piece: impl FnMut(Piece<'_>) -> ControlFlow<()>,
  ) -> Result<Transcript> {
    long::transcribe_pieces(self, pcm, pieces, language, hotwords, on_piece)
  }

  /// Builds the prompt suffix for `language` and `hotwords`, borrowing the cached default when
  /// neither hint is set.
  fn prompt_suffix(&self, language: Option<&str>, hotwords: &[String]) -> Cow<'_, [u32]> {
    let terms: Vec<&str> = hotwords.iter().map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
    if language.is_none() && terms.is_empty() {
      return Cow::Borrowed(&self.suffix);
    }
    let Some(merges) = &self.merges else {
      return Cow::Borrowed(&self.suffix);
    };
    let prompt = format_prompt(&self.cfg.default_prompt, language, &terms);
    Cow::Owned(encode_suffix(merges, self.audio_end, self.im_end, self.im_start, &prompt))
  }

  /// Prepares one window: its audio chunk lengths, prompt plan, context columns and caps;
  /// `None` for audio shorter than a hop or silent. Its mel frames are computed only when it
  /// enters decode.
  fn prepare<'a>(
    &'a self,
    pcm: &'a [f32],
    language: Option<&str>,
    hotwords: &[String],
  ) -> Result<Option<Prepared<'a>>> {
    let suffix = self.prompt_suffix(language, hotwords);
    self.prepare_with_suffix(pcm, &suffix)
  }

  /// [`prepare`](Self::prepare) with the prompt suffix already encoded, so a batch of windows
  /// pays its BPE once instead of once per window.
  fn prepare_with_suffix<'a>(
    &'a self,
    pcm: &'a [f32],
    suffix: &[u32],
  ) -> Result<Option<Prepared<'a>>> {
    if pcm.len() < HOP || is_silent(pcm) {
      return Ok(None);
    }
    let chunk_samples = self.cfg.frontend.n_samples;
    let chunks = pcm.len().div_ceil(chunk_samples);
    let chunk_toks = self.chunk_toks(pcm.len());
    let total_audio: usize = chunk_toks.iter().sum();
    let plan = build_plan(&self.cfg, &self.prefix, suffix, total_audio);
    if plan.prompt_len + MIN_GEN_RESERVE > self.max_ctx || chunks > 16 {
      let ms = (pcm.len() as u64).div_ceil(16);
      let approx_max_ms =
        (self.max_ctx.saturating_sub(MIN_GEN_RESERVE + self.prefix.len() + suffix.len()) as f64
          / self.cfg.audio_tokens_per_second as f64
          * 1000.0) as u32;
      return Err(Error::AudioTooLong { ms, max_ms: approx_max_ms.min(16 * 30_000) });
    }
    let budget = self.window_budget(pcm.len(), plan.prompt_len);
    let clip_ms = (pcm.len() as u64).div_ceil(16) as u32;
    let max_duration_ms = clip_ms.saturating_add(10_000);
    let cols = (plan.prompt_len + budget).next_multiple_of(256).min(self.max_ctx);
    Ok(Some(Prepared { pcm, chunk_toks, plan, budget, cols, clip_ms, max_duration_ms }))
  }

  /// Computes chunk-stacked log-mel frames for one window's PCM.
  fn compute_window_mel(&self, pcm: &[f32]) -> Vec<f32> {
    compute_mel(
      &self.frontend,
      pcm,
      self.cfg.frontend.n_samples,
      self.cfg.frontend.nb_max_frames,
      self.cfg.audio.mel_bins,
    )
  }

  /// Empty output for a silent or speech-free window.
  fn empty_output(&self) -> WindowOutput {
    (String::new(), Vec::new(), long::WindowProfiles::empty(self.cfg.audio.mel_bins))
  }

  /// Transitions a `Pending` wave item to `Active`, computing mel frames only for borrowed PCM
  /// and moving precomputed probe mel frames in without copying.
  fn activate<'a, 'b>(&'a self, item: &'b mut WaveItem<'a>) -> &'b [f32] {
    if matches!(item.state, WindowState::Pending(_)) {
      let mel = match std::mem::replace(&mut item.state, WindowState::Empty) {
        WindowState::Pending(PendingInput::Pcm(pcm)) => self.compute_window_mel(pcm),
        WindowState::Pending(PendingInput::Mel(mel)) => mel,
        _ => unreachable!(),
      };
      let guard =
        DecodeGuard::new(&self.tok, self.cfg.eos_token_id, item.budget, Some(item.max_duration_ms));
      item.state = WindowState::Active { mel, guard, out: Vec::new() };
    }
    match &item.state {
      WindowState::Active { mel, .. } => mel,
      WindowState::Done(_) | WindowState::Retry => {
        unreachable!("finished wave item re-entered a GPU slot")
      }
      WindowState::Pending(_) | WindowState::Empty => unreachable!(),
    }
  }

  /// Runs inference on one window, returning `(raw_text, parsed_segments)`.
  pub(crate) fn infer_window(
    &self,
    pcm: &[f32],
    language: Option<&str>,
    hotwords: &[String],
  ) -> Result<(String, Vec<parse::Segment>)> {
    let Some(prep) = self.prepare(pcm, language, hotwords)? else {
      return Ok((String::new(), Vec::new()));
    };
    let decoded = self.decode_prepared(prep)?;
    Ok(self.window_text(decoded.clip_ms, decoded.max_duration_ms, &decoded.out))
  }

  /// Runs one prepared window to its decode (retrying at the full budget when a dense window
  /// filled its scaled one), computing its mel frames once.
  fn decode_prepared(&self, mut prep: Prepared<'_>) -> Result<Decoded> {
    let mel = self.compute_window_mel(prep.pcm);
    let max_budget =
      (self.cfg.default_max_new_tokens as usize).min(self.max_ctx - prep.plan.prompt_len);
    loop {
      let mut guard =
        DecodeGuard::new(&self.tok, self.cfg.eos_token_id, prep.budget, Some(prep.max_duration_ms));
      let ids = match &self.backend {
        Backend::Gpu(b) => {
          self.on_gpu(&b.0, &b.1, &mel, &prep.chunk_toks, &prep.plan, prep.budget, &mut guard)?
        }
        Backend::Cpu(on) => {
          on.run(&self.cfg, &mel, &prep.chunk_toks, &prep.plan, prep.budget, &mut guard)?
        }
        Backend::Ane(_) => unreachable!("MOSS's Qwen3 LM runs on the GPU"),
      };
      if ids.len() >= prep.budget
        && prep.budget < max_budget
        && ids.last().copied() != Some(self.cfg.eos_token_id)
      {
        // Rare hyper-dense window filled its scaled budget without EOS: retry at full budget.
        prep.budget = max_budget;
        continue;
      }
      return Ok(Decoded {
        clip_ms: prep.clip_ms,
        max_duration_ms: prep.max_duration_ms,
        mel,
        out: ids,
      });
    }
  }

  /// Runs one prepared window with precomputed `mel` on an already-locked GPU arena (retrying at
  /// full budget when a dense window filled its scaled one).
  fn decode_prepared_on_gpu(
    &self,
    gpu: &Gpu,
    on: &OnGpu,
    mut guard: MutexGuard<'_, Option<Arena>>,
    mut prep: Prepared<'_>,
    mel: Vec<f32>,
  ) -> Result<Decoded> {
    let max_budget =
      (self.cfg.default_max_new_tokens as usize).min(self.max_ctx - prep.plan.prompt_len);
    loop {
      let mut decode_guard =
        DecodeGuard::new(&self.tok, self.cfg.eos_token_id, prep.budget, Some(prep.max_duration_ms));
      let ids = self.on_gpu_locked(
        gpu,
        on,
        &mut guard,
        &mel,
        None,
        &prep.chunk_toks,
        &prep.plan,
        prep.budget,
        &mut decode_guard,
      )?;
      if ids.len() >= prep.budget
        && prep.budget < max_budget
        && ids.last().copied() != Some(self.cfg.eos_token_id)
      {
        prep.budget = max_budget;
        continue;
      }
      return Ok(Decoded {
        clip_ms: prep.clip_ms,
        max_duration_ms: prep.max_duration_ms,
        mel,
        out: ids,
      });
    }
  }

  /// The window's text and clipped segments from its decoded tokens.
  fn window_text(
    &self,
    clip_ms: u32,
    max_duration_ms: u32,
    ids: &[u32],
  ) -> (String, Vec<parse::Segment>) {
    let tok_ids: Vec<usize> = ids.iter().map(|&id| id as usize).collect();
    let pieces =
      tokenizer::pieces(|id| if id < self.tok.len() { self.tok.bytes(id) } else { &[] }, &tok_ids);
    let raw = pieces.concat();
    let mut segments = parse_window_output(&raw, Some(max_duration_ms));
    for seg in &mut segments {
      seg.start_ms = seg.start_ms.min(clip_ms);
      seg.end_ms = seg.end_ms.min(clip_ms).max(seg.start_ms);
    }
    (raw, segments)
  }

  /// Parses a decoded window's text and collapses its mel frames into compact speaker profiles.
  fn finish_window(
    &self,
    clip_ms: u32,
    max_duration_ms: u32,
    ids: &[u32],
    mel: &[f32],
  ) -> WindowOutput {
    let (raw, segments) = self.window_text(clip_ms, max_duration_ms, ids);
    let profiles = long::WindowProfiles::compute(
      &segments,
      mel,
      self.cfg.frontend.nb_max_frames,
      self.cfg.audio.mel_bins,
    );
    (raw, segments, profiles)
  }

  /// Collapses an `Active` wave item into `Done(WindowOutput)`, freeing its mel frames and decode
  /// state immediately. Piggybacked probes send their transcript (or retry request on scaled
  /// budget exhaustion) straight to their reply channel. Returns `true` when a probe slot was
  /// collapsed so the wave can recycle its entry.
  fn collapse(&self, item: &mut WaveItem<'_>) -> bool {
    if let Some(tx) = item.probe.take() {
      let retry_mel = match &mut item.state {
        WindowState::Active { mel, out, .. }
          if out.len() >= item.budget
            && item.budget < item.max_budget
            && out.last().copied() != Some(self.cfg.eos_token_id) =>
        {
          Some(std::mem::take(mel))
        }
        _ => None,
      };
      if let Some(mel) = retry_mel {
        let _ = tx.send(ProbeOutcome::RetryFullBudget(mel));
        item.state = WindowState::Done(self.empty_output());
        return true;
      }
      let transcript = match &item.state {
        WindowState::Active { out, .. } => {
          let (raw, segments) = self.window_text(item.clip_ms, item.max_duration_ms, out);
          self.transcript_from_window(raw, segments, item.clip_ms, None)
        }
        WindowState::Pending(_)
        | WindowState::Done(_)
        | WindowState::Retry
        | WindowState::Empty => Transcript::default(),
      };
      let _ = tx.send(ProbeOutcome::Done(Ok(transcript)));
      item.state = WindowState::Done(self.empty_output());
      return true;
    }
    let output = match &item.state {
      WindowState::Active { out, .. }
        if out.len() >= item.budget
          && item.budget < item.max_budget
          && out.last().copied() != Some(self.cfg.eos_token_id) =>
      {
        // Drop mel frames now and retry at `max_budget` via the single-window path once the wave
        // finishes, keeping batched and singleton decode semantics identical.
        item.state = WindowState::Retry;
        return false;
      }
      WindowState::Active { mel, out, .. } => {
        self.finish_window(item.clip_ms, item.max_duration_ms, out, mel)
      }
      WindowState::Pending(_) | WindowState::Empty => self.empty_output(),
      WindowState::Done(_) | WindowState::Retry => return false,
    };
    item.state = WindowState::Done(output);
    false
  }

  /// Consumes a probe wave item into its [`Transcript`].
  fn finish_probe(&self, item: WaveItem<'_>) -> Transcript {
    match item.state {
      WindowState::Active { out, .. } => {
        let (raw, segments) = self.window_text(item.clip_ms, item.max_duration_ms, &out);
        self.transcript_from_window(raw, segments, item.clip_ms, None)
      }
      WindowState::Pending(_) | WindowState::Done(_) | WindowState::Retry | WindowState::Empty => {
        Transcript::default()
      }
    }
  }

  /// Consumes a wave item into its [`WindowOutput`], collapsing it if still active.
  fn finish_item(&self, item: WaveItem<'_>) -> WindowOutput {
    match item.state {
      WindowState::Done(output) => output,
      WindowState::Active { mel, out, .. } => {
        self.finish_window(item.clip_ms, item.max_duration_ms, &out, &mel)
      }
      WindowState::Pending(_) | WindowState::Retry | WindowState::Empty => self.empty_output(),
    }
  }

  /// Runs inference on several windows together, in order, returning each window's
  /// `(raw_text, parsed_segments, mel_profiles)`. Only the GPU backend batches, and only the LM
  /// decode: the encoder already runs its chunks in one pass, and each window keeps its own KV
  /// cache, positions and stopping point.
  fn infer_windows(
    &self,
    windows: &[&[f32]],
    language: Option<&str>,
    hotwords: &[String],
  ) -> Result<Vec<WindowOutput>> {
    let mut out = Vec::with_capacity(windows.len());
    let gpu = match &self.backend {
      Backend::Gpu(b) if self.gpu_batched() => Some((&b.0, &b.1)),
      _ => None,
    };
    let suffix = self.prompt_suffix(language, hotwords);
    let Some((gpu, on)) = gpu else {
      for w in windows {
        let Some(prep) = self.prepare_with_suffix(w, &suffix)? else {
          out.push(self.empty_output());
          continue;
        };
        let decoded = self.decode_prepared(prep)?;
        out.push(self.finish_window(
          decoded.clip_ms,
          decoded.max_duration_ms,
          &decoded.out,
          &decoded.mel,
        ));
      }
      return Ok(out);
    };
    // Group consecutive non-silent windows into waves of up to `MAX_WAVE` so `on_gpu_group`
    // sizes capacity from the whole wave (never stranding a singleton window when `cols` steps
    // up by one 256-token bucket) and refills slots continuously as lanes finish.
    const MAX_WAVE: usize = 64;
    let mut i = 0;
    while i < windows.len() {
      let mut group: Vec<Prepared<'_>> = Vec::new();
      let mut j = i;
      let mut silent = false;
      while j < windows.len() && group.len() < MAX_WAVE {
        let Some(prep) = self.prepare_with_suffix(windows[j], &suffix)? else {
          silent = true;
          break;
        };
        group.push(prep);
        j += 1;
      }
      if group.is_empty() {
        // windows[i] is silent: it has no output of its own.
        out.push(self.empty_output());
        i += 1;
        continue;
      }
      if group.len() == 1 {
        // One window at a time keeps the single-window path exact.
        if let Some(prep) = group.pop() {
          let decoded = self.decode_prepared(prep)?;
          out.push(self.finish_window(
            decoded.clip_ms,
            decoded.max_duration_ms,
            &decoded.out,
            &decoded.mel,
          ));
        }
      } else {
        out.extend(self.on_gpu_group(gpu, on, group)?);
      }
      if silent {
        // Emit the silent window that ended the group now, keeping the output order.
        out.push(self.empty_output());
        i = j + 1;
      } else {
        i = j;
      }
    }
    Ok(out)
  }

  /// Whether this model runs batched GPU window decoding (GPU without ANE, and a head dim
  /// accepted by `batch_buffers_q8`).
  pub(crate) fn gpu_batched(&self) -> bool {
    matches!(self.backend, Backend::Gpu(_))
      && self.ane.is_none()
      && self.cfg.text.head_dim.is_multiple_of(32)
      && self.cfg.text.head_dim <= 128
  }

  /// KV-cache budget for batched decoding on the active backend, sized from reported dedicated
  /// VRAM when available so 4–6 GiB cards stay well within VRAM and 8+ GiB cards fill 8 lanes.
  fn kv_budget(&self) -> usize {
    match &self.backend {
      Backend::Gpu(b) => kv_budget_for_vram(b.0.vram_bytes()),
      _ => BATCH_KV_BUDGET,
    }
  }

  /// Lanes that fit `cols` Q8_0 KV caches within the backend's KV budget, up to the backend's
  /// VRAM-scaled cap ([`MAX_LANES`] at most).
  fn lanes_for(&self, cols: usize) -> usize {
    let sc_pairs = (self.cfg.text.head_dim / 32).div_ceil(2);
    let per_lane = self.cfg.text.layers
      * self.cfg.text.kv_heads
      * cols
      * (2 * self.cfg.text.head_dim + 8 * sc_pairs);
    let max_lanes = match &self.backend {
      Backend::Gpu(b) => max_lanes_for_vram(b.0.vram_bytes()),
      // The ANE and CPU paths decode one window at a time; keep their old ceiling.
      _ => 8,
    };
    (self.kv_budget() / per_lane.max(1)).clamp(1, max_lanes)
  }

  /// Merged audio tokens per 30 s encoder chunk of `samples` samples.
  fn chunk_toks(&self, samples: usize) -> Vec<usize> {
    let chunk_samples = self.cfg.frontend.n_samples;
    let samples_per_tok = self.cfg.frontend.hop * 2 * self.cfg.adaptor.merge_size;
    let max_tok = self.cfg.audio.max_src_pos / self.cfg.adaptor.merge_size;
    (0..samples.div_ceil(chunk_samples))
      .map(|i| ((samples - i * chunk_samples).min(chunk_samples) - 1) / samples_per_tok + 1)
      .map(|toks| toks.min(max_tok))
      .collect()
  }

  /// Token budget scaled to window duration (28 tok/s + 256 headroom, clamped to `[512, max]`),
  /// so shorter windows allocate compact KV caches and fit larger concurrent batches.
  fn window_budget(&self, samples: usize, prompt_len: usize) -> usize {
    let clip_s = samples as f64 / 16_000.0;
    let est = (clip_s * 28.0 + 256.0).ceil() as usize;
    let max = self.cfg.default_max_new_tokens as usize;
    est.clamp(512, max).min(self.max_ctx - prompt_len)
  }

  /// Windows [`infer_windows`](Self::infer_windows) can decode together for a window of `samples`
  /// samples, at least 1: the lanes its expected context columns fit in [`BATCH_KV_BUDGET`].
  pub(crate) fn batch_limit(
    &self,
    samples: usize,
    language: Option<&str>,
    hotwords: &[String],
  ) -> usize {
    if samples < HOP {
      return 1;
    }
    let audio: usize = self.chunk_toks(samples).iter().sum();
    let suffix = self.prompt_suffix(language, hotwords);
    let plan = build_plan(&self.cfg, &self.prefix, &suffix, audio);
    if plan.prompt_len + MIN_GEN_RESERVE > self.max_ctx {
      return 1;
    }
    let budget = self.window_budget(samples, plan.prompt_len);
    let cols = (plan.prompt_len + budget).next_multiple_of(256).min(self.max_ctx);
    self.lanes_for(cols)
  }

  fn run_ane(&self, mel_all: &[f32], chunk_toks: &[usize]) -> Result<Option<Vec<f32>>> {
    let Some(model) = &self.ane else {
      return Ok(None);
    };
    let total_audio: usize = chunk_toks.iter().sum();
    let (mels, h) = (self.cfg.audio.mel_bins, self.cfg.text.hidden);
    let mel_frames = self.cfg.frontend.nb_max_frames;
    let mut out = Vec::with_capacity(total_audio * h);
    for (ci, &toks) in chunk_toks.iter().enumerate() {
      let mel = &mel_all[ci * mel_frames * mels..][..mel_frames * mels];
      out.extend(ane::run(model, mel, &self.cfg, toks)?);
    }
    Ok(Some(out))
  }

  #[allow(clippy::too_many_arguments)]
  fn on_gpu(
    &self,
    gpu: &Gpu,
    on: &OnGpu,
    mel_all: &[f32],
    chunk_toks: &[usize],
    plan: &Plan,
    budget: usize,
    decode_guard: &mut DecodeGuard<'_>,
  ) -> Result<Vec<u32>> {
    let ane_audio = self.run_ane(mel_all, chunk_toks)?;
    let mut guard = on.arena.lock().unwrap_or_else(PoisonError::into_inner);
    self.on_gpu_locked(
      gpu,
      on,
      &mut guard,
      mel_all,
      ane_audio.as_deref(),
      chunk_toks,
      plan,
      budget,
      decode_guard,
    )
  }

  #[allow(clippy::too_many_arguments)]
  fn on_gpu_locked(
    &self,
    gpu: &Gpu,
    on: &OnGpu,
    guard: &mut MutexGuard<'_, Option<Arena>>,
    mel_all: &[f32],
    ane_audio: Option<&[f32]>,
    chunk_toks: &[usize],
    plan: &Plan,
    budget: usize,
    decode_guard: &mut DecodeGuard<'_>,
  ) -> Result<Vec<u32>> {
    let chunks = chunk_toks.len();
    let total_audio: usize = chunk_toks.iter().sum();
    let prefill = plan.prompt_len - 1;
    let cols = (plan.prompt_len + budget).next_multiple_of(256).min(self.max_ctx);
    let ids_len = plan.text_ids.len() + budget;
    let (mels, d, h) = (self.cfg.audio.mel_bins, self.cfg.audio.d_model, self.cfg.text.hidden);
    let (src, mel_frames, merge) =
      (self.cfg.audio.max_src_pos, self.cfg.frontend.nb_max_frames, self.cfg.adaptor.merge_size);

    let fit = |n: usize, prev: Option<usize>| n.max(prev.unwrap_or(0));
    let a = match guard.take() {
      Some(mut a)
        if a.enc.as_ref().is_none_or(|e| e.enc_chunks >= chunks)
          && a.max_audio >= total_audio
          && (a.lm.is_q8() || (a.lm.rows >= prefill && a.lm.cols >= cols))
          && a.ids_len >= ids_len =>
      {
        if a.lm.is_q8() && !a.single.as_ref().is_some_and(|s| s.rows >= prefill && s.cols >= cols) {
          let s_rows = fit(prefill, a.single.as_ref().map(|s| s.rows));
          let s_cols = fit(cols, a.single.as_ref().map(|s| s.cols)).min(self.max_ctx);
          a.single = None;
          a.steps_groups.clear();
          let table = rope_table(self.cfg.text.rope_theta, self.cfg.text.head_dim, s_cols);
          a.single = Some(on.lm.buffers(gpu, s_rows, s_cols, &table));
        }
        guard.insert(a)
      }
      old => {
        let enc_chunks =
          fit(chunks, old.as_ref().and_then(|a| a.enc.as_ref()).map(|e| e.enc_chunks));
        let max_audio = fit(total_audio, old.as_ref().map(|a| a.max_audio));
        let ids_len = fit(ids_len, old.as_ref().map(|a| a.ids_len));
        let (lm, single) = match old {
          Some(mut prev) if prev.lm.is_q8() => {
            let s_rows = fit(prefill, prev.single.as_ref().map(|s| s.rows));
            let s_cols = fit(cols, prev.single.as_ref().map(|s| s.cols)).min(self.max_ctx);
            let single = match prev.single.take() {
              Some(s) if s.rows >= prefill && s.cols >= cols => s,
              _ => {
                let table = rope_table(self.cfg.text.rope_theta, self.cfg.text.head_dim, s_cols);
                on.lm.buffers(gpu, s_rows, s_cols, &table)
              }
            };
            (prev.lm, Some(single))
          }
          old => {
            let rows = fit(prefill, old.as_ref().map(|a| a.lm.rows));
            let cols = fit(cols, old.as_ref().map(|a| a.lm.cols)).min(self.max_ctx);
            drop(old);
            let table = rope_table(self.cfg.text.rope_theta, self.cfg.text.head_dim, cols);
            (on.lm.buffers(gpu, rows, cols, &table), None)
          }
        };

        let audio_rows = max_audio.next_multiple_of(64);
        let enc = if ane_audio.is_some() {
          None
        } else {
          let hd = d / self.cfg.audio.heads;
          let batch_max = if gpu.supports_batched_attention(hd) { enc_chunks.min(4) } else { 1 };
          let enc_rows = (batch_max * src).next_multiple_of(64);
          let enc_t = transformer::Buffers {
            x: gpu.buffer(enc_rows * d),
            y: gpu.buffer(enc_rows * d),
            qkv: gpu.buffer((enc_rows * 3 * d).max(2 * src * (3 * mels).next_multiple_of(32))),
            h: gpu.buffer((batch_max * src * self.cfg.audio.ffn).max(2 * src * d)),
            s: gpu.buffer(gpu.scores_len(src, self.cfg.audio.heads, hd, false)),
          };
          Some(EncArena {
            enc_mel: gpu.buffer(mel_frames * mels),
            enc_t,
            enc_mels: gpu.buffer(enc_chunks * mel_frames * mels),
            enc_chunks,
            adaptor_in: gpu.buffer((audio_rows * merge) * d),
            adaptor_out: gpu.buffer(audio_rows * h),
          })
        };
        guard.insert(Arena {
          enc,
          adaptor_h: gpu.buffer(audio_rows * h),
          max_audio,
          lm,
          single,
          ids: gpu.buffer(ids_len),
          ids_len,
          read: gpu.readback(ids_len),
          steps_groups: Groups::new(),
          wave_groups: Groups::new(),
          wave_out: None,
          prefill_x: Vec::new(),
        })
      }
    };
    let lm = a.single.as_ref().unwrap_or(&a.lm);

    if let Some(emb) = &ane_audio {
      gpu.write(&a.adaptor_h, emb);
    } else if let Some(enc) = &a.enc {
      gpu.write(&enc.enc_mels, mel_all);
    }
    let bits: Vec<f32> = plan.text_ids.iter().map(|&id| f32::from_bits(id)).collect();
    gpu.write(&a.ids, &bits);

    let vocab = on.lm.vocab;
    let last_slot = plan.text_ids.len() - 1;
    let mut first_groups = Groups::new();
    let mut out = Vec::new();
    let start_pos = plan.prompt_len - 1;
    let mut push_batch = |out: &mut Vec<u32>, vals: &[f32]| -> bool {
      vals.iter().any(|&val| decode_guard.push(out, val.to_bits()))
    };

    if budget == 0 {
      return Ok(out);
    }
    let n0 = AHEAD.min(budget);
    let got = gpu.run(&mut first_groups, &a.ids, &a.read, last_slot + n0 + 1, |pass| {
      if ane_audio.is_none()
        && let (Some(enc), Some(encoder), Some(adaptor)) = (&a.enc, &on.encoder, &on.adaptor)
      {
        let pos_buf = &encoder.pos_buf;
        let hd = d / self.cfg.audio.heads;
        let batch_max = if gpu.supports_batched_attention(hd) { 4 } else { 1 };
        let mut dst_row = 0usize;
        if batch_max > 1 && chunks > 1 {
          let mut ci = 0;
          while ci < chunks {
            let batch = (chunks - ci).min(batch_max);
            for b in 0..batch {
              pass.copy_rows(
                &enc.enc_mels,
                &enc.enc_mel,
                &[((ci + b) * mel_frames, 0, mel_frames)],
                mels,
              );
              pass.copy_rows(pos_buf, &enc.enc_t.y, &[(0, 0, src)], d);
              encoder.record_conv(pass, &enc.enc_mel, &enc.enc_t, &enc.enc_t.y, mels, src);
              pass.copy_rows(&enc.enc_t.y, &enc.enc_t.x, &[(0, b * src, src)], d);
            }
            encoder.blocks.record_batched(pass, &enc.enc_t, src, batch);
            let mut copies = Vec::with_capacity(batch);
            for (b, &toks) in chunk_toks[ci..ci + batch].iter().enumerate() {
              let enc_frames = toks * merge;
              copies.push((b * src, dst_row, enc_frames));
              dst_row += enc_frames;
            }
            pass.copy_rows(&enc.enc_t.y, &enc.adaptor_in, &copies, d);
            ci += batch;
          }
        } else {
          for (ci, &toks) in chunk_toks.iter().enumerate() {
            pass.copy_rows(&enc.enc_mels, &enc.enc_mel, &[(ci * mel_frames, 0, mel_frames)], mels);
            pass.copy_rows(pos_buf, &enc.enc_t.x, &[(0, 0, src)], d);
            encoder.record(pass, &enc.enc_mel, &enc.enc_t, mels, src);
            let enc_frames = toks * merge;
            pass.copy_rows(&enc.enc_t.y, &enc.adaptor_in, &[(0, dst_row, enc_frames)], d);
            dst_row += enc_frames;
          }
        }
        adaptor.record(pass, &enc.adaptor_in, &a.adaptor_h, &enc.adaptor_out, total_audio, h);
      }
      pass.copy_rows(&a.adaptor_h, &lm.x, &plan.audio_copies, h);
      for &(ids_off, row, len) in &plan.text_spans {
        on.lm.record_embed(pass, lm, (&a.ids, ids_off), len, row);
      }
      on.lm.record_rows(pass, lm, prefill, 0);
      for i in 0..n0 {
        on.lm.record_step(pass, lm, (&a.ids, last_slot + i), start_pos + i);
        pass.argmax(&lm.logits, (&a.ids, last_slot + i + 1), vocab);
      }
    })?;
    if push_batch(&mut out, &got[last_slot + 1..]) || out.len() >= budget {
      return Ok(out);
    }

    let step_batch = |off: usize| AHEAD.min(budget - off);
    let mut cur_off = out.len();
    let mut cur_n = step_batch(cur_off);
    let mut rec =
      gpu.record(&mut a.steps_groups, &a.ids, &a.read, last_slot + cur_off + cur_n + 1, |pass| {
        for i in 0..cur_n {
          on.lm.record_step(pass, lm, (&a.ids, last_slot + cur_off + i), start_pos + cur_off + i);
          pass.argmax(&lm.logits, (&a.ids, last_slot + cur_off + i + 1), vocab);
        }
      });
    loop {
      let next_off = cur_off + cur_n;
      let next_n = step_batch(next_off);
      let mut next_rec = None;
      let got = gpu.finish(rec, &a.read, || {
        if next_n > 0 {
          next_rec = Some(gpu.record(
            &mut a.steps_groups,
            &a.ids,
            &a.read,
            last_slot + next_off + next_n + 1,
            |pass| {
              for i in 0..next_n {
                on.lm.record_step(
                  pass,
                  lm,
                  (&a.ids, last_slot + next_off + i),
                  start_pos + next_off + i,
                );
                pass.argmax(&lm.logits, (&a.ids, last_slot + next_off + i + 1), vocab);
              }
            },
          ));
        }
      })?;
      if push_batch(&mut out, &got[last_slot + cur_off + 1..]) {
        return Ok(out);
      }
      let Some(nr) = next_rec else {
        break;
      };
      cur_off = next_off;
      cur_n = next_n;
      rec = nr;
    }
    Ok(out)
  }

  /// Acquires `on.arena` without bypassing a drained incompatible probe's direct handoff ticket,
  /// rechecking `waiting_direct` after locking and releasing `on.arena` if a ticket arrived while
  /// waiting.
  fn lock_arena_fair<'a>(&self, on: &'a OnGpu) -> MutexGuard<'a, Option<Arena>> {
    loop {
      self.probes.wait_turn();
      let guard = on.arena.lock().unwrap_or_else(PoisonError::into_inner);
      if !self.probes.has_waiting_direct() {
        return guard;
      }
      drop(guard);
    }
  }

  /// Decodes `group` continuously across up to [`MAX_LANES`] GPU slots (`self.lanes_for(cap)`):
  /// each lane keeps its own KV cache and stopping guard, and whenever a lane finishes while more
  /// windows remain in `group`, the next queued window is prefilled into that exact free slot so
  /// all slots stay busy across the wave. Mel frames are computed lazily on lane entry and dropped
  /// into compact speaker profiles as soon as each lane finishes. The stitcher still runs on the
  /// results in order in [`long`].
  fn on_gpu_group<'a>(
    &'a self,
    gpu: &Gpu,
    on: &OnGpu,
    group: Vec<Prepared<'a>>,
  ) -> Result<Vec<WindowOutput>> {
    // Schedule longest prompts first (LPT) so long windows enter slots immediately and shorter
    // windows fill tails, while writing outputs back into `items[wi]` in chronological order.
    let mut order: Vec<usize> = (0..group.len()).collect();
    order.sort_by(|&a, &b| group[b].plan.prompt_len.cmp(&group[a].plan.prompt_len).then(a.cmp(&b)));

    let group_len = group.len();
    let group_cols: Vec<usize> = group.iter().map(|w| w.cols).collect();
    let group_pcm: Vec<&'a [f32]> = group.iter().map(|w| w.pcm).collect();
    let (mels, d, h) = (self.cfg.audio.mel_bins, self.cfg.audio.d_model, self.cfg.text.hidden);
    let (src, mel_frames, merge) =
      (self.cfg.audio.max_src_pos, self.cfg.frontend.nb_max_frames, self.cfg.adaptor.merge_size);
    let hd = d / self.cfg.audio.heads;

    let mut items: Vec<WaveItem<'a>> = group
      .into_iter()
      .map(|p| {
        let max_budget =
          (self.cfg.default_max_new_tokens as usize).min(self.max_ctx - p.plan.prompt_len);
        let mut item = WaveItem::from(p);
        item.max_budget = max_budget;
        item
      })
      .collect();
    let mut free_probes: Vec<usize> = Vec::new();
    let mut next_order = 0usize;
    let mut consecutive_probes = 0usize;

    while next_order < order.len() {
      let rem = &order[next_order..];
      let cap = rem.iter().map(|&wi| group_cols[wi]).max().unwrap();
      let lanes = rem.len().min(self.lanes_for(cap));
      let rem_init = &rem[..lanes];
      let ids_len = lanes * cap;
      let max_prefill = rem.iter().map(|&wi| items[wi].plan.prompt_len - 1).max().unwrap();
      let init_chunks: usize = rem_init.iter().map(|&wi| items[wi].chunk_toks.len()).sum();
      let max_single_chunks: usize =
        rem.iter().map(|&wi| items[wi].chunk_toks.len()).max().unwrap();
      let total_chunks = init_chunks.max(max_single_chunks);
      let max_audio =
        rem.iter().map(|&wi| items[wi].chunk_toks.iter().sum::<usize>()).max().unwrap();

      let mut guard = self.lock_arena_fair(on);
      let a = match guard.take() {
        Some(a)
          if a.enc.as_ref().is_none_or(|e| e.enc_chunks >= total_chunks)
            && a.max_audio >= max_audio
            && a.lm.rows >= max_prefill
            && a.lm.cols >= cap
            && a.lm.lanes >= lanes
            && a.lm.is_q8()
            && a.ids_len >= ids_len =>
        {
          guard.insert(a)
        }
        old => {
          let fit = |n: usize, prev: Option<usize>| n.max(prev.unwrap_or(0));
          let enc_chunks =
            fit(total_chunks, old.as_ref().and_then(|a| a.enc.as_ref()).map(|e| e.enc_chunks));
          let max_audio = fit(max_audio, old.as_ref().map(|a| a.max_audio));
          let rows = fit(max_prefill, old.as_ref().map(|a| a.lm.rows));
          // Shrink `cols` after a much wider prior request so high-water latching doesn't starve
          // concurrent batch size on later shorter windows or overshoot the KV budget.
          let prev_cols = old
            .as_ref()
            .map(|a| a.lm.cols)
            .filter(|&pc| pc <= cap.saturating_mul(2) && self.lanes_for(pc) >= lanes);
          let cols = fit(cap, prev_cols).min(self.max_ctx);
          let lanes =
            fit(lanes, old.as_ref().map(|a| a.lm.lanes)).min(self.lanes_for(cols)).max(lanes);
          let ids_len = fit(ids_len, old.as_ref().map(|a| a.ids_len));
          drop(old);

          let audio_rows = max_audio.next_multiple_of(64);
          let batch_max = if gpu.supports_batched_attention(hd) { enc_chunks.min(4) } else { 1 };
          let enc_rows = (batch_max * src).next_multiple_of(64);
          let enc_t = transformer::Buffers {
            x: gpu.buffer(enc_rows * d),
            y: gpu.buffer(enc_rows * d),
            qkv: gpu.buffer((enc_rows * 3 * d).max(2 * src * (3 * mels).next_multiple_of(32))),
            h: gpu.buffer((batch_max * src * self.cfg.audio.ffn).max(2 * src * d)),
            s: gpu.buffer(gpu.scores_len(src, self.cfg.audio.heads, hd, false)),
          };
          let enc = Some(EncArena {
            enc_mel: gpu.buffer(mel_frames * mels),
            enc_t,
            enc_mels: gpu.buffer(enc_chunks * mel_frames * mels),
            enc_chunks,
            adaptor_in: gpu.buffer((audio_rows * merge) * d),
            adaptor_out: gpu.buffer(audio_rows * h),
          });
          let table = rope_table(self.cfg.text.rope_theta, self.cfg.text.head_dim, cols);
          guard.insert(Arena {
            enc,
            adaptor_h: gpu.buffer(audio_rows * h),
            max_audio,
            lm: on.lm.batch_buffers_q8(gpu, rows, cols, lanes, &table),
            single: None,
            ids: gpu.buffer(ids_len),
            ids_len,
            read: gpu.readback(ids_len),
            steps_groups: Groups::new(),
            wave_groups: Groups::new(),
            wave_out: None,
            prefill_x: Vec::new(),
          })
        }
      };

      let max_enc_chunks = a.enc.as_ref().map_or(usize::MAX, |e| e.enc_chunks);
      let max_audio_cap = a.max_audio;
      let max_rows_cap = a.lm.rows;
      let has_enc = a.enc.is_some();
      let _wave = WaveGuard::enter(&self.probes);

      // Drain waiting probes into initial lanes without overrunning `enc_chunks` for remaining
      // original slots and without letting sustained probe traffic starve transcription windows.
      let mut init_slots: Vec<usize> = Vec::with_capacity(lanes);
      let mut rem_chunks = max_enc_chunks;
      let mut drain_for_probe =
        self.probes.has_incompatible(max_enc_chunks, max_audio_cap, max_rows_cap, cap);
      let mut tail_probes = 0usize;
      for l in 0..lanes {
        let orig_tail: usize = if has_enc {
          order[next_order..next_order + (lanes - 1 - l)]
            .iter()
            .map(|&wi| items[wi].chunk_toks.len())
            .sum()
        } else {
          0
        };
        let probe_chunks_cap =
          if has_enc { rem_chunks.saturating_sub(orig_tail) } else { usize::MAX };
        let allow_probe = consecutive_probes == 0 || next_order >= order.len();
        let picked = if allow_probe {
          self.probes.pop_fitting(probe_chunks_cap, max_audio_cap, max_rows_cap, cap)
        } else {
          None
        };
        if let Some(job) = picked {
          if has_enc {
            rem_chunks -= job.chunk_toks.len();
          }
          let wi = alloc_probe_item(&mut items, &mut free_probes, job);
          init_slots.push(wi);
          consecutive_probes += 1;
        } else {
          let wi = order[next_order];
          if has_enc {
            rem_chunks -= items[wi].chunk_toks.len();
          }
          init_slots.push(wi);
          next_order += 1;
          consecutive_probes = 0;
        }
      }
      let init = init_slots.as_slice();

      // Each initial lane's prompt, lane-major, with room for its generated tokens after it.
      let mut bits = vec![0.0f32; ids_len];
      for (lane, &wi) in init.iter().enumerate() {
        for (j, &id) in items[wi].plan.text_ids.iter().enumerate() {
          bits[lane * cap + j] = f32::from_bits(id);
        }
      }
      gpu.write(&a.ids, &bits);

      // Encoder, adaptor and prompt prefill of each initial lane into its own cache. With batched
      // attention, the encoder chunks of the lanes that fit one pass of the weights batch into it,
      // then each lane's adaptor and prompt prefill follow in order; a lane with more chunks runs
      // alone, batching within itself.
      let batch_max = if gpu.supports_batched_attention(hd) { 4 } else { 1 };
      let small: Vec<bool> =
        init.iter().map(|&wi| items[wi].chunk_toks.len() <= batch_max).collect();
      let grouped = batch_max > 1 && lanes > 1 && small.iter().any(|&s| s);
      let mut mel_base = Vec::with_capacity(lanes);
      if grouped {
        let mut base = 0usize;
        for (l, &wi) in init.iter().enumerate() {
          mel_base.push(base);
          if small[l] {
            base += items[wi].chunk_toks.len();
            let mel = self.activate(&mut items[wi]);
            if let Some(enc) = &a.enc {
              gpu.write_at(&enc.enc_mels, mel_base[l] * mel_frames * mels, mel);
            }
          }
        }
      }

      let mut wave_groups = std::mem::take(&mut a.wave_groups);
      let mut prefill_x = std::mem::take(&mut a.prefill_x);
      if grouped {
        // Reserve extra residual buffers only when a grouped batch actually holds >1 lane; slot 0
        // always uses `a.lm.x`.
        let need_x = if a.enc.is_some() {
          batch_max.saturating_sub(1)
        } else {
          small.iter().filter(|&&s| s).count().saturating_sub(1)
        };
        while prefill_x.len() < need_x {
          prefill_x.push(gpu.buffer(a.lm.rows * h));
        }
        gpu.run(&mut wave_groups, &a.ids, &a.read, 1, |pass| {
          // Stage a lane's prompt into `x` from the adaptor's rows in `a.adaptor_h`.
          let stage_prompt = |pass: &mut Pass, lane: usize, x: &Buffer| -> usize {
            let w = &items[init[lane]];
            pass.copy_rows(&a.adaptor_h, x, &w.plan.audio_copies, h);
            for &(ids_off, row, len) in &w.plan.text_spans {
              on.lm.record_embed_into(pass, &a.lm, x, (&a.ids, lane * cap + ids_off), len, row);
            }
            w.plan.prompt_len - 1
          };
          let (Some(enc), Some(encoder), Some(adaptor)) = (&a.enc, &on.encoder, &on.adaptor) else {
            let mut staged = Vec::new();
            for (lane, &is_small) in small.iter().enumerate().take(lanes) {
              if is_small {
                let x = if staged.is_empty() { &a.lm.x } else { &prefill_x[staged.len() - 1] };
                let rows = stage_prompt(pass, lane, x);
                staged.push(PrefillLane { rows, pos: 0, lane, x });
              }
            }
            if !staged.is_empty() {
              on.lm.record_prefill(pass, &a.lm, &staged);
            }
            return;
          };
          let pos_buf = &encoder.pos_buf;
          let mut lane = 0;
          while lane < lanes {
            if !small[lane] {
              lane += 1;
              continue;
            }
            // Whole lanes whose chunks fit this pass.
            let mut take = 0;
            let mut total = 0;
            while lane + take < lanes
              && small[lane + take]
              && total + items[init[lane + take]].chunk_toks.len() <= batch_max
            {
              total += items[init[lane + take]].chunk_toks.len();
              take += 1;
            }
            let mut row = 0;
            for l in lane..lane + take {
              for ci in 0..items[init[l]].chunk_toks.len() {
                pass.copy_rows(
                  &enc.enc_mels,
                  &enc.enc_mel,
                  &[((mel_base[l] + ci) * mel_frames, 0, mel_frames)],
                  mels,
                );
                pass.copy_rows(pos_buf, &enc.enc_t.y, &[(0, 0, src)], d);
                encoder.record_conv(pass, &enc.enc_mel, &enc.enc_t, &enc.enc_t.y, mels, src);
                pass.copy_rows(&enc.enc_t.y, &enc.enc_t.x, &[(0, row * src, src)], d);
                row += 1;
              }
            }
            encoder.blocks.record_batched(pass, &enc.enc_t, src, total);
            let mut y = 0;
            let mut staged = Vec::with_capacity(take);
            for (k, (l, &wi)) in init.iter().enumerate().skip(lane).take(take).enumerate() {
              let item = &items[wi];
              let mut copies = Vec::with_capacity(item.chunk_toks.len());
              let mut dst = 0;
              for &toks in &item.chunk_toks {
                let enc_frames = toks * merge;
                copies.push((y * src, dst, enc_frames));
                dst += enc_frames;
                y += 1;
              }
              pass.copy_rows(&enc.enc_t.y, &enc.adaptor_in, &copies, d);
              let total_audio: usize = item.chunk_toks.iter().sum();
              adaptor.record(pass, &enc.adaptor_in, &a.adaptor_h, &enc.adaptor_out, total_audio, h);
              let x = if k == 0 { &a.lm.x } else { &prefill_x[k - 1] };
              let rows = stage_prompt(pass, l, x);
              staged.push(PrefillLane { rows, pos: 0, lane: l, x });
            }
            on.lm.record_prefill(pass, &a.lm, &staged);
            lane += take;
          }
        })?;
      }
      let prefill_one = |groups: &mut Groups,
                         w: &mut WaveItem<'a>,
                         lane: usize,
                         id_src: &Buffer,
                         id_base: usize|
       -> Result<()> {
        let total_audio: usize = w.chunk_toks.iter().sum();
        let prefill = w.plan.prompt_len - 1;
        let mel = self.activate(w);
        if let Some(enc) = &a.enc {
          gpu.write(&enc.enc_mels, mel);
        }
        let w: &WaveItem<'a> = w;
        gpu.run(groups, &a.ids, &a.read, 1, |pass| {
          if let (Some(enc), Some(encoder), Some(adaptor)) = (&a.enc, &on.encoder, &on.adaptor) {
            let pos_buf = &encoder.pos_buf;
            let chunks = w.chunk_toks.len();
            let mut dst_row = 0usize;
            if batch_max > 1 && chunks > 1 {
              let mut ci = 0;
              while ci < chunks {
                let batch = (chunks - ci).min(batch_max);
                for b in 0..batch {
                  pass.copy_rows(
                    &enc.enc_mels,
                    &enc.enc_mel,
                    &[((ci + b) * mel_frames, 0, mel_frames)],
                    mels,
                  );
                  pass.copy_rows(pos_buf, &enc.enc_t.y, &[(0, 0, src)], d);
                  encoder.record_conv(pass, &enc.enc_mel, &enc.enc_t, &enc.enc_t.y, mels, src);
                  pass.copy_rows(&enc.enc_t.y, &enc.enc_t.x, &[(0, b * src, src)], d);
                }
                encoder.blocks.record_batched(pass, &enc.enc_t, src, batch);
                let mut copies = Vec::with_capacity(batch);
                for (b, &toks) in w.chunk_toks[ci..ci + batch].iter().enumerate() {
                  let enc_frames = toks * merge;
                  copies.push((b * src, dst_row, enc_frames));
                  dst_row += enc_frames;
                }
                pass.copy_rows(&enc.enc_t.y, &enc.adaptor_in, &copies, d);
                ci += batch;
              }
            } else {
              for (ci, &toks) in w.chunk_toks.iter().enumerate() {
                pass.copy_rows(
                  &enc.enc_mels,
                  &enc.enc_mel,
                  &[(ci * mel_frames, 0, mel_frames)],
                  mels,
                );
                pass.copy_rows(pos_buf, &enc.enc_t.x, &[(0, 0, src)], d);
                encoder.record(pass, &enc.enc_mel, &enc.enc_t, mels, src);
                let enc_frames = toks * merge;
                pass.copy_rows(&enc.enc_t.y, &enc.adaptor_in, &[(0, dst_row, enc_frames)], d);
                dst_row += enc_frames;
              }
            }
            adaptor.record(pass, &enc.adaptor_in, &a.adaptor_h, &enc.adaptor_out, total_audio, h);
          }
          pass.copy_rows(&a.adaptor_h, &a.lm.x, &w.plan.audio_copies, h);
          for &(ids_off, row, len) in &w.plan.text_spans {
            on.lm.record_embed(pass, &a.lm, (id_src, id_base + ids_off), len, row);
          }
          on.lm.record_rows_at(pass, &a.lm, prefill, 0, lane);
        })?;
        Ok(())
      };

      for (lane, &wi) in init.iter().enumerate() {
        if grouped && small[lane] {
          continue;
        }
        prefill_one(&mut wave_groups, &mut items[wi], lane, &a.ids, lane * cap)?;
      }

      // Steps for all active slots using contiguous `qwen3_batch.wgsl` kernels (GQA-paired
      // attention, fused Q/K norm + RoPE + pack, 2-stage batched argmax, compact readback),
      // live-lane compaction (finished lanes consume zero projection/attention work), per-ping
      // bind-group caches, and continuous slot refill as queued windows become ready.
      let vocab = on.lm.vocab;
      let width = on.lm.logits_width();
      let mut slot_item: Vec<Option<usize>> = init.iter().map(|&wi| Some(wi)).collect();
      let mut slot_ids: Option<Buffer> = (items.len() > lanes).then(|| gpu.buffer(cap));
      let mut cur_tok: Vec<u32> =
        init.iter().map(|&wi| *items[wi].plan.text_ids.last().unwrap()).collect();
      let mut cur_pos: Vec<usize> = init.iter().map(|&wi| items[wi].plan.prompt_len - 1).collect();
      let mut active_mask: u32 = 0;
      for (lane, &wi) in init.iter().enumerate() {
        if items[wi].budget > 0 {
          active_mask |= 1u32 << lane;
        } else {
          if self.collapse(&mut items[wi]) && wi >= group_len {
            free_probes.push(wi);
          }
          slot_item[lane] = None;
        }
      }
      let (out_bufs, pos_bufs, read_fast, wave_cap) = match a.wave_out.take() {
        Some((ob, pb, rf, cap)) if cap >= lanes => (ob, pb, rf, cap),
        _ => (
          [gpu.buffer((AHEAD_WIDE + 1) * lanes), gpu.buffer((AHEAD_WIDE + 1) * lanes)],
          [gpu.buffer(lanes), gpu.buffer(lanes)],
          gpu.readback((AHEAD_WIDE + 1) * lanes),
          lanes,
        ),
      };
      let mut tok_bits = vec![0.0f32; lanes];
      let mut pos_bits = vec![0.0f32; lanes];
      let mut ping = 0usize;

      let discrete = gpu.info().kind == DeviceKind::DiscreteGpu;
      let batch_len =
        |items: &[WaveItem<'_>], slots: &[Option<usize>], mask: u32, after: usize| -> usize {
          if mask == 0 {
            return 0;
          }
          // Non-discrete / integrated GPUs (and DX12 TDR watchdogs) stay at `AHEAD`.
          let ahead = if discrete { ahead_for(mask) } else { AHEAD };
          ahead.min(
            slots
              .iter()
              .enumerate()
              .filter_map(|(l, &opt)| ((mask >> l) & 1 != 0).then_some(opt?))
              .map(|wi| items[wi].remaining_budget(after))
              .min()
              .unwrap_or(0),
          )
        };

      struct Pending {
        rec: crate::gpu::Recorded,
        n: usize,
        max_pos: usize,
        active_mask: u32,
        active_lanes: Vec<usize>,
        ping: usize,
      }
      let mut pending: Option<Pending> = None;

      while active_mask != 0 {
        let (rec, cur_n, rec_mask, rec_lanes, cur_ping) = if let Some(p) = pending.take() {
          (p.rec, p.n, p.active_mask, p.active_lanes, p.ping)
        } else {
          let n = batch_len(&items, &slot_item, active_mask, 0);
          if n == 0 {
            break;
          }
          let mut active_lanes = Vec::with_capacity(lanes);
          let mut max_pos = 0usize;
          for lane in 0..lanes {
            pos_bits[lane] = f32::from_bits(cur_pos[lane] as u32);
            if ((active_mask >> lane) & 1) != 0 {
              tok_bits[active_lanes.len()] = f32::from_bits(cur_tok[lane]);
              active_lanes.push(lane);
              max_pos = max_pos.max(cur_pos[lane]);
            }
          }
          let na = active_lanes.len();
          let compact_mask = (1u32 << na) - 1;
          gpu.write(&out_bufs[ping], &tok_bits[..na]);
          gpu.write(&pos_bufs[ping], &pos_bits);
          let rec =
            gpu.record(&mut wave_groups, &out_bufs[ping], &read_fast, (n + 1) * na, |pass| {
              for k in 0..n {
                on.lm.record_batch_step_fast(
                  pass,
                  &a.lm,
                  &active_lanes,
                  (&out_bufs[ping], k * na),
                  &pos_bufs[ping],
                  max_pos + k,
                );
                pass.q35_argmax_b(
                  &a.lm.logits,
                  &a.lm.arg_scratch,
                  &out_bufs[ping],
                  na,
                  vocab,
                  width,
                  (k + 1) * na,
                  compact_mask,
                );
                pass.q35_inc_pos(&pos_bufs[ping], lanes, active_mask);
              }
            });
          (rec, n, active_mask, active_lanes, ping)
        };

        let na = rec_lanes.len();
        let compact_mask = (1u32 << na) - 1;
        let mut next: Option<Pending> = None;
        let got = gpu.finish(rec, &read_fast, || {
          let next_n = batch_len(&items, &slot_item, rec_mask, cur_n);
          if next_n == 0 {
            return;
          }
          let mut next_max_pos = 0usize;
          for lane in 0..lanes {
            if ((rec_mask >> lane) & 1) != 0 {
              let pos_after = cur_pos[lane] + cur_n;
              next_max_pos = next_max_pos.max(pos_after);
              pos_bits[lane] = f32::from_bits(pos_after as u32);
            } else {
              pos_bits[lane] = f32::from_bits(cur_pos[lane] as u32);
            }
          }
          if next_max_pos + next_n >= a.lm.cols {
            return;
          }
          let next_ping = 1 - cur_ping;
          gpu.write(&pos_bufs[next_ping], &pos_bits);
          let rec2 = gpu.record(
            &mut wave_groups,
            &out_bufs[next_ping],
            &read_fast,
            (next_n + 1) * na,
            |pass| {
              pass.q35_copy_u32(&out_bufs[cur_ping], cur_n * na, &out_bufs[next_ping], 0, na);
              for k in 0..next_n {
                on.lm.record_batch_step_fast(
                  pass,
                  &a.lm,
                  &rec_lanes,
                  (&out_bufs[next_ping], k * na),
                  &pos_bufs[next_ping],
                  next_max_pos + k,
                );
                pass.q35_argmax_b(
                  &a.lm.logits,
                  &a.lm.arg_scratch,
                  &out_bufs[next_ping],
                  na,
                  vocab,
                  width,
                  (k + 1) * na,
                  compact_mask,
                );
                pass.q35_inc_pos(&pos_bufs[next_ping], lanes, rec_mask);
              }
            },
          );
          next = Some(Pending {
            rec: rec2,
            n: next_n,
            max_pos: next_max_pos,
            active_mask: rec_mask,
            active_lanes: rec_lanes.clone(),
            ping: next_ping,
          });
          // The CPU waits for the GPU here anyway: compute the mel frames of the next queued
          // windows now, so refilling their lanes later is a move rather than an FFT. A probe
          // that steals a slot first just leaves the precomputed frames parked in its item.
          for &wi in order[next_order..].iter().take(2) {
            if items[wi].budget > 0
              && matches!(items[wi].state, WindowState::Pending(PendingInput::Pcm(_)))
            {
              let _ = self.activate(&mut items[wi]);
            }
          }
        })?;

        let mut stopped = false;
        for (ci, &lane) in rec_lanes.iter().enumerate() {
          let Some(wi) = slot_item[lane] else { continue };
          let item = &mut items[wi];
          let WindowState::Active { guard, out, .. } = &mut item.state else {
            continue;
          };
          let mut finished = false;
          for s in 0..cur_n {
            let token = got[(s + 1) * na + ci].to_bits();
            if guard.push(out, token) {
              finished = true;
              break;
            }
            cur_tok[lane] = token;
            cur_pos[lane] += 1;
          }
          if finished {
            if self.collapse(item) && wi >= group_len {
              free_probes.push(wi);
            }
            active_mask &= !(1u32 << lane);
            slot_item[lane] = None;
            stopped = true;
          }
        }

        // Refill free slots fairly with queued probes and remaining transcription windows, or stop
        // refilling transcription windows when an incompatible probe needs the arena directly.
        let mut refilled = false;
        {
          let mut to_refill: Vec<(usize, usize)> = Vec::new();
          for (lane, slot) in slot_item.iter().enumerate() {
            if slot.is_some() {
              continue;
            }
            if !drain_for_probe
              && self.probes.has_incompatible(max_enc_chunks, max_audio_cap, max_rows_cap, cap)
            {
              drain_for_probe = true;
            }
            let allow_probe = !drain_for_probe
              && ((next_order < order.len() && consecutive_probes == 0)
                || (next_order >= order.len() && tail_probes < lanes));
            if allow_probe
              && let Some(job) =
                self.probes.pop_fitting(max_enc_chunks, max_audio_cap, max_rows_cap, cap)
            {
              let wi = alloc_probe_item(&mut items, &mut free_probes, job);
              if items[wi].budget == 0 {
                if self.collapse(&mut items[wi]) && wi >= group_len {
                  free_probes.push(wi);
                }
              } else {
                to_refill.push((lane, wi));
                if next_order >= order.len() {
                  tail_probes += 1;
                } else {
                  consecutive_probes += 1;
                }
              }
              continue;
            }
            if drain_for_probe {
              continue;
            }
            while next_order < order.len() {
              let wi = order[next_order];
              next_order += 1;
              if items[wi].budget == 0 {
                continue;
              }
              to_refill.push((lane, wi));
              consecutive_probes = 0;
              break;
            }
          }
          if to_refill.len() == 1 {
            let sids = slot_ids.get_or_insert_with(|| gpu.buffer(cap));
            let (lane, wi) = to_refill[0];
            let w = &mut items[wi];
            let mut rbits = vec![0.0f32; cap];
            for (j, &id) in w.plan.text_ids.iter().enumerate() {
              rbits[j] = f32::from_bits(id);
            }
            gpu.write(sids, &rbits);
            prefill_one(&mut wave_groups, w, lane, sids, 0)?;
            slot_item[lane] = Some(wi);
            cur_tok[lane] = *w.plan.text_ids.last().unwrap();
            cur_pos[lane] = w.plan.prompt_len - 1;
            active_mask |= 1u32 << lane;
            refilled = true;
          } else if to_refill.len() > 1 {
            // Write each refilled lane's prompt IDs into `a.ids` at `lane * cap` (idle during
            // decode) and batch encoder chunks up to `batch_max` into one pass.
            let mut r_bits = vec![0.0f32; ids_len];
            for &(lane, wi) in &to_refill {
              for (j, &id) in items[wi].plan.text_ids.iter().enumerate() {
                r_bits[lane * cap + j] = f32::from_bits(id);
              }
            }
            gpu.write(&a.ids, &r_bits);
            let max_enc = a.enc.as_ref().map_or(0, |e| e.enc_chunks);
            let mut idx = 0;
            while idx < to_refill.len() {
              let mut end = idx;
              let mut chunks_sum = 0usize;
              while end < to_refill.len() {
                let c = items[to_refill[end].1].chunk_toks.len();
                if end > idx && chunks_sum + c > max_enc {
                  break;
                }
                chunks_sum += c;
                end += 1;
                if c > batch_max {
                  break;
                }
              }
              let slice = &to_refill[idx..end];
              if slice.len() == 1
                || batch_max <= 1
                || slice.iter().any(|&(_, wi)| items[wi].chunk_toks.len() > batch_max)
              {
                for &(lane, wi) in slice {
                  prefill_one(&mut wave_groups, &mut items[wi], lane, &a.ids, lane * cap)?;
                }
              } else {
                let mut mel_offs = Vec::with_capacity(slice.len());
                let mut base = 0usize;
                for &(_, wi) in slice {
                  mel_offs.push(base);
                  base += items[wi].chunk_toks.len();
                }
                for (k, &(_, wi)) in slice.iter().enumerate() {
                  let mel = self.activate(&mut items[wi]);
                  if let Some(enc) = &a.enc {
                    gpu.write_at(&enc.enc_mels, mel_offs[k] * mel_frames * mels, mel);
                  }
                }
                // Lanes prefilled in one `record_prefill` sweep need one residual buffer each
                // (`a.lm.x` holds the first); reserve them lazily and keep them in the arena.
                let need_x = if a.enc.is_some() { batch_max - 1 } else { slice.len() - 1 };
                while prefill_x.len() < need_x {
                  prefill_x.push(gpu.buffer(a.lm.rows * h));
                }
                gpu.run(&mut wave_groups, &a.ids, &a.read, 1, |pass| {
                  let (Some(enc), Some(encoder), Some(adaptor)) =
                    (&a.enc, &on.encoder, &on.adaptor)
                  else {
                    let mut staged = Vec::with_capacity(slice.len());
                    for (k, &(lane, wi)) in slice.iter().enumerate() {
                      let w = &items[wi];
                      let x = if k == 0 { &a.lm.x } else { &prefill_x[k - 1] };
                      pass.copy_rows(&a.adaptor_h, x, &w.plan.audio_copies, h);
                      for &(ids_off, row, len) in &w.plan.text_spans {
                        on.lm.record_embed_into(
                          pass,
                          &a.lm,
                          x,
                          (&a.ids, lane * cap + ids_off),
                          len,
                          row,
                        );
                      }
                      staged.push(PrefillLane { rows: w.plan.prompt_len - 1, pos: 0, lane, x });
                    }
                    on.lm.record_prefill(pass, &a.lm, &staged);
                    return;
                  };
                  let pos_buf = &encoder.pos_buf;
                  let mut pos_i = 0;
                  while pos_i < slice.len() {
                    let mut take = 0;
                    let mut total = 0;
                    while pos_i + take < slice.len()
                      && total + items[slice[pos_i + take].1].chunk_toks.len() <= batch_max
                    {
                      total += items[slice[pos_i + take].1].chunk_toks.len();
                      take += 1;
                    }
                    let mut row = 0;
                    for k in pos_i..pos_i + take {
                      let (_, wi) = slice[k];
                      for ci in 0..items[wi].chunk_toks.len() {
                        pass.copy_rows(
                          &enc.enc_mels,
                          &enc.enc_mel,
                          &[((mel_offs[k] + ci) * mel_frames, 0, mel_frames)],
                          mels,
                        );
                        pass.copy_rows(pos_buf, &enc.enc_t.y, &[(0, 0, src)], d);
                        encoder.record_conv(
                          pass,
                          &enc.enc_mel,
                          &enc.enc_t,
                          &enc.enc_t.y,
                          mels,
                          src,
                        );
                        pass.copy_rows(&enc.enc_t.y, &enc.enc_t.x, &[(0, row * src, src)], d);
                        row += 1;
                      }
                    }
                    encoder.blocks.record_batched(pass, &enc.enc_t, src, total);
                    let mut y = 0;
                    let mut staged = Vec::with_capacity(take);
                    for (k, &(lane, wi)) in slice[pos_i..pos_i + take].iter().enumerate() {
                      let w = &items[wi];
                      let mut copies = Vec::with_capacity(w.chunk_toks.len());
                      let mut dst = 0;
                      for &toks in &w.chunk_toks {
                        let enc_frames = toks * merge;
                        copies.push((y * src, dst, enc_frames));
                        dst += enc_frames;
                        y += 1;
                      }
                      pass.copy_rows(&enc.enc_t.y, &enc.adaptor_in, &copies, d);
                      let total_audio: usize = w.chunk_toks.iter().sum();
                      adaptor.record(
                        pass,
                        &enc.adaptor_in,
                        &a.adaptor_h,
                        &enc.adaptor_out,
                        total_audio,
                        h,
                      );
                      let x = if k == 0 { &a.lm.x } else { &prefill_x[k - 1] };
                      pass.copy_rows(&a.adaptor_h, x, &w.plan.audio_copies, h);
                      for &(ids_off, row, len) in &w.plan.text_spans {
                        on.lm.record_embed_into(
                          pass,
                          &a.lm,
                          x,
                          (&a.ids, lane * cap + ids_off),
                          len,
                          row,
                        );
                      }
                      staged.push(PrefillLane { rows: w.plan.prompt_len - 1, pos: 0, lane, x });
                    }
                    on.lm.record_prefill(pass, &a.lm, &staged);
                    pos_i += take;
                  }
                })?;
              }
              idx = end;
            }
            for &(lane, wi) in &to_refill {
              slot_item[lane] = Some(wi);
              cur_tok[lane] = *items[wi].plan.text_ids.last().unwrap();
              cur_pos[lane] = items[wi].plan.prompt_len - 1;
              active_mask |= 1u32 << lane;
            }
            refilled = true;
          }
        }

        let now = batch_len(&items, &slot_item, active_mask, 0);
        if let Some(nr) = next {
          let mut max_pos2 = 0usize;
          for (lane, &pos) in cur_pos.iter().enumerate().take(lanes) {
            if ((active_mask >> lane) & 1) != 0 {
              max_pos2 = max_pos2.max(pos);
            }
          }
          if !stopped
            && !refilled
            && active_mask == nr.active_mask
            && now == nr.n
            && max_pos2 == nr.max_pos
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
      }
      a.wave_groups = wave_groups;
      a.wave_out = Some((out_bufs, pos_bufs, read_fast, wave_cap));
      a.prefill_x = prefill_x;
      drop(_wave);
      drop(guard);
    }
    let mut out = Vec::with_capacity(group_len);
    for (idx, mut item) in items.into_iter().enumerate() {
      if idx < group_len {
        if matches!(item.state, WindowState::Retry) {
          let budget = item.max_budget;
          let cols = (item.plan.prompt_len + budget).next_multiple_of(256).min(self.max_ctx);
          let prep = Prepared {
            pcm: group_pcm[idx],
            chunk_toks: item.chunk_toks,
            plan: item.plan,
            budget,
            cols,
            clip_ms: item.clip_ms,
            max_duration_ms: item.max_duration_ms,
          };
          let mel = self.compute_window_mel(prep.pcm);
          let guard = self.lock_arena_fair(on);
          let decoded = self.decode_prepared_on_gpu(gpu, on, guard, prep, mel)?;
          out.push(self.finish_window(
            decoded.clip_ms,
            decoded.max_duration_ms,
            &decoded.out,
            &decoded.mel,
          ));
        } else {
          out.push(self.finish_item(item));
        }
      } else if let Some(tx) = item.probe.take() {
        let _ = tx.send(ProbeOutcome::Done(Ok(self.finish_probe(item))));
      }
    }
    Ok(out)
  }
}

/// Chooses a safe KV-cache budget from OS-reported usable GPU memory (or a conservative 2 GiB
/// fallback when unknown). [`crate::gpu::Vram::AtMost`] never raises the budget above that
/// fallback, while keeping a lower bound from a smaller card (such as 4 GiB -> 768 MiB).
fn kv_budget_for_vram(vram: crate::gpu::Vram) -> usize {
  let budget_for = |total: u64| {
    let avail = total.saturating_sub(VRAM_RESERVE) / 2;
    let max = if total >= 16 << 30 { MAX_DISCRETE_KV_BUDGET } else { EIGHT_LANE_KV_BUDGET };
    (avail as usize).clamp(MIN_KV_BUDGET, max)
  };
  match vram {
    crate::gpu::Vram::Known(total) => budget_for(total),
    crate::gpu::Vram::AtMost(total) => budget_for(total).min(BATCH_KV_BUDGET),
    crate::gpu::Vram::Unknown => BATCH_KV_BUDGET,
  }
}

/// Lane ceiling from OS-reported usable GPU memory (dedicated VRAM on Linux, or the unified/shared
/// memory estimate on macOS/Windows): 8 up to 8 GiB, then one more lane per 2 GiB up to
/// [`MAX_LANES`] at 24 GiB. Unknown or uncertain memory keeps 8.
fn max_lanes_for_vram(vram: crate::gpu::Vram) -> usize {
  match vram {
    crate::gpu::Vram::Known(total) => {
      (8 + ((total >> 30) as usize).saturating_sub(8) / 2).min(MAX_LANES)
    }
    crate::gpu::Vram::AtMost(_) | crate::gpu::Vram::Unknown => 8,
  }
}

/// Periodic Hann window of length `n` (matches PyTorch `torch.hann_window(n, periodic=True)`).
fn periodic_hann(n: usize) -> Vec<f32> {
  (0..n)
    .map(|i| (0.5 * (1.0 - (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos())) as f32)
    .collect()
}

/// Encodes the chat turn suffix after `<|audio_end|>` for `prompt`.
fn encode_suffix(
  merges: &Merges,
  audio_end: u32,
  im_end: u32,
  im_start: u32,
  prompt: &str,
) -> Vec<u32> {
  let mut suffix = vec![audio_end];
  suffix.extend(merges.encode(&format!("\n{prompt}")));
  suffix.push(im_end);
  suffix.extend(merges.encode("\n"));
  suffix.push(im_start);
  suffix.extend(merges.encode("assistant\n"));
  suffix
}

/// Appends optional language and hotword hints to `base` using OpenMOSS's prompt conventions.
fn format_prompt(base: &str, language: Option<&str>, hotwords: &[&str]) -> String {
  let mut prompt = base.to_string();
  if let Some(code) = language {
    prompt.push_str("主要语言：");
    prompt.push_str(language_name(code));
    prompt.push('。');
  }
  if !hotwords.is_empty() {
    prompt.push_str("热词提示：");
    prompt.push_str(&hotwords.join(", "));
    prompt.push('。');
  }
  prompt
}

/// Log-mel frames of `pcm`, chunk by chunk, into one buffer of `mel_frames * mels` per chunk.
fn compute_mel(
  frontend: &Frontend,
  pcm: &[f32],
  chunk_samples: usize,
  mel_frames: usize,
  mels: usize,
) -> Vec<f32> {
  let stride = mel_frames * mels;
  let chunks = if chunk_samples == 0 { 0 } else { pcm.len().div_ceil(chunk_samples) };
  if chunks == 0 || stride == 0 {
    return Vec::new();
  }
  let mut mel = vec![0.0f32; chunks * stride];
  let fill = |ci: usize, slot: &mut [f32]| {
    let start = ci * chunk_samples;
    let end = (start + chunk_samples).min(pcm.len());
    frontend.compute_into(&pcm[start..end], slot);
  };
  if chunks == 1 {
    fill(0, &mut mel);
    return mel;
  }
  let workers = chunks.min(4);
  let per = chunks.div_ceil(workers);
  std::thread::scope(|s| {
    for (group, dst) in mel.chunks_mut(per * stride).enumerate() {
      s.spawn(move || {
        for (k, slot) in dst.chunks_exact_mut(stride).enumerate() {
          fill(group * per + k, slot);
        }
      });
    }
  });
  mel
}

/// True when `pcm` has no sample reaching [`SILENCE_PEAK`].
fn is_silent(pcm: &[f32]) -> bool {
  !pcm.iter().any(|&x| x.abs() >= SILENCE_PEAK)
}

/// Filters unstructured LLM refusal or truncated `[start][Sxx]...` fragments when parsing yields
/// zero valid segments.
fn is_unstructured_artifact(raw: &str) -> bool {
  if raw.starts_with('[') {
    return true;
  }
  let lower = raw.to_ascii_lowercase();
  lower.contains("i'm sorry") && lower.contains("assist")
}

/// Parses one window's decoded MOSS output with repetition suppression, trimming trailing
/// pure-ellipsis segments when a repetition loop triggered.
fn parse_window_output(raw: &str, max_duration_ms: Option<u32>) -> Vec<parse::Segment> {
  let mut parser = parse::StreamParser::new(parse::ParseOptions {
    max_duration_ms,
    max_repeats: Some(MAX_REPEAT_SEGMENTS),
    ..Default::default()
  });
  let mut segments = parser.feed(raw);
  segments.extend(parser.close());
  if parser.loop_detected() {
    while segments.last().is_some_and(|s| s.events.is_empty() && parse::is_ellipsis_only(&s.text)) {
      segments.pop();
    }
  }
  segments
}

/// Interleaves numeric time markers into the merged audio token stream (truncating
/// `tokens_per_second * every_seconds` to an integer, matching `localai-org/moss-transcribe.cpp`).
fn audio_segments(cfg: &Config, audio_tokens: usize) -> Vec<AudioPart> {
  let mut parts = Vec::new();
  if !cfg.enable_time_marker {
    if audio_tokens > 0 {
      parts.push(AudioPart::Audio { start: 0, len: audio_tokens });
    }
    return parts;
  }
  let per_marker = cfg.tokens_per_marker();
  let every = cfg.time_marker_every_seconds as usize;
  let duration_s = (audio_tokens as f64 / cfg.audio_tokens_per_second as f64) as usize;
  let mut consumed = 0usize;
  let mut sec = every;
  while sec <= duration_s && per_marker > 0 {
    let pos = (sec / every) * per_marker;
    if pos > consumed && pos <= audio_tokens {
      parts.push(AudioPart::Audio { start: consumed, len: pos - consumed });
      consumed = pos;
      for b in sec.to_string().bytes() {
        parts.push(AudioPart::Digit(cfg.digit_token_ids[(b - b'0') as usize]));
      }
    }
    sec += every;
  }
  if consumed < audio_tokens {
    parts.push(AudioPart::Audio { start: consumed, len: audio_tokens - consumed });
  }
  parts
}

/// Lays out text/digit spans and audio slices across the prompt rows before `last_token`.
fn build_plan(cfg: &Config, prefix: &[u32], suffix: &[u32], audio_tokens: usize) -> Plan {
  let mut text_ids = Vec::with_capacity(prefix.len() + suffix.len() + 32);
  let mut text_spans = Vec::new();
  let mut audio_copies = Vec::new();
  let mut row = 0usize;

  let push_text =
    |ids: &mut Vec<u32>, spans: &mut Vec<(usize, usize, usize)>, r: &mut usize, slice: &[u32]| {
      if slice.is_empty() {
        return;
      }
      let off = ids.len();
      ids.extend_from_slice(slice);
      spans.push((off, *r, slice.len()));
      *r += slice.len();
    };

  push_text(&mut text_ids, &mut text_spans, &mut row, prefix);
  let mut pending_digits = Vec::new();
  for part in audio_segments(cfg, audio_tokens) {
    match part {
      AudioPart::Digit(d) => pending_digits.push(d),
      AudioPart::Audio { start, len } => {
        if !pending_digits.is_empty() {
          push_text(&mut text_ids, &mut text_spans, &mut row, &pending_digits);
          pending_digits.clear();
        }
        audio_copies.push((start, row, len));
        row += len;
      }
    }
  }
  if !pending_digits.is_empty() {
    push_text(&mut text_ids, &mut text_spans, &mut row, &pending_digits);
  }
  let (suf_head, suf_last) = suffix.split_at(suffix.len() - 1);
  push_text(&mut text_ids, &mut text_spans, &mut row, suf_head);
  text_ids.push(suf_last[0]);
  let prompt_len = row + 1;
  Plan { text_ids, text_spans, audio_copies, prompt_len }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::gguf::tests::{Builder, parse};

  fn valid_builder() -> Builder {
    builder_with(&[])
  }

  enum Val<'a> {
    Str(&'a str),
    U32(u32),
    F32(f32),
    I32s(&'a [i32]),
  }

  fn builder_with(overrides: &[(&str, Val<'_>)]) -> Builder {
    let find = |k: &str| overrides.iter().find(|(key, _)| *key == k).map(|(_, v)| v);
    let mut b = Builder::default();
    let s = |b: Builder, k: &str, d: &str| match find(k) {
      Some(Val::Str(v)) => b.str(k, v),
      _ => b.str(k, d),
    };
    let u = |b: Builder, k: &str, d: u32| match find(k) {
      Some(Val::U32(v)) => b.u32(k, *v),
      _ => b.u32(k, d),
    };
    let f = |b: Builder, k: &str, d: f32| match find(k) {
      Some(Val::F32(v)) => b.f32(k, *v),
      _ => b.f32(k, d),
    };
    let i = |b: Builder, k: &str, d: &[i32]| match find(k) {
      Some(Val::I32s(v)) => b.i32s(k, v),
      _ => b.i32s(k, d),
    };
    b = s(b, "general.architecture", ARCH);
    b = u(b, "mtd.text.vocab_size", 151_936);
    b = u(b, "mtd.text.hidden", 1024);
    b = u(b, "mtd.text.ffn", 3072);
    b = u(b, "mtd.text.n_layers", 28);
    b = u(b, "mtd.text.n_heads", 16);
    b = u(b, "mtd.text.n_kv_heads", 8);
    b = u(b, "mtd.text.head_dim", 128);
    b = f(b, "mtd.text.rms_eps", 1e-6);
    b = f(b, "mtd.text.rope_theta", 1_000_000.0);
    b = u(b, "mtd.text.max_pos", 131_072);
    b = b.bool("mtd.text.tied", true);
    b = u(b, "mtd.audio.mel_bins", 80);
    b = u(b, "mtd.audio.d_model", 1024);
    b = u(b, "mtd.audio.n_layers", 24);
    b = u(b, "mtd.audio.n_heads", 16);
    b = u(b, "mtd.audio.ffn", 4096);
    b = u(b, "mtd.audio.max_src_pos", 1500);
    b = s(b, "mtd.audio.act", "gelu");
    b = b.bool("mtd.audio.scale_embed", false);
    b = u(b, "mtd.audio_token_id", 151_671);
    b = u(b, "mtd.audio_merge_size", 4);
    b = u(b, "mtd.adaptor_input_dim", 4096);
    b = f(b, "mtd.adaptor_norm_eps", 1e-6);
    b = u(b, "mtd.feat.sr", 16_000);
    b = u(b, "mtd.feat.n_fft", 400);
    b = u(b, "mtd.feat.hop", 160);
    b = u(b, "mtd.feat.feature_size", 80);
    b = u(b, "mtd.feat.n_samples", 480_000);
    b = u(b, "mtd.feat.nb_max_frames", 3000);
    b = f(b, "mtd.feat.dither", 0.0);
    b = f(b, "mtd.audio_tokens_per_second", 12.5);
    b = u(b, "mtd.time_marker_every_seconds", 5);
    b = b.bool("mtd.enable_time_marker", true);
    b = i(b, "mtd.digit_token_ids", &[15, 16, 17, 18, 19, 20, 21, 22, 23, 24]);
    b = u(b, "mtd.eos_token_id", 151_645);
    b = u(b, "mtd.pad_token_id", 151_643);
    b = u(b, "mtd.default_max_new_tokens", 5120);
    s(b, "mtd.default_prompt", "Transcribe")
  }

  #[test]
  fn loads_valid_mtd_config() {
    let g = parse(valid_builder().build()).unwrap();
    let cfg = Config::load(&g).unwrap();
    assert_eq!(cfg.audio.mel_bins, 80);
    assert_eq!(cfg.audio.d_model, 1024);
    assert_eq!(cfg.audio.layers, 24);
    assert_eq!(cfg.adaptor.input_dim, 4096);
    assert_eq!(cfg.adaptor.merge_size, 4);
    assert_eq!(cfg.adaptor.norm_eps, 1e-6);
    assert_eq!(cfg.text.layers, 28);
    assert_eq!(cfg.text.vocab_size, 151_936);
    assert_eq!(cfg.audio_token_id, 151_671);
    assert_eq!(cfg.eos_token_id, 151_645);
    assert_eq!(cfg.pad_token_id, 151_643);
    assert_eq!(cfg.digit_token_ids, [15, 16, 17, 18, 19, 20, 21, 22, 23, 24]);
    assert_eq!(cfg.time_marker_every_seconds, 5);
    assert_eq!(cfg.tokens_per_marker(), 62);
  }

  #[test]
  fn validates_top_tensors_with_synthesized_shapes() {
    let g = Gguf::with_tensors(&[
      ("mel_filters", &[201, 80], crate::gguf::Type::F32, &[]),
      ("enc.conv1.w", &[3, 80, 1024], crate::gguf::Type::F32, &[]),
      ("enc.conv1.b", &[1024], crate::gguf::Type::F32, &[]),
      ("enc.conv2.w", &[3, 1024, 1024], crate::gguf::Type::F32, &[]),
      ("enc.conv2.b", &[1024], crate::gguf::Type::F32, &[]),
      ("enc.pos_embd", &[1024, 1500], crate::gguf::Type::F32, &[]),
      ("enc.ln_post.w", &[1024], crate::gguf::Type::F32, &[]),
      ("enc.ln_post.b", &[1024], crate::gguf::Type::F32, &[]),
      ("adaptor.fc1.w", &[4096, 1024], crate::gguf::Type::F32, &[]),
      ("adaptor.fc1.b", &[1024], crate::gguf::Type::F32, &[]),
      ("adaptor.fc2.w", &[1024, 1024], crate::gguf::Type::F32, &[]),
      ("adaptor.fc2.b", &[1024], crate::gguf::Type::F32, &[]),
      ("adaptor.ln.w", &[1024], crate::gguf::Type::F32, &[]),
      ("adaptor.ln.b", &[1024], crate::gguf::Type::F32, &[]),
      ("token_embd.weight", &[1024, 151_936], crate::gguf::Type::F32, &[]),
      ("qwen3.output_norm.weight", &[1024], crate::gguf::Type::F32, &[]),
    ]);
    let cfg = Config::load(&parse(valid_builder().build()).unwrap()).unwrap();
    cfg.check_top_tensors(&g).unwrap();

    // Missing tensor must fail clearly.
    let short = Gguf::with_tensors(&[("mel_filters", &[201, 80], crate::gguf::Type::F32, &[])]);
    assert!(cfg.check_top_tensors(&short).is_err());
  }

  #[test]
  fn rejects_invalid_mtd_metadata() {
    let cases = [
      builder_with(&[("general.architecture", Val::Str("qwen3_asr"))]),
      builder_with(&[("mtd.adaptor_input_dim", Val::U32(2048))]),
      builder_with(&[("mtd.feat.feature_size", Val::U32(128))]),
      builder_with(&[("mtd.feat.n_samples", Val::U32(0))]),
      builder_with(&[("mtd.feat.nb_max_frames", Val::U32(1))]),
      builder_with(&[("mtd.adaptor_norm_eps", Val::F32(0.0))]),
      builder_with(&[("mtd.time_marker_every_seconds", Val::U32(0))]),
      builder_with(&[("mtd.audio_token_id", Val::U32(200_000))]),
      builder_with(&[("mtd.digit_token_ids", Val::I32s(&[15, 16, 17]))]),
      builder_with(&[(
        "mtd.digit_token_ids",
        Val::I32s(&[-1, 16, 17, 18, 19, 20, 21, 22, 23, 24]),
      )]),
      Builder::default().str("general.architecture", ARCH),
    ];
    for b in cases {
      let g = parse(b.build()).unwrap();
      assert!(Config::load(&g).is_err());
    }
  }

  #[test]
  fn periodic_hann_matches_expected_shape() {
    let w = periodic_hann(400);
    assert_eq!(w.len(), 400);
    assert_eq!(w[0], 0.0);
    assert!((w[200] - 1.0).abs() < 1e-6);
    assert!((w[1] - w[399]).abs() < 1e-6);
  }

  #[test]
  fn audio_segments_interleave_markers_every_62_tokens() {
    let cfg = Config::load(&parse(valid_builder().build()).unwrap()).unwrap();
    let parts = audio_segments(&cfg, 138);
    let summary: Vec<_> = parts
      .iter()
      .map(|p| match *p {
        AudioPart::Audio { start, len } => (true, start, len),
        AudioPart::Digit(id) => (false, id as usize, 1),
      })
      .collect();
    assert_eq!(
      summary,
      vec![
        (true, 0, 62),
        (false, 20, 1), // "5"
        (true, 62, 62),
        (false, 16, 1), // "1"
        (false, 15, 1), // "0"
        (true, 124, 14),
      ]
    );

    let short = audio_segments(&cfg, 40);
    assert!(matches!(short.as_slice(), [AudioPart::Audio { start: 0, len: 40 }]));
  }

  #[test]
  fn build_plan_partitions_prefill_rows_without_gaps() {
    let cfg = Config::load(&parse(valid_builder().build()).unwrap()).unwrap();
    let plan = build_plan(&cfg, &[1, 2, 3], &[8, 9], 138);
    // prefix(3) + audio(138) + digits("5","10" -> 3) + suffix head(1) + last(1)
    assert_eq!(plan.prompt_len, 146);
    assert_eq!(plan.text_ids.last().copied(), Some(9));
    assert_eq!(plan.text_ids.last(), Some(&9));

    let mut covered = vec![false; plan.prompt_len - 1];
    for &(off, row, len) in &plan.text_spans {
      assert!(off + len < plan.text_ids.len());
      for flag in &mut covered[row..row + len] {
        assert!(!*flag, "overlapping span");
        *flag = true;
      }
    }
    for &(_src, row, len) in &plan.audio_copies {
      for flag in &mut covered[row..row + len] {
        assert!(!*flag, "overlapping audio copy");
        *flag = true;
      }
    }
    assert!(covered.into_iter().all(|c| c));
  }

  #[test]
  fn prompt_formatting_and_silence_guard() {
    assert_eq!(format_prompt("Base.", None, &[]), "Base.");
    assert_eq!(format_prompt("Base.", Some("en"), &[]), "Base.主要语言：English。");
    assert_eq!(
      format_prompt("Base.", Some("tl"), &["QuirkQuid", "Wavo"]),
      "Base.主要语言：Tagalog。热词提示：QuirkQuid, Wavo。"
    );
    assert!(is_silent(&[0.0; 1600]));
    assert!(!is_silent(&[0.0, 0.01, 0.0]));
    assert!(is_unstructured_artifact("[8.00][S01]I'm sorry, I can't assist with that request."));
    assert!(is_unstructured_artifact("I'm sorry, I can't assist with that request."));
    assert!(!is_unstructured_artifact("Plain spoken fallback"));
  }

  #[test]
  fn ahead_widens_with_active_lanes() {
    assert_eq!(ahead_for(0), AHEAD);
    assert_eq!(ahead_for((1 << 5) - 1), AHEAD);
    assert_eq!(ahead_for((1 << 6) - 1), AHEAD_WIDE);
    assert_eq!(ahead_for(u32::MAX), AHEAD_WIDE);
    assert!(AHEAD_WIDE > AHEAD);
  }

  #[test]
  fn kv_budget_scales_safely_with_vram() {
    use crate::gpu::Vram;

    assert_eq!(kv_budget_for_vram(Vram::Unknown), 2 << 30);
    assert_eq!(kv_budget_for_vram(Vram::Known(4 << 30)), 768 << 20);
    assert_eq!(kv_budget_for_vram(Vram::AtMost(4 << 30)), 768 << 20);
    assert_eq!(kv_budget_for_vram(Vram::AtMost(16 << 30)), 2 << 30);
    assert_eq!(kv_budget_for_vram(Vram::Known(6 << 30)), 1792 << 20);
    assert_eq!(kv_budget_for_vram(Vram::Known(8 << 30)), 2560 << 20);
    assert_eq!(kv_budget_for_vram(Vram::Known(16 << 30)), 5 << 30);
    assert_eq!(kv_budget_for_vram(Vram::Known(24 << 30)), 5 << 30);
    assert_eq!(kv_budget_for_vram(Vram::Known(2 << 30)), 512 << 20);

    // 8 GiB cards (RX 5700 XT) keep the old 8-lane ceiling; 16–24 GiB scale up to 12–16.
    assert!(max_lanes_for_vram(Vram::Known(4 << 30)) <= 8);
    assert_eq!(max_lanes_for_vram(Vram::Known(8 << 30)), 8);
    assert_eq!(max_lanes_for_vram(Vram::Unknown), 8);
    assert_eq!(max_lanes_for_vram(Vram::AtMost(16 << 30)), 8);
    assert!((12..=16).contains(&max_lanes_for_vram(Vram::Known(16 << 30))));
    assert_eq!(max_lanes_for_vram(Vram::Known(24 << 30)), 16);
    assert_eq!(max_lanes_for_vram(Vram::Known(64 << 30)), MAX_LANES);
  }

  #[test]
  fn decode_guard_stops_incrementing_timestamp_ellipsis_loop() {
    let vocab: Vec<&str> = vec![
      "[0.10][S01]Hello.[1.00]",
      "[1.10][S01]...[1.12]",
      "[1.12][S01]...[1.14]",
      "[1.14][S01]...[1.16]",
      "[1.16][S01]...[1.18]",
      "[1.18][S01]...[1.20]",
    ];
    let tok = Tokenizer::from_tokens(&vocab).unwrap();
    let mut guard = DecodeGuard::new(&tok, 99, 64, Some(30_000));
    let mut out = Vec::new();
    let mut stopped_at = None;
    for id in 0..vocab.len() as u32 {
      if guard.push(&mut out, id) {
        stopped_at = Some(id);
        break;
      }
    }
    // 4th `...` segment (id 4) is confirmed when id 5 opens `[`, breaking decode immediately.
    assert_eq!(stopped_at, Some(5));
    let raw: String = out.iter().map(|&id| vocab[id as usize]).collect();
    let segs = parse_window_output(&raw, Some(30_000));
    assert_eq!(segs.len(), 1);
    assert_eq!(segs[0].text, "Hello.");

    // Non-ellipsis repeated words keep the first MAX_REPEAT_SEGMENTS and suppress the rest.
    let words = "[0.10][S01]Yes.[0.50][0.60][S01]Yes.[1.00][1.10][S01]Yes.[1.50]\
                 [1.60][S01]Yes.[2.00][2.10][S01]Yes.[2.50]";
    let kept = parse_window_output(words, Some(30_000));
    assert_eq!(kept.len(), MAX_REPEAT_SEGMENTS);
    assert!(kept.iter().all(|s| s.text == "Yes."));
  }

  #[test]
  fn probe_queue_filters_by_capacity_and_returns_mel_on_last_wave_exit() {
    let q = ProbeQueue::new();
    let job = |chunks: usize, prompt_len: usize, cols: usize, marker: f32| {
      let (tx, rx) = mpsc::sync_channel(1);
      let plan =
        Plan { text_ids: Vec::new(), text_spans: Vec::new(), audio_copies: Vec::new(), prompt_len };
      let job = ProbeJob {
        mel: vec![marker],
        chunk_toks: vec![100; chunks],
        plan,
        budget: 512,
        max_budget: 2048,
        cols,
        clip_ms: 15_000,
        max_duration_ms: 25_000,
        reply: tx,
      };
      (job, rx)
    };

    let (big, rx_big) = job(3, 500, 2048, 1.0);
    let (small, rx_small) = job(1, 200, 1024, 2.0);
    let (small2, rx_small2) = job(1, 250, 1024, 3.0);
    {
      let mut s = q.lock();
      s.queue.push_back(big);
      s.queue.push_back(small);
      s.queue.push_back(small2);
    }

    let g1 = WaveGuard::enter(&q);
    let g2 = WaveGuard::enter(&q);
    assert_eq!(q.lock().active_waves, 2);
    assert!(q.has_incompatible(2, 200, 400, 1536));

    // Oversized job is skipped while fitting job pops in FIFO order.
    let popped = q.pop_fitting(2, 200, 400, 1536).unwrap();
    assert_eq!(popped.plan.prompt_len, 200);
    assert_eq!(popped.mel, vec![2.0]);
    drop(popped);
    assert!(rx_small.try_recv().is_err());

    // Dropping one of two wave guards leaves remaining jobs queued.
    drop(g1);
    assert_eq!(q.lock().active_waves, 1);
    assert_eq!(q.lock().queue.len(), 2);

    // Dropping the last wave guard returns unpopped mel buffers with direct handoff tickets.
    drop(g2);
    assert_eq!(q.lock().active_waves, 0);
    assert_eq!(q.lock().waiting_direct, 2);
    assert!(q.lock().queue.is_empty());
    assert!(matches!(
      rx_big.try_recv(),
      Ok(ProbeOutcome::Retry { mel, direct: true }) if mel == vec![1.0]
    ));
    assert!(matches!(
      rx_small2.try_recv(),
      Ok(ProbeOutcome::Retry { mel, direct: true }) if mel == vec![3.0]
    ));
    drop(DirectGuard::new(&q));
    assert_eq!(q.lock().waiting_direct, 1);
    drop(DirectGuard::new(&q));
    assert_eq!(q.lock().waiting_direct, 0);
    q.wait_turn();
  }

  #[test]
  fn compute_mel_matches_chunked_frontend_inline_and_threaded() {
    let mels = 4;
    let mel_frames = 10;
    let chunk_samples = mel_frames * HOP;
    let bins = N_FFT / 2 + 1;
    let window = periodic_hann(N_FFT);
    let filters: Vec<f32> = (0..bins * mels).map(|i| ((i % 7) as f32 + 1.0) * 0.05).collect();
    let frontend = Frontend::from_parts(mels, chunk_samples, window, filters);
    let stride = mel_frames * mels;

    // 0 chunks -> empty.
    assert!(compute_mel(&frontend, &[], chunk_samples, mel_frames, mels).is_empty());

    // 1 chunk (inline), 2 chunks (2 workers), and 5 chunks with a partial tail (4 workers, per=2).
    for len in [chunk_samples / 2, chunk_samples * 2, chunk_samples * 4 + chunk_samples / 3] {
      let pcm: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.017).sin() * 0.5).collect();
      let got = compute_mel(&frontend, &pcm, chunk_samples, mel_frames, mels);
      let chunks = pcm.len().div_ceil(chunk_samples);
      assert_eq!(got.len(), chunks * stride);
      for (ci, chunk) in pcm.chunks(chunk_samples).enumerate() {
        let mut expected = vec![0.0f32; stride];
        let frames = frontend.compute(chunk);
        let n = frames.len().min(stride);
        expected[..n].copy_from_slice(&frames[..n]);
        assert_eq!(&got[ci * stride..(ci + 1) * stride], expected.as_slice());
      }
    }
  }
}
