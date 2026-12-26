// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Internal prototype of NVIDIA MultiTalker Parakeet Streaming 0.6B v1 mapped onto Wavo's
//! Parakeet frontend, GPU primitives, SentencePiece tokenizer, and CPU matrix routines.
//!
//! Model attribution & license:
//! - Source: `nvidia/multitalker-parakeet-streaming-0.6b-v1` (<https://huggingface.co/nvidia/multitalker-parakeet-streaming-0.6b-v1>)
//! - Pinned revision: `8749fc71fd6e2d88ef230159bbf2aea69b524ee1`
//! - Archive: `multitalker-parakeet-streaming-0.6b-v1.nemo` (`2,489,825,280` bytes, SHA-256
//!   `afaefe89829e201a0ee22c67a715eb5a467bd06c0704cc1579fbfb370fb5be73`)
//! - License: NVIDIA Open Model License (Last Modified: October 24, 2025, <https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/>).
//!   Commercially usable; derivative models allowed; no output ownership claim; redistributions
//!   must include the agreement and a Notice text file containing: `Licensed by NVIDIA Corporation
//!   under the NVIDIA Open Model License`. Subject to NVIDIA Trustworthy AI terms; no warranty;
//!   indemnity applies.
//!
//! Compatibility note on `altunenes/parakeet-rs`:
//! - `parakeet-rs` targets ONNX Runtime (`ort`) and Burn (`flex`) backends rather than Wavo's
//!   GGUF/wgpu stack.
//! - Its `multitalker_tdt.rs` drives a separate Parakeet TDT + Sortformer chunk-cropping path.
//! - Its `multitalker.rs` targets an int8 ONNX export
//!   (`smcleod/multitalker-parakeet-streaming-0.6b-v1-onnx-int8`) paired with Nemotron-3 /
//!   Sortformer v3 (`SPEAKER_ACTIVITY_THRESHOLD = 0.3`) rather than NeMo's
//!   `diar_streaming_sortformer_4spk-v2.1` (`threshold = 0.5`).
//!
//! Architecture summary (verified against `model_config.yaml`, `model_weights.ckpt`, and NeMo
//! `6967f48fda2a`):
//! - Unnormalized 128-bin log-mel frontend (`Frontend::log_mel`, `normalize: NA`, 10 ms hop).
//! - Causal 8× subsampling (`CausalConv2D`, `left=2, right=1`, `out = L/2 + 1`, freq `128 -> 65 ->
//!   33 -> 17`, flattened `17 * 256 = 4352 -> 1024`).
//! - Pre-layer-0 target + background speaker-kernel FF injection: `x += W3_spk · relu(W0_spk · (x *
//!   m_spk) + b0_spk) + b3_spk`, then on the updated `x`, `x += W3_bg · relu(W0_bg · (x * m_bg) +
//!   b0_bg) + b3_bg`.
//! - 24 FastConformer layers (`d_model=1024`, `n_heads=8`, `d_ff=4096`, `use_bias=false`,
//!   `xscaling=false`, causal depthwise `kernel=9` with `left=8, right=0` and `layer_norm`,
//!   `chunked_limited` relative-position attention with `att_context_size` menu `[[70, 13], [70,
//!   6], [70, 1], [70, 0]]`).
//! - Pure RNN-T decoder (2-layer LSTM `hidden=640`, joint `hidden=640`, `vocab=1024`, `blank=1024`,
//!   no duration logits, `max_symbols=10` per frame).

use crate::conformer::{self, rel_positions};
use crate::cpu::{Matrix, argmax, matvecs_into};
use crate::error::{Error, Result, bail};
use crate::gguf::Gguf;
use crate::gpu::{Buffer, Channels, Epilogue, Gpu, Groups, Linear, Pass};
use crate::parakeet::frontend::{Frontend, HOP, MELS};
use crate::sentencepiece::Tokenizer;
use crate::{Token, Transcript};

/// Encoder frame duration: 10 ms mel hop × 8× subsampling.
pub(crate) const FRAME_MS: u32 = 80;
/// Subsampling factor (mel frames per encoder frame, and 10 ms Sortformer frames per 80 ms frame).
pub(crate) const SUBSAMPLING: usize = 8;
/// Default speaker activity threshold matching NeMo's `SpeakerTaggedASR`.
pub(crate) const ACTIVITY_THRESHOLD: f32 = 0.5;
/// Soft speaker activity threshold for additive overlap-retry mode.
pub(crate) const OVERLAP_ACTIVITY_THRESHOLD: f32 = 0.3;
/// Default cache-gating buffer size in chunks (NeMo's `cache_gating_buffer_size = 2`).
pub(crate) const CACHE_GATING_CHUNKS: usize = 2;
/// Maximum active speakers batched together into one shared chunk pass (`4 * 14 = 56 <= 64`).
const MAX_BATCH: usize = 4;
/// 8 GiB reference VRAM budget used for sequential vs concurrent projections.
pub(crate) const VRAM_BUDGET_8GIB: usize = 8 * 1024 * 1024 * 1024;

/// Causal stride-2 k=3 Conv2D output length (`left=2, right=1`, `floor(L/2) + 1`).
pub(crate) const fn causal_conv_len(len: usize) -> usize {
  len / 2 + 1
}

/// Output encoder frames of three causal stride-2 k=3 conv stages.
pub(crate) const fn causal_pre_encode_frames(mel_frames: usize) -> usize {
  causal_conv_len(causal_conv_len(causal_conv_len(mel_frames)))
}

/// Validated hyperparameters for a MultiTalker Parakeet Streaming GGUF.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MultiTalkerConfig {
  pub layers: usize,
  pub d: usize,
  pub heads: usize,
  pub d_ff: usize,
  pub kernel: usize,
  pub sub_ch: usize,
  pub sub_freq: usize,
  pub att_left: usize,
  pub att_right: usize,
  pub choices: Vec<(usize, usize)>,
  pub pre_encode_cache: usize,
  pub drop_extra: usize,
  pub pred_hidden: usize,
  pub pred_layers: usize,
  pub joint_hidden: usize,
  pub classes: usize,
  pub blank: usize,
  pub max_symbols: usize,
  pub max_speakers: usize,
}

impl MultiTalkerConfig {
  pub(crate) fn load(g: &Gguf) -> Result<Self> {
    for (key, want) in [
      ("general.architecture", "parakeet"),
      ("stt.parakeet.head_kind", "rnnt"),
      ("stt.parakeet.encoder.att_context_style", "chunked_limited"),
      ("stt.parakeet.encoder.conv_norm_type", "layer_norm"),
      ("stt.parakeet.spk_kernel_type", "ff"),
      ("stt.parakeet.joint.activation", "relu"),
      ("stt.frontend.type", "mel"),
      ("stt.frontend.window", "hann"),
      ("stt.frontend.normalize", "none"),
      ("tokenizer.ggml.model", "bpe"),
    ] {
      g.check(key, &[want])?;
    }
    for (key, want) in [
      ("stt.frontend.sample_rate", 16000u32),
      ("stt.frontend.num_mels", MELS as u32),
      ("stt.frontend.n_fft", 512),
      ("stt.frontend.win_length", 400),
      ("stt.frontend.hop_length", HOP as u32),
      ("stt.parakeet.encoder.subsampling_factor", SUBSAMPLING as u32),
      ("stt.parakeet.joint.num_extra_outputs", 0),
    ] {
      g.check(key, &[want])?;
    }
    g.check("stt.frontend.pre_emphasis", &[0.97f32])?;
    g.check("stt.frontend.f_min", &[0.0f32])?;
    g.check("stt.frontend.f_max", &[8000.0f32])?;
    g.check("stt.parakeet.encoder.use_bias", &[false])?;
    g.check("stt.parakeet.encoder.xscaling", &[false])?;
    g.check("stt.parakeet.encoder.causal_downsampling", &[true])?;
    g.check("stt.parakeet.add_bg_spk_kernel", &[true])?;

    let spk_layers = g.array::<i32>("stt.parakeet.spk_kernel_layers")?;
    if spk_layers != [0] {
      bail!("unsupported spk_kernel_layers {spk_layers:?}, expected [0]");
    }

    let u = |k: &str| g.get::<u32>(k).map(|v| v as usize);
    let i = |k: &str| g.get::<i32>(k);
    let layers = u("stt.parakeet.encoder.n_layers")?;
    let d = u("stt.parakeet.encoder.d_model")?;
    let heads = u("stt.parakeet.encoder.n_heads")?;
    let d_ff = u("stt.parakeet.encoder.d_ff")?;
    let kernel = u("stt.parakeet.encoder.conv_kernel")?;
    let sub_ch = u("stt.parakeet.encoder.subsampling_channels")?;
    let att_left = i("stt.parakeet.encoder.att_context_left")?;
    let att_right = i("stt.parakeet.encoder.att_context_right")?;
    let conv_left = i("stt.parakeet.encoder.conv_context_left")?;
    let conv_right = i("stt.parakeet.encoder.conv_context_right")?;
    let pre_encode_cache = u("stt.parakeet.encoder.pre_encode_cache_size")?;
    let drop_extra = u("stt.parakeet.encoder.drop_extra_pre_encoded")?;
    let pred_hidden = u("stt.parakeet.predictor.hidden")?;
    let pred_layers = u("stt.parakeet.predictor.n_layers")?;
    let joint_hidden = u("stt.parakeet.joint.hidden")?;
    let max_symbols = u("stt.parakeet.rnnt.max_symbols")?;
    let max_speakers = u("stt.parakeet.num_speakers")?;
    let vocab = g.array::<&str>("tokenizer.ggml.tokens")?;
    let types = g.array::<i32>("tokenizer.ggml.token_type")?;
    let blank = u("tokenizer.ggml.blank_token_id")?;
    let classes = vocab.len();
    g.check("stt.parakeet.predictor.vocab", &[classes as u32])?;

    if layers == 0 || d == 0 || d > 1024 || heads == 0 || !d.is_multiple_of(heads) {
      bail!("unsupported encoder shape: layers={layers}, d={d}, heads={heads}");
    }
    let head_dim = d / heads;
    if head_dim > 256 || !head_dim.is_multiple_of(2) {
      bail!("unsupported attention head_dim {head_dim}");
    }
    if kernel < 2 || conv_left != (kernel - 1) as i32 || conv_right != 0 {
      bail!("expected causal conv context ({}, 0), got ({conv_left}, {conv_right})", kernel - 1);
    }
    if att_left < 0 || att_right < 0 {
      bail!("chunked_limited requires non-negative att_context, got [{att_left}, {att_right}]");
    }
    if att_left == 0 {
      bail!("att_context_left must be positive for streaming KV cache");
    }
    if pre_encode_cache != SUBSAMPLING + 1 {
      bail!("unexpected pre_encode_cache_size {pre_encode_cache}, expected {}", SUBSAMPLING + 1);
    }
    let expected_drop = 1 + (pre_encode_cache - 1) / SUBSAMPLING;
    if drop_extra != expected_drop {
      bail!("unexpected drop_extra_pre_encoded {drop_extra}, expected {expected_drop}");
    }
    if pred_hidden == 0 || pred_layers == 0 || joint_hidden == 0 || max_symbols == 0 {
      bail!("invalid RNN-T head dimensions");
    }
    if types.len() != classes || blank >= classes {
      bail!("invalid vocabulary: classes={classes}, types={}, blank={blank}", types.len());
    }
    if max_speakers == 0 {
      bail!("num_speakers must be positive");
    }

    let raw_choices = g.array::<i32>("stt.parakeet.encoder.att_context_size_choices")?;
    if raw_choices.is_empty() || !raw_choices.len().is_multiple_of(2) {
      bail!("malformed att_context_size_choices: {raw_choices:?}");
    }
    let mut choices = Vec::with_capacity(raw_choices.len() / 2);
    for pair in raw_choices.as_chunks::<2>().0 {
      if pair[0] < 0 || pair[1] < 0 {
        bail!("negative att_context_size_choices entry: {pair:?}");
      }
      choices.push((pair[0] as usize, pair[1] as usize));
    }
    let sub_freq = causal_pre_encode_frames(MELS);
    Ok(Self {
      layers,
      d,
      heads,
      d_ff,
      kernel,
      sub_ch,
      sub_freq,
      att_left: att_left as usize,
      att_right: att_right as usize,
      choices,
      pre_encode_cache,
      drop_extra,
      pred_hidden,
      pred_layers,
      joint_hidden,
      classes,
      blank,
      max_symbols,
      max_speakers,
    })
  }

  pub(crate) fn head_dim(&self) -> usize {
    self.d / self.heads
  }

  pub(crate) fn chunk_enc(&self) -> usize {
    self.att_right + 1
  }

  /// First chunk feeds `1 + 8 * R` mel frames (giving `R + 1` causal encoder frames).
  pub(crate) fn mel_first(&self) -> usize {
    1 + SUBSAMPLING * self.att_right
  }

  /// Subsequent chunks advance by `8 * (R + 1)` mel frames with `pre_encode_cache` prepended.
  pub(crate) fn mel_chunk(&self) -> usize {
    SUBSAMPLING * self.chunk_enc()
  }

  pub(crate) fn max_feed_mel(&self) -> usize {
    self.mel_first().max(self.pre_encode_cache + self.mel_chunk())
  }
}

/// One streaming chunk window over a clip's mel spectrogram `[total_mel][MELS]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ChunkWindow {
  pub chunk_idx: usize,
  pub c0_new: usize,
  pub c0_feed: usize,
  pub c1: usize,
  pub t_enc0: usize,
  pub n_new_enc: usize,
  pub drop_extra: usize,
}

/// Builds the cache-aware chunk grid matching NeMo's `CacheAwareStreamingAudioBuffer` and
/// `transcribe.cpp`'s `run_streaming_passes`.
pub(crate) fn chunk_grid(cfg: &MultiTalkerConfig, total_mel: usize) -> Vec<ChunkWindow> {
  let mel_first = cfg.mel_first();
  let mel_chunk = cfg.mel_chunk();
  let chunk_enc = cfg.chunk_enc();
  let mut out = Vec::new();
  let mut k = 0usize;
  loop {
    let c0_new = if k == 0 { 0 } else { mel_first + (k - 1) * mel_chunk };
    if c0_new >= total_mel {
      break;
    }
    let c0_feed = if k == 0 { 0 } else { c0_new.saturating_sub(cfg.pre_encode_cache) };
    let span = if k == 0 { mel_first } else { mel_chunk };
    let c1 = (c0_new + span).min(total_mel);
    let drop_extra = if k == 0 { 0 } else { cfg.drop_extra };
    let pre_frames = causal_pre_encode_frames(c1 - c0_feed);
    if pre_frames <= drop_extra {
      break;
    }
    out.push(ChunkWindow {
      chunk_idx: k,
      c0_new,
      c0_feed,
      c1,
      t_enc0: k * chunk_enc,
      n_new_enc: pre_frames - drop_extra,
      drop_extra,
    });
    k += 1;
  }
  out
}

/// Pools 10 ms Sortformer frame probabilities `[t_10ms][n_speakers]` into 80 ms MultiTalker
/// encoder-rate probabilities `[ceil_or_floor][n_speakers]` by averaging each 8-frame block
/// (matching `src/sortformer/mod.rs::fill_chunk_preds`). Trailing partial frames (< 8) are
/// averaged over the remaining count so the clip tail stays aligned.
pub(crate) fn align_sortformer_10ms_to_80ms(
  probs_10ms: &[f32],
  n_speakers: usize,
) -> Result<(Vec<f32>, usize)> {
  if n_speakers == 0 {
    bail!("n_speakers must be positive");
  }
  if !probs_10ms.len().is_multiple_of(n_speakers) {
    bail!(
      "diarization buffer len {} is not a multiple of n_speakers {n_speakers}",
      probs_10ms.len()
    );
  }
  if probs_10ms.iter().any(|v| !v.is_finite() || *v < 0.0 || *v > 1.0) {
    bail!("diarization probabilities must be finite and in [0.0, 1.0]");
  }
  let t_10 = probs_10ms.len() / n_speakers;
  let t_80 = t_10.div_ceil(SUBSAMPLING);
  let mut out = vec![0.0f32; t_80 * n_speakers];
  for (blk, dst) in out.chunks_exact_mut(n_speakers).enumerate() {
    let f0 = blk * SUBSAMPLING;
    let f1 = (f0 + SUBSAMPLING).min(t_10);
    let count = (f1 - f0) as f32;
    for f in f0..f1 {
      let row = &probs_10ms[f * n_speakers..(f + 1) * n_speakers];
      for (d, &p) in dst.iter_mut().zip(row) {
        *d += p;
      }
    }
    for d in dst.iter_mut() {
      *d /= count;
    }
  }
  Ok((out, t_80))
}

/// Borrowed 80 ms diarization probability matrix `[t_diar][n_spk]`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Diarization<'a> {
  pub probs_80ms: &'a [f32],
  pub t_diar: usize,
  pub n_spk: usize,
}

/// Options controlling speaker-activity masking and optional inactive-span token gating.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct MaskOptions {
  /// Probability threshold in `(0.0, 1.0)` for active speakers, background union, and chunk
  /// gating.
  pub activity_threshold: f32,
  /// Optional margin (ms) around target-active 80 ms frames for suppressing leaked tokens.
  /// `None` keeps unfiltered decoding behavior.
  pub inactive_token_margin_ms: Option<u32>,
}

impl Default for MaskOptions {
  fn default() -> Self {
    Self { activity_threshold: ACTIVITY_THRESHOLD, inactive_token_margin_ms: None }
  }
}

impl MaskOptions {
  /// Overlap-retry configuration using [`OVERLAP_ACTIVITY_THRESHOLD`] (`0.3`).
  pub(crate) const fn overlap_retry(inactive_token_margin_ms: Option<u32>) -> Self {
    Self { activity_threshold: OVERLAP_ACTIVITY_THRESHOLD, inactive_token_margin_ms }
  }

  pub(crate) fn validate(&self) -> Result<()> {
    validate_activity_threshold(self.activity_threshold)
  }
}

/// Validates that an activity threshold is finite and strictly inside `(0.0, 1.0)`.
fn validate_activity_threshold(threshold: f32) -> Result<()> {
  if !threshold.is_finite() || threshold <= 0.0 || threshold >= 1.0 {
    bail!("activity threshold must be finite and in (0.0, 1.0), got {threshold}");
  }
  Ok(())
}

/// Per-frame target probabilities and binarized background union for one speaker.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SpeakerMask {
  pub spk_raw: Vec<f32>,
  pub bg_union: Vec<f32>,
  pub threshold: f32,
}

impl SpeakerMask {
  pub(crate) fn from_diar(
    diar: Diarization<'_>,
    active: &[usize],
    target_speaker: usize,
    threshold: f32,
  ) -> Result<Self> {
    let (spk_raw, bg_union) = build_speaker_supervision(
      diar.probs_80ms,
      diar.t_diar,
      diar.n_spk,
      active,
      target_speaker,
      threshold,
    )?;
    Ok(Self { spk_raw, bg_union, threshold })
  }

  pub(crate) fn chunk_is_active(
    &self,
    chunk_idx: usize,
    chunk_enc: usize,
    buffer_chunks: usize,
  ) -> bool {
    chunk_is_active(&self.spk_raw, chunk_idx, chunk_enc, buffer_chunks, self.threshold)
  }

  pub(crate) fn push_chunk(
    &self,
    spk_buf: &mut Vec<f32>,
    bg_buf: &mut Vec<f32>,
    t_enc0: usize,
    n_new_enc: usize,
  ) {
    push_chunk_masks(spk_buf, bg_buf, &self.spk_raw, &self.bg_union, t_enc0, n_new_enc);
  }
}

/// Validates and builds `(spk_raw, bg_union)` per-frame supervision vectors for `target_speaker`
/// from `[t_diar][n_speakers]` 80 ms probabilities. `spk_raw` keeps raw sigmoids; `bg_union` is
/// the binarized union (`> threshold`) of the other *active* speaker slots (avoiding NeMo's
/// `inactive_speaker_ids` slot-vs-position indexing bug).
pub(crate) fn build_speaker_supervision(
  probs_80ms: &[f32],
  t_diar: usize,
  n_speakers: usize,
  active: &[usize],
  target_speaker: usize,
  threshold: f32,
) -> Result<(Vec<f32>, Vec<f32>)> {
  validate_activity_threshold(threshold)?;
  if n_speakers == 0 || t_diar == 0 {
    bail!("empty diarization mask: t_diar={t_diar}, n_speakers={n_speakers}");
  }
  let expected = t_diar
    .checked_mul(n_speakers)
    .ok_or_else(|| Error::Model("diarization mask size overflow".into()))?;
  if probs_80ms.len() != expected {
    bail!(
      "diarization mask len {} != expected {expected} ({t_diar} x {n_speakers})",
      probs_80ms.len()
    );
  }
  if probs_80ms.iter().any(|v| !v.is_finite() || *v < 0.0 || *v > 1.0) {
    bail!("diarization probabilities must be finite and in [0.0, 1.0]");
  }
  if target_speaker >= n_speakers {
    bail!("target speaker {target_speaker} out of range for {n_speakers} speakers");
  }
  for &s in active {
    if s >= n_speakers {
      bail!("active speaker {s} out of range for {n_speakers} speakers");
    }
  }
  let mut spk = vec![0.0f32; t_diar];
  let mut bg = vec![0.0f32; t_diar];
  for t in 0..t_diar {
    let row = &probs_80ms[t * n_speakers..(t + 1) * n_speakers];
    spk[t] = row[target_speaker];
    if active.iter().any(|&o| o != target_speaker && row[o] > threshold) {
      bg[t] = 1.0;
    }
  }
  Ok((spk, bg))
}

/// NeMo `cache_gating`: active in chunk `k` iff max probability over the last `buffer_chunks`
/// chunks (including `k`) exceeds `threshold`.
pub(crate) fn chunk_is_active(
  spk_raw: &[f32],
  chunk_idx: usize,
  chunk_enc: usize,
  buffer_chunks: usize,
  threshold: f32,
) -> bool {
  let start_chunk = chunk_idx.saturating_add(1).saturating_sub(buffer_chunks);
  let begin = start_chunk * chunk_enc;
  let end = ((chunk_idx + 1) * chunk_enc).min(spk_raw.len());
  if begin >= end {
    return false;
  }
  spk_raw[begin..end].iter().any(|&p| p > threshold)
}

/// Target-speaker diarizer probability summary over a decoded token or utterance span.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ActivityScore {
  /// Mean target-speaker probability over overlapping 80 ms frames.
  pub mean: f32,
  /// Maximum target-speaker probability over overlapping 80 ms frames.
  pub max: f32,
  /// Number of valid 80 ms frames covered by the span.
  pub frames: usize,
}

/// Decoded token paired with its target-speaker probability over `[start_ms, start_ms + FRAME_MS)`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ScoredToken {
  pub token: Token,
  pub activity: Option<ActivityScore>,
}

/// Transcript paired with per-token and utterance-level target-speaker activity scores so
/// additive merge callers can rank speakers when suppressing cross-speaker leakage.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ScoredTranscript {
  pub transcript: Transcript,
  pub tokens: Vec<ScoredToken>,
  pub activity: Option<ActivityScore>,
}

/// Returns the slice of 80 ms frames in `spk_raw` overlapping `[start_ms - margin_ms,
/// end_ms + margin_ms)`.
fn span_frame_slice(spk_raw: &[f32], start_ms: u32, end_ms: u32, margin_ms: u32) -> Option<&[f32]> {
  if spk_raw.is_empty() || end_ms <= start_ms {
    return None;
  }
  let lo = start_ms.saturating_sub(margin_ms);
  let hi = end_ms.saturating_add(margin_ms);
  let f0 = (lo / FRAME_MS) as usize;
  let f1 = (hi.div_ceil(FRAME_MS) as usize).min(spk_raw.len());
  (f0 < f1).then(|| &spk_raw[f0..f1])
}

/// Summarizes `spk_raw` probabilities over the 80 ms encoder frames overlapping `[start_ms,
/// end_ms)`. Returns `None` when the span is empty or falls outside `spk_raw`.
pub(crate) fn score_span_activity(
  spk_raw: &[f32],
  start_ms: u32,
  end_ms: u32,
) -> Option<ActivityScore> {
  let slice = span_frame_slice(spk_raw, start_ms, end_ms, 0)?;
  let mut sum = 0.0f64;
  let mut max = f32::NEG_INFINITY;
  for &p in slice {
    sum += p as f64;
    max = max.max(p);
  }
  let frames = slice.len();
  Some(ActivityScore { mean: (sum / frames as f64) as f32, max, frames })
}

fn score_tokens_with_bounds(
  tokens: &[Token],
  spk_raw: &[f32],
) -> (Vec<ScoredToken>, Option<(u32, u32)>) {
  let mut scored = Vec::with_capacity(tokens.len());
  let mut bounds: Option<(u32, u32)> = None;
  for tok in tokens {
    bounds = Some(match bounds {
      None => (tok.start_ms, tok.start_ms),
      Some((lo, hi)) => (lo.min(tok.start_ms), hi.max(tok.start_ms)),
    });
    scored.push(ScoredToken {
      token: tok.clone(),
      activity: score_span_activity(spk_raw, tok.start_ms, tok.start_ms.saturating_add(FRAME_MS)),
    });
  }
  (scored, bounds)
}

/// Attaches target-speaker activity scores over `[start_ms, start_ms + FRAME_MS)` to each token.
pub(crate) fn score_tokens(tokens: &[Token], spk_raw: &[f32]) -> Vec<ScoredToken> {
  score_tokens_with_bounds(tokens, spk_raw).0
}

/// Attaches per-token and utterance-level target-speaker activity scores to `transcript`.
pub(crate) fn score_transcript(transcript: Transcript, spk_raw: &[f32]) -> ScoredTranscript {
  let (tokens, bounds) = score_tokens_with_bounds(&transcript.tokens, spk_raw);
  let activity =
    bounds.and_then(|(lo, hi)| score_span_activity(spk_raw, lo, hi.saturating_add(FRAME_MS)));
  ScoredTranscript { transcript, tokens, activity }
}

/// Returns `true` when `frame`'s `[start_ms, start_ms + FRAME_MS)` span, expanded by `margin_ms`
/// on both sides, overlaps at least one frame in `spk_raw` with `p > threshold`.
fn frame_is_active(frame: u32, spk_raw: &[f32], threshold: f32, margin_ms: u32) -> bool {
  let Some(start_ms) = frame.checked_mul(FRAME_MS) else {
    return false;
  };
  let end_ms = start_ms.saturating_add(FRAME_MS);
  span_frame_slice(spk_raw, start_ms, end_ms, margin_ms)
    .is_some_and(|slice| slice.iter().any(|&p| p > threshold))
}

/// Filters `(token_id, enc_frame)` pairs to those whose `[start_ms, start_ms + FRAME_MS)` span,
/// expanded by `margin_ms` on both sides, overlaps at least one frame with `p > threshold`.
pub(crate) fn filter_inactive_tokens(
  raw: &[(u32, u32)],
  spk_raw: &[f32],
  threshold: f32,
  margin_ms: u32,
) -> Result<Vec<(u32, u32)>> {
  validate_activity_threshold(threshold)?;
  Ok(
    raw
      .iter()
      .copied()
      .filter(|&(_, frame)| frame_is_active(frame, spk_raw, threshold, margin_ms))
      .collect(),
  )
}

/// Groups consecutive SentencePiece subword tokens into words (starting a new word on `▁` or a
/// leading ASCII space) and keeps an entire word whenever any token inside it overlaps an active
/// frame (`p > threshold`) within `margin_ms`. Drops a word only when all of its tokens are
/// outside active windows, preventing mid-word truncation at probability edges.
pub(crate) fn filter_inactive_words(
  raw: &[(u32, u32)],
  pieces: &[String],
  spk_raw: &[f32],
  threshold: f32,
  margin_ms: u32,
) -> Result<Vec<(u32, u32)>> {
  validate_activity_threshold(threshold)?;
  if raw.len() != pieces.len() {
    bail!("word filter length mismatch: {} tokens for {} pieces", raw.len(), pieces.len());
  }
  let mut out = Vec::with_capacity(raw.len());
  let mut start = 0usize;
  while start < raw.len() {
    let mut end = start + 1;
    while end < raw.len() && !pieces[end].starts_with(['▁', ' ']) {
      end += 1;
    }
    if raw[start..end]
      .iter()
      .any(|&(_, frame)| frame_is_active(frame, spk_raw, threshold, margin_ms))
    {
      out.extend_from_slice(&raw[start..end]);
    }
    start = end;
  }
  Ok(out)
}

/// Pure-Rust CPU reference of a 2-layer bias+ReLU speaker kernel `W3 · relu(W0 · (x * m) + b0) +
/// b3`.
pub(crate) fn apply_ff_kernel_cpu(
  x: &mut [f32],
  mask: &[f32],
  d: usize,
  w0: &[f32],
  b0: &[f32],
  w3: &[f32],
  b3: &[f32],
) -> Result<()> {
  let t = mask.len();
  if x.len() != t * d || w0.len() != d * d || w3.len() != d * d || b0.len() != d || b3.len() != d {
    bail!("speaker kernel shape mismatch");
  }
  let mut h = vec![0.0f32; d];
  for ti in 0..t {
    let row = &mut x[ti * d..(ti + 1) * d];
    let m = mask[ti];
    for o in 0..d {
      let mut acc = b0[o];
      let wr = &w0[o * d..(o + 1) * d];
      for c in 0..d {
        acc += wr[c] * (row[c] * m);
      }
      h[o] = acc.max(0.0);
    }
    for o in 0..d {
      let mut acc = b3[o];
      let wr = &w3[o * d..(o + 1) * d];
      for c in 0..d {
        acc += wr[c] * h[c];
      }
      row[o] += acc;
    }
  }
  Ok(())
}

/// Pure RNN-T greedy decoder (no duration head), supporting chunk-by-chunk stateful decoding.
pub(crate) struct RnntDecoder {
  hidden: usize,
  layers: usize,
  joint: usize,
  classes: usize,
  blank: usize,
  max_symbols: usize,
  embed: Matrix,
  lstm: Vec<LstmLayer>,
  pred_w: Matrix,
  pred_b: Vec<f32>,
  out_w: Matrix,
  out_b: Vec<f32>,
}

struct LstmLayer {
  wx: Matrix,
  wh: Matrix,
  bias: Vec<f32>,
}

/// Mutable per-speaker RNN-T decoding state.
#[derive(Clone)]
pub(crate) struct RnntState {
  /// Per-layer `(h, c)` concatenated, length `2 * n_layers * hidden`.
  lstm_state: Vec<f32>,
  next_state: Vec<f32>,
  pred_proj: Vec<f32>,
  x: Vec<f32>,
  gx: Vec<f32>,
  gh: Vec<f32>,
  z: Vec<f32>,
  logits: Vec<f32>,
  /// Emitted `(token_id, absolute_enc_frame)` pairs.
  pub tokens: Vec<(u32, u32)>,
}

impl RnntState {
  pub(crate) fn new(dec: &RnntDecoder) -> Self {
    let sl = 2 * dec.layers * dec.hidden;
    let mut s = Self {
      lstm_state: vec![0.0; sl],
      next_state: vec![0.0; sl],
      pred_proj: vec![0.0; dec.joint],
      x: vec![0.0; dec.hidden],
      gx: vec![0.0; 4 * dec.hidden],
      gh: vec![0.0; 4 * dec.hidden],
      z: vec![0.0; dec.joint],
      logits: vec![0.0; dec.classes],
      tokens: Vec::new(),
    };
    dec.predict(None, &mut s);
    // Keep initial prediction at zero-state (matching NeMo's `previous_hypotheses = None`).
    s
  }

  pub(crate) fn reset(&mut self, dec: &RnntDecoder) {
    self.lstm_state.fill(0.0);
    self.next_state.fill(0.0);
    self.pred_proj.fill(0.0);
    self.x.fill(0.0);
    self.gx.fill(0.0);
    self.gh.fill(0.0);
    self.z.fill(0.0);
    self.logits.fill(0.0);
    self.tokens.clear();
    dec.predict(None, self);
  }

  /// Exact heap byte count of persistent per-speaker decoder state (excluding transient output
  /// token growth).
  pub(crate) fn persistent_bytes(&self) -> usize {
    (self.lstm_state.len() + self.pred_proj.len()) * size_of::<f32>()
  }

  /// Exact heap byte count including scratch vectors for concurrent decoding.
  pub(crate) fn full_bytes(&self) -> usize {
    (self.lstm_state.len()
      + self.next_state.len()
      + self.pred_proj.len()
      + self.x.len()
      + self.gx.len()
      + self.gh.len()
      + self.z.len()
      + self.logits.len())
      * size_of::<f32>()
      + self.tokens.len() * size_of::<(u32, u32)>()
  }
}

impl RnntDecoder {
  pub(crate) fn load(g: &Gguf, cfg: &MultiTalkerConfig) -> Result<Self> {
    let t = |name: &str, dims: &[usize]| g.tensor(name, dims)?.to_f32();
    let q = |name: &str, dims: &[usize]| Matrix::new(&g.tensor(name, dims)?);
    let h = cfg.pred_hidden;
    let j = cfg.joint_hidden;
    let lstm = (0..cfg.pred_layers)
      .map(|l| {
        Ok(LstmLayer {
          wx: q(&format!("pred.lstm.{l}.Wx"), &[h, 4 * h])?,
          wh: q(&format!("pred.lstm.{l}.Wh"), &[h, 4 * h])?,
          bias: t(&format!("pred.lstm.{l}.bias"), &[4 * h])?,
        })
      })
      .collect::<Result<_>>()?;
    Ok(Self {
      hidden: h,
      layers: cfg.pred_layers,
      joint: j,
      classes: cfg.classes,
      blank: cfg.blank,
      max_symbols: cfg.max_symbols,
      embed: q("pred.embed.weight", &[h, cfg.classes])?,
      lstm,
      pred_w: q("joint.pred.weight", &[h, j])?,
      pred_b: t("joint.pred.bias", &[j])?,
      out_w: q("joint.out.weight", &[j, cfg.classes])?,
      out_b: t("joint.out.bias", &[cfg.classes])?,
    })
  }

  fn predict(&self, token: Option<usize>, sc: &mut RnntState) {
    let n = self.hidden;
    match token {
      None => sc.x.fill(0.0),
      Some(tok) => self.embed.row_into(tok, &mut sc.x),
    }
    for ((l, s), out) in self
      .lstm
      .iter()
      .zip(sc.lstm_state.chunks_exact(2 * n))
      .zip(sc.next_state.chunks_exact_mut(2 * n))
    {
      let (h, c) = s.split_at(n);
      matvecs_into([(&l.wx, &sc.x, &mut sc.gx), (&l.wh, h, &mut sc.gh)]);
      let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());
      let gate = |i: usize| sc.gx[i] + sc.gh[i] + l.bias[i];
      let (nh, nc) = out.split_at_mut(n);
      for k in 0..n {
        let (i, f, g, o) = (gate(k), gate(n + k), gate(2 * n + k), gate(3 * n + k));
        nc[k] = sigmoid(f) * c[k] + sigmoid(i) * g.tanh();
        nh[k] = sigmoid(o) * nc[k].tanh();
      }
      sc.x.copy_from_slice(nh);
    }
    matvecs_into([(&self.pred_w, &sc.x, &mut sc.pred_proj)]);
    for (d, b) in sc.pred_proj.iter_mut().zip(&self.pred_b) {
      *d += b;
    }
  }

  /// Decodes one chunk of `enc` (rows of `width`, first `joint` entries hold `joint.enc(h)`),
  /// recording absolute encoder frame `abs_frames[f]` for each emitted token.
  pub(crate) fn step_chunk(
    &self,
    state: &mut RnntState,
    enc: &[f32],
    width: usize,
    abs_frames: &[u32],
  ) {
    let j = self.joint;
    for (f, &abs_f) in abs_frames.iter().enumerate() {
      let row = &enc[f * width..][..j];
      let mut emitted = 0usize;
      while emitted < self.max_symbols {
        for ((z, &e), &p) in state.z.iter_mut().zip(row).zip(&state.pred_proj) {
          *z = (e + p).max(0.0);
        }
        matvecs_into([(&self.out_w, &state.z, &mut state.logits)]);
        for (d, b) in state.logits.iter_mut().zip(&self.out_b) {
          *d += b;
        }
        let tok = argmax(&state.logits);
        if tok == self.blank {
          break;
        }
        state.tokens.push((tok as u32, abs_f));
        std::mem::swap(&mut state.lstm_state, &mut state.next_state);
        self.predict(Some(tok), state);
        emitted += 1;
      }
    }
  }
}

/// Pure greedy RNN-T loop helper for unit tests over scripted joint decisions.
pub(crate) fn rnnt_greedy_scripted(
  frames: usize,
  blank: usize,
  max_symbols: usize,
  mut joint: impl FnMut(usize, Option<usize>) -> usize,
) -> Vec<(u32, u32)> {
  let mut out = Vec::new();
  let mut pending = None;
  for t in 0..frames {
    let mut emitted = 0usize;
    while emitted < max_symbols {
      let tok = joint(t, pending.take());
      if tok == blank {
        break;
      }
      out.push((tok as u32, t as u32));
      pending = Some(tok);
      emitted += 1;
    }
  }
  out
}

/// Exact memory footprint report comparing sequential (1 reusable GPU state slot) vs concurrent
/// (`N` live GPU state slots) execution sharing immutable model weights.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StateFootprint {
  pub model_file_bytes: usize,
  pub scratch_gpu_bytes: usize,
  pub per_speaker_kv_gpu_bytes: usize,
  pub per_speaker_time_gpu_bytes: usize,
  pub per_speaker_channel_equiv_gpu_bytes: usize,
  pub per_speaker_dec_cpu_bytes: usize,
}

impl StateFootprint {
  pub(crate) fn per_speaker_gpu_bytes(&self) -> usize {
    self.per_speaker_kv_gpu_bytes + self.per_speaker_time_gpu_bytes
  }

  /// GPU bytes for sequential execution (immutable weights + 1 shared chunk arena + 1 slot).
  pub(crate) fn sequential_gpu_bytes(&self) -> usize {
    self.model_file_bytes + self.scratch_gpu_bytes + self.per_speaker_gpu_bytes()
  }

  /// GPU bytes for `n_speakers` concurrent live slots sharing immutable weights + 1 arena.
  pub(crate) fn concurrent_gpu_bytes(&self, n_speakers: usize) -> usize {
    self.model_file_bytes + self.scratch_gpu_bytes + n_speakers * self.per_speaker_gpu_bytes()
  }

  /// Headroom remaining inside an 8 GiB VRAM budget.
  pub(crate) fn headroom_8gib(used: usize) -> isize {
    VRAM_BUDGET_8GIB as isize - used as isize
  }
}

struct CausalSubsampling {
  ch: usize,
  mels: usize,
  conv0: Channels,
  conv2: Channels,
  conv3: Linear,
  conv5: Channels,
  conv6: Linear,
  out: Linear,
}

impl CausalSubsampling {
  fn load(gpu: &Gpu, g: &Gguf, cfg: &MultiTalkerConfig) -> Result<Self> {
    let ch = cfg.sub_ch;
    let conv = |i: usize| {
      let p = format!("enc.pre_encode.conv.{i}");
      let w = g.tensor(&format!("{p}.weight"), &[3, 3, 1, ch])?.to_f32()?;
      let w: Vec<f32> = (0..9 * ch).map(|e| w[e % ch * 9 + e / ch]).collect();
      gpu.channels(&w, &g.tensor(&format!("{p}.bias"), &[ch])?.to_f32()?)
    };
    Ok(Self {
      ch,
      mels: MELS,
      conv0: conv(0)?,
      conv2: conv(2)?,
      conv3: conformer::linear(gpu, g, &["enc.pre_encode.conv.3".into()], &[1, 1, ch, ch], true)?,
      conv5: conv(5)?,
      conv6: conformer::linear(gpu, g, &["enc.pre_encode.conv.6".into()], &[1, 1, ch, ch], true)?,
      out: conformer::linear(
        gpu,
        g,
        &["enc.pre_encode.out".into()],
        &[ch * cfg.sub_freq, cfg.d],
        true,
      )?,
    })
  }

  fn record(&self, p: &mut Pass, s: &ChunkScratch, mel_frames: usize) -> usize {
    let ch = self.ch;
    let (t1, f1) = (causal_conv_len(mel_frames), causal_conv_len(self.mels));
    let (t2, f2) = (causal_conv_len(t1), causal_conv_len(f1));
    let (t3, f3) = (causal_conv_len(t2), causal_conv_len(f2));
    p.causal_conv2d(&s.mel, &self.conv0, &s.sub_a, [mel_frames, self.mels, ch], true, true);
    p.causal_conv2d(&s.sub_a, &self.conv2, &s.sub_b, [t1, f1, ch], false, false);
    p.gemm(&s.sub_b, &self.conv3, &s.sub_a, t2 * f2, Epilogue::Relu);
    p.causal_conv2d(&s.sub_a, &self.conv5, &s.sub_b, [t2, f2, ch], false, false);
    p.gemm(&s.sub_b, &self.conv6, &s.sub_a, t3 * f3, Epilogue::Relu);
    p.flatten(&s.sub_a, (&s.sub_b, 0), t3, f3, ch);
    p.gemm(&s.sub_b, &self.out, &s.pre_out, t3, Epilogue::Bias);
    t3
  }
}

struct SpkKernel {
  k0: Linear,
  k3: Linear,
}

impl SpkKernel {
  fn load(gpu: &Gpu, g: &Gguf, prefix: &str, d: usize) -> Result<Self> {
    Ok(Self {
      k0: conformer::linear(gpu, g, &[format!("{prefix}.0")], &[d, d], true)?,
      k3: conformer::linear(gpu, g, &[format!("{prefix}.3")], &[d, d], true)?,
    })
  }

  fn record(&self, p: &mut Pass, x: &Buffer, mask: &Buffer, s: &ChunkScratch, t: usize, d: usize) {
    p.scale_rows(x, mask, &s.y, t, d);
    p.gemm(&s.y, &self.k0, &s.h, t, Epilogue::Relu);
    p.gemm(&s.h, &self.k3, x, t, Epilogue::Residual(1.0));
  }
}

struct BlockIo<'a> {
  s: &'a ChunkScratch,
  x: &'a Buffer,
  y: &'a Buffer,
  pos_proj: Option<&'a Buffer>,
  pos_len: usize,
  k_cur: &'a Buffer,
  v_cur: &'a Buffer,
  k_nxt: &'a Buffer,
  v_nxt: &'a Buffer,
  t_cur: &'a Buffer,
  t_nxt: &'a Buffer,
  t_q: usize,
  valid_cache: usize,
}

struct BatchBlockIo<'a> {
  s: &'a ChunkScratch,
  x: &'a Buffer,
  y: &'a Buffer,
  pos_proj: Option<&'a Buffer>,
  pos_len: usize,
  states: &'a [SpeakerView<'a>],
  t_q: usize,
}

struct SpeakerView<'a> {
  k_cur: &'a Buffer,
  v_cur: &'a Buffer,
  k_nxt: &'a Buffer,
  v_nxt: &'a Buffer,
  t_cur: &'a Buffer,
  t_nxt: &'a Buffer,
  valid_cache: usize,
}

struct ChunkMeta {
  speakers: [usize; MAX_BATCH],
  len: usize,
  t_enc0: usize,
  t_q: usize,
}

struct PreparedRun {
  active: Vec<usize>,
  mel: Vec<f32>,
  grid: Vec<ChunkWindow>,
}

struct ChunkBatch<'a> {
  mel_slice: &'a [f32],
  drop_extra: usize,
  t_q: usize,
  speakers: &'a [usize],
}

struct StreamBlock {
  norm_ff1: Channels,
  ff1: [Linear; 2],
  norm_attn: Channels,
  qkv: Linear,
  pos: Linear,
  out: Linear,
  norm_conv: Channels,
  pw1: Linear,
  dw: Buffer,
  conv_norm: Channels,
  pw2: Linear,
  norm_ff2: Channels,
  ff2: [Linear; 2],
  norm_out: Channels,
}

impl StreamBlock {
  fn load(gpu: &Gpu, g: &Gguf, c: &MultiTalkerConfig, i: usize) -> Result<Self> {
    let (d, f) = (c.d, c.d_ff);
    let p = |name: &str| format!("enc.blocks.{i}.{name}");
    let lin = |name: &str, dims: &[usize]| conformer::linear(gpu, g, &[p(name)], dims, false);
    let f32s = |name: &str, dims: &[usize]| g.tensor(&p(name), dims)?.to_f32();
    let norm = |n: &str| {
      gpu.channels(&f32s(&format!("{n}.weight"), &[d])?, &f32s(&format!("{n}.bias"), &[d])?)
    };
    let w = ["q", "k", "v"].map(|n| g.tensor(&p(&format!("attn.linear_{n}.weight")), &[d, d]));
    let uv = |n: &str| f32s(&format!("attn.pos_bias_{n}"), &[c.head_dim(), c.heads]);
    let bias = [uv("u")?, vec![0.0; 2 * d], uv("v")?].concat();
    let dw = gpu.upload(&f32s("conv.depthwise.weight", &[c.kernel, 1, d])?)?;
    Ok(Self {
      norm_ff1: norm("norm_ff1")?,
      ff1: [lin("ff1.linear1", &[d, f])?, lin("ff1.linear2", &[f, d])?],
      norm_attn: norm("norm_attn")?,
      qkv: gpu.linear(&w.into_iter().collect::<Result<Vec<_>>>()?, &bias)?,
      pos: lin("attn.linear_pos", &[d, d])?,
      out: lin("attn.linear_out", &[d, d])?,
      norm_conv: norm("norm_conv")?,
      pw1: lin("conv.pointwise1", &[1, d, 2 * d])?,
      dw,
      conv_norm: norm("conv.ln")?,
      pw2: lin("conv.pointwise2", &[1, d, d])?,
      norm_ff2: norm("norm_ff2")?,
      ff2: [lin("ff2.linear1", &[d, f])?, lin("ff2.linear2", &[f, d])?],
      norm_out: norm("norm_out")?,
    })
  }

  fn record(&self, p: &mut Pass, c: &MultiTalkerConfig, io: BlockIo<'_>) {
    let BlockIo {
      s,
      x,
      y,
      pos_proj,
      pos_len,
      k_cur,
      v_cur,
      k_nxt,
      v_nxt,
      t_cur,
      t_nxt,
      t_q,
      valid_cache,
    } = io;
    let (d, hd) = (c.d, c.head_dim());

    p.layer_norm(x, &self.norm_ff1, y, t_q, d, None);
    p.gemm(y, &self.ff1[0], &s.h, t_q, Epilogue::Silu);
    p.gemm(&s.h, &self.ff1[1], x, t_q, Epilogue::Residual(0.5));

    p.layer_norm(x, &self.norm_attn, y, t_q, d, None);
    p.gemm(y, &self.qkv, &s.qk, t_q, Epilogue::Bias);
    let pos_buf = match pos_proj {
      Some(cached) => cached,
      None => {
        p.gemm(&s.pos, &self.pos, &s.yr, pos_len, Epilogue::Bias);
        &s.yr
      }
    };
    p.rel_attn_stream(&s.qk, k_cur, v_cur, pos_buf, y, [t_q, c.att_left, valid_cache, c.heads, hd]);
    p.shift_kv_cache(&s.qk, k_cur, v_cur, k_nxt, v_nxt, [t_q, c.att_left, d]);
    p.gemm(y, &self.out, x, t_q, Epilogue::Residual(1.0));

    p.layer_norm(x, &self.norm_conv, y, t_q, d, None);
    p.gemm(y, &self.pw1, &s.qk, t_q, Epilogue::Bias);
    p.causal_conv_glu(&s.qk, [t_cur, t_nxt], &self.dw, &self.conv_norm, y, [t_q, d, c.kernel]);
    p.gemm(y, &self.pw2, x, t_q, Epilogue::Residual(1.0));

    p.layer_norm(x, &self.norm_ff2, y, t_q, d, None);
    p.gemm(y, &self.ff2[0], &s.h, t_q, Epilogue::Silu);
    p.gemm(&s.h, &self.ff2[1], x, t_q, Epilogue::Residual(0.5));

    p.layer_norm(x, &self.norm_out, y, t_q, d, None);
  }

  fn record_batch(&self, p: &mut Pass, c: &MultiTalkerConfig, io: BatchBlockIo<'_>) {
    let BatchBlockIo { s, x, y, pos_proj, pos_len, states, t_q } = io;
    let b_len = states.len();
    debug_assert!(b_len > 1);
    let m = b_len * t_q;
    let (d, hd) = (c.d, c.head_dim());

    p.layer_norm(x, &self.norm_ff1, y, m, d, None);
    p.gemm(y, &self.ff1[0], &s.h, m, Epilogue::Silu);
    p.gemm(&s.h, &self.ff1[1], x, m, Epilogue::Residual(0.5));

    p.layer_norm(x, &self.norm_attn, y, m, d, None);
    p.gemm(y, &self.qkv, &s.qk, m, Epilogue::Bias);
    let pos_buf = match pos_proj {
      Some(cached) => cached,
      None => {
        p.gemm(&s.pos, &self.pos, &s.yr, pos_len, Epilogue::Bias);
        &s.yr
      }
    };
    for (b, qk_s) in s.qk_s.iter().enumerate().take(b_len) {
      p.copy_rows(&s.qk, qk_s, &[(b * t_q, 0, t_q)], 4 * d);
    }
    for (b, st) in states.iter().enumerate() {
      p.rel_attn_stream(
        &s.qk_s[b],
        st.k_cur,
        st.v_cur,
        pos_buf,
        &s.y_s[b],
        [t_q, c.att_left, st.valid_cache, c.heads, hd],
      );
    }
    for (b, st) in states.iter().enumerate() {
      p.shift_kv_cache(&s.qk_s[b], st.k_cur, st.v_cur, st.k_nxt, st.v_nxt, [t_q, c.att_left, d]);
    }
    for (b, y_s) in s.y_s.iter().enumerate().take(b_len) {
      p.copy_rows(y_s, y, &[(0, b * t_q, t_q)], d);
    }
    p.gemm(y, &self.out, x, m, Epilogue::Residual(1.0));

    p.layer_norm(x, &self.norm_conv, y, m, d, None);
    p.gemm(y, &self.pw1, &s.qk, m, Epilogue::Bias);
    for (b, qk_s) in s.qk_s.iter().enumerate().take(b_len) {
      p.copy_rows(&s.qk, qk_s, &[(b * t_q, 0, t_q)], 2 * d);
    }
    for (b, st) in states.iter().enumerate() {
      p.causal_conv_glu(
        &s.qk_s[b],
        [st.t_cur, st.t_nxt],
        &self.dw,
        &self.conv_norm,
        &s.y_s[b],
        [t_q, d, c.kernel],
      );
    }
    for (b, y_s) in s.y_s.iter().enumerate().take(b_len) {
      p.copy_rows(y_s, y, &[(0, b * t_q, t_q)], d);
    }
    p.gemm(y, &self.pw2, x, m, Epilogue::Residual(1.0));

    p.layer_norm(x, &self.norm_ff2, y, m, d, None);
    p.gemm(y, &self.ff2[0], &s.h, m, Epilogue::Silu);
    p.gemm(&s.h, &self.ff2[1], x, m, Epilogue::Residual(0.5));

    p.layer_norm(x, &self.norm_out, y, m, d, None);
  }
}

/// Shared immutable model weights for MultiTalker Parakeet Streaming 0.6B v1.
pub(crate) struct MultiTalkerModel {
  pub cfg: MultiTalkerConfig,
  pub frontend: Frontend,
  pub decoder: RnntDecoder,
  pub tok: Tokenizer,
  special: Vec<bool>,
  subsampling: CausalSubsampling,
  spk_kernel: SpkKernel,
  bg_spk_kernel: SpkKernel,
  blocks: Vec<StreamBlock>,
  joint_enc: Linear,
  model_file_bytes: usize,
}

/// One shared chunk scratch arena reused across every speaker and every chunk.
pub(crate) struct ChunkScratch {
  mel: Buffer,
  sub_a: Buffer,
  sub_b: Buffer,
  pre_out: Buffer,
  x: Buffer,
  y: Buffer,
  h: Buffer,
  qk: Buffer,
  qk_s: [Buffer; MAX_BATCH],
  y_s: [Buffer; MAX_BATCH],
  yr: Buffer,
  pos: Buffer,
  pos_data_full: Vec<f32>,
  pos_proj: std::sync::OnceLock<Vec<Buffer>>,
  spk_mask: Buffer,
  bg_mask: Buffer,
  tm_zeros: Vec<f32>,
  batch_groups: std::sync::Mutex<Groups>,
  out: Buffer,
  read: Buffer,
  bytes: usize,
}

/// Mutable per-speaker streaming state (double-buffered encoder caches + RNN-T LSTM state + bind
/// groups).
pub(crate) struct SpeakerGpuState {
  k_cache: Vec<[Buffer; 2]>,
  v_cache: Vec<[Buffer; 2]>,
  time_cache: Vec<[Buffer; 2]>,
  parity: usize,
  time_dirty: bool,
  filled: usize,
  groups: Groups,
  pub dec: RnntState,
  pub fed_frames: Vec<u32>,
}

impl SpeakerGpuState {
  pub(crate) fn new(gpu: &Gpu, model: &MultiTalkerModel) -> Self {
    let c = &model.cfg;
    let kv = c.att_left * c.d;
    let tm = (c.kernel - 1) * c.d;
    let k_cache = (0..c.layers).map(|_| [gpu.buffer(kv), gpu.buffer(kv)]).collect();
    let v_cache = (0..c.layers).map(|_| [gpu.buffer(kv), gpu.buffer(kv)]).collect();
    let time_cache = (0..c.layers).map(|_| [gpu.buffer(tm), gpu.buffer(tm)]).collect();
    Self {
      k_cache,
      v_cache,
      time_cache,
      parity: 0,
      time_dirty: false,
      filled: 0,
      groups: Groups::new(),
      dec: RnntState::new(&model.decoder),
      fed_frames: Vec::new(),
    }
  }

  pub(crate) fn reset(&mut self, gpu: &Gpu, model: &MultiTalkerModel, scratch: &ChunkScratch) {
    // Only `time_cache[parity]` is read before being overwritten on chunk 0: `rel_attn_stream`
    // masks out invalid KV rows via `filled == 0`, and `shift_kv_cache` shifts them out.
    if self.time_dirty {
      for pair in &self.time_cache {
        gpu.write(&pair[0], &scratch.tm_zeros);
      }
      self.time_dirty = false;
    }
    self.parity = 0;
    self.filled = 0;
    self.dec.reset(&model.decoder);
    self.fed_frames.clear();
  }
}

impl MultiTalkerModel {
  pub(crate) fn load(gpu: &Gpu, g: &Gguf, model_file_bytes: usize) -> Result<Self> {
    let cfg = MultiTalkerConfig::load(g)?;
    let vocab = g.array::<&str>("tokenizer.ggml.tokens")?;
    let types = g.array::<i32>("tokenizer.ggml.token_type")?;
    let unk = g.get::<u32>("tokenizer.ggml.unknown_token_id")? as usize;
    let special = (0..vocab.len())
      .map(|i| matches!(types[i], 2 | 3) || i == unk || vocab[i] == "<unk>")
      .collect();
    let scores = g.optional_array::<f32>("tokenizer.ggml.scores")?;
    let tok = Tokenizer::new(&vocab).spelling(&types, scores);
    let (decoder, subsampling, spk_kernel, bg_spk_kernel, blocks, joint_enc) =
      std::thread::scope(|s| {
        let decoder = s.spawn(|| RnntDecoder::load(g, &cfg));
        let subsampling = CausalSubsampling::load(gpu, g, &cfg)?;
        let spk_kernel = SpkKernel::load(gpu, g, "enc.spk_kernel.0", cfg.d)?;
        let bg_spk_kernel = SpkKernel::load(gpu, g, "enc.bg_spk_kernel.0", cfg.d)?;
        let blocks =
          crate::transformer::parallel(cfg.layers, |i| StreamBlock::load(gpu, g, &cfg, i))?;
        let joint_enc =
          conformer::linear(gpu, g, &["joint.enc".into()], &[cfg.d, cfg.joint_hidden], true)?;
        let decoder = decoder.join().unwrap()?;
        Ok::<_, Error>((decoder, subsampling, spk_kernel, bg_spk_kernel, blocks, joint_enc))
      })?;
    gpu.prepare_gemms();
    Ok(Self {
      cfg,
      frontend: Frontend::new(),
      decoder,
      tok,
      special,
      subsampling,
      spk_kernel,
      bg_spk_kernel,
      blocks,
      joint_enc,
      model_file_bytes,
    })
  }

  pub(crate) fn scratch(&self, gpu: &Gpu) -> ChunkScratch {
    let c = &self.cfg;
    let max_mel = c.max_feed_mel();
    let t1 = causal_conv_len(max_mel);
    let f1 = causal_conv_len(MELS);
    let t2 = causal_conv_len(t1);
    let f2 = causal_conv_len(f1);
    let t3 = causal_conv_len(t2);
    let f3 = causal_conv_len(f2);
    let max_q = c.chunk_enc().max(t3);
    let max_batch = MAX_BATCH;
    let max_m = max_batch * max_q;
    let max_pos = c.att_left + 2 * max_q - 1;
    let pos_len_full = c.att_left + 2 * c.chunk_enc() - 1;
    let width = self.joint_enc.width();
    let mut bytes = 0usize;
    let mut alloc = |n: usize| {
      bytes += n * size_of::<f32>();
      gpu.buffer(n)
    };
    let mel = alloc(max_mel * MELS);
    let sub_a = alloc(t1 * f1 * c.sub_ch);
    let sub_b = alloc((t2 * f2 * c.sub_ch).max(t3 * f3 * c.sub_ch));
    let pre_out = alloc(t3 * c.d);
    let x = alloc(max_m * c.d);
    let y = alloc(max_m * c.d);
    let h = alloc(max_m * c.d_ff);
    let qk = alloc(max_m * 4 * c.d);
    let qk_s = std::array::from_fn(|_| alloc(max_q * 4 * c.d));
    let y_s = std::array::from_fn(|_| alloc(max_q * c.d));
    let yr = alloc(max_pos * c.d);
    let pos = alloc(max_pos * c.d);
    let spk_mask = alloc(max_m);
    let bg_mask = alloc(max_m);
    let out = alloc(max_m * width);
    let read = gpu.readback(max_m * width);
    bytes += max_m * width * size_of::<f32>();
    bytes += c.layers * pos_len_full * c.d * size_of::<f32>();
    let pos_data_full = rel_positions(c.d, (c.att_left + c.chunk_enc() - 1) as i64, pos_len_full);
    let tm_zeros = vec![0.0f32; (c.kernel - 1) * c.d];
    ChunkScratch {
      mel,
      sub_a,
      sub_b,
      pre_out,
      x,
      y,
      h,
      qk,
      qk_s,
      y_s,
      yr,
      pos,
      pos_data_full,
      pos_proj: std::sync::OnceLock::new(),
      spk_mask,
      bg_mask,
      tm_zeros,
      batch_groups: std::sync::Mutex::new(Groups::new()),
      out,
      read,
      bytes,
    }
  }

  fn ensure_pos_proj<'a>(&self, gpu: &Gpu, scratch: &'a ChunkScratch) -> Result<&'a [Buffer]> {
    if let Some(bufs) = scratch.pos_proj.get() {
      return Ok(bufs);
    }
    let c = &self.cfg;
    let pos_len = c.att_left + 2 * c.chunk_enc() - 1;
    let bufs: Vec<Buffer> = (0..c.layers).map(|_| gpu.buffer(pos_len * c.d)).collect();
    gpu.write(&scratch.pos, &scratch.pos_data_full);
    let mut groups = Groups::new();
    let _ = gpu.run(&mut groups, &bufs[c.layers - 1], &scratch.read, 1, |p| {
      for (i, blk) in self.blocks.iter().enumerate() {
        p.gemm(&scratch.pos, &blk.pos, &bufs[i], pos_len, Epilogue::Bias);
      }
    })?;
    let _ = scratch.pos_proj.set(bufs);
    Ok(scratch.pos_proj.get().expect("just initialized"))
  }

  pub(crate) fn footprint(&self, scratch: &ChunkScratch) -> StateFootprint {
    let c = &self.cfg;
    let f32b = size_of::<f32>();
    let kv = 2 * 2 * c.layers * c.att_left * c.d * f32b;
    let time = 2 * c.layers * (c.kernel - 1) * c.d * f32b;
    let ch_equiv = c.layers * (c.att_left + c.kernel - 1) * c.d * f32b;
    let dec = (2 * c.pred_layers * c.pred_hidden + c.joint_hidden) * f32b;
    StateFootprint {
      model_file_bytes: self.model_file_bytes,
      scratch_gpu_bytes: scratch.bytes,
      per_speaker_kv_gpu_bytes: kv,
      per_speaker_time_gpu_bytes: time,
      per_speaker_channel_equiv_gpu_bytes: ch_equiv,
      per_speaker_dec_cpu_bytes: dec,
    }
  }

  fn record_chunk_single(
    &self,
    gpu: &Gpu,
    scratch: &ChunkScratch,
    state: &mut SpeakerGpuState,
    mel_slice: &[f32],
    [drop_extra, t_q]: [usize; 2],
    [spk_mask, bg_mask]: [&[f32]; 2],
  ) -> Result<(crate::gpu::Recorded, usize)> {
    let c = &self.cfg;
    let mel_frames = mel_slice.len() / MELS;
    let pos_len = c.att_left + 2 * t_q - 1;
    let cached_pos = if t_q == c.chunk_enc() {
      Some(self.ensure_pos_proj(gpu, scratch)?)
    } else {
      let off = (c.chunk_enc() - t_q) * c.d;
      gpu.write(&scratch.pos, &scratch.pos_data_full[off..off + pos_len * c.d]);
      None
    };
    gpu.write(&scratch.mel, mel_slice);
    gpu.write(&scratch.spk_mask, spk_mask);
    gpu.write(&scratch.bg_mask, bg_mask);

    let cur = state.parity;
    let nxt = cur ^ 1;
    let valid_cache = state.filled;
    let width = self.joint_enc.width();
    let rec = gpu.record(&mut state.groups, &scratch.out, &scratch.read, t_q * width, |p| {
      self.subsampling.record(p, scratch, mel_frames);
      p.copy_rows(&scratch.pre_out, &scratch.x, &[(drop_extra, 0, t_q)], c.d);
      self.spk_kernel.record(p, &scratch.x, &scratch.spk_mask, scratch, t_q, c.d);
      self.bg_spk_kernel.record(p, &scratch.x, &scratch.bg_mask, scratch, t_q, c.d);

      let (mut x, mut y) = (&scratch.x, &scratch.y);
      for (i, blk) in self.blocks.iter().enumerate() {
        blk.record(
          p,
          c,
          BlockIo {
            s: scratch,
            x,
            y,
            pos_proj: cached_pos.map(|bufs| &bufs[i]),
            pos_len,
            k_cur: &state.k_cache[i][cur],
            v_cur: &state.v_cache[i][cur],
            k_nxt: &state.k_cache[i][nxt],
            v_nxt: &state.v_cache[i][nxt],
            t_cur: &state.time_cache[i][cur],
            t_nxt: &state.time_cache[i][nxt],
            t_q,
            valid_cache,
          },
        );
        std::mem::swap(&mut x, &mut y);
      }
      p.gemm(x, &self.joint_enc, &scratch.out, t_q, Epilogue::Bias);
    });
    state.parity = nxt;
    state.time_dirty = true;
    state.filled = (state.filled + t_q).min(c.att_left);
    Ok((rec, width))
  }

  fn record_chunk_batch(
    &self,
    gpu: &Gpu,
    scratch: &ChunkScratch,
    states: &mut [SpeakerGpuState],
    batch: ChunkBatch<'_>,
    spk_masks: &[f32],
    bg_masks: &[f32],
  ) -> Result<(crate::gpu::Recorded, usize)> {
    let ChunkBatch { mel_slice, drop_extra, t_q, speakers } = batch;
    let b_len = speakers.len();
    debug_assert!((1..=MAX_BATCH).contains(&b_len));
    if b_len == 1 {
      return self.record_chunk_single(
        gpu,
        scratch,
        &mut states[speakers[0]],
        mel_slice,
        [drop_extra, t_q],
        [spk_masks, bg_masks],
      );
    }
    let c = &self.cfg;
    let mel_frames = mel_slice.len() / MELS;
    let pos_len = c.att_left + 2 * t_q - 1;
    let cached_pos = if t_q == c.chunk_enc() {
      Some(self.ensure_pos_proj(gpu, scratch)?)
    } else {
      let off = (c.chunk_enc() - t_q) * c.d;
      gpu.write(&scratch.pos, &scratch.pos_data_full[off..off + pos_len * c.d]);
      None
    };
    let m = b_len * t_q;
    gpu.write(&scratch.mel, mel_slice);
    gpu.write(&scratch.spk_mask, spk_masks);
    gpu.write(&scratch.bg_mask, bg_masks);

    let mut copies = [(0usize, 0usize, 0usize); MAX_BATCH];
    for (b, dst) in copies[..b_len].iter_mut().enumerate() {
      *dst = (drop_extra, b * t_q, t_q);
    }
    let width = self.joint_enc.width();
    let rec = {
      let mut groups =
        scratch.batch_groups.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
      gpu.record(&mut groups, &scratch.out, &scratch.read, m * width, |p| {
        self.subsampling.record(p, scratch, mel_frames);
        p.copy_rows(&scratch.pre_out, &scratch.x, &copies[..b_len], c.d);
        self.spk_kernel.record(p, &scratch.x, &scratch.spk_mask, scratch, m, c.d);
        self.bg_spk_kernel.record(p, &scratch.x, &scratch.bg_mask, scratch, m, c.d);

        let (mut x, mut y) = (&scratch.x, &scratch.y);
        let mut views = Vec::with_capacity(b_len);
        for (i, blk) in self.blocks.iter().enumerate() {
          views.clear();
          for &si in speakers {
            let st = &states[si];
            let cur = st.parity;
            let nxt = cur ^ 1;
            views.push(SpeakerView {
              k_cur: &st.k_cache[i][cur],
              v_cur: &st.v_cache[i][cur],
              k_nxt: &st.k_cache[i][nxt],
              v_nxt: &st.v_cache[i][nxt],
              t_cur: &st.time_cache[i][cur],
              t_nxt: &st.time_cache[i][nxt],
              valid_cache: st.filled,
            });
          }
          blk.record_batch(
            p,
            c,
            BatchBlockIo {
              s: scratch,
              x,
              y,
              pos_proj: cached_pos.map(|bufs| &bufs[i]),
              pos_len,
              states: &views,
              t_q,
            },
          );
          std::mem::swap(&mut x, &mut y);
        }
        p.gemm(x, &self.joint_enc, &scratch.out, m, Epilogue::Bias);
      })
    };
    for &si in speakers {
      let st = &mut states[si];
      st.parity ^= 1;
      st.time_dirty = true;
      st.filled = (st.filled + t_q).min(c.att_left);
    }
    Ok((rec, width))
  }

  /// Runs one streaming chunk through the immutable weights, updating `state`'s GPU caches and
  /// returning `(joint_enc_rows, width)`.
  pub(crate) fn run_chunk_gpu(
    &self,
    gpu: &Gpu,
    scratch: &ChunkScratch,
    state: &mut SpeakerGpuState,
    mel_slice: &[f32],
    drop_extra: usize,
    masks: [&[f32]; 2],
  ) -> Result<(Vec<f32>, usize)> {
    let mel_frames = mel_slice.len() / MELS;
    let pre_frames = causal_pre_encode_frames(mel_frames);
    if pre_frames <= drop_extra {
      return Ok((Vec::new(), self.joint_enc.width()));
    }
    let t_q = pre_frames - drop_extra;
    if masks[0].len() != t_q || masks[1].len() != t_q {
      bail!("mask len mismatch: spk={}, bg={}, t_q={t_q}", masks[0].len(), masks[1].len());
    }
    let (rec, width) =
      self.record_chunk_single(gpu, scratch, state, mel_slice, [drop_extra, t_q], masks)?;
    let out = gpu.finish(rec, || ())?;
    Ok((out, width))
  }

  /// Decodes a speaker's accumulated `(token_id, frame)` pairs into a `Transcript`.
  pub(crate) fn tokens_to_transcript(&self, raw: &[(u32, u32)]) -> Transcript {
    let (ids, frames): (Vec<usize>, Vec<u32>) = raw
      .iter()
      .copied()
      .filter(|&(id, _)| !self.special[id as usize])
      .map(|(id, frame)| (id as usize, frame))
      .unzip();
    let tokens: Vec<Token> = ids
      .iter()
      .zip(frames)
      .zip(self.tok.pieces(&ids))
      .map(|((&id, frame), piece)| Token { id: id as u32, piece, start_ms: frame * FRAME_MS })
      .collect();
    let text = tokens.iter().map(|t| t.piece.as_str()).collect::<String>().replace('▁', " ");
    let text = text.split(' ').filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ");
    Transcript { text, tokens, language: None, ..Default::default() }
  }

  /// Runs single-speaker mode (`m_spk = 1`, `m_bg = 0`) over `pcm` using 1 reusable slot,
  /// overlapping CPU RNN-T decoding of chunk `k-1` with GPU execution of chunk `k`.
  pub(crate) fn transcribe_single(
    &self,
    gpu: &Gpu,
    scratch: &ChunkScratch,
    slot: &mut SpeakerGpuState,
    pcm: &[f32],
  ) -> Result<Transcript> {
    let n_frames = pcm.len() / HOP + 1;
    let mel = self.frontend.log_mel(pcm, 0..n_frames);
    if mel.is_empty() {
      return Ok(Transcript::default());
    }
    let grid = chunk_grid(&self.cfg, n_frames);
    slot.reset(gpu, self, scratch);
    let max_q = self.cfg.chunk_enc();
    let mut spk = vec![1.0f32; max_q];
    let mut bg = vec![0.0f32; max_q];
    let mut abs_frames = Vec::with_capacity(max_q);
    let mut pending: Option<(Vec<f32>, usize, usize, usize)> = None;
    for w in grid {
      let chunk_mel = &mel[w.c0_feed * MELS..w.c1 * MELS];
      spk.resize(w.n_new_enc, 1.0);
      bg.resize(w.n_new_enc, 0.0);
      let (rec, width) = self.record_chunk_single(
        gpu,
        scratch,
        slot,
        chunk_mel,
        [w.drop_extra, w.n_new_enc],
        [&spk, &bg],
      )?;
      let prev = pending.take();
      let enc = gpu.finish(rec, || {
        if let Some((enc, pw, t_enc0, t_q)) = prev {
          fill_abs_frames(&mut abs_frames, t_enc0, t_q);
          self.decoder.step_chunk(&mut slot.dec, &enc, pw, &abs_frames);
          slot.fed_frames.extend_from_slice(&abs_frames);
        }
      })?;
      pending = Some((enc, width, w.t_enc0, w.n_new_enc));
    }
    if let Some((enc, pw, t_enc0, t_q)) = pending.take() {
      fill_abs_frames(&mut abs_frames, t_enc0, t_q);
      self.decoder.step_chunk(&mut slot.dec, &enc, pw, &abs_frames);
      slot.fed_frames.extend_from_slice(&abs_frames);
    }
    Ok(self.tokens_to_transcript(&slot.dec.tokens))
  }

  fn prepare_run(
    &self,
    diar: Diarization<'_>,
    pcm: &[f32],
    opts: MaskOptions,
  ) -> Result<Option<PreparedRun>> {
    opts.validate()?;
    let active = active_speakers(diar.probs_80ms, diar.t_diar, diar.n_spk, opts.activity_threshold);
    if active.is_empty() {
      return Ok(None);
    }
    let n_frames = pcm.len() / HOP + 1;
    let mel = self.frontend.log_mel(pcm, 0..n_frames);
    let grid = chunk_grid(&self.cfg, n_frames);
    Ok(Some(PreparedRun { active, mel, grid }))
  }

  fn finish_speaker_transcript(
    &self,
    raw: &[(u32, u32)],
    mask: &SpeakerMask,
    opts: MaskOptions,
  ) -> Result<Transcript> {
    match opts.inactive_token_margin_ms {
      None => Ok(self.tokens_to_transcript(raw)),
      Some(margin_ms) => {
        let non_special: Vec<(u32, u32)> =
          raw.iter().copied().filter(|&(id, _)| !self.special[id as usize]).collect();
        let ids: Vec<usize> = non_special.iter().map(|&(id, _)| id as usize).collect();
        let pieces = self.tok.pieces(&ids);
        let filtered = filter_inactive_words(
          &non_special,
          &pieces,
          &mask.spk_raw,
          opts.activity_threshold,
          margin_ms,
        )?;
        Ok(self.tokens_to_transcript(&filtered))
      }
    }
  }

  /// Runs multitalker kernel mode over `pcm` and 80 ms diarization probabilities `[t_diar][n_spk]`,
  /// sequentially reusing a single `SpeakerGpuState` slot across all active speakers, overlapping
  /// CPU RNN-T decoding with GPU execution.
  pub(crate) fn transcribe_multitalker_sequential(
    &self,
    gpu: &Gpu,
    scratch: &ChunkScratch,
    probs_80ms: &[f32],
    t_diar: usize,
    n_spk: usize,
    pcm: &[f32],
  ) -> Result<Vec<(usize, Transcript)>> {
    self.transcribe_multitalker_sequential_with_options(
      gpu,
      scratch,
      Diarization { probs_80ms, t_diar, n_spk },
      pcm,
      MaskOptions::default(),
    )
  }

  /// Runs sequential multitalker kernel mode with explicit [`MaskOptions`].
  pub(crate) fn transcribe_multitalker_sequential_with_options(
    &self,
    gpu: &Gpu,
    scratch: &ChunkScratch,
    diar: Diarization<'_>,
    pcm: &[f32],
    opts: MaskOptions,
  ) -> Result<Vec<(usize, Transcript)>> {
    let Some(PreparedRun { active, mel, grid }) = self.prepare_run(diar, pcm, opts)? else {
      return Ok(Vec::new());
    };
    let mut slot = SpeakerGpuState::new(gpu, self);
    let mut results = Vec::with_capacity(active.len());
    let mut spk_buf = Vec::with_capacity(self.cfg.chunk_enc());
    let mut bg_buf = Vec::with_capacity(self.cfg.chunk_enc());
    let mut abs_frames = Vec::with_capacity(self.cfg.chunk_enc());
    for &s in &active {
      let mask = SpeakerMask::from_diar(diar, &active, s, opts.activity_threshold)?;
      slot.reset(gpu, self, scratch);
      let mut pending: Option<(Vec<f32>, usize, usize, usize)> = None;
      for w in &grid {
        if !mask.chunk_is_active(w.chunk_idx, self.cfg.chunk_enc(), CACHE_GATING_CHUNKS) {
          continue;
        }
        let chunk_mel = &mel[w.c0_feed * MELS..w.c1 * MELS];
        spk_buf.clear();
        bg_buf.clear();
        mask.push_chunk(&mut spk_buf, &mut bg_buf, w.t_enc0, w.n_new_enc);
        let (rec, width) = self.record_chunk_single(
          gpu,
          scratch,
          &mut slot,
          chunk_mel,
          [w.drop_extra, w.n_new_enc],
          [&spk_buf, &bg_buf],
        )?;
        let prev = pending.take();
        let enc = gpu.finish(rec, || {
          if let Some((enc, pw, t_enc0, t_q)) = prev {
            fill_abs_frames(&mut abs_frames, t_enc0, t_q);
            self.decoder.step_chunk(&mut slot.dec, &enc, pw, &abs_frames);
            slot.fed_frames.extend_from_slice(&abs_frames);
          }
        })?;
        pending = Some((enc, width, w.t_enc0, w.n_new_enc));
      }
      if let Some((enc, pw, t_enc0, t_q)) = pending.take() {
        fill_abs_frames(&mut abs_frames, t_enc0, t_q);
        self.decoder.step_chunk(&mut slot.dec, &enc, pw, &abs_frames);
        slot.fed_frames.extend_from_slice(&abs_frames);
      }
      results.push((s, self.finish_speaker_transcript(&slot.dec.tokens, &mask, opts)?));
    }
    Ok(results)
  }

  /// Runs multitalker kernel mode concurrently with one live `SpeakerGpuState` slot per active
  /// speaker, sharing immutable weights, one chunk scratch arena, one subsampling pass per chunk,
  /// and batched encoder GEMMs across up to `MAX_BATCH` active speakers per chunk in lockstep.
  pub(crate) fn transcribe_multitalker_concurrent(
    &self,
    gpu: &Gpu,
    scratch: &ChunkScratch,
    probs_80ms: &[f32],
    t_diar: usize,
    n_spk: usize,
    pcm: &[f32],
  ) -> Result<Vec<(usize, Transcript)>> {
    self.transcribe_multitalker_concurrent_with_options(
      gpu,
      scratch,
      Diarization { probs_80ms, t_diar, n_spk },
      pcm,
      MaskOptions::default(),
    )
  }

  /// Runs concurrent multitalker kernel mode with explicit [`MaskOptions`].
  pub(crate) fn transcribe_multitalker_concurrent_with_options(
    &self,
    gpu: &Gpu,
    scratch: &ChunkScratch,
    diar: Diarization<'_>,
    pcm: &[f32],
    opts: MaskOptions,
  ) -> Result<Vec<(usize, Transcript)>> {
    let Some(PreparedRun { active, mel, grid }) = self.prepare_run(diar, pcm, opts)? else {
      return Ok(Vec::new());
    };
    let mut states: Vec<SpeakerGpuState> =
      active.iter().map(|_| SpeakerGpuState::new(gpu, self)).collect();
    let masks: Vec<SpeakerMask> = active
      .iter()
      .map(|&s| SpeakerMask::from_diar(diar, &active, s, opts.activity_threshold))
      .collect::<Result<_>>()?;
    let chunk_enc = self.cfg.chunk_enc();
    let mut spk_buf = Vec::with_capacity(MAX_BATCH * chunk_enc);
    let mut bg_buf = Vec::with_capacity(MAX_BATCH * chunk_enc);
    let mut abs_frames = Vec::with_capacity(chunk_enc);
    let mut active_in_chunk = Vec::with_capacity(active.len());
    let mut pending: Option<(Vec<f32>, usize, ChunkMeta)> = None;
    for w in &grid {
      active_in_chunk.clear();
      for (i, mask) in masks.iter().enumerate() {
        if mask.chunk_is_active(w.chunk_idx, chunk_enc, CACHE_GATING_CHUNKS) {
          active_in_chunk.push(i);
        }
      }
      if active_in_chunk.is_empty() {
        continue;
      }
      let chunk_mel = &mel[w.c0_feed * MELS..w.c1 * MELS];
      for grp in active_in_chunk.chunks(MAX_BATCH) {
        spk_buf.clear();
        bg_buf.clear();
        let mut speakers = [0usize; MAX_BATCH];
        for (b, &si) in grp.iter().enumerate() {
          speakers[b] = si;
          masks[si].push_chunk(&mut spk_buf, &mut bg_buf, w.t_enc0, w.n_new_enc);
        }
        let (rec, width) = self.record_chunk_batch(
          gpu,
          scratch,
          &mut states,
          ChunkBatch {
            mel_slice: chunk_mel,
            drop_extra: w.drop_extra,
            t_q: w.n_new_enc,
            speakers: grp,
          },
          &spk_buf,
          &bg_buf,
        )?;
        let prev = pending.take();
        let enc = gpu.finish(rec, || {
          if let Some((enc, pw, meta)) = prev {
            self.decode_batch(&mut states, &enc, pw, meta, &mut abs_frames);
          }
        })?;
        pending = Some((
          enc,
          width,
          ChunkMeta { speakers, len: grp.len(), t_enc0: w.t_enc0, t_q: w.n_new_enc },
        ));
      }
    }
    if let Some((enc, pw, meta)) = pending.take() {
      self.decode_batch(&mut states, &enc, pw, meta, &mut abs_frames);
    }
    active
      .into_iter()
      .zip(states)
      .zip(masks)
      .map(|((s, st), mask)| Ok((s, self.finish_speaker_transcript(&st.dec.tokens, &mask, opts)?)))
      .collect()
  }

  fn decode_batch(
    &self,
    states: &mut [SpeakerGpuState],
    enc: &[f32],
    width: usize,
    meta: ChunkMeta,
    abs_frames: &mut Vec<u32>,
  ) {
    fill_abs_frames(abs_frames, meta.t_enc0, meta.t_q);
    for (b, &si) in meta.speakers[..meta.len].iter().enumerate() {
      let slice = &enc[b * meta.t_q * width..(b + 1) * meta.t_q * width];
      let st = &mut states[si];
      self.decoder.step_chunk(&mut st.dec, slice, width, abs_frames);
      st.fed_frames.extend_from_slice(abs_frames);
    }
  }
}

fn active_speakers(probs_80ms: &[f32], t_diar: usize, n_spk: usize, threshold: f32) -> Vec<usize> {
  (0..n_spk).filter(|&s| (0..t_diar).any(|t| probs_80ms[t * n_spk + s] > threshold)).collect()
}

fn push_chunk_masks(
  spk_out: &mut Vec<f32>,
  bg_out: &mut Vec<f32>,
  spk_all: &[f32],
  bg_all: &[f32],
  t_enc0: usize,
  n_new_enc: usize,
) {
  for f in 0..n_new_enc {
    if t_enc0 + f < spk_all.len() {
      spk_out.push(spk_all[t_enc0 + f]);
      bg_out.push(bg_all[t_enc0 + f]);
    } else {
      spk_out.push(1.0);
      bg_out.push(0.0);
    }
  }
}

fn fill_abs_frames(out: &mut Vec<u32>, t_enc0: usize, n_new_enc: usize) {
  out.clear();
  out.extend((0..n_new_enc).map(|f| (t_enc0 + f) as u32));
}

#[cfg(test)]
mod tests {
  use super::*;
  enum MetaVal {
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(&'static str),
    ArrI32(&'static [i32]),
    ArrStr(&'static [&'static str]),
  }

  fn write_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
  }

  fn build_gguf(meta: &[(&'static str, MetaVal)]) -> Gguf {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&(meta.len() as u64).to_le_bytes());
    for (k, v) in meta {
      write_str(&mut out, k);
      match v {
        MetaVal::U32(x) => {
          out.extend_from_slice(&4u32.to_le_bytes());
          out.extend_from_slice(&x.to_le_bytes());
        }
        MetaVal::I32(x) => {
          out.extend_from_slice(&5u32.to_le_bytes());
          out.extend_from_slice(&x.to_le_bytes());
        }
        MetaVal::F32(x) => {
          out.extend_from_slice(&6u32.to_le_bytes());
          out.extend_from_slice(&x.to_le_bytes());
        }
        MetaVal::Bool(x) => {
          out.extend_from_slice(&7u32.to_le_bytes());
          out.push(*x as u8);
        }
        MetaVal::Str(x) => {
          out.extend_from_slice(&8u32.to_le_bytes());
          write_str(&mut out, x);
        }
        MetaVal::ArrI32(xs) => {
          out.extend_from_slice(&9u32.to_le_bytes());
          out.extend_from_slice(&5u32.to_le_bytes());
          out.extend_from_slice(&(xs.len() as u64).to_le_bytes());
          for x in *xs {
            out.extend_from_slice(&x.to_le_bytes());
          }
        }
        MetaVal::ArrStr(xs) => {
          out.extend_from_slice(&9u32.to_le_bytes());
          out.extend_from_slice(&8u32.to_le_bytes());
          out.extend_from_slice(&(xs.len() as u64).to_le_bytes());
          for x in *xs {
            write_str(&mut out, x);
          }
        }
      }
    }
    while !out.len().is_multiple_of(32) {
      out.push(0);
    }
    let dir = std::env::temp_dir();
    let pid = std::process::id();
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let id = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!("wavo-mt-test-{pid}-{id}.gguf"));
    std::fs::write(&path, &out).expect("write test gguf");
    let g = Gguf::open(&path).expect("open test gguf");
    let _ = std::fs::remove_file(&path);
    g
  }

  fn valid_meta() -> Vec<(&'static str, MetaVal)> {
    vec![
      ("general.architecture", MetaVal::Str("parakeet")),
      ("stt.parakeet.head_kind", MetaVal::Str("rnnt")),
      ("stt.parakeet.encoder.att_context_style", MetaVal::Str("chunked_limited")),
      ("stt.parakeet.encoder.conv_norm_type", MetaVal::Str("layer_norm")),
      ("stt.parakeet.spk_kernel_type", MetaVal::Str("ff")),
      ("stt.parakeet.joint.activation", MetaVal::Str("relu")),
      ("stt.frontend.type", MetaVal::Str("mel")),
      ("stt.frontend.window", MetaVal::Str("hann")),
      ("stt.frontend.normalize", MetaVal::Str("none")),
      ("tokenizer.ggml.model", MetaVal::Str("bpe")),
      ("stt.frontend.sample_rate", MetaVal::U32(16000)),
      ("stt.frontend.num_mels", MetaVal::U32(128)),
      ("stt.frontend.n_fft", MetaVal::U32(512)),
      ("stt.frontend.win_length", MetaVal::U32(400)),
      ("stt.frontend.hop_length", MetaVal::U32(160)),
      ("stt.parakeet.encoder.subsampling_factor", MetaVal::U32(8)),
      ("stt.parakeet.joint.num_extra_outputs", MetaVal::U32(0)),
      ("stt.frontend.pre_emphasis", MetaVal::F32(0.97)),
      ("stt.frontend.f_min", MetaVal::F32(0.0)),
      ("stt.frontend.f_max", MetaVal::F32(8000.0)),
      ("stt.parakeet.encoder.use_bias", MetaVal::Bool(false)),
      ("stt.parakeet.encoder.xscaling", MetaVal::Bool(false)),
      ("stt.parakeet.encoder.causal_downsampling", MetaVal::Bool(true)),
      ("stt.parakeet.add_bg_spk_kernel", MetaVal::Bool(true)),
      ("stt.parakeet.spk_kernel_layers", MetaVal::ArrI32(&[0])),
      ("stt.parakeet.encoder.n_layers", MetaVal::U32(24)),
      ("stt.parakeet.encoder.d_model", MetaVal::U32(1024)),
      ("stt.parakeet.encoder.n_heads", MetaVal::U32(8)),
      ("stt.parakeet.encoder.d_ff", MetaVal::U32(4096)),
      ("stt.parakeet.encoder.conv_kernel", MetaVal::U32(9)),
      ("stt.parakeet.encoder.subsampling_channels", MetaVal::U32(256)),
      ("stt.parakeet.encoder.att_context_left", MetaVal::I32(70)),
      ("stt.parakeet.encoder.att_context_right", MetaVal::I32(13)),
      (
        "stt.parakeet.encoder.att_context_size_choices",
        MetaVal::ArrI32(&[70, 13, 70, 6, 70, 1, 70, 0]),
      ),
      ("stt.parakeet.encoder.conv_context_left", MetaVal::I32(8)),
      ("stt.parakeet.encoder.conv_context_right", MetaVal::I32(0)),
      ("stt.parakeet.encoder.pre_encode_cache_size", MetaVal::U32(9)),
      ("stt.parakeet.encoder.drop_extra_pre_encoded", MetaVal::U32(2)),
      ("stt.parakeet.predictor.hidden", MetaVal::U32(640)),
      ("stt.parakeet.predictor.n_layers", MetaVal::U32(2)),
      ("stt.parakeet.predictor.vocab", MetaVal::U32(3)),
      ("stt.parakeet.joint.hidden", MetaVal::U32(640)),
      ("stt.parakeet.rnnt.max_symbols", MetaVal::U32(10)),
      ("stt.parakeet.num_speakers", MetaVal::U32(4)),
      ("tokenizer.ggml.tokens", MetaVal::ArrStr(&["<unk>", "a", "<blk>"])),
      ("tokenizer.ggml.token_type", MetaVal::ArrI32(&[2, 1, 2])),
      ("tokenizer.ggml.blank_token_id", MetaVal::U32(2)),
    ]
  }

  #[test]
  fn diarization_frame_alignment_and_chunk_grid() {
    assert_eq!(causal_pre_encode_frames(128), 17);
    assert_eq!(causal_pre_encode_frames(105), 14);
    assert_eq!(causal_pre_encode_frames(121), 16);

    let g = build_gguf(&valid_meta());
    let cfg = MultiTalkerConfig::load(&g).unwrap();
    let grid = chunk_grid(&cfg, 330);
    assert_eq!(grid[0].c0_feed, 0);
    assert_eq!(grid[0].c1, 105);
    assert_eq!((grid[0].t_enc0, grid[0].n_new_enc, grid[0].drop_extra), (0, 14, 0));
    assert_eq!(grid[1].c0_feed, 96);
    assert_eq!(grid[1].c1, 217);
    assert_eq!((grid[1].t_enc0, grid[1].n_new_enc, grid[1].drop_extra), (14, 14, 2));
    assert_eq!(grid[2].c0_feed, 208);
    assert_eq!(grid[2].c1, 329);
    assert_eq!((grid[2].t_enc0, grid[2].n_new_enc, grid[2].drop_extra), (28, 14, 2));

    // Pool 10 ms frames into 80 ms frames: 18 frames -> 3 blocks (8, 8, 2).
    let mut probs_10 = vec![0.0f32; 18 * 2];
    for f in 0..8 {
      probs_10[f * 2] = 0.75;
      probs_10[f * 2 + 1] = 0.25;
    }
    for f in 8..16 {
      probs_10[f * 2] = (f - 8) as f32 * 0.1;
    }
    probs_10[16 * 2 + 1] = 0.6;
    probs_10[17 * 2 + 1] = 1.0;
    let (p80, t80) = align_sortformer_10ms_to_80ms(&probs_10, 2).unwrap();
    assert_eq!(t80, 3);
    assert!((p80[0] - 0.75).abs() < 1e-6);
    assert!((p80[1] - 0.25).abs() < 1e-6);
    assert!((p80[2] - 0.35).abs() < 1e-6);
    assert!((p80[5] - 0.8).abs() < 1e-6);
  }

  #[test]
  fn speaker_supervision_uses_active_union_not_slot_position() {
    // Active slots are [0, 2] (slot 1 is silent). Speaker 0's bg must track slot 2, not slot 1.
    let probs = [
      0.9, 0.0, 0.8, 0.0, // frame 0: overlap of 0 and 2
      0.2, 0.9, 0.1, 0.0, // frame 1: inactive slot 1 ignored
    ];
    let (spk0, bg0) = build_speaker_supervision(&probs, 2, 4, &[0, 2], 0, 0.5).unwrap();
    assert_eq!(spk0, [0.9, 0.2]);
    assert_eq!(bg0, [1.0, 0.0]);
    let (spk2, bg2) = build_speaker_supervision(&probs, 2, 4, &[0, 2], 2, 0.5).unwrap();
    assert_eq!(spk2, [0.8, 0.1]);
    assert_eq!(bg2, [1.0, 0.0]);
    assert!(chunk_is_active(&spk0, 0, 14, 2, 0.5));
    assert!(!chunk_is_active(&[0.1; 28], 1, 14, 2, 0.5));
  }

  #[test]
  fn speaker_kernel_math_applies_bg_on_updated_state() {
    let mut x = vec![1.0f32, -2.0, 0.5, 3.0];
    let d = 2;
    let spk_m = [0.8, 0.2];
    let bg_m = [0.0, 1.0];
    let w0s = [1.0, 0.0, 0.0, 1.0];
    let b0s = [0.5, 0.5];
    let w3s = [1.0, 0.5, -0.5, 1.0];
    let b3s = [0.1, -0.2];
    let w0b = [0.5, -0.5, 0.25, 0.75];
    let b0b = [0.1, 0.2];
    let w3b = [0.2, 0.3, -0.4, 0.1];
    let b3b = [0.0, 0.0];

    let mut want = x.clone();
    for ti in 0..2 {
      let (a, b) = (want[ti * 2], want[ti * 2 + 1]);
      let h0 = (a * spk_m[ti] + 0.5).max(0.0);
      let h1 = (b * spk_m[ti] + 0.5).max(0.0);
      let x0 = a + (h0 + 0.5 * h1 + 0.1);
      let x1 = b + (-0.5 * h0 + h1 - 0.2);
      let bh0 = (0.5 * x0 * bg_m[ti] - 0.5 * x1 * bg_m[ti] + 0.1).max(0.0);
      let bh1 = (0.25 * x0 * bg_m[ti] + 0.75 * x1 * bg_m[ti] + 0.2).max(0.0);
      want[ti * 2] = x0 + (0.2 * bh0 + 0.3 * bh1);
      want[ti * 2 + 1] = x1 + (-0.4 * bh0 + 0.1 * bh1);
    }

    apply_ff_kernel_cpu(&mut x, &spk_m, d, &w0s, &b0s, &w3s, &b3s).unwrap();
    apply_ff_kernel_cpu(&mut x, &bg_m, d, &w0b, &b0b, &w3b, &b3b).unwrap();
    for (g, w) in x.iter().zip(&want) {
      assert!((g - w).abs() < 1e-6, "got {g}, want {w}");
    }
  }

  #[test]
  fn rnnt_greedy_stays_on_frame_and_caps_symbols() {
    let mut script = vec![0usize; 3];
    script.push(2); // frame 0 emits 3 then blank
    script.extend([1usize; 4]); // frame 1 hits max_symbols=4 without blank
    script.push(2); // frame 2 blank
    let mut it = script.into_iter();
    let mut calls = Vec::new();
    let out = rnnt_greedy_scripted(3, 2, 4, |t, emitted| {
      calls.push((t, emitted));
      it.next().unwrap()
    });
    assert_eq!(out, [(0, 0), (0, 0), (0, 0), (1, 1), (1, 1), (1, 1), (1, 1)]);
    assert_eq!(
      calls,
      [
        (0, None),
        (0, Some(0)),
        (0, Some(0)),
        (0, Some(0)),
        (1, None),
        (1, Some(1)),
        (1, Some(1)),
        (1, Some(1)),
        (2, Some(1)),
      ]
    );
  }

  #[test]
  fn malformed_metadata_and_masks_error() {
    let mut bad = valid_meta();
    bad.retain(|&(k, _)| k != "stt.parakeet.spk_kernel_layers");
    assert!(MultiTalkerConfig::load(&build_gguf(&bad)).is_err());

    let mut bad = valid_meta();
    for (k, v) in &mut bad {
      if *k == "stt.parakeet.spk_kernel_layers" {
        *v = MetaVal::ArrI32(&[0, 1]);
      }
    }
    assert!(MultiTalkerConfig::load(&build_gguf(&bad)).is_err());

    let mut bad = valid_meta();
    for (k, v) in &mut bad {
      if *k == "stt.frontend.normalize" {
        *v = MetaVal::Str("per_feature");
      }
    }
    assert!(MultiTalkerConfig::load(&build_gguf(&bad)).is_err());

    assert!(align_sortformer_10ms_to_80ms(&[0.1, 0.2, 0.3], 2).is_err());
    assert!(align_sortformer_10ms_to_80ms(&[f32::NAN, 0.0], 2).is_err());
    assert!(build_speaker_supervision(&[0.1, 0.2], 2, 2, &[0], 0, 0.5).is_err());
    assert!(build_speaker_supervision(&[0.1, 1.2], 1, 2, &[0], 0, 0.5).is_err());
    assert!(build_speaker_supervision(&[0.1, 0.2], 1, 2, &[0], 2, 0.5).is_err());
    for bad_thr in [0.0, -0.1, 1.0, 1.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
      let bad_diar = Diarization { probs_80ms: &[0.4, 0.2], t_diar: 1, n_spk: 2 };
      assert!(build_speaker_supervision(bad_diar.probs_80ms, 1, 2, &[0], 0, bad_thr).is_err());
      assert!(SpeakerMask::from_diar(bad_diar, &[0], 0, bad_thr).is_err());
      assert!(filter_inactive_tokens(&[(1, 0)], &[0.4], bad_thr, 0).is_err());
      assert!(filter_inactive_words(&[(1, 0)], &["▁hi".into()], &[0.4], bad_thr, 0).is_err());
      let opts = MaskOptions { activity_threshold: bad_thr, inactive_token_margin_ms: None };
      assert!(opts.validate().is_err());
    }
    assert!(filter_inactive_words(&[(1, 0)], &[], &[0.4], OVERLAP_ACTIVITY_THRESHOLD, 0).is_err());
  }

  #[test]
  fn mask_options_threshold_030_vs_050() {
    assert_eq!(MaskOptions::default().activity_threshold, ACTIVITY_THRESHOLD);
    assert_eq!(MaskOptions::default().inactive_token_margin_ms, None);
    let overlap_opts = MaskOptions::overlap_retry(Some(160));
    assert_eq!(overlap_opts.activity_threshold, OVERLAP_ACTIVITY_THRESHOLD);
    assert_eq!(overlap_opts.inactive_token_margin_ms, Some(160));
    assert!(overlap_opts.validate().is_ok());

    // Frame 0: speaker 0 at 0.35 (soft overlap), speaker 1 at 0.25 (below 0.30).
    // Frame 1: speaker 0 at 0.20, speaker 1 at 0.60 (dominant).
    let probs = [0.35, 0.25, 0.20, 0.60];
    let diar = Diarization { probs_80ms: &probs, t_diar: 2, n_spk: 2 };

    let active_050 = active_speakers(&probs, 2, 2, ACTIVITY_THRESHOLD);
    assert_eq!(active_050, [1]);
    let m1_050 = SpeakerMask::from_diar(diar, &active_050, 1, ACTIVITY_THRESHOLD).unwrap();
    assert_eq!(m1_050.spk_raw, [0.25, 0.60]);
    assert_eq!(m1_050.bg_union, [0.0, 0.0]);
    assert!(!chunk_is_active(&[0.35, 0.20], 0, 2, CACHE_GATING_CHUNKS, ACTIVITY_THRESHOLD));

    let active_030 = active_speakers(&probs, 2, 2, OVERLAP_ACTIVITY_THRESHOLD);
    assert_eq!(active_030, [0, 1]);
    let m0_030 = SpeakerMask::from_diar(diar, &active_030, 0, OVERLAP_ACTIVITY_THRESHOLD).unwrap();
    let m1_030 = SpeakerMask::from_diar(diar, &active_030, 1, OVERLAP_ACTIVITY_THRESHOLD).unwrap();
    assert_eq!(m0_030.spk_raw, [0.35, 0.20]);
    assert_eq!(m0_030.bg_union, [0.0, 1.0]);
    assert_eq!(m1_030.bg_union, [1.0, 0.0]);
    assert!(m0_030.chunk_is_active(0, 2, CACHE_GATING_CHUNKS));

    let (mut spk_buf, mut bg_buf) = (Vec::new(), Vec::new());
    m0_030.push_chunk(&mut spk_buf, &mut bg_buf, 0, 2);
    assert_eq!(spk_buf, [0.35, 0.20]);
    assert_eq!(bg_buf, [0.0, 1.0]);

    // Exact threshold boundary stays excluded (strict `>`).
    let exact = [0.30, 0.25];
    let exact_diar = Diarization { probs_80ms: &exact, t_diar: 1, n_spk: 2 };
    assert!(active_speakers(&exact, 1, 2, OVERLAP_ACTIVITY_THRESHOLD).is_empty());
    let me = SpeakerMask::from_diar(exact_diar, &[0, 1], 1, OVERLAP_ACTIVITY_THRESHOLD).unwrap();
    assert_eq!(me.bg_union, [0.0]);
    assert!(!me.chunk_is_active(0, 1, CACHE_GATING_CHUNKS));
  }

  #[test]
  fn speaker_activity_scoring_ranks_owner_above_leaked_background() {
    let target_probs = [0.92, 0.88, 0.05, 0.02, 0.40, 0.80];
    let other_probs = [0.08, 0.12, 0.95, 0.98, 0.60, 0.20];

    let tok_owned = Token { id: 1, piece: "yes".into(), start_ms: 0 };
    let tok_leaked = Token { id: 2, piece: "wait".into(), start_ms: 160 };
    let tok_partial = Token { id: 3, piece: "ok".into(), start_ms: 360 };
    let tok_oob = Token { id: 4, piece: "tail".into(), start_ms: 800 };

    let tr = Transcript {
      text: "yes wait".into(),
      tokens: vec![tok_owned.clone(), tok_leaked.clone()],
      language: None,
      ..Default::default()
    };
    let scored_target = score_transcript(tr.clone(), &target_probs);
    let scored_other = score_transcript(tr, &other_probs);

    // Token 0 covers frame 0 only.
    assert!((scored_target.tokens[0].activity.unwrap().mean - 0.92).abs() < 1e-6);
    assert!((scored_target.tokens[0].activity.unwrap().max - 0.92).abs() < 1e-6);
    assert_eq!(scored_target.tokens[0].activity.unwrap().frames, 1);
    assert!((scored_other.tokens[0].activity.unwrap().mean - 0.08).abs() < 1e-6);

    // Token 1 (start_ms=160) covers frame 2 only: target is silent, other owns it.
    assert!((scored_target.tokens[1].activity.unwrap().mean - 0.05).abs() < 1e-6);
    assert!((scored_other.tokens[1].activity.unwrap().mean - 0.95).abs() < 1e-6);

    // Utterance span covers frames 0..3 ([0, 240)).
    let target_utt = scored_target.activity.unwrap();
    assert_eq!(target_utt.frames, 3);
    assert!((target_utt.mean - ((0.92 + 0.88 + 0.05) / 3.0)).abs() < 1e-6);
    assert!((target_utt.max - 0.92).abs() < 1e-6);

    // Half-frame offset token [360, 440) spans frames 4 and 5.
    let partial = score_tokens(&[tok_partial, tok_oob], &target_probs);
    let ps = partial[0].activity.unwrap();
    assert_eq!(ps.frames, 2);
    assert!((ps.mean - 0.60).abs() < 1e-6);
    assert!((ps.max - 0.80).abs() < 1e-6);
    assert_eq!(partial[1].activity, None);

    // Empty transcript / empty probabilities / inverted spans return None.
    assert_eq!(score_transcript(Transcript::default(), &target_probs).activity, None);
    assert_eq!(score_span_activity(&[], 0, 80), None);
    assert_eq!(score_span_activity(&target_probs, 160, 160), None);
    assert_eq!(score_span_activity(&target_probs, 240, 160), None);
  }

  #[test]
  fn filter_inactive_tokens_respects_threshold_and_boundary_margin() {
    // Active for target only at frame 5 ([400, 480), p=0.45 > 0.30).
    let mut probs = vec![0.05f32; 12];
    probs[5] = 0.45;
    // Frame 1: leaked well before active window.
    // Frame 4: immediately before active window (gap 0 ms).
    // Frame 5: directly active.
    // Frame 7: 80 ms after active window (within 160 ms margin, outside 0 ms margin).
    // Frame 8: 160 ms after active window (half-open boundary, excluded at 160 ms margin).
    // Frame 10: leaked well after active window.
    // Frame 20: past probs length.
    // u32::MAX: frame * FRAME_MS overflow guard.
    let raw = vec![(10, 1), (11, 4), (12, 5), (13, 7), (14, 8), (15, 10), (16, 20), (17, u32::MAX)];

    // Zero margin keeps only the strictly active frame.
    let strict = filter_inactive_tokens(&raw, &probs, OVERLAP_ACTIVITY_THRESHOLD, 0).unwrap();
    assert_eq!(strict, [(12, 5)]);

    // 160 ms margin keeps boundary tokens within 160 ms while dropping distant leaks.
    let margined = filter_inactive_tokens(&raw, &probs, OVERLAP_ACTIVITY_THRESHOLD, 160).unwrap();
    assert_eq!(margined, [(11, 4), (12, 5), (13, 7)]);

    // Higher threshold (0.50) drops everything since peak is 0.45.
    let high = filter_inactive_tokens(&raw, &probs, ACTIVITY_THRESHOLD, 160).unwrap();
    assert!(high.is_empty());

    // Empty probability vector drops all tokens safely.
    assert!(filter_inactive_tokens(&raw, &[], OVERLAP_ACTIVITY_THRESHOLD, 160).unwrap().is_empty());
  }

  #[test]
  fn filter_inactive_words_preserves_full_words_across_probability_edges() {
    // Active for target only at frames 5..=8 ([400, 720), p=0.45 > 0.30).
    let mut probs = vec![0.05f32; 16];
    for p in &mut probs[5..=8] {
      *p = 0.45;
    }
    // "▁early" at frame 1: fully inactive, dropped.
    // "▁jon" (frame 5, active) + "es" (frame 11, outside 160 ms margin): trailing piece kept.
    // "▁game" (frame 7, active) + "▁bo" (frame 8, active) + "y" (frame 12, outside): all kept.
    // "pre" (frame 2, outside) + "fix" (frame 5, active): leading piece kept on rising edge.
    // "▁late" (frame 14, outside) + "ly" (frame 15, outside): fully inactive, dropped.
    let raw = vec![(1, 1), (2, 5), (3, 11), (4, 7), (5, 8), (6, 12), (7, 14), (8, 15)];
    let pieces: Vec<String> = ["▁early", "▁jon", "es", "▁game", "▁bo", "y", "▁late", "ly"]
      .into_iter()
      .map(String::from)
      .collect();

    // Token-level gating truncates both trailing subwords ("es" and "y").
    let tok_kept = filter_inactive_tokens(&raw, &probs, OVERLAP_ACTIVITY_THRESHOLD, 160).unwrap();
    assert_eq!(tok_kept, [(2, 5), (4, 7), (5, 8)]);

    // Word-level gating keeps whole words when any subword overlaps an active frame,
    // while dropping distant fully-inactive words completely.
    let word_kept =
      filter_inactive_words(&raw, &pieces, &probs, OVERLAP_ACTIVITY_THRESHOLD, 160).unwrap();
    assert_eq!(word_kept, [(2, 5), (3, 11), (4, 7), (5, 8), (6, 12)]);

    // Rising-edge subword without a leading word-start marker keeps its opening piece.
    let rising_raw = vec![(1, 2), (2, 5), (3, 13)];
    let rising_pieces: Vec<String> =
      ["pre", "fix", "▁drop"].into_iter().map(String::from).collect();
    let rising_kept =
      filter_inactive_words(&rising_raw, &rising_pieces, &probs, OVERLAP_ACTIVITY_THRESHOLD, 160)
        .unwrap();
    assert_eq!(rising_kept, [(1, 2), (2, 5)]);

    // ASCII space word-start marker splits words the same as `▁`.
    let space_raw = vec![(1, 1), (2, 5), (3, 12), (4, 14)];
    let space_pieces: Vec<String> =
      [" off", " on", "ward", " tail"].into_iter().map(String::from).collect();
    let space_kept =
      filter_inactive_words(&space_raw, &space_pieces, &probs, OVERLAP_ACTIVITY_THRESHOLD, 0)
        .unwrap();
    assert_eq!(space_kept, [(2, 5), (3, 12)]);

    // Byte-fallback empty piece stays attached to its word.
    let byte_raw = vec![(1, 5), (2, 12), (3, 12), (4, 14)];
    let byte_pieces: Vec<String> = ["▁a", "", "й", "▁z"].into_iter().map(String::from).collect();
    let byte_kept =
      filter_inactive_words(&byte_raw, &byte_pieces, &probs, OVERLAP_ACTIVITY_THRESHOLD, 0)
        .unwrap();
    assert_eq!(byte_kept, [(1, 5), (2, 12), (3, 12)]);

    // Empty inputs stay empty.
    assert!(
      filter_inactive_words(&[], &[], &probs, OVERLAP_ACTIVITY_THRESHOLD, 160).unwrap().is_empty()
    );
  }

  #[test]
  fn state_footprint_projection_8gib() {
    let fp = StateFootprint {
      model_file_bytes: 734_123_712,
      scratch_gpu_bytes: 64 * 1024 * 1024,
      per_speaker_kv_gpu_bytes: 2 * 24 * 70 * 1024 * 4,
      per_speaker_time_gpu_bytes: 24 * 8 * 1024 * 4,
      per_speaker_channel_equiv_gpu_bytes: 24 * (70 + 8) * 1024 * 4,
      per_speaker_dec_cpu_bytes: (2 * 2 * 640 + 640) * 4,
    };
    assert_eq!(fp.per_speaker_kv_gpu_bytes, 13_762_560);
    assert_eq!(fp.per_speaker_time_gpu_bytes, 786_432);
    assert_eq!(fp.per_speaker_channel_equiv_gpu_bytes, 7_667_712);
    assert_eq!(fp.per_speaker_dec_cpu_bytes, 12_800);
    assert!(fp.concurrent_gpu_bytes(4) > fp.sequential_gpu_bytes());
    assert!(StateFootprint::headroom_8gib(fp.concurrent_gpu_bytes(4)) > 6 * 1024 * 1024 * 1024);
  }

  /// Real-weight Radeon 760M / CPU verification harness (reads `/tmp/multitalker_verify/`).
  #[test]
  #[ignore]
  fn real_weights_multitalker_gpu() {
    use std::path::Path;
    use std::time::Instant;

    let gguf_path = std::env::var("WAVO_MULTITALKER_GGUF")
      .unwrap_or_else(|_| "/tmp/multitalker_verify/multitalker-parakeet-Q8_0.gguf".into());
    let g = Gguf::open(Path::new(&gguf_path)).expect("open multitalker gguf");
    let model_bytes = std::fs::metadata(&gguf_path).expect("stat gguf").len() as usize;

    let t0 = Instant::now();
    let gpu = Gpu::new(true, None).expect("gpu init");
    let model = MultiTalkerModel::load(&gpu, &g, model_bytes).expect("load model");
    let scratch = model.scratch(&gpu);
    let mut slot = SpeakerGpuState::new(&gpu, &model);
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let fp = model.footprint(&scratch);
    println!("DEVICE={}", gpu.info().name);
    println!(
      "DEC_STATE_PERSISTENT_BYTES={} DEC_STATE_FULL_BYTES={}",
      slot.dec.persistent_bytes(),
      slot.dec.full_bytes()
    );
    println!(
      "LOAD_MS={load_ms:.1} MODEL_BYTES={} SCRATCH_BYTES={} PER_SPK_KV={} PER_SPK_TIME={} PER_SPK_CH_EQ={} PER_SPK_DEC_CPU={} SEQ_GPU={} CONC_2_GPU={} CONC_4_GPU={}",
      fp.model_file_bytes,
      fp.scratch_gpu_bytes,
      fp.per_speaker_kv_gpu_bytes,
      fp.per_speaker_time_gpu_bytes,
      fp.per_speaker_channel_equiv_gpu_bytes,
      fp.per_speaker_dec_cpu_bytes,
      fp.sequential_gpu_bytes(),
      fp.concurrent_gpu_bytes(2),
      fp.concurrent_gpu_bytes(4),
    );

    let ref_npy = Path::new("/tmp/multitalker_verify/ref_jfk_chunk0.npy");
    if ref_npy.exists() {
      let bytes = std::fs::read(ref_npy).expect("read ref npy");
      let hdr_len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
      let raw = &bytes[10 + hdr_len..];
      let want: Vec<f32> = raw.as_chunks::<4>().0.iter().copied().map(f32::from_le_bytes).collect();
      let pcm = read_wav_f32(Path::new("3rd/transcribe.cpp/samples/jfk.wav"));
      let n_frames = pcm.len() / HOP + 1;
      let mel = model.frontend.log_mel(&pcm, 0..n_frames);
      slot.reset(&gpu, &model, &scratch);
      let (got, width) = model
        .run_chunk_gpu(&gpu, &scratch, &mut slot, &mel[..105 * MELS], 0, [&[1.0; 14], &[0.0; 14]])
        .expect("chunk0");
      let j = model.cfg.joint_hidden;
      let mut sq = 0.0f64;
      let mut mx = 0.0f32;
      for t in 0..14 {
        for c in 0..j {
          let d = (got[t * width + c] - want[t * j + c]).abs();
          sq += (d as f64) * (d as f64);
          mx = mx.max(d);
        }
      }
      let rmse = (sq / (14 * j) as f64).sqrt();
      println!("CHUNK0_VS_TORCH rmse={rmse:.6} max_abs={mx:.6}");
    }

    let cases_path = std::env::var("WAVO_MULTITALKER_CASES")
      .unwrap_or_else(|_| "/tmp/multitalker_verify/cases.tsv".into());
    if !Path::new(&cases_path).exists() {
      let pcm = read_wav_f32(Path::new("3rd/transcribe.cpp/samples/jfk.wav"));
      let t1 = Instant::now();
      let tr = model.transcribe_single(&gpu, &scratch, &mut slot, &pcm).expect("transcribe jfk");
      println!("SINGLE_JFK ms={:.1} text={:?}", t1.elapsed().as_secs_f64() * 1000.0, tr.text);
      return;
    }

    let raw = std::fs::read_to_string(&cases_path).expect("read cases.tsv");
    for line in raw.lines().filter(|l| !l.trim().is_empty()) {
      let cols: Vec<&str> = line.split('\t').collect();
      let (name, mode, wav) = (cols[0], cols[1], cols[2]);
      let pcm = read_wav_f32(Path::new(wav));
      if mode == "single" {
        let t1 = Instant::now();
        let tr = model.transcribe_single(&gpu, &scratch, &mut slot, &pcm).expect("single");
        println!(
          "CASE {name} mode=single ms={:.1} text={:?}",
          t1.elapsed().as_secs_f64() * 1000.0,
          tr.text
        );
      } else {
        let n_spk: usize = cols[3].parse().expect("n_spk");
        let probs: Vec<f32> = cols[4].split(',').map(|x| x.parse::<f32>().expect("prob")).collect();
        let t_diar = probs.len() / n_spk;
        let t_seq = Instant::now();
        let seq = model
          .transcribe_multitalker_sequential(&gpu, &scratch, &probs, t_diar, n_spk, &pcm)
          .expect("seq");
        let seq_ms = t_seq.elapsed().as_secs_f64() * 1000.0;
        let t_conc = Instant::now();
        let conc = model
          .transcribe_multitalker_concurrent(&gpu, &scratch, &probs, t_diar, n_spk, &pcm)
          .expect("conc");
        let conc_ms = t_conc.elapsed().as_secs_f64() * 1000.0;
        let seq_texts: Vec<(usize, &str)> =
          seq.iter().map(|(s, t)| (*s, t.text.as_str())).collect();
        let conc_texts: Vec<(usize, &str)> =
          conc.iter().map(|(s, t)| (*s, t.text.as_str())).collect();
        assert_eq!(seq_texts, conc_texts, "case {name}: seq vs conc mismatch");
        println!(
          "CASE {name} mode=mt seq_ms={seq_ms:.1} conc_ms={conc_ms:.1} seq_eq_conc=true outputs={seq_texts:?}"
        );
      }
    }
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
      for line in status.lines() {
        if line.starts_with("VmHWM:") || line.starts_with("VmRSS:") {
          println!("{line}");
        }
      }
    }
  }

  fn read_wav_f32(path: &std::path::Path) -> Vec<f32> {
    let bytes = std::fs::read(path).expect("read wav");
    assert!(&bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE");
    let mut pos = 12;
    let mut fmt = (1u16, 1u16, 16000u32, 16u16);
    while pos + 8 <= bytes.len() {
      let id = &bytes[pos..pos + 4];
      let sz = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
      pos += 8;
      if id == b"fmt " {
        fmt = (
          u16::from_le_bytes(bytes[pos..pos + 2].try_into().unwrap()),
          u16::from_le_bytes(bytes[pos + 2..pos + 4].try_into().unwrap()),
          u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()),
          u16::from_le_bytes(bytes[pos + 14..pos + 16].try_into().unwrap()),
        );
      } else if id == b"data" {
        let data = &bytes[pos..pos + sz];
        assert_eq!(fmt.2, 16000, "expected 16 kHz");
        let ch = fmt.1 as usize;
        let samples: Vec<f32> = match (fmt.0, fmt.3) {
          (1, 16) => data
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(|c| i16::from_le_bytes(c) as f32 / 32768.0)
            .collect(),
          (3, 32) => data.as_chunks::<4>().0.iter().copied().map(f32::from_le_bytes).collect(),
          other => panic!("unsupported wav format {other:?}"),
        };
        if ch == 1 {
          return samples;
        }
        return samples.chunks_exact(ch).map(|f| f.iter().sum::<f32>() / ch as f32).collect();
      }
      pos += sz + (sz & 1);
    }
    panic!("wav missing data chunk");
  }
}
