// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! MOSS-Transcribe-Diarize 0.9B foundation: transcript parser and pinned `mtd.*` GGUF loader
//! scaffolding.
//!
//! Targets the published Apache-2.0 weights converted to GGUF (MIT converter in
//! `localai-org/moss-transcribe.cpp`):
//! - repo: `mudler/moss-transcribe.cpp-gguf`
//! - revision: `54e4bbd17da3f84adf1c1bcf7791b9b9266f741e`
//! - file: `moss-transcribe-q8_0.gguf` (986881024 bytes, F32 + Q8_0 tensors only)
//! - sha256: `ed6c35d0d527c5d03171c3eb448e2150a42c76a51e3e73aa821e351c3da8307c`
//!
//! Model inference and `hub::MODELS` registration are not wired yet.

use crate::error::{Error, Result, bail};
use crate::gguf::Gguf;

// Not yet wired into `Model::load`.
#[allow(dead_code)]
pub(crate) mod parse;

#[allow(dead_code)]
pub(crate) const ARCH: &str = "moss_transcribe_diarize";
#[allow(dead_code)]
pub(crate) const HUB_REPO: &str = "mudler/moss-transcribe.cpp-gguf";
#[allow(dead_code)]
pub(crate) const HUB_REV: &str = "54e4bbd17da3f84adf1c1bcf7791b9b9266f741e";
#[allow(dead_code)]
pub(crate) const HUB_FILE: &str = "moss-transcribe-q8_0.gguf";
#[allow(dead_code)]
pub(crate) const HUB_SHA256: &str =
  "ed6c35d0d527c5d03171c3eb448e2150a42c76a51e3e73aa821e351c3da8307c";
#[allow(dead_code)]
pub(crate) const HUB_SIZE: u64 = 986_881_024;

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
    if audio.mel_bins == 0 || audio.mel_bins != frontend.feature_size {
      bail!(
        "mtd.audio.mel_bins ({}) does not match mtd.feat.feature_size ({})",
        audio.mel_bins,
        frontend.feature_size
      );
    }
    if audio.d_model == 0 || audio.heads == 0 || !audio.d_model.is_multiple_of(audio.heads) {
      bail!("unsupported mtd.audio shape: d_model={}, heads={}", audio.d_model, audio.heads);
    }
    if adaptor.merge_size == 0 || adaptor.input_dim != audio.d_model * adaptor.merge_size {
      bail!(
        "mtd.adaptor_input_dim ({}) != d_model * audio_merge_size ({})",
        adaptor.input_dim,
        audio.d_model.saturating_mul(adaptor.merge_size)
      );
    }
    if !adaptor.norm_eps.is_finite() || adaptor.norm_eps <= 0.0 {
      bail!("invalid mtd.adaptor_norm_eps: {}", adaptor.norm_eps);
    }
    if text.hidden == 0
      || text.heads == 0
      || text.kv_heads == 0
      || text.head_dim == 0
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

  /// Number of merged audio tokens emitted between consecutive numeric time markers.
  pub fn tokens_per_marker(&self) -> usize {
    (self.audio_tokens_per_second * self.time_marker_every_seconds as f32) as usize
  }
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
}
