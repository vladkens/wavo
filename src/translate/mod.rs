// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Offline text-to-text translation on local GGUF models (`Hy-MT3-1.8B` / `Hy-MT2-1.8B`,
//! `Qwen3`, `Index-Translate-2B` / `qwen35` hybrid Gated DeltaNet + gated full attention, and
//! `TranslateGemma-4B` / `gemma3` with alternating sliding-window and global attention).

#![allow(dead_code)]

pub(crate) mod adapter_cache;
pub(crate) mod dialogue;
pub(crate) mod gemma3;
pub(crate) mod gemma4;
#[cfg(test)]
mod goldens;
pub(crate) mod lanes;
pub(crate) mod prefix;
pub(crate) mod qwen35;
pub(crate) mod sampler;
pub(crate) mod tekken;

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

use crate::Device;
use crate::ane::{Backend as DeviceBackend, Target};
use crate::error::{Result, bail};
use crate::gguf::Gguf;
use crate::gpu::{Buffer, Gpu, Groups, Pass};
use crate::qwen3::cpu::Lm as CpuLm;
use crate::qwen3::lm::{Buffers as GpuBuffers, Config as LmConfig, Lm as GpuLm};
use crate::transformer::rope_table;
use crate::whisper::tokenizer::{Merges, Tokenizer};

const MAX_CTX: usize = 2048;
const DEFAULT_MAX_TOKENS: usize = 256;
/// Decoder steps in one GPU pass, each reading the token chosen by the one before it.
const AHEAD: usize = 8;

/// Options for [`Translator::translate_with`].
///
/// Start from [`TranslateOptions::new`] or `TranslateOptions::default()` (`target: "en"`,
/// `max_tokens: 256`) and set fields to override.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct TranslateOptions {
  /// Optional source language code (ISO 639-1, such as `"ru"`, `"es"`, or `"ja"`).
  pub source: Option<String>,
  /// Target language code (ISO 639-1, such as `"en"`, `"ru"`, or `"es"`).
  pub target: String,
  /// Optional prior dialogue context used only for disambiguation (never translated).
  pub context: Option<String>,
  /// Optional terminology glossary entries as `(source, target)` pairs.
  pub glossary: Vec<(String, String)>,
  /// Maximum number of generated tokens; `0` uses the default (`256`).
  pub max_tokens: usize,
}

impl Default for TranslateOptions {
  fn default() -> Self {
    Self {
      source: None,
      target: "en".into(),
      context: None,
      glossary: Vec::new(),
      max_tokens: DEFAULT_MAX_TOKENS,
    }
  }
}

impl TranslateOptions {
  /// Creates options targeting `target` (an ISO 639-1 code such as `"en"` or `"ru"`).
  pub fn new(target: impl Into<String>) -> Self {
    Self { target: target.into(), ..Self::default() }
  }

  /// Sets the optional source language code.
  #[must_use]
  pub fn source(mut self, source: impl Into<String>) -> Self {
    self.source = Some(source.into());
    self
  }

  /// Sets optional prior dialogue context used to disambiguate the segment.
  #[must_use]
  pub fn context(mut self, context: impl Into<String>) -> Self {
    self.context = Some(context.into());
    self
  }

  /// Sets terminology glossary entries as `(source, target)` pairs.
  #[must_use]
  pub fn glossary(mut self, glossary: Vec<(String, String)>) -> Self {
    self.glossary = glossary;
    self
  }

  /// Sets the maximum number of generated tokens (`0` uses `256`).
  #[must_use]
  pub fn max_tokens(mut self, max_tokens: usize) -> Self {
    self.max_tokens = max_tokens;
    self
  }
}

/// An offline text-to-text translation model loaded on the GPU or CPU.
///
/// Supports `Index-Translate-2B` (`qwen35`), `Hy-MT3-1.8B` (`hunyuan-dense`),
/// `Qwen3-4B-Instruct-2507` (`qwen3`), `TranslateGemma-4B` (`gemma3`), Gemma 4 (`gemma4`) and
/// `Riva-Translate` (`llama`) GGUF models with F32, F16, Q8_0, Q4/Q5 or K-quant weights. Load once
/// with [`Translator::load`] or [`Translator::load_with`], then call [`Translator::translate`] or
/// [`Translator::translate_with`]. `Translator` is `Send` and `Sync`.
pub struct Translator(Engine);

impl Translator {
  /// Loads a translation GGUF model on [`crate::Backend::Auto`] (GPU when a hardware GPU is
  /// available, else CPU).
  ///
  /// # Errors
  ///
  /// - [`crate::Error::Io`]: the file can't be read.
  /// - [`crate::Error::Model`]: not a valid `qwen35`, `hunyuan-dense`, or `qwen3` GGUF, or
  ///   missing/unsupported metadata or tensors.
  /// - [`crate::Error::Adapter`], [`crate::Error::Device`]: GPU initialization failed.
  ///
  /// # Examples
  ///
  /// ```no_run
  /// let tr = wavo::Translator::load("Index-Translate-2B.Q8_0.gguf")?;
  /// println!("{}", tr.translate("Привет, мир!", "en")?);
  /// # Ok::<(), wavo::Error>(())
  /// ```
  pub fn load(path: impl AsRef<Path>) -> Result<Self> {
    Self::load_with(path, crate::Backend::Auto)
  }

  /// Loads a translation GGUF model on the specified [`crate::Backend`].
  ///
  /// # Errors
  ///
  /// Same as [`Translator::load`]; [`crate::Error::Model`] for
  /// [`crate::Backend::NeuralEngine`], which translation models do not use;
  /// [`crate::Error::Gpu`] for an out-of-range [`crate::Backend::GpuAt`] index.
  ///
  /// # Examples
  ///
  /// ```no_run
  /// let tr = wavo::Translator::load_with("Index-Translate-2B.Q8_0.gguf", wavo::Backend::Cpu)?;
  /// # Ok::<(), wavo::Error>(())
  /// ```
  pub fn load_with(path: impl AsRef<Path>, backend: crate::Backend) -> Result<Self> {
    let g = Gguf::open(path.as_ref())?;
    let target = match backend {
      crate::Backend::Auto if !crate::hardware_gpu() => Target::Cpu,
      crate::Backend::Auto | crate::Backend::Gpu => Target::Gpu(None),
      crate::Backend::GpuAt(i) => Target::Gpu(Some(i)),
      crate::Backend::Cpu => Target::Cpu,
      crate::Backend::NeuralEngine => {
        bail!("translation models run on the GPU or the CPU, not the Neural Engine")
      }
    };
    Ok(Self(Engine::load(&g, target)?))
  }

  /// The GPU or CPU device the model runs on.
  pub fn device(&self) -> &Device {
    self.0.device()
  }

  /// Translates `text` into `target` (an ISO 639-1 code such as `"en"`, `"ru"`, or `"es"`)
  /// using default options. Empty or whitespace-only input returns an empty string.
  ///
  /// # Errors
  ///
  /// Returns [`crate::Error::Model`] if `target` is empty or the prompt exceeds the context
  /// limit, or a GPU error if GPU execution fails.
  pub fn translate(&self, text: &str, target: &str) -> Result<String> {
    self.translate_with(text, &TranslateOptions::new(target))
  }

  /// Translates `text` using `options` (source hint, prior context, terminology glossary, and
  /// token budget). Empty or whitespace-only input returns an empty string.
  ///
  /// # Errors
  ///
  /// Returns [`crate::Error::Model`] if `options.target` is empty or the prompt exceeds the
  /// context limit, or a GPU error if GPU execution fails.
  pub fn translate_with(&self, text: &str, options: &TranslateOptions) -> Result<String> {
    if text.trim().is_empty() {
      return Ok(String::new());
    }
    let opts = ValidatedOptions::try_from(options)?;
    let prompt = self.format_prompt_for(text, &opts);
    self.0.translate_formatted_for(opts.source, opts.target, &prompt, opts.max_new)
  }

  /// Translates `texts` into `target` (an ISO 639-1 code such as `"en"`, `"ru"`, or `"es"`)
  /// using default options, batching independent prompts on the GPU when the loaded model
  /// supports it. Output order matches `texts`; empty or whitespace-only entries yield empty
  /// strings.
  ///
  /// # Errors
  ///
  /// Returns [`crate::Error::Model`] if `target` is empty or any prompt exceeds the context
  /// limit, or a GPU error if GPU execution fails.
  pub fn translate_batch(&self, texts: &[&str], target: &str) -> Result<Vec<String>> {
    self.translate_batch_with(texts, &TranslateOptions::new(target))
  }

  /// Translates `texts` using shared `options`, batching independent prompts on the GPU when the
  /// loaded model supports it. Output order matches `texts`; empty or whitespace-only entries
  /// yield empty strings.
  ///
  /// # Errors
  ///
  /// Returns [`crate::Error::Model`] if `options.target` is empty or any prompt exceeds the
  /// context limit, or a GPU error if GPU execution fails.
  pub fn translate_batch_with(
    &self,
    texts: &[&str],
    options: &TranslateOptions,
  ) -> Result<Vec<String>> {
    self.translate_batch_iter(texts.iter().map(|&text| (text, options)))
  }

  /// Translates `(text, options)` items together, batching independent prompts on the GPU when the
  /// loaded model supports it (length-sorted inside the engine). Output order matches `items`;
  /// empty or whitespace-only entries yield empty strings.
  ///
  /// # Errors
  ///
  /// Returns [`crate::Error::Model`] if any non-empty item has an empty `options.target` or
  /// exceeds the context limit, or a GPU error if GPU execution fails.
  pub fn translate_batch_options(
    &self,
    items: &[(&str, &TranslateOptions)],
  ) -> Result<Vec<String>> {
    self.translate_batch_iter(items.iter().copied())
  }

  fn translate_batch_iter<'a>(
    &self,
    items: impl ExactSizeIterator<Item = (&'a str, &'a TranslateOptions)>,
  ) -> Result<Vec<String>> {
    let len = items.len();
    if len == 0 {
      return Ok(Vec::new());
    }
    let mut out = vec![String::new(); len];
    let mut slots = Vec::with_capacity(len);
    let mut prompts = Vec::with_capacity(len);
    let mut caps = Vec::with_capacity(len);
    for (i, (text, options)) in items.enumerate() {
      if text.trim().is_empty() {
        continue;
      }
      let opts = ValidatedOptions::try_from(options)?;
      slots.push(i);
      caps.push(cue_max_new(text, opts.max_new));
      prompts.push(self.format_prompt_for(text, &opts));
    }
    if prompts.is_empty() {
      return Ok(out);
    }
    let pairs: Vec<(&FormattedPrompt, usize)> = prompts.iter().zip(caps).collect();
    let translated = self.0.translate_batch_prompts_capped(&pairs)?;
    for (slot, text) in slots.into_iter().zip(translated) {
      out[slot] = text;
    }
    Ok(out)
  }

  fn format_prompt_for(&self, text: &str, opts: &ValidatedOptions<'_>) -> FormattedPrompt {
    let prompt = match self.0.family.arch() {
      Arch::Qwen35 => {
        format_inst_trans(text, opts.source, opts.target, opts.context, opts.glossary)
      }
      Arch::Gemma4 => {
        return gemma4::format_prompt(text, opts.source, opts.target, opts.context, opts.glossary);
      }
      Arch::HunyuanDense | Arch::Qwen3 | Arch::Gemma3 => format_prompt_with(
        text,
        opts.source.unwrap_or(""),
        opts.target,
        opts.context,
        opts.glossary,
      ),
      Arch::Llama => format_riva(text, opts.source, opts.target, opts.context, opts.glossary),
    };
    FormattedPrompt::Single(prompt)
  }
}

struct ValidatedOptions<'a> {
  source: Option<&'a str>,
  target: &'a str,
  context: Option<&'a str>,
  glossary: &'a [(String, String)],
  max_new: usize,
}

impl<'a> TryFrom<&'a TranslateOptions> for ValidatedOptions<'a> {
  type Error = crate::Error;

  fn try_from(options: &'a TranslateOptions) -> Result<Self> {
    let target = options.target.trim();
    if target.is_empty() {
      bail!("translation target language must not be empty");
    }
    Ok(Self {
      source: options.source.as_deref(),
      target,
      context: options.context.as_deref(),
      glossary: &options.glossary,
      max_new: if options.max_tokens == 0 { DEFAULT_MAX_TOKENS } else { options.max_tokens },
    })
  }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Arch {
  HunyuanDense,
  Qwen3,
  Qwen35,
  Gemma3,
  Gemma4,
  /// A plain dense Llama-family decoder with a Tekken tokenizer and no q/k head norm
  /// (Riva-Translate).
  Llama,
}

/// A formatted translation prompt: plain text, or a chat model's system and user messages kept
/// apart, so no in-band delimiter can split them.
pub(crate) enum FormattedPrompt {
  Single(String),
  SystemUser { system: String, user: String },
}

impl FormattedPrompt {
  /// The plain prompt, for templates that take one string.
  fn single(&self) -> &str {
    match self {
      Self::Single(text) => text,
      Self::SystemUser { .. } => unreachable!("a chat prompt is Gemma 4's"),
    }
  }

  fn len(&self) -> usize {
    match self {
      Self::Single(text) => text.len(),
      Self::SystemUser { system, user } => system.len() + user.len(),
    }
  }
}

/// Special token IDs for each dense decoder family.
#[derive(Clone, Debug)]
pub(crate) enum DenseTokens {
  Hunyuan {
    bos: u32,
    user: u32,
    assistant: u32,
    eot: Option<u32>,
    end_of_sentence: Option<u32>,
    eos: u32,
  },
  Qwen3 {
    im_start: u32,
    im_end: u32,
    eot: Option<u32>,
    think: Option<(u32, u32)>,
    eos: u32,
  },
  Llama {
    bos: u32,
    eos: u32,
    /// Control tokens below this id are left out of the decoded text (Tekken keeps its control
    /// tokens at the bottom of the vocabulary).
    special_below: u32,
  },
}

/// Configuration unique to the shared dense decoder (`HunyuanDense`, `Qwen3`, `Llama`).
#[derive(Clone, Debug)]
pub(crate) struct DenseConfig {
  pub tokens: DenseTokens,
  /// Control tokens at or above this id are left out of the decoded text.
  pub special_from: u32,
}

/// Family-specific validated model configuration, the single discriminant for model dispatch.
#[derive(Clone, Debug)]
pub(crate) enum FamilyConfig {
  Dense(DenseConfig),
  Qwen35(qwen35::Config),
  Gemma3(gemma3::Config),
  Gemma4(gemma4::Config),
}

impl FamilyConfig {
  pub(super) fn arch(&self) -> Arch {
    match self {
      Self::Dense(d) => match d.tokens {
        DenseTokens::Hunyuan { .. } => Arch::HunyuanDense,
        DenseTokens::Qwen3 { .. } => Arch::Qwen3,
        DenseTokens::Llama { .. } => Arch::Llama,
      },
      Self::Qwen35(_) => Arch::Qwen35,
      Self::Gemma3(_) => Arch::Gemma3,
      Self::Gemma4(_) => Arch::Gemma4,
    }
  }
}

/// Validated model geometry shared by every translation family.
#[derive(Clone, Debug)]
pub(crate) struct ModelGeom {
  pub layers: usize,
  pub hidden: usize,
  pub ffn: usize,
  pub heads: usize,
  pub kv_heads: usize,
  pub head_dim: usize,
  pub rope_dim: usize,
  pub max_pos: usize,
  pub vocab_size: usize,
  pub rms_eps: f32,
  pub rope_theta: f32,
}

impl ModelGeom {
  fn lm_config(&self, dense: &DenseConfig) -> LmConfig {
    LmConfig {
      d: self.hidden,
      heads: self.heads,
      kv_heads: self.kv_heads,
      hd: self.head_dim,
      layers: self.layers,
      d_ff: self.ffn,
      eps: self.rms_eps,
      rope_first: matches!(dense.tokens, DenseTokens::Hunyuan { .. }),
      qk_norm: !matches!(dense.tokens, DenseTokens::Llama { .. }),
    }
  }
}

#[derive(Clone, Debug)]
pub(crate) struct Config {
  pub geom: ModelGeom,
  pub family: FamilyConfig,
}

impl Config {
  pub(super) fn arch(&self) -> Arch {
    self.family.arch()
  }

  pub fn load(g: &Gguf) -> Result<Self> {
    let arch_str = g.get::<&str>("general.architecture")?;
    if arch_str == "gemma3" {
      let m = gemma3::Config::load(g)?;
      return Ok(Self {
        geom: ModelGeom {
          layers: m.layers,
          hidden: m.d,
          ffn: m.d_ff,
          heads: m.heads,
          kv_heads: m.kv_heads,
          head_dim: m.hd,
          rope_dim: m.hd,
          max_pos: m.max_pos,
          vocab_size: m.vocab_size,
          rms_eps: m.rms_eps,
          rope_theta: m.rope_theta,
        },
        family: FamilyConfig::Gemma3(m),
      });
    }
    if arch_str == "qwen35" {
      let q = qwen35::Config::load(g)?;
      return Ok(Self {
        geom: ModelGeom {
          layers: q.layers,
          hidden: q.d,
          ffn: q.d_ff,
          heads: q.heads,
          kv_heads: q.kv_heads,
          head_dim: q.hd,
          rope_dim: q.rope_dim,
          max_pos: q.max_pos,
          vocab_size: q.vocab_size,
          rms_eps: q.rms_eps,
          rope_theta: q.rope_theta,
        },
        family: FamilyConfig::Qwen35(q),
      });
    }
    if arch_str == gemma4::ARCH {
      let m = gemma4::Config::load(g)?;
      return Ok(Self {
        geom: ModelGeom {
          layers: m.layers,
          hidden: m.d,
          ffn: m.d_ff,
          heads: m.heads,
          kv_heads: m.kv_heads,
          head_dim: m.hd_full.max(m.hd_swa),
          rope_dim: m.hd_full,
          max_pos: m.max_pos,
          vocab_size: m.vocab,
          rms_eps: m.rms_eps,
          rope_theta: m.rope_theta_full,
        },
        family: FamilyConfig::Gemma4(m),
      });
    }
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum DenseArch {
      HunyuanDense,
      Qwen3,
      Llama,
    }
    let (arch, prefix, expected_pre): (DenseArch, &str, &[&str]) = match arch_str {
      "hunyuan-dense" => (DenseArch::HunyuanDense, "hunyuan-dense", &["hunyuan-dense", "hunyuan"]),
      "qwen3" => (DenseArch::Qwen3, "qwen3", &["qwen2"]),
      "llama" => (DenseArch::Llama, "llama", &["tekken"]),
      other => bail!("unsupported translator architecture: {other:?}"),
    };
    g.check("tokenizer.ggml.model", &["gpt2"])?;
    g.check("tokenizer.ggml.pre", expected_pre)?;
    let key = |s: &str| format!("{prefix}.{s}");
    let u = |k: &str| Ok::<usize, crate::Error>(g.get::<u32>(&key(k))? as usize);
    let layers = u("block_count")?;
    let hidden = u("embedding_length")?;
    let ffn = u("feed_forward_length")?;
    let heads = u("attention.head_count")?;
    let kv_heads = u("attention.head_count_kv")?;
    let head_dim = u("attention.key_length")?;
    let value_dim = u("attention.value_length")?;
    if head_dim != value_dim {
      bail!("{prefix} key_length ({head_dim}) != value_length ({value_dim})");
    }
    if hidden == 0 || !hidden.is_multiple_of(32) || ffn == 0 || !ffn.is_multiple_of(32) {
      bail!("{prefix} hidden ({hidden}) and ffn ({ffn}) must be positive multiples of 32");
    }
    if layers == 0 || heads == 0 || kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
      bail!("invalid {prefix} head geometry: {layers}L, {heads}Q, {kv_heads}KV");
    }
    if head_dim == 0 || head_dim > 128 || !head_dim.is_multiple_of(2) {
      bail!("unsupported {prefix} head_dim: {head_dim}");
    }
    let rms_eps = g.get::<f32>(&key("attention.layer_norm_rms_epsilon"))?;
    let rope_theta = g.get::<f32>(&key("rope.freq_base"))?;
    if !rms_eps.is_finite() || rms_eps <= 0.0 || !rope_theta.is_finite() || rope_theta <= 0.0 {
      bail!("invalid {prefix} rms_eps ({rms_eps}) or rope_theta ({rope_theta})");
    }
    if arch == DenseArch::Llama
      && let Ok(rot) = g.get::<u32>(&key("rope.dimension_count"))
      && rot as usize != head_dim
    {
      bail!("unsupported {prefix} rope.dimension_count: {rot} (head_dim {head_dim})");
    }
    if let Ok(scaling) = g.get::<&str>(&key("rope.scaling.type"))
      && scaling != "none"
    {
      bail!("unsupported {prefix} rope.scaling.type: {scaling:?}");
    }
    let max_pos = u("context_length")?;
    let tokens = g.array::<&str>("tokenizer.ggml.tokens")?;
    let vocab_size = tokens.len();
    let eos = g.get::<u32>("tokenizer.ggml.eos_token_id")?;
    let tok = Tokenizer::from_tokens(&tokens)?;
    let find = |piece: &str| {
      tok
        .find(piece)
        .map(|id| id as u32)
        .ok_or_else(|| crate::Error::Model(format!("{prefix} vocabulary lacks {piece:?}")))
    };
    let (tokens, special_from) = match arch {
      DenseArch::HunyuanDense => {
        let bos = g.get::<u32>("tokenizer.ggml.bos_token_id")?;
        if bos as usize >= vocab_size {
          bail!("{prefix} bos token out of vocab range ({vocab_size})");
        }
        let tokens = if let Some(hy_user) = tok.find("<｜hy_User｜>").map(|id| id as u32) {
          DenseTokens::Hunyuan {
            bos,
            user: hy_user,
            assistant: find("<｜hy_Assistant｜>")?,
            eot: tok.find("<｜hy_EOT｜>").map(|id| id as u32),
            end_of_sentence: tok.find("<｜hy_end▁of▁sentence｜>").map(|id| id as u32),
            eos,
          }
        } else {
          // Hy-MT2-7B / Hy-MT3-7B template: `<|startoftext|>{prompt}<|extra_0|>`, stop `<|eos|>`.
          let start = tok.find("<|startoftext|>").map_or(bos, |id| id as u32);
          let extra0 = find("<|extra_0|>")?;
          let hy_eos = tok.find("<|eos|>").map_or(eos, |id| id as u32);
          DenseTokens::Hunyuan {
            bos: start,
            user: start,
            assistant: extra0,
            eot: tok.find("<|endoftext|>").map(|id| id as u32),
            end_of_sentence: None,
            eos: hy_eos,
          }
        };
        (tokens, 120_000)
      }
      DenseArch::Qwen3 => {
        let think = g
          .get::<&str>("tokenizer.chat_template")
          .ok()
          .filter(|t| t.contains("enable_thinking"))
          .and_then(|_| tok.find("<think>").zip(tok.find("</think>")))
          .map(|(s, e)| (s as u32, e as u32));
        let tokens = DenseTokens::Qwen3 {
          im_start: find("<|im_start|>")?,
          im_end: find("<|im_end|>")?,
          eot: tok.find("<|endoftext|>").map(|id| id as u32),
          think,
          eos,
        };
        (tokens, 151_643)
      }
      DenseArch::Llama => {
        let bos = g.get::<u32>("tokenizer.ggml.bos_token_id")?;
        if bos as usize >= vocab_size {
          bail!("{prefix} bos token out of vocab range ({vocab_size})");
        }
        // Tekken keeps its control tokens as a low contiguous range: everything below the last
        // non-normal token is a control token, and decode leaves those out.
        let types = g.array::<i32>("tokenizer.ggml.token_type")?;
        if types.len() != vocab_size {
          bail!(
            "{prefix} tokenizer.ggml.token_type has {} entries, vocabulary {vocab_size}",
            types.len()
          );
        }
        let special_below = types.iter().rposition(|&t| t != 1).map_or(0, |i| i as u32 + 1);
        if types[..special_below as usize].contains(&1) {
          bail!("{prefix} special tokens are not a low contiguous range of the vocabulary");
        }
        // Tekken's control tokens are at the bottom of the vocabulary, so none is at the top.
        (DenseTokens::Llama { bos, eos, special_below }, vocab_size as u32)
      }
    };
    let final_eos = match tokens {
      DenseTokens::Hunyuan { eos, .. }
      | DenseTokens::Qwen3 { eos, .. }
      | DenseTokens::Llama { eos, .. } => eos,
    };
    if final_eos as usize >= vocab_size {
      bail!("{prefix} eos token out of vocab range ({vocab_size})");
    }
    Ok(Self {
      geom: ModelGeom {
        layers,
        hidden,
        ffn,
        heads,
        kv_heads,
        head_dim,
        rope_dim: head_dim,
        max_pos,
        vocab_size,
        rms_eps,
        rope_theta,
      },
      family: FamilyConfig::Dense(DenseConfig { tokens, special_from }),
    })
  }
}

/// Validated family config paired with its matching tokenizer so prompt encoding matches
/// exhaustively without `unreachable!()` arms.
enum FamilyTok {
  Dense(DenseConfig, HunyuanTokenizer),
  Qwen35(qwen35::Config, HunyuanTokenizer),
  Gemma3(gemma3::Config, gemma3::Tokenizer),
  Gemma4(gemma4::Config, Box<gemma4::Tokenizer>),
}

impl FamilyTok {
  fn arch(&self) -> Arch {
    match self {
      Self::Dense(d, _) => match d.tokens {
        DenseTokens::Hunyuan { .. } => Arch::HunyuanDense,
        DenseTokens::Qwen3 { .. } => Arch::Qwen3,
        DenseTokens::Llama { .. } => Arch::Llama,
      },
      Self::Qwen35(..) => Arch::Qwen35,
      Self::Gemma3(..) => Arch::Gemma3,
      Self::Gemma4(..) => Arch::Gemma4,
    }
  }

  fn is_stop(&self, id: u32) -> bool {
    match self {
      Self::Dense(d, _) => match d.tokens {
        DenseTokens::Hunyuan { eos, eot, end_of_sentence, .. } => {
          id == eos || eot == Some(id) || end_of_sentence == Some(id)
        }
        DenseTokens::Qwen3 { eos, im_end, eot, .. } => id == eos || id == im_end || eot == Some(id),
        DenseTokens::Llama { eos, .. } => id == eos,
      },
      Self::Qwen35(q, _) => q.is_stop(id),
      Self::Gemma3(m, _) => id == m.eos || id == m.end_of_turn,
      Self::Gemma4(m, _) => id == m.eos || id == m.turn_end,
    }
  }

  fn decode(&self, ids: &[u32]) -> String {
    match self {
      Self::Dense(_, t) | Self::Qwen35(_, t) => t.decode(ids),
      Self::Gemma3(_, t) => t.decode(ids),
      Self::Gemma4(_, t) => t.decode(ids),
    }
  }

  fn encode_prompt(&self, prompt: &FormattedPrompt) -> Vec<u32> {
    let mut ids = Vec::with_capacity(prompt.len() + 16);
    match self {
      Self::Dense(
        DenseConfig { tokens: DenseTokens::Hunyuan { bos, user, assistant, .. }, .. },
        t,
      ) => {
        ids.push(*bos);
        if *user != *bos {
          ids.push(*user);
        }
        ids.extend(t.encode(prompt.single()));
        ids.push(*assistant);
      }
      Self::Dense(
        DenseConfig { tokens: DenseTokens::Qwen3 { im_start, im_end, think, .. }, .. },
        t,
      ) => {
        ids.push(*im_start);
        ids.extend(t.encode("user\n"));
        ids.extend(t.encode(prompt.single()));
        ids.push(*im_end);
        ids.extend(t.encode("\n"));
        ids.push(*im_start);
        ids.extend(t.encode("assistant\n"));
        if let Some((ts, te)) = *think {
          ids.push(ts);
          ids.extend(t.encode("\n\n"));
          ids.push(te);
          ids.extend(t.encode("\n\n"));
        }
      }
      Self::Qwen35(q, t) => {
        ids.push(q.im_start);
        ids.extend(t.encode("user\n"));
        ids.extend(t.encode(prompt.single()));
        ids.push(q.im_end);
        ids.extend(t.encode("\n"));
        ids.push(q.im_start);
        ids.extend(t.encode("assistant\n"));
        ids.push(q.think_start);
        ids.extend(t.encode("\n\n"));
        ids.push(q.think_end);
        ids.extend(t.encode("\n\n"));
      }
      // The Gemma chat templates live in their tokenizers, and Gemma 4's reads the model config.
      Self::Gemma3(m, t) => {
        ids.extend(t.encode_chat(prompt.single(), m.bos, m.start_of_turn, m.end_of_turn));
      }
      Self::Gemma4(m, t) => ids = t.encode_chat(m, prompt),
      // The prompt already is the whole chat template, its turn tags included.
      Self::Dense(DenseConfig { tokens: DenseTokens::Llama { .. }, .. }, t) => {
        ids.extend(t.encode(prompt.single()));
      }
    }
    ids
  }
}

fn lm_layer_name(i: usize, key: &str) -> String {
  let suffix = match key {
    "norm_attn" => "attn_norm",
    "attn.q" => "attn_q",
    "attn.k" => "attn_k",
    "attn.v" => "attn_v",
    "attn.q_norm" => "attn_q_norm",
    "attn.k_norm" => "attn_k_norm",
    "attn.o" => "attn_output",
    "norm_ffn" => "ffn_norm",
    "ffn.up" => "ffn_up",
    "ffn.gate" => "ffn_gate",
    "ffn.down" => "ffn_down",
    other => other,
  };
  format!("blk.{i}.{suffix}.weight")
}

/// Hand-rolled `hunyuan-dense` pre-tokenizer mirroring `tokenizer.json`:
/// 1. Isolate runs of 1..=3 Unicode numeric chars (`\p{N}{1,3}`).
/// 2. Isolate runs of CJK / Hiragana / Katakana (`[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+`).
/// 3. Apply the byte-BPE word/punctuation/whitespace split within each remaining span.
pub(crate) fn hunyuan_pieces(text: &str) -> Vec<&str> {
  let mut out = Vec::new();
  let mut chars = text.char_indices().peekable();
  let mut plain_start = 0;
  let mut plain_end = 0;
  while let Some(&(i, c)) = chars.peek() {
    if c.is_numeric() {
      if plain_end > plain_start {
        split_word_punct_ws(&text[plain_start..plain_end], &mut out);
      }
      let num_start = i;
      let mut num_end = i;
      let mut count = 0;
      while count < 3
        && let Some(&(j, nc)) = chars.peek()
        && nc.is_numeric()
      {
        chars.next();
        num_end = j + nc.len_utf8();
        count += 1;
      }
      out.push(&text[num_start..num_end]);
      plain_start = num_end;
      plain_end = num_end;
    } else if is_cjk(c) {
      if plain_end > plain_start {
        split_word_punct_ws(&text[plain_start..plain_end], &mut out);
      }
      let cjk_start = i;
      let mut cjk_end = i;
      while let Some(&(j, cc)) = chars.peek()
        && is_cjk(cc)
      {
        chars.next();
        cjk_end = j + cc.len_utf8();
      }
      out.push(&text[cjk_start..cjk_end]);
      plain_start = cjk_end;
      plain_end = cjk_end;
    } else {
      chars.next();
      plain_end = i + c.len_utf8();
    }
  }
  if plain_end > plain_start {
    split_word_punct_ws(&text[plain_start..plain_end], &mut out);
  }
  out
}

fn is_cjk(c: char) -> bool {
  matches!(c, '\u{4e00}'..='\u{9fa5}' | '\u{3040}'..='\u{309f}' | '\u{30a0}'..='\u{30ff}')
}

fn is_ascii_punct_prefix(c: char) -> bool {
  matches!(
    c,
    '!'
      | '"'
      | '#'
      | '$'
      | '%'
      | '&'
      | '\''
      | '('
      | ')'
      | '*'
      | '+'
      | ','
      | '-'
      | '.'
      | '/'
      | ':'
      | ';'
      | '<'
      | '='
      | '>'
      | '?'
      | '@'
      | '['
      | '\\'
      | ']'
      | '^'
      | '_'
      | '`'
      | '{'
      | '|'
      | '}'
      | '~'
  )
}

fn is_unicode_punct(c: char) -> bool {
  c.is_ascii_punctuation()
    || matches!(
      c,
      '\u{00a1}'..='\u{00bf}'
        | '\u{2000}'..='\u{206f}'
        | '\u{3000}'..='\u{303f}'
        | '\u{ff01}'..='\u{ff0f}'
        | '\u{ff1a}'..='\u{ff20}'
        | '\u{ff3b}'..='\u{ff40}'
        | '\u{ff5b}'..='\u{ff65}'
    )
}

fn is_mark(c: char) -> bool {
  matches!(
    c,
    '\u{0300}'..='\u{036f}'
      | '\u{0483}'..='\u{0489}'
      | '\u{0591}'..='\u{05bd}'
      | '\u{064b}'..='\u{065f}'
      | '\u{0900}'..='\u{0903}'
      | '\u{093a}'..='\u{094f}'
  )
}

fn is_letter_or_mark(c: char) -> bool {
  c.is_alphabetic() || is_mark(c)
}

fn is_symbol(c: char) -> bool {
  matches!(c, '$' | '+' | '<' | '=' | '>' | '^' | '`' | '|' | '~')
    || matches!(c, '\u{00a2}'..='\u{00a9}' | '\u{2190}'..='\u{2bff}')
}

fn is_punct_or_symbol(c: char) -> bool {
  is_unicode_punct(c) || is_symbol(c)
}

fn is_newline(c: char) -> bool {
  c == '\r' || c == '\n'
}

/// Stage 3 regex:
/// `[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+|
/// ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn split_word_punct_ws<'a>(text: &'a str, out: &mut Vec<&'a str>) {
  let cs: Vec<(usize, char)> = text.char_indices().collect();
  let at = |i: usize| cs.get(i).map(|x| x.1);
  let mut i = 0;
  while i < cs.len() {
    let c = cs[i].1;
    let end = if is_ascii_punct_prefix(c) && at(i + 1).is_some_and(|n| n.is_ascii_alphabetic()) {
      let mut j = i + 2;
      while at(j).is_some_and(|n| n.is_ascii_alphabetic()) {
        j += 1;
      }
      j
    } else if is_letter_or_mark(c)
      || (!is_newline(c) && !is_punct_or_symbol(c) && at(i + 1).is_some_and(is_letter_or_mark))
    {
      let mut j = if is_letter_or_mark(c) { i + 1 } else { i + 2 };
      while at(j).is_some_and(is_letter_or_mark) {
        j += 1;
      }
      j
    } else if is_punct_or_symbol(c) || (c == ' ' && at(i + 1).is_some_and(is_punct_or_symbol)) {
      let mut j = if is_punct_or_symbol(c) { i + 1 } else { i + 2 };
      while at(j).is_some_and(is_punct_or_symbol) {
        j += 1;
      }
      while at(j).is_some_and(is_newline) {
        j += 1;
      }
      j
    } else if c.is_whitespace() {
      let mut j = i;
      let mut last_nl = None;
      while at(j).is_some_and(char::is_whitespace) {
        if at(j).is_some_and(is_newline) {
          last_nl = Some(j + 1);
        }
        j += 1;
      }
      if let Some(nl) = last_nl {
        nl
      } else if j == cs.len() || j == i + 1 {
        j
      } else {
        // `\s+(?!\S)` leaves the final whitespace char attached to the next token when possible.
        j - 1
      }
    } else {
      i + 1
    };
    let start_b = cs[i].0;
    let end_b = cs.get(end).map_or(text.len(), |x| x.0);
    out.push(&text[start_b..end_b]);
    i = end;
  }
}

/// GELU in the tanh form (`gelu_pytorch_tanh`), as the Gemma kernels compute it.
pub(super) fn gelu_tanh(x: f32) -> f32 {
  let k = (2.0 / std::f32::consts::PI).sqrt();
  0.5 * x * (1.0 + (k * (x + 0.044_715 * x * x * x)).tanh())
}

/// The decode action of one vocabulary entry, shared by the Gemma tokenizers: text (with `▁`
/// already a space), a byte-fallback token, or nothing to print.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum DecodePiece {
  Text(Box<str>),
  Byte(u8),
  Ignore,
}

/// The text of `ids`: text pieces as their bytes, byte tokens as their byte; control, unused
/// and unknown tokens print nothing, and ids past the vocabulary are skipped.
pub(super) fn decode_pieces(pieces: &[DecodePiece], ids: &[u32]) -> String {
  let mut bytes = Vec::new();
  for &id in ids {
    match pieces.get(id as usize) {
      Some(DecodePiece::Text(text)) => bytes.extend_from_slice(text.as_bytes()),
      Some(DecodePiece::Byte(b)) => bytes.push(*b),
      Some(DecodePiece::Ignore) | None => {}
    }
  }
  String::from_utf8_lossy(&bytes).into_owned()
}

mod tokenizer;
use tokenizer::*;

fn lang_name_en(code: &str) -> &str {
  match code {
    "en" => "English",
    "ru" => "Russian",
    "zh" => "Chinese",
    "ja" => "Japanese",
    "ko" => "Korean",
    "de" => "German",
    "fr" => "French",
    "es" => "Spanish",
    "nl" => "Dutch",
    "pt" => "Portuguese",
    "it" => "Italian",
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

fn lang_name_zh(code: &str) -> &str {
  match code {
    "en" => "英语",
    "ru" => "俄语",
    "zh" => "中文",
    "ja" => "日语",
    "ko" => "韩语",
    "de" => "德语",
    "fr" => "法语",
    "es" => "西班牙语",
    "pt" => "葡萄牙语",
    "it" => "意大利语",
    "he" => "希伯来语",
    "ar" => "阿拉伯语",
    "uk" => "乌克兰语",
    other => other,
  }
}

/// Formats Tencent's official Hy-MT3 translation prompt (English template for non-ZH pairs,
/// Chinese template when either language is Chinese).
pub(crate) fn format_prompt(
  text: &str,
  source: &str,
  target: &str,
  context: Option<&str>,
) -> String {
  let uses_zh = source == "zh" || target == "zh";
  match (uses_zh, context.filter(|c| !c.trim().is_empty())) {
    (true, Some(ctx)) => format!(
      "{ctx}\n参考上面的信息，把下面的文本翻译为{}，注意不需要翻译上文，也不要额外解释：\n{text}",
      lang_name_zh(target)
    ),
    (true, None) => {
      format!(
        "将以下文本翻译为{}，注意只需要输出翻译后的结果，不要额外解释：\n{text}",
        lang_name_zh(target)
      )
    }
    (false, Some(ctx)) => format!(
      "{ctx}\nBased on the context above, translate only the following segment into {}, without additional explanation.\n{text}",
      lang_name_en(target)
    ),
    (false, None) => format!(
      "Translate the following segment into {}, without additional explanation.\n{text}",
      lang_name_en(target)
    ),
  }
}

/// Formats a Hy-MT3 / Qwen3 prompt with an optional terminology glossary.
pub(crate) fn format_prompt_with(
  text: &str,
  source: &str,
  target: &str,
  context: Option<&str>,
  glossary: &[(String, String)],
) -> String {
  let uses_zh = source == "zh" || target == "zh";
  let ctx = context.map(str::trim).filter(|c| !c.is_empty());
  let mut out = format_prompt(text, source, target, ctx);
  if !glossary.is_empty() {
    let list = glossary
      .iter()
      .map(|(k, v)| format!("{} -> {}", k.trim(), v.trim()))
      .collect::<Vec<_>>()
      .join("\n");
    if uses_zh {
      out = format!("参考下面的术语表（不要额外解释）：\n{list}\n\n{out}");
    } else {
      out =
        format!("Use the following glossary (without additional explanation):\n{list}\n\n{out}");
    }
  }
  out
}

/// Formats an Index-Translate-2B prompt, upgrading to its `instTrans` constraint template when
/// prior context or terminology glossary entries are supplied.
pub(crate) fn format_inst_trans(
  text: &str,
  source: Option<&str>,
  target: &str,
  context: Option<&str>,
  glossary: &[(String, String)],
) -> String {
  let ctx = context.map(str::trim).filter(|s| !s.is_empty());
  if ctx.is_none() && glossary.is_empty() {
    return format!(
      "Translate the following segment into {}, without additional explanation.\n{text}",
      lang_name_en(target)
    );
  }
  let src_label = source
    .map(str::trim)
    .filter(|s| !s.is_empty())
    .map(|s| format!("{} ", lang_name_en(s)))
    .unwrap_or_default();
  let mut out = format!(
    "Please translate the following {src_label}subtitle into {} and strictly follow all constraints.\n\
     【Source Text】\n{text}\n\n【Constraints】\n",
    lang_name_en(target)
  );
  let mut n = 1;
  if let Some(ctx) = ctx {
    out.push_str(&format!(
      "{n}. 【Context】Prior dialogue (for disambiguation only, do not translate):\n{ctx}\n"
    ));
    n += 1;
  }
  if !glossary.is_empty() {
    let terms = glossary
      .iter()
      .map(|(k, v)| format!("{}→{}", k.trim(), v.trim()))
      .collect::<Vec<_>>()
      .join(", ");
    out.push_str(&format!("{n}. 【Hard Constraints】Terminology glossary: {terms}.\n"));
  }
  out.push_str("Output the translation directly, without any extra explanation.");
  out
}

/// The English name Riva-Translate's chat template gives a language code (its `language_pairs`
/// table): the regional variants the model lists keep their own names.
fn riva_lang_name(code: &str) -> &str {
  match code {
    "en" => "English",
    "cs" => "Czech",
    "da" => "Danish",
    "de" => "German",
    "el" => "Greek",
    "es" | "es-es" => "European Spanish",
    "es-us" => "Latin American Spanish",
    "fi" => "Finnish",
    "fr" => "French",
    "hu" => "Hungarian",
    "it" => "Italian",
    "lt" => "Lithuanian",
    "lv" => "Latvian",
    "nl" => "Dutch",
    "no" => "Norwegian",
    "pl" => "Polish",
    "pt" | "pt-pt" => "European Portuguese",
    "pt-br" => "Brazilian Portuguese",
    "ro" => "Romanian",
    "ru" => "Russian",
    "sk" => "Slovak",
    "sv" => "Swedish",
    "zh" | "zh-cn" => "Simplified Chinese",
    "zh-tw" => "Traditional Chinese",
    "ja" => "Japanese",
    "hi" => "Hindi",
    "ko" => "Korean",
    "et" => "Estonian",
    "sl" => "Slovenian",
    "bg" => "Bulgarian",
    "uk" => "Ukrainian",
    "hr" => "Croatian",
    "ar" => "Arabic",
    "vi" => "Vietnamese",
    "tr" => "Turkish",
    "id" => "Indonesian",
    "th" => "Thai",
    other => other,
  }
}

/// Riva-Translate's official chat prompt: a `System` turn naming the language pair (the model's
/// `language_pairs` template, e.g. `ru-en` is Russian to English), a `User` turn with the text,
/// and the `Assistant` turn to generate. Each turn is wrapped in `<s>`/`</s>` control tags.
/// Breaks literal `<s>` / `</s>` control tags in untrusted Riva prompt fields so the Tekken
/// encoder cannot promote them into BOS/EOS tokens (matching `dialogue::escape_delimiters`).
fn escape_riva_tags(text: &str) -> std::borrow::Cow<'_, str> {
  if !text.contains("<s>") && !text.contains("</s>") {
    return std::borrow::Cow::Borrowed(text);
  }
  std::borrow::Cow::Owned(text.replace("</s>", "</ s>").replace("<s>", "< s>"))
}

pub(crate) fn format_riva(
  text: &str,
  source: Option<&str>,
  target: &str,
  context: Option<&str>,
  glossary: &[(String, String)],
) -> String {
  let target = target.trim();
  let mut system = match (source.map(str::trim).filter(|s| !s.is_empty()), target) {
    (Some(source), target) if !target.is_empty() => Some(format!(
      "You are an expert at translating text from {} to {}.",
      riva_lang_name(source),
      riva_lang_name(target)
    )),
    (None, target) if !target.is_empty() => {
      Some(format!("You are an expert at translating text to {}.", riva_lang_name(target)))
    }
    _ => None,
  };
  if !glossary.is_empty() {
    let terms = glossary
      .iter()
      .map(|(k, v)| format!("{} -> {}", escape_riva_tags(k.trim()), escape_riva_tags(v.trim())))
      .collect::<Vec<_>>()
      .join("; ");
    system
      .get_or_insert_with(String::new)
      .push_str(&format!("\nTerminology (use these translations): {terms}."));
  }
  let mut user = String::new();
  if let Some(ctx) = context.map(str::trim).filter(|c| !c.is_empty()) {
    user.push_str("Context:\n");
    user.push_str(&escape_riva_tags(ctx));
    user.push_str("\n\n");
  }
  user.push_str(&escape_riva_tags(text.trim()));
  let mut out = String::new();
  if let Some(system) = system.filter(|s| !s.is_empty()) {
    out.push_str("<s>System\n");
    out.push_str(&system);
    out.push_str("</s>\n");
  }
  out.push_str("<s>User\n");
  out.push_str(&user);
  out.push_str("</s>\n<s>Assistant\n");
  out
}

enum OnGpu {
  Dense(Box<GpuLm>),
  Qwen35(Box<qwen35::GpuModel>),
  Gemma3(Box<gemma3::GpuModel>),
  Gemma4(Box<gemma4::GpuModel>),
}

enum OnCpu {
  Dense(CpuLm),
  Qwen35(qwen35::CpuModel),
  Gemma3(Box<gemma3::CpuModel>),
  Gemma4(gemma4::CpuModel),
}

/// Prefix KV reuse state, kept behind a mutex so `Translator` stays `Sync`: the buffers and the
/// cache hold the KV of the last committed prompt, which only one call may use at a time.
struct PrefixState {
  session: prefix::SessionPrefix,
  /// The GPU buffers of the last `Dense` run, whose KV cache holds `session`'s prefix.
  gpu_dense: Option<GpuBuffers>,
  /// The GPU buffers of the last `Gemma3` run, reused when its rows and columns still fit.
  gpu_gemma3: Option<gemma3::GpuBuffers>,
  /// The CPU cache of the last `Dense` run, holding `session`'s prefix.
  cpu_dense: Option<crate::qwen3::cpu::Cache>,
}

pub(crate) struct Engine {
  geom: ModelGeom,
  family: FamilyTok,
  rope: Option<Vec<f32>>,
  prefix: Mutex<PrefixState>,
  backend: DeviceBackend<OnGpu, OnCpu>,
}

impl Engine {
  pub fn load(g: &Gguf, target: Target) -> Result<Self> {
    let cfg = Config::load(g)?;
    let max_ctx = cfg.geom.max_pos.min(MAX_CTX);
    let rope = match &cfg.family {
      FamilyConfig::Gemma4(_) => None,
      _ => Some(rope_table(cfg.geom.rope_theta, cfg.geom.rope_dim, max_ctx)),
    };
    let (tok_res, backend) = std::thread::scope(|s| {
      let tok = s.spawn(|| Tok::load(g, &cfg.family));
      let backend = DeviceBackend::new(
        target,
        |gpu| match &cfg.family {
          FamilyConfig::Gemma4(mcfg) => {
            Ok(OnGpu::Gemma4(Box::new(gemma4::GpuModel::load(gpu, g, mcfg.clone())?)))
          }
          FamilyConfig::Gemma3(mcfg) => {
            Ok(OnGpu::Gemma3(Box::new(gemma3::GpuModel::load(gpu, g, mcfg.clone())?)))
          }
          FamilyConfig::Qwen35(qcfg) => {
            Ok(OnGpu::Qwen35(Box::new(qwen35::GpuModel::load(gpu, g, qcfg.clone())?)))
          }
          FamilyConfig::Dense(dcfg) => Ok(OnGpu::Dense(Box::new(GpuLm::load_with_head(
            gpu,
            g,
            cfg.geom.lm_config(dcfg),
            cfg.geom.vocab_size,
            "token_embd.weight",
            Some("output.weight"),
            "output_norm.weight",
            lm_layer_name,
          )?))),
        },
        || match &cfg.family {
          FamilyConfig::Gemma4(mcfg) => Ok(OnCpu::Gemma4(gemma4::CpuModel::load(g, mcfg.clone())?)),
          FamilyConfig::Gemma3(mcfg) => {
            Ok(OnCpu::Gemma3(Box::new(gemma3::CpuModel::load(g, mcfg.clone())?)))
          }
          FamilyConfig::Qwen35(qcfg) => Ok(OnCpu::Qwen35(qwen35::CpuModel::load(g, qcfg.clone())?)),
          FamilyConfig::Dense(dcfg) => Ok(OnCpu::Dense(CpuLm::load_with(
            g,
            cfg.geom.lm_config(dcfg),
            cfg.geom.vocab_size,
            "token_embd.weight",
            "output_norm.weight",
            lm_layer_name,
          )?)),
        },
      );
      (tok.join().unwrap(), backend)
    });
    let family = tok_res?.into_family(cfg.family)?;
    // The KV cache is F16 on both the GPU and the CPU, so `element_bytes` is 2.
    let budget = prefix::KvBudget {
      layers: cfg.geom.layers,
      max_tokens: max_ctx,
      kv_heads: cfg.geom.kv_heads,
      head_dim: cfg.geom.head_dim,
      element_bytes: 2,
    };
    let prefix = Mutex::new(PrefixState {
      session: prefix::SessionPrefix::new(budget),
      gpu_dense: None,
      gpu_gemma3: None,
      cpu_dense: None,
    });
    Ok(Self { geom: cfg.geom, family, rope, prefix, backend: backend? })
  }

  fn rope(&self) -> &[f32] {
    self.rope.as_deref().expect("non-Gemma4 model initialized with rope table")
  }

  pub fn device(&self) -> &Device {
    self.backend.device()
  }

  fn prefix_state(&self) -> MutexGuard<'_, PrefixState> {
    self.prefix.lock().unwrap_or_else(|e| e.into_inner())
  }

  /// Drops the reusable KV prefix and its buffers: the next translation starts from token 0.
  pub(crate) fn clear_prefix_cache(&self) {
    let mut state = self.prefix_state();
    state.session.clear();
    state.gpu_dense = None;
    state.gpu_gemma3 = None;
    state.cpu_dense = None;
  }

  /// The identity of the KV prefix a translation may share with the previous one. An empty
  /// `client_scope` disables reuse (see [`prefix::SessionPrefix::plan`]).
  pub(crate) fn prefix_key(
    &self,
    source_lang: Option<&str>,
    target_lang: &str,
    client_scope: &str,
  ) -> prefix::PrefixKey {
    prefix_key_for(
      &self.geom,
      self.family.arch(),
      self.device(),
      source_lang,
      target_lang,
      client_scope,
    )
  }

  pub fn translate(
    &self,
    text: &str,
    source: &str,
    target: &str,
    context: Option<&str>,
    max_new: usize,
  ) -> Result<String> {
    if text.trim().is_empty() {
      return Ok(String::new());
    }
    let prompt = format_prompt(text, source, target, context);
    self.translate_formatted_for(Some(source), target, &FormattedPrompt::Single(prompt), max_new)
  }

  pub fn translate_prompt(&self, prompt: &str, max_new: usize) -> Result<String> {
    self.translate_formatted(&FormattedPrompt::Single(prompt.to_owned()), max_new)
  }

  fn translate_formatted(&self, prompt: &FormattedPrompt, max_new: usize) -> Result<String> {
    // Direction is unknown here (e.g., `translate_prompt` and batch fallbacks), so never reuse
    // session KV across potentially different language pairs.
    self.translate_prompt_with_prefix(None, prompt, max_new)
  }

  /// [`Self::translate_formatted`] with the language pair in the prefix key, so a change of
  /// direction can never reuse the previous direction's KV.
  fn translate_formatted_for(
    &self,
    source: Option<&str>,
    target: &str,
    prompt: &FormattedPrompt,
    max_new: usize,
  ) -> Result<String> {
    let key = self.prefix_key(source, target, &client_scope());
    self.translate_prompt_with_prefix(Some(&key), prompt, max_new)
  }

  fn encode_prompt(&self, prompt: &FormattedPrompt) -> Vec<u32> {
    self.family.encode_prompt(prompt)
  }

  /// [`Engine::translate_prompt`], reusing the KV prefix `key` identifies across calls.
  pub(crate) fn translate_prompt_with_prefix(
    &self,
    key: Option<&prefix::PrefixKey>,
    prompt: &FormattedPrompt,
    max_new: usize,
  ) -> Result<String> {
    let ids = self.encode_prompt(prompt);
    let cols = self.geom.max_pos.min(MAX_CTX);
    if ids.len() + 1 >= cols {
      bail!("translation prompt ({} tokens) exceeds context limit ({cols})", ids.len());
    }
    let limit = max_new.min(cols - ids.len());
    // `Qwen35` mixes Gated DeltaNet recurrence into its state: its cache is not an append-only
    // KV prefix, so it always runs from token 0. Dense supports prefix reuse on both GPU and CPU;
    // Gemma 3 and Gemma 4 support it on GPU.
    let key = if prefix_reuse_supported(matches!(self.backend, DeviceBackend::Gpu(_)), &self.family)
    {
      key
    } else {
      None
    };
    let out_ids = match &self.backend {
      DeviceBackend::Gpu(g) => self.run_gpu(&g.0, &g.1, &ids, limit, key)?,
      DeviceBackend::Cpu(on) => self.run_cpu(on, &ids, limit, key),
      DeviceBackend::Ane(..) => bail!("translator does not run on ANE"),
    };
    Ok(self.family.decode(&out_ids).trim().to_string())
  }

  /// Translates independent prompts together on GPU when supported; falls back to sequential
  /// [`Self::translate_prompt`] on CPU or when batched decode is unavailable.
  pub(crate) fn translate_batch_prompts(
    &self,
    prompts: &[&str],
    max_new: usize,
  ) -> Result<Vec<String>> {
    let owned: Vec<FormattedPrompt> =
      prompts.iter().map(|&p| FormattedPrompt::Single(p.to_owned())).collect();
    let capped: Vec<(&FormattedPrompt, usize)> = owned.iter().map(|p| (p, max_new)).collect();
    self.translate_batch_prompts_capped(&capped)
  }

  fn encode_batch_prompts(
    &self,
    prompts: &[(&FormattedPrompt, usize)],
    cols: usize,
  ) -> Result<Vec<(Vec<u32>, usize)>> {
    let mut items = Vec::with_capacity(prompts.len());
    for (p, cap) in prompts {
      let ids = self.encode_prompt(p);
      if ids.len() + 1 >= cols {
        bail!("translation prompt ({} tokens) exceeds context limit ({cols})", ids.len());
      }
      items.push((ids, *cap));
    }
    Ok(items)
  }

  /// Translates independent `(prompt, max_new)` pairs, batching on GPU when supported.
  pub(crate) fn translate_batch_prompts_capped(
    &self,
    prompts: &[(&FormattedPrompt, usize)],
  ) -> Result<Vec<String>> {
    if prompts.is_empty() {
      return Ok(Vec::new());
    }
    if prompts.len() == 1 {
      return Ok(vec![self.translate_formatted(prompts[0].0, prompts[0].1)?]);
    }
    if let DeviceBackend::Gpu(g) = &self.backend {
      match &g.1 {
        OnGpu::Qwen35(lm) => {
          let cols = self.geom.max_pos.min(MAX_CTX);
          let items = self.encode_batch_prompts(prompts, cols)?;
          // `generate_batch_stream` schedules longest-first itself and returns caller order.
          let refs: Vec<&[u32]> = items.iter().map(|(ids, _)| ids.as_slice()).collect();
          let caps: Vec<usize> =
            items.iter().map(|(ids, cap)| (*cap).min(cols.saturating_sub(ids.len() + 1))).collect();
          let outs = lm.generate_batch_stream(
            &g.0,
            &refs,
            &caps,
            32,
            |id| self.family.is_stop(id),
            self.rope(),
          )?;
          return Ok(outs.iter().map(|ids| self.family.decode(ids).trim().to_string()).collect());
        }
        OnGpu::Dense(lm) => {
          // The batched step handles a model with or without learned Q/K head norms (the kernel
          // skips them and rotates interleaved pairs); the Q8_0 KV pack needs hd %32 == 0.
          if prompts.len() >= 2
            && self.geom.head_dim.is_multiple_of(32)
            && self.geom.head_dim <= 128
          {
            return self.translate_dense_batched(&g.0, lm, prompts);
          }
        }
        OnGpu::Gemma3(lm) => {
          let cols = self.geom.max_pos.min(MAX_CTX);
          let items = self.encode_batch_prompts(prompts, cols)?;
          let refs: Vec<&[u32]> = items.iter().map(|(ids, _)| ids.as_slice()).collect();
          let caps: Vec<usize> = items.iter().map(|(_, cap)| *cap).collect();
          let lanes = dense_batch_lanes(&self.geom, items.len());
          let outs = lm.generate_batch_stream(
            &g.0,
            &refs,
            &caps,
            lanes,
            |id| self.family.is_stop(id),
            self.rope(),
          )?;
          return Ok(outs.iter().map(|ids| self.family.decode(ids).trim().to_string()).collect());
        }
        OnGpu::Gemma4(lm) => {
          let cols = self.geom.max_pos.min(MAX_CTX);
          let items = self.encode_batch_prompts(prompts, cols)?;
          let lanes = dense_batch_lanes(&self.geom, items.len());
          let refs: Vec<&[u32]> = items.iter().map(|(ids, _)| ids.as_slice()).collect();
          let caps: Vec<usize> = items.iter().map(|(_, cap)| *cap).collect();
          let outs =
            lm.generate_batch_stream(&g.0, &refs, &caps, lanes, |id| self.family.is_stop(id))?;
          return Ok(
            outs.into_iter().map(|ids| self.family.decode(&ids).trim().to_string()).collect(),
          );
        }
      }
    }
    prompts.iter().map(|(p, cap)| self.translate_formatted(p, *cap)).collect()
  }

  fn translate_dense_batched(
    &self,
    gpu: &Gpu,
    lm: &GpuLm,
    prompts: &[(&FormattedPrompt, usize)],
  ) -> Result<Vec<String>> {
    let cols = self.geom.max_pos.min(MAX_CTX);
    let items = self.encode_batch_prompts(prompts, cols)?;
    let lanes = dense_batch_lanes(&self.geom, items.len());
    let keys: Vec<usize> = items.iter().map(|(ids, _)| ids.len()).collect();
    let order: Vec<usize> = lanes::plan_lpt(&keys, lanes).into_iter().flatten().collect();
    let max_prompt_all = items.iter().map(|(ids, _)| ids.len()).max().unwrap_or(1);
    let max_need = items
      .iter()
      .map(|(ids, cap)| ids.len() + (*cap).min(cols.saturating_sub(ids.len() + 1)))
      .max()
      .unwrap_or(1);
    let buf_cols = max_need.min(cols);
    let bufs = lm.batch_buffers_q8(gpu, max_prompt_all, buf_cols, lanes, self.rope());
    let width = lm.logits_width();
    let vocab = self.geom.vocab_size;

    let mut out: Vec<Vec<u32>> = vec![Vec::new(); items.len()];
    let mut slots: Vec<Option<lanes::ActiveLane>> = vec![None; lanes];
    let mut next_order = 0usize;

    let prefill_id_buf = gpu.buffer(max_prompt_all.max(1));
    let prefill_read = gpu.readback(1);
    let mut pre_groups = Groups::new();
    let mut bits_buf = Vec::with_capacity(max_prompt_all);
    let mut prefill_one = |lane: usize, ids: &[u32]| -> Result<()> {
      let last_slot = ids.len() - 1;
      bits_buf.clear();
      bits_buf.extend(ids[..last_slot].iter().map(|&id| f32::from_bits(id)));
      if bits_buf.is_empty() {
        bits_buf.push(0.0);
      }
      gpu.write(&prefill_id_buf, &bits_buf);
      gpu.run(&mut pre_groups, &prefill_id_buf, &prefill_read, 1, |pass| {
        if last_slot > 0 {
          lm.record_embed(pass, &bufs, (&prefill_id_buf, 0), last_slot, 0);
          lm.record_rows_at(pass, &bufs, last_slot, 0, lane);
        }
      })?;
      Ok(())
    };

    for (lane, slot) in slots.iter_mut().enumerate() {
      while next_order < order.len() {
        let oi = order[next_order];
        next_order += 1;
        let ids = &items[oi].0;
        let Some(&last_tok) = ids.last() else {
          continue;
        };
        let limit = items[oi].1.min(buf_cols.saturating_sub(ids.len()));
        if limit == 0 {
          continue;
        }
        prefill_one(lane, ids)?;
        *slot = Some(lanes::ActiveLane { item: oi, cur_tok: last_tok, pos: ids.len() - 1, limit });
        break;
      }
    }

    const AHEAD: usize = 4;
    let out_bufs = [gpu.buffer((AHEAD + 1) * lanes), gpu.buffer((AHEAD + 1) * lanes)];
    let pos_bufs = [gpu.buffer(lanes), gpu.buffer(lanes)];
    let read_buf = gpu.readback((AHEAD + 1) * lanes);
    let mut fresh_groups = [Groups::new(), Groups::new()];
    let mut spec_groups = [Groups::new(), Groups::new()];
    let mut tok_bits = vec![0.0f32; lanes];
    let mut pos_bits = vec![0.0f32; lanes];
    let mut ping = 0usize;

    let batch_len =
      |slots: &[Option<lanes::ActiveLane>], out: &[Vec<u32>], after: usize| -> usize {
        slots
          .iter()
          .filter_map(|&s| s)
          .map(|st| st.limit.saturating_sub(out[st.item].len() + after))
          .min()
          .map_or(0, |m| AHEAD.min(m))
      };

    struct Pending {
      rec: crate::gpu::Recorded,
      n: usize,
      max_pos: usize,
      map: lanes::LaneMap,
      ping: usize,
    }
    let mut pending: Option<Pending> = None;

    while let Some(cur_map) = lanes::LaneMap::from_slots(&slots).filter(|m| !m.is_empty()) {
      let (rec, cur_n, rec_map, cur_ping) = if let Some(p) = pending.take() {
        (p.rec, p.n, p.map, p.ping)
      } else {
        let n = batch_len(&slots, &out, 0);
        if n == 0 {
          break;
        }
        let mut active_lanes = [0usize; 8];
        let mut max_pos = 0usize;
        for (lane, &slot) in slots.iter().enumerate() {
          match slot {
            Some(st) => {
              pos_bits[lane] = f32::from_bits(st.pos as u32);
              max_pos = max_pos.max(st.pos);
            }
            None => pos_bits[lane] = 0.0,
          }
        }
        for (ci, &lane) in cur_map.as_slice().iter().enumerate() {
          let lane = lane as usize;
          active_lanes[ci] = lane;
          if let Some(st) = slots[lane] {
            tok_bits[ci] = f32::from_bits(st.cur_tok);
          }
        }
        let na = cur_map.len();
        let compact_mask = cur_map.compact_mask();
        let rec_mask = cur_map.physical_mask();
        gpu.write(&out_bufs[ping], &tok_bits[..na]);
        gpu.write(&pos_bufs[ping], &pos_bits);
        let rec =
          gpu.record(&mut fresh_groups[ping], &out_bufs[ping], &read_buf, (n + 1) * na, |pass| {
            for k in 0..n {
              lm.record_batch_step_fast(
                pass,
                &bufs,
                &active_lanes[..na],
                (&out_bufs[ping], k * na),
                &pos_bufs[ping],
                max_pos + k,
              );
              pass.q35_argmax_b(
                &bufs.logits,
                &bufs.arg_scratch,
                &out_bufs[ping],
                na,
                vocab,
                width,
                (k + 1) * na,
                compact_mask,
              );
              pass.q35_inc_pos(&pos_bufs[ping], lanes, rec_mask);
            }
          });
        (rec, n, cur_map, ping)
      };

      let na = rec_map.len();
      let compact_mask = rec_map.compact_mask();
      let rec_mask = rec_map.physical_mask();
      let mut active_lanes = [0usize; 8];
      for (ci, &lane) in rec_map.as_slice().iter().enumerate() {
        active_lanes[ci] = lane as usize;
      }
      let mut next: Option<Pending> = None;
      let got = gpu.finish(rec, &read_buf, || {
        let next_n = batch_len(&slots, &out, cur_n);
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
        if next_max_pos + next_n >= bufs.cols {
          return;
        }
        let next_ping = 1 - cur_ping;
        gpu.write(&pos_bufs[next_ping], &pos_bits);
        let rec2 = gpu.record(
          &mut spec_groups[next_ping],
          &out_bufs[next_ping],
          &read_buf,
          (next_n + 1) * na,
          |pass| {
            pass.q35_copy_u32(&out_bufs[cur_ping], cur_n * na, &out_bufs[next_ping], 0, na);
            for k in 0..next_n {
              lm.record_batch_step_fast(
                pass,
                &bufs,
                &active_lanes[..na],
                (&out_bufs[next_ping], k * na),
                &pos_bufs[next_ping],
                next_max_pos + k,
              );
              pass.q35_argmax_b(
                &bufs.logits,
                &bufs.arg_scratch,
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
          map: rec_map,
          ping: next_ping,
        });
      })?;

      let mut stopped = false;
      for (ci, &lane) in rec_map.as_slice().iter().enumerate() {
        let lane = lane as usize;
        let Some(mut st) = slots[lane].take() else { continue };
        let mut keep_lane = true;
        for s in 0..cur_n {
          let token = got[(s + 1) * na + ci].to_bits();
          let prev_len = out[st.item].len();
          let keep =
            lanes::accept_token(&mut out[st.item], token, st.limit, |id| self.family.is_stop(id));
          if out[st.item].len() > prev_len
            && let Some(trim_to) = lanes::repeat_loop_trim(&out[st.item], 4, 12, 4)
          {
            out[st.item].truncate(trim_to);
            stopped = true;
            keep_lane = false;
            break;
          }
          if !keep {
            stopped = true;
            keep_lane = false;
            break;
          }
          st.cur_tok = token;
          st.pos += 1;
        }
        if keep_lane {
          slots[lane] = Some(st);
        }
      }

      // Refill free slots (LPT queue).
      let mut refilled = false;
      for (lane, slot) in slots.iter_mut().enumerate() {
        if slot.is_some() {
          continue;
        }
        while next_order < order.len() {
          let oi = order[next_order];
          next_order += 1;
          let ids = &items[oi].0;
          let Some(&last_tok) = ids.last() else {
            continue;
          };
          let limit = items[oi].1.min(buf_cols.saturating_sub(ids.len()));
          if limit == 0 {
            continue;
          }
          prefill_one(lane, ids)?;
          *slot =
            Some(lanes::ActiveLane { item: oi, cur_tok: last_tok, pos: ids.len() - 1, limit });
          refilled = true;
          break;
        }
      }

      let now = batch_len(&slots, &out, 0);
      if let Some(nr) = next {
        let max_pos2 = slots.iter().filter_map(|&s| s).map(|st| st.pos).max().unwrap_or(0);
        if !stopped
          && !refilled
          && lanes::active_mask(&slots) == nr.map.physical_mask()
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

    Ok(out.into_iter().map(|ids| self.family.decode(&ids).trim().to_string()).collect())
  }

  fn run_cpu(
    &self,
    on: &OnCpu,
    prompt: &[u32],
    max_new: usize,
    key: Option<&prefix::PrefixKey>,
  ) -> Vec<u32> {
    match on {
      // Gated DeltaNet keeps recurrent state, not an append-only KV cache: no prefix reuse.
      OnCpu::Qwen35(lm) => lm.generate(prompt, max_new, self.rope()),
      OnCpu::Gemma3(lm) => lm.generate(prompt, max_new, self.rope()),
      OnCpu::Gemma4(lm) => lm.generate(prompt, max_new),
      OnCpu::Dense(lm) => {
        let prefill = prompt.len();
        let last_slot = prefill - 1;
        // Without a key the run is independent: leave the session's cache untouched.
        let mut state = key.map(|_| self.prefix_state());
        let plan = match (state.as_ref(), key) {
          (Some(s), Some(k)) => s.session.plan(k, prompt),
          _ => prefix::PrefixReusePlan::default(),
        };
        // The final position is always computed fresh, since its logits depend on its token.
        let mut reuse = plan.prefill_from.min(last_slot);
        // `Cache::ensure` grows it, so only the reused positions must already be stored.
        let cached = state.as_mut().and_then(|s| s.cpu_dense.take());
        let mut cache = match cached {
          Some(c) if reuse == 0 || c.cols() >= reuse => c,
          _ => {
            reuse = 0;
            lm.cache(prefill + max_new)
          }
        };
        if let Some(s) = state.as_mut() {
          // Only the exact common prefix stays valid: the suffix is rewritten now, and a cache
          // that could not be reused leaves nothing behind.
          s.session.rollback(reuse);
        }
        let mut scratch = lm.scratch();
        let mut out = Vec::new();
        if prefill - 1 > reuse {
          let x = lm.embed(&prompt[reuse..last_slot]);
          lm.rows(&mut cache, x, reuse, self.rope(), false);
        }
        let mut next =
          lm.step_argmax(&mut cache, &mut scratch, prompt[last_slot], last_slot, self.rope());
        for step in 0..max_new {
          if self.family.is_stop(next) {
            break;
          }
          out.push(next);
          if step + 1 == max_new {
            break;
          }
          next = lm.step_argmax(&mut cache, &mut scratch, next, prefill + step, self.rope());
        }
        if let Some(s) = state.as_mut() {
          if let Some(k) = key {
            s.session.commit(k.clone(), prompt);
          }
          s.cpu_dense = Some(cache);
        }
        out
      }
    }
  }

  fn run_gpu(
    &self,
    gpu: &Gpu,
    on: &OnGpu,
    prompt: &[u32],
    max_new: usize,
    key: Option<&prefix::PrefixKey>,
  ) -> Result<Vec<u32>> {
    let prefill = prompt.len();
    let cols = (prefill + max_new).min(self.geom.max_pos.min(MAX_CTX));
    let limit = max_new.min(cols.saturating_sub(prefill));
    if prefill == 0 || limit == 0 {
      return Ok(Vec::new());
    }
    let cap = prefill + limit + 1;
    let id_buf: Buffer = gpu.buffer(cap);
    let read_buf: Buffer = gpu.readback(cap);
    let mut bits: Vec<f32> = prompt.iter().map(|&id| f32::from_bits(id)).collect();
    bits.resize(cap, 0.0);
    gpu.write(&id_buf, &bits);

    let last_slot = prefill - 1;
    let vocab = self.geom.vocab_size;
    let mut pre_groups = Groups::new();
    let mut step_groups = Groups::new();
    let mut out = Vec::with_capacity(limit);
    let push_batch = |out: &mut Vec<u32>, vals: &[f32]| -> bool {
      for &val in vals {
        let id = val.to_bits();
        if self.family.is_stop(id) {
          return true;
        }
        out.push(id);
      }
      false
    };

    let decode = |record_pre: &dyn Fn(&mut Pass),
                  record_step: &dyn Fn(&mut Pass, usize)|
     -> Result<Vec<u32>> {
      let n0 = AHEAD.min(limit);
      let got = gpu.run(&mut pre_groups, &id_buf, &read_buf, last_slot + n0 + 1, |pass| {
        if last_slot > 0 {
          record_pre(pass);
        }
        for i in 0..n0 {
          record_step(pass, last_slot + i);
        }
      })?;
      if push_batch(&mut out, &got[last_slot + 1..]) || out.len() >= limit {
        return Ok(out);
      }

      let step_batch = |off: usize| AHEAD.min(limit - off);
      let mut cur_off = out.len();
      let mut cur_n = step_batch(cur_off);
      let mut rec =
        gpu.record(&mut step_groups, &id_buf, &read_buf, last_slot + cur_off + cur_n + 1, |pass| {
          for i in 0..cur_n {
            record_step(pass, last_slot + cur_off + i);
          }
        });
      loop {
        let next_off = cur_off + cur_n;
        let next_n = step_batch(next_off);
        let mut next_rec = None;
        let got = gpu.finish(rec, &read_buf, || {
          if next_n > 0 {
            next_rec = Some(gpu.record(
              &mut step_groups,
              &id_buf,
              &read_buf,
              last_slot + next_off + next_n + 1,
              |pass| {
                for i in 0..next_n {
                  record_step(pass, last_slot + next_off + i);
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
    };

    match on {
      OnGpu::Dense(lm) => {
        // Without a key the run is independent: leave the session's buffers untouched.
        let mut state = key.map(|_| self.prefix_state());
        let plan = match (state.as_ref(), key) {
          (Some(s), Some(k)) => s.session.plan(k, prompt),
          _ => prefix::PrefixReusePlan::default(),
        };
        // The final position is always computed fresh, since its logits depend on its token.
        let mut reuse = plan.prefill_from.min(last_slot);
        // `Buffers` are reusable only while they still cover this call: `x`, `y`, `qkv`, ... are
        // sized from the `rows` given at creation and the KV cache from `cols`, so reusing a
        // smaller one would write out of bounds. Dropping it also drops its KV, so no prefix is
        // reused then: the run starts at token 0.
        let cached = state.as_mut().and_then(|s| s.gpu_dense.take());
        let bufs: GpuBuffers = match cached {
          Some(b) if b.rows >= (last_slot - reuse).max(1) && b.cols >= prefill + limit => b,
          _ => {
            reuse = 0;
            lm.buffers(gpu, prefill.max(1), cols, self.rope())
          }
        };
        if let Some(s) = state.as_mut() {
          // Only the exact common prefix stays valid: the suffix is rewritten now, and a buffer
          // set that could not be reused leaves nothing behind.
          s.session.rollback(reuse);
        }
        let prefill_rows = last_slot - reuse;
        let out = decode(
          &|pass| {
            if prefill_rows > 0 {
              lm.record_embed(pass, &bufs, (&id_buf, reuse), prefill_rows, 0);
              lm.record_rows(pass, &bufs, prefill_rows, reuse);
            }
          },
          &|pass, slot| {
            lm.record_step(pass, &bufs, (&id_buf, slot), slot);
            pass.argmax(&bufs.logits, (&id_buf, slot + 1), vocab);
          },
        );
        if let Some(s) = state.as_mut() {
          match &out {
            Ok(_) => {
              if let Some(k) = key {
                s.session.commit(k.clone(), prompt);
              }
              // A failed run may leave partial rows in the cache, so keep it only on success.
              s.gpu_dense = Some(bufs);
            }
            Err(_) => s.session.clear(),
          }
        }
        out
      }
      // Gated DeltaNet keeps recurrent state, not an append-only KV cache: no prefix reuse.
      OnGpu::Qwen35(lm) => {
        let bufs = lm.buffers(gpu, prefill.max(1), cols, self.rope());
        decode(
          &|pass| {
            lm.record_embed(pass, &bufs, (&id_buf, 0), last_slot, 0);
            lm.record_rows(pass, &bufs, last_slot, 0);
          },
          &|pass, slot| {
            lm.record_step(pass, &bufs, (&id_buf, slot), slot);
            pass.argmax(&bufs.logits, (&id_buf, slot + 1), vocab);
          },
        )
      }
      // Sliding-window KV is an append-only cache: older rows stay valid while attention masks
      // each layer's window, so exact common-prefix reuse works the same as `OnGpu::Dense`. Always
      // lock `prefix_state()` so keyless calls keep reusing buffers and clear stale prefix state.
      OnGpu::Gemma3(lm) => {
        let mut state = self.prefix_state();
        let plan = match key {
          Some(k) => state.session.plan(k, prompt),
          None => prefix::PrefixReusePlan::default(),
        };
        let mut reuse = plan.prefill_from.min(last_slot);
        let cached = state.gpu_gemma3.take();
        let bufs = match cached {
          Some(b) if b.rows >= (last_slot - reuse).max(1) && b.cols >= prefill + limit => b,
          _ => {
            reuse = 0;
            lm.buffers(gpu, prefill.max(1), cols, self.rope())
          }
        };
        state.session.rollback(reuse);
        let prefill_rows = last_slot - reuse;
        let out = decode(
          &|pass| {
            if prefill_rows > 0 {
              lm.record_embed(pass, &bufs, (&id_buf, reuse), prefill_rows, 0);
              lm.record_rows(pass, &bufs, prefill_rows, reuse);
            }
          },
          &|pass, slot| {
            lm.record_step(pass, &bufs, (&id_buf, slot), slot);
            pass.argmax(&bufs.logits, (&id_buf, slot + 1), vocab);
          },
        );
        match (&out, key) {
          (Ok(_), Some(k)) => state.session.commit(k.clone(), prompt),
          _ => state.session.clear(),
        }
        // A failed run may leave partial rows in the cache, but `clear()` prevents reading them:
        // keep the buffers either way.
        state.gpu_gemma3 = Some(bufs);
        out
      }
      // Sliding-window KV is append-only; lock `prefix_state()` before `lm.cache` so even a
      // direction-less call clears stale session bookkeeping when it overwrites the shared cache.
      OnGpu::Gemma4(lm) => {
        let mut state = self.prefix_state();
        let plan = match key {
          Some(k) => state.session.plan(k, prompt),
          None => prefix::PrefixReusePlan::default(),
        };
        let requested_reuse = plan.prefill_from.min(last_slot);
        let (mut guard, reused) =
          lm.cache_reused(gpu, (last_slot - requested_reuse).max(1), prefill.max(1), cols);
        let reuse = if reused { requested_reuse } else { 0 };
        state.session.rollback(reuse);
        let gemma4::GpuCache { buffers, pre_groups, step_groups, ple } = guard.as_mut().unwrap();
        let bufs: &gemma4::GpuBuffers = buffers;
        let run = (|| -> Result<Vec<u32>> {
          let mut tokens = Vec::with_capacity(limit);
          let prefill_rows = last_slot - reuse;
          if prefill_rows > 0 {
            lm.fill_ple_tok(gpu, bufs, &prompt[reuse..last_slot], ple);
            let _ = gpu.run(pre_groups, &id_buf, &read_buf, 1, |pass| {
              lm.record_rows(pass, bufs, (&id_buf, reuse), prefill_rows, reuse);
            })?;
          }
          let mut cur = prompt[last_slot];
          for i in 0..limit {
            let slot = last_slot + i;
            lm.fill_ple_tok(gpu, bufs, &[cur], ple);
            let got = gpu.run(step_groups, &id_buf, &read_buf, slot + 2, |pass| {
              lm.record_step(pass, bufs, (&id_buf, slot), slot);
              pass.argmax(&bufs.logits, (&id_buf, slot + 1), vocab);
            })?;
            let next = got[slot + 1].to_bits();
            if self.family.is_stop(next) {
              break;
            }
            tokens.push(next);
            cur = next;
          }
          Ok(tokens)
        })();
        match (&run, key) {
          (Ok(_), Some(k)) => state.session.commit(k.clone(), prompt),
          _ => state.session.clear(),
        }
        run
      }
    }
  }
}

/// The prompt template a model family uses, part of a [`prefix::PrefixKey`].
fn template_id(arch: Arch) -> &'static str {
  match arch {
    Arch::HunyuanDense => "hunyuan-dense-chat",
    Arch::Qwen3 => "qwen3-chat",
    Arch::Qwen35 => "qwen35-inst-trans",
    Arch::Gemma3 => "gemma3-chat",
    Arch::Gemma4 => "gemma4-subtitle-chat",
    Arch::Llama => "riva-chat",
  }
}

/// The model's identity in a [`prefix::PrefixKey`]: the family and the geometry that shapes its
/// KV, so a differently sized model never shares a prefix.
fn model_id(geom: &ModelGeom, arch: Arch) -> String {
  format!(
    "wavo-translate/{arch:?}/{}L/{}H/{}KV/{}D/{}V",
    geom.layers, geom.heads, geom.kv_heads, geom.head_dim, geom.vocab_size
  )
}

/// A per-cue generation cap that keeps short subtitle lines from stalling a batch.
fn cue_max_new(source_text: &str, max_new: usize) -> usize {
  if max_new < 64 {
    return max_new;
  }
  let src_tokens = estimate_src_tokens(source_text);
  (src_tokens.saturating_mul(3) + 48).clamp(64, max_new)
}

fn estimate_src_tokens(text: &str) -> usize {
  let mut n = 0usize;
  for tok in text.split_whitespace() {
    let mut cjk = 0usize;
    let mut non_cjk = 0usize;
    for c in tok.chars() {
      if is_cjk(c) {
        cjk += 1;
      } else {
        non_cjk += 1;
      }
    }
    n += cjk + non_cjk.div_ceil(4).max(usize::from(non_cjk > 0));
  }
  n.max(1)
}

/// Max concurrent dense decode lanes for a batched translation.
fn dense_batch_lanes(geom: &ModelGeom, prompts: usize) -> usize {
  let max = if geom.hidden >= 2560 { 4 } else { 8 };
  prompts.min(max).max(1)
}

static NEXT_CLIENT_SCOPE: AtomicU64 = AtomicU64::new(1);

thread_local! {
  /// The client scope of this thread's translations, part of a [`prefix::PrefixKey`].
  ///
  /// One thread is one client here: `serve` handles each connection on its own thread, so two
  /// clients never share a cached prefix, while a CLI's consecutive cues run on one thread and
  /// reuse theirs. Ids come from a counter and are never reused, so a later thread can never
  /// read an earlier client's KV; an empty scope would disable reuse entirely.
  static CLIENT_SCOPE: String = {
    let n = NEXT_CLIENT_SCOPE.fetch_add(1, Ordering::Relaxed);
    format!("thread-{n}")
  };
}

fn prefix_reuse_supported(is_gpu: bool, family: &FamilyTok) -> bool {
  matches!(
    (is_gpu, family),
    (_, FamilyTok::Dense(..)) | (true, FamilyTok::Gemma3(..) | FamilyTok::Gemma4(..))
  )
}

fn client_scope() -> String {
  // During thread teardown the scope is already gone; an empty scope disables reuse, never
  // panics.
  CLIENT_SCOPE.try_with(Clone::clone).unwrap_or_default()
}

fn prefix_key_for(
  geom: &ModelGeom,
  arch: Arch,
  device: &Device,
  source_lang: Option<&str>,
  target_lang: &str,
  client_scope: &str,
) -> prefix::PrefixKey {
  prefix::PrefixKey {
    model_id: model_id(geom, arch),
    adapter_digest: None, // `Engine` holds no adapter.
    template_id: template_id(arch).into(),
    source_lang: source_lang.map(str::to_owned),
    target_lang: target_lang.to_owned(),
    backend: format!("{:?}", device.api),
    precision: "f16".into(), // The KV cache is F16 on the GPU and the CPU.
    client_scope: client_scope.to_owned(),
  }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod client_scope_tests {
  use super::client_scope;

  #[test]
  fn client_scope_is_stable_per_thread_and_distinct_across_threads() {
    let here = client_scope();
    assert_eq!(here, client_scope());
    assert!(!here.is_empty());
    let other = std::thread::spawn(client_scope).join().unwrap();
    assert_ne!(here, other);
  }
}
