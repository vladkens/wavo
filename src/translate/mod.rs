// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Offline text-to-text translation on local GGUF models (`Hy-MT3-1.8B` / `Hy-MT2-1.8B`,
//! `Qwen3`, `Index-Translate-2B` / `qwen35` hybrid Gated DeltaNet + gated full attention, and
//! `TranslateGemma-4B` / `gemma3` with alternating sliding-window and global attention).

#![allow(dead_code)]

pub(crate) mod adapter_cache;
pub(crate) mod batch;
pub(crate) mod dialogue;
pub(crate) mod gemma3;
pub(crate) mod gemma4;
#[cfg(test)]
mod goldens;
pub(crate) mod prefix;
pub(crate) mod qwen35;
pub(crate) mod sampler;
pub(crate) mod tekken;

use std::path::Path;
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
/// Supports `Index-Translate-2B` (`qwen35`), `Hy-MT3-1.8B` (`hunyuan-dense`), and
/// `Qwen3-4B-Instruct-2507` (`qwen3`) GGUF models with F32, F16, or Q8_0 weights. Load once with
/// [`Translator::load`] or [`Translator::load_with`], then call [`Translator::translate`] or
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
    let target = options.target.trim();
    if target.is_empty() {
      bail!("translation target language must not be empty");
    }
    let max_new = if options.max_tokens == 0 { DEFAULT_MAX_TOKENS } else { options.max_tokens };
    let prompt = self.format_prompt_for(text, options, target);
    self.0.translate_prompt(&prompt, max_new)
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
    if texts.is_empty() {
      return Ok(Vec::new());
    }
    let mut out = vec![String::new(); texts.len()];
    let mut slots = Vec::with_capacity(texts.len());
    let mut prompts = Vec::with_capacity(texts.len());
    let mut caps = Vec::with_capacity(texts.len());
    let target = options.target.trim();
    let max_new = if options.max_tokens == 0 { DEFAULT_MAX_TOKENS } else { options.max_tokens };
    for (i, text) in texts.iter().enumerate() {
      if text.trim().is_empty() {
        continue;
      }
      if target.is_empty() {
        bail!("translation target language must not be empty");
      }
      slots.push(i);
      caps.push(cue_max_new(text, max_new));
      prompts.push(self.format_prompt_for(text, options, target));
    }
    if prompts.is_empty() {
      return Ok(out);
    }
    let items: Vec<(&str, usize)> = prompts.iter().map(String::as_str).zip(caps).collect();
    let translated = self.0.translate_batch_prompts_capped(&items)?;
    for (slot, text) in slots.into_iter().zip(translated) {
      out[slot] = text;
    }
    Ok(out)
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
    if items.is_empty() {
      return Ok(Vec::new());
    }
    let mut out = vec![String::new(); items.len()];
    let mut slots = Vec::with_capacity(items.len());
    let mut prompts = Vec::with_capacity(items.len());
    let mut caps = Vec::with_capacity(items.len());
    for (i, (text, options)) in items.iter().enumerate() {
      if text.trim().is_empty() {
        continue;
      }
      let target = options.target.trim();
      if target.is_empty() {
        bail!("translation target language must not be empty");
      }
      let item_max = if options.max_tokens == 0 { DEFAULT_MAX_TOKENS } else { options.max_tokens };
      caps.push(cue_max_new(text, item_max));
      slots.push(i);
      prompts.push(self.format_prompt_for(text, options, target));
    }
    if prompts.is_empty() {
      return Ok(out);
    }
    let pairs: Vec<(&str, usize)> = prompts.iter().map(String::as_str).zip(caps).collect();
    let translated = self.0.translate_batch_prompts_capped(&pairs)?;
    for (slot, text) in slots.into_iter().zip(translated) {
      out[slot] = text;
    }
    Ok(out)
  }

  fn format_prompt_for(&self, text: &str, options: &TranslateOptions, target: &str) -> String {
    match self.0.cfg.arch {
      Arch::Qwen35 => format_inst_trans(
        text,
        options.source.as_deref(),
        target,
        options.context.as_deref(),
        &options.glossary,
      ),
      Arch::HunyuanDense | Arch::Qwen3 | Arch::Gemma3 => format_prompt_with(
        text,
        options.source.as_deref().unwrap_or(""),
        target,
        options.context.as_deref(),
        &options.glossary,
      ),
      Arch::Gemma4 => gemma4::format_prompt(
        text,
        options.source.as_deref(),
        target,
        options.context.as_deref(),
        &options.glossary,
      ),
      Arch::Llama => format_riva(
        text,
        options.source.as_deref(),
        target,
        options.context.as_deref(),
        &options.glossary,
      ),
    }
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

#[derive(Clone, Debug)]
pub(crate) struct Config {
  pub arch: Arch,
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
  pub bos: Option<u32>,
  pub eos: u32,
  pub user: u32,
  pub assistant: u32,
  pub eot: Option<u32>,
  pub end_of_sentence: Option<u32>,
  pub think_start: Option<u32>,
  pub think_end: Option<u32>,
  /// Control tokens at or above this id are left out of the decoded text.
  pub special_from: u32,
  /// Control tokens below this id are left out of the decoded text (Tekken keeps its 1000
  /// control tokens at the bottom of the vocabulary).
  pub special_below: u32,
  pub qwen35: Option<qwen35::Config>,
  pub gemma3: Option<gemma3::Config>,
  pub gemma4: Option<gemma4::Config>,
}

impl Config {
  pub fn load(g: &Gguf) -> Result<Self> {
    let arch_str = g.get::<&str>("general.architecture")?;
    if arch_str == "gemma3" {
      let m = gemma3::Config::load(g)?;
      return Ok(Self {
        arch: Arch::Gemma3,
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
        bos: Some(m.bos),
        eos: m.eos,
        user: m.start_of_turn,
        assistant: m.end_of_turn,
        eot: Some(m.end_of_turn),
        end_of_sentence: None,
        think_start: None,
        think_end: None,
        special_from: 0,
        special_below: 0,
        qwen35: None,
        gemma3: Some(m),
        gemma4: None,
      });
    }
    if arch_str == "qwen35" {
      let q = qwen35::Config::load(g)?;
      return Ok(Self {
        arch: Arch::Qwen35,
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
        bos: None,
        eos: q.eos,
        user: q.im_start,
        assistant: q.im_end,
        eot: None,
        end_of_sentence: None,
        think_start: Some(q.think_start),
        think_end: Some(q.think_end),
        special_from: q.special_from,
        special_below: 0,
        qwen35: Some(q),
        gemma3: None,
        gemma4: None,
      });
    }
    if arch_str == gemma4::ARCH {
      let m = gemma4::Config::load(g)?;
      return Ok(Self {
        arch: Arch::Gemma4,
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
        bos: Some(m.bos),
        eos: m.eos,
        user: m.turn_start,
        assistant: m.turn_end,
        eot: None,
        end_of_sentence: None,
        think_start: None,
        think_end: None,
        special_from: 0,
        special_below: 0,
        qwen35: None,
        gemma3: None,
        gemma4: Some(m),
      });
    }
    let (arch, prefix, expected_pre): (Arch, &str, &[&str]) = match arch_str {
      "hunyuan-dense" => (Arch::HunyuanDense, "hunyuan-dense", &["hunyuan-dense", "hunyuan"]),
      "qwen3" => (Arch::Qwen3, "qwen3", &["qwen2"]),
      "llama" => (Arch::Llama, "llama", &["tekken"]),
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
    if arch == Arch::Llama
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
    let mut eos = g.get::<u32>("tokenizer.ggml.eos_token_id")?;
    let tok = Tokenizer::from_tokens(&tokens)?;
    let find = |piece: &str| {
      tok
        .find(piece)
        .map(|id| id as u32)
        .ok_or_else(|| crate::Error::Model(format!("{prefix} vocabulary lacks {piece:?}")))
    };
    let (mut think_start, mut think_end) = (None, None);
    let (bos, user, assistant, eot, end_of_sentence) = match arch {
      Arch::HunyuanDense => {
        let bos = g.get::<u32>("tokenizer.ggml.bos_token_id")?;
        if bos as usize >= vocab_size {
          bail!("{prefix} bos token out of vocab range ({vocab_size})");
        }
        if let Some(hy_user) = tok.find("<｜hy_User｜>").map(|id| id as u32) {
          (
            Some(bos),
            hy_user,
            find("<｜hy_Assistant｜>")?,
            tok.find("<｜hy_EOT｜>").map(|id| id as u32),
            tok.find("<｜hy_end▁of▁sentence｜>").map(|id| id as u32),
          )
        } else {
          // Hy-MT2-7B / Hy-MT3-7B template: `<|startoftext|>{prompt}<|extra_0|>`, stop `<|eos|>`.
          let start = tok.find("<|startoftext|>").map_or(bos, |id| id as u32);
          let extra0 = find("<|extra_0|>")?;
          if let Some(hy_eos) = tok.find("<|eos|>").map(|id| id as u32) {
            eos = hy_eos;
          }
          (Some(start), start, extra0, tok.find("<|endoftext|>").map(|id| id as u32), None)
        }
      }
      Arch::Qwen3 => {
        if g.get::<&str>("tokenizer.chat_template").is_ok_and(|t| t.contains("enable_thinking")) {
          think_start = tok.find("<think>").map(|id| id as u32);
          think_end = tok.find("</think>").map(|id| id as u32);
        }
        (
          None,
          find("<|im_start|>")?,
          find("<|im_end|>")?,
          tok.find("<|endoftext|>").map(|id| id as u32),
          None,
        )
      }
      Arch::Llama => {
        let bos = g.get::<u32>("tokenizer.ggml.bos_token_id")?;
        if bos as usize >= vocab_size {
          bail!("{prefix} bos token out of vocab range ({vocab_size})");
        }
        // The chat template wraps turns in the bos/eos control tags; no other token is a turn.
        (Some(bos), bos, bos, None, None)
      }
      Arch::Qwen35 | Arch::Gemma3 | Arch::Gemma4 => unreachable!(),
    };
    if eos as usize >= vocab_size {
      bail!("{prefix} eos token out of vocab range ({vocab_size})");
    }
    let special_from = match arch {
      Arch::HunyuanDense => 120_000,
      Arch::Qwen3 => 151_643,
      // Tekken's control tokens are at the bottom of the vocabulary, so none is at the top.
      Arch::Llama => vocab_size as u32,
      Arch::Qwen35 | Arch::Gemma3 | Arch::Gemma4 => unreachable!(),
    };
    // Tekken keeps its control tokens as a low contiguous range: everything below the last
    // non-normal token is a control token, and decode leaves those out.
    let special_below = match arch {
      Arch::Llama => {
        let types = g.array::<i32>("tokenizer.ggml.token_type")?;
        if types.len() != vocab_size {
          bail!(
            "{prefix} tokenizer.ggml.token_type has {} entries, vocabulary {vocab_size}",
            types.len()
          );
        }
        let below = types.iter().rposition(|&t| t != 1).map_or(0, |i| i as u32 + 1);
        if types[..below as usize].contains(&1) {
          bail!("{prefix} special tokens are not a low contiguous range of the vocabulary");
        }
        below
      }
      _ => 0,
    };
    Ok(Self {
      arch,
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
      bos,
      eos,
      user,
      assistant,
      eot,
      end_of_sentence,
      think_start,
      think_end,
      special_from,
      special_below,
      qwen35: None,
      gemma3: None,
      gemma4: None,
    })
  }

  fn lm_config(&self) -> LmConfig {
    LmConfig {
      d: self.hidden,
      heads: self.heads,
      kv_heads: self.kv_heads,
      hd: self.head_dim,
      layers: self.layers,
      d_ff: self.ffn,
      eps: self.rms_eps,
      rope_first: self.arch == Arch::HunyuanDense,
      qk_norm: self.arch != Arch::Llama,
    }
  }

  fn is_stop(&self, id: u32) -> bool {
    match self.arch {
      Arch::HunyuanDense => {
        id == self.eos || self.eot == Some(id) || self.end_of_sentence == Some(id)
      }
      Arch::Qwen3 | Arch::Qwen35 | Arch::Gemma3 => {
        id == self.eos || id == self.assistant || self.eot == Some(id)
      }
      Arch::Gemma4 => id == self.eos || id == self.assistant,
      Arch::Llama => id == self.eos,
    }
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
  for span in split_numbers(text) {
    if is_number_chunk(span) {
      out.push(span);
      continue;
    }
    for sub in split_cjk(span) {
      if is_cjk_chunk(sub) {
        out.push(sub);
      } else {
        split_word_punct_ws(sub, &mut out);
      }
    }
  }
  out
}

fn is_number_chunk(s: &str) -> bool {
  !s.is_empty() && s.chars().all(char::is_numeric)
}

fn is_cjk(c: char) -> bool {
  matches!(c, '\u{4e00}'..='\u{9fa5}' | '\u{3040}'..='\u{309f}' | '\u{30a0}'..='\u{30ff}')
}

fn is_cjk_chunk(s: &str) -> bool {
  !s.is_empty() && s.chars().all(is_cjk)
}

fn split_numbers(text: &str) -> Vec<&str> {
  let mut out = Vec::new();
  let mut chars = text.char_indices().peekable();
  let mut start = 0;
  let mut cur_end = 0;
  while let Some(&(i, c)) = chars.peek() {
    if c.is_numeric() {
      if cur_end > start {
        out.push(&text[start..cur_end]);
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
      start = num_end;
      cur_end = num_end;
    } else {
      chars.next();
      cur_end = i + c.len_utf8();
    }
  }
  if cur_end > start {
    out.push(&text[start..cur_end]);
  }
  out
}

fn split_cjk(text: &str) -> Vec<&str> {
  let mut out = Vec::new();
  let mut chars = text.char_indices().peekable();
  let mut start = 0;
  let mut cur_end = 0;
  while let Some(&(i, c)) = chars.peek() {
    if is_cjk(c) {
      if cur_end > start {
        out.push(&text[start..cur_end]);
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
      start = cjk_end;
      cur_end = cjk_end;
    } else {
      chars.next();
      cur_end = i + c.len_utf8();
    }
  }
  if cur_end > start {
    out.push(&text[start..cur_end]);
  }
  out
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

pub(crate) struct HunyuanTokenizer {
  tok: Tokenizer,
  merges: Merges,
  special_from: u32,
  special_below: u32,
  /// Control-token text the chat template emits, longest first, with its id (Tekken).
  special_marks: Vec<(&'static str, u32)>,
}

/// The prompt tokenizer of a loaded model: BPE for the dense families, SentencePiece unigram
/// for Gemma 3, and SentencePiece-alphabet BPE for Gemma 4.
enum Tok {
  Dense(HunyuanTokenizer),
  Gemma3(gemma3::Tokenizer),
  Gemma4(Box<gemma4::Tokenizer>),
}

impl Tok {
  fn load(
    g: &Gguf,
    arch: Arch,
    special_from: u32,
    special_below: u32,
    bos: Option<u32>,
    eos: u32,
  ) -> Result<Self> {
    match arch {
      Arch::Gemma3 => Ok(Tok::Gemma3(gemma3::Tokenizer::load(g)?)),
      Arch::Gemma4 => Ok(Tok::Gemma4(Box::new(gemma4::Tokenizer::load(g)?))),
      _ => Ok(Tok::Dense(HunyuanTokenizer::load(g, arch, special_from, special_below, bos, eos)?)),
    }
  }

  fn encode(&self, arch: Arch, text: &str) -> Vec<u32> {
    match self {
      Tok::Dense(t) => t.encode(arch, text),
      Tok::Gemma3(t) => t.encode(text),
      Tok::Gemma4(t) => t.encode(text),
    }
  }

  fn decode(&self, ids: &[u32]) -> String {
    match self {
      Tok::Dense(t) => t.decode(ids),
      Tok::Gemma3(t) => t.decode(ids),
      Tok::Gemma4(t) => t.decode(ids),
    }
  }
}

impl HunyuanTokenizer {
  pub fn load(
    g: &Gguf,
    arch: Arch,
    special_from: u32,
    special_below: u32,
    bos: Option<u32>,
    eos: u32,
  ) -> Result<Self> {
    let tokens = g.array::<&str>("tokenizer.ggml.tokens")?;
    let merges_raw = g.array::<&str>("tokenizer.ggml.merges")?;
    let tok = Tokenizer::from_tokens(&tokens)?;
    let merges = match arch {
      Arch::HunyuanDense => Merges::from_raw_partial(&tokens, &merges_raw)?,
      Arch::Qwen3 | Arch::Qwen35 | Arch::Llama => Merges::from_raw(&tokens, &merges_raw)?,
      Arch::Gemma3 | Arch::Gemma4 => unreachable!(),
    };
    // The turn tags the chat template writes are the control tokens bos and eos.
    let mut special_marks: Vec<(&'static str, u32)> = match arch {
      Arch::Llama => vec![("<s>", bos.unwrap_or(eos)), ("</s>", eos)],
      _ => Vec::new(),
    };
    special_marks.sort_by_key(|(m, _)| std::cmp::Reverse(m.len()));
    Ok(Self { tok, merges, special_from, special_below, special_marks })
  }

  pub fn encode(&self, arch: Arch, text: &str) -> Vec<u32> {
    match arch {
      Arch::HunyuanDense => {
        let mut out = Vec::new();
        for piece in hunyuan_pieces(text) {
          self.merges.encode_piece(piece, &mut out);
        }
        out
      }
      Arch::Qwen3 => self.merges.encode(text),
      Arch::Qwen35 => {
        let mut out = Vec::new();
        for piece in qwen35::qwen35_pieces(text) {
          self.merges.encode_piece(piece, &mut out);
        }
        out
      }
      Arch::Gemma3 | Arch::Gemma4 => unreachable!(),
      Arch::Llama => {
        let mut out = Vec::new();
        let mut rest = text;
        while let Some((at, mark, id)) = self
          .special_marks
          .iter()
          .filter_map(|&(m, id)| rest.find(m).map(|at| (at, m, id)))
          .min_by_key(|&(at, _, _)| at)
        {
          self.encode_tekken(&rest[..at], &mut out);
          out.push(id);
          rest = &rest[at + mark.len()..];
        }
        self.encode_tekken(rest, &mut out);
        out
      }
    }
  }

  fn encode_tekken(&self, text: &str, out: &mut Vec<u32>) {
    for piece in tekken::pieces(text) {
      self.merges.encode_piece(piece, out);
    }
  }

  pub fn decode(&self, ids: &[u32]) -> String {
    let mut bytes = Vec::new();
    for &id in ids {
      if id >= self.special_from || id < self.special_below {
        continue;
      }
      bytes.extend_from_slice(self.tok.bytes(id as usize));
    }
    String::from_utf8_lossy(&bytes).into_owned()
  }
}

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
pub(crate) fn format_riva(
  text: &str,
  source: Option<&str>,
  target: &str,
  context: Option<&str>,
  glossary: &[(String, String)],
) -> String {
  let mut system = match source.map(str::trim).filter(|s| !s.is_empty()) {
    Some(source) if !target.is_empty() => Some(format!(
      "You are an expert at translating text from {} to {}.",
      riva_lang_name(source),
      riva_lang_name(target)
    )),
    _ => None,
  };
  if !glossary.is_empty() {
    let terms = glossary
      .iter()
      .map(|(k, v)| format!("{} -> {}", k.trim(), v.trim()))
      .collect::<Vec<_>>()
      .join("; ");
    system
      .get_or_insert_with(String::new)
      .push_str(&format!("\nTerminology (use these translations): {terms}."));
  }
  let mut user = String::new();
  if let Some(ctx) = context.map(str::trim).filter(|c| !c.is_empty()) {
    user.push_str(ctx);
    user.push_str("\n\n");
  }
  user.push_str(text.trim());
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
  pub cfg: Config,
  tok: Tok,
  rope: Vec<f32>,
  prefix: Mutex<PrefixState>,
  backend: DeviceBackend<OnGpu, OnCpu>,
}

impl Engine {
  pub fn load(g: &Gguf, target: Target) -> Result<Self> {
    let cfg = Config::load(g)?;
    let max_ctx = cfg.max_pos.min(MAX_CTX);
    let rope = rope_table(cfg.rope_theta, cfg.rope_dim, max_ctx);
    let (tok_res, backend) = std::thread::scope(|s| {
      let arch = cfg.arch;
      let (special_from, special_below) = (cfg.special_from, cfg.special_below);
      let (bos, eos) = (cfg.bos, cfg.eos);
      let tok = s.spawn(move || Tok::load(g, arch, special_from, special_below, bos, eos));
      let backend = DeviceBackend::new(
        target,
        |gpu| match (&cfg.qwen35, &cfg.gemma3, &cfg.gemma4) {
          (_, _, Some(mcfg)) => {
            Ok(OnGpu::Gemma4(Box::new(gemma4::GpuModel::load(gpu, g, mcfg.clone())?)))
          }
          (_, Some(mcfg), _) => {
            Ok(OnGpu::Gemma3(Box::new(gemma3::GpuModel::load(gpu, g, mcfg.clone())?)))
          }
          (Some(qcfg), _, _) => {
            Ok(OnGpu::Qwen35(Box::new(qwen35::GpuModel::load(gpu, g, qcfg.clone())?)))
          }
          _ => Ok(OnGpu::Dense(Box::new(GpuLm::load_with_head(
            gpu,
            g,
            cfg.lm_config(),
            cfg.vocab_size,
            "token_embd.weight",
            Some("output.weight"),
            "output_norm.weight",
            lm_layer_name,
          )?))),
        },
        || match (&cfg.qwen35, &cfg.gemma3, &cfg.gemma4) {
          (_, _, Some(mcfg)) => Ok(OnCpu::Gemma4(gemma4::CpuModel::load(g, mcfg.clone())?)),
          (_, Some(mcfg), _) => {
            Ok(OnCpu::Gemma3(Box::new(gemma3::CpuModel::load(g, mcfg.clone())?)))
          }
          (Some(qcfg), _, _) => Ok(OnCpu::Qwen35(qwen35::CpuModel::load(g, qcfg.clone())?)),
          _ => Ok(OnCpu::Dense(CpuLm::load_with(
            g,
            cfg.lm_config(),
            cfg.vocab_size,
            "token_embd.weight",
            "output_norm.weight",
            lm_layer_name,
          )?)),
        },
      );
      (tok.join().unwrap(), backend)
    });
    // The KV cache is F16 on both the GPU and the CPU, so `element_bytes` is 2.
    let budget = prefix::KvBudget {
      layers: cfg.layers,
      max_tokens: max_ctx,
      kv_heads: cfg.kv_heads,
      head_dim: cfg.head_dim,
      element_bytes: 2,
    };
    let prefix = Mutex::new(PrefixState {
      session: prefix::SessionPrefix::new(budget),
      gpu_dense: None,
      gpu_gemma3: None,
      cpu_dense: None,
    });
    Ok(Self { cfg, tok: tok_res?, rope, prefix, backend: backend? })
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
    prefix_key_for(&self.cfg, self.device(), source_lang, target_lang, client_scope)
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
    self.translate_prompt(&prompt, max_new)
  }

  pub fn translate_prompt(&self, prompt: &str, max_new: usize) -> Result<String> {
    self.translate_prompt_with_prefix(None, prompt, max_new)
  }

  fn encode_prompt(&self, prompt: &str) -> Vec<u32> {
    let mut ids = Vec::with_capacity(prompt.len() + 16);
    match self.cfg.arch {
      Arch::HunyuanDense => {
        let bos = self.cfg.bos.unwrap();
        ids.push(bos);
        if self.cfg.user != bos {
          ids.push(self.cfg.user);
        }
        ids.extend(self.tok.encode(self.cfg.arch, prompt));
        ids.push(self.cfg.assistant);
      }
      Arch::Qwen3 => {
        ids.push(self.cfg.user); // <|im_start|>
        ids.extend(self.tok.encode(self.cfg.arch, "user\n"));
        ids.extend(self.tok.encode(self.cfg.arch, prompt));
        ids.push(self.cfg.assistant); // <|im_end|>
        ids.extend(self.tok.encode(self.cfg.arch, "\n"));
        ids.push(self.cfg.user); // <|im_start|>
        ids.extend(self.tok.encode(self.cfg.arch, "assistant\n"));
        if let (Some(ts), Some(te)) = (self.cfg.think_start, self.cfg.think_end) {
          ids.push(ts);
          ids.extend(self.tok.encode(self.cfg.arch, "\n\n"));
          ids.push(te);
          ids.extend(self.tok.encode(self.cfg.arch, "\n\n"));
        }
      }
      Arch::Qwen35 => {
        ids.push(self.cfg.user); // <|im_start|>
        ids.extend(self.tok.encode(self.cfg.arch, "user\n"));
        ids.extend(self.tok.encode(self.cfg.arch, prompt));
        ids.push(self.cfg.assistant); // <|im_end|>
        ids.extend(self.tok.encode(self.cfg.arch, "\n"));
        ids.push(self.cfg.user); // <|im_start|>
        ids.extend(self.tok.encode(self.cfg.arch, "assistant\n"));
        ids.push(self.cfg.think_start.unwrap()); // <think>
        ids.extend(self.tok.encode(self.cfg.arch, "\n\n"));
        ids.push(self.cfg.think_end.unwrap()); // </think>
        ids.extend(self.tok.encode(self.cfg.arch, "\n\n"));
      }
      Arch::Gemma3 => match &self.tok {
        Tok::Gemma3(t) => {
          ids.extend(t.encode_chat(
            prompt,
            self.cfg.bos.unwrap(),
            self.cfg.user,
            self.cfg.assistant,
          ));
        }
        _ => unreachable!(),
      },
      Arch::Gemma4 => match &self.tok {
        Tok::Gemma4(t) => {
          let cfg = self.cfg.gemma4.as_ref().expect("gemma4 config");
          ids = t.encode_chat(cfg, prompt);
        }
        _ => unreachable!(),
      },
      // The prompt already is the whole chat template, its turn tags included.
      Arch::Llama => ids.extend(self.tok.encode(self.cfg.arch, prompt)),
    }
    ids
  }

  /// [`Engine::translate_prompt`], reusing the KV prefix `key` identifies across calls.
  pub(crate) fn translate_prompt_with_prefix(
    &self,
    key: Option<&prefix::PrefixKey>,
    prompt: &str,
    max_new: usize,
  ) -> Result<String> {
    let ids = self.encode_prompt(prompt);
    let cols = self.cfg.max_pos.min(MAX_CTX);
    if ids.len() + 1 >= cols {
      bail!("translation prompt ({} tokens) exceeds context limit ({cols})", ids.len());
    }
    let limit = max_new.min(cols - ids.len());
    // `Qwen35` mixes Gated DeltaNet recurrence into its state: its cache is not an append-only
    // KV prefix, so a reused prefix would carry the wrong recurrent state. It always runs from
    // token 0 with fresh state, and its state is never stored. Gemma 3/4 run without prefix reuse
    // for now.
    let key =
      if matches!(self.cfg.arch, Arch::Qwen35 | Arch::Gemma3 | Arch::Gemma4) { None } else { key };
    let out_ids = match &self.backend {
      DeviceBackend::Gpu(g) => self.run_gpu(&g.0, &g.1, &ids, limit, key)?,
      DeviceBackend::Cpu(on) => self.run_cpu(on, &ids, limit, key),
      DeviceBackend::Ane(..) => bail!("translator does not run on ANE"),
    };
    Ok(self.tok.decode(&out_ids).trim().to_string())
  }

  /// Translates independent prompts together on GPU when supported; falls back to sequential
  /// [`Self::translate_prompt`] on CPU or when batched decode is unavailable.
  pub(crate) fn translate_batch_prompts(
    &self,
    prompts: &[&str],
    max_new: usize,
  ) -> Result<Vec<String>> {
    let capped: Vec<(&str, usize)> = prompts.iter().map(|&p| (p, max_new)).collect();
    self.translate_batch_prompts_capped(&capped)
  }

  /// Translates independent `(prompt, max_new)` pairs, batching on GPU when supported.
  pub(crate) fn translate_batch_prompts_capped(
    &self,
    prompts: &[(&str, usize)],
  ) -> Result<Vec<String>> {
    if prompts.is_empty() {
      return Ok(Vec::new());
    }
    if prompts.len() == 1 {
      return Ok(vec![self.translate_prompt(prompts[0].0, prompts[0].1)?]);
    }
    if let DeviceBackend::Gpu(g) = &self.backend {
      match &g.1 {
        OnGpu::Qwen35(lm) => {
          let cols = self.cfg.max_pos.min(MAX_CTX);
          let items: Vec<(usize, Vec<u32>, usize)> = prompts
            .iter()
            .enumerate()
            .map(|(i, (p, cap))| (i, self.encode_prompt(p), *cap))
            .collect();
          for (_, ids, _) in &items {
            if ids.len() + 1 >= cols {
              bail!("translation prompt ({} tokens) exceeds context limit ({cols})", ids.len());
            }
          }
          let mut order: Vec<usize> = (0..items.len()).collect();
          order.sort_by_key(|&i| items[i].1.len());
          let refs: Vec<&[u32]> = order.iter().map(|&i| items[i].1.as_slice()).collect();
          let caps: Vec<usize> = order
            .iter()
            .map(|&i| items[i].2.min(cols.saturating_sub(items[i].1.len() + 1)))
            .collect();
          let outs =
            lm.generate_batch_stream(&g.0, &refs, &caps, 8, |id| self.cfg.is_stop(id), &self.rope)?;
          let mut out = vec![String::new(); items.len()];
          for (ord, ids) in order.into_iter().zip(outs) {
            out[ord] = self.tok.decode(&ids).trim().to_string();
          }
          return Ok(out);
        }
        OnGpu::Dense(lm) => {
          // The batched step handles a model with or without learned Q/K head norms (the kernel
          // skips them and rotates interleaved pairs); the Q8_0 KV pack needs hd %32 == 0.
          if prompts.len() >= 2 && self.cfg.head_dim.is_multiple_of(32) && self.cfg.head_dim <= 128
          {
            return self.translate_dense_batched(&g.0, lm, prompts);
          }
        }
        OnGpu::Gemma3(lm) => {
          let cols = self.cfg.max_pos.min(MAX_CTX);
          let items: Vec<(usize, Vec<u32>, usize)> = prompts
            .iter()
            .enumerate()
            .map(|(i, (p, cap))| (i, self.encode_prompt(p), *cap))
            .collect();
          for (_, ids, _) in &items {
            if ids.len() + 1 >= cols {
              bail!("translation prompt ({} tokens) exceeds context limit ({cols})", ids.len());
            }
          }
          let refs: Vec<&[u32]> = items.iter().map(|(_, ids, _)| ids.as_slice()).collect();
          let caps: Vec<usize> = items.iter().map(|(_, _, cap)| *cap).collect();
          let lanes = dense_batch_lanes(&self.cfg, items.len());
          let outs = lm.generate_batch_stream(
            &g.0,
            &refs,
            &caps,
            lanes,
            |id| self.cfg.is_stop(id),
            &self.rope,
          )?;
          return Ok(outs.iter().map(|ids| self.tok.decode(ids).trim().to_string()).collect());
        }
        OnGpu::Gemma4(lm) => {
          let cols = self.cfg.max_pos.min(MAX_CTX);
          let items: Vec<(usize, Vec<u32>, usize)> = prompts
            .iter()
            .enumerate()
            .map(|(i, (p, cap))| (i, self.encode_prompt(p), *cap))
            .collect();
          for (_, ids, _) in &items {
            if ids.len() + 1 >= cols {
              bail!("translation prompt ({} tokens) exceeds context limit ({cols})", ids.len());
            }
          }
          let lanes = dense_batch_lanes(&self.cfg, items.len());
          let refs: Vec<&[u32]> = items.iter().map(|(_, ids, _)| ids.as_slice()).collect();
          let caps: Vec<usize> = items.iter().map(|(_, _, cap)| *cap).collect();
          let outs =
            lm.generate_batch_stream(&g.0, &refs, &caps, lanes, |id| self.cfg.is_stop(id))?;
          return Ok(
            outs.into_iter().map(|ids| self.tok.decode(&ids).trim().to_string()).collect(),
          );
        }
      }
    }
    prompts.iter().map(|(p, cap)| self.translate_prompt(p, *cap)).collect()
  }

  fn translate_dense_batched(
    &self,
    gpu: &Gpu,
    lm: &GpuLm,
    prompts: &[(&str, usize)],
  ) -> Result<Vec<String>> {
    let cols = self.cfg.max_pos.min(MAX_CTX);
    let items: Vec<(usize, Vec<u32>, usize)> =
      prompts.iter().enumerate().map(|(i, (p, cap))| (i, self.encode_prompt(p), *cap)).collect();
    for (_, ids, _) in &items {
      if ids.len() + 1 >= cols {
        bail!("translation prompt ({} tokens) exceeds context limit ({cols})", ids.len());
      }
    }
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by(|&a, &b| items[b].1.len().cmp(&items[a].1.len()).then(a.cmp(&b)));

    let lanes = dense_batch_lanes(&self.cfg, items.len());
    let max_prompt_all = items.iter().map(|(_, ids, _)| ids.len()).max().unwrap_or(1);
    let max_need = items
      .iter()
      .map(|(_, ids, cap)| ids.len() + (*cap).min(cols.saturating_sub(ids.len() + 1)))
      .max()
      .unwrap_or(1);
    let buf_cols = max_need.min(cols);
    let bufs = lm.batch_buffers_q8(gpu, max_prompt_all, buf_cols, lanes, &self.rope);
    let width = lm.logits_width();
    let vocab = self.cfg.vocab_size;

    let mut out: Vec<Vec<u32>> = vec![Vec::new(); items.len()];
    let mut slot_item: Vec<Option<usize>> = vec![None; lanes];
    let mut cur_tok = vec![0u32; lanes];
    let mut cur_pos = vec![0usize; lanes];
    let mut limits = vec![0usize; lanes];
    let mut active_mask: u32 = 0;
    let mut next_order = 0usize;

    let prefill_one = |lane: usize, ids: &[u32]| -> Result<()> {
      let last_slot = ids.len() - 1;
      let mut bits: Vec<f32> = ids[..last_slot].iter().map(|&id| f32::from_bits(id)).collect();
      if bits.is_empty() {
        bits.push(0.0);
      }
      let id_buf = gpu.buffer(bits.len());
      gpu.write(&id_buf, &bits);
      let read = gpu.readback(1);
      let mut groups = Groups::new();
      gpu.run(&mut groups, &id_buf, &read, 1, |pass| {
        if last_slot > 0 {
          lm.record_embed(pass, &bufs, (&id_buf, 0), last_slot, 0);
          lm.record_rows_at(pass, &bufs, last_slot, 0, lane);
        }
      })?;
      Ok(())
    };

    for lane in 0..lanes {
      if next_order >= order.len() {
        break;
      }
      let oi = order[next_order];
      next_order += 1;
      let ids = &items[oi].1;
      let cap = items[oi].2;
      let limit = cap.min(buf_cols.saturating_sub(ids.len()));
      if ids.is_empty() || limit == 0 {
        continue;
      }
      prefill_one(lane, ids)?;
      slot_item[lane] = Some(oi);
      cur_tok[lane] = *ids.last().unwrap();
      cur_pos[lane] = ids.len() - 1;
      limits[lane] = limit;
      active_mask |= 1u32 << lane;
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

    let batch_len = |slot_item: &[Option<usize>],
                     out: &[Vec<u32>],
                     mask: u32,
                     after: usize,
                     limits: &[usize]|
     -> usize {
      if mask == 0 {
        return 0;
      }
      AHEAD.min(
        slot_item
          .iter()
          .enumerate()
          .filter_map(|(l, &opt)| ((mask >> l) & 1 != 0).then_some((l, opt?)))
          .map(|(l, oi)| limits[l].saturating_sub(out[oi].len() + after))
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
        let n = batch_len(&slot_item, &out, active_mask, 0, &limits);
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
          gpu.record(&mut fresh_groups[ping], &out_bufs[ping], &read_buf, (n + 1) * na, |pass| {
            for k in 0..n {
              lm.record_batch_step_fast(
                pass,
                &bufs,
                &active_lanes,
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
              pass.q35_inc_pos(&pos_bufs[ping], lanes, active_mask);
            }
          });
        (rec, n, active_mask, active_lanes, ping)
      };

      let na = rec_lanes.len();
      let compact_mask = (1u32 << na) - 1;
      let mut next: Option<Pending> = None;
      let got = gpu.finish(rec, &read_buf, || {
        let next_n = batch_len(&slot_item, &out, rec_mask, cur_n, &limits);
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
                &rec_lanes,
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
          active_mask: rec_mask,
          active_lanes: rec_lanes.clone(),
          ping: next_ping,
        });
      })?;

      let mut stopped = false;
      for (ci, &lane) in rec_lanes.iter().enumerate() {
        let Some(oi) = slot_item[lane] else { continue };
        for s in 0..cur_n {
          let token = got[(s + 1) * na + ci].to_bits();
          if self.cfg.is_stop(token) {
            active_mask &= !(1u32 << lane);
            slot_item[lane] = None;
            stopped = true;
            break;
          }
          out[oi].push(token);
          cur_tok[lane] = token;
          cur_pos[lane] += 1;
          if out[oi].len() >= limits[lane] {
            active_mask &= !(1u32 << lane);
            slot_item[lane] = None;
            stopped = true;
            break;
          }
          if let Some(keep) = repeat_loop_trim(&out[oi], 4, 12, 4) {
            out[oi].truncate(keep);
            active_mask &= !(1u32 << lane);
            slot_item[lane] = None;
            stopped = true;
            break;
          }
        }
      }

      // Refill free slots (LPT queue).
      let mut refilled = false;
      for lane in 0..lanes {
        if slot_item[lane].is_some() {
          continue;
        }
        while next_order < order.len() {
          let oi = order[next_order];
          next_order += 1;
          let ids = &items[oi].1;
          let cap = items[oi].2;
          let limit = cap.min(buf_cols.saturating_sub(ids.len()));
          if ids.is_empty() || limit == 0 {
            continue;
          }
          prefill_one(lane, ids)?;
          slot_item[lane] = Some(oi);
          cur_tok[lane] = *ids.last().unwrap();
          cur_pos[lane] = ids.len() - 1;
          limits[lane] = limit;
          active_mask |= 1u32 << lane;
          refilled = true;
          break;
        }
      }

      let now = batch_len(&slot_item, &out, active_mask, 0, &limits);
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

    Ok(out.into_iter().map(|ids| self.tok.decode(&ids).trim().to_string()).collect())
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
      OnCpu::Qwen35(lm) => lm.generate(prompt, max_new, &self.rope),
      OnCpu::Gemma3(lm) => lm.generate(prompt, max_new, &self.rope),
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
        let mut reuse = plan.reuse_tokens.min(last_slot);
        // `Cache::ensure` grows it, so only the reused positions must already be stored.
        let cached = state.as_mut().and_then(|s| s.cpu_dense.take());
        let mut cache = match cached {
          Some(c) if reuse == 0 || c.cols() >= reuse => c,
          _ => {
            reuse = 0;
            lm.cache(prefill + max_new)
          }
        };
        let mut scratch = lm.scratch();
        let mut out = Vec::new();
        if prefill - 1 > reuse {
          let x = lm.embed(&prompt[reuse..last_slot]);
          lm.rows(&mut cache, x, reuse, &self.rope, false);
        }
        let mut next =
          lm.step_argmax(&mut cache, &mut scratch, prompt[last_slot], last_slot, &self.rope);
        for step in 0..max_new {
          if self.cfg.is_stop(next) {
            break;
          }
          out.push(next);
          if step + 1 == max_new {
            break;
          }
          next = lm.step_argmax(&mut cache, &mut scratch, next, prefill + step, &self.rope);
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
    let cols = (prefill + max_new).min(self.cfg.max_pos.min(MAX_CTX));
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
    let vocab = self.cfg.vocab_size;
    let mut pre_groups = Groups::new();
    let mut step_groups = Groups::new();
    let mut out = Vec::with_capacity(limit);
    let push_batch = |out: &mut Vec<u32>, vals: &[f32]| -> bool {
      for &val in vals {
        let id = val.to_bits();
        if self.cfg.is_stop(id) {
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
        let mut reuse = plan.reuse_tokens.min(last_slot);
        // `Buffers` are reusable only while they still cover this call: `x`, `y`, `qkv`, ... are
        // sized from the `rows` given at creation and the KV cache from `cols`, so reusing a
        // smaller one would write out of bounds. Dropping it also drops its KV, so no prefix is
        // reused then: the run starts at token 0.
        let cached = state.as_mut().and_then(|s| s.gpu_dense.take());
        let bufs: GpuBuffers = match cached {
          Some(b) if b.rows >= (last_slot - reuse).max(1) && b.cols >= prefill + limit => b,
          _ => {
            reuse = 0;
            lm.buffers(gpu, prefill.max(1), cols, &self.rope)
          }
        };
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
        let bufs = lm.buffers(gpu, prefill.max(1), cols, &self.rope);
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
      // Sliding-window KV is a plain append-only cache, but it runs without prefix reuse for now;
      // its buffers (34 layers of KV and the RoPE tables) are still reused across calls.
      OnGpu::Gemma3(lm) => {
        let cached = self.prefix_state().gpu_gemma3.take();
        let bufs = match cached {
          Some(b) if b.rows >= prefill.max(1) && b.cols >= cols => b,
          _ => lm.buffers(gpu, prefill.max(1), cols, &self.rope),
        };
        let out = decode(
          &|pass| {
            lm.record_embed(pass, &bufs, (&id_buf, 0), last_slot, 0);
            lm.record_rows(pass, &bufs, last_slot, 0);
          },
          &|pass, slot| {
            lm.record_step(pass, &bufs, (&id_buf, slot), slot);
            pass.argmax(&bufs.logits, (&id_buf, slot + 1), vocab);
          },
        );
        // A failed run may leave partial rows in the cache, but stale positions are never read:
        // keep the buffers either way.
        self.prefix_state().gpu_gemma3 = Some(bufs);
        out
      }
      OnGpu::Gemma4(lm) => {
        let mut guard = lm.cache(gpu, prefill.max(1), cols);
        let gemma4::GpuCache { buffers, pre_groups, step_groups, ple } = guard.as_mut().unwrap();
        let bufs: &gemma4::GpuBuffers = buffers;
        let mut tokens = Vec::with_capacity(limit);
        if last_slot > 0 {
          lm.fill_ple_tok(gpu, bufs, &prompt[..last_slot], ple);
          let _ = gpu.run(pre_groups, &id_buf, &read_buf, 1, |pass| {
            lm.record_rows(pass, bufs, (&id_buf, 0), last_slot, 0);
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
          if self.cfg.is_stop(next) {
            break;
          }
          tokens.push(next);
          cur = next;
        }
        Ok(tokens)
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
fn model_id(cfg: &Config) -> String {
  format!(
    "wavo-translate/{:?}/{}L/{}H/{}KV/{}D/{}V",
    cfg.arch, cfg.layers, cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.vocab_size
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
fn dense_batch_lanes(cfg: &Config, prompts: usize) -> usize {
  let max = if cfg.hidden >= 2560 { 4 } else { 8 };
  prompts.min(max).max(1)
}

fn repeat_loop_trim(out: &[u32], min_p: usize, max_p: usize, times: usize) -> Option<usize> {
  for p in min_p..=max_p {
    let need = p * times;
    if out.len() < need {
      continue;
    }
    let tail = &out[out.len() - need..];
    if (1..times).all(|t| tail[t * p..(t + 1) * p] == tail[0..p]) {
      return Some(out.len() - (times - 1) * p);
    }
  }
  None
}

fn prefix_key_for(
  cfg: &Config,
  device: &Device,
  source_lang: Option<&str>,
  target_lang: &str,
  client_scope: &str,
) -> prefix::PrefixKey {
  prefix::PrefixKey {
    model_id: model_id(cfg),
    adapter_digest: None, // `Engine` holds no adapter.
    template_id: template_id(cfg.arch).into(),
    source_lang: source_lang.map(str::to_owned),
    target_lang: target_lang.to_owned(),
    backend: format!("{:?}", device.api),
    precision: "f16".into(), // The KV cache is F16 on the GPU and the CPU.
    client_scope: client_scope.to_owned(),
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn hunyuan_pretokenizer_splits_numbers_cjk_and_words() {
    assert_eq!(hunyuan_pieces("12345"), vec!["123", "45"]);
    assert_eq!(hunyuan_pieces("你好 world!"), vec!["你好", " world", "!"]);
    assert_eq!(hunyuan_pieces("Поезд 18:45."), vec!["Поезд", " ", "18", ":", "45", "."]);
    assert_eq!(hunyuan_pieces("hello\n  world"), vec!["hello", "\n", " ", " world"]);
  }

  #[test]
  fn prompt_templates_select_zh_and_non_zh() {
    let ru_en = format_prompt("Привет.", "ru", "en", None);
    assert!(ru_en.contains("into English, without additional explanation.\nПривет."));
    let zh_en = format_prompt("你好。", "zh", "en", None);
    assert!(zh_en.contains("翻译为英语"));
    let ctx = format_prompt("Он прав.", "ru", "en", Some("John left."));
    assert!(ctx.contains("John left.\nBased on the context above"));
    let inst = format_inst_trans(
      "Резидентура.",
      Some("ru"),
      "en",
      Some("Earlier line."),
      &[("Резидентура".into(), "Rezidentura".into())],
    );
    assert!(inst.contains("【Context】") && inst.contains("Резидентура→Rezidentura"));
    let plain = format_inst_trans("Привет.", Some("ru"), "en", None, &[]);
    assert!(!plain.contains("【Constraints】"));
  }

  #[test]
  fn riva_prompt_uses_the_official_turn_tags() {
    let ru_en = format_riva("Привет.", Some("ru"), "en", None, &[]);
    assert_eq!(
      ru_en,
      "<s>System\nYou are an expert at translating text from Russian to English.</s>\n\
       <s>User\nПривет.</s>\n<s>Assistant\n"
    );
    let en_es = format_riva("Hello.", Some("en"), "es", None, &[]);
    assert!(en_es.contains("from English to European Spanish."));
    // No source: no System turn, and the user text is trimmed as the template does.
    assert_eq!(
      format_riva("  Hello  ", None, "en", None, &[]),
      "<s>User\nHello</s>\n<s>Assistant\n"
    );
    let with_extras =
      format_riva("x", Some("ru"), "en", Some("previous line"), &[("дом".into(), "house".into())]);
    assert!(with_extras.contains("Terminology (use these translations): дом -> house."));
    assert!(with_extras.contains("<s>User\nprevious line\n\nx</s>"));
  }

  fn riva_meta() -> Vec<(&'static str, crate::gguf::TestValue)> {
    use crate::gguf::TestValue::{ArrI32, ArrStr, F32, Str, U32};
    vec![
      ("general.architecture", Str("llama")),
      ("tokenizer.ggml.model", Str("gpt2")),
      ("tokenizer.ggml.pre", Str("tekken")),
      ("llama.block_count", U32(2)),
      ("llama.embedding_length", U32(64)),
      ("llama.feed_forward_length", U32(128)),
      ("llama.attention.head_count", U32(4)),
      ("llama.attention.head_count_kv", U32(2)),
      ("llama.attention.key_length", U32(16)),
      ("llama.attention.value_length", U32(16)),
      ("llama.attention.layer_norm_rms_epsilon", F32(1e-5)),
      ("llama.rope.freq_base", F32(1_000_000.0)),
      ("llama.context_length", U32(2048)),
      ("tokenizer.ggml.tokens", ArrStr(vec!["<s>", "</s>", "a", "b", "c", "d"])),
      ("tokenizer.ggml.bos_token_id", U32(0)),
      ("tokenizer.ggml.eos_token_id", U32(1)),
      ("tokenizer.ggml.token_type", ArrI32(vec![3, 3, 1, 1, 1, 1])),
    ]
  }

  fn load_riva(over: &[(&'static str, crate::gguf::TestValue)]) -> Result<Config> {
    let mut meta = riva_meta();
    for (key, value) in over {
      match meta.iter_mut().find(|(k, _)| k == key) {
        Some(entry) => entry.1 = value.clone(),
        None => meta.push((key, value.clone())),
      }
    }
    Config::load(&Gguf::with_meta(&meta))
  }

  #[test]
  fn llama_config_loads_and_rejects_bad_metadata() {
    use crate::gguf::TestValue::{ArrI32, Str, U32};
    let cfg = load_riva(&[]).unwrap();
    assert_eq!(cfg.arch, Arch::Llama);
    let shape = (cfg.layers, cfg.hidden, cfg.ffn, cfg.heads, cfg.kv_heads, cfg.head_dim);
    assert_eq!(shape, (2, 64, 128, 4, 2, 16));
    assert_eq!((cfg.bos, cfg.eos), (Some(0), 1));
    assert_eq!(cfg.special_below, 2);
    assert_eq!(cfg.rope_dim, 16);

    assert!(load_riva(&[("tokenizer.ggml.pre", Str("qwen2"))]).is_err());
    assert!(load_riva(&[("llama.attention.head_count", U32(3))]).is_err());
    assert!(load_riva(&[("llama.attention.key_length", U32(256))]).is_err());
    assert!(load_riva(&[("llama.block_count", U32(0))]).is_err());
    // A normal token inside the control-token range is not a low contiguous special range.
    assert!(load_riva(&[("tokenizer.ggml.token_type", ArrI32(vec![3, 1, 3, 1, 1, 1]))]).is_err());
  }

  fn test_config(arch: Arch, layers: usize, kv_heads: usize) -> Config {
    Config {
      arch,
      layers,
      hidden: 64,
      ffn: 128,
      heads: 4,
      kv_heads,
      head_dim: 16,
      rope_dim: 16,
      max_pos: 2048,
      vocab_size: 1024,
      rms_eps: 1e-6,
      rope_theta: 10_000.0,
      bos: None,
      eos: 0,
      user: 1,
      assistant: 2,
      eot: None,
      end_of_sentence: None,
      think_start: None,
      think_end: None,
      special_from: 0,
      special_below: 0,
      qwen35: None,
      gemma3: None,
      gemma4: None,
    }
  }

  fn test_device(api: crate::gpu::Api) -> Device {
    Device {
      name: "test adapter".into(),
      api,
      kind: crate::gpu::DeviceKind::Cpu,
      driver: String::new(),
      kernels: crate::gpu::Kernels::Portable,
    }
  }

  #[test]
  fn prefix_key_fills_every_shared_field() {
    let cfg = test_config(Arch::Qwen3, 28, 8);
    let cpu = test_device(crate::gpu::Api::Cpu);
    let key = prefix_key_for(&cfg, &cpu, Some("ru"), "en", "client-a");

    assert_eq!(key.source_lang.as_deref(), Some("ru"));
    assert_eq!(key.target_lang, "en");
    assert_eq!(key.client_scope, "client-a");
    assert_eq!(key.adapter_digest, None);
    assert_eq!(key.precision, "f16");
    assert_eq!(key.backend, "Cpu");
    assert_eq!(key.template_id, "qwen3-chat");
    assert_eq!(key.model_id, model_id(&cfg));
    assert!(key.model_id.contains("Qwen3"));
    assert!(key.model_id.contains("28L"));

    // Same model and device give the same identity; each shared dimension changes it.
    assert_eq!(key, prefix_key_for(&cfg, &cpu, Some("ru"), "en", "client-a"));
    assert_ne!(key, prefix_key_for(&cfg, &cpu, Some("ru"), "en", "client-b"));
    assert_ne!(key, prefix_key_for(&cfg, &cpu, Some("ru"), "de", "client-a"));
    assert_ne!(key, prefix_key_for(&cfg, &cpu, None, "en", "client-a"));
    let vulkan = test_device(crate::gpu::Api::Vulkan);
    assert_ne!(key, prefix_key_for(&cfg, &vulkan, Some("ru"), "en", "client-a"));
    let wider = test_config(Arch::Qwen3, 36, 8);
    assert_ne!(key, prefix_key_for(&wider, &cpu, Some("ru"), "en", "client-a"));
    let other = test_config(Arch::HunyuanDense, 28, 8);
    assert_ne!(key, prefix_key_for(&other, &cpu, Some("ru"), "en", "client-a"));
  }

  #[test]
  fn cue_max_new_scales_and_clamps() {
    // short cue: a couple of words should get a tight cap well below 256.
    let short = cue_max_new("Hi there.", 256);
    assert!((64..96).contains(&short), "short cap: {short}");

    // medium cue: scales with source length but stays bounded.
    let medium = cue_max_new("This is a medium subtitle line with several words.", 256);
    assert!(medium > short && medium <= 256, "medium cap: {medium}");

    // long cue: reaches the configured max_new ceiling.
    let long_text = "word ".repeat(120);
    let long = cue_max_new(&long_text, 256);
    assert_eq!(long, 256, "long cap should clamp to max_new");

    // explicit small max_new (< 64) is preserved unchanged.
    assert_eq!(cue_max_new("Anything at all.", 32), 32);
    assert_eq!(cue_max_new("Short.", 0), 0);
  }

  #[test]
  fn dense_batch_lanes_bounds_by_hidden_size() {
    let mut big = test_config(Arch::Qwen3, 1, 1);
    big.hidden = 2560;
    assert_eq!(dense_batch_lanes(&big, 8), 4);
    assert_eq!(dense_batch_lanes(&big, 2), 2);

    let mut small = test_config(Arch::HunyuanDense, 1, 1);
    small.hidden = 2048;
    assert_eq!(dense_batch_lanes(&small, 8), 8);
    assert_eq!(dense_batch_lanes(&small, 16), 8);
    assert_eq!(dense_batch_lanes(&small, 3), 3);
  }

  #[test]
  #[ignore = "requires Hy-MT3-1.8B-Q8_0.gguf in the Hugging Face cache"]
  fn hy_mt3_eval() {
    use std::io::Write;
    use std::path::PathBuf;
    use std::time::Instant;

    let home = std::env::var("HOME").unwrap();
    let path = PathBuf::from(home).join(
      ".cache/huggingface/hub/models--tencent--Hy-MT3-1.8B-GGUF/snapshots/\
       02969629feae5b30a9c084179517a5de188f8862/Hy-MT3-1.8B-Q8_0.gguf",
    );
    let g = Gguf::open(&path).unwrap();

    // GPU eval on all 12 RU<->EN smoke pairs + Americans-style dialogue lines.
    let t0 = Instant::now();
    let gpu = Engine::load(&g, Target::Gpu(None)).unwrap();
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("Hy-MT3 GPU device={} load={load_ms:.1} ms", gpu.device().name);

    let fixture = std::fs::read_to_string(concat!(
      env!("CARGO_MANIFEST_DIR"),
      "/scripts/translation/eval-v1.tsv"
    ))
    .unwrap();
    let mut tsv = String::from("id\tru\ten\n");
    let mut total_ms = 0.0;
    for (idx, line) in fixture.lines().skip(1).enumerate() {
      let mut cols = line.split('\t');
      let (id, ru_ref, en_ref) = (cols.next().unwrap(), cols.next().unwrap(), cols.next().unwrap());
      let t = Instant::now();
      let en_pred = gpu.translate(ru_ref, "ru", "en", None, 128).unwrap();
      let dt_en = t.elapsed().as_secs_f64() * 1000.0;
      let t = Instant::now();
      let ru_pred = gpu.translate(en_ref, "en", "ru", None, 128).unwrap();
      let dt_ru = t.elapsed().as_secs_f64() * 1000.0;
      total_ms += dt_en + dt_ru;
      if idx == 0 {
        println!("first call ru->en={dt_en:.1} ms en->ru={dt_ru:.1} ms");
      }
      println!("[{id}] ru->en: {en_pred}");
      println!("[{id}] en->ru: {ru_pred}");
      let clean = |s: &str| s.replace(['\t', '\n', '\r'], " ");
      tsv.push_str(&format!("{id}\t{}\t{}\n", clean(&ru_pred), clean(&en_pred)));
    }
    let out_path = "/tmp/hy_mt3_eval_pred.tsv";
    let mut f = std::fs::File::create(out_path).unwrap();
    f.write_all(tsv.as_bytes()).unwrap();
    println!("wrote {out_path} (avg {:.1} ms/translation)", total_ms / 24.0);

    // Americans-style Russian + Chinese turns (no ctx vs ctx).
    let lines = [
      (
        "ru",
        "В различных местах Рима были установлены большие телевизионные экраны, с помощью которых люди могли наблюдать за церемонией.",
        None,
      ),
      ("ru", "Важно различать глаголы и дополнения.", None),
      (
        "ru",
        "Он добавил, что их, однако, не следует просить брать на себя обязательства, которые выходят за рамки их стадии разработки, ответственности и возможностей.",
        None,
      ),
      ("zh", "这并不是告别，这是一个篇章的结束，也是新篇章的开始。", None),
    ];
    for (src, txt, ctx) in lines {
      let en = gpu.translate(txt, src, "en", ctx, 128).unwrap();
      println!("[americans {src}->en] {en}");
    }

    // CPU parity check on first 2 pairs.
    let tc = Instant::now();
    let cpu = Engine::load(&g, Target::Cpu).unwrap();
    println!("Hy-MT3 CPU load={:.1} ms", tc.elapsed().as_secs_f64() * 1000.0);
    let t = Instant::now();
    let c_en = cpu.translate("Здравствуйте.", "ru", "en", None, 64).unwrap();
    println!("CPU ru->en ({:.1} ms): {c_en}", t.elapsed().as_secs_f64() * 1000.0);
    let t = Instant::now();
    let c_ru = cpu.translate("I did not send that email.", "en", "ru", None, 64).unwrap();
    println!("CPU en->ru ({:.1} ms): {c_ru}", t.elapsed().as_secs_f64() * 1000.0);
  }

  #[test]
  #[ignore = "requires Qwen3-4B-Instruct-2507-Q8_0.gguf in the Hugging Face cache"]
  fn qwen3_4b_eval() {
    use std::io::Write;
    use std::path::PathBuf;
    use std::time::Instant;

    let home = std::env::var("HOME").unwrap();
    let dir = PathBuf::from(home)
      .join(".cache/huggingface/hub/models--unsloth--Qwen3-4B-Instruct-2507-GGUF");
    let commit = std::fs::read_to_string(dir.join("refs/main")).unwrap();
    let path = dir.join("snapshots").join(commit.trim()).join("Qwen3-4B-Instruct-2507-Q8_0.gguf");
    let g = Gguf::open(&path).unwrap();
    let t0 = Instant::now();
    let gpu = Engine::load(&g, Target::Gpu(None)).unwrap();
    println!(
      "Qwen3-4B GPU device={} load={:.1} ms",
      gpu.device().name,
      t0.elapsed().as_secs_f64() * 1000.0
    );

    let fixture = std::fs::read_to_string(concat!(
      env!("CARGO_MANIFEST_DIR"),
      "/scripts/translation/eval-v1.tsv"
    ))
    .unwrap();
    let mut tsv = String::from("id\tru\ten\n");
    let mut total_ms = 0.0;
    for (idx, line) in fixture.lines().skip(1).enumerate() {
      let mut cols = line.split('\t');
      let (id, ru_ref, en_ref) = (cols.next().unwrap(), cols.next().unwrap(), cols.next().unwrap());
      let t = Instant::now();
      let en_pred = gpu.translate(ru_ref, "ru", "en", None, 128).unwrap();
      let dt_en = t.elapsed().as_secs_f64() * 1000.0;
      let t = Instant::now();
      let ru_pred = gpu.translate(en_ref, "en", "ru", None, 128).unwrap();
      let dt_ru = t.elapsed().as_secs_f64() * 1000.0;
      total_ms += dt_en + dt_ru;
      if idx == 0 {
        println!("first call ru->en={dt_en:.1} ms en->ru={dt_ru:.1} ms");
      }
      println!("[{id}] ru->en: {en_pred}");
      println!("[{id}] en->ru: {ru_pred}");
      let clean = |s: &str| s.replace(['\t', '\n', '\r'], " ");
      tsv.push_str(&format!("{id}\t{}\t{}\n", clean(&ru_pred), clean(&en_pred)));
    }
    let out_path = "/tmp/qwen3_4b_eval_pred.tsv";
    let mut f = std::fs::File::create(out_path).unwrap();
    f.write_all(tsv.as_bytes()).unwrap();
    println!("wrote {out_path} (avg {:.1} ms/translation)", total_ms / 24.0);

    for (src, txt) in [
      (
        "ru",
        "В различных местах Рима были установлены большие телевизионные экраны, с помощью которых люди могли наблюдать за церемонией.",
      ),
      ("ru", "Важно различать глаголы и дополнения."),
      (
        "ru",
        "Он добавил, что их, однако, не следует просить брать на себя обязательства, которые выходят за рамки их стадии разработки, ответственности и возможностей.",
      ),
      ("zh", "这并不是告别，这是一个篇章的结束，也是新篇章的开始。"),
    ] {
      let en = gpu.translate(txt, src, "en", None, 128).unwrap();
      println!("[americans {src}->en] {en}");
    }
  }

  #[cfg(feature = "hub")]
  #[test]
  #[ignore = "requires Index-Translate-2B.Q8_0.gguf in the Hugging Face cache"]
  fn index_translate_2b_batch_bench() {
    use std::time::Instant;

    let Some(path) = crate::hub::Hub::new().find("index-translate-2b") else {
      panic!("index-translate-2b not in HF cache");
    };
    let g = Gguf::open(&path).unwrap();
    let gpu = Engine::load(&g, Target::Gpu(None)).unwrap();
    let fixture = std::fs::read_to_string(concat!(
      env!("CARGO_MANIFEST_DIR"),
      "/scripts/translation/eval-v1.tsv"
    ))
    .unwrap();
    let mut prompts = Vec::new();
    for line in fixture.lines().skip(1) {
      let mut cols = line.split('\t');
      let (_id, ru_ref, en_ref) =
        (cols.next().unwrap(), cols.next().unwrap(), cols.next().unwrap());
      prompts.push(format_inst_trans(ru_ref, Some("ru"), "en", None, &[]));
      prompts.push(format_inst_trans(en_ref, Some("en"), "ru", None, &[]));
    }
    let refs: Vec<&str> = prompts.iter().map(String::as_str).collect();
    let vram_used = || -> Option<u64> {
      let cards = std::fs::read_dir("/sys/class/drm").ok()?;
      for card in cards.flatten() {
        let name = card.file_name().to_string_lossy().into_owned();
        if !name.starts_with("card") || name.contains('-') {
          continue;
        }
        let dev = card.path().join("device");
        let vendor = std::fs::read_to_string(dev.join("vendor")).unwrap_or_default();
        if vendor.trim() == "0x1002"
          && let Ok(raw) = std::fs::read_to_string(dev.join("mem_info_vram_used"))
          && let Ok(b) = raw.trim().parse::<u64>()
        {
          return Some(b);
        }
      }
      None
    };
    let vram_before = vram_used();

    // Baseline: B=1 sequential (with AHEAD=8 pipelining).
    let t0 = Instant::now();
    let mut base = Vec::with_capacity(refs.len());
    for p in &refs {
      base.push(gpu.translate_prompt(p, 128).unwrap());
    }
    let base_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("B=1 (AHEAD=8): total={base_ms:.1} ms ({:.1} ms/line)", base_ms / refs.len() as f64);

    for bs in [2usize, 4, 8, 12, 24] {
      let mut got = Vec::with_capacity(refs.len());
      let t = Instant::now();
      for chunk in refs.chunks(bs) {
        got.extend(gpu.translate_batch_prompts(chunk, 128).unwrap());
      }
      let dt = t.elapsed().as_secs_f64() * 1000.0;
      let vram = vram_used().unwrap_or(0) as f64 / (1024.0 * 1024.0);
      let base_v = vram_before.unwrap_or(0) as f64 / (1024.0 * 1024.0);
      println!(
        "B={bs}: total={dt:.1} ms ({:.1} ms/line, {:.2}x vs B=1) vram={vram:.1} MiB (+{:.1} MiB)",
        dt / refs.len() as f64,
        base_ms / dt,
        vram - base_v
      );
      for (i, (a, b)) in base.iter().zip(&got).enumerate() {
        if a != b {
          println!("  DIFF idx={i}:\n    B=1: {a}\n    B={bs}: {b}");
        }
      }
      assert_eq!(got, base, "batch size {bs} diverged from B=1");
    }
  }

  #[test]
  #[ignore = "requires Index-Translate-2B.Q8_0.gguf in the Hugging Face cache"]
  fn index_translate_2b_eval() {
    use std::io::Write;
    use std::path::PathBuf;
    use std::time::Instant;

    fn amd_vram_used_bytes() -> Option<u64> {
      for entry in std::fs::read_dir("/sys/class/drm").ok()? {
        let p = entry.ok()?.path().join("device");
        let vendor = std::fs::read_to_string(p.join("vendor")).ok()?;
        let device = std::fs::read_to_string(p.join("device")).ok()?;
        if vendor.trim() == "0x1002" && device.trim() == "0x731f" {
          let used = std::fs::read_to_string(p.join("mem_info_vram_used")).ok()?;
          return used.trim().parse().ok();
        }
      }
      None
    }

    let home = std::env::var("HOME").unwrap();
    let path = PathBuf::from(home).join(
      ".cache/huggingface/hub/models--IndexTeam--Index-Translate-2B-GGUF/snapshots/\
       3a0eca6ce931d88d00614d427ab3ed8ff0743902/Index-Translate-2B.Q8_0.gguf",
    );
    let g = Gguf::open(&path).unwrap();

    let vram_before = amd_vram_used_bytes();
    let t0 = Instant::now();
    let gpu = Engine::load(&g, Target::Gpu(None)).unwrap();
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let vram_loaded = amd_vram_used_bytes();
    let mut vram_peak = vram_loaded.unwrap_or(0);
    println!("Index-Translate-2B GPU device={} load={load_ms:.1} ms", gpu.device().name);

    let fixture = std::fs::read_to_string(concat!(
      env!("CARGO_MANIFEST_DIR"),
      "/scripts/translation/eval-v1.tsv"
    ))
    .unwrap();
    let mut tsv = String::from("id\tru\ten\n");
    let mut total_ms = 0.0;
    let mut first_ru_en = String::new();
    let mut first_en_ru = String::new();
    for (idx, line) in fixture.lines().skip(1).enumerate() {
      let mut cols = line.split('\t');
      let (id, ru_ref, en_ref) = (cols.next().unwrap(), cols.next().unwrap(), cols.next().unwrap());
      let t = Instant::now();
      let en_pred = gpu.translate(ru_ref, "ru", "en", None, 128).unwrap();
      let dt_en = t.elapsed().as_secs_f64() * 1000.0;
      if let Some(v) = amd_vram_used_bytes() {
        vram_peak = vram_peak.max(v);
      }
      let t = Instant::now();
      let ru_pred = gpu.translate(en_ref, "en", "ru", None, 128).unwrap();
      let dt_ru = t.elapsed().as_secs_f64() * 1000.0;
      if let Some(v) = amd_vram_used_bytes() {
        vram_peak = vram_peak.max(v);
      }
      total_ms += dt_en + dt_ru;
      if idx == 0 {
        println!("first call ru->en={dt_en:.1} ms en->ru={dt_ru:.1} ms");
        first_ru_en = en_pred.clone();
      }
      if idx == 2 {
        first_en_ru = ru_pred.clone();
      }
      println!("[{id}] ru->en: {en_pred}");
      println!("[{id}] en->ru: {ru_pred}");
      let clean = |s: &str| s.replace(['\t', '\n', '\r'], " ");
      tsv.push_str(&format!("{id}\t{}\t{}\n", clean(&ru_pred), clean(&en_pred)));
    }
    let out_path = "/tmp/index_translate_2b_eval_pred.tsv";
    let mut f = std::fs::File::create(out_path).unwrap();
    f.write_all(tsv.as_bytes()).unwrap();
    println!("wrote {out_path} (avg {:.1} ms/translation)", total_ms / 24.0);
    if let (Some(b), Some(l)) = (vram_before, vram_loaded) {
      let mib = |x: u64| x as f64 / (1024.0 * 1024.0);
      println!(
        "VRAM before={:.1} MiB loaded={:.1} MiB (+{:.1} MiB) peak={:.1} MiB (+{:.1} MiB)",
        mib(b),
        mib(l),
        mib(l.saturating_sub(b)),
        mib(vram_peak),
        mib(vram_peak.saturating_sub(b)),
      );
    }

    // es<->en and ja->en samples.
    for (src, tgt, txt) in [
      ("es", "en", "El tren sale del andén 12 a las seis y media de la tarde."),
      ("en", "es", "Have you checked whether the back door is locked yet?"),
      ("ja", "en", "明日の午前九時に会議が始まりますので、遅れないようにしてください。"),
    ] {
      let tr = gpu.translate(txt, src, tgt, None, 128).unwrap();
      println!("[sample {src}->{tgt}] {tr}");
    }

    // Americans-style lines.
    for (src, txt) in [
      (
        "ru",
        "В различных местах Рима были установлены большие телевизионные экраны, с помощью которых люди могли наблюдать за церемонией.",
      ),
      ("ru", "Важно различать глаголы и дополнения."),
      (
        "ru",
        "Он добавил, что их, однако, не следует просить брать на себя обязательства, которые выходят за рамки их стадии разработки, ответственности и возможностей.",
      ),
      ("zh", "这并不是告别，这是一个篇章的结束，也是新篇章的开始。"),
    ] {
      let en = gpu.translate(txt, src, "en", None, 128).unwrap();
      println!("[americans {src}->en] {en}");
    }

    // instTrans subtitle constraint test.
    let inst_prompt = concat!(
      "Please translate the following Russian subtitle into English and strictly follow all constraints.\n",
      "【Source Text】\n",
      "Резидентура в Вашингтоне требует немедленного отчёта от агента «Сокол».\n\n",
      "【Constraints】\n",
      "1. 【Hard Constraints】Terminology glossary: Резидентура→Rezidentura, Сокол→Falcon.\n",
      "2. 【Note】Keep it concise for a single subtitle line.\n",
      "Output the translation directly, without any extra explanation."
    );
    let inst_out = gpu.translate_prompt(inst_prompt, 128).unwrap();
    println!("[instTrans] {inst_out}");
    assert!(inst_out.contains("Rezidentura"), "instTrans missed Rezidentura: {inst_out}");
    assert!(inst_out.contains("Falcon"), "instTrans missed Falcon: {inst_out}");

    // CPU parity check on 2 lines.
    let tc = Instant::now();
    let cpu = Engine::load(&g, Target::Cpu).unwrap();
    println!("Index-Translate-2B CPU load={:.1} ms", tc.elapsed().as_secs_f64() * 1000.0);
    let t = Instant::now();
    let c_en = cpu.translate("Здравствуйте.", "ru", "en", None, 64).unwrap();
    println!("CPU ru->en ({:.1} ms): {c_en}", t.elapsed().as_secs_f64() * 1000.0);
    assert_eq!(c_en, first_ru_en, "CPU vs GPU mismatch on ru->en");
    let t = Instant::now();
    let c_ru = cpu.translate("I did not send that email.", "en", "ru", None, 64).unwrap();
    println!("CPU en->ru ({:.1} ms): {c_ru}", t.elapsed().as_secs_f64() * 1000.0);
    assert_eq!(c_ru, first_en_ru, "CPU vs GPU mismatch on en->ru");
  }
}
