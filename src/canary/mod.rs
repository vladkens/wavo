// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Canary-1B-v2: log-mel frontend on the CPU, FastConformer encoder (8× conv subsampling, relative
//! positions) on the GPU or the CPU, and an 8-layer pre-LN encoder-decoder Transformer decoder:
//! causal self-attention with a K/V cache, cross-attention over the encoder output, a ReLU FFN,
//! sinusoidal positions and a separate output head. The decoder is prompted with Canary's special
//! tokens for the source and target language, so one model transcribes (ASR) and translates speech
//! into text (S2TT) across English and 24 European languages, Russian included.
//!
//! This is an internal runner: the module is private and not yet wired into [`crate::Model`].

#![allow(dead_code)]

mod cpu;
mod decoder;
mod encoder;
mod runner;

use std::path::Path;

use crate::ane::{Backend, Target};
use crate::error::{Error, Result, bail};
use crate::gguf::Gguf;
use crate::parakeet::frontend::{Frontend, MELS, check as check_frontend};
use crate::sentencepiece::{self, Tokenizer};
use crate::{Token, Transcript};

/// The tokens of the prompt `Prompt::tokens` builds.
const PROMPT_TOKENS: usize = 9;

/// The language codes a Canary file knows and their tokens, in `general.languages` order.
type Languages = Vec<(String, usize)>;

/// Encoder frames of `mel_frames` mel frames: three stride-2 convs over all but the last mel
/// frame, as NeMo's `get_seq_len` counts `pcm.len() / HOP` frames.
fn encoder_frames(mel_frames: usize) -> usize {
  let half = crate::gpu::half;
  half(half(half(mel_frames.saturating_sub(1))))
}

/// The index of the highest logit, the first of equal ones.
fn argmax(logits: &[f32]) -> usize {
  let mut best = 0;
  for (i, &v) in logits.iter().enumerate() {
    if v > logits[best] {
      best = i;
    }
  }
  best
}

/// The dims of the model, checked against what the kernels take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Config {
  d: usize,
  enc_layers: usize,
  enc_heads: usize,
  enc_ff: usize,
  kernel: usize,
  ch: usize,
  dec_layers: usize,
  dec_heads: usize,
  dec_ff: usize,
  vocab: usize,
  context: usize,
}

impl Config {
  fn check(&self) -> Result<()> {
    if self.d == 0 || self.enc_heads == 0 || self.dec_heads == 0 {
      bail!(
        "unsupported shape: d_model {}, {} and {} heads",
        self.d,
        self.enc_heads,
        self.dec_heads
      );
    }
    if !self.d.is_multiple_of(self.enc_heads) || !self.d.is_multiple_of(self.dec_heads) {
      bail!(
        "unsupported shape: d_model {} with {} or {} heads",
        self.d,
        self.enc_heads,
        self.dec_heads
      );
    }
    let hd = self.d / self.dec_heads;
    if hd == 0 || !hd.is_multiple_of(2) || hd > 128 {
      bail!("unsupported decoder head: {hd} dims");
    }
    if self.enc_layers == 0 || self.dec_layers == 0 {
      bail!("a model needs encoder and decoder layers");
    }
    if self.enc_ff == 0 || self.dec_ff == 0 {
      bail!("a model needs FFN widths");
    }
    if self.kernel.is_multiple_of(2) {
      bail!("conv kernel {}: only odd kernels are supported", self.kernel);
    }
    if self.ch == 0 || self.vocab == 0 || self.context == 0 {
      bail!(
        "unsupported shape: {} channels, vocabulary {}, context {}",
        self.ch,
        self.vocab,
        self.context
      );
    }
    if self.context <= PROMPT_TOKENS {
      bail!("decoder context {} is too short for the prompt", self.context);
    }
    // The GEMMs write whole 32-wide blocks, so the buffers of their outputs are exact only when
    // the widths are multiples of 32.
    for (name, v) in [
      ("d_model", self.d),
      ("encoder d_ff", self.enc_ff),
      ("decoder d_ff", self.dec_ff),
      ("vocabulary", self.vocab),
    ] {
      if !v.is_multiple_of(32) {
        bail!("{name} {v} is not a multiple of 32");
      }
    }
    Ok(())
  }

  /// Reads the `stt.canary.*` metadata of `g`.
  fn load(g: &Gguf) -> Result<Self> {
    for (key, want) in [
      ("general.architecture", "canary"),
      ("tokenizer.ggml.model", "unigram"),
      ("stt.canary.tokenizer.prompt_format", "canary2"),
      ("stt.canary.decoder.activation", "relu"),
    ] {
      g.check(key, &[want])?;
    }
    g.check("stt.canary.tokenizer.single_sp", &[true])?;
    g.check("stt.canary.decoder.pre_ln", &[true])?;
    g.check("stt.canary.decoder.learn_positional_encodings", &[false])?;
    g.check("stt.canary.decoder.encoder_decoder_proj", &[false])?;
    g.check("stt.canary.encoder.subsampling_factor", &[8u32])?;
    g.check("stt.canary.encoder.use_bias", &[true])?;

    let u = |key: &str| g.get::<u32>(&format!("stt.canary.{key}")).map(|v| v as usize);
    let d = u("encoder.d_model")?;
    let dec_d = u("decoder.d_model")?;
    if dec_d != d {
      bail!("unsupported: encoder d_model {d}, decoder d_model {dec_d}");
    }
    let cfg = Self {
      d,
      enc_layers: u("encoder.n_layers")?,
      enc_heads: u("encoder.n_heads")?,
      enc_ff: u("encoder.d_ff")?,
      kernel: u("encoder.conv_kernel")?,
      ch: u("encoder.subsampling_channels")?,
      dec_layers: u("decoder.n_layers")?,
      dec_heads: u("decoder.n_heads")?,
      dec_ff: u("decoder.d_ff")?,
      vocab: u("decoder.vocab_size")?,
      context: u("decoder.max_position")?,
    };
    cfg.check()?;
    if u("encoder.pos_emb_max_len")? == 0 {
      bail!("stt.canary.encoder.pos_emb_max_len is 0");
    }
    check_frontend(g)?;
    Ok(cfg)
  }
}

/// The special token ids of `stt.canary.special.*`, and the language tokens.
struct Ids {
  eos: usize,
  nospeech: usize,
  start: usize,
  context: usize,
  pnc: usize,
  nopnc: usize,
  itn: usize,
  noitn: usize,
  timestamp: usize,
  notimestamp: usize,
  diarize: usize,
  nodiarize: usize,
  emotion: usize,
  languages: Languages,
}

impl Ids {
  fn load(g: &Gguf, vocab: &[&str], languages: &[String]) -> Result<Self> {
    let u = |key: &str| g.get::<u32>(&format!("stt.canary.special.{key}_id")).map(|v| v as usize);
    let mut ids = Self {
      eos: u("endoftext")?,
      nospeech: u("nospeech")?,
      start: u("startoftranscript")?,
      context: u("startofcontext")?,
      pnc: u("pnc")?,
      nopnc: u("nopnc")?,
      itn: u("itn")?,
      noitn: u("noitn")?,
      timestamp: u("timestamp")?,
      notimestamp: u("notimestamp")?,
      diarize: u("diarize")?,
      nodiarize: u("nodiarize")?,
      emotion: g.optional::<u32>("stt.canary.special.emo_undefined_id")?.map_or_else(
        || vocab.iter().position(|p| *p == "<|emo:undefined|>").unwrap_or(usize::MAX),
        |v| v as usize,
      ),
      languages: Vec::new(),
    };
    for code in languages {
      let piece = format!("<|{code}|>");
      let id = match g.optional::<u32>(&format!("stt.canary.special.lang.{code}_id"))? {
        Some(id) => id as usize,
        None => vocab
          .iter()
          .position(|p| *p == piece.as_str())
          .ok_or_else(|| Error::Model(format!("no token for language {code:?}")))?,
      };
      if id >= vocab.len() {
        bail!("language {code:?} is token {id}, past the {} of the vocabulary", vocab.len());
      }
      if vocab[id] != piece.as_str() {
        bail!("language {code:?} is token {id} {:?}, not {piece:?}", vocab[id]);
      }
      ids.languages.push((code.clone(), id));
    }
    if ids.languages.is_empty() {
      bail!("general.languages lists no language");
    }
    let all = [
      ids.eos,
      ids.nospeech,
      ids.start,
      ids.context,
      ids.pnc,
      ids.nopnc,
      ids.itn,
      ids.noitn,
      ids.timestamp,
      ids.notimestamp,
      ids.diarize,
      ids.nodiarize,
      ids.emotion,
      g.get::<u32>("tokenizer.ggml.unknown_token_id")? as usize,
      g.get::<u32>("tokenizer.ggml.bos_token_id")? as usize,
      g.get::<u32>("tokenizer.ggml.eos_token_id")? as usize,
      g.get::<u32>("tokenizer.ggml.padding_token_id")? as usize,
    ];
    if let Some(&id) = all.iter().find(|&&id| id >= vocab.len()) {
      bail!("special token {id} is past the {} of the vocabulary", vocab.len());
    }
    Ok(ids)
  }

  /// The token of a language code, as `general.languages` lists it.
  fn language(&self, code: &str) -> Result<usize> {
    match self.languages.iter().find(|(c, _)| c.as_str() == code) {
      Some((_, id)) => Ok(*id),
      None => {
        let list = self.languages.iter().map(|(c, _)| c.as_str()).collect::<Vec<_>>().join(", ");
        Err(Error::Language(format!("language {code:?}: not one of the model's: {list}")))
      }
    }
  }
}

/// The special-token prompt Canary reads before the text: the switches the caller can set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Prompt {
  pnc: bool,
  itn: bool,
  timestamps: bool,
  diarize: bool,
}

impl Default for Prompt {
  fn default() -> Self {
    Self { pnc: true, itn: false, timestamps: false, diarize: false }
  }
}

impl Prompt {
  /// `[startofcontext, startoftranscript, emo:undefined, source, target, pnc, itn, timestamp,
  /// diarize]`, each switch as its on or off token.
  fn tokens(&self, ids: &Ids, source: usize, target: usize) -> Vec<usize> {
    let pick = |on: bool, yes: usize, no: usize| if on { yes } else { no };
    vec![
      ids.context,
      ids.start,
      ids.emotion,
      source,
      target,
      pick(self.pnc, ids.pnc, ids.nopnc),
      pick(self.itn, ids.itn, ids.noitn),
      pick(self.timestamps, ids.timestamp, ids.notimestamp),
      pick(self.diarize, ids.diarize, ids.nodiarize),
    ]
  }
}

/// What the backend of a run holds: the encoder and the decoder, on the GPU or the CPU.
struct OnGpu {
  encoder: encoder::Encoder,
  decoder: decoder::Decoder,
}

struct OnCpu {
  encoder: cpu::Encoder,
  decoder: cpu::Decoder,
}

/// A Canary-1B-v2 model, loaded on the GPU or the CPU.
pub struct Canary {
  backend: Backend<OnGpu, OnCpu>,
  frontend: Frontend,
  tok: Tokenizer,
  /// Tokens left out of the result: unknown and control ones.
  special: Vec<bool>,
  ids: Ids,
  prompt: Prompt,
}

impl Canary {
  /// Loads a Canary GGUF on `backend`.
  pub fn load(path: impl AsRef<Path>, backend: crate::Backend) -> Result<Self> {
    let g = Gguf::open(path.as_ref())?;
    let target = match backend {
      crate::Backend::Gpu => Target::Gpu(None),
      crate::Backend::GpuAt(i) => Target::Gpu(Some(i)),
      crate::Backend::Cpu => Target::Cpu,
      crate::Backend::Auto if crate::hardware_gpu() => Target::Gpu(None),
      crate::Backend::Auto => Target::Cpu,
      crate::Backend::NeuralEngine => {
        bail!("Canary runs on the GPU or the CPU, not the Neural Engine")
      }
    };
    Self::from_gguf(&g, target)
  }

  /// The model of an open GGUF, its encoder and decoder on `target`.
  pub fn from_gguf(g: &Gguf, target: Target) -> Result<Self> {
    let target = match target {
      Target::Ane(_) => bail!("Canary runs on the GPU or the CPU, not the Neural Engine"),
      t => t,
    };
    let cfg = Config::load(g)?;
    encoder_config(&cfg).check()?;
    let languages = g.array::<&str>("general.languages")?;
    let languages: Vec<String> = languages.iter().map(|s| s.to_string()).collect();
    let vocab = g.array::<&str>("tokenizer.ggml.tokens")?;
    if vocab.len() != cfg.vocab {
      bail!("vocabulary of {} tokens, decoder.vocab_size {}", vocab.len(), cfg.vocab);
    }
    let types = g.array::<i32>("tokenizer.ggml.token_type")?;
    if types.len() != vocab.len() {
      bail!("vocabulary of {} tokens, {} token types", vocab.len(), types.len());
    }
    let scores = g.optional_array::<f32>("tokenizer.ggml.scores")?;
    if !scores.is_empty() && scores.len() != vocab.len() {
      bail!("vocabulary of {} tokens, {} scores", vocab.len(), scores.len());
    }
    let ids = Ids::load(g, &vocab, &languages)?;
    // SentencePiece token types 2 and 3: unknown and control.
    let special = types.iter().map(|&t| matches!(t, 2 | 3)).collect();
    let tok = Tokenizer::new(&vocab).spelling(&types, scores);
    let backend = Backend::new(target, |gpu| gpu_model(gpu, g, &cfg), || cpu_model(g, &cfg))?;
    Ok(Self { backend, frontend: Frontend::new(), tok, special, ids, prompt: Prompt::default() })
  }

  /// Where the encoder and decoder run: a GPU and the API it reaches it through, or the CPU.
  pub fn device(&self) -> &crate::Device {
    self.backend.device()
  }

  /// The languages the model reads and writes, as `general.languages` lists them.
  pub fn languages(&self) -> Vec<&str> {
    self.ids.languages.iter().map(|(c, _)| c.as_str()).collect()
  }

  /// Transcribes speech in `language` (a code of `languages`).
  pub fn transcribe(&self, pcm: &[f32], language: &str) -> Result<Transcript> {
    let id = self.ids.language(language)?;
    self.run(pcm, id, id, language)
  }

  /// Translates speech in `source` into text in `target` (both codes of `languages`).
  pub fn translate(&self, pcm: &[f32], source: &str, target: &str) -> Result<Transcript> {
    let (s, t) = (self.ids.language(source)?, self.ids.language(target)?);
    self.run(pcm, s, t, target)
  }

  /// Encodes `pcm`, decodes greedily from the prompt of `source` to `target`, and returns the
  /// text in `language`.
  fn run(&self, pcm: &[f32], source: usize, target: usize, language: &str) -> Result<Transcript> {
    let prompt = self.prompt.tokens(&self.ids, source, target);
    let mel = self.frontend.compute(pcm);
    if mel.is_empty() {
      return Ok(Transcript { language: Some(language.to_string()), ..Default::default() });
    }
    let t = encoder_frames(mel.len() / MELS);
    let generated = match &self.backend {
      Backend::Gpu(b) => {
        let (gpu, on) = &**b;
        // Allocating a call's buffers keeps the encoder stateless; the decoder's are reused.
        let enc = on.encoder.run(gpu, &mel, mel.len() / MELS)?;
        let enc = gpu.upload(&enc)?;
        on.decoder.generate(gpu, &enc, t, &prompt, self.ids.eos)?
      }
      Backend::Cpu(on) => {
        let enc = on.encoder.run(&mel, mel.len() / MELS, t);
        on.decoder.generate(&enc, t, &prompt, self.ids.eos)?
      }
      Backend::Ane(_) => unreachable!("Canary has no Neural Engine program"),
    };
    Ok(self.transcript(&generated, language))
  }

  /// The text and tokens of `ids`, without special tokens.
  fn transcript(&self, ids: &[usize], language: &str) -> Transcript {
    let kept: Vec<usize> =
      ids.iter().copied().filter(|&id| self.special.get(id) == Some(&false)).collect();
    let pieces = self.tok.pieces(&kept);
    let text = sentencepiece::text(&pieces);
    let tokens = kept
      .iter()
      .zip(pieces)
      .map(|(&id, piece)| Token { id: id as u32, piece, start_ms: 0 })
      .collect();
    Transcript {
      text,
      tokens,
      language: Some(language.to_string()),
      events: Vec::new(),
      utterances: Vec::new(),
    }
  }
}

/// Canary's FastConformer blocks: relative positions, a BatchNorm in the conv module, biases on
/// every linear and the norms after each block.
fn encoder_config(cfg: &Config) -> crate::conformer::Config {
  crate::conformer::Config {
    layers: cfg.enc_layers,
    d: cfg.d,
    heads: cfg.enc_heads,
    d_ff: cfg.enc_ff,
    kernel: cfg.kernel,
    conv_norm: crate::gpu::ConvNorm::Affine,
    attention: crate::conformer::Attention::Relative,
    bias: true,
    rms: None,
    gated: false,
  }
}

/// The encoder and decoder on the GPU.
fn gpu_model(gpu: &crate::gpu::Gpu, g: &Gguf, cfg: &Config) -> Result<OnGpu> {
  Ok(OnGpu {
    encoder: encoder::Encoder::new(gpu, g, cfg)?,
    decoder: decoder::Decoder::new(gpu, g, cfg)?,
  })
}

/// The encoder and decoder on the CPU.
fn cpu_model(g: &Gguf, cfg: &Config) -> Result<OnCpu> {
  Ok(OnCpu { encoder: cpu::Encoder::new(g, cfg)?, decoder: cpu::Decoder::new(g, cfg)? })
}

#[cfg(test)]
mod tests {
  use super::*;

  fn ids() -> Ids {
    Ids {
      eos: 3,
      nospeech: 1,
      start: 4,
      context: 7,
      pnc: 5,
      nopnc: 6,
      itn: 8,
      noitn: 9,
      timestamp: 10,
      notimestamp: 11,
      diarize: 12,
      nodiarize: 13,
      emotion: 16,
      languages: vec![("en".into(), 64), ("ru".into(), 157)],
    }
  }

  #[test]
  fn prompt_order() {
    let ids = ids();
    assert_eq!(
      Prompt::default().tokens(&ids, 64, 64),
      [7, 4, 16, 64, 64, 5, 9, 11, 13],
      "context, transcript, emotion, source, target, pnc, noitn, notimestamp, nodiarize"
    );
    let prompt = Prompt { pnc: false, itn: true, timestamps: true, diarize: true };
    assert_eq!(prompt.tokens(&ids, 64, 157), [7, 4, 16, 64, 157, 6, 8, 10, 12]);
  }

  #[test]
  fn language_codes() {
    let ids = ids();
    assert_eq!(ids.language("en").unwrap(), 64);
    assert_eq!(ids.language("ru").unwrap(), 157);
    let err = ids.language("de").unwrap_err().to_string();
    assert!(err.contains("not one of the model's: en, ru"), "{err}");
  }

  #[test]
  fn config_validation() {
    let ok = Config {
      d: 1024,
      enc_layers: 32,
      enc_heads: 8,
      enc_ff: 4096,
      kernel: 9,
      ch: 256,
      dec_layers: 8,
      dec_heads: 8,
      dec_ff: 4096,
      vocab: 16384,
      context: 1024,
    };
    assert!(ok.check().is_ok());
    for bad in [
      Config { d: 1024, enc_heads: 7, ..ok },
      Config { d: 0, ..ok },
      Config { kernel: 8, ..ok },
      Config { dec_layers: 0, ..ok },
      Config { vocab: 0, ..ok },
      Config { context: 0, ..ok },
      Config { context: 9, ..ok },
    ] {
      assert!(bad.check().is_err(), "{bad:?}");
    }
  }

  #[test]
  fn text_decoding() {
    // A word piece, a space, two byte tokens that make "й", and a control token.
    let vocab = ["<unk>", "▁Hello", "▁world", "<0xD0>", "<0xB9>", "<|pnc|>"];
    let types = [2, 1, 1, 6, 6, 3];
    let scores = vec![0.0; vocab.len()];
    let tok = Tokenizer::new(&vocab).spelling(&types, scores);
    let special: Vec<bool> = types.iter().map(|&t| matches!(t, 2 | 3)).collect();
    let ids = [1, 2, 5, 3, 4];
    let kept: Vec<usize> = ids.iter().copied().filter(|&id| !special[id]).collect();
    let pieces = tok.pieces(&kept);
    assert_eq!(pieces, ["▁Hello", "▁world", "", "й"]);
    assert_eq!(sentencepiece::text(&pieces), "Hello worldй");
  }

  #[test]
  fn encoder_frame_count() {
    let table =
      [(3, 1), (8, 1), (9, 1), (10, 2), (16, 2), (17, 2), (18, 3), (505, 63), (1057, 132)];
    for (mel_frames, want) in table {
      assert_eq!(encoder_frames(mel_frames), want, "{mel_frames} mel frames");
    }
  }

  #[test]
  #[ignore = "requires /tmp/wavo_cand/canary-1b-v2-Q4_K_M.gguf"]
  fn canary_1b_v2_live_eval() {
    use std::path::Path;
    use std::time::Instant;
    let model_path = Path::new("/tmp/wavo_cand/canary-1b-v2-Q4_K_M.gguf");
    let t0 = Instant::now();
    let model = Canary::load(model_path, crate::Backend::Auto).unwrap();
    eprintln!("device: {}, load: {:.1} ms", model.device(), t0.elapsed().as_secs_f64() * 1000.0);
    for (clip, src, tgt) in [
      ("3rd/transcribe.cpp/samples/jfk.wav", "en", "en"),
      ("3rd/transcribe.cpp/samples/jfk.wav", "en", "ru"),
      ("3rd/transcribe.cpp/samples/dots.wav", "en", "en"),
      ("3rd/transcribe.cpp/samples/fleurs-ru.wav", "ru", "ru"),
      ("3rd/transcribe.cpp/samples/fleurs-ru.wav", "ru", "en"),
      ("3rd/transcribe.cpp/samples/fleurs-es.wav", "es", "en"),
    ] {
      let pcm = runner::read_wav(Path::new(clip)).unwrap();
      let t = Instant::now();
      let out = if src == tgt {
        model.transcribe(&pcm, src).unwrap()
      } else {
        model.translate(&pcm, src, tgt).unwrap()
      };
      eprintln!(
        "[{src}->{tgt}] {clip} ({:.1} ms): {}",
        t.elapsed().as_secs_f64() * 1000.0,
        out.text
      );
    }
  }
}
