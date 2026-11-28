// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! GigaAM v3: log-mel frontend on the CPU, Conformer encoder with rotary attention on the GPU or
//! the Neural Engine, and one of two heads: RNN-T (greedy decoding on the CPU) or CTC (logits as
//! the encoder's last layer, greedy collapse on the CPU). The e2e variants use SentencePiece
//! pieces, the others characters.

pub mod ane;
mod cpu;
mod decoder;
mod encoder;
mod frontend;
pub mod zap;

use decoder::Decoder;
use encoder::Encoder;
use frontend::Frontend;

use crate::ane::{Backend, Target};
use crate::conformer::{self, Attention};
use crate::error::{Result, bail};
use crate::gguf::Gguf;
use crate::sentencepiece::{self, Tokenizer};
use crate::{Token, Transcript};

/// Encoder frame length: 10 ms hop × subsampling 4.
const FRAME_MS: u32 = 40;

enum Head {
  /// The encoder outputs the joint's encoder projection.
  Rnnt(Box<Decoder>),
  /// The encoder outputs the logits.
  Ctc { blank: usize },
}

/// The encoder of a file: Conformer (v3, multilingual v1) or Zapformer (v4, multilingual v2).
enum Encoders {
  Conformer(Backend<Encoder, cpu::Encoder>),
  Zap(Backend<zap::Gpu, zap::Encoder>),
}

pub struct Gigaam {
  backend: Encoders,
  frontend: Frontend,
  head: Head,
  tok: Tokenizer,
  /// Words have no `▁`, a space token goes between them: a character vocabulary (`ctc`, `rnnt`)
  /// or Multilingual-v2's pieces.
  chars: bool,
}

/// The encoder's checked metadata.
struct Config {
  conformer: conformer::Config,
  mels: usize,
  /// RoPE base: GigaAM passes `pos_emb_max_len` (5000) as theta.
  theta: f64,
  /// `rnnt` or `ctc`.
  rnnt: bool,
  /// The head's last linear layer and its weight's dims.
  head: (&'static str, Vec<usize>),
}

fn config(g: &Gguf) -> Result<Config> {
  g.check("general.architecture", &["gigaam"])?;
  g.check("stt.gigaam.encoder.self_attention_model", &["rotary"])?;
  g.check("tokenizer.ggml.model", &["bpe", "char"])?;
  g.check("stt.gigaam.encoder.subs_kernel_size", &[5u32])?;
  g.check("stt.gigaam.encoder.subsampling_factor", &[4u32])?;
  g.check("stt.frontend.sample_rate", &[16000u32])?;
  g.check("stt.frontend.n_fft", &[frontend::N_FFT as u32])?;
  g.check("stt.frontend.win_length", &[frontend::N_FFT as u32])?;
  g.check("stt.frontend.hop_length", &[frontend::HOP as u32])?;
  let u = |key: &str| g.get::<u32>(&format!("stt.gigaam.{key}")).map(|v| v as usize);
  let cfg = conformer::Config::load(g, "gigaam", Attention::Rotary, true)?;
  let d = cfg.d;
  let kind = g.get::<&str>("stt.gigaam.head_kind")?;
  let (rnnt, head) = match kind {
    "rnnt" => (true, ("joint.enc", vec![d, u("joint.hidden")?])),
    "ctc" => {
      g.check("stt.gigaam.head.feat_in", &[d as u32])?;
      (false, ("head.ctc", vec![1, d, u("head.num_classes")?]))
    }
    _ => bail!("stt.gigaam.head_kind is {kind:?}, only \"rnnt\" and \"ctc\" are supported"),
  };
  Ok(Config {
    conformer: cfg,
    mels: g.get::<u32>("stt.frontend.num_mels")? as usize,
    theta: u("encoder.pos_emb_max_len")? as f64,
    rnnt,
    head,
  })
}

/// The rotary table for `frames` positions: per position head_dim / 2 cosines, then as many sines.
/// Computed in f64 because Metal's fast-math sin/cos are inaccurate for large angles.
fn rope(frames: usize, hd: usize, theta: f64) -> Vec<f32> {
  (0..frames)
    .flat_map(|t| {
      let angles: Vec<f64> =
        (0..hd / 2).map(|i| t as f64 * theta.powf(-2.0 * i as f64 / hd as f64)).collect();
      let cos = angles.iter().map(|a| a.cos() as f32);
      cos.chain(angles.iter().map(|a| a.sin() as f32)).collect::<Vec<_>>()
    })
    .collect()
}

impl Gigaam {
  pub fn load(g: &Gguf, target: Target) -> Result<Self> {
    if g.optional::<&str>("stt.gigaam.encoder.type")? == Some("zapformer") {
      return Self::load_zap(g, target);
    }
    let cfg = config(g)?;
    let u = |key: &str| g.get::<u32>(&format!("stt.gigaam.{key}")).map(|v| v as usize);
    let tok = Tokenizer::new(&g.array("tokenizer.ggml.tokens")?);
    let chars = g.get::<&str>("tokenizer.ggml.model")? == "char";
    let blank = g.get::<u32>("tokenizer.ggml.blank_token_id")? as usize;
    let classes = if cfg.rnnt { u("joint.num_classes")? } else { u("head.num_classes")? };
    if tok.len() != classes || blank >= classes {
      bail!("vocabulary of {} tokens, {classes} classes, blank {blank}", tok.len());
    }
    let head = if cfg.rnnt {
      g.check("stt.gigaam.joint.activation", &["relu"])?;
      g.check("stt.gigaam.predictor.n_layers", &[1u32])?;
      g.check("stt.gigaam.predictor.vocab", &[classes as u32])?;
      let joint = u("joint.hidden")?;
      Head::Rnnt(Box::new(Decoder::new(g, u("predictor.hidden")?, joint, classes, blank)?))
    } else {
      Head::Ctc { blank }
    };
    let frontend = Frontend::new(g, cfg.mels)?;
    let backend = Backend::new(
      target,
      |gpu| {
        let (name, dims) = &cfg.head;
        Encoder::new(gpu, g, cfg.conformer, cfg.mels, cfg.theta, (name, dims))
      },
      || cpu::Encoder::new(g, config(g)?),
    )?;
    Ok(Self { backend: Encoders::Conformer(backend), frontend, head, tok, chars })
  }

  /// A Zapformer file: always RNN-T with BPE pieces.
  fn load_zap(g: &Gguf, target: Target) -> Result<Self> {
    let cfg = zap::Config::load(g)?;
    let u = |key: &str| g.get::<u32>(&format!("stt.gigaam.{key}")).map(|v| v as usize);
    g.check("stt.gigaam.head_kind", &["rnnt"])?;
    g.check("stt.gigaam.joint.activation", &["relu"])?;
    g.check("stt.gigaam.predictor.n_layers", &[1u32])?;
    g.check("tokenizer.ggml.model", &["bpe"])?;
    let pieces = g.array("tokenizer.ggml.tokens")?;
    let tok = Tokenizer::new(&pieces);
    let chars = !pieces.iter().any(|p: &&str| *p != "▁" && p.starts_with('▁'));
    let blank = g.get::<u32>("tokenizer.ggml.blank_token_id")? as usize;
    let classes = u("joint.num_classes")?;
    if tok.len() != classes || blank >= classes {
      bail!("vocabulary of {} tokens, {classes} classes, blank {blank}", tok.len());
    }
    let joint = u("joint.hidden")?;
    let head =
      Head::Rnnt(Box::new(Decoder::new(g, u("predictor.hidden")?, joint, classes, blank)?));
    let frontend = Frontend::new(g, cfg.mels)?;
    let dims = [cfg.d, joint];
    let backend = Backend::new(
      target,
      |gpu| zap::Gpu::new(gpu, g, cfg.clone(), None, ("joint.enc", &dims)),
      || zap::Encoder::new(g, cfg.clone(), None, ("joint.enc", &dims)),
    )?;
    Ok(Self { backend: Encoders::Zap(backend), frontend, head, tok, chars })
  }

  pub fn chars(&self) -> bool {
    self.chars
  }

  pub fn device(&self) -> &crate::Device {
    match &self.backend {
      Encoders::Conformer(b) => b.device(),
      Encoders::Zap(b) => b.device(),
    }
  }

  pub fn transcribe(&self, pcm: &[f32]) -> Result<Transcript> {
    let mel = self.frontend.compute(pcm);
    if mel.is_empty() {
      return Ok(Transcript::default());
    }
    let enc = match &self.backend {
      Encoders::Conformer(Backend::Gpu(gpu)) => gpu.1.run(&gpu.0, &mel)?,
      Encoders::Conformer(Backend::Ane(model)) => ane::run(model, &mel, self.frontend.mels())?,
      Encoders::Conformer(Backend::Cpu(encoder)) => encoder.run(&mel),
      Encoders::Zap(Backend::Gpu(gpu)) => gpu.1.run(&gpu.0, &mel)?,
      Encoders::Zap(Backend::Ane(_)) => bail!("the Zapformer encoder has no Neural Engine build"),
      Encoders::Zap(Backend::Cpu(encoder)) => encoder.run(&mel),
    };
    let ids = match &self.head {
      Head::Rnnt(decoder) => decoder.decode(&enc),
      Head::Ctc { blank } => decoder::ctc(&enc, self.tok.len(), *blank),
    };
    let (ids, frames): (Vec<usize>, Vec<u32>) =
      ids.into_iter().map(|(id, frame)| (id as usize, frame)).unzip();
    let pieces = self.tok.pieces(&ids);
    // Character vocabularies have a plain space and no `▁`.
    let text = sentencepiece::text(&pieces);
    let tokens: Vec<Token> = (ids.iter().zip(frames).zip(pieces))
      .map(|((&id, frame), piece)| Token { id: id as u32, piece, start_ms: frame * FRAME_MS })
      .collect();
    Ok(Transcript { text, tokens, language: None })
  }
}
