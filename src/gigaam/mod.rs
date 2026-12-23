// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! GigaAM: log-mel frontend on the CPU, an encoder, and one of two heads: RNN-T (greedy decoding on
//! the CPU) or CTC (logits as the encoder's last layer, greedy collapse on the CPU). v3 and
//! Multilingual have a Conformer encoder with rotary attention, v4 and Multilingual-v2 the
//! Zapformer (`zap`), always with RNN-T; both run on the GPU, the CPU or the Neural Engine.
//! The e2e variants use SentencePiece pieces, the others characters. Hotwords bias the RNN-T
//! decoder; the CTC heads ignore them.

pub mod ane;
mod cpu;
mod decoder;
mod encoder;
mod frontend;
pub mod vad;
mod zap;

use decoder::Decoder;
use encoder::Encoder;
use frontend::Frontend;

use crate::ane::{Backend, Target};
use crate::conformer::{self, Attention};
use crate::error::{Result, bail};
use crate::gguf::{Gguf, Tensor};
use crate::hotwords::{self, Boost};
use crate::sentencepiece::{self, Tokenizer};
use crate::{Token, Transcript};

/// Encoder frame length: 10 ms hop × subsampling 4.
const FRAME_MS: u32 = 40;

/// A hotword's bonus per matched token, in logits, for v3's and Multilingual-v2's pieces: the
/// highest that added no errors with unrelated terms on FLEURS (`scripts/wer.py hotwords`).
const BOOST: f32 = 2.0;

/// The bonus for shorter tokens, v4's and characters: the more tokens a word is, the harder a
/// broken match pulls toward a listed one.
const BOOST_SHORT: f32 = 1.0;

enum Head {
  /// The encoder outputs the joint's encoder projection; a hotword's bonus per token, and
  /// whether the vocabulary is characters (a hotword's first letter is no piece of its own).
  Rnnt { decoder: Box<Decoder>, letters: bool, bonus: f32 },
  /// The encoder outputs the logits.
  Ctc { blank: usize },
}

/// The encoder of a file: Conformer (v3, multilingual v1) or Zapformer (v4, multilingual v2).
enum Encoders {
  Conformer(Backend<Encoder, cpu::Encoder>),
  Zap(Backend<zap::Gpu, zap::Encoder>, zap::Config),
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

/// The head a GigaAM file has.
#[derive(Clone, Copy, PartialEq)]
enum HeadSpec {
  /// RNN-T: the encoder outputs the joint's encoder projection.
  Rnnt,
  /// CTC (or the VAD): the encoder outputs the logits.
  Ctc,
}

impl HeadSpec {
  fn rnnt(self) -> bool {
    matches!(self, Self::Rnnt)
  }
}

/// The encoder's checked metadata.
struct Config {
  conformer: conformer::Config,
  mels: usize,
  /// The subsampling convs' kernel: 5, or 3 for the VAD.
  subs: usize,
  /// RoPE base: GigaAM passes `pos_emb_max_len` (5000) as theta.
  theta: f64,
  head_kind: HeadSpec,
  /// The head's last linear layer and its weight's dims.
  head: (&'static str, Vec<usize>),
}

/// Whether `g` holds the Zapformer (v4, Multilingual-v2).
fn zapformer(g: &Gguf) -> bool {
  g.optional::<&str>("stt.gigaam.encoder.type").is_ok_and(|t| t == Some("zapformer"))
}

/// Checks what both encoders share: the frontend and the 40 ms encoder frame.
fn check_frontend(g: &Gguf) -> Result<()> {
  g.check("general.architecture", &["gigaam"])?;
  g.check("stt.gigaam.encoder.subsampling_factor", &[4u32])?;
  g.check("stt.frontend.sample_rate", &[16000u32])?;
  g.check("stt.frontend.n_fft", &[frontend::N_FFT as u32])?;
  g.check("stt.frontend.win_length", &[frontend::N_FFT as u32])?;
  g.check("stt.frontend.hop_length", &[frontend::HOP as u32])
}

fn config(g: &Gguf) -> Result<Config> {
  check_frontend(g)?;
  g.check("stt.gigaam.encoder.self_attention_model", &["rotary"])?;
  let kind = g.get::<&str>("stt.gigaam.head_kind")?;
  if kind != "vad" {
    g.check("tokenizer.ggml.model", &["bpe", "char"])?;
  }

  // The speech-to-text models subsample with kernel 5, as their Neural Engine program does.
  let subs = if kind == "vad" { 3 } else { 5 };
  g.check("stt.gigaam.encoder.subs_kernel_size", &[subs as u32])?;
  let u = |key: &str| g.get::<u32>(&format!("stt.gigaam.{key}")).map(|v| v as usize);
  let cfg = conformer::Config::load(g, "gigaam", Attention::Rotary, true)?;
  let d = cfg.d;
  let (head_kind, head) = match kind {
    "rnnt" => (HeadSpec::Rnnt, ("joint.enc", vec![d, u("joint.hidden")?])),
    "ctc" | "vad" => {
      g.check("stt.gigaam.head.feat_in", &[d as u32])?;
      (HeadSpec::Ctc, ("head.ctc", vec![1, d, u("head.num_classes")?]))
    }
    _ => bail!("stt.gigaam.head_kind is {kind:?}, only \"rnnt\" and \"ctc\" are supported"),
  };
  Ok(Config {
    conformer: cfg,
    mels: g.get::<u32>("stt.frontend.num_mels")? as usize,
    subs,
    theta: u("encoder.pos_emb_max_len")? as f64,
    head_kind,
    head,
  })
}

/// The weight of the head's linear layer `name`, as `dims`, and its bias. A head of one output,
/// the VAD's `[1, d, 1]`, is stored as `[1, d]`: ggml drops a tensor's trailing dims of 1.
fn head<'a>(g: &'a Gguf, name: &str, dims: &'a [usize]) -> Result<(Tensor<'a>, Vec<f32>)> {
  let stored = match dims {
    [.., 1] => &dims[..dims.len() - 1],
    _ => dims,
  };
  let mut w = g.tensor(&format!("{name}.weight"), stored)?;
  w.dims = dims;
  let b = g.tensor(&format!("{name}.bias"), &dims[dims.len() - 1..])?.to_f32()?;
  Ok((w, b))
}

/// The tokenizer of a head of `classes` outputs, and its blank, from its `pieces`.
fn vocabulary(pieces: &[&str], g: &Gguf, classes: usize) -> Result<(Tokenizer, usize)> {
  let tok = Tokenizer::new(pieces);
  let blank = g.get::<u32>("tokenizer.ggml.blank_token_id")? as usize;
  let types = g.array::<i32>("tokenizer.ggml.token_type")?;
  if tok.len() != classes || blank >= classes || types.len() != classes {
    bail!(
      "vocabulary of {} tokens, {} types, {classes} classes, blank {blank}",
      tok.len(),
      types.len()
    );
  }

  let scores = g.optional_array::<f32>("tokenizer.ggml.scores")?;
  Ok((tok.spelling(&types, scores), blank))
}

/// The RNN-T head of `classes` outputs: its predictor and joint, blank's logit lowered by
/// `penalty` past the start.
fn rnnt(
  g: &Gguf,
  classes: usize,
  blank: usize,
  penalty: f32,
  letters: bool,
  bonus: f32,
) -> Result<Head> {
  let u = |key: &str| g.get::<u32>(&format!("stt.gigaam.{key}")).map(|v| v as usize);
  g.check("stt.gigaam.joint.activation", &["relu"])?;
  g.check("stt.gigaam.predictor.n_layers", &[1u32])?;
  g.check("stt.gigaam.predictor.vocab", &[classes as u32])?;
  let (hidden, joint) = (u("predictor.hidden")?, u("joint.hidden")?);
  let decoder = Decoder::new(g, hidden, joint, classes, blank, penalty)?;
  Ok(Head::Rnnt { decoder: Box::new(decoder), letters, bonus })
}

/// The rotary table for `frames` positions: per position head_dim / 2 cosines, then as many sines.
/// Computed in f64 because Metal's fast-math sin/cos are inaccurate for large angles.
fn rope(frames: usize, hd: usize, theta: f64) -> Vec<f32> {
  // Each pair's frequency, `theta^(−2i / hd)`, once: the angle is the position times it.
  let inv: Vec<f64> = (0..hd / 2).map(|i| theta.powf(-2.0 * i as f64 / hd as f64)).collect();
  let mut table = Vec::with_capacity(frames * hd);
  for t in 0..frames {
    let angles = inv.iter().map(|&inv| t as f64 * inv);
    table.extend(angles.clone().map(|a| a.cos() as f32).chain(angles.map(|a| a.sin() as f32)));
  }

  table
}

impl Gigaam {
  pub fn load(g: &Gguf, target: Target) -> Result<Self> {
    if zapformer(g) {
      return Self::load_zap(g, target);
    }

    let cfg = config(g)?;
    let u = |key: &str| g.get::<u32>(&format!("stt.gigaam.{key}")).map(|v| v as usize);
    let classes =
      if cfg.head_kind.rnnt() { u("joint.num_classes")? } else { u("head.num_classes")? };
    let pieces = g.array::<&str>("tokenizer.ggml.tokens")?;
    let (tok, blank) = vocabulary(&pieces, g, classes)?;
    let chars = g.get::<&str>("tokenizer.ggml.model")? == "char";
    let (letters, bonus) = (chars, if chars { BOOST_SHORT } else { BOOST });
    let head = if cfg.head_kind.rnnt() {
      rnnt(g, classes, blank, 0.0, letters, bonus)?
    } else {
      Head::Ctc { blank }
    };
    let frontend = Frontend::new(g, cfg.mels)?;
    let backend = Backend::new(
      target,
      |gpu| {
        let (name, dims) = &cfg.head;
        Encoder::new(gpu, g, cfg.conformer, (cfg.mels, cfg.subs), cfg.theta, (name, dims))
      },
      || cpu::Encoder::new(g, config(g)?),
    )?;
    let backend = Encoders::Conformer(backend);
    Ok(Self { backend, frontend, head, tok, chars })
  }

  /// A Zapformer file: RNN-T over SentencePiece pieces.
  fn load_zap(g: &Gguf, target: Target) -> Result<Self> {
    check_frontend(g)?;
    g.check("stt.gigaam.head_kind", &["rnnt"])?;
    g.check("tokenizer.ggml.model", &["bpe"])?;

    let cfg = zap::Config::load(g)?;
    let classes = g.get::<u32>("stt.gigaam.joint.num_classes")? as usize;
    let pieces = g.array::<&str>("tokenizer.ggml.tokens")?;
    let (tok, blank) = vocabulary(&pieces, g, classes)?;

    // Multilingual-v2's pieces carry no `▁`: a `▁` token goes between words, as a space token
    // goes in a character vocabulary.
    let chars = !pieces.iter().any(|p| *p != "▁" && p.starts_with('▁'));
    // Multilingual-v2's 4k pieces are longer than v4's 1k.
    let bonus = if chars { BOOST } else { BOOST_SHORT };
    // Measured on v4 only.
    let penalty = if chars { 0.0 } else { decoder::BLANK_PENALTY };

    let head = rnnt(g, classes, blank, penalty, false, bonus)?;
    let frontend = Frontend::new(g, cfg.mels)?;
    let joint = g.get::<u32>("stt.gigaam.joint.hidden")? as usize;
    let backend = Backend::new(
      target,
      |gpu| zap::Gpu::new(gpu, g, &cfg, joint),
      || zap::Encoder::new(g, &cfg, joint),
    )?;
    let backend = Encoders::Zap(backend, cfg);
    Ok(Self { backend, frontend, head, tok, chars })
  }

  pub fn chars(&self) -> bool {
    self.chars
  }

  /// Whether its head is RNN-T, which hotwords steer.
  #[cfg(feature = "hub")]
  pub fn rnnt(&self) -> bool {
    matches!(self.head, Head::Rnnt { .. })
  }

  /// The decoder's bias toward `terms`; `None` for a CTC head, or when it spells none of them.
  pub fn boost(&self, terms: &[String]) -> Option<Boost> {
    match self.head {
      Head::Rnnt { letters, bonus, .. } => {
        hotwords::build(&self.tok, terms, bonus, letters as usize)
      }
      Head::Ctc { .. } => None,
    }
  }

  pub fn device(&self) -> &crate::Device {
    match &self.backend {
      Encoders::Conformer(b) => b.device(),
      Encoders::Zap(b, _) => b.device(),
    }
  }

  pub fn transcribe(&self, pcm: &[f32], boost: Option<&Boost>) -> Result<Transcript> {
    let mel = self.frontend.compute(pcm);
    if mel.is_empty() {
      return Ok(Transcript::default());
    }
    let enc = match &self.backend {
      Encoders::Conformer(Backend::Gpu(gpu)) => gpu.1.run(&gpu.0, &mel)?,
      Encoders::Conformer(Backend::Ane(model)) => ane::run(model, &mel, self.frontend.mels())?,
      Encoders::Conformer(Backend::Cpu(encoder)) => encoder.run(&mel),
      Encoders::Zap(Backend::Gpu(gpu), _) => gpu.1.run(&gpu.0, &mel)?,
      Encoders::Zap(Backend::Ane(model), cfg) => ane::run_zap(model, &mel, cfg)?,
      Encoders::Zap(Backend::Cpu(encoder), _) => encoder.run(&mel),
    };
    let ids = match &self.head {
      Head::Rnnt { decoder, .. } => decoder.decode(&enc, boost),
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
    Ok(Transcript { text, tokens, language: None, ..Default::default() })
  }
}

#[cfg(test)]
mod tests {
  /// The reused frequencies give the table of computing every angle afresh, bit for bit.
  #[test]
  fn rope_reuses_frequencies_exactly() {
    fn once(frames: usize, hd: usize, theta: f64) -> Vec<f32> {
      (0..frames)
        .flat_map(|t| {
          let angles: Vec<f64> =
            (0..hd / 2).map(|i| t as f64 * theta.powf(-2.0 * i as f64 / hd as f64)).collect();
          let cos = angles.iter().map(|a| a.cos() as f32);
          cos.chain(angles.iter().map(|a| a.sin() as f32)).collect::<Vec<_>>()
        })
        .collect()
    }
    for (frames, hd, theta) in [(0, 8, 10000.0), (1, 2, 10.0), (17, 32, 5000.0), (5, 6, 500.0)] {
      assert_eq!(super::rope(frames, hd, theta), once(frames, hd, theta), "{frames} {hd} {theta}");
    }
  }
}
