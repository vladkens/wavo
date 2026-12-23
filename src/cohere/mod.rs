// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Cohere Transcribe 2: Parakeet's log-mel frontend on the CPU, a Conformer encoder (8× conv
//! subsampling, RMS norms, SwiGLU FFNs, rotary attention over RMS-normed heads) and an
//! autoregressive decoder, both on the GPU or the CPU, or the encoder on the Neural Engine and the
//! decoder on the GPU; greedy as transcribe.cpp runs it
//! (`src/arch/cohere_v2/model.cpp`): the prompt `▁ <|startofcontext|> <|startoftranscript|>
//! <|pnc|>` with the style and the language, decoding stops at `<|endoftext|>` or when the sequence
//! fills `generation.max_length`, with no repetition guard. Audio past 35 s is cut into pieces of
//! up to 35 s at the quietest 100 ms of the last 5 s before each 35 s mark (`longform.cpp`). The
//! text has no timestamps: the tokens of a piece start where it does.

pub mod ane;
mod cpu;
mod encoder;

use std::ops::Range;

use encoder::Encoder;

use crate::ane::{Compute, Target};
use crate::conformer::{self, Attention, Buffers};
use crate::cpu::transformer as on_cpu;
use crate::error::{Result, bail};
use crate::gguf::Gguf;
use crate::gpu::{ArenaSlot, Buffer, ConvNorm, Gpu, Groups, half};
use crate::parakeet::frontend::{self, Frontend, HOP, MELS};
use crate::sentencepiece::{self, Tokenizer};
use crate::split::chinese_or_japanese;
use crate::transformer::{self, Decoder, Steps, rope_table};
use crate::{Token, Transcript};

const ARCH: &str = "cohere_v2";
/// Decoder steps in one GPU pass, each on the token the one before chose: the CPU waits for the
/// GPU once per pass, and the steps after `<|endoftext|>` are thrown away.
const AHEAD: usize = 4;
/// The longest `generation.max_length` a file may set: the decoder's `max_position_embeddings`.
const MAX_CONTEXT: usize = 4096;
/// The longest piece a file may set, in seconds: the encoder's 5000 positions are 400 s.
const MAX_CLIP: f32 = 120.0;

pub struct Cohere {
  frontend: Frontend,
  tok: Tokenizer,
  /// Tokens left out of the text: unknown and control ones.
  special: Vec<bool>,
  /// The prompt before the style and the language.
  prefix: Vec<u32>,
  /// `<|verbatim|>` and `<|clean|>`.
  styles: [u32; 2],
  /// Language codes and their tokens; `<|unklang|>` when none is given.
  languages: Vec<(String, u32)>,
  auto: u32,
  /// Languages whose pieces join without a space.
  no_space: Vec<String>,
  eos: usize,
  /// The longest sequence, the prompt included.
  context: usize,
  chunks: Chunks,
  /// The encoder's and decoder's rotary frequency bases (θ).
  enc_theta: f32,
  dec_theta: f32,
  backend: Compute<OnGpu, OnCpu>,
}

/// The encoder of a Cohere Transcribe model: on the GPU, or on the Neural Engine (with the
/// decoder on the GPU).
enum CohereEncoder {
  Gpu(Box<Encoder>),
  Ane(crate::ane::Model),
}

impl CohereEncoder {
  /// The device the encoder runs on: the Neural Engine's model makes the whole model report it.
  fn device<'a>(&'a self, gpu: &'a Gpu) -> &'a crate::Device {
    match self {
      Self::Gpu(_) => gpu.info(),
      Self::Ane(_) => crate::ane::device(),
    }
  }
}

struct OnGpu {
  encoder: CohereEncoder,
  decoder: Decoder,
  arena: ArenaSlot<Arena>,
}

struct OnCpu {
  encoder: cpu::Encoder,
  decoder: on_cpu::Decoder,
  /// Rotary tables, the encoder's for the longest piece's frames, the decoder's for its context.
  enc_table: Vec<f32>,
  dec_table: Vec<f32>,
}

/// Activations, caches and the bind groups recorded over them, for the longest piece so far.
struct Arena {
  /// Encoder frames the buffers hold.
  frames: usize,
  /// The encoder's activations and its mel on the GPU, or nothing on the Neural Engine, whose
  /// output the encoder writes to `out`.
  enc: EncBuffers,
  /// The encoder's output in the decoder's width.
  out: Buffer,
  /// The decoder's cross K/V before they go to their caches, `[frames][2·d]`.
  cross: Buffer,
  dec: Steps,
  /// The decoder's rotary table.
  rope: Buffer,
  /// The tokens of a pass, as the bits of floats: the first pass's prompt, else the token before
  /// it, then the ones it chooses.
  ids: Buffer,
  read: Buffer,
  first: Groups,
  steps: Groups,
}

/// The encoder's buffers, one per [`CohereEncoder`] variant.
enum EncBuffers {
  /// The GPU encoder's activations and the mel it reads.
  Gpu { buffers: Box<Buffers>, mel: Buffer },
  /// The Neural Engine's encoder writes its output to `Arena::out`.
  Ane,
}

/// The long-form cut (`longform.cpp`): pieces of up to `size` samples, each ending at the quietest
/// `window` samples in its last `context`.
struct Chunks {
  size: usize,
  context: usize,
  window: usize,
}

impl Cohere {
  pub fn load(g: &Gguf, target: Target) -> Result<Self> {
    let key = |name: &str| format!("stt.{ARCH}.{name}");
    let u = |name: &str| g.get::<u32>(&key(name)).map(|v| v as usize);
    frontend::check(g)?;
    for (name, want) in [
      ("encoder.norm", "rms_norm"),
      ("encoder.ffn_act", "swiglu_silu"),
      ("encoder.rope_style", "neox"),
      ("encoder.conv_act", "silu"),
      ("encoder.subsampling_act", "silu"),
      ("decoder.ffn_act", "swiglu_silu"),
      ("decoder.rope_style", "neox"),
      ("generation.strategy", "greedy"),
      ("prompt.default_transcript_style", "verbatim"),
    ] {
      g.check(&key(name), &[want])?;
    }
    for (name, want) in [
      ("encoder.mlp_bias", true),
      ("encoder.attention_bias", false),
      ("encoder.attention_output_bias", true),
      ("encoder.qk_norm", true),
      ("encoder.conv_bias", true),
      ("decoder.mlp_bias", false),
      ("decoder.attention_bias", false),
      ("decoder.qk_norm", true),
      ("decoder.tied_head", true),
    ] {
      g.check(&key(name), &[want])?;
    }
    for (name, want) in
      [("subsampling_factor", 8), ("subsampling_kernel", 3), ("subsampling_stride", 2)]
    {
      g.check(&key(&format!("encoder.{name}")), &[want as u32])?;
    }
    // `batch_norm`, the frontend's log and its normalization have these built in.
    g.check(&key("encoder.ffn_residual_scale"), &[0.5f32])?;
    g.check(&key("encoder.conv_bn_eps"), &[1e-5f32])?;
    g.check(&key("frontend.normalize_eps"), &[1e-5f32])?;
    g.check(&key("frontend.log_zero_guard"), &[1.0 / (1 << 24) as f32])?;
    g.check("tokenizer.ggml.model", &["bpe"])?;

    let enc = encoder_config(g)?;
    let (d, heads) = (u("decoder.d_model")?, u("decoder.n_heads")?);
    let dec = transformer::Config {
      d,
      heads,
      layers: u("decoder.n_layers")?,
      d_ff: u("decoder.d_ff")?,
      bias: false,
      position: transformer::Position::Rope { dims: d / heads.max(1), neox: true },
      ffn: transformer::Ffn::SwiGlu,
      kv_heads: u("decoder.n_kv_heads")?,
      norm: transformer::Norm::Rms { eps: g.get::<f32>(&key("decoder.rms_norm_eps"))? },
    };
    // `attend` keeps a head of up to 128; GQA shares each K/V head among as many q heads.
    if heads == 0
      || u("encoder.head_dim")? != enc.head_dim()
      || u("decoder.head_dim")? != dec.head_dim()
      || dec.head_dim() * heads != d
      || dec.head_dim() > 128
      || u("decoder.cross_n_heads")? != heads
      || dec.kv_heads == 0
      || !heads.is_multiple_of(dec.kv_heads)
      || u("decoder.encoder_d_model")? != enc.d
    {
      bail!("unsupported shape: decoder d_model {d}, {heads} heads, {} K/V heads", dec.kv_heads);
    }

    let vocab = g.array::<&str>("tokenizer.ggml.tokens")?;
    let types = g.array::<i32>("tokenizer.ggml.token_type")?;
    let eos = g.get::<u32>("tokenizer.ggml.eos_token_id")? as usize;
    if types.len() != vocab.len() || u("decoder.vocab_size")? != vocab.len() || eos >= vocab.len() {
      bail!("vocabulary of {} tokens, {} token types, eos {eos}", vocab.len(), types.len());
    }
    // SentencePiece token types 2 and 3: unknown and control.
    let special = types.iter().map(|t| matches!(t, 2 | 3)).collect();
    let tok = Tokenizer::new(&vocab);

    let prefix = g.array::<u32>(&key("prompt.prefix_token_ids"))?;
    let codes = g.array::<&str>(&key("prompt.languages"))?;
    let ids = g.array::<u32>(&key("prompt.language_token_ids"))?;
    let styles = g.array::<u32>(&key("prompt.transcript_style_token_ids"))?;
    if g.array::<&str>(&key("prompt.transcript_styles"))? != ["verbatim", "clean"] {
      bail!("{}: expected verbatim and clean", key("prompt.transcript_styles"));
    }
    let languages: Vec<_> = codes.iter().map(|c| c.to_string()).zip(ids).collect();
    let listed = g.array::<&str>("general.languages")?;
    if codes.len() != languages.len()
      || styles.len() != 2
      || listed.iter().any(|l| !codes.contains(l))
    {
      bail!("prompt languages {codes:?} differ from general.languages {listed:?}");
    }
    let auto = g.get::<u32>(&key("prompt.auto_language_token_id"))?;
    // The decoder's rotary table and K/V caches are as long as the context.
    let context = u("generation.max_length")?;
    if context > MAX_CONTEXT {
      bail!("{}: {context} tokens, past {MAX_CONTEXT}", key("generation.max_length"));
    }
    let mut tokens = prefix.iter().chain(&styles).chain(languages.iter().map(|l| &l.1));
    if tokens.any(|&t| t as usize >= vocab.len())
      || auto as usize >= vocab.len()
      || prefix.len() + 3 > context
    {
      bail!("prompt tokens out of the vocabulary, or longer than the context of {context}");
    }
    let no_space = g.array::<&str>(&key("no_space_languages"))?;

    let secs = |name: &str| g.get::<f32>(&key(&format!("chunk.{name}")));
    let (clip, overlap) = (secs("max_audio_clip_s")?, secs("overlap_s")?);
    // The encoder attends over a whole piece, in memory square in its length.
    if !(0.0 <= overlap && overlap < clip && clip <= MAX_CLIP) {
      bail!("pieces of {clip} s overlapping by {overlap} s: up to {MAX_CLIP} s, overlapping less");
    }
    let rate = |s: f32| (s as f64 * 16000.0).round() as usize;
    let chunks = Chunks {
      size: rate(clip).max(1),
      context: rate(overlap).max(1),
      window: u("chunk.energy_window_samples")?.max(1),
    };

    let theta = |part: &str| g.get::<f32>(&key(&format!("{part}.rope_theta")));
    let (enc_theta, dec_theta) = (theta("encoder")?, theta("decoder")?);
    let ch = u("encoder.subsampling_channels")?;
    // On the Neural Engine the decoder runs on the GPU wavo picks.
    let (target, ane) = match target {
      Target::Ane(model) => (Target::Gpu(None), Some(model)),
      target => (target, None),
    };
    let gpu = |gpu: &Gpu| {
      let encoder = match ane {
        Some(model) => CohereEncoder::Ane(model),
        None => CohereEncoder::Gpu(Box::new(Encoder::load(gpu, g, enc, ch, d)?)),
      };
      let decoder = Decoder::load(gpu, g, dec, vocab.len(), context)?;
      Ok(OnGpu { encoder, decoder, arena: ArenaSlot::new() })
    };
    let cpu = || {
      let encoder = cpu::Encoder::load(g, enc, ch, d)?;
      let decoder = on_cpu::Decoder::load(g, dec, vocab.len(), context)?;
      // Encoder frames of the longest piece, rounded up as `on_gpu` does.
      let frames = half(half(half(chunks.size / HOP + 1))).next_multiple_of(64);
      let enc_table = rope_table(enc_theta, enc.head_dim(), frames);
      let dec_table = rope_table(dec_theta, dec.head_dim(), context);
      Ok(OnCpu { encoder, decoder, enc_table, dec_table })
    };
    let backend = Compute::new(target.try_into()?, gpu, cpu)?;
    Ok(Self {
      frontend: Frontend::new(),
      tok,
      special,
      prefix,
      styles: [styles[0], styles[1]],
      languages,
      auto,
      no_space: no_space.iter().map(|l| l.to_string()).collect(),
      eos,
      context,
      chunks,
      enc_theta,
      dec_theta,
      backend,
    })
  }

  pub fn device(&self) -> &crate::Device {
    match &self.backend {
      Compute::Gpu(b) => b.1.encoder.device(&b.0),
      Compute::Cpu(_) => self.backend.device(),
    }
  }

  /// Transcribes `pcm` in `language` (one of `general.languages`), or in the one the model hears
  /// with `None`; with `clean`, without fillers and false starts.
  pub fn transcribe(&self, pcm: &[f32], language: Option<&str>, clean: bool) -> Result<Transcript> {
    let lang = match language {
      Some(code) => match self.languages.iter().find(|l| l.0 == code) {
        Some(l) => l.1,
        None => bail!("language {code:?} has no prompt token"),
      },
      None => self.auto,
    };
    let mut prompt = self.prefix.clone();
    prompt.extend([self.styles[clean as usize], lang]);

    let mut texts = Vec::new();
    let mut tokens = Vec::new();
    for span in self.chunks.split(pcm) {
      let start_ms = (span.start / 16) as u32;
      let ids: Vec<usize> =
        (self.piece(&pcm[span], &prompt)?.into_iter()).filter(|&id| !self.special[id]).collect();
      let pieces = self.tok.pieces(&ids);
      let text = sentencepiece::text(&pieces).trim().to_string();
      // A piece of silence can be a lone `▁`: no text, no tokens.
      if text.is_empty() {
        continue;
      }
      texts.push(text);
      let token = |(&id, piece): (&usize, String)| Token { id: id as u32, piece, start_ms };
      tokens.extend(ids.iter().zip(pieces).map(token));
    }

    let no_space = match language {
      Some(code) => self.no_space.iter().any(|l| l == code),
      None => chinese_or_japanese(&texts.concat()),
    };
    let text = texts.join(if no_space { "" } else { " " });
    Ok(Transcript { text, tokens, language: language.map(str::to_string), ..Default::default() })
  }

  /// The tokens of one piece after `prompt`, up to `<|endoftext|>`; none for audio too short for
  /// the frontend.
  fn piece(&self, pcm: &[f32], prompt: &[u32]) -> Result<Vec<usize>> {
    let mel = self.frontend.compute(pcm);
    if mel.is_empty() {
      return Ok(Vec::new());
    }
    // As the reference's masks: the last mel frame is padding.
    let valid = mel.len() / MELS - 1;
    let t = half(half(half(valid)));
    match &self.backend {
      Compute::Gpu(b) => self.on_gpu(&b.0, &b.1, &mel, valid, t, prompt),
      Compute::Cpu(on) => {
        let enc = on.encoder.run(&mel, valid, t, &on.enc_table);
        let mut cache = on.decoder.cache(&enc, t);
        let table = Some(&on.dec_table[..]);
        let last = prompt.len() - 1;
        for (pos, &token) in prompt[..last].iter().enumerate() {
          on.decoder.step(&mut cache, token as usize, pos, table, false);
        }
        self.greedy(prompt[last] as usize, last, |token, pos, _| {
          Ok(vec![argmax(&on.decoder.step(&mut cache, token, pos, table, true))])
        })
      }
    }
  }

  /// As the reference's loop: `step(token, pos, room)` gives the token after `token` at `pos`, and
  /// may go on with the ones after it, each from the one before, up to `room` in all (the steps
  /// the context has room for); from the prompt's last token at `pos`, until `<|endoftext|>` or the
  /// context is full.
  fn greedy(
    &self,
    last: usize,
    pos: usize,
    mut step: impl FnMut(usize, usize, usize) -> Result<Vec<usize>>,
  ) -> Result<Vec<usize>> {
    let mut ids = Vec::new();
    let mut token = last;
    loop {
      let at = pos + ids.len();
      for next in step(token, at, self.context - 1 - at)? {
        if next == self.eos {
          return Ok(ids);
        }
        ids.push(next);
        if pos + 1 + ids.len() >= self.context {
          return Ok(ids);
        }
      }
      token = ids[ids.len() - 1];
    }
  }

  fn on_gpu(
    &self,
    gpu: &Gpu,
    on: &OnGpu,
    mel: &[f32],
    valid: usize,
    t: usize,
    prompt: &[u32],
  ) -> Result<Vec<usize>> {
    let mel_frames = mel.len() / MELS;
    // Sized for all mel frames: the buffers hold 8 of them per encoder frame.
    let all = half(half(half(mel_frames)));
    let mut arena = on
      .arena
      .get_or_rebuild(|a| a.frames >= all, || self.arena(gpu, on, all.next_multiple_of(64)));
    let a = arena.as_mut().expect("the arena is built when missing");
    // The arena is built for the encoder the model loaded with.
    match &on.encoder {
      CohereEncoder::Gpu(_) => {
        if let EncBuffers::Gpu { mel: buffer, .. } = &mut a.enc {
          gpu.write(buffer, mel);
        }
      }
      CohereEncoder::Ane(model) => {
        let x = ane::run(model, mel, valid, t)?;
        gpu.write(&a.out, &x);
      }
    }
    let bits: Vec<f32> = prompt.iter().map(|&id| f32::from_bits(id)).collect();
    gpu.write(&a.ids, &bits);
    let Arena { enc, out, cross, dec, rope, ids, read, first, steps, .. } = a;
    let (enc, out, cross, dec, rope, ids) = (&*enc, &*out, &*cross, &*dec, &*rope, &*ids);
    let frames = [mel_frames, valid];
    let vocab = on.decoder.vocab;
    let last = prompt.len() - 1;
    // The encoder, the cross K/V, the prompt and its first steps in one pass, the steps after in
    // passes of their own. A step reads its token from `ids` and leaves the next in the slot after.
    self.greedy(prompt[last] as usize, last, |token, pos, room| {
      let (n, at) = (AHEAD.min(room), if pos == last { last } else { 0 });
      if pos != last {
        gpu.write(ids, &[f32::from_bits(token as u32)]);
      }
      let groups = if pos == last { &mut *first } else { &mut *steps };
      let got = gpu.run(groups, ids, read, at + n + 1, |p| {
        if pos == last {
          if let (CohereEncoder::Gpu(encoder), EncBuffers::Gpu { buffers, mel }) =
            (&on.encoder, enc)
          {
            encoder.record(p, buffers, mel, frames, t, out);
          }
          on.decoder.record_cross(p, dec, out, cross, t);
          for i in 0..last {
            on.decoder.record_step(p, dec, (ids, i), i, t, Some(rope), false);
          }
        }
        for i in 0..n {
          on.decoder.record_step(p, dec, (ids, at + i), pos + i, t, Some(rope), true);
          p.argmax(&dec.logits, (ids, at + i + 1), vocab);
        }
      })?;
      Ok(got[at + 1..].iter().map(|x| x.to_bits() as usize).collect())
    })
  }

  /// Buffers for up to `frames` encoder frames.
  fn arena(&self, gpu: &Gpu, on: &OnGpu, frames: usize) -> Arena {
    let d = on.decoder.cfg.d;
    let dec_table = rope_table(self.dec_theta, on.decoder.cfg.head_dim(), self.context);
    let rope = gpu.buffer(dec_table.len());
    gpu.write(&rope, &dec_table);
    let enc = match &on.encoder {
      CohereEncoder::Gpu(e) => {
        let table = rope_table(self.enc_theta, e.conformer.cfg.head_dim(), frames);
        let buffers = Box::new(e.buffers(gpu, frames, d, &table));
        EncBuffers::Gpu { buffers, mel: gpu.buffer(8 * frames * MELS) }
      }
      CohereEncoder::Ane(_) => EncBuffers::Ane,
    };
    Arena {
      frames,
      enc,
      out: gpu.buffer(frames * d),
      cross: gpu.buffer(frames * 2 * d),
      dec: on.decoder.steps(gpu, frames),
      rope,
      ids: gpu.buffer(self.prefix.len() + 2 + AHEAD),
      read: gpu.readback(self.prefix.len() + 2 + AHEAD),
      first: Groups::new(),
      steps: Groups::new(),
    }
  }
}

impl Chunks {
  /// The pieces of `pcm`, as `longform.cpp`'s `split_audio_chunks_energy` cuts it (the reference
  /// takes audio up to 30 s whole before it, the same as the cut does).
  fn split(&self, pcm: &[f32]) -> Vec<Range<usize>> {
    let total = pcm.len();
    let mut out = Vec::new();
    let mut at = 0;
    while at < total {
      if at + self.size >= total {
        out.push(at..total);
        break;
      }
      let start = if self.size > self.context { at + self.size - self.context } else { at };
      let end = (at + self.size).min(total);
      let split = match end <= start {
        true => at + self.size,
        false => self.quietest(&pcm[start..end]) + start,
      };
      let split = split.min(total).max(at + 1);
      out.push(at..split);
      at = split;
    }
    out
  }

  /// The start of the quietest of the windows from the start of `pcm`, `window` apart (the first
  /// on a tie), as `_find_split_point_energy`: the window's RMS from f32 squares, their mean in
  /// f64 rounded to f32; the middle when `pcm` is no longer than a window.
  fn quietest(&self, pcm: &[f32]) -> usize {
    let w = self.window;
    if pcm.len() <= w {
      return pcm.len() / 2;
    }
    let mut best = (f32::INFINITY, 0);
    for i in (0..pcm.len() - w).step_by(w) {
      let sum: f64 = pcm[i..i + w].iter().map(|x| (x * x) as f64).sum();
      let rms = ((sum / w as f64) as f32).sqrt();
      if rms < best.0 {
        best = (rms, i);
      }
    }
    best.1
  }
}

/// The index of the largest logit, the lowest on a tie, as the GPU's `argmax`.
use crate::cpu::argmax;

/// Whether the model has a Neural Engine program: the nano (768 wide), not yet the 2B, whose one
/// program (1.8 GB with 8-bit weights) is over the ~1 GiB an M2's Neural Engine takes.
pub fn neural_engine(g: &Gguf) -> bool {
  g.get::<u32>(&format!("stt.{ARCH}.encoder.d_model")).is_ok_and(|d| d <= 768)
}

/// The encoder's shape from `stt.cohere_v2.encoder.*`.
fn encoder_config(g: &Gguf) -> Result<conformer::Config> {
  let u = |name: &str| g.get::<u32>(&format!("stt.{ARCH}.encoder.{name}")).map(|v| v as usize);
  let cfg = conformer::Config {
    layers: u("n_layers")?,
    d: u("d_model")?,
    heads: u("n_heads")?,
    d_ff: u("d_ff")?,
    kernel: u("conv_kernel")?,
    conv_norm: ConvNorm::Affine,
    attention: Attention::Normed,
    bias: true,
    rms: Some(g.get::<f32>(&format!("stt.{ARCH}.encoder.rms_norm_eps"))?),
    gated: true,
  };
  cfg.check()?;
  Ok(cfg)
}
