// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Canary-Qwen: NeMo's SALM, a FastConformer perception encoder, a linear projection and the
//! Qwen3 decoder, which reads the projection's rows where the prompt has
//! `<|audioplaceholder|>` tokens. The prompt is Qwen's chat template around
//! `Transcribe the following: <|audioplaceholder|>`; decoding is greedy until `<|im_end|>` or
//! the decode budget. English only, with no timestamps.

mod cpu;
mod encoder;
mod frontend;

use std::sync::{Mutex, PoisonError};

use encoder::Encoder;
use frontend::Frontend;

use crate::ane::{Backend, Target};
use crate::conformer::{Attention, Config as EncConfig};
use crate::error::{Error, Result, bail};
use crate::gguf::Gguf;
use crate::gpu::{Buffer, ConvNorm, Gpu, Groups, Recorded};
use crate::qwen3::cpu as on_cpu;
use crate::qwen3::lm::{self, Lm};
use crate::transformer::rope_table;
use crate::whisper::tokenizer::{self, Merges, Tokenizer};
use crate::{Token, Transcript};

/// Decoder steps in one GPU pass, each on the token the one before chose.
const AHEAD: usize = 4;
/// The generation budget's floor, and what the prompt must leave room for.
const RESERVE: usize = 256;
/// The budget's tokens per second of audio.
const PER_SECOND: usize = 12;
/// Milliseconds of audio per encoder frame: 8 mel frames of 10 ms.
const FRAME_MS: usize = 80;

pub struct CanaryQwen {
  frontend: Frontend,
  tok: Tokenizer,
  /// The prompt up to the audio placeholders, and from after them.
  prefix: Vec<u32>,
  suffix: Vec<u32>,
  eos: u32,
  /// The longest sequence, the prompt included.
  context: usize,
  theta: f32,
  hd: usize,
  backend: Backend<OnGpu, OnCpu>,
}

struct OnGpu {
  encoder: Encoder,
  lm: Lm,
  arena: Mutex<Option<Arena>>,
}

struct OnCpu {
  encoder: cpu::Encoder,
  lm: on_cpu::Lm,
}

/// The decoder's activations, cache and the bind groups recorded over them, for the longest call
/// so far, and whether the cache already holds the prefix's K and V.
struct Arena {
  rows: usize,
  cols: usize,
  len: usize,
  lm: lm::Buffers,
  /// The prompt's token ids, then a pass's steps', as the bits of floats.
  ids: Buffer,
  read: Buffer,
  /// `prefix`'s K and V, the prompt's first rows with the first steps, and a pass of steps alone.
  prefix_groups: Groups,
  first_groups: Groups,
  step_groups: Groups,
  /// Whether the cache holds the prefix's K and V, which never change: a new `Arena` holds none.
  prefix_cached: bool,
  /// `prefix` then `suffix` as float bits, written to `ids` on each call.
  bits: Vec<f32>,
}

/// The shapes and constants of a Canary-Qwen GGUF.
struct Config {
  enc: EncConfig,
  ch: usize,
  lm: lm::Config,
  /// The perception projection's width, the decoder's hidden size.
  proj: usize,
  /// Whether the perception projection has a bias.
  proj_bias: bool,
  context: usize,
  theta: f32,
  locator: u32,
  vocab: usize,
}

/// Encoder frames of `mel_frames` mel frames: three stride-2 convs, as NeMo's `get_seq_len`.
fn encoder_frames(mel_frames: usize) -> usize {
  crate::gpu::half(crate::gpu::half(crate::gpu::half(mel_frames)))
}

/// The prompt: `prefix`, `audio` placeholders, `suffix`.
#[cfg(test)]
fn prompt(prefix: &[u32], audio: usize, locator: u32, suffix: &[u32]) -> Vec<u32> {
  let mut ids = Vec::with_capacity(prefix.len() + audio + suffix.len());
  ids.extend_from_slice(prefix);
  ids.extend(std::iter::repeat_n(locator, audio));
  ids.extend_from_slice(suffix);
  ids
}

/// The tokens a decode may write: 12 per second of audio, at least `RESERVE`, within `context`
/// after a prompt of `prompt_len`.
fn budget(frames: usize, prompt_len: usize, context: usize) -> usize {
  let predicted = frames * FRAME_MS * PER_SECOND / 1000;
  predicted.max(RESERVE).min(context.saturating_sub(prompt_len))
}

/// The longest audio, in milliseconds, whose prompt and `RESERVE` fit `context`.
fn max_audio_ms(context: usize, fixed_prompt: usize) -> u32 {
  let frames = context.saturating_sub(fixed_prompt + RESERVE);
  (frames * FRAME_MS).min(u32::MAX as usize) as u32
}

impl CanaryQwen {
  pub fn load(g: &Gguf, target: Target) -> Result<Self> {
    if let Target::Ane(_) = target {
      bail!("Canary-Qwen has no Neural Engine program");
    }
    let cfg = config(g)?;
    let frontend = Frontend::load(g)?;
    let tok = Tokenizer::new(g)?;
    if tok.len() != cfg.vocab {
      bail!("vocabulary of {} tokens, decoder.vocab_size {}", tok.len(), cfg.vocab);
    }
    let find = |piece: &str| match tok.find(piece) {
      Some(id) => Ok(id as u32),
      None => bail!("the vocabulary has no {piece:?}"),
    };
    let [im_start, im_end] = ["<|im_start|>", "<|im_end|>"].map(find);
    let (im_start, im_end) = (im_start?, im_end?);
    let tag = g.get::<&str>("stt.canary_qwen.perception.audio_locator_tag")?;
    if tok.find(tag) != Some(cfg.locator as usize) {
      bail!("{tag} is not token {}", cfg.locator);
    }
    let eos = g.get::<u32>("tokenizer.ggml.eos_token_id")?;
    if [im_start, im_end, cfg.locator, eos].iter().any(|&id| id as usize >= cfg.vocab) {
      bail!("prompt tokens out of the vocabulary");
    }
    // The merges are read while the weights load.
    let (prompt, backend) = std::thread::scope(|s| {
      let prompt = s.spawn(|| prompt_segments(g, im_start, im_end));
      let gpu = |gpu: &Gpu| {
        Ok(OnGpu {
          encoder: Encoder::load(gpu, g, cfg.enc, cfg.ch, cfg.proj, cfg.proj_bias)?,
          lm: Lm::load(gpu, g, cfg.lm, cfg.vocab)?,
          arena: Mutex::new(None),
        })
      };
      let cpu = || {
        Ok(OnCpu {
          encoder: cpu::Encoder::load(g, cfg.enc, cfg.ch, cfg.proj, cfg.proj_bias)?,
          lm: on_cpu::Lm::load(g, cfg.lm, cfg.vocab)?,
        })
      };
      let backend = Backend::new(target, gpu, cpu);
      (prompt.join().unwrap(), backend)
    });
    let (prefix, suffix) = prompt?;
    Ok(Self {
      frontend,
      tok,
      prefix,
      suffix,
      eos,
      context: cfg.context,
      theta: cfg.theta,
      hd: cfg.lm.hd,
      backend: backend?,
    })
  }

  pub fn device(&self) -> &crate::Device {
    self.backend.device()
  }

  /// The longest audio, in milliseconds, that fits the decoder's context.
  pub fn max_audio_ms(&self) -> u32 {
    max_audio_ms(self.context, self.prefix.len() + self.suffix.len())
  }

  /// Transcribes 16 kHz mono samples in [-1, 1].
  pub fn transcribe(&self, pcm: &[f32]) -> Result<Transcript> {
    let mel = self.frontend.compute(pcm);
    if mel.is_empty() {
      return Ok(Transcript::default());
    }
    let frames = encoder_frames(mel.len() / frontend::MELS);
    if frames == 0 {
      return Ok(Transcript::default());
    }
    let prompt_len = self.prefix.len() + frames + self.suffix.len();
    if prompt_len.saturating_add(RESERVE) > self.context {
      let ms = (pcm.len() as u64).div_ceil(16);
      return Err(Error::AudioTooLong { ms, max_ms: self.max_audio_ms() });
    }
    let budget = budget(frames, prompt_len, self.context);
    let ids = match &self.backend {
      Backend::Gpu(b) => self.on_gpu(&b.0, &b.1, &mel, frames, prompt_len, budget)?,
      Backend::Cpu(on) => self.on_cpu(on, &mel, prompt_len, budget)?,
      Backend::Ane(_) => unreachable!("Canary-Qwen has no Neural Engine program"),
    };
    Ok(self.text(&ids))
  }

  /// Greedy decoding: `step(token, pos, room)` gives the token after `token` at `pos`, and may go
  /// on with the ones after it, each from the one before, up to `room` in all; from the prompt's
  /// last token, until `<|im_end|>` or `budget` tokens.
  fn greedy(
    &self,
    last: u32,
    pos: usize,
    budget: usize,
    mut step: impl FnMut(u32, usize, usize) -> Result<Vec<u32>>,
  ) -> Result<Vec<u32>> {
    let mut ids = Vec::new();
    let mut token = last;
    while ids.len() < budget {
      let before = ids.len();
      for next in step(token, pos + ids.len(), budget - ids.len())? {
        if next == self.eos {
          return Ok(ids);
        }
        ids.push(next);
        if ids.len() >= budget {
          return Ok(ids);
        }
      }
      // A step with nothing to add (no room) ends the decode.
      if ids.len() == before {
        return Ok(ids);
      }
      token = ids[ids.len() - 1];
    }
    Ok(ids)
  }

  /// The transcript of the generated `ids`.
  fn text(&self, ids: &[u32]) -> Transcript {
    let ids: Vec<usize> = ids.iter().map(|&id| id as usize).collect();
    let pieces = tokenizer::pieces(|id| self.tok.bytes(id), &ids);
    let text = tokenizer::trim(&pieces.concat()).to_string();
    if text.is_empty() {
      return Transcript::default();
    }
    let token = |(&id, piece): (&usize, String)| Token { id: id as u32, piece, start_ms: 0 };
    Transcript {
      text,
      tokens: ids.iter().zip(pieces).map(token).collect(),
      language: None,
      events: Vec::new(),
      utterances: Vec::new(),
    }
  }

  fn on_cpu(&self, on: &OnCpu, mel: &[f32], prompt_len: usize, budget: usize) -> Result<Vec<u32>> {
    let audio = on.encoder.run(mel);
    let table = rope_table(self.theta, self.hd, prompt_len + budget);
    let mut cache = on.lm.cache(prompt_len + budget);
    on.lm.rows(&mut cache, on.lm.embed(&self.prefix), 0, &table, false);
    let mut x = audio;
    x.extend(on.lm.embed(&self.suffix[..self.suffix.len() - 1]));
    on.lm.rows(&mut cache, x, self.prefix.len(), &table, false);
    let last = *self.suffix.last().unwrap_or(&self.eos);
    self.greedy(last, prompt_len - 1, budget, |token, pos, _| {
      Ok(vec![argmax(&on.lm.step(&mut cache, token, pos, &table))])
    })
  }

  fn on_gpu(
    &self,
    gpu: &Gpu,
    on: &OnGpu,
    mel: &[f32],
    frames: usize,
    prompt_len: usize,
    budget: usize,
  ) -> Result<Vec<u32>> {
    let width = on.encoder.width();
    let (p, s) = (self.prefix.len(), self.suffix.len());
    if width != on.lm.cfg.d {
      bail!("the perception projection is {width} wide, the decoder {}", on.lm.cfg.d);
    }
    // Audio rows run first in the decoder's buffer, then the suffix but its last token.
    let tail = frames + s - 1;
    let cols = (prompt_len + budget).next_multiple_of(256).min(self.context);
    let (rows, len) = (p.max(tail), p + s + AHEAD);
    let mut arena = on.arena.lock().unwrap_or_else(PoisonError::into_inner);
    let a = match arena.take() {
      Some(a) if a.rows >= rows && a.cols >= cols && a.len >= len => arena.insert(a),
      old => {
        let fit = |n: usize, old: Option<usize>| n.max(old.unwrap_or(0));
        let fit_rows = fit(rows, old.as_ref().map(|a| a.rows));
        let fit_cols = fit(cols, old.as_ref().map(|a| a.cols)).min(self.context);
        let fit_len = fit(len, old.as_ref().map(|a| a.len));
        drop(old);
        let table = rope_table(self.theta, self.hd, fit_cols);
        arena.insert(Arena {
          rows: fit_rows,
          cols: fit_cols,
          len: fit_len,
          lm: on.lm.buffers(gpu, fit_rows, fit_cols, &table),
          ids: gpu.buffer(fit_len),
          read: gpu.readback(fit_len),
          prefix_groups: Groups::new(),
          first_groups: Groups::new(),
          step_groups: Groups::new(),
          prefix_cached: false,
          bits: Vec::new(),
        })
      }
    };
    a.bits.clear();
    a.bits.extend(self.prefix.iter().chain(&self.suffix).map(|&id| f32::from_bits(id)));
    gpu.write(&a.ids, &a.bits);
    let Arena { lm, ids, read, prefix_groups, first_groups, step_groups, prefix_cached, .. } = a;
    let (lm, ids, read) = (&*lm, &*ids, &*read);
    let vocab = on.lm.vocab;
    // The prefix's K and V go to the cache once: they never change, and no step writes below P.
    if !*prefix_cached {
      gpu.run(prefix_groups, ids, read, 1, |pass| {
        on.lm.record_embed(pass, lm, (ids, 0), p, 0);
        on.lm.record_rows(pass, lm, p, 0);
      })?;
      *prefix_cached = true;
    }
    // Write encoder perception rows directly into `lm.x`, avoiding an encoder→CPU→decoder copy.
    on.encoder.run_into(gpu, mel, &lm.x, read)?;
    let last_pos = prompt_len - 1;
    let last_id = p + s - 1;
    // A pass of `n` steps from `at`, each reading its token from `ids` and leaving the next in the
    // slot after it, so the chain stays on the GPU and a pass can be recorded while the GPU runs
    // the one before.
    let record = |groups: &mut Groups, at: usize, pos: usize, n: usize| {
      gpu.record(groups, ids, read, at + n + 1, |pass| {
        for i in 0..n {
          on.lm.record_step(pass, lm, (ids, at + i), pos + i);
          pass.argmax(&lm.logits, (ids, at + i + 1), vocab);
        }
      })
    };
    let mut next: Option<(usize, Recorded)> = None;
    self.greedy(self.suffix[s - 1], last_pos, budget, |token, pos, room| {
      let n = AHEAD.min(room);
      if pos == last_pos {
        let got = gpu.run(first_groups, ids, read, last_id + n + 1, |pass| {
          on.lm.record_embed(pass, lm, (ids, p), s - 1, frames);
          on.lm.record_rows(pass, lm, tail, p);
          for i in 0..n {
            on.lm.record_step(pass, lm, (ids, last_id + i), pos + i);
            pass.argmax(&lm.logits, (ids, last_id + i + 1), vocab);
          }
        })?;
        return Ok(got[last_id + 1..].iter().map(|x| x.to_bits()).collect());
      }
      let r = match next.take() {
        Some((at, r)) if at == pos => r,
        _ => record(step_groups, 0, pos, n),
      };
      gpu.write(ids, &[f32::from_bits(token)]);
      let got = gpu.finish(r, read, || {
        if room > n {
          next = Some((pos + n, record(step_groups, 0, pos + n, AHEAD.min(room - n))));
        }
      })?;
      Ok(got[1..].iter().map(|x| x.to_bits()).collect())
    })
  }
}

/// The prompt's fixed segments: `[<|im_start|>] + bpe("user\nTranscribe the following: ")`, and
/// `[<|im_end|>] + bpe("\n") + [<|im_start|>] + bpe("assistant\n")`.
fn prompt_segments(g: &Gguf, im_start: u32, im_end: u32) -> Result<(Vec<u32>, Vec<u32>)> {
  let merges = Merges::new(g)?;
  let mut prefix = vec![im_start];
  prefix.extend(merges.encode("user\nTranscribe the following: "));
  let mut suffix = vec![im_end];
  suffix.extend(merges.encode("\n"));
  suffix.push(im_start);
  suffix.extend(merges.encode("assistant\n"));
  Ok((prefix, suffix))
}

/// The index of the largest logit, the lowest on a tie, as the GPU's `argmax`.
fn argmax(logits: &[f32]) -> u32 {
  (0..logits.len()).fold(0, |best, i| if logits[i] > logits[best] { i } else { best }) as u32
}

/// Reads and checks `stt.canary_qwen.*`.
fn config(g: &Gguf) -> Result<Config> {
  let key = |name: &str| format!("stt.canary_qwen.{name}");
  let u = |name: &str| g.get::<u32>(&key(name)).map(|v| v as usize);
  g.check("general.architecture", &["canary_qwen"])?;
  g.check(&key("encoder.subsampling_factor"), &[8u32])?;
  for (name, want) in [("encoder.use_bias", true), ("decoder.tie_word_embeddings", true)] {
    g.check(&key(name), &[want])?;
  }
  g.check(&key("decoder.hidden_act"), &["silu"])?;

  let enc = EncConfig {
    layers: u("encoder.n_layers")?,
    d: u("encoder.d_model")?,
    heads: u("encoder.n_heads")?,
    d_ff: u("encoder.d_ff")?,
    kernel: u("encoder.conv_kernel")?,
    conv_norm: ConvNorm::Affine,
    attention: Attention::Relative,
    bias: true,
    rms: None,
    gated: false,
  };
  enc.check()?;
  let lm = lm::Config {
    d: u("decoder.hidden_size")?,
    heads: u("decoder.n_heads")?,
    kv_heads: u("decoder.n_kv_heads")?,
    hd: u("decoder.head_dim")?,
    layers: u("decoder.n_layers")?,
    d_ff: u("decoder.intermediate_size")?,
    eps: g.get::<f32>(&key("decoder.rms_norm_eps"))?,
    rope_first: false,
    qk_norm: true,
  };
  lm.check()?;
  let shape = lm.heads.checked_mul(lm.hd) == Some(lm.d)
    && lm.kv_heads.checked_mul(lm.hd).is_some_and(|kv| kv > 0);
  if !shape {
    bail!("unsupported LM shape: {} heads of {}, {} K/V heads", lm.heads, lm.hd, lm.kv_heads);
  }
  let proj = u("perception.output_dim")?;
  if proj != lm.d {
    bail!("perception.output_dim {proj} is not the decoder's hidden size {}", lm.d);
  }
  let context = u("decoder.max_position_embeddings")?;
  if context == 0 {
    bail!("{} is 0", key("decoder.max_position_embeddings"));
  }
  let theta = g.get::<f32>(&key("decoder.rope_theta"))?;
  if !(theta.is_finite() && theta > 0.0) {
    bail!("{} is {theta}", key("decoder.rope_theta"));
  }
  Ok(Config {
    enc,
    ch: u("encoder.subsampling_channels")?,
    lm,
    proj,
    proj_bias: g.get::<bool>(&key("perception.has_proj_bias"))?,
    context,
    theta,
    locator: g.get::<u32>(&key("perception.audio_locator_id"))?,
    vocab: u("decoder.vocab_size")?,
  })
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::gguf::tests::{Builder, parse};

  #[test]
  fn encoder_frames_round_up() {
    let table = [(1, 1), (8, 1), (9, 2), (1100, 138), (1101, 138), (1105, 139)];
    for (mel_frames, want) in table {
      assert_eq!(super::encoder_frames(mel_frames), want, "{mel_frames} mel frames");
    }
  }

  #[test]
  fn prompt_places_the_locator() {
    assert_eq!(prompt(&[1, 2], 3, 7, &[4, 5]), vec![1, 2, 7, 7, 7, 4, 5]);
    assert_eq!(prompt(&[1], 0, 7, &[4]), vec![1, 4]);
  }

  #[test]
  fn the_budget_has_a_floor_and_a_ceiling() {
    // 11 s of audio predict 132 tokens, under the 256 floor.
    assert_eq!(budget(138, 30, 40960), RESERVE);
    // A long prompt leaves only what the context has.
    assert_eq!(budget(138, 40960 - 10, 40960), 10);
  }

  #[test]
  fn max_audio_leaves_the_reserve() {
    // 100 positions of prompt, 256 of reserve, 80 ms an encoder frame.
    assert_eq!(max_audio_ms(1000, 100), (1000 - 100 - RESERVE) as u32 * 80);
    assert_eq!(max_audio_ms(10, 100), 0);
  }

  /// Metadata of a small but valid Canary-Qwen file.
  fn meta() -> Builder {
    Builder::default()
      .str("general.architecture", "canary_qwen")
      .u32("stt.canary_qwen.encoder.n_layers", 2)
      .u32("stt.canary_qwen.encoder.d_model", 128)
      .u32("stt.canary_qwen.encoder.n_heads", 2)
      .u32("stt.canary_qwen.encoder.d_ff", 256)
      .u32("stt.canary_qwen.encoder.conv_kernel", 9)
      .u32("stt.canary_qwen.encoder.subsampling_factor", 8)
      .u32("stt.canary_qwen.encoder.subsampling_channels", 32)
      .bool("stt.canary_qwen.encoder.use_bias", true)
      .u32("stt.canary_qwen.perception.output_dim", 256)
      .u32("stt.canary_qwen.perception.audio_locator_id", 100)
      .bool("stt.canary_qwen.perception.has_proj_bias", true)
      .u32("stt.canary_qwen.decoder.n_layers", 2)
      .u32("stt.canary_qwen.decoder.hidden_size", 256)
      .u32("stt.canary_qwen.decoder.intermediate_size", 512)
      .u32("stt.canary_qwen.decoder.n_heads", 4)
      .u32("stt.canary_qwen.decoder.n_kv_heads", 2)
      .u32("stt.canary_qwen.decoder.head_dim", 64)
      .str("stt.canary_qwen.decoder.hidden_act", "silu")
      .f32("stt.canary_qwen.decoder.rms_norm_eps", 1e-6)
      .f32("stt.canary_qwen.decoder.rope_theta", 1e6)
      .u32("stt.canary_qwen.decoder.max_position_embeddings", 4096)
      .bool("stt.canary_qwen.decoder.tie_word_embeddings", true)
      .u32("stt.canary_qwen.decoder.vocab_size", 128)
  }

  fn read(b: Builder) -> Result<Config> {
    config(&parse(b.build())?)
  }

  #[test]
  fn config_reads_the_shapes() {
    let c = read(meta()).unwrap();
    assert_eq!((c.enc.layers, c.enc.d, c.enc.heads, c.enc.kernel), (2, 128, 2, 9));
    assert_eq!((c.lm.d, c.lm.heads, c.lm.kv_heads, c.lm.hd), (256, 4, 2, 64));
    assert_eq!((c.proj, c.context, c.ch, c.vocab), (256, 4096, 32, 128));
    assert_eq!(c.locator, 100);
    assert_eq!(c.theta, 1e6);
  }

  #[test]
  fn config_rejects_mismatches() {
    let cases = [
      meta().u32("stt.canary_qwen.encoder.subsampling_factor", 4),
      meta().u32("stt.canary_qwen.perception.output_dim", 128),
      meta().u32("stt.canary_qwen.decoder.head_dim", 32),
      meta().u32("stt.canary_qwen.decoder.max_position_embeddings", 0),
      meta().f32("stt.canary_qwen.decoder.rope_theta", 0.0),
      meta().str("general.architecture", "whisper"),
    ];
    for (i, b) in cases.into_iter().enumerate() {
      assert!(read(b).is_err(), "case {i}");
    }
  }
}
