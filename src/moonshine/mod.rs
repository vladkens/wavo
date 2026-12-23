// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Moonshine: an encoder over raw samples and an autoregressive decoder, both on the GPU or the
//! CPU, greedy
//! over the whole input in one pass as transcribe.cpp does (`src/arch/moonshine/model.cpp`): the
//! prompt is `<s>`, decoding stops at `</s>`, after the decoder's positions or on a loop. The text
//! has no timestamps: every token starts at 0, the one untimed segment.

mod cpu;
mod encoder;
mod repeat;

use encoder::{Encoder, STEM, frames};

use crate::ane::{Backend, Target};
use crate::cpu::transformer as on_cpu;
use crate::error::{Result, bail};
use crate::gguf::Gguf;
use crate::gpu::{ArenaSlot, Buffer, Gpu, Groups};
use crate::sentencepiece::{self, Tokenizer};
use crate::transformer::{self, Decoder, Steps};
use crate::{Token, Transcript};

/// Decoder steps in a GPU pass, each on the token the one before chose.
const AHEAD: usize = 4;
/// Samples an arena is grown for at a time: 64 encoder frames, as the stem's strides take them.
const ROUND: usize = 64 * (STEM[0].1 * STEM[1].1 * STEM[2].1);

pub struct Moonshine {
  tok: Tokenizer,
  bos: usize,
  eos: usize,
  /// Rotary frequencies θ^(−2i/rot) for i < rot / 2, in f32 as ggml-metal's `rope.metal`
  /// computes them.
  freqs: Vec<f32>,
  /// The decoder's positions.
  context: usize,
  backend: Backend<OnGpu, OnCpu>,
}

struct OnGpu {
  encoder: Encoder,
  decoder: Decoder,
  arena: ArenaSlot<Arena>,
}

struct OnCpu {
  encoder: cpu::Encoder,
  decoder: on_cpu::Decoder,
}

/// Activations, caches and the bind groups recorded over them, for the longest input so far.
struct Arena {
  enc: encoder::Buffers,
  dec: Steps,
  /// Per position (encoder frames or decoder positions) rot / 2 cosines, then as many sines.
  rope: Buffer,
  /// The next tokens' ids, as the bits of floats: the one a step reads, then each step's argmax.
  next: Buffer,
  read: Buffer,
  window: Groups,
  steps: Groups,
}

impl Moonshine {
  pub fn load(g: &Gguf, target: Target) -> Result<Self> {
    let u = |key: &str| g.get::<u32>(&format!("stt.moonshine.{key}")).map(|v| v as usize);
    for (key, want) in [
      ("stt.frontend.type", "raw"),
      ("stt.moonshine.encoder.activation", "gelu"),
      ("stt.moonshine.decoder.activation", "silu"),
    ] {
      g.check(key, &[want])?;
    }
    g.check("stt.frontend.sample_rate", &[16000u32])?;
    g.check("stt.moonshine.decoder.tie_word_embeddings", &[true])?;
    g.check("stt.moonshine.attention_bias", &[false])?;
    g.check("stt.moonshine.conv_stem.groupnorm_num_groups", &[1u32])?;
    let stem = |key: &str| g.array::<u32>(&format!("stt.moonshine.conv_stem.{key}"));
    if stem("kernel_sizes")? != STEM.map(|s| s.0 as u32)
      || stem("strides")? != STEM.map(|s| s.1 as u32)
    {
      bail!("conv stem kernels or strides other than {STEM:?}");
    }
    let factor = g.get::<f32>("stt.moonshine.partial_rotary_factor")?;
    let config = |part: &str| {
      let key = |name: &str| u(&format!("{part}.{name}"));
      let (d, heads) = (key("d_model")?, key("n_heads")?);
      let hd = d / heads.max(1);
      // The rotated dims of a head, rounded down to even (`weights.h`).
      let rot = (hd as f32 * factor) as usize & !1;
      // `attend` keeps a head of up to 128 as pairs.
      if hd * heads != d || key("n_kv_heads")? != heads || hd > 128 || hd % 2 != 0 || rot > hd {
        bail!("unsupported {part} shape: d_model {d}, {heads} heads, {rot} rotary dims");
      }
      Ok(transformer::Config {
        d,
        heads,
        layers: key("n_layers")?,
        d_ff: key("ffn_dim")?,
        bias: false,
        position: transformer::Position::Rope { dims: rot, neox: false },
        ffn: if part == "decoder" { transformer::Ffn::SwiGlu } else { transformer::Ffn::Gelu },
        kv_heads: heads,
        norm: transformer::Norm::Layer,
      })
    };
    let (enc, dec) = (config("encoder")?, config("decoder")?);
    if dec.d != enc.d || dec.position != enc.position {
      bail!("encoder and decoder of different widths or rotary dims");
    }
    let channels = stem("channels")?;
    if channels != [enc.d, 2 * enc.d, enc.d].map(|c| c as u32) {
      bail!("conv stem channels {channels:?}, expected [d, 2·d, d] for d_model {}", enc.d);
    }
    let (vocab, context) = (u("decoder.vocab_size")?, u("decoder.max_position_embeddings")?);
    g.check("tokenizer.ggml.model", &["bpe"])?;
    let tok = Tokenizer::new(&g.array("tokenizer.ggml.tokens")?);
    let (bos, eos) = (u("decoder_start_token_id")?, u("eos_token_id")?);
    if tok.len() != vocab {
      bail!("vocabulary of {} tokens, decoder.vocab_size {vocab}", tok.len());
    }
    if bos >= vocab || eos >= vocab {
      bail!("special token ids {bos} and {eos} out of the vocabulary of {vocab}");
    }
    let transformer::Position::Rope { dims: rot, .. } = enc.position else {
      bail!("Moonshine without rotary positions");
    };
    let theta = g.get::<f32>("stt.moonshine.rope_theta")?;
    let freqs = (0..rot / 2).map(|i| theta.powf(-1.0 / rot as f32 * (2 * i) as f32)).collect();

    let eps = g.get::<f32>("stt.moonshine.conv_stem.groupnorm_eps")?;
    let gpu = |gpu: &Gpu| {
      let encoder = Encoder::load(gpu, g, config("encoder")?, eps)?;
      let decoder = Decoder::load(gpu, g, config("decoder")?, vocab, context)?;
      Ok(OnGpu { encoder, decoder, arena: ArenaSlot::new() })
    };
    let cpu = || {
      let encoder = cpu::Encoder::load(g, config("encoder")?, eps)?;
      Ok(OnCpu { encoder, decoder: on_cpu::Decoder::load(g, config("decoder")?, vocab, context)? })
    };
    let backend = Backend::new(target, gpu, cpu)?;
    Ok(Self { tok, bos, eos, freqs, context, backend })
  }

  pub fn device(&self) -> &crate::Device {
    self.backend.device()
  }

  /// The linear uploads recorded while this model loaded on the GPU, then forgotten.
  #[cfg(all(test, feature = "hub"))]
  pub(crate) fn weight_bytes(&self) -> Vec<crate::gpu::WeightBytes> {
    match &self.backend {
      Backend::Gpu(b) => b.0.weight_bytes(),
      Backend::Cpu(_) | Backend::Ane(_) => Vec::new(),
    }
  }

  pub fn transcribe(&self, pcm: &[f32]) -> Result<Transcript> {
    let t = frames(pcm.len())[2];
    if t == 0 {
      return Ok(Transcript::default());
    }
    let ids = match &self.backend {
      Backend::Gpu(b) => self.on_gpu(&b.0, &b.1, pcm)?,
      Backend::Cpu(on) => {
        let table = self.table(t.max(self.context));
        let enc = on.encoder.run(pcm, &table);
        let mut cache = on.decoder.cache(&enc, t);
        self.greedy(|token, pos, _| {
          Ok(vec![argmax(&on.decoder.step(&mut cache, token, pos, Some(&table), true))])
        })?
      }
      Backend::Ane(_) => unreachable!("Moonshine has no Neural Engine program"),
    };
    let pieces = self.tok.pieces(&ids);
    let text = sentencepiece::text(&pieces);
    let token = |(&id, piece): (&usize, String)| Token { id: id as u32, piece, start_ms: 0 };
    Ok(Transcript {
      text,
      tokens: ids.iter().zip(pieces).map(token).collect(),
      language: None,
      ..Default::default()
    })
  }

  /// As the reference's loop: `step(token, pos, room)` gives the tokens after `token` at `pos`,
  /// each from the one before, up to `room` in all; until `</s>` (left out), a repeating block
  /// (its repeats dropped), or the context's tokens (a repeating tail trimmed at the budget).
  fn greedy(
    &self,
    mut step: impl FnMut(usize, usize, usize) -> Result<Vec<usize>>,
  ) -> Result<Vec<usize>> {
    let mut ids = Vec::new();
    let mut token = self.bos;
    loop {
      let room = self.context - ids.len();
      let batch = step(token, ids.len(), room)?;
      if consume(&mut ids, &batch, self.eos, self.context) || batch.is_empty() {
        return Ok(ids);
      }
      token = ids[ids.len() - 1];
    }
  }

  fn on_gpu(&self, gpu: &Gpu, on: &OnGpu, pcm: &[f32]) -> Result<Vec<usize>> {
    let (samples, t) = (pcm.len(), frames(pcm.len())[2]);
    let mut arena = on.arena.get_or_rebuild(
      |a| a.enc.samples >= samples,
      || self.arena(gpu, on, samples.next_multiple_of(ROUND)),
    );
    let a = arena.as_mut().expect("the arena is built when missing");
    gpu.write(&a.enc.pcm, pcm);
    let Arena { enc, dec, rope, next, read, window, steps } = a;
    let (enc, dec, rope, next) = (&*enc, &*dec, &*rope, &*next);
    let vocab = on.decoder.vocab;
    // Records `n` steps from the token at `next[0]`, each leaving the next one in the slot after:
    // a step reads `next[i]` and the argmax of its logits writes `next[i + 1]`.
    let record = |groups: &mut Groups, pos: usize, n: usize| {
      gpu.record(groups, next, read, n + 1, |p| {
        for i in 0..n {
          on.decoder.record_step(p, dec, (next, i), pos + i, t, Some(rope), true);
          p.argmax(&dec.logits, (next, i + 1), vocab);
        }
      })
    };
    // The batch recorded while the GPU runs the one before it.
    let mut pending = None;
    self.greedy(|token, pos, room| {
      let n = AHEAD.min(room);
      if pos == 0 {
        // The encoder, the cross K/V and the first batch in one pass.
        gpu.write(next, &[f32::from_bits(self.bos as u32)]);
        let got = gpu.run(window, next, read, n + 1, |p| {
          on.encoder.record(p, enc, samples, rope);
          on.decoder.record_cross(p, dec, &enc.t.y, &enc.t.h, t);
          for i in 0..n {
            on.decoder.record_step(p, dec, (next, i), i, t, Some(rope), true);
            p.argmax(&dec.logits, (next, i + 1), vocab);
          }
        })?;
        return Ok(got[1..].iter().map(|x| x.to_bits() as usize).collect());
      }
      let r = match pending.take() {
        Some((at, r)) if at == pos => r,
        _ => record(steps, pos, n),
      };
      gpu.write(next, &[f32::from_bits(token as u32)]);
      let got = gpu.finish(r, read, || {
        if room > n {
          pending = Some((pos + n, record(steps, pos + n, AHEAD.min(room - n))));
        }
      })?;
      Ok(got[1..].iter().map(|x| x.to_bits() as usize).collect())
    })
  }

  /// The rotary table for `positions`: per position rot / 2 cosines, then as many sines.
  fn table(&self, positions: usize) -> Vec<f32> {
    let mut table = Vec::new();
    for pos in 0..positions {
      let angles = self.freqs.iter().map(|f| pos as f32 * f);
      table.extend(angles.clone().map(f32::cos).chain(angles.map(f32::sin)));
    }

    table
  }

  /// Buffers for `samples` samples, the rotary table for as many positions as they and the
  /// decoder need.
  fn arena(&self, gpu: &Gpu, on: &OnGpu, samples: usize) -> Arena {
    let t = frames(samples)[2];
    let table = self.table(t.max(self.context));
    let rope = gpu.buffer(table.len());
    gpu.write(&rope, &table);
    Arena {
      enc: on.encoder.buffers(gpu, samples),
      dec: on.decoder.steps(gpu, t),
      rope,
      next: gpu.buffer(AHEAD + 1),
      read: gpu.readback(AHEAD + 1),
      window: Groups::new(),
      steps: Groups::new(),
    }
  }
}

/// Adds a batch of decoded tokens to `ids`, one at a time: until `eos` (left out), a repeating
/// block (its repeats dropped), or `context` tokens (a repeating tail trimmed at the budget).
/// Returns whether decoding stops, dropping the batch's tokens after that point.
fn consume(ids: &mut Vec<usize>, batch: &[usize], eos: usize, context: usize) -> bool {
  for &next in batch {
    if next == eos {
      return true;
    }
    ids.push(next);
    if repeat::stop(ids) {
      return true;
    }
    if ids.len() == context {
      repeat::trim_at_budget(ids);
      return true;
    }
  }
  false
}

/// The index of the largest logit, the lowest on a tie, as the GPU's `argmax`.
use crate::cpu::argmax;

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn batches_stop_like_one_step_at_a_time() {
    // Nothing stops it: the whole batch goes in.
    let mut ids = Vec::new();
    assert!(!consume(&mut ids, &[1, 2, 3], 9, 10));
    assert_eq!(ids, [1, 2, 3]);
    // `</s>` stops without being emitted, dropping the rest of the batch.
    assert!(consume(&mut ids, &[4, 9, 5], 9, 10));
    assert_eq!(ids, [1, 2, 3, 4]);
    // The context stops at its last token, dropping the rest.
    assert!(consume(&mut ids, &[6, 7, 8, 1], 9, 7));
    assert_eq!(ids, [1, 2, 3, 4, 6, 7, 8]);
    // A loop trims to one copy and stops.
    let mut ids = vec![1, 2];
    assert!(consume(&mut ids, &[5; 64], 9, 1000));
    assert_eq!(ids, [1, 2, 5]);
  }
}
