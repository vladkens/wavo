// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Sortformer: speaker diarization with NVIDIA's Nemotron-3-Diarization in the GGUF of
//! parakeet.cpp, as its `src/diarization.cpp` runs it. Parakeet's log-mel without the
//! normalization on the CPU; per chunk of the audio, the transformer and the head on the GPU
//! (`encoder`) or the CPU (`cpu`); the speaker cache that carries the speakers from chunk to chunk
//! on the CPU (`stream`). The output is, per 10 ms frame, the probability that each speaker talks,
//! speakers in order of their first words; a speaker's turns are the runs of at least 0.5, as
//! NeMo's `diarize()` gives them, once the voices with too little speech are gone (`drop_strays`).

mod cpu;
mod encoder;
mod stream;

use encoder::{Encoder, STACK};
use stream::{Params, State};

use crate::ane::{Backend, Target};
use crate::error::{Result, bail};
use crate::gguf::Gguf;
use crate::gpu::Gpu;
use crate::parakeet::frontend::{Frontend, HOP, MELS, N_FFT, PRE_EMPHASIS, WINDOW};
use crate::{Device, Turn, transformer};

/// Output frame length: the 10 ms hop.
const FRAME_MS: u32 = 10;
/// A voice with less speech than this, or than this share of the recording's speech when that is
/// less, is a slip of a spare speaker slot, not a speaker. In wavo's turns of AMI's test meetings
/// and of calls the slips have up to 3.5 s and the quietest real speaker 8.3 s; the share, the
/// least that takes the slips of a 4-minute call (1.8% of its speech), keeps short clips' speakers.
const MIN_SPEAKER_MS: u32 = 5000;
const MIN_SPEAKER_SHARE: f32 = 0.02;
/// The mean probability over a slip's run from which a remaining speaker takes it, rather than the
/// speaker of the nearest turn: silent slots stay a few hundredths.
const LIKELY: f32 = 0.1;
/// The chunking of NeMo's `diarize()` for this model, in embedding frames of 80 ms: the model
/// card's 30.4 s latency config (27.2 s chunks, 3.2 s ahead), as the GGUF doesn't carry it.
/// parakeet.cpp's 21.12 s chunks with nothing ahead give a DER of 12.3% instead of 11.7% on AMI's
/// test meetings (SDM, forced-alignment labels) and 6.0% instead of 5.7% on VoxConverse dev.
const PARAMS: Params =
  Params { chunk: 340, right: 40, fifo: 40, cache: 264, period: 300, silence: 1 };

pub struct Sortformer {
  frontend: Frontend,
  backend: Backend<Encoder, cpu::Encoder>,
  silence: Vec<f32>,
  speakers: usize,
}

impl Sortformer {
  /// The model of `g` on the GPU or the CPU.
  pub fn load(g: &Gguf, target: Target) -> Result<Self> {
    for (key, want) in [
      ("parakeet.arch", "diarization"),
      ("parakeet.preprocessor.normalize", "NA"),
      ("parakeet.encoder.self_attention_model", "rope"),
    ] {
      g.check(key, &[want])?;
    }

    for (key, want) in [
      ("parakeet.preprocessor.sample_rate", 16000),
      ("parakeet.preprocessor.n_mels", MELS),
      ("parakeet.preprocessor.n_fft", N_FFT),
      ("parakeet.preprocessor.win_length", WINDOW),
      ("parakeet.preprocessor.hop_length", HOP),
      ("parakeet.encoder.feat_in", MELS),
      ("parakeet.encoder.subsampling_factor", STACK),
      ("parakeet.diar.upsample_factor", STACK),
    ] {
      g.check(key, &[want as u32])?;
    }

    g.check("parakeet.preprocessor.preemph", &[PRE_EMPHASIS])?;
    g.check("parakeet.encoder.rotary_fraction", &[1.0f32])?;
    g.check("parakeet.encoder.pre_block_norm", &[true])?;
    g.check("parakeet.encoder.qkv_bias", &[false])?;

    let u = |key: &str| g.get::<u32>(&format!("parakeet.{key}")).map(|v| v as usize);
    let speakers = u("diar.n_speakers")?;
    let cfg = config(g)?;
    let d = cfg.d;
    if speakers == 0 || PARAMS.cache / speakers <= PARAMS.silence {
      bail!("unsupported speaker cache for {speakers} speakers");
    }

    let silence = g.tensor("sortformer_modules.learnable_sil_emb", &[d])?.to_f32()?;
    let theta = g.get::<f32>("parakeet.encoder.rope_base")?;
    // Flash attention reads rows up to a multiple of 64.
    let frames = (PARAMS.cache + PARAMS.fifo + PARAMS.chunk + PARAMS.right).next_multiple_of(64);
    let table = rope(frames, cfg.head_dim(), theta);
    let width = u("diar.tf_d_model")?;
    let gpu = |gpu: &Gpu| Encoder::new(gpu, g, cfg, [width, speakers, frames], &table);
    let cpu = || cpu::Encoder::new(g, cfg, width, speakers, table.clone());
    let backend = Backend::new(target, gpu, cpu)?;
    Ok(Self { frontend: Frontend::new(), backend, silence, speakers })
  }

  pub fn device(&self) -> &Device {
    self.backend.device()
  }

  /// The turns of 16 kHz PCM, by start then speaker.
  pub fn diarize(&self, pcm: &[f32]) -> Result<Vec<Turn>> {
    let probs = self.probabilities(pcm)?;
    Ok(turns(&probs, self.speakers))
  }

  /// Per 10 ms frame, `pcm.len() / 160` of them, each speaker's probability.
  fn probabilities(&self, pcm: &[f32]) -> Result<Vec<f32>> {
    let (frames, n, d) = (pcm.len() / HOP, self.speakers, self.silence.len());
    let mut state = State::new(n, self.silence.clone());
    let mut probs = Vec::with_capacity(frames * n);
    for start in (0..frames).step_by(PARAMS.chunk * STACK) {
      let end = (start + PARAMS.chunk * STACK).min(frames);
      let ahead = (end + PARAMS.right * STACK).min(frames);
      let mel = self.frontend.log_mel(pcm, start..ahead);
      let embs = match &self.backend {
        Backend::Gpu(b) => b.1.embed(&b.0, &mel)?,
        Backend::Cpu(encoder) => encoder.embed(&mel),
        Backend::Ane(_) => unreachable!("the diarizer has no Neural Engine program"),
      };
      let x: Vec<f32> = state.context().chain(&embs).copied().collect();
      let out = match &self.backend {
        Backend::Gpu(b) => b.1.predict(&b.0, &x)?,
        Backend::Cpu(encoder) => encoder.predict(&x),
        Backend::Ane(_) => unreachable!("the diarizer has no Neural Engine program"),
      };
      // The chunk's frames follow the context's, and those ahead the chunk's; past the last mel
      // frame are the padding's.
      let context = (x.len() - embs.len()) / d;
      probs.extend_from_slice(&out[context * STACK * n..][..(end - start) * n]);
      if end < frames {
        // Per embedding, the mean of its 8 frames.
        let mean = |f: &[f32], s: usize| f.iter().skip(s).step_by(n).sum::<f32>() / STACK as f32;
        let rows = context + PARAMS.chunk;
        let preds: Vec<f32> = (out.chunks(STACK * n).take(rows))
          .flat_map(|f| (0..n).map(move |s| mean(f, s)))
          .collect();
        state.update(&PARAMS, &embs[..PARAMS.chunk * d], &preds);
      }
    }

    Ok(probs)
  }
}

/// The encoder's transformer config from `g`: `d_model` split into `n_heads`.
fn config(g: &Gguf) -> Result<transformer::Config> {
  let u = |key: &str| g.get::<u32>(&format!("parakeet.{key}")).map(|v| v as usize);
  let (d, heads) = (u("encoder.d_model")?, u("encoder.n_heads")?);
  if d == 0 || heads == 0 || !d.is_multiple_of(heads) {
    bail!("unsupported transformer shape: d_model {d}, {heads} heads");
  }

  let cfg = transformer::Config {
    d,
    heads,
    layers: u("encoder.n_layers")?,
    d_ff: u("encoder.ff_dim")?,
    bias: true,
    position: transformer::Position::Rope { dims: d / heads, neox: true },
    ffn: transformer::Ffn::Gelu,
    kv_heads: heads,
    norm: transformer::Norm::Layer,
  };
  // Kernels keep a row of up to 1024 channels in shared memory, and heads in steps of 4.
  if d > 1024 || !cfg.head_dim().is_multiple_of(4) {
    bail!("unsupported transformer shape: d_model {d}, {heads} heads");
  }

  Ok(cfg)
}

/// The rotary table from position 0 for `frames` positions: per position `hd` / 2 cosines of
/// `pos · theta^(−2i / hd)`, then as many sines.
fn rope(frames: usize, hd: usize, theta: f32) -> Vec<f32> {
  // Each pair's frequency, `theta^(−2i / hd)`, once: the angle is the position times it.
  let inv: Vec<f32> = (0..hd / 2).map(|i| theta.powf(-((2 * i) as f32) / hd as f32)).collect();
  let mut table = Vec::with_capacity(frames * hd);
  for pos in 0..frames {
    let angles = inv.iter().map(|&inv| pos as f32 * inv);
    table.extend(angles.clone().map(f32::cos).chain(angles.map(f32::sin)));
  }

  table
}

/// Per speaker, each run of frames with probability of at least 0.5, sorted by start then speaker;
/// speakers numbered from 0 in the order they first talk, after `drop_strays`.
fn turns(probs: &[f32], speakers: usize) -> Vec<Turn> {
  let frames = probs.len() / speakers;
  let mut active: Vec<bool> = probs.iter().map(|&p| p >= 0.5).collect();
  drop_strays(probs, &mut active, speakers);

  let mut order: Vec<(usize, usize)> = (0..speakers)
    .filter_map(|s| (0..frames).find(|&t| active[t * speakers + s]).map(|t| (t, s)))
    .collect();
  order.sort();

  let mut out = Vec::new();
  for (number, &(_, speaker)) in order.iter().enumerate() {
    let mut run = None;
    for t in 0..=frames {
      let on = t < frames && active[t * speakers + speaker];
      match (on, run) {
        (true, None) => run = Some(t),
        (false, Some(first)) => {
          let [start_ms, end_ms] = [first, t].map(|f| f as u32 * FRAME_MS);
          out.push(Turn { speaker: number as u32, start_ms, end_ms });
          run = None;
        }
        _ => {}
      }
    }
  }

  out.sort_by_key(|t| (t.start_ms, t.speaker));
  out
}

/// Takes away the speakers with less speech than `MIN_SPEAKER_MS`, or than `MIN_SPEAKER_SHARE` of
/// the frames where anyone talks when that is less. Each run of their frames where no one else
/// talks goes to the remaining speaker most probable over it, from `LIKELY`, else to the speaker of
/// the nearest turn. `active` is `[frames][speakers]`, as `probs`.
fn drop_strays(probs: &[f32], active: &mut [bool], n: usize) {
  let frames = active.len() / n;
  let speech = active.chunks(n).filter(|row| row.contains(&true)).count();
  let limit = ((MIN_SPEAKER_MS / FRAME_MS) as f32).min(MIN_SPEAKER_SHARE * speech as f32);
  let total = |s: usize| active.iter().skip(s).step_by(n).filter(|&&on| on).count();
  let keep: Vec<bool> = (0..n).map(|s| total(s) as f32 >= limit).collect();

  let talks = |row: &[bool], kept: bool| row.iter().zip(&keep).any(|(&on, &k)| on && k == kept);
  let lost: Vec<bool> =
    active.chunks(n).map(|row| talks(row, false) && !talks(row, true)).collect();
  for row in active.chunks_mut(n) {
    row.iter_mut().zip(&keep).filter(|(_, k)| !**k).for_each(|(on, _)| *on = false);
  }

  let mut t = 0;
  while t < frames {
    if !lost[t] {
      t += 1;
      continue;
    }

    let start = t;
    while t < frames && lost[t] {
      t += 1;
    }

    let mean = |s: usize| (start..t).map(|f| probs[f * n + s]).sum::<f32>() / (t - start) as f32;
    let likely =
      (0..n).filter(|&s| keep[s]).map(|s| (mean(s), s)).max_by(|a, b| a.0.total_cmp(&b.0));
    let speaker = match likely {
      Some((p, s)) if p >= LIKELY => Some(s),
      _ => nearest(probs, active, n, start..t),
    };
    if let Some(s) = speaker {
      (start..t).for_each(|f| active[f * n + s] = true);
    }
  }
}

/// The speaker of the turn nearest to `run`, the one before on a tie; at a frame where several
/// talk, the most probable.
fn nearest(probs: &[f32], active: &[bool], n: usize, run: std::ops::Range<usize>) -> Option<usize> {
  let frames = active.len() / n;
  let talks = |&f: &usize| active[f * n..][..n].contains(&true);
  let before = (0..run.start).rev().find(talks);
  let after = (run.end..frames).find(talks);
  let f = match (before, after) {
    (Some(b), Some(a)) if a - run.end < run.start - 1 - b => a,
    (Some(b), _) => b,
    (None, a) => a?,
  };
  (0..n)
    .filter(|&s| active[f * n + s])
    .max_by(|&a, &b| probs[f * n + a].total_cmp(&probs[f * n + b]))
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::gguf::TestValue;

  #[test]
  fn rope_matches_a_frequency_per_angle() {
    let (frames, hd, theta) = (7, 8, 10000.0f32);
    let got = rope(frames, hd, theta);
    let mut want = Vec::new();
    for pos in 0..frames {
      let angles: Vec<f32> =
        (0..hd / 2).map(|i| pos as f32 * theta.powf(-((2 * i) as f32) / hd as f32)).collect();
      want.extend(angles.iter().copied().map(f32::cos));
      want.extend(angles.iter().copied().map(f32::sin));
    }
    assert_eq!(got, want);
  }

  #[test]
  fn crafted_heads_are_an_error() {
    let meta = |d: u32, heads: u32| {
      [
        ("parakeet.encoder.d_model", TestValue::U32(d)),
        ("parakeet.encoder.n_heads", TestValue::U32(heads)),
        ("parakeet.encoder.n_layers", TestValue::U32(1)),
        ("parakeet.encoder.ff_dim", TestValue::U32(32)),
      ]
    };
    let err = |d, heads| match config(&Gguf::with_meta(&meta(d, heads))) {
      Ok(_) => panic!("d_model {d}, {heads} heads was accepted"),
      Err(err) => err.to_string(),
    };

    let shape = "unsupported transformer shape";
    assert!(err(8, 0).contains(shape));
    assert!(err(0, 1).contains(shape));
    assert!(err(8, 3).contains(shape));
    assert!(err(6, 1).contains(shape));
    assert!(config(&Gguf::with_meta(&meta(8, 2))).is_ok());
  }

  #[test]
  fn turns() {
    // Four frames of two speakers: 0 talks in frames 0–2, 1 in frames 1 and 3.
    let probs = [0.9, 0.1, 0.6, 0.7, 0.5, 0.2, 0.1, 0.51];
    let turns: Vec<_> =
      super::turns(&probs, 2).iter().map(|t| (t.speaker, t.start_ms, t.end_ms)).collect();
    assert_eq!(turns, [(0, 0, 30), (1, 10, 20), (1, 30, 40)]);
    assert!(super::turns(&[], 4).is_empty());
  }

  #[test]
  fn strays() {
    // `(slot, first frame, end frame, probability)` of 10 ms frames, 0 elsewhere.
    let turns = |frames: usize, spans: &[(usize, usize, usize, f32)]| {
      let mut probs = vec![0.0; frames * 5];
      for &(s, first, end, p) in spans {
        (first..end).for_each(|t| probs[t * 5 + s] = p);
      }
      let turns = super::turns(&probs, 5);
      turns.iter().map(|t| (t.speaker, t.start_ms, t.end_ms)).collect::<Vec<_>>()
    };

    // 304 s of speech: 5 s is the minimum. Slot 0's second goes to the nearest turn, slot 1's;
    // slot 2's 4.5 s, half a second of it under slot 1, to slot 3, likely there; slot 4 keeps its
    // 6 s. The rest are 0, 1, 2.
    let spans = [
      (0, 0, 100, 0.9),
      (1, 300, 15000, 0.9),
      (2, 14950, 15400, 0.8),
      (3, 15000, 15400, 0.3),
      (3, 15400, 30000, 0.9),
      (4, 30000, 30600, 0.9),
    ];
    let want = [(0, 0, 1000), (0, 3000, 150000), (1, 150000, 300000), (2, 300000, 306000)];
    assert_eq!(turns(30600, &spans), want);

    // A 2 s clip of two speakers keeps both; in 10.1 s, 2% is 0.2 s and a 0.1 s voice goes.
    assert_eq!(
      turns(200, &[(0, 0, 100, 0.9), (1, 100, 200, 0.9)]),
      [(0, 0, 1000), (1, 1000, 2000)]
    );
    assert_eq!(turns(1010, &[(0, 0, 1000, 0.9), (1, 1000, 1010, 0.9)]), [(0, 0, 10100)]);
  }
}
