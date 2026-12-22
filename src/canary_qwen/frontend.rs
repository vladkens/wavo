// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Log-mel features as transcribe.cpp computes them for Canary-Qwen (`src/transcribe-mel.cpp`):
//! pre-emphasis in f64, reflect padding of `n_fft / 2` on each side, a symmetric Hann window of
//! `win_length` centred in an f64 FFT of `n_fft`, power cast to f32, the GGUF's baked Slaney
//! filterbank, `ln(mel + 2⁻²⁴)`, then each mel bin normalized over all frames with an unbiased
//! variance, and the last frame dropped (NeMo's padding frame). The GGUF's dither is never
//! applied. Frames are computed in blocks on threads.

use std::ops::Range;

use crate::cpu::par_each;
use crate::error::Result;
use crate::fft::Rfft8;
use crate::gguf::Gguf;

pub const MELS: usize = 128;
pub const N_FFT: usize = 512;
pub const WINDOW: usize = 400;
pub const HOP: usize = 160;
pub const PRE_EMPHASIS: f32 = 0.97;
pub const F_MAX: f32 = 8000.0;
const BINS: usize = N_FFT / 2 + 1;
const LOG_EPS: f32 = 1.0 / (1 << 24) as f32;
const NORM_EPS: f32 = 1e-5;
/// Frames a thread takes at a time.
const BLOCK: usize = 32;

/// Checks that the GGUF's `stt.frontend.*` keys describe this frontend.
pub fn check(g: &Gguf) -> Result<()> {
  for (key, want) in [
    ("type", "mel"),
    ("window", "hann"),
    ("normalize", "per_feature"),
    ("pad_mode", "reflect"),
    ("mel_norm", "slaney"),
  ] {
    g.check(&format!("stt.frontend.{key}"), &[want])?;
  }
  for (key, want) in [
    ("sample_rate", 16000),
    ("num_mels", MELS),
    ("n_fft", N_FFT),
    ("win_length", WINDOW),
    ("hop_length", HOP),
  ] {
    g.check(&format!("stt.frontend.{key}"), &[want as u32])?;
  }
  for (key, want) in [("pre_emphasis", PRE_EMPHASIS), ("f_min", 0.0), ("f_max", F_MAX)] {
    g.check(&format!("stt.frontend.{key}"), &[want])?;
  }
  g.check("stt.frontend.center", &[true])?;
  Ok(())
}

pub struct Frontend {
  /// `[N_FFT]`, the window centred.
  window: Vec<f64>,
  /// `[MELS][BINS]`
  filters: Vec<f32>,
  /// Per filter, its nonzero bins.
  spans: Vec<Range<usize>>,
  fft: Rfft8<f64>,
}

impl Frontend {
  /// The frontend of the GGUF's baked filterbank and window (`frontend.mel_filterbank`,
  /// `frontend.window`): NeMo's preprocessor in BF16 rounds them, which is part of the model.
  pub fn load(g: &Gguf) -> Result<Self> {
    check(g)?;
    let filters = g.tensor("frontend.mel_filterbank", &[BINS, MELS])?.to_f32()?;
    let window = g.tensor("frontend.window", &[WINDOW])?.to_f32()?;
    let pad = (N_FFT - WINDOW) / 2;
    let mut centred = vec![0.0; N_FFT];
    for (c, &w) in centred[pad..].iter_mut().zip(&window) {
      *c = w as f64;
    }
    let spans = (filters.as_chunks::<BINS>().0.iter())
      .map(|f| {
        let lo = f.iter().position(|&w| w != 0.0).unwrap_or(0);
        lo..f.iter().rposition(|&w| w != 0.0).map_or(lo, |i| i + 1)
      })
      .collect();
    Ok(Self { window: centred, filters, spans, fft: Rfft8::new(N_FFT) })
  }

  /// Features of 16 kHz PCM, time-major `[pcm.len() / 160][MELS]`: the padding frame is dropped.
  /// Empty below 2 frames or `n_fft / 2 + 1` samples, too few for the normalization or the reflect
  /// padding.
  pub fn compute(&self, pcm: &[f32]) -> Vec<f32> {
    let frames = pcm.len() / HOP + 1;
    if frames < 2 || pcm.len() < N_FFT / 2 + 1 {
      return Vec::new();
    }

    let mut mel = self.log_mel(pcm, frames);
    // Unbiased statistics over all frames, as NeMo normalizes before it masks the padding frame.
    for m in 0..MELS {
      let column = || (0..frames).map(|t| mel[t * MELS + m] as f64);
      let mean = column().sum::<f64>() / frames as f64;
      let var = column().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (frames - 1) as f64;
      let inv = 1.0 / (var.sqrt() + NORM_EPS as f64);
      for t in 0..frames {
        mel[t * MELS + m] = ((mel[t * MELS + m] as f64 - mean) * inv) as f32;
      }
    }
    mel.truncate((frames - 1) * MELS);
    mel
  }

  /// The log-mel of `frames` frames of `pcm`, time-major `[frames][MELS]`.
  fn log_mel(&self, pcm: &[f32], frames: usize) -> Vec<f32> {
    let pad = N_FFT / 2;
    let n = pcm.len();
    // Pre-emphasis in f64, then torch's reflect padding.
    let mut padded = vec![0f64; n + 2 * pad];
    padded[pad] = pcm[0] as f64;
    for i in 1..n {
      padded[pad + i] = pcm[i] as f64 - PRE_EMPHASIS as f64 * pcm[i - 1] as f64;
    }
    for i in 0..pad {
      padded[i] = padded[2 * pad - i];
      padded[pad + n + i] = padded[pad + n - 2 - i];
    }

    let mut mel = vec![0f32; frames * MELS];
    let scratch =
      || (vec![[0f64; 8]; N_FFT / 2], vec![[0f64; 8]; N_FFT / 2], vec![[0f32; 8]; BINS]);
    let blocks = mel.chunks_mut(BLOCK * MELS).enumerate();
    let zeros = [0f64; N_FFT];
    par_each(blocks, scratch, |(re, im, power), (b, out)| {
      let rows = out.as_chunks_mut::<MELS>().0;
      for (g, chunk) in rows.chunks_mut(8).enumerate() {
        let base_t = b * BLOCK + g * 8;
        let ptrs: [&[f64]; 8] = std::array::from_fn(|l| {
          if l < chunk.len() {
            let t = base_t + l;
            &padded[t * HOP..t * HOP + N_FFT]
          } else {
            &zeros[..]
          }
        });
        self.fft.power_windowed(ptrs, &self.window, re, im, power);
        for (l, row) in chunk.iter_mut().enumerate() {
          let filters = self.filters.as_chunks::<BINS>().0.iter().zip(&self.spans);
          for (m, (filter, span)) in row.iter_mut().zip(filters) {
            let e = (filter[span.clone()].iter().zip(&power[span.clone()]))
              .fold(0f32, |s, (w, p)| w.mul_add(p[l], s));
            *m = (e + LOG_EPS).ln();
          }
        }
      }
    });

    mel
  }
}
