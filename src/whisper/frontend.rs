// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Log-mel features as transcribe.cpp computes them for Whisper and Qwen3-ASR
//! (`src/transcribe-mel.cpp`): Whisper's audio up to 30 s zero-padded to 30 s, reflect padding of
//! 200, periodic Hann window and Slaney filterbank from the GGUF, an f32 mixed-radix FFT of 400,
//! power, f64 mel sums, `log10(max(·, 1e-10))`, the last frame dropped, then clamped to the global
//! maximum − 8 and scaled as `(x + 4) / 4`.

use crate::cpu::ops;
use crate::error::{Result, bail};
use crate::fft::Rfft8;
use crate::gguf::Gguf;

pub const N_FFT: usize = 400;
pub const HOP: usize = 160;
const BINS: usize = N_FFT / 2 + 1;
/// A window: 30 s of samples, 3000 frames.
pub const SAMPLES: usize = 480_000;

pub struct Frontend {
  mels: usize,
  /// Audio shorter than this many samples is zero-padded to it.
  len: usize,
  window: Vec<f32>,
  /// Mel filterbank weights widened to f64 for the mel sum.
  filters: ops::MelFilterbank<f64>,
  fft: Rfft8<f32>,
}

impl Frontend {
  /// `mels` filters; audio shorter than `len` samples is zero-padded to it (Whisper's window).
  pub fn new(g: &Gguf, mels: usize, len: usize) -> Result<Self> {
    if mels == 0 {
      bail!("whisper frontend mel count must be nonzero");
    }
    let window = g.tensor("frontend.window", &[N_FFT])?.to_f32()?;
    if window.len() != N_FFT {
      bail!("whisper frontend window decoded to {} values, expected {N_FFT}", window.len());
    }
    let filters = g.tensor("frontend.mel_filterbank", &[BINS, mels])?.to_f32()?;
    if filters.len() != BINS * mels {
      bail!(
        "whisper frontend mel_filterbank decoded to {} values, expected {}",
        filters.len(),
        BINS * mels
      );
    }
    Ok(Self::from_parts(mels, len, window, filters))
  }

  /// Builds a frontend from an already-loaded periodic Hann `window` (`N_FFT`) and Slaney
  /// `filters` (`[mels][BINS]`).
  pub fn from_parts(mels: usize, len: usize, window: Vec<f32>, filters: Vec<f32>) -> Self {
    let filters = ops::MelFilterbank::new(&filters, BINS);
    Self { mels, len, window, filters, fft: Rfft8::new(N_FFT) }
  }

  /// Features `[frames][mels]`, one per 160 samples after the padding to `len`: none for less.
  pub fn compute(&self, pcm: &[f32]) -> Vec<f32> {
    let len = pcm.len().max(self.len);
    let frames = if len < HOP { 0 } else { len / HOP };
    let mut mel = vec![0f32; frames * self.mels];
    self.compute_into(pcm, &mut mel);
    mel
  }

  /// Writes the features `compute` returns into the start of `dst` and returns how many values it
  /// wrote (`frames * mels`, the length `compute` returns), or 0 when `pcm`, padded to `len`, is
  /// shorter than `HOP`.
  ///
  /// Every value of the written prefix is overwritten, so `dst` need not be zeroed; values past
  /// the prefix are left untouched.
  ///
  /// # Panics
  ///
  /// When `dst` is shorter than `frames * mels` for the frames `pcm` produces.
  pub fn compute_into(&self, pcm: &[f32], dst: &mut [f32]) -> usize {
    let len = pcm.len().max(self.len);
    if len < HOP {
      return 0;
    }
    let pad = N_FFT / 2;
    let mut padded = vec![0f32; len + N_FFT];
    padded[pad..pad + pcm.len()].copy_from_slice(pcm);
    for i in 0..pad {
      padded[i] = padded[2 * pad - i];
      padded[pad + len + i] = padded[pad + len - 2 - i];
    }
    let frames = len / HOP;
    let mels = self.mels;
    let n = frames * mels;
    assert!(
      dst.len() >= n,
      "whisper frontend compute_into: dst holds {} values, needs {n} ({frames} frames × {mels} mels)",
      dst.len()
    );
    let dst = &mut dst[..n];
    let silent = 1e-10f64.log10() as f32;
    // Frames past the audio's padded end are zero (already filled with `silent`), so split only
    // the active prefix across four threads (3 spawned + current).
    let active = if pcm.is_empty() {
      0
    } else if pcm.len() + pad <= len {
      (pcm.len() + pad).div_ceil(HOP).min(frames)
    } else {
      frames
    };
    dst.fill(silent);
    ops::par_frame_chunks(&mut dst[..active * mels], mels, 0, 256, |frame0, out| {
      self.compute_range(&padded, frame0, out, silent);
    });
    // The tail is digital silence and cannot exceed the active prefix's max. Avoid scanning it;
    // normalize its identical values with one fill below.
    let active_len = active * mels;
    let max = if active_len == 0 { silent } else { ops::max_slice(&dst[..active_len]) };
    let floor = (max as f64 - 8.0) as f32;
    for v in &mut dst[..active_len] {
      let x = if *v > floor { *v } else { floor };
      *v = (x + 4.0) * 0.25;
    }
    let quiet = if silent > floor { silent } else { floor };
    dst[active_len..].fill((quiet + 4.0) * 0.25);
    n
  }

  fn compute_range(&self, padded: &[f32], frame0: usize, out: &mut [f32], silent: f32) {
    let mels = self.mels;
    let (mut re, mut im) = ([[0f32; 8]; N_FFT / 2], [[0f32; 8]; N_FFT / 2]);
    let mut power = [[0f64; 8]; BINS];
    for (batch, chunk) in out.chunks_mut(8 * mels).enumerate() {
      let base = frame0 + batch * 8;
      let count = chunk.len() / mels;
      let last = count - 1;
      let fs = std::array::from_fn(|l| &padded[(base + l.min(last)) * HOP..][..N_FFT]);
      // Skip the FFT when all eight frames in the batch are digital silence.
      let span = &padded[base * HOP..(base + last) * HOP + N_FFT];
      if is_all_zero(span) {
        chunk.fill(silent);
        continue;
      }
      self.fft.power_windowed(fs, &self.window, &mut re, &mut im, &mut power);
      self.filters.apply8(&power, chunk, count);
      ops::log10_floor_inplace(chunk, 1e-10);
      if chunk.iter().any(|v| v.is_infinite() && *v > 0.0) {
        self.log10_overflow_fallback(&power, chunk, count);
      }
    }
  }

  /// Recomputes `log10(max(sum, 1e-10))` in `f64` for mel bins whose `f64` sum exceeded `f32::MAX`.
  fn log10_overflow_fallback(&self, power: &[[f64; 8]; BINS], chunk: &mut [f32], count: usize) {
    let mels = self.mels;
    for (m, (lo, ws)) in self.filters.filters().enumerate() {
      for l in 0..count {
        let slot = &mut chunk[l * mels + m];
        if slot.is_infinite() && *slot > 0.0 {
          let mut sum = 0.0f64;
          for (&w, p) in ws.iter().zip(&power[lo..lo + ws.len()]) {
            sum = ops::fma64(w, p[l], sum);
          }
          *slot = sum.max(1e-10).log10() as f32;
        }
      }
    }
  }
}

/// Whether every sample in `x` is ±0.0, vectorized via bitwise OR of non-sign bits.
fn is_all_zero(x: &[f32]) -> bool {
  let (chunks, tail) = x.as_chunks::<16>();
  let mut acc = [0u32; 16];
  for c in chunks {
    for (a, &v) in acc.iter_mut().zip(c) {
      *a |= v.to_bits() & 0x7fff_ffff;
    }
  }
  let mut any = acc.into_iter().fold(0u32, |a, b| a | b);
  for &v in tail {
    any |= v.to_bits() & 0x7fff_ffff;
  }
  any == 0
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::gguf::Type;

  #[test]
  fn rejects_short_q8_frontend_tensors() {
    let q8 = |n: usize| vec![0u8; (n / 32) * 34];
    let ok_win: Vec<u8> = [1.0f32; N_FFT].iter().flat_map(|v| v.to_le_bytes()).collect();
    let ok_filt: Vec<u8> = vec![0u8; BINS * 80 * 4];
    let bad_win = Gguf::with_tensors(&[
      ("frontend.window", &[N_FFT], Type::Q8_0, &q8(N_FFT)),
      ("frontend.mel_filterbank", &[BINS, 80], Type::F32, &ok_filt),
    ]);
    assert!(Frontend::new(&bad_win, 80, HOP).is_err());
    let bad_filt = Gguf::with_tensors(&[
      ("frontend.window", &[N_FFT], Type::F32, &ok_win),
      ("frontend.mel_filterbank", &[BINS, 80], Type::Q8_0, &q8(BINS * 80)),
    ]);
    assert!(Frontend::new(&bad_filt, 80, HOP).is_err());
  }

  #[test]
  fn handles_mel_sum_above_f32_max() {
    let win: Vec<u8> = [1.0f32; N_FFT].iter().flat_map(|v| v.to_le_bytes()).collect();
    let filt: Vec<u8> = [f32::MAX; BINS].iter().flat_map(|v| v.to_le_bytes()).collect();
    let g = Gguf::with_tensors(&[
      ("frontend.window", &[N_FFT], Type::F32, &win),
      ("frontend.mel_filterbank", &[BINS, 1], Type::F32, &filt),
    ]);
    let fe = Frontend::new(&g, 1, 2 * HOP).unwrap();
    let mut pcm = vec![0.0f32; 2 * HOP];
    pcm[0] = 1.0;
    let out = fe.compute(&pcm);
    let want_log = (BINS as f64 * f32::MAX as f64).log10() as f32;
    let want = (want_log + 4.0) * 0.25;
    assert!(out[0].is_finite() && (out[0] - want).abs() < 1e-4, "{} vs {want}", out[0]);
  }

  #[test]
  fn compute_into_matches_compute_bit_for_bit() {
    let mels = 3;
    let window: Vec<f32> = (0..N_FFT)
      .map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / N_FFT as f32).cos())
      .collect();
    let mut filters = vec![0f32; BINS * mels];
    for (m, row) in filters.as_chunks_mut::<BINS>().0.iter_mut().enumerate() {
      for (k, w) in row.iter_mut().enumerate() {
        *w = ((k + 2 * m) % 7) as f32 / 7.0;
      }
    }
    let full = Frontend::from_parts(mels, 4 * HOP, window.clone(), filters.clone());
    let none = Frontend::from_parts(mels, 0, window, filters);
    let pcm: Vec<f32> = (0..20 * HOP + 87).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
    let cases: [(&Frontend, &[f32]); 7] = [
      // Short: less than a hop of audio with no minimum window is no frames at all.
      (&none, &[]),
      (&none, &pcm[..HOP - 1]),
      // Exactly one hop, and a hop plus a partial frame (the partial tail frame is dropped).
      (&none, &pcm[..HOP]),
      (&none, &pcm[..HOP + 1]),
      // Multi-frame, non-aligned to the hop and to the 8-frame FFT batch.
      (&none, &pcm[..20 * HOP + 87]),
      // Shorter than the window: the tail frames are digital silence.
      (&full, &pcm[..123]),
      (&full, &pcm[..4 * HOP]),
    ];
    for (fe, pcm) in cases {
      let want = fe.compute(pcm);
      // Garbage that no output value could be, so only a full overwrite can pass.
      let mut dst: Vec<f32> = (0..want.len() + 5).map(|i| -1e30 - i as f32).collect();
      let tail = dst[want.len()..].to_vec();
      let n = fe.compute_into(pcm, &mut dst);
      assert_eq!(n, want.len(), "pcm of {} samples", pcm.len());
      for (i, (got, want)) in dst[..n].iter().zip(&want).enumerate() {
        assert_eq!(got.to_bits(), want.to_bits(), "value {i}, pcm of {} samples", pcm.len());
      }
      assert_eq!(&dst[want.len()..], &tail[..], "wrote past {n} values");
    }
  }

  #[test]
  #[should_panic(expected = "whisper frontend compute_into: dst holds 0 values, needs 1")]
  fn compute_into_rejects_short_dst() {
    let fe = Frontend::from_parts(1, 0, vec![1.0; N_FFT], vec![1.0; BINS]);
    let _ = fe.compute_into(&[0.25; HOP], &mut []);
  }

  #[test]
  fn active_prefix_matches_full_silent_tail_computation() {
    let mut filter = vec![0.0f32; BINS];
    filter[0] = 1.0;
    let fe = Frontend {
      mels: 1,
      len: 40 * HOP,
      window: vec![1.0; N_FFT],
      filters: ops::MelFilterbank::new(&filter, BINS),
      fft: Rfft8::new(N_FFT),
    };
    let pcm: Vec<f32> = (0..4 * HOP + 87).map(|i| (i % 19) as f32 / 19.0).collect();
    let got = fe.compute(&pcm);

    let len = fe.len;
    let pad = N_FFT / 2;
    let mut padded = vec![0.0; len + N_FFT];
    padded[pad..pad + pcm.len()].copy_from_slice(&pcm);
    for i in 0..pad {
      padded[i] = padded[2 * pad - i];
      padded[pad + len + i] = padded[pad + len - 2 - i];
    }
    let silent = 1e-10f64.log10() as f32;
    let mut want = vec![silent; len / HOP];
    fe.compute_range(&padded, 0, &mut want, silent);
    let max = want.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let floor = (max as f64 - 8.0) as f32;
    for x in &mut want {
      *x = (x.max(floor) + 4.0) * 0.25;
    }
    assert_eq!(got, want);
  }
}
