// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Log-mel features: periodic Hann window and HTK filterbank from the GGUF, FFT 320, hop 160,
//! full frames only (`center=False`), power spectrum, `ln(clamp(mel, 1e-9, 1e9))`.

use crate::cpu::ops;
use crate::error::{Result, bail};
use crate::fft::Rfft8;
use crate::gguf::Gguf;

pub const N_FFT: usize = 320;
pub const HOP: usize = 160;
const BINS: usize = N_FFT / 2 + 1;
/// Minimum frames before splitting across 4 threads beats thread-spawn overhead.
const PAR_MIN_FRAMES: usize = 512;

pub struct Frontend {
  mels: usize,
  window: Vec<f32>,
  filters: ops::MelFilterbank<f32>,
  fft: Rfft8<f32>,
}

impl Frontend {
  pub fn new(g: &Gguf, mels: usize) -> Result<Self> {
    if mels == 0 {
      bail!("gigaam frontend mel count must be nonzero");
    }
    let filters = g.tensor("frontend.mel_filterbank", &[BINS, mels])?.to_f32()?;
    if filters.len() != BINS * mels {
      bail!(
        "gigaam frontend mel_filterbank decoded to {} values, expected {}",
        filters.len(),
        BINS * mels
      );
    }
    let window = g.tensor("frontend.window", &[N_FFT])?.to_f32()?;
    if window.len() != N_FFT {
      bail!("gigaam frontend window decoded to {} values, expected {N_FFT}", window.len());
    }
    let filters = ops::MelFilterbank::new(&filters, BINS);
    Ok(Self { mels, window, filters, fft: Rfft8::new(N_FFT) })
  }

  /// Mel bands per frame.
  pub fn mels(&self) -> usize {
    self.mels
  }

  /// Features of 16 kHz PCM, time-major `[frames][mels]`.
  pub fn compute(&self, pcm: &[f32]) -> Vec<f32> {
    if pcm.len() < N_FFT {
      return Vec::new();
    }
    let frames = (pcm.len() - N_FFT) / HOP + 1;
    let mels = self.mels;
    let mut out = vec![0f32; frames * mels];
    ops::par_frame_chunks(&mut out, mels, 0, PAR_MIN_FRAMES, |frame0, slice| {
      self.compute_range(pcm, frame0, slice);
    });
    out
  }

  fn compute_range(&self, pcm: &[f32], frame0: usize, out: &mut [f32]) {
    let mels = self.mels;
    let (mut re, mut im) = ([[0f32; 8]; N_FFT / 2], [[0f32; 8]; N_FFT / 2]);
    let mut power = [[0f32; 8]; BINS];

    for (batch, chunk) in out.chunks_mut(8 * mels).enumerate() {
      let base = frame0 + batch * 8;
      let count = chunk.len() / mels;
      let last = count - 1;
      let fs = std::array::from_fn(|l| &pcm[(base + l.min(last)) * HOP..][..N_FFT]);
      self.fft.power_windowed(fs, &self.window, &mut re, &mut im, &mut power);
      self.filters.apply8(&power, chunk, count);
      ops::ln_clamp_inplace(chunk, 1e-9, 1e9);
    }
  }
}
