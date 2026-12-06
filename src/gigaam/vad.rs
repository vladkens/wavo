// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! GigaAM's voice activity detector: the frontend and the Conformer encoder of the speech-to-text
//! models (5 small blocks, subsampling kernel 3) and a one-class head whose sigmoid is the
//! probability of speech per 40 ms frame, over independent windows of 10 s, as GigaAM's
//! `speech_probabilities` (`gigaam/vad_utils.py`) runs it.

use super::encoder::Encoder;
use super::frontend::{Frontend, HOP, N_FFT};
use super::{FRAME_MS, config, cpu};
use crate::ane::{Backend, Target};
use crate::error::{Result, bail};
use crate::gguf::Gguf;
use crate::gpu::half;

/// Mel frames per encoder frame.
const STACK: usize = (FRAME_MS as usize * 16) / HOP;

pub struct Vad {
  frontend: Frontend,
  backend: Backend<Encoder, cpu::Encoder>,
  /// Mel frames per window.
  window: usize,
}

impl Vad {
  /// The detector of `g` on the GPU or the CPU.
  pub fn load(g: &Gguf, target: Target) -> Result<Self> {
    let cfg = config(g)?;
    let (d, head) = (cfg.conformer.d, &cfg.head);
    if head.1 != [1, d, 1] {
      bail!("a VAD head of {:?}, not one class", head.1);
    }

    let secs = g.get::<f32>("stt.gigaam.vad.window_sec")?;
    let steps = (secs * 1000.0 / FRAME_MS as f32).round() as usize;
    if steps == 0 {
      bail!("stt.gigaam.vad.window_sec is {secs}");
    }

    let frontend = Frontend::new(g, cfg.mels)?;
    let backend = Backend::new(
      target,
      |gpu| {
        let (name, dims) = &cfg.head;
        Encoder::new(gpu, g, cfg.conformer, (cfg.mels, cfg.subs), cfg.theta, (name, dims))
      },
      || cpu::Encoder::new(g, config(g)?),
    )?;
    Ok(Self { frontend, backend, window: steps * STACK })
  }

  pub fn device(&self) -> &crate::Device {
    self.backend.device()
  }

  /// The probability of speech in each 40 ms frame of 16 kHz `pcm`: the encoder frames of each
  /// 10 s window, the last window shorter. Empty for audio shorter than one mel frame (20 ms).
  pub fn probabilities(&self, pcm: &[f32]) -> Result<Vec<f32>> {
    let frames = pcm.len().checked_sub(N_FFT).map_or(0, |n| n / HOP + 1);
    let mut out = Vec::with_capacity(frames / STACK + 1);
    for start in (0..frames).step_by(self.window) {
      // Mel frames don't overlap windows: each window's own samples give the same ones.
      let n = self.window.min(frames - start);
      let mel = self.frontend.compute(&pcm[start * HOP..(start + n - 1) * HOP + N_FFT]);
      let logits = match &self.backend {
        Backend::Gpu(gpu) => gpu.1.run(&gpu.0, &mel)?,
        Backend::Cpu(encoder) => encoder.run(&mel),
        Backend::Ane(_) => bail!("the VAD runs on the GPU or the CPU"),
      };
      debug_assert_eq!(logits.len(), half(half(n)));
      out.extend(logits.into_iter().map(|x| 1.0 / (1.0 + (-x).exp())));
    }

    Ok(out)
  }
}
