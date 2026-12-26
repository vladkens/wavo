// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! MOSS Whisper-style audio encoder, `VQAdaptor` bridge, [`EncoderSite`] placement enum, and
//! log-mel frontend helpers.

use super::ane;
use super::arena::EncArena;
use super::config::{AdaptorConfig, AudioConfig, Config, SILENCE_PEAK};
use crate::Device;
use crate::error::Result;
use crate::gguf::Gguf;
use crate::gpu::{Buffer, Channels, Epilogue, Gpu, Linear, Pass};
use crate::transformer::{self, Block, Encoder as Blocks, parallel};
use crate::whisper::frontend::Frontend;

/// Whisper-style 24-layer audio encoder in `mudler`'s `enc.*` tensor layout.
pub(super) struct AudioEncoder {
  conv1: Linear,
  conv2: Linear,
  pub(super) pos_buf: Buffer,
  pub(super) blocks: Blocks,
}

impl AudioEncoder {
  pub(super) fn load(gpu: &Gpu, g: &Gguf, cfg: &AudioConfig) -> Result<Self> {
    let (mels, d, f, src) = (cfg.mel_bins, cfg.d_model, cfg.ffn, cfg.max_src_pos);
    let conv = |name: &str, ch: usize| {
      let bias = g.tensor(&format!("{name}.b"), &[d])?.to_f32()?;
      gpu.conv(g.tensor(&format!("{name}.w"), &[3, ch, d])?, &bias)
    };
    let ln = |name: &str| {
      gpu.channels(
        &g.tensor(&format!("{name}.w"), &[d])?.to_f32()?,
        &g.tensor(&format!("{name}.b"), &[d])?.to_f32()?,
      )
    };
    let block_cfg = transformer::Config {
      d,
      heads: cfg.heads,
      layers: cfg.layers,
      d_ff: f,
      bias: true,
      position: transformer::Position::Learned,
      ffn: transformer::Ffn::Gelu,
      kv_heads: cfg.heads,
      norm: transformer::Norm::Layer,
    };
    let blocks = parallel(cfg.layers, |i| {
      let p = |n: &str| format!("enc.blk.{i}.{n}");
      let w = |n: &str, dims: &[usize]| g.tensor(&p(&format!("{n}.w")), dims);
      let b = |n: &str, dim: usize| g.tensor(&p(&format!("{n}.b")), &[dim])?.to_f32();
      let mut qkv_bias = Vec::with_capacity(3 * d);
      qkv_bias.extend(b("attn_q", d)?);
      qkv_bias.resize(2 * d, 0.0); // enc.blk.{i}.attn_k has no bias tensor.
      qkv_bias.extend(b("attn_v", d)?);
      Ok(Block {
        norm_attn: ln(&p("attn_ln"))?,
        qkv: gpu.linear(
          &[w("attn_q", &[d, d])?, w("attn_k", &[d, d])?, w("attn_v", &[d, d])?],
          &qkv_bias,
        )?,
        out: gpu.linear(&[w("attn_out", &[d, d])?], &b("attn_out", d)?)?,
        norm_ffn: ln(&p("ffn_ln"))?,
        fc1: gpu.linear(&[w("ffn_1", &[d, f])?], &b("ffn_1", f)?)?,
        fc2: gpu.linear(&[w("ffn_2", &[f, d])?], &b("ffn_2", d)?)?,
      })
    })?;
    gpu.prepare_gemms();
    Ok(Self {
      conv1: conv("enc.conv1", mels)?,
      conv2: conv("enc.conv2", d)?,
      pos_buf: {
        let pos = g.tensor("enc.pos_embd", &[d, src])?.to_f32()?;
        let buf = gpu.buffer(pos.len());
        gpu.write(&buf, &pos);
        buf
      },
      blocks: Blocks { cfg: block_cfg, blocks, norm: ln("enc.ln_post")? },
    })
  }

  pub(super) fn record_conv(
    &self,
    p: &mut Pass,
    mel: &Buffer,
    t: &transformer::Buffers,
    out: &Buffer,
    mels: usize,
    frames: usize,
  ) {
    let d = self.blocks.cfg.d;
    p.im2col(mel, &t.qkv, 2 * frames, mels, [3, 1, 1]);
    p.gemm(&t.qkv, &self.conv1, &t.h, 2 * frames, Epilogue::Gelu);
    p.im2col(&t.h, &t.qkv, 2 * frames, d, [3, 2, 1]);
    p.gemm(&t.qkv, &self.conv2, out, frames, Epilogue::GeluResidual);
  }

  pub(super) fn record(
    &self,
    p: &mut Pass,
    mel: &Buffer,
    t: &transformer::Buffers,
    mels: usize,
    frames: usize,
  ) {
    self.record_conv(p, mel, t, &t.x, mels, frames);
    self.blocks.record(p, t, frames, None);
  }
}

/// `VQAdaptor` bridge: `Linear(4*d -> h, SiLU) -> Linear(h -> h) -> LayerNorm(h, eps=1e-6)`.
pub(super) struct Adaptor {
  fc1: Linear,
  fc2: Linear,
  ln: Channels,
  eps: f32,
}

impl Adaptor {
  pub(super) fn load(gpu: &Gpu, g: &Gguf, cfg: &AdaptorConfig, hidden: usize) -> Result<Self> {
    let w = |n: &str, dims: &[usize]| g.tensor(&format!("adaptor.{n}.w"), dims);
    let b = |n: &str| g.tensor(&format!("adaptor.{n}.b"), &[hidden])?.to_f32();
    Ok(Self {
      fc1: gpu.linear(&[w("fc1", &[cfg.input_dim, hidden])?], &b("fc1")?)?,
      fc2: gpu.linear(&[w("fc2", &[hidden, hidden])?], &b("fc2")?)?,
      ln: gpu.channels(&w("ln", &[hidden])?.to_f32()?, &b("ln")?)?,
      eps: cfg.norm_eps,
    })
  }

  pub(super) fn record(
    &self,
    p: &mut Pass,
    input: &Buffer,
    h: &Buffer,
    out: &Buffer,
    rows: usize,
    width: usize,
  ) {
    p.gemm(input, &self.fc1, h, rows, Epilogue::Silu);
    p.gemm(h, &self.fc2, out, rows, Epilogue::Bias);
    p.layer_norm_eps(out, &self.ln, h, (rows, width), None, self.eps);
  }
}

/// Where the Whisper audio encoder and `VQAdaptor` bridge execute when the Qwen3 LM runs on GPU.
pub(super) enum EncoderSite {
  Gpu { encoder: Box<AudioEncoder>, adaptor: Box<Adaptor> },
  Ane(crate::ane::Model),
}

impl EncoderSite {
  /// The device reported for the whole model: the Neural Engine when the encoder runs on it.
  pub(super) fn device<'a>(&'a self, gpu: &'a Gpu) -> &'a Device {
    match self {
      Self::Gpu { .. } => gpu.info(),
      Self::Ane(_) => crate::ane::device(),
    }
  }
}

/// Prepared encoder input for one single-window GPU pass, matching the model's [`EncoderSite`].
pub(super) enum EncoderInput<'a> {
  Gpu { encoder: &'a AudioEncoder, adaptor: &'a Adaptor, mel_all: &'a [f32] },
  Ane { audio_emb: &'a [f32] },
}

/// Runs the Neural Engine encoder + adaptor program across each chunk in `chunk_toks`.
pub(super) fn run_ane(
  model: &crate::ane::Model,
  cfg: &Config,
  mel_all: &[f32],
  chunk_toks: &[usize],
) -> Result<Vec<f32>> {
  let total_audio: usize = chunk_toks.iter().sum();
  let (mels, h) = (cfg.audio.mel_bins, cfg.text.hidden);
  let mel_frames = cfg.frontend.nb_max_frames;
  let mut out = Vec::with_capacity(total_audio * h);
  for (ci, &toks) in chunk_toks.iter().enumerate() {
    let mel = &mel_all[ci * mel_frames * mels..][..mel_frames * mels];
    out.extend(ane::run(model, mel, cfg, toks)?);
  }
  Ok(out)
}

/// Shared encoder and adaptor state for encoding one window's mel chunks.
pub(super) struct ChunkEncoder<'a> {
  pub(super) cfg: &'a Config,
  pub(super) batch_max: usize,
  pub(super) enc: &'a EncArena,
  pub(super) encoder: &'a AudioEncoder,
  pub(super) adaptor: &'a Adaptor,
}

/// Encodes one window's mel chunks (batching up to 4 when the adapter supports batched attention)
/// and runs the adaptor into `adaptor_h`.
pub(super) fn encode_chunks_and_adapt(
  pass: &mut Pass,
  stage: &ChunkEncoder<'_>,
  chunk_toks: &[usize],
  adaptor_h: &Buffer,
) {
  let ChunkEncoder { cfg, batch_max, enc, encoder, adaptor } = *stage;
  let (mels, d, h) = (cfg.audio.mel_bins, cfg.audio.d_model, cfg.text.hidden);
  let (src, mel_frames, merge) =
    (cfg.audio.max_src_pos, cfg.frontend.nb_max_frames, cfg.adaptor.merge_size);
  let chunks = chunk_toks.len();
  let total_audio: usize = chunk_toks.iter().sum();
  let pos_buf = &encoder.pos_buf;
  let mut dst_row = 0usize;
  if batch_max > 1 && chunks > 1 {
    let mut ci = 0;
    while ci < chunks {
      let batch = (chunks - ci).min(batch_max);
      for b in 0..batch {
        pass.copy_rows(
          &enc.enc_mels,
          &enc.enc_mel,
          &[((ci + b) * mel_frames, 0, mel_frames)],
          mels,
        );
        pass.copy_rows(pos_buf, &enc.enc_t.y, &[(0, 0, src)], d);
        encoder.record_conv(pass, &enc.enc_mel, &enc.enc_t, &enc.enc_t.y, mels, src);
        pass.copy_rows(&enc.enc_t.y, &enc.enc_t.x, &[(0, b * src, src)], d);
      }
      encoder.blocks.record_batched(pass, &enc.enc_t, src, batch);
      let mut copies = Vec::with_capacity(batch);
      for (b, &toks) in chunk_toks[ci..ci + batch].iter().enumerate() {
        let enc_frames = toks * merge;
        copies.push((b * src, dst_row, enc_frames));
        dst_row += enc_frames;
      }
      pass.copy_rows(&enc.enc_t.y, &enc.adaptor_in, &copies, d);
      ci += batch;
    }
  } else {
    for (ci, &toks) in chunk_toks.iter().enumerate() {
      pass.copy_rows(&enc.enc_mels, &enc.enc_mel, &[(ci * mel_frames, 0, mel_frames)], mels);
      pass.copy_rows(pos_buf, &enc.enc_t.x, &[(0, 0, src)], d);
      encoder.record(pass, &enc.enc_mel, &enc.enc_t, mels, src);
      let enc_frames = toks * merge;
      pass.copy_rows(&enc.enc_t.y, &enc.adaptor_in, &[(0, dst_row, enc_frames)], d);
      dst_row += enc_frames;
    }
  }
  adaptor.record(pass, &enc.adaptor_in, adaptor_h, &enc.adaptor_out, total_audio, h);
}

/// Periodic Hann window of length `n` (matches PyTorch `torch.hann_window(n, periodic=True)`).
pub(super) fn periodic_hann(n: usize) -> Vec<f32> {
  (0..n)
    .map(|i| (0.5 * (1.0 - (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos())) as f32)
    .collect()
}

/// Log-mel frames of `pcm`, chunk by chunk, into one buffer of `mel_frames * mels` per chunk.
pub(super) fn compute_mel(
  frontend: &Frontend,
  pcm: &[f32],
  chunk_samples: usize,
  mel_frames: usize,
  mels: usize,
) -> Vec<f32> {
  let stride = mel_frames * mels;
  let chunks = if chunk_samples == 0 { 0 } else { pcm.len().div_ceil(chunk_samples) };
  if chunks == 0 || stride == 0 {
    return Vec::new();
  }
  let mut mel = vec![0.0f32; chunks * stride];
  let fill = |ci: usize, slot: &mut [f32]| {
    let start = ci * chunk_samples;
    let end = (start + chunk_samples).min(pcm.len());
    frontend.compute_into(&pcm[start..end], slot);
  };
  if chunks == 1 {
    fill(0, &mut mel);
    return mel;
  }
  let workers = chunks.min(4);
  let per = chunks.div_ceil(workers);
  std::thread::scope(|s| {
    for (group, dst) in mel.chunks_mut(per * stride).enumerate() {
      s.spawn(move || {
        for (k, slot) in dst.chunks_exact_mut(stride).enumerate() {
          fill(group * per + k, slot);
        }
      });
    }
  });
  mel
}

/// True when `pcm` has no sample reaching [`SILENCE_PEAK`].
pub(super) fn is_silent(pcm: &[f32]) -> bool {
  !pcm.iter().any(|&x| x.abs() >= SILENCE_PEAK)
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::whisper::frontend::{HOP, N_FFT};

  #[test]
  fn periodic_hann_matches_expected_shape() {
    let w = periodic_hann(400);
    assert_eq!(w.len(), 400);
    assert_eq!(w[0], 0.0);
    assert!((w[200] - 1.0).abs() < 1e-6);
    assert!((w[1] - w[399]).abs() < 1e-6);
  }

  #[test]
  fn compute_mel_matches_chunked_frontend_inline_and_threaded() {
    let mels = 4;
    let mel_frames = 10;
    let chunk_samples = mel_frames * HOP;
    let bins = N_FFT / 2 + 1;
    let window = periodic_hann(N_FFT);
    let filters: Vec<f32> = (0..bins * mels).map(|i| ((i % 7) as f32 + 1.0) * 0.05).collect();
    let frontend = Frontend::from_parts(mels, chunk_samples, window, filters);
    let stride = mel_frames * mels;

    // 0 chunks -> empty.
    assert!(compute_mel(&frontend, &[], chunk_samples, mel_frames, mels).is_empty());

    // 1 chunk (inline), 2 chunks (2 workers), and 5 chunks with a partial tail (4 workers, per=2).
    for len in [chunk_samples / 2, chunk_samples * 2, chunk_samples * 4 + chunk_samples / 3] {
      let pcm: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.017).sin() * 0.5).collect();
      let got = compute_mel(&frontend, &pcm, chunk_samples, mel_frames, mels);
      let chunks = pcm.len().div_ceil(chunk_samples);
      assert_eq!(got.len(), chunks * stride);
      for (ci, chunk) in pcm.chunks(chunk_samples).enumerate() {
        let mut expected = vec![0.0f32; stride];
        let frames = frontend.compute(chunk);
        let n = frames.len().min(stride);
        expected[..n].copy_from_slice(&frames[..n]);
        assert_eq!(&got[ci * stride..(ci + 1) * stride], expected.as_slice());
      }
    }
  }
}
