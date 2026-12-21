// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! MOSS-Transcribe-Diarize on the CPU: Whisper 24-layer audio encoder (`enc.*`), 4× temporal merge
//! with `VQAdaptor` (`Linear -> SiLU -> Linear -> LayerNorm(eps)`), and Qwen3 LM via
//! `crate::qwen3::cpu::Lm`.

use std::sync::{Mutex, PoisonError};

use super::{AdaptorConfig, AudioConfig, Config, Plan, lm_layer_name};
use crate::cpu::gemm::{Linear, gemm};
use crate::cpu::ops::{im2col, layer_norm_eps};
use crate::cpu::transformer::{Block, Encoder as Blocks, Norm};
use crate::error::{Result, bail};
use crate::gguf::Gguf;
use crate::gpu::Epilogue;
use crate::qwen3::cpu::{Cache, Lm, StepScratch};
use crate::qwen3::lm::Config as LmConfig;
use crate::qwen3::{STOP, TRIM, repeating, trim};
use crate::transformer::{self, parallel, rope_table_extend};

/// Whisper-style audio encoder in `mudler`'s `enc.*` tensor layout on CPU.
struct AudioEncoder {
  mels: usize,
  src: usize,
  conv1: Linear,
  conv2: Linear,
  /// `[src][d]`, the start of the residual stream.
  pos_embd: Vec<f32>,
  blocks: Blocks,
}

impl AudioEncoder {
  fn load(g: &Gguf, cfg: &AudioConfig) -> Result<Self> {
    let (mels, d, f, src) = (cfg.mel_bins, cfg.d_model, cfg.ffn, cfg.max_src_pos);
    let conv = |name: &str, ch: usize| {
      let bias = g.tensor(&format!("{name}.b"), &[d])?.to_f32()?;
      Linear::new(&[g.tensor(&format!("{name}.w"), &[3, ch, d])?], bias)
    };
    let ln = |name: &str| -> Result<Norm> {
      Ok((
        g.tensor(&format!("{name}.w"), &[d])?.to_f32()?,
        g.tensor(&format!("{name}.b"), &[d])?.to_f32()?,
      ))
    };
    let block_cfg = transformer::Config {
      d,
      heads: cfg.heads,
      layers: cfg.layers,
      d_ff: f,
      bias: true,
      rot: 0,
      neox: false,
      gated: false,
      kv_heads: cfg.heads,
      rms: None,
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
        qkv: Linear::new(
          &[w("attn_q", &[d, d])?, w("attn_k", &[d, d])?, w("attn_v", &[d, d])?],
          qkv_bias,
        )?,
        out: Linear::new(&[w("attn_out", &[d, d])?], b("attn_out", d)?)?,
        norm_ffn: ln(&p("ffn_ln"))?,
        fc1: Linear::new(&[w("ffn_1", &[d, f])?], b("ffn_1", f)?)?,
        fc2: Linear::new(&[w("ffn_2", &[f, d])?], b("ffn_2", d)?)?,
      })
    })?;
    Ok(Self {
      mels,
      src,
      conv1: conv("enc.conv1", mels)?,
      conv2: conv("enc.conv2", d)?,
      pos_embd: g.tensor("enc.pos_embd", &[d, src])?.to_f32()?,
      blocks: Blocks { cfg: block_cfg, blocks, norm: ln("enc.ln_post")? },
    })
  }

  /// Encodes one chunk of mel frames `[2·src][mels]` into `[src][d]`.
  fn run(&self, mel: &[f32]) -> Vec<f32> {
    let (t, d, mels) = (self.src, self.blocks.cfg.d, self.mels);
    let mut h = vec![0.0; 2 * t * d];
    gemm(&im2col(mel, 2 * t, mels, [3, 1, 1]), &self.conv1, &mut h, 2 * t, Epilogue::Gelu);
    let mut x = self.pos_embd.clone();
    gemm(&im2col(&h, 2 * t, d, [3, 2, 1]), &self.conv2, &mut x, t, Epilogue::GeluResidual);
    self.blocks.run(x, t, None)
  }
}

/// `VQAdaptor` bridge: `Linear(4*d -> h, SiLU) -> Linear(h -> h) -> LayerNorm(h, eps)`.
struct Adaptor {
  fc1: Linear,
  fc2: Linear,
  ln: Norm,
  eps: f32,
}

impl Adaptor {
  fn load(g: &Gguf, cfg: &AdaptorConfig, hidden: usize) -> Result<Self> {
    let w = |n: &str, dims: &[usize]| g.tensor(&format!("adaptor.{n}.w"), dims);
    let b = |n: &str| g.tensor(&format!("adaptor.{n}.b"), &[hidden])?.to_f32();
    Ok(Self {
      fc1: Linear::new(&[w("fc1", &[cfg.input_dim, hidden])?], b("fc1")?)?,
      fc2: Linear::new(&[w("fc2", &[hidden, hidden])?], b("fc2")?)?,
      ln: (w("ln", &[hidden])?.to_f32()?, b("ln")?),
      eps: cfg.norm_eps,
    })
  }

  fn run(&self, input: &[f32], rows: usize, width: usize) -> Vec<f32> {
    let mut h = vec![0.0; rows * width];
    let mut out = vec![0.0; rows * width];
    gemm(input, &self.fc1, &mut h, rows, Epilogue::Silu);
    gemm(&h, &self.fc2, &mut out, rows, Epilogue::Bias);
    layer_norm_eps(&out, (&self.ln.0, &self.ln.1), &mut h, None, self.eps);
    h
  }
}

struct CpuScratch {
  cache: Cache,
  rope: Vec<f32>,
  step: StepScratch,
}

pub struct CpuModel {
  encoder: AudioEncoder,
  adaptor: Adaptor,
  lm: Lm,
  scratch: Mutex<Option<CpuScratch>>,
}

impl CpuModel {
  fn load(g: &Gguf, cfg: &Config, lm_cfg: LmConfig) -> Result<Self> {
    let (encoder, adaptor, lm) = std::thread::scope(|s| {
      let enc = s.spawn(|| AudioEncoder::load(g, &cfg.audio));
      let adp = s.spawn(|| Adaptor::load(g, &cfg.adaptor, cfg.text.hidden));
      let lm = Lm::load_with(
        g,
        lm_cfg,
        cfg.text.vocab_size,
        "token_embd.weight",
        "qwen3.output_norm.weight",
        lm_layer_name,
      );
      (enc.join().unwrap(), adp.join().unwrap(), lm)
    });
    Ok(Self { encoder: encoder?, adaptor: adaptor?, lm: lm?, scratch: Mutex::new(None) })
  }
}

pub enum OnCpu {
  Loaded(Box<CpuModel>),
  HeaderOnly,
}

impl OnCpu {
  pub fn load(g: &Gguf, cfg: &Config, lm_cfg: LmConfig, header_only: bool) -> Result<Self> {
    if header_only {
      cfg.check_layer_tensors(g)?;
      return Ok(Self::HeaderOnly);
    }
    Ok(Self::Loaded(Box::new(CpuModel::load(g, cfg, lm_cfg)?)))
  }

  pub fn run(
    &self,
    cfg: &Config,
    mel_all: &[f32],
    chunk_toks: &[usize],
    plan: &Plan,
    budget: usize,
  ) -> Result<Vec<u32>> {
    let Self::Loaded(m) = self else {
      bail!("MOSS model was opened without tensor data");
    };
    let (mels, d, h) = (cfg.audio.mel_bins, cfg.audio.d_model, cfg.text.hidden);
    let (mel_frames, merge) = (cfg.frontend.nb_max_frames, cfg.adaptor.merge_size);
    let total_audio: usize = chunk_toks.iter().sum();

    let mut adaptor_in = Vec::with_capacity(total_audio * merge * d);
    for (ci, &toks) in chunk_toks.iter().enumerate() {
      let mel = &mel_all[ci * mel_frames * mels..][..mel_frames * mels];
      let enc = m.encoder.run(mel);
      let enc_frames = toks * merge;
      adaptor_in.extend_from_slice(&enc[..enc_frames * d]);
    }
    let audio_emb = m.adaptor.run(&adaptor_in, total_audio, h);

    let prefill = plan.prompt_len - 1;
    let mut x = vec![0.0; prefill * h];
    for &(src, row, len) in &plan.audio_copies {
      x[row * h..(row + len) * h].copy_from_slice(&audio_emb[src * h..(src + len) * h]);
    }
    for &(ids_off, row, len) in &plan.text_spans {
      m.lm
        .embed_slice_into(&plan.text_ids[ids_off..ids_off + len], &mut x[row * h..(row + len) * h]);
    }

    let mut out = Vec::new();
    if budget == 0 {
      return Ok(out);
    }
    let init_cols = (plan.prompt_len + 256).next_multiple_of(256);
    let mut guard = m.scratch.lock().unwrap_or_else(PoisonError::into_inner);
    let scratch = guard.get_or_insert_with(|| CpuScratch {
      cache: m.lm.cache(init_cols),
      rope: Vec::new(),
      step: m.lm.scratch(),
    });
    scratch.cache.ensure(init_cols);
    let hd = cfg.text.head_dim;
    rope_table_extend(&mut scratch.rope, cfg.text.rope_theta, hd, scratch.cache.cols());
    m.lm.rows(&mut scratch.cache, x, 0, &scratch.rope, false);

    let eos = cfg.eos_token_id;
    let start_pos = plan.prompt_len - 1;
    let mut token = *plan.text_ids.last().unwrap();
    for i in 0..budget {
      let pos = start_pos + i;
      if pos + 1 > scratch.cache.cols() {
        scratch.cache.ensure(pos + 1);
      }
      if pos + 1 > scratch.rope.len() / hd {
        rope_table_extend(&mut scratch.rope, cfg.text.rope_theta, hd, scratch.cache.cols());
      }
      let next = m.lm.step_argmax(&mut scratch.cache, &mut scratch.step, token, pos, &scratch.rope);
      if next == eos {
        return Ok(out);
      }
      out.push(next);
      if let Some(block) = repeating(&out, STOP) {
        out.truncate(trim(&out, block));
        return Ok(out);
      }
      if out.len() >= budget {
        if let Some(block) = repeating(&out, TRIM) {
          out.truncate(trim(&out, block));
        }
        return Ok(out);
      }
      token = next;
    }
    Ok(out)
  }
}
