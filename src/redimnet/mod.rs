// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Pure-Rust ReDimNet2+ speaker-embedding encoder (`redimnet2-plus-F32.gguf`, 192-d L2-normalized
//! voiceprints) and episode-level cosine agglomerative clustering.

use std::collections::HashMap;
use std::path::Path;

use crate::error::{Result, bail};
use crate::gguf::{Gguf, Type};
use crate::gpu::Epilogue;
use crate::speakers::apply_speaker_map_slice;
use crate::{AcousticEvent, Transcript, Utterance, cpu};

const N_MELS: usize = 72;
const WIN_LEN: usize = 400;
const HOP_LEN: usize = 160;
const N_FREQ: usize = 256;
const N_HEAD: usize = 4;
const LN_EPS: f32 = 1e-6;
const POOL_EPS: f32 = 1e-7;
const LOG_EPS: f32 = 1e-8;
const HEAD_OUT: usize = 224;
const EMB_DIM: usize = 192;
const CX_KERNELS: [usize; 4] = [7, 19, 31, 59];
const TIME_STRIDE: usize = 4;
/// Minimum clean non-overlapping speech needed to embed one speaker cluster (0.4 s at 16 kHz).
const MIN_EMBED_SAMPLES: usize = 6_400;
/// Maximum concatenated representative audio embedded per speaker cluster (6 s at 16 kHz).
const MAX_EMBED_SAMPLES: usize = 96_000;
/// Maximum longest non-overlapping spans concatenated per speaker cluster.
const MAX_EMBED_SPANS: usize = 3;
/// Default average-linkage cosine threshold for merging ReDimNet2+ speaker embeddings.
const DEFAULT_CLUSTER_COS: f64 = 0.40;

/// A loaded `ReDimNet2+` speaker-embedding model (`redimnet2-plus-F32.gguf`), run on the CPU to
/// extract 192-dimensional L2-normalized voiceprints and collapse matching speaker IDs across
/// scenes.
///
/// # Examples
///
/// ```no_run
/// let embedder = wavo::SpeakerEmbedder::load("redimnet2-plus-F32.gguf")?;
/// # let pcm = vec![0.0f32; 16_000 * 4];
/// # let mut transcript = wavo::Transcript::default();
/// let (before, after) = embedder.relink(&pcm, &mut transcript)?;
/// println!("speakers: {before} -> {after}");
/// # Ok::<(), wavo::Error>(())
/// ```
pub struct SpeakerEmbedder {
  preemph: f32,
  base_c: usize,
  base_f: usize,
  cf: usize,
  mel_dft: Vec<f32>,
  mel_bank: Vec<f32>,
  stem: Stem,
  stages: Vec<Stage>,
  fin_agg: Vec<f32>,
  head: Linear,
  pool_l1: Linear,
  pool_l2: Linear,
  emb_bn_scale: Vec<f32>,
  emb_bn_shift: Vec<f32>,
  emb: Linear,
  final_f: usize,
  pool_dim: usize,
}

struct Linear {
  in_dim: usize,
  out_dim: usize,
  /// Prepacked `cpu::gemm::panels` (`[ceil(out_dim/16)][in_dim][16]`).
  w: Vec<f32>,
  b: Vec<f32>, // [out_dim]
}

struct LayerNorm {
  w: Vec<f32>,
  b: Vec<f32>,
}

struct Stem {
  w: Vec<f32>, // [9][base_c][1]
  b: Vec<f32>,
  ln: LayerNorm,
}

struct ResBlock {
  hc: usize,
  dw1: Vec<f32>, // [9][hc]
  pw1: Linear,
  bn1_scale: Vec<f32>,
  bn1_shift: Vec<f32>,
  dw2: Vec<f32>, // [9][hc]
  pw2: Linear,   // bn2 folded in at load
}

struct ConvNeXt1d {
  k: usize,
  dw: Vec<f32>, // [k][tc_h]
  dwb: Vec<f32>,
  scale: Vec<f32>,
  shift: Vec<f32>,
  pw: Linear,
}

struct AttnBlock {
  q: Linear,
  k: Linear,
  v: Linear,
  o: Linear,
  ln1: LayerNorm,
  ff1: Linear,
  ff2: Linear,
  ln2: LayerNorm,
}

struct TimeContext {
  red: Linear,
  ln: LayerNorm,
  cx: [ConvNeXt1d; 4],
  att: AttnBlock,
  exp: Linear,
}

struct Stage {
  agg: Vec<f32>, // [si+1][cf]
  in_c: usize,
  in_f: usize,
  out_f: usize,
  hc: usize,
  kf: usize,
  kt: usize,
  down_w: Vec<f32>, // prepacked `cpu::gemm::panels` for [hc][kf * kt * in_c]
  down_b: Vec<f32>,
  blocks: Vec<ResBlock>,
  proj: Option<Linear>, // affine folded in at load
  tc: TimeContext,
}

fn fold_raw_affine(w: &mut [f32], b: &mut [f32], in_dim: usize, scale: &[f32], shift: &[f32]) {
  for o in 0..b.len() {
    let s = scale[o];
    for v in &mut w[o * in_dim..(o + 1) * in_dim] {
      *v *= s;
    }
    b[o] = b[o] * s + shift[o];
  }
}

fn pack_down_w(raw: &[f32], in_c: usize, out_c: usize, taps: usize) -> Vec<f32> {
  let k = taps * in_c;
  let mut dense = vec![0.0f32; out_c * k];
  for tap in 0..taps {
    let src_tap = &raw[tap * out_c * in_c..(tap + 1) * out_c * in_c];
    for o in 0..out_c {
      dense[o * k + tap * in_c..][..in_c].copy_from_slice(&src_tap[o * in_c..(o + 1) * in_c]);
    }
  }
  cpu::gemm::panels(&dense, k, out_c, k, k, false)
}

fn read_f32(g: &Gguf, name: &str, expect_dims: &[usize]) -> Result<Vec<f32>> {
  let t = g.tensor(name, expect_dims)?;
  if t.ty != Type::F32 {
    bail!("redimnet: {name} is {:?}, expected F32", t.ty);
  }
  t.to_f32()
}

fn read_linear_affine(
  g: &Gguf,
  prefix: &str,
  in_dim: usize,
  out_dim: usize,
  affine: Option<(&[f32], &[f32])>,
) -> Result<Linear> {
  let mut raw = read_f32(g, &format!("{prefix}.w"), &[in_dim, out_dim])?;
  let mut b = read_f32(g, &format!("{prefix}.b"), &[out_dim])?;
  if let Some((scale, shift)) = affine {
    fold_raw_affine(&mut raw, &mut b, in_dim, scale, shift);
  }
  let w = cpu::gemm::panels(&raw, in_dim, out_dim, in_dim, in_dim, false);
  Ok(Linear { in_dim, out_dim, w, b })
}

fn read_linear(g: &Gguf, prefix: &str, in_dim: usize, out_dim: usize) -> Result<Linear> {
  read_linear_affine(g, prefix, in_dim, out_dim, None)
}

fn read_ln(g: &Gguf, prefix: &str, dim: usize) -> Result<LayerNorm> {
  let w = read_f32(g, &format!("{prefix}.w"), &[dim])?;
  let b = read_f32(g, &format!("{prefix}.b"), &[dim])?;
  Ok(LayerNorm { w, b })
}

fn read_i32_array(g: &Gguf, key: &str, len: usize) -> Result<Vec<usize>> {
  let vals: Vec<i32> = g.array(key)?;
  if vals.len() != len {
    bail!("redimnet: {key} has {} items, expected {len}", vals.len());
  }
  let mut out = Vec::with_capacity(len);
  for v in vals {
    if v <= 0 {
      bail!("redimnet: {key} has non-positive entry {v}");
    }
    out.push(v as usize);
  }
  Ok(out)
}

impl SpeakerEmbedder {
  /// Loads and validates a `ReDimNet2+` F32 GGUF model from `path`.
  ///
  /// # Errors
  ///
  /// Returns [`Error::Io`](crate::Error::Io) if the file cannot be read, or
  /// [`Error::Model`](crate::Error::Model) if it is not a valid `redimnet` F32 GGUF.
  pub fn load(path: impl AsRef<Path>) -> Result<Self> {
    let g = Gguf::open(path.as_ref())?;
    let arch: &str = g.get("general.architecture")?;
    if arch != "redimnet" {
      bail!("expected redimnet architecture, got {arch:?}");
    }
    let preemph: f32 = g.get("redimnet.preemph")?;
    let base_c = g.get::<i32>("redimnet.C")?;
    let base_f = g.get::<i32>("redimnet.F")?;
    if base_c <= 0 || base_f != N_MELS as i32 {
      bail!("redimnet: unsupported C={base_c}, F={base_f}");
    }
    let base_c = base_c as usize;
    let base_f = base_f as usize;
    let cf = base_c * base_f;
    let kf_list = read_i32_array(&g, "redimnet.kf", 6)?;
    let kt_list = read_i32_array(&g, "redimnet.kt", 6)?;
    let blocks_list = read_i32_array(&g, "redimnet.blocks", 6)?;

    let mel_dft = read_f32(&g, "mel.dft", &[WIN_LEN, N_FREQ * 2])?;
    let mel_bank = read_f32(&g, "mel.bank", &[N_FREQ, N_MELS])?;

    let stem = Stem {
      w: read_f32(&g, "stem.w", &[1, base_c, 9])?,
      b: read_f32(&g, "stem.b", &[base_c])?,
      ln: read_ln(&g, "stem.ln", base_c)?,
    };

    let mut cur_c = base_c;
    let mut cur_f = base_f;
    let mut stages = Vec::with_capacity(6);
    for si in 0..6 {
      let sp = format!("s{si}");
      let kf = kf_list[si];
      let kt = kt_list[si];
      if !cur_f.is_multiple_of(kf) {
        bail!("redimnet: s{si} f={cur_f} not divisible by kf={kf}");
      }
      let out_c = cur_c * kf;
      let out_f = cur_f / kf;
      if out_c * out_f != cf {
        bail!("redimnet: s{si} cf mismatch");
      }
      let down_dims = g.dims(&format!("{sp}.down.w"))?;
      if down_dims.len() != 3 {
        bail!("redimnet: {sp}.down.w must be 3D");
      }
      let hc = down_dims[1];
      if hc == 0 {
        bail!("redimnet: {sp} hc is 0");
      }
      let agg = read_f32(&g, &format!("{sp}.agg"), &[cf, si + 1])?;
      let down_raw = read_f32(&g, &format!("{sp}.down.w"), &[cur_c, hc, kf * kt])?;
      let down_w = pack_down_w(&down_raw, cur_c, hc, kf * kt);
      let down_b = read_f32(&g, &format!("{sp}.down.b"), &[hc])?;

      let mut blocks = Vec::with_capacity(blocks_list[si]);
      for bi in 0..blocks_list[si] {
        let bp = format!("{sp}.b{bi}");
        let bn2_scale = read_f32(&g, &format!("{bp}.bn2.scale"), &[hc])?;
        let bn2_shift = read_f32(&g, &format!("{bp}.bn2.shift"), &[hc])?;
        blocks.push(ResBlock {
          hc,
          dw1: read_f32(&g, &format!("{bp}.dw1"), &[hc, 9])?,
          pw1: read_linear(&g, &format!("{bp}.pw1"), hc, hc)?,
          bn1_scale: read_f32(&g, &format!("{bp}.bn1.scale"), &[hc])?,
          bn1_shift: read_f32(&g, &format!("{bp}.bn1.shift"), &[hc])?,
          dw2: read_f32(&g, &format!("{bp}.dw2"), &[hc, 9])?,
          pw2: read_linear_affine(
            &g,
            &format!("{bp}.pw2"),
            hc,
            hc,
            Some((&bn2_scale, &bn2_shift)),
          )?,
        });
      }

      let proj = if g.dims(&format!("{sp}.proj.w")).is_ok() {
        let sc = read_f32(&g, &format!("{sp}.proj.scale"), &[out_c])?;
        let sh = read_f32(&g, &format!("{sp}.proj.shift"), &[out_c])?;
        Some(read_linear_affine(&g, &format!("{sp}.proj"), hc, out_c, Some((&sc, &sh)))?)
      } else if hc == out_c {
        None
      } else {
        bail!("redimnet: {sp} missing proj for hc={hc} -> out_c={out_c}");
      };

      let tc_red_dims = g.dims(&format!("{sp}.tc.red.w"))?;
      if tc_red_dims.len() != 2 {
        bail!("redimnet: {sp}.tc.red.w must be 2D");
      }
      let tc_h = tc_red_dims[1];
      if tc_h == 0 || !tc_h.is_multiple_of(N_HEAD) {
        bail!("redimnet: {sp} invalid tc_h={tc_h}");
      }
      let tcp = format!("{sp}.tc");
      let cx = [
        read_cx(&g, &format!("{tcp}.cx0"), tc_h, CX_KERNELS[0])?,
        read_cx(&g, &format!("{tcp}.cx1"), tc_h, CX_KERNELS[1])?,
        read_cx(&g, &format!("{tcp}.cx2"), tc_h, CX_KERNELS[2])?,
        read_cx(&g, &format!("{tcp}.cx3"), tc_h, CX_KERNELS[3])?,
      ];
      let ap = format!("{tcp}.att");
      let att = AttnBlock {
        q: read_linear(&g, &format!("{ap}.q"), tc_h, tc_h)?,
        k: read_linear(&g, &format!("{ap}.k"), tc_h, tc_h)?,
        v: read_linear(&g, &format!("{ap}.v"), tc_h, tc_h)?,
        o: read_linear(&g, &format!("{ap}.o"), tc_h, tc_h)?,
        ln1: read_ln(&g, &format!("{ap}.ln1"), tc_h)?,
        ff1: read_linear(&g, &format!("{ap}.ff1"), tc_h, tc_h)?,
        ff2: read_linear(&g, &format!("{ap}.ff2"), tc_h, tc_h)?,
        ln2: read_ln(&g, &format!("{ap}.ln2"), tc_h)?,
      };
      let tc = TimeContext {
        red: read_linear(&g, &format!("{tcp}.red"), cf, tc_h)?,
        ln: read_ln(&g, &format!("{tcp}.ln"), tc_h)?,
        cx,
        att,
        exp: read_linear(&g, &format!("{tcp}.exp"), tc_h, cf)?,
      };

      stages.push(Stage {
        agg,
        in_c: cur_c,
        in_f: cur_f,
        out_f,
        hc,
        kf,
        kt,
        down_w,
        down_b,
        blocks,
        proj,
        tc,
      });
      cur_c = out_c;
      cur_f = out_f;
    }

    let fin_agg = read_f32(&g, "fin.agg", &[cf, 7])?;
    let head = read_linear(&g, "head", cur_c, HEAD_OUT)?;
    let pool_dim = HEAD_OUT * cur_f;
    let pool_l1 = read_linear(&g, "pool.l1", pool_dim * 3, 128)?;
    let pool_l2 = read_linear(&g, "pool.l2", 128, pool_dim)?;
    let emb_bn_scale = read_f32(&g, "emb.bn.scale", &[pool_dim * 2])?;
    let emb_bn_shift = read_f32(&g, "emb.bn.shift", &[pool_dim * 2])?;
    let emb = read_linear(&g, "emb", pool_dim * 2, EMB_DIM)?;

    Ok(Self {
      preemph,
      base_c,
      base_f,
      cf,
      mel_dft,
      mel_bank,
      stem,
      stages,
      fin_agg,
      head,
      pool_l1,
      pool_l2,
      emb_bn_scale,
      emb_bn_shift,
      emb,
      final_f: cur_f,
      pool_dim,
    })
  }

  /// Extracts a 192-dimensional L2-normalized speaker embedding from 16 kHz mono PCM.
  ///
  /// # Errors
  ///
  /// Returns [`Error::Model`](crate::Error::Model) if `pcm` is empty.
  pub fn embed(&self, pcm: &[f32]) -> Result<Vec<f32>> {
    if pcm.is_empty() {
      bail!("cannot embed empty audio");
    }
    let (spec, t) = self.frontend(pcm);
    let mut x = conv2d_same_1_to_c(&spec, t, self.base_f, &self.stem.w, &self.stem.b, self.base_c);
    layernorm_last(&mut x, self.base_c, &self.stem.ln);
    // Backbone `to1d` / `to2d` permute to `[F][C]`, matching our `[T][F][C]` layout with no copy.
    let mut outs: Vec<Vec<f32>> = Vec::with_capacity(7);
    outs.push(x);

    for st in &self.stages {
      let mut agg = vec![0.0f32; t * self.cf];
      for (j, prev) in outs.iter().enumerate() {
        let w = &st.agg[j * self.cf..(j + 1) * self.cf];
        for fr in 0..t {
          let dst = &mut agg[fr * self.cf..(fr + 1) * self.cf];
          let src = &prev[fr * self.cf..(fr + 1) * self.cf];
          for d in 0..self.cf {
            dst[d] += w[d] * src[d];
          }
        }
      }
      let t_out = t / st.kt;
      let mut h = conv2d_down(
        &agg, t, st.in_f, st.in_c, st.out_f, t_out, st.hc, st.kf, st.kt, &st.down_w, &st.down_b,
      );
      let mut scratch = vec![0.0f32; h.len()];
      let mut mid = vec![0.0f32; h.len()];
      for blk in &st.blocks {
        run_resblock(&mut h, &mut scratch, &mut mid, t_out, st.out_f, blk);
      }
      let mut y1d = match &st.proj {
        Some(lin) => linear_seq(&h, lin),
        None => h,
      };
      run_tc(&mut y1d, t_out, &st.tc);
      // Nearest-neighbor upsample along time back to `t`.
      let up = if st.kt == 1 {
        y1d
      } else {
        let mut u = vec![0.0f32; t * self.cf];
        for fr in 0..t {
          let src = &y1d[(fr / st.kt) * self.cf..][..self.cf];
          u[fr * self.cf..(fr + 1) * self.cf].copy_from_slice(src);
        }
        u
      };
      outs.push(up);
    }

    // Final stage aggregation -> 2D head -> reshape `[C][F]` for ASTP pooling -> embedding.
    let mut fin = vec![0.0f32; t * self.cf];
    for (j, prev) in outs.iter().enumerate() {
      let w = &self.fin_agg[j * self.cf..(j + 1) * self.cf];
      for fr in 0..t {
        let dst = &mut fin[fr * self.cf..(fr + 1) * self.cf];
        let src = &prev[fr * self.cf..(fr + 1) * self.cf];
        for d in 0..self.cf {
          dst[d] += w[d] * src[d];
        }
      }
    }
    let head_out = linear_seq(&fin, &self.head); // [t][final_f][HEAD_OUT]
    let pooled_seq = to1d(&head_out, t, self.final_f, HEAD_OUT); // [t][HEAD_OUT * final_f]
    let mut stats = astp_pool(&pooled_seq, t, self.pool_dim, &self.pool_l1, &self.pool_l2);
    affine_last(&mut stats, self.pool_dim * 2, &self.emb_bn_scale, &self.emb_bn_shift);
    let mut emb = linear_one(&stats, &self.emb);
    l2_normalize(&mut emb);
    Ok(emb)
  }

  /// Relabels matching speaker IDs in `transcript` using representative non-overlapping audio
  /// spans from `pcm` (16 kHz mono) and compacts speaker IDs in order of first appearance.
  /// Returns `(before, after)` distinct speaker counts.
  ///
  /// # Errors
  ///
  /// Returns an error if embedding a representative speech span fails.
  pub fn relink(&self, pcm: &[f32], transcript: &mut Transcript) -> Result<(usize, usize)> {
    self.relink_slice(pcm, &mut transcript.utterances, &mut transcript.events)
  }

  /// Like [`Self::relink`], operating on standalone `utterances` and `events` slices (for example
  /// utterances built from an external [`Diarizer`](crate::Diarizer)).
  ///
  /// # Errors
  ///
  /// Returns an error if embedding a representative speech span fails.
  pub fn relink_slice(
    &self,
    pcm: &[f32],
    utterances: &mut [Utterance],
    events: &mut [AcousticEvent],
  ) -> Result<(usize, usize)> {
    relink_speakers(self, pcm, utterances, events, DEFAULT_CLUSTER_COS)
  }

  /// Computes `[t][72]` mean-normalized log-mel spectrogram using the GGUF's bundled `mel.dft`
  /// and `mel.bank`, truncated to a multiple of [`TIME_STRIDE`].
  fn frontend(&self, pcm: &[f32]) -> (Vec<f32>, usize) {
    let n = pcm.len();
    // Reflect-pad 1 sample on the left for pre-emphasis: y[0] = x[0] - preemph * x[1].
    let mut pe = Vec::with_capacity(n);
    let first_prev = if n > 1 { pcm[1] } else { pcm[0] };
    pe.push(pcm[0] - self.preemph * first_prev);
    for i in 1..n {
      pe.push(pcm[i] - self.preemph * pcm[i - 1]);
    }

    let t_raw = (n + HOP_LEN).saturating_sub(WIN_LEN) / HOP_LEN + 1;
    let t = (t_raw / TIME_STRIDE).max(1) * TIME_STRIDE;
    let pad = HOP_LEN / 2;

    let mut spec = vec![0.0f32; t * N_MELS];
    let mut frame = vec![0.0f32; WIN_LEN];
    let mut pow = vec![0.0f32; N_FREQ];
    for fr in 0..t {
      let start = (fr * HOP_LEN) as isize - pad as isize;
      for (i, dst) in frame.iter_mut().enumerate() {
        let idx = start + i as isize;
        *dst = if idx >= 0 && (idx as usize) < n { pe[idx as usize] } else { 0.0 };
      }
      for k in 0..N_FREQ {
        let re = cpu::dot(&self.mel_dft[k * WIN_LEN..(k + 1) * WIN_LEN], &frame);
        let im =
          cpu::dot(&self.mel_dft[(N_FREQ + k) * WIN_LEN..(N_FREQ + k + 1) * WIN_LEN], &frame);
        pow[k] = (re * re + im * im).clamp(LOG_EPS, 1.0 / LOG_EPS);
      }
      let row = &mut spec[fr * N_MELS..(fr + 1) * N_MELS];
      for m in 0..N_MELS {
        let e = cpu::dot(&self.mel_bank[m * N_FREQ..(m + 1) * N_FREQ], &pow)
          .clamp(LOG_EPS, 1.0 / LOG_EPS);
        row[m] = (e + LOG_EPS).ln();
      }
    }

    // Per-bin temporal mean normalization ('mn').
    let inv_t = 1.0 / t as f32;
    for m in 0..N_MELS {
      let mut sum = 0.0f64;
      for fr in 0..t {
        sum += spec[fr * N_MELS + m] as f64;
      }
      let mean = (sum * inv_t as f64) as f32;
      for fr in 0..t {
        spec[fr * N_MELS + m] -= mean;
      }
    }
    (spec, t)
  }
}

fn read_cx(g: &Gguf, prefix: &str, dim: usize, k: usize) -> Result<ConvNeXt1d> {
  Ok(ConvNeXt1d {
    k,
    dw: read_f32(g, &format!("{prefix}.dw"), &[dim, k])?,
    dwb: read_f32(g, &format!("{prefix}.dwb"), &[dim])?,
    scale: read_f32(g, &format!("{prefix}.scale"), &[dim])?,
    shift: read_f32(g, &format!("{prefix}.shift"), &[dim])?,
    pw: read_linear(g, &format!("{prefix}.pw"), dim, dim)?,
  })
}

/// `[T][F][C]` -> `[T][C * F]` (PyTorch `to1d`: channel outer, frequency inner).
fn to1d(x: &[f32], t: usize, f: usize, c: usize) -> Vec<f32> {
  let cf = c * f;
  let mut out = vec![0.0f32; t * cf];
  for fr in 0..t {
    let src = &x[fr * cf..(fr + 1) * cf];
    let dst = &mut out[fr * cf..(fr + 1) * cf];
    for fi in 0..f {
      let srow = &src[fi * c..(fi + 1) * c];
      for ci in 0..c {
        dst[ci * f + fi] = srow[ci];
      }
    }
  }
  out
}

/// `[T][C * F]` -> `[T][F][C]` (inverse of `to1d`, used in unit tests).
#[cfg(test)]
fn to2d(x: &[f32], t: usize, f: usize, c: usize) -> Vec<f32> {
  let cf = c * f;
  let mut out = vec![0.0f32; t * cf];
  for fr in 0..t {
    let src = &x[fr * cf..(fr + 1) * cf];
    let dst = &mut out[fr * cf..(fr + 1) * cf];
    for ci in 0..c {
      let srow = &src[ci * f..(ci + 1) * f];
      for fi in 0..f {
        dst[fi * c + ci] = srow[fi];
      }
    }
  }
  out
}

fn layernorm_last(x: &mut [f32], dim: usize, ln: &LayerNorm) {
  let inv = 1.0 / dim as f32;
  for row in x.chunks_exact_mut(dim) {
    let mean = row.iter().sum::<f32>() * inv;
    let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() * inv;
    let rstd = 1.0 / (var + LN_EPS).sqrt();
    for ((v, &w), &b) in row.iter_mut().zip(&ln.w).zip(&ln.b) {
      *v = (*v - mean) * rstd * w + b;
    }
  }
}

fn affine_last(x: &mut [f32], dim: usize, scale: &[f32], shift: &[f32]) {
  for row in x.chunks_exact_mut(dim) {
    for ((v, &s), &b) in row.iter_mut().zip(scale).zip(shift) {
      *v = *v * s + b;
    }
  }
}

fn linear_one(x: &[f32], lin: &Linear) -> Vec<f32> {
  let mut out = vec![0.0f32; lin.out_dim];
  cpu::gemm::product_bias(
    x,
    lin.in_dim,
    1,
    &lin.w,
    lin.out_dim,
    lin.in_dim,
    &lin.b,
    &mut out,
    lin.out_dim,
    Epilogue::Bias,
  );
  out
}

fn linear_chunk(n: usize) -> usize {
  let mr = cpu::gemm::MR;
  (n / (cpu::threads() * 2)).next_multiple_of(mr).clamp(mr * 2, mr * 16)
}

fn linear_seq_into(x: &[f32], lin: &Linear, out: &mut [f32]) {
  let n = x.len() / lin.in_dim;
  let chunk = linear_chunk(n);
  cpu::par_each(
    x.chunks(chunk * lin.in_dim).zip(out.chunks_mut(chunk * lin.out_dim)),
    || (),
    |_, (xc, oc)| {
      let rows = xc.len() / lin.in_dim;
      cpu::gemm::product_bias(
        xc,
        lin.in_dim,
        rows,
        &lin.w,
        lin.out_dim,
        lin.in_dim,
        &lin.b,
        oc,
        lin.out_dim,
        Epilogue::Bias,
      );
    },
  );
}

fn linear_seq(x: &[f32], lin: &Linear) -> Vec<f32> {
  let n = x.len() / lin.in_dim;
  let mut out = vec![0.0f32; n * lin.out_dim];
  linear_seq_into(x, lin, &mut out);
  out
}

fn conv2d_same_1_to_c(
  spec: &[f32],
  t: usize,
  f: usize,
  w: &[f32],
  b: &[f32],
  out_c: usize,
) -> Vec<f32> {
  let fc = f * out_c;
  let mut out = vec![0.0f32; t * fc];
  let band = (t / (cpu::threads() * 2)).clamp(4, 32);
  cpu::par_each(
    out.chunks_mut(band * fc).enumerate(),
    || (),
    |_, (bi, dst_band)| {
      let fr0 = bi * band;
      let rows = dst_band.len() / fc;
      for r in 0..rows {
        let fr = fr0 + r;
        let dst_row = &mut dst_band[r * fc..(r + 1) * fc];
        for dst in dst_row.chunks_exact_mut(out_c) {
          dst.copy_from_slice(b);
        }
        for kt in 0..3usize {
          let st = fr as isize + kt as isize - 1;
          if st < 0 || st >= t as isize {
            continue;
          }
          let spec_row = &spec[st as usize * f..][..f];
          for kf in 0..3usize {
            let (f_start, s_start, len) = match kf {
              0 => (1, 0, f.saturating_sub(1)),
              1 => (0, 0, f),
              _ => (0, 1, f.saturating_sub(1)),
            };
            let wk = &w[(kf * 3 + kt) * out_c..][..out_c];
            for i in 0..len {
              let v = spec_row[s_start + i];
              let dst = &mut dst_row[(f_start + i) * out_c..][..out_c];
              for (d, &wv) in dst.iter_mut().zip(wk) {
                *d += v * wv;
              }
            }
          }
        }
      }
    },
  );
  out
}

#[allow(clippy::too_many_arguments)]
fn conv2d_down(
  x: &[f32],
  _t_in: usize,
  f_in: usize,
  in_c: usize,
  f_out: usize,
  t_out: usize,
  out_c: usize,
  kf: usize,
  kt: usize,
  w_packed: &[f32],
  b: &[f32],
) -> Vec<f32> {
  let n_out = t_out * f_out;
  let k_total = kf * kt * in_c;
  let mut out = vec![0.0f32; n_out * out_c];
  let chunk = linear_chunk(n_out);
  cpu::par_each(out.chunks_mut(chunk * out_c).enumerate(), Vec::<f32>::new, |patch, (ci, dst)| {
    let idx0 = ci * chunk;
    let count = dst.len() / out_c;
    patch.resize(count * k_total, 0.0);
    for i in 0..count {
      let idx = idx0 + i;
      let ot = idx / f_out;
      let of = idx % f_out;
      let prow = &mut patch[i * k_total..(i + 1) * k_total];
      for df in 0..kf {
        let sf = of * kf + df;
        for dt in 0..kt {
          let st = ot * kt + dt;
          let src = &x[(st * f_in + sf) * in_c..][..in_c];
          let tap = df * kt + dt;
          prow[tap * in_c..(tap + 1) * in_c].copy_from_slice(src);
        }
      }
    }
    cpu::gemm::product_bias(
      patch,
      k_total,
      count,
      w_packed,
      out_c,
      k_total,
      b,
      dst,
      out_c,
      Epilogue::Bias,
    );
  });
  out
}

fn dwconv2d_3x3(x: &[f32], out: &mut [f32], t: usize, f: usize, c: usize, w: &[f32]) {
  let fc = f * c;
  let band = (t / (cpu::threads() * 2)).clamp(2, 16);
  cpu::par_each(
    out.chunks_mut(band * fc).enumerate(),
    || (),
    |_, (bi, dst_band)| {
      let fr0 = bi * band;
      let rows = dst_band.len() / fc;
      for r in 0..rows {
        let fr = fr0 + r;
        let dst_row = &mut dst_band[r * fc..(r + 1) * fc];
        dst_row.fill(0.0);
        for dt in 0..3usize {
          let st = fr as isize + dt as isize - 1;
          if st < 0 || st >= t as isize {
            continue;
          }
          let src_t = &x[st as usize * fc..][..fc];
          for df in 0..3usize {
            let wk = &w[(df * 3 + dt) * c..][..c];
            let (f_start, s_start, len) = match df {
              0 => (1, 0, f.saturating_sub(1)),
              1 => (0, 0, f),
              _ => (0, 1, f.saturating_sub(1)),
            };
            for i in 0..len {
              let dst = &mut dst_row[(f_start + i) * c..][..c];
              let src = &src_t[(s_start + i) * c..][..c];
              for ((d, &sv), &wv) in dst.iter_mut().zip(src).zip(wk) {
                *d += sv * wv;
              }
            }
          }
        }
      }
    },
  );
}

fn run_resblock(
  h: &mut [f32],
  scratch: &mut [f32],
  mid: &mut [f32],
  t: usize,
  f: usize,
  blk: &ResBlock,
) {
  let c = blk.hc;
  let n = t * f;
  let chunk = linear_chunk(n);
  dwconv2d_3x3(h, scratch, t, f, c, &blk.dw1);
  cpu::par_each(
    scratch.chunks(chunk * c).zip(mid.chunks_mut(chunk * c)),
    || (),
    |_, (xc, oc)| {
      let rows = xc.len() / c;
      cpu::gemm::product_bias(xc, c, rows, &blk.pw1.w, c, c, &blk.pw1.b, oc, c, Epilogue::Relu);
      for row in oc.chunks_exact_mut(c) {
        for ((v, &sc), &sh) in row.iter_mut().zip(&blk.bn1_scale).zip(&blk.bn1_shift) {
          *v = *v * sc + sh;
        }
      }
    },
  );
  dwconv2d_3x3(mid, scratch, t, f, c, &blk.dw2);
  cpu::par_each(
    scratch.chunks(chunk * c).zip(h.chunks_mut(chunk * c)),
    Vec::<f32>::new,
    |tmp, (xc, hc)| {
      let rows = xc.len() / c;
      tmp.resize(rows * c, 0.0);
      cpu::gemm::product_bias(xc, c, rows, &blk.pw2.w, c, c, &blk.pw2.b, tmp, c, Epilogue::Bias);
      for (dst, &v) in hc.iter_mut().zip(tmp.iter()) {
        *dst = (*dst + v).max(0.0);
      }
    },
  );
}

fn gelu_exact(x: f32) -> f32 {
  // Exact erf approximation (max abs error < 1.5e-7) to avoid libm erf dependency portability
  // issues.
  let z = x * std::f32::consts::FRAC_1_SQRT_2;
  let s = z.signum();
  let az = z.abs();
  let t = 1.0 / (1.0 + 0.3275911 * az);
  let poly =
    ((((1.061_405_4 * t - 1.453_152) * t + 1.421_413_8) * t - 0.284_496_72) * t + 0.254_829_6) * t;
  let erf = s * (1.0 - poly * (-az * az).exp());
  0.5 * x * (1.0 + erf)
}

fn gelu_new(x: f32) -> f32 {
  let c = (2.0f32 / std::f32::consts::PI).sqrt();
  0.5 * x * (1.0 + (c * (x + 0.044_715 * x * x * x)).tanh())
}

fn run_tc(x: &mut [f32], t: usize, tc: &TimeContext) {
  let dim = tc.red.out_dim;
  let mut h = linear_seq(x, &tc.red);
  layernorm_last(&mut h, dim, &tc.ln);

  let mut dw = vec![0.0f32; t * dim];
  let mut pw = vec![0.0f32; t * dim];
  for cx in &tc.cx {
    let half = cx.k / 2;
    for fr in 0..t {
      let dst = &mut dw[fr * dim..(fr + 1) * dim];
      dst.copy_from_slice(&cx.dwb);
      for ki in 0..cx.k {
        let st = fr as isize + ki as isize - half as isize;
        if st < 0 || st >= t as isize {
          continue;
        }
        let src = &h[st as usize * dim..][..dim];
        let wk = &cx.dw[ki * dim..][..dim];
        for ((d, &sv), &wv) in dst.iter_mut().zip(src).zip(wk) {
          *d += sv * wv;
        }
      }
      for ((d, &sc), &sh) in dst.iter_mut().zip(&cx.scale).zip(&cx.shift) {
        *d = gelu_exact(*d * sc + sh);
      }
    }
    linear_seq_into(&dw, &cx.pw, &mut pw);
    for (hv, &pv) in h.iter_mut().zip(&pw) {
      *hv += pv;
    }
  }

  // Post-LN TransformerEncoderLayer (4 heads, non-causal).
  let att = &tc.att;
  let q = linear_seq(&h, &att.q);
  let k = linear_seq(&h, &att.k);
  let v = linear_seq(&h, &att.v);
  let hd = dim / N_HEAD;
  let scale = (hd as f32).powf(-0.5);
  let mut ctx = vec![0.0f32; t * dim];
  let mut scores = vec![0.0f32; t];
  for qt in 0..t {
    for hi in 0..N_HEAD {
      let off = hi * hd;
      let qh = &q[qt * dim + off..][..hd];
      let mut mx = f32::NEG_INFINITY;
      for (kt, sc) in scores.iter_mut().enumerate() {
        let kh = &k[kt * dim + off..][..hd];
        let s = cpu::dot(qh, kh) * scale;
        *sc = s;
        if s > mx {
          mx = s;
        }
      }
      let mut sum = 0.0f32;
      for sc in &mut scores {
        *sc = (*sc - mx).exp();
        sum += *sc;
      }
      let inv = 1.0 / sum;
      let dst = &mut ctx[qt * dim + off..][..hd];
      dst.fill(0.0);
      for (kt, &sc) in scores.iter().enumerate() {
        let p = sc * inv;
        let vh = &v[kt * dim + off..][..hd];
        for (d, &vv) in dst.iter_mut().zip(vh) {
          *d += p * vv;
        }
      }
    }
  }
  linear_seq_into(&ctx, &att.o, &mut pw);
  for (hv, &av) in h.iter_mut().zip(&pw) {
    *hv += av;
  }
  layernorm_last(&mut h, dim, &att.ln1);

  linear_seq_into(&h, &att.ff1, &mut dw);
  for fv in &mut dw {
    *fv = gelu_new(*fv);
  }
  linear_seq_into(&dw, &att.ff2, &mut pw);
  for (hv, &fv) in h.iter_mut().zip(&pw) {
    *hv += fv;
  }
  layernorm_last(&mut h, dim, &att.ln2);

  let mut exp = vec![0.0f32; x.len()];
  linear_seq_into(&h, &tc.exp, &mut exp);
  for (xv, &ev) in x.iter_mut().zip(&exp) {
    *xv += ev;
  }
}

fn astp_pool(x: &[f32], t: usize, dim: usize, l1: &Linear, l2: &Linear) -> Vec<f32> {
  let inv_t = 1.0 / t as f32;
  let mut ctx_mean = vec![0.0f32; dim];
  let mut ctx_std = vec![0.0f32; dim];
  for d in 0..dim {
    let mut sum = 0.0f64;
    for fr in 0..t {
      sum += x[fr * dim + d] as f64;
    }
    let m = sum * inv_t as f64;
    ctx_mean[d] = m as f32;
    let var = if t > 1 {
      let mut vs = 0.0f64;
      for fr in 0..t {
        let diff = x[fr * dim + d] as f64 - m;
        vs += diff * diff;
      }
      vs / (t - 1) as f64
    } else {
      0.0
    };
    ctx_std[d] = (var as f32 + POOL_EPS).sqrt();
  }

  let chunk = linear_chunk(t);
  let in_dim = dim * 3;
  let mut logits = vec![0.0f32; t * dim];
  cpu::par_each(
    x.chunks(chunk * dim).zip(logits.chunks_mut(chunk * dim)),
    || (Vec::<f32>::new(), Vec::<f32>::new()),
    |(x_chunk, h_chunk), (src, dst)| {
      let n = src.len() / dim;
      x_chunk.resize(n * in_dim, 0.0);
      for (fr, row) in x_chunk.chunks_exact_mut(in_dim).enumerate() {
        row[..dim].copy_from_slice(&src[fr * dim..(fr + 1) * dim]);
        row[dim..2 * dim].copy_from_slice(&ctx_mean);
        row[2 * dim..].copy_from_slice(&ctx_std);
      }
      h_chunk.resize(n * l1.out_dim, 0.0);
      cpu::gemm::product_bias(
        x_chunk,
        l1.in_dim,
        n,
        &l1.w,
        l1.out_dim,
        l1.in_dim,
        &l1.b,
        h_chunk,
        l1.out_dim,
        Epilogue::Bias,
      );
      for hv in h_chunk.iter_mut() {
        *hv = hv.tanh();
      }
      cpu::gemm::product_bias(
        h_chunk,
        l2.in_dim,
        n,
        &l2.w,
        l2.out_dim,
        l2.in_dim,
        &l2.b,
        dst,
        l2.out_dim,
        Epilogue::Bias,
      );
    },
  );

  let mut stats = vec![0.0f32; dim * 2];
  for d in 0..dim {
    let mut mx = f32::NEG_INFINITY;
    for fr in 0..t {
      mx = mx.max(logits[fr * dim + d]);
    }
    let mut sum = 0.0f64;
    for fr in 0..t {
      sum += (logits[fr * dim + d] - mx).exp() as f64;
    }
    let inv = 1.0 / sum;
    let mut mean = 0.0f64;
    let mut sq = 0.0f64;
    for fr in 0..t {
      let a = (logits[fr * dim + d] - mx).exp() as f64 * inv;
      let v = x[fr * dim + d] as f64;
      mean += a * v;
      sq += a * v * v;
    }
    let var = (sq - mean * mean).max(POOL_EPS as f64);
    stats[d] = mean as f32;
    stats[dim + d] = var.sqrt() as f32;
  }
  stats
}

fn l2_normalize(v: &mut [f32]) {
  let norm = v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
  if norm > 1e-12 {
    let inv = (1.0 / norm) as f32;
    for x in v {
      *x *= inv;
    }
  }
}

/// Cosine similarity between two L2-normalized embeddings.
#[allow(dead_code)]
pub(crate) fn cosine(a: &[f32], b: &[f32]) -> f64 {
  let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
  for (&x, &y) in a.iter().zip(b) {
    let (x, y) = (x as f64, y as f64);
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  if na <= 1e-12 || nb <= 1e-12 { 0.0 } else { dot / (na.sqrt() * nb.sqrt()) }
}

/// Episode-level average-linkage agglomerative clustering over per-speaker embeddings.
/// Returns a map `old_id -> canonical_id` (0-based), merging two clusters only when their mean
/// pairwise cosine similarity is at least `min_cos`.
#[allow(dead_code)]
pub(crate) fn cluster_embeddings(embeddings: &[Option<Vec<f32>>], min_cos: f64) -> Vec<u32> {
  let n = embeddings.len();
  if n <= 1 {
    return (0..n as u32).collect();
  }
  let mut groups: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
  let mut active: Vec<bool> = embeddings.iter().map(Option::is_some).collect();
  loop {
    let mut best: Option<(f64, usize, usize)> = None;
    for i in 0..n {
      if !active[i] || groups[i].is_empty() {
        continue;
      }
      for j in (i + 1)..n {
        if !active[j] || groups[j].is_empty() {
          continue;
        }
        let mut sum = 0.0f64;
        let mut count = 0usize;
        for &a in &groups[i] {
          let ea = embeddings[a].as_deref().unwrap();
          for &b in &groups[j] {
            let eb = embeddings[b].as_deref().unwrap();
            sum += cosine(ea, eb);
            count += 1;
          }
        }
        let avg = sum / count as f64;
        if avg >= min_cos && best.is_none_or(|(b, _, _)| avg > b) {
          best = Some((avg, i, j));
        }
      }
    }
    let Some((_, a, b)) = best else { break };
    let moved = std::mem::take(&mut groups[b]);
    groups[a].extend(moved);
    active[b] = false;
  }
  let mut out = (0..n as u32).collect::<Vec<_>>();
  for (canon, members) in groups.into_iter().enumerate() {
    for m in members {
      out[m] = canon as u32;
    }
  }
  out
}

/// Extracts representative clean non-overlapping audio for each speaker ID in `utterances`,
/// embeds each speaker with `embedder`, merges matching voices by average-linkage cosine
/// clustering at `min_cos`, and compacts speaker IDs in order of first appearance. Returns
/// `(before, after)` distinct speaker counts.
fn relink_speakers(
  embedder: &SpeakerEmbedder,
  pcm: &[f32],
  utterances: &mut [Utterance],
  events: &mut [AcousticEvent],
  min_cos: f64,
) -> Result<(usize, usize)> {
  let max_id = utterances
    .iter()
    .filter_map(|u| u.speaker)
    .chain(events.iter().filter_map(|e| e.speaker))
    .max();
  let Some(max_id) = max_id else {
    return Ok((0, 0));
  };
  let n = max_id as usize + 1;
  let mut spans: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n];
  for (i, u) in utterances.iter().enumerate() {
    let Some(s) = u.speaker else { continue };
    if u.end_ms <= u.start_ms {
      continue;
    }
    let overlaps_other = utterances.iter().enumerate().any(|(j, other)| {
      j != i && other.speaker != u.speaker && other.start_ms < u.end_ms && u.start_ms < other.end_ms
    });
    if !overlaps_other {
      spans[s as usize].push((u.start_ms, u.end_ms));
    }
  }

  let before =
    utterances.iter().filter_map(|u| u.speaker).collect::<std::collections::HashSet<_>>().len();
  if before <= 1 {
    return Ok((before, before));
  }

  let mut embs: Vec<Option<Vec<f32>>> = Vec::with_capacity(n);
  let mut clip = Vec::new();
  for sp in &mut spans {
    sp.sort_by_key(|&(a, b)| std::cmp::Reverse(b.saturating_sub(a)));
    clip.clear();
    for &(a_ms, b_ms) in sp.iter().take(MAX_EMBED_SPANS) {
      let a = (a_ms as usize).saturating_mul(16).min(pcm.len());
      let b = (b_ms as usize).saturating_mul(16).min(pcm.len());
      if b <= a {
        continue;
      }
      let take = (b - a).min(MAX_EMBED_SAMPLES.saturating_sub(clip.len()));
      if take == 0 {
        break;
      }
      clip.extend_from_slice(&pcm[a..a + take]);
      if clip.len() >= MAX_EMBED_SAMPLES {
        break;
      }
    }
    if clip.len() >= MIN_EMBED_SAMPLES {
      embs.push(Some(embedder.embed(&clip)?));
    } else {
      embs.push(None);
    }
  }

  let remap = cluster_embeddings(&embs, min_cos);
  apply_speaker_map_slice(utterances, events, &remap);
  let mut seen: HashMap<u32, ()> = HashMap::new();
  for u in utterances.iter() {
    if let Some(s) = u.speaker {
      seen.insert(s, ());
    }
  }
  Ok((before, seen.len()))
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn gelu_exact_matches_known_values() {
    assert!((gelu_exact(0.0) - 0.0).abs() < 1e-6);
    assert!((gelu_exact(1.0) - 0.841_344_7).abs() < 1e-5);
    assert!((gelu_exact(-1.0) - (-0.158_655_3)).abs() < 1e-5);
    assert!((gelu_exact(3.0) - 2.995_95).abs() < 1e-4);
  }

  #[test]
  fn to1d_and_to2d_round_trip() {
    let orig: Vec<f32> = (0..2 * 3 * 4).map(|i| i as f32).collect();
    let flat = to1d(&orig, 2, 3, 4);
    assert_eq!(to2d(&flat, 2, 3, 4), orig);
  }

  #[test]
  fn cluster_embeddings_merges_only_matching_voices() {
    let a1 = Some(vec![1.0, 0.0, 0.0]);
    let b1 = Some(vec![0.0, 1.0, 0.0]);
    let a2 = Some(vec![0.96, 0.28, 0.0]); // cos = 0.96 with a1
    let missing = None;
    let map = cluster_embeddings(&[a1, b1, a2, missing], 0.65);
    assert_eq!(map, vec![0, 1, 0, 3]);
  }

  #[test]
  #[ignore]
  fn real_model_separates_speakers() {
    fn load_wav(path: &str) -> Vec<f32> {
      let bytes = std::fs::read(path).expect("read wav");
      let mut off = 12usize;
      while off + 8 <= bytes.len() {
        let id = &bytes[off..off + 4];
        let sz = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()) as usize;
        off += 8;
        if id == b"data" {
          return bytes[off..off + sz]
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
            .collect();
        }
        off += sz + (sz & 1);
      }
      panic!("no data chunk in {path}");
    }
    let home = std::env::var("HOME").unwrap();
    let model_path = format!(
      "{home}/.cache/huggingface/hub/models--Soothsayer-CK--redimnet2-plus/snapshots/387b035792d573e32a44a0666f059bdf888d6b0c/redimnet2-plus-F32.gguf"
    );
    let t0 = std::time::Instant::now();
    let model = SpeakerEmbedder::load(&model_path).expect("load redimnet");
    eprintln!("load: {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
    let local_samples = format!("{}/3rd/transcribe.cpp/samples", env!("CARGO_MANIFEST_DIR"));
    let samples_dir = if Path::new(&local_samples).exists() {
      local_samples
    } else {
      format!("{home}/projects/wavo/3rd/transcribe.cpp/samples")
    };
    let samples: Vec<(&str, Vec<f32>)> = [
      ("jfk", "jfk.wav"),
      ("ru", "ru-long.wav"),
      ("de", "german.wav"),
      ("en", "fleurs-en.wav"),
      ("fr", "fleurs-fr.wav"),
    ]
    .into_iter()
    .map(|(k, f)| (k, load_wav(&format!("{samples_dir}/{f}"))))
    .collect();
    let t1 = std::time::Instant::now();
    let e_jfk1 = model.embed(&samples[0].1[..16_000 * 4]).expect("jfk1");
    let dt1 = t1.elapsed().as_secs_f64() * 1e3;
    let e_jfk2 = model.embed(&samples[0].1[16_000 * 5..16_000 * 9]).expect("jfk2");
    let e_ru1 = model.embed(&samples[1].1[16_000 * 5..16_000 * 9]).expect("ru1");
    let e_ru2 = model.embed(&samples[1].1[16_000 * 12..16_000 * 16]).expect("ru2");
    let e_de1 = model.embed(&samples[2].1[..16_000 * 4]).expect("de1");
    let e_de2 = model.embed(&samples[2].1[16_000 * 8..16_000 * 12]).expect("de2");
    let e_en = model.embed(&samples[3].1[..16_000 * 4]).expect("en");
    let e_fr = model.embed(&samples[4].1[..16_000 * 4]).expect("fr");
    let same_jfk = cosine(&e_jfk1, &e_jfk2);
    let same_ru = cosine(&e_ru1, &e_ru2);
    let same_de = cosine(&e_de1, &e_de2);
    let diffs = [
      ("jfk-ru", cosine(&e_jfk1, &e_ru1)),
      ("jfk-de", cosine(&e_jfk1, &e_de1)),
      ("jfk-en", cosine(&e_jfk1, &e_en)),
      ("jfk-fr", cosine(&e_jfk1, &e_fr)),
      ("ru-de", cosine(&e_ru1, &e_de1)),
      ("ru-en", cosine(&e_ru1, &e_en)),
      ("ru-fr", cosine(&e_ru1, &e_fr)),
      ("de-en", cosine(&e_de1, &e_en)),
      ("de-fr", cosine(&e_de1, &e_fr)),
      ("en-fr", cosine(&e_en, &e_fr)),
    ];
    let min_same = same_jfk.min(same_ru).min(same_de);
    let max_diff = diffs.iter().map(|d| d.1).fold(f64::NEG_INFINITY, f64::max);
    eprintln!(
      "embed(4s): {dt1:.1} ms | same_jfk={same_jfk:.4} same_ru={same_ru:.4} same_de={same_de:.4} | max_diff={max_diff:.4}"
    );
    for (pair, c) in diffs {
      eprintln!("  {pair:8} = {c:.4}");
    }
    assert!(min_same > 0.60, "same speaker cosine too low: {min_same}");
    assert!(max_diff < 0.20, "different speaker cosine too high: {max_diff}");

    // End-to-end relink_speakers test: scrambled IDs [0, 1, 2, 3] for [jfk1, ru1, jfk2, ru2]
    // must collapse cleanly back to [0, 1, 0, 1].
    let mut mix = Vec::with_capacity(16_000 * 16);
    mix.extend_from_slice(&samples[0].1[..16_000 * 4]);
    mix.extend_from_slice(&samples[1].1[16_000 * 5..16_000 * 9]);
    mix.extend_from_slice(&samples[0].1[16_000 * 5..16_000 * 9]);
    mix.extend_from_slice(&samples[1].1[16_000 * 12..16_000 * 16]);
    let mut t = Transcript {
      utterances: vec![
        crate::Utterance {
          speaker: Some(0),
          start_ms: 0,
          end_ms: 4_000,
          text: "jfk1".into(),
          tokens: 0..0,
        },
        crate::Utterance {
          speaker: Some(1),
          start_ms: 4_000,
          end_ms: 8_000,
          text: "ru1".into(),
          tokens: 0..0,
        },
        crate::Utterance {
          speaker: Some(2),
          start_ms: 8_000,
          end_ms: 12_000,
          text: "jfk2".into(),
          tokens: 0..0,
        },
        crate::Utterance {
          speaker: Some(3),
          start_ms: 12_000,
          end_ms: 16_000,
          text: "ru2".into(),
          tokens: 0..0,
        },
      ],
      ..Default::default()
    };
    let (before, after) = model.relink(&mix, &mut t).unwrap();
    eprintln!("relink: {before} -> {after} speakers");
    assert_eq!((before, after), (4, 2));
    assert_eq!(
      t.utterances.iter().map(|u| u.speaker).collect::<Vec<_>>(),
      [Some(0), Some(1), Some(0), Some(1)]
    );
  }
}
