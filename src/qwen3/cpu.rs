// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! The encoder and the LM on the CPU, as `encoder.rs` and `lm.rs` run them on the GPU, the cache
//! in f16 as the GPU keeps it.

use std::cell::RefCell;

use half::f16;

use super::encoder::Config;
use super::lm;
use crate::cpu::gemm::{Linear, NR, Out, gemm, gemv, gemv_argmax, product, product_strided};
use crate::cpu::ops::{head_norm_order, im2col2d, rms_norm, softmax_row, swiglu};
use crate::cpu::transformer::{Encoder as Blocks, linear, parallel};
use crate::cpu::{attend_head_f16, f16_to_f32, f32_to_f16, par_range, round_f16};
use crate::error::Result;
use crate::gguf::Gguf;
use crate::gpu::Epilogue;
use crate::transformer;

thread_local! {
  static CAUSAL_KV_SCRATCH: RefCell<(Vec<f32>, Vec<f32>)> = const { RefCell::new((Vec::new(), Vec::new())) };
  static CAUSAL_WORK_SCRATCH: RefCell<(Vec<f32>, Vec<f32>, Vec<f32>)> = const { RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
}

pub struct Encoder {
  cfg: Config,
  conv: [Linear; 3],
  conv_out: Linear,
  blocks: Blocks,
  proj1: Linear,
  proj2: Linear,
}

impl Encoder {
  pub fn load(g: &Gguf, cfg: Config, blocks: transformer::Config) -> Result<Self> {
    let (d, ch) = (blocks.d, cfg.ch);
    let conv = |i: usize, from: usize| {
      let name = format!("enc.conv.{i}");
      let bias = g.tensor(&format!("{name}.bias"), &[ch])?.to_f32()?;
      Linear::new(&[g.tensor(&format!("{name}.weight"), &[3, 3, from, ch])?], bias)
    };
    Ok(Self {
      conv: [conv(0, 1)?, conv(1, ch)?, conv(2, ch)?],
      conv_out: linear(g, "enc.conv_out", &[ch * cfg.bands(), d], false)?,
      blocks: Blocks::load(g, blocks, "enc.ln_post")?,
      proj1: linear(g, "enc.proj1", &[d, d], true)?,
      proj2: linear(g, "enc.proj2", &[d, cfg.out], true)?,
      cfg,
    })
  }

  /// Encodes `mel` `[chunks · chunk][mels]` (the last chunk zero-padded) with `positions` a chunk's
  /// rows' positions into `t` rows of the LM's width.
  pub fn run(&self, mel: &[f32], positions: &[f32], t: usize) -> Vec<f32> {
    let (c, d) = (&self.cfg, self.blocks.cfg.d);
    let rows = Config::rows(c.chunk);
    let mut flat = Vec::new();
    for chunk in mel.chunks_exact(c.chunk * c.mels) {
      let (mut x, mut shape) = (chunk.to_vec(), [c.chunk, c.mels, 1]);
      for conv in &self.conv {
        let (col, t, f) = im2col2d(&x, shape, 2, [1, 1, 1], true);
        x = vec![0.0; t * f * c.ch];
        gemm(&col, conv, &mut x, t * f, Epilogue::Gelu);
        shape = [t, f, c.ch];
      }
      // [t][f][ch] → [t][ch · f].
      let [t, f, ch] = shape;
      for i in 0..t {
        flat.extend((0..ch * f).map(|e| x[(i * f + e % f) * ch + e / f]));
      }
    }
    let chunks = mel.len() / (c.chunk * c.mels);
    let mut x: Vec<f32> = positions.iter().copied().cycle().take(chunks * rows * d).collect();
    gemm(&flat, &self.conv_out, &mut x, chunks * rows, Epilogue::Residual(1.0));
    x.truncate(t * d);
    let y = self.blocks.run(x, t, None);
    let mut h = vec![0.0; t * d];
    gemm(&y, &self.proj1, &mut h, t, Epilogue::Gelu);
    let mut out = vec![0.0; t * c.out];
    gemm(&h, &self.proj2, &mut out, t, Epilogue::Bias);
    out
  }
}

/// Rotary embedding in place over `heads` heads of `hd` from float `first` of each row `stride`
/// floats apart: interleaved pairs `(2i, 2i + 1)` (llama/Mistral-NeMo convention) rotate by the
/// table row's `hd / 2` cosines, then as many sines.
fn rope_heads(x: &mut [f32], stride: usize, first: usize, heads: usize, hd: usize, table: &[f32]) {
  let half = hd / 2;
  for (j, row) in x.chunks_exact_mut(stride).enumerate() {
    let (cos, sin) = table[j * hd..][..hd].split_at(half);
    for head in row[first..][..heads * hd].chunks_exact_mut(hd) {
      for i in 0..half {
        let (a, b) = (head[2 * i], head[2 * i + 1]);
        head[2 * i] = a * cos[i] - b * sin[i];
        head[2 * i + 1] = a * sin[i] + b * cos[i];
      }
    }
  }
}

pub struct Lm {
  cfg: lm::Config,
  vocab: usize,
  layers: Vec<Layer>,
  norm: Vec<f32>,
  embed: Linear,
}

/// `qkv` is `[q | k | v]`, `up` `[up | gate]`; the head norms are absent on models without them.
struct Layer {
  norm_attn: Vec<f32>,
  qkv: Linear,
  q_norm: Option<Vec<f32>>,
  k_norm: Option<Vec<f32>>,
  out: Linear,
  norm_ffn: Vec<f32>,
  up: Linear,
  down: Linear,
}

/// Per-layer, per-KV-head cache of `cols` positions in f16 (matching the GPU's F16 cache),
/// laid out as `layers * kv_heads` independent `[cols][hd]` vectors so growing `cols` only
/// resizes each head vector without re-striding.
pub struct Cache {
  k: Vec<Vec<f16>>,
  v: Vec<Vec<f16>>,
  kv_heads: usize,
  hd: usize,
  cols: usize,
  /// The scratch of `rows`, kept and reused so a warm step allocates nothing.
  scratch: RowScratch,
}

/// The scratch of one `Lm::rows`, sized to its rows and reused.
#[derive(Default)]
struct RowScratch {
  /// The residual stream, `[rows][d]`.
  x: Vec<f32>,
  /// The norm output, `[rows][d]`.
  y: Vec<f32>,
  /// `[rows][q | k | v]`.
  qkv: Vec<f32>,
  /// The attention output, `[rows][q]`.
  att: Vec<f32>,
  /// The up and gate projections, `[rows][2 · d_ff]`.
  h: Vec<f32>,
  /// `h` after SwiGLU, `[rows][d_ff]`.
  g: Vec<f32>,
  /// Per-head attention scores.
  scores: Vec<f32>,
}

impl Cache {
  pub fn cols(&self) -> usize {
    self.cols
  }

  /// Ensures the cache holds at least `need` positions.
  pub fn ensure(&mut self, need: usize) {
    if need <= self.cols {
      return;
    }
    let new_cols = need.max(self.cols.saturating_mul(2)).next_multiple_of(256);
    let len = new_cols * self.hd;
    for buf in self.k.iter_mut().chain(&mut self.v) {
      buf.resize(len, f16::ZERO);
    }
    self.cols = new_cols;
  }

  fn head_index(&self, layer: usize, kh: usize) -> usize {
    layer * self.kv_heads + kh
  }
}

/// Reusable single-token decode scratch buffers so `step_argmax` allocates nothing per token.
pub struct StepScratch {
  x: Vec<f32>,
  y: Vec<f32>,
  qkv: Vec<f32>,
  att: Vec<f32>,
  h: Vec<f32>,
  g: Vec<f32>,
  scores: Vec<f32>,
}

impl Lm {
  pub fn load(g: &Gguf, cfg: lm::Config, vocab: usize) -> Result<Self> {
    Self::load_with(g, cfg, vocab, "dec.token_embd.weight", "dec.output_norm.weight", |i, n| {
      format!("dec.blocks.{i}.{n}.weight")
    })
  }

  /// Loads a Qwen3 LM whose tensors follow custom names (`layer_name(i, key)` receives
  /// `norm_attn`, `attn.q`, `attn.k`, `attn.v`, `attn.q_norm`, `attn.k_norm`, `attn.o`,
  /// `norm_ffn`, `ffn.up`, `ffn.gate`, `ffn.down`).
  pub fn load_with(
    g: &Gguf,
    cfg: lm::Config,
    vocab: usize,
    embed_name: &str,
    norm_name: &str,
    layer_name: impl Fn(usize, &str) -> String + Sync,
  ) -> Result<Self> {
    cfg.check()?;
    let (d, f) = (cfg.d, cfg.d_ff);
    let layer = |i: usize| {
      let w = |n: &str, dims: &[usize]| g.tensor(&layer_name(i, n), dims);
      let qkv =
        [w("attn.q", &[d, cfg.q()])?, w("attn.k", &[d, cfg.kv()])?, w("attn.v", &[d, cfg.kv()])?];
      let (q_norm, k_norm) = if cfg.qk_norm {
        (Some(w("attn.q_norm", &[cfg.hd])?.to_f32()?), Some(w("attn.k_norm", &[cfg.hd])?.to_f32()?))
      } else {
        (None, None)
      };
      Ok(Layer {
        norm_attn: w("norm_attn", &[d])?.to_f32()?,
        qkv: Linear::new(&qkv, Vec::new())?,
        q_norm,
        k_norm,
        out: Linear::new(&[w("attn.o", &[cfg.q(), d])?], Vec::new())?,
        norm_ffn: w("norm_ffn", &[d])?.to_f32()?,
        up: Linear::new(&[w("ffn.up", &[d, f])?, w("ffn.gate", &[d, f])?], Vec::new())?,
        down: Linear::new(&[w("ffn.down", &[f, d])?], Vec::new())?,
      })
    };
    let (layers, embed) = std::thread::scope(|s| {
      let layers = s.spawn(|| parallel(cfg.layers, layer));
      let embed = Linear::new(&[g.tensor(embed_name, &[d, vocab])?], Vec::new());
      Ok::<_, crate::Error>((layers.join().unwrap()?, embed?))
    })?;
    let norm = g.tensor(norm_name, &[d])?.to_f32()?;
    Ok(Self { cfg, vocab, layers, norm, embed })
  }

  pub fn cache(&self, cols: usize) -> Cache {
    let n = self.cfg.layers * self.cfg.kv_heads;
    let len = cols * self.cfg.hd;
    Cache {
      k: (0..n).map(|_| vec![f16::ZERO; len]).collect(),
      v: (0..n).map(|_| vec![f16::ZERO; len]).collect(),
      kv_heads: self.cfg.kv_heads,
      hd: self.cfg.hd,
      cols,
      scratch: RowScratch::default(),
    }
  }

  pub fn scratch(&self) -> StepScratch {
    let c = &self.cfg;
    StepScratch {
      x: vec![0.0; c.d],
      y: vec![0.0; c.d],
      qkv: vec![0.0; c.qkv()],
      att: vec![0.0; c.q()],
      h: vec![0.0; 2 * c.d_ff],
      g: vec![0.0; c.d_ff],
      scores: Vec::new(),
    }
  }

  /// The embeddings of `ids`, `[ids][d]`.
  pub fn embed(&self, ids: &[u32]) -> Vec<f32> {
    let d = self.cfg.d;
    let mut out = vec![0.0; ids.len() * d];
    for (&id, dst) in ids.iter().zip(out.chunks_exact_mut(d)) {
      self.embed.row_into(id as usize, dst);
    }
    out
  }

  /// Writes the embeddings of `ids` directly into `out` (`ids.len() * d` floats).
  pub fn embed_slice_into(&self, ids: &[u32], out: &mut [f32]) {
    let d = self.cfg.d;
    for (&id, dst) in ids.iter().zip(out.chunks_exact_mut(d)) {
      self.embed.row_into(id as usize, dst);
    }
  }

  /// Packs `rows` rows of K and V from `qkv` (`stride`, K at `q`, V at `q + kv`) into layer
  /// `li` of `cache` at positions `pos..pos + rows`.
  fn pack_layer(&self, li: usize, qkv: &[f32], rows: usize, pos: usize, cache: &mut Cache) {
    let cfg = &self.cfg;
    let (q, kv, hd, stride, kv_heads) = (cfg.q(), cfg.kv(), cfg.hd, cfg.qkv(), cfg.kv_heads);
    let base = cache.head_index(li, 0);
    if rows == 1 {
      for kh in 0..kv_heads {
        let idx = base + kh;
        let dst_off = pos * hd;
        f32_to_f16(&qkv[q + kh * hd..][..hd], &mut cache.k[idx][dst_off..][..hd]);
        f32_to_f16(&qkv[q + kv + kh * hd..][..hd], &mut cache.v[idx][dst_off..][..hd]);
      }
      return;
    }
    let k_ptrs: Vec<Out<f16>> =
      (0..kv_heads).map(|kh| Out(cache.k[base + kh].as_mut_ptr())).collect();
    let v_ptrs: Vec<Out<f16>> =
      (0..kv_heads).map(|kh| Out(cache.v[base + kh].as_mut_ptr())).collect();
    par_range(
      kv_heads,
      || (),
      |_, kh| {
        for r in 0..rows {
          let row = &qkv[r * stride..];
          let dst_off = (pos + r) * hd;
          // SAFETY: each `kh` writes exclusively to its own cache vector `base + kh`.
          unsafe {
            let kd = k_ptrs[kh].slice_mut(dst_off, hd);
            let vd = v_ptrs[kh].slice_mut(dst_off, hd);
            f32_to_f16(&row[q + kh * hd..][..hd], kd);
            f32_to_f16(&row[q + kv + kh * hd..][..hd], vd);
          }
        }
      },
    );
  }

  /// Single-token GQA attention for layer `li` over positions `0..n` in `cache`, parallelized per
  /// query head with fused register-resident K/V loops.
  fn attend_step(
    &self,
    li: usize,
    qkv: &[f32],
    cache: &Cache,
    n: usize,
    o: &mut [f32],
    scores_buf: &mut Vec<f32>,
  ) {
    let cfg = &self.cfg;
    let (heads, kv_heads, hd) = (cfg.heads, cfg.kv_heads, cfg.hd);
    let group = heads / kv_heads;
    let scale = 1.0 / (hd as f32).sqrt();
    let base = cache.head_index(li, 0);
    let need_scores = heads * n;
    if scores_buf.len() < need_scores {
      scores_buf.resize(need_scores, 0.0);
    }
    let o_ptr = Out(o.as_mut_ptr());
    let s_ptr = Out(scores_buf.as_mut_ptr());
    par_range(
      heads,
      || (),
      |_, h| {
        let kh = h / group;
        let k = &cache.k[base + kh][..n * hd];
        let v = &cache.v[base + kh][..n * hd];
        // SAFETY: each `h` owns disjoint slices of `scores_buf` and `o`.
        let s = unsafe { s_ptr.slice_mut(h * n, n) };
        let out = unsafe { o_ptr.slice_mut(h * hd, hd) };
        attend_head_f16(&qkv[h * hd..][..hd], k, v, n, hd, scale, s, out);
      },
    );
  }

  /// Batched causal GQA attention for `rows > 1` at positions `pos..pos + rows` in layer `li`.
  fn attend_causal(
    &self,
    li: usize,
    qkv: &[f32],
    rows: usize,
    pos: usize,
    cache: &Cache,
    att: &mut [f32],
  ) {
    const QB: usize = 32;
    let cfg = &self.cfg;
    let (heads, kv_heads, hd, stride, q) = (cfg.heads, cfg.kv_heads, cfg.hd, cfg.qkv(), cfg.q());
    let group = heads / kv_heads;
    let total_keys = pos + rows;
    let tp = total_keys.next_multiple_of(NR);
    let hp = hd.next_multiple_of(NR);
    let scale = 1.0 / (hd as f32).sqrt();
    let base = cache.head_index(li, 0);

    // Pack K and V panels once per KV head in parallel into reusable thread-local buffers.
    let k_per = tp * hd;
    let v_per = hp * tp;
    CAUSAL_KV_SCRATCH.with(|cell| {
      let mut kv = cell.borrow_mut();
      let (keys_all, vals_all) = &mut *kv;
      if keys_all.len() < kv_heads * k_per {
        keys_all.resize(kv_heads * k_per, 0.0);
      }
      if vals_all.len() < kv_heads * v_per {
        vals_all.resize(kv_heads * v_per, 0.0);
      }
      let kp_ptr = Out(keys_all.as_mut_ptr());
      let vp_ptr = Out(vals_all.as_mut_ptr());
      par_range(
        kv_heads,
        || (),
        |_, kh| {
          let k_src = &cache.k[base + kh][..total_keys * hd];
          let v_src = &cache.v[base + kh][..total_keys * hd];
          // SAFETY: each `kh` owns its own disjoint panel slice.
          let kp = unsafe { kp_ptr.slice_mut(kh * k_per, k_per) };
          let vp = unsafe { vp_ptr.slice_mut(kh * v_per, v_per) };
          let mut tmp = [0.0f32; 128];
          let tmp = &mut tmp[..hd];
          for (p, panel) in kp.chunks_exact_mut(hd * NR).enumerate() {
            let valid = NR.min(total_keys - p * NR);
            for j in 0..valid {
              let row = p * NR + j;
              f16_to_f32(&k_src[row * hd..][..hd], tmp);
              for (kk, out) in panel.as_chunks_mut::<NR>().0.iter_mut().enumerate() {
                out[j] = tmp[kk];
              }
            }
            if valid < NR {
              for out in panel.as_chunks_mut::<NR>().0.iter_mut() {
                out[valid..].fill(0.0);
              }
            }
          }
          let v_panels = hp / NR;
          for kk in 0..total_keys {
            f16_to_f32(&v_src[kk * hd..][..hd], tmp);
            for p in 0..v_panels {
              let src_start = p * NR;
              let len = NR.min(hd - src_start);
              let dst = &mut vp[(p * tp + kk) * NR..][..NR];
              dst[..len].copy_from_slice(&tmp[src_start..src_start + len]);
              if len < NR {
                dst[len..].fill(0.0);
              }
            }
          }
        },
      );

      let keys_ref = &keys_all[..kv_heads * k_per];
      let vals_ref = &vals_all[..kv_heads * v_per];
      let n_blocks = rows.div_ceil(QB);
      let att_ptr = Out(att.as_mut_ptr());
      let q_need = QB * hd;
      let s_need = QB * tp;
      let ob_need = QB * hp;
      par_range(
        heads * n_blocks,
        || (),
        |_, job| {
          CAUSAL_WORK_SCRATCH.with(|wcell| {
            let mut w = wcell.borrow_mut();
            let (qh, scores, out_blk) = &mut *w;
            if qh.len() < q_need {
              qh.resize(q_need, 0.0);
            }
            if scores.len() < s_need {
              scores.resize(s_need, 0.0);
            }
            if out_blk.len() < ob_need {
              out_blk.resize(ob_need, 0.0);
            }
            let h = job / n_blocks;
            let qb = job % n_blocks;
            let kh = h / group;
            let q0 = qb * QB;
            let q1 = (q0 + QB).min(rows);
            let m = q1 - q0;
            let n_keys = pos + q1;
            let np = n_keys.next_multiple_of(NR);
            for a in 0..m {
              round_f16(&qkv[(q0 + a) * stride + h * hd..][..hd], &mut qh[a * hd..][..hd]);
            }
            product(
              &qh[..m * hd],
              hd,
              m,
              &keys_ref[kh * k_per..][..np * hd],
              hd,
              &mut scores[..m * np],
              np,
            );
            for a in 0..m {
              let valid = pos + q0 + a + 1;
              let row = &mut scores[a * np..(a + 1) * np];
              softmax_row(&mut row[..valid], scale);
              row[valid..].fill(0.0);
            }
            product_strided(
              &scores[..m * np],
              np,
              m,
              &vals_ref[kh * v_per..][..v_per],
              tp,
              n_keys,
              &mut out_blk[..m * hp],
              hp,
            );
            for a in 0..m {
              // SAFETY: `(h, qb)` jobs write disjoint `[q0 + a][h * hd .. (h + 1) * hd]` slices.
              let dst = unsafe { att_ptr.slice_mut((q0 + a) * q + h * hd, hd) };
              dst.copy_from_slice(&out_blk[a * hp..][..hd]);
            }
          });
        },
      );
    });
  }

  /// Runs the layers over the rows of `x` `[rows][d]` at positions `pos..`, with `table` the
  /// rotary table from position 0: their K and V go to the cache, each row attending to the
  /// positions up to its own. Returns the last row's logits when `logits`.
  pub fn rows(
    &self,
    c: &mut Cache,
    x: Vec<f32>,
    pos: usize,
    table: &[f32],
    logits: bool,
  ) -> Vec<f32> {
    let mut s = std::mem::take(&mut c.scratch);
    s.x = x;
    let out = self.rows_scratch(c, pos, table, logits, &mut s);
    c.scratch = s;
    out
  }

  fn rows_scratch(
    &self,
    c: &mut Cache,
    pos: usize,
    table: &[f32],
    logits: bool,
    s: &mut RowScratch,
  ) -> Vec<f32> {
    let cfg = &self.cfg;
    let (d, q, hd, f) = (cfg.d, cfg.q(), cfg.hd, cfg.d_ff);
    let (stride, rows) = (cfg.qkv(), s.x.len() / d);
    c.ensure(pos + rows);
    let table = &table[pos * hd..][..rows * hd];
    s.y.clear();
    s.y.resize(rows * d, 0.0);
    s.qkv.clear();
    s.qkv.resize(rows * stride, 0.0);
    s.att.clear();
    s.att.resize(rows * q, 0.0);
    s.h.clear();
    s.h.resize(rows * 2 * f, 0.0);
    s.g.clear();
    s.g.resize(rows * f, 0.0);
    let mm = |a: &[f32], l: &Linear, c: &mut [f32], e: Epilogue| match rows {
      1 => gemv(a, l, c, e),
      _ => gemm(a, l, c, rows, e),
    };
    for (li, l) in self.layers.iter().enumerate() {
      rms_norm(&s.x, &l.norm_attn, &mut s.y, cfg.eps);
      mm(&s.y, &l.qkv, &mut s.qkv, Epilogue::Bias);
      match (&l.q_norm, &l.k_norm) {
        (Some(qn), Some(kn)) => {
          head_norm_order(
            &mut s.qkv,
            [stride, 0, cfg.heads],
            qn,
            cfg.eps,
            Some(table),
            cfg.rope_first,
          );
          head_norm_order(
            &mut s.qkv,
            [stride, q, cfg.kv_heads],
            kn,
            cfg.eps,
            Some(table),
            cfg.rope_first,
          );
        }
        _ => {
          rope_heads(&mut s.qkv, stride, 0, cfg.heads, hd, table);
          rope_heads(&mut s.qkv, stride, q, cfg.kv_heads, hd, table);
        }
      }
      self.pack_layer(li, &s.qkv, rows, pos, c);
      if rows == 1 {
        self.attend_step(li, &s.qkv, c, pos + 1, &mut s.att, &mut s.scores);
      } else {
        self.attend_causal(li, &s.qkv, rows, pos, c, &mut s.att);
      }
      mm(&s.att, &l.out, &mut s.x, Epilogue::Residual(1.0));
      rms_norm(&s.x, &l.norm_ffn, &mut s.y, cfg.eps);
      mm(&s.y, &l.up, &mut s.h, Epilogue::Bias);
      swiglu(&s.h, &mut s.g, f);
      mm(&s.g, &l.down, &mut s.x, Epilogue::Residual(1.0));
    }
    if !logits {
      return Vec::new();
    }
    let last = &s.x[(rows - 1) * d..];
    rms_norm(last, &self.norm, &mut s.y[..d], cfg.eps);
    let mut out = vec![0.0; self.vocab];
    gemv(&s.y[..d], &self.embed, &mut out, Epilogue::Bias);
    out
  }

  /// Runs a single decode step for `token` at `pos` using reusable `scratch` and returns the
  /// greedy argmax token without allocating the full vocabulary logits vector.
  pub fn step_argmax(
    &self,
    c: &mut Cache,
    s: &mut StepScratch,
    token: u32,
    pos: usize,
    table: &[f32],
  ) -> u32 {
    let cfg = &self.cfg;
    let (q, hd, f, stride) = (cfg.q(), cfg.hd, cfg.d_ff, cfg.qkv());
    c.ensure(pos + 1);
    let table = &table[pos * hd..][..hd];
    self.embed.row_into(token as usize, &mut s.x);

    for (li, l) in self.layers.iter().enumerate() {
      rms_norm(&s.x, &l.norm_attn, &mut s.y, cfg.eps);
      gemv(&s.y, &l.qkv, &mut s.qkv, Epilogue::Bias);
      match (&l.q_norm, &l.k_norm) {
        (Some(qn), Some(kn)) => {
          head_norm_order(
            &mut s.qkv,
            [stride, 0, cfg.heads],
            qn,
            cfg.eps,
            Some(table),
            cfg.rope_first,
          );
          head_norm_order(
            &mut s.qkv,
            [stride, q, cfg.kv_heads],
            kn,
            cfg.eps,
            Some(table),
            cfg.rope_first,
          );
        }
        _ => {
          rope_heads(&mut s.qkv, stride, 0, cfg.heads, hd, table);
          rope_heads(&mut s.qkv, stride, q, cfg.kv_heads, hd, table);
        }
      }
      self.pack_layer(li, &s.qkv, 1, pos, c);
      self.attend_step(li, &s.qkv, c, pos + 1, &mut s.att, &mut s.scores);
      gemv(&s.att, &l.out, &mut s.x, Epilogue::Residual(1.0));
      rms_norm(&s.x, &l.norm_ffn, &mut s.y, cfg.eps);
      gemv(&s.y, &l.up, &mut s.h, Epilogue::Bias);
      swiglu(&s.h, &mut s.g, f);
      gemv(&s.g, &l.down, &mut s.x, Epilogue::Residual(1.0));
    }
    rms_norm(&s.x, &self.norm, &mut s.y, cfg.eps);
    gemv_argmax(&s.y, &self.embed)
  }

  /// The logits after `token` at position `pos`.
  #[allow(dead_code)]
  pub fn step(&self, c: &mut Cache, token: u32, pos: usize, table: &[f32]) -> Vec<f32> {
    let mut s = std::mem::take(&mut c.scratch);
    s.x.clear();
    s.x.resize(self.cfg.d, 0.0);
    self.embed.row_into(token as usize, &mut s.x);
    let out = self.rows_scratch(c, pos, table, true, &mut s);
    c.scratch = s;
    out
  }
}
