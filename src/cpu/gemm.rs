// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Matrix products of the encoders on the CPU: `c = epilogue(a·Wᵀ + b)` with W kept in its GGUF
//! type. W is unpacked 16 rows at a time into f32 panels `[k][16]`, and a tile of 6 rows × 16
//! columns of fused multiply-adds (AVX2+FMA, NEON, else portable) runs over the rows of `a`. A job
//! unpacks a group of panels that fits the L2 cache once and runs them over a range of rows,
//! 6 rows of `a` at a time while they are in L1; threads take jobs as they come free. W and `a`
//! are rounded to f16 first, as the GPU's GEMM rounds them (a near-tie of ivrit he-long falls on
//! the other side otherwise); products of halves are exact in f32.
//!
//! With AVX-VNNI or AVX512-VNNI, Q8_0 weights meet the rows of `a` rounded per 32 values to i16
//! instead: products summed exactly in i32, then scaled. On an N100 that is 7–10% faster than f32
//! FMA, on a Zen 4 on two cores 24–28%; the fixtures hold. (i8 rows, twice as fast again, change a
//! comma or a space now and then.)

use std::cell::RefCell;

use half::f16;
use half::slice::HalfFloatSliceExt;

use super::{Q8, dot, dot_f32_f16, ops, par_range};
use crate::error::{Result, bail};
use crate::gguf::{Tensor, Type};
use crate::gpu::Epilogue;

#[cfg(target_arch = "x86_64")]
thread_local! {
  static GEMM_A_SCRATCH: RefCell<(Vec<i16>, Vec<f32>)> = const { RefCell::new((Vec::new(), Vec::new())) };
  static GEMM_B_SCRATCH: RefCell<(Vec<i16>, Vec<f32>)> = const { RefCell::new((Vec::new(), Vec::new())) };
}

thread_local! {
  static GEMM_F32_A_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
  static GEMM_F32_B_SCRATCH: RefCell<(Vec<f32>, Vec<f32>)> = const { RefCell::new((Vec::new(), Vec::new())) };
}

/// Panel width: output columns per tile.
pub const NR: usize = 16;
/// Rows of `a` per tile.
pub const MR: usize = 6;
/// Bytes of the panels a job unpacks.
const GROUP: usize = 384 << 10;

enum Weights {
  Q8(Q8),
  F16(Vec<f16>),
  F32(Vec<f32>),
}

/// A linear layer `y = x·Wᵀ + b`, W `[n][k]` in its GGUF type (Q8_0, F16 or F32).
pub struct Linear {
  pub n: usize,
  pub k: usize,
  w: Weights,
  /// `n` values, zeros without a bias.
  bias: Vec<f32>,
  has_bias: bool,
}

impl Linear {
  /// The weights `ws` (ggml dims `[k, …, rows]`) stacked along the output, and their biases (empty
  /// for none).
  pub fn new(ws: &[Tensor], bias: Vec<f32>) -> Result<Self> {
    let k = ws[0].len() / ws[0].dims.last().unwrap();
    let n = ws.iter().map(|w| w.dims.last().unwrap()).sum::<usize>();
    if ws.iter().any(|w| w.ty != ws[0].ty || w.len() / w.dims.last().unwrap() != k) {
      bail!("stacked weights differ in type or shape");
    }

    // A header alone (`Hub::inspect`, `crate::check`) has no data to hold: the shape and type
    // checks above and the bias check below are all there is to validate, so skip the weights.
    let any_data = ws.iter().any(|t| t.has_data());
    let w = match ws[0].ty {
      Type::Q8_0 => {
        let q8 = Q8::new(&ws.iter().collect::<Vec<_>>())?;
        if q8.k != k {
          bail!("linear layer: Q8_0 rows are {} wide, not {k}", q8.k);
        }
        Weights::Q8(q8)
      }
      Type::F16 => {
        let mut w = if any_data { Vec::with_capacity(n * k) } else { Vec::new() };
        for t in ws {
          t.read(2 << 20, |_, piece| {
            w.extend(piece.as_chunks::<2>().0.iter().map(|b| f16::from_le_bytes(*b)));
          })?;
        }

        Weights::F16(w)
      }
      _ => {
        let w = if any_data {
          ws.iter().map(|w| w.to_f32()).collect::<Result<Vec<_>>>()?.concat()
        } else {
          Vec::new()
        };
        Weights::F32(w)
      }
    };
    if !bias.is_empty() && bias.len() != n {
      bail!("linear layer {k}→{n}: bias has {} values", bias.len());
    }

    let has_bias = !bias.is_empty();
    let bias = if has_bias { bias } else { vec![0.0; n] };
    Ok(Self { n, k, w, bias, has_bias })
  }

  /// Row `r` of W in f32.
  pub fn row(&self, r: usize) -> Vec<f32> {
    let mut out = vec![0.0; self.k];
    self.row_into(r, &mut out);
    out
  }

  /// Writes row `r` of W in f32 into `out[..self.k]`.
  pub fn row_into(&self, r: usize, out: &mut [f32]) {
    let k = self.k;
    let out = &mut out[..k];
    match &self.w {
      Weights::Q8(q8) => q8.row_into(r, out),
      Weights::F16(w) => super::f16_to_f32(&w[r * k..][..k], out),
      Weights::F32(w) => out.copy_from_slice(&w[r * k..][..k]),
    }
  }

  /// Panel `p` into `out` `[k][NR]`: rows 16p.. of W, zeros past the last; `wide` is scratch of
  /// `k` floats.
  fn pack(&self, p: usize, out: &mut [f32], wide: &mut [f32]) {
    let k = self.k;
    #[cfg(target_arch = "x86_64")]
    if let Weights::Q8(q8) = &self.w
      && NR * p + NR <= self.n
      && super::x86::avx2()
    {
      // SAFETY: full 16-row panel is in bounds and CPU has AVX2+FMA.
      return unsafe { x86::pack_q8_f32_avx2(q8, NR * p, out) };
    }
    for j in 0..NR {
      let row = NR * p + j;
      if row >= self.n {
        out.iter_mut().skip(j).step_by(NR).for_each(|v| *v = 0.0);
        continue;
      }

      match &self.w {
        Weights::Q8(q8) => {
          let (q, d) = (&q8.q[row * k..][..k], &q8.d[row * k / 32..][..k / 32]);
          for ((q, d), out) in
            q.as_chunks::<32>().0.iter().zip(d).zip(out.as_chunks_mut::<{ 32 * NR }>().0)
          {
            for (q, out) in q.iter().zip(out.as_chunks_mut::<NR>().0) {
              out[j] = to_half(*q as f32 * d);
            }
          }
        }
        Weights::F16(w) => {
          let wide = &mut wide[..k];
          w[row * k..][..k].convert_to_f32_slice(wide);
          for (w, out) in wide.iter().zip(out.as_chunks_mut::<NR>().0) {
            out[j] = *w;
          }
        }
        Weights::F32(w) => {
          for (w, out) in w[row * k..][..k].iter().zip(out.as_chunks_mut::<NR>().0) {
            out[j] = to_half(*w);
          }
        }
      }
    }
  }
}

/// `c = epilogue(a·Wᵀ + b)` for `m` rows of `a` `[m][k]` into `c` `[m][n]`.
pub fn gemm(a: &[f32], l: &Linear, c: &mut [f32], m: usize, epilogue: Epilogue) {
  let k = l.k;
  let out = m.checked_mul(l.n).expect("gemm: m * n overflows usize");
  assert!(c.len() >= out, "gemm: c has {} values, needs {out}", c.len());
  // No rows, columns or summed dimension: nothing to compute (and no `Out` to write).
  if m == 0 || k == 0 || l.n == 0 {
    return;
  }
  // Transformer `fc2` down-projections (`k > 2n` into `Residual(1.0)`) follow GELU with large
  // activation outliers, where per-32 i16 quantization pushes `ivrit he-long` across its
  // near-tie; leave them to the f16-rounded f32 tile while keeping Conformer `Residual(0.5)`
  // down-projections on VNNI.
  #[cfg(target_arch = "x86_64")]
  if let Weights::Q8(q8) = &l.w
    && let Some(vnni) = super::x86::vnni()
    && !(k > 2 * l.n && matches!(epilogue, Epilogue::Residual(alpha) if alpha > 0.5))
  {
    // Pad row stride by 1 cache line (32 i16 = 64 B) so power-of-2 `k` rows never alias L1d sets.
    let k_stride = k + 32;
    let d_stride = k / 32;
    let q_need = m * k_stride;
    let d_need = m * d_stride;
    return GEMM_A_SCRATCH.with(|cell| {
      let mut scratch = cell.borrow_mut();
      let (q, d) = &mut *scratch;
      if q.len() < q_need {
        q.resize(q_need, 0);
      }
      if d.len() < d_need {
        d.resize(d_need, 0.0);
      }
      let rows = m.div_ceil(4 * super::threads());
      let chunks = m.div_ceil(rows);
      let q_ptr = Out(q.as_mut_ptr());
      let d_ptr = Out(d.as_mut_ptr());
      par_range(
        chunks,
        || (),
        |_, ci| {
          let r0 = ci * rows;
          let len = (m - r0).min(rows);
          for r in 0..len {
            let row = r0 + r;
            // SAFETY: disjoint row slices of `q` and `d`.
            unsafe {
              let qs = q_ptr.slice_mut(row * k_stride, k);
              let ds = d_ptr.slice_mut(row * d_stride, d_stride);
              x86::quantize(&a[row * k..][..k], qs, ds);
            }
          }
        },
      );
      let (aq, ad) = (&q[..q_need], &d[..d_need]);
      let (kq, kd) = (k * NR, d_stride * NR);
      jobs_vnni(l, q8, aq, ad, k_stride, c, m, epilogue, kq, kd, vnni);
    });
  }
  // Non-VNNI path (Zen 3 / Apple Silicon / portable): parallel f16 rounding with L1d-alias-free
  // row padding and reusable thread-local scratch.
  let k_stride = k + 16;
  let a_need = m * k_stride;
  let kb = k * NR;
  GEMM_F32_A_SCRATCH.with(|cell| {
    let mut a_buf = cell.borrow_mut();
    if a_buf.len() < a_need {
      a_buf.resize(a_need, 0.0);
    }
    let rows = m.div_ceil(4 * super::threads()).max(1);
    let chunks = m.div_ceil(rows);
    let a_ptr = Out(a_buf.as_mut_ptr());
    par_range(
      chunks,
      || (),
      |_, ci| {
        let r0 = ci * rows;
        let len = (m - r0).min(rows);
        for r in 0..len {
          let row = r0 + r;
          // SAFETY: disjoint row slices of `a_buf`.
          let dst = unsafe { a_ptr.slice_mut(row * k_stride, k) };
          to_half_slice(&a[row * k..][..k], dst);
        }
      },
    );
    let a_ref = &a_buf[..a_need];
    jobs_f32(l, a_ref, k_stride, c, m, epilogue, kb);
  });
}

#[cfg(target_arch = "x86_64")]
enum GemvVnni<'a> {
  None,
  Avx512(&'a [i16], &'a [f32]),
  Avx2(&'a [i16], &'a [f32]),
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn gemv_q8_rows(q8: &Q8, r0: usize, x: &[f32], vnni: &GemvVnni<'_>, out: &mut [f32]) {
  match *vnni {
    GemvVnni::Avx512(xq, xd) => {
      // SAFETY: CPU has AVX512F + AVX512BW + AVX512VNNI.
      unsafe { super::x86::rows_vnni_avx512(q8, r0, xq, xd, out) };
    }
    GemvVnni::Avx2(xq, xd) => {
      // SAFETY: CPU has AVX2 + FMA + AVX-VNNI.
      unsafe { super::x86::rows_vnni_avx2(q8, r0, xq, xd, out) };
    }
    GemvVnni::None => q8.rows(r0, x, out),
  }
}

/// `c = epilogue(x·Wᵀ + b)` for one row `x` `[k]` into `c` `[n]`, in f32 (or i16 VNNI for Q8_0
/// weights, matching `gemm`): blocks of rows on pooled threads when there is enough work for them.
pub fn gemv(x: &[f32], l: &Linear, c: &mut [f32], epilogue: Epilogue) {
  let k = l.k;
  assert!(x.len() >= k && c.len() >= l.n);
  #[cfg(target_arch = "x86_64")]
  let (mut xq_stack, mut xd_stack) = ([0i16; 4096], [0.0f32; 128]);
  #[cfg(target_arch = "x86_64")]
  let (mut xq_heap, mut xd_heap) = (Vec::new(), Vec::new());
  #[cfg(target_arch = "x86_64")]
  let vnni = if let Weights::Q8(_) = &l.w {
    let kind = if super::x86::avx512_vnni_bw() {
      1u8
    } else if super::x86::vnni() == Some(super::x86::Vnni::Avx) {
      2u8
    } else {
      0u8
    };
    if kind != 0 {
      let (xq, xd): (&mut [i16], &mut [f32]) = if k <= 4096 {
        (&mut xq_stack[..k], &mut xd_stack[..k / 32])
      } else {
        xq_heap.resize(k, 0);
        xd_heap.resize(k / 32, 0.0);
        (&mut xq_heap, &mut xd_heap)
      };
      // SAFETY: CPU has AVX2+FMA.
      unsafe { x86::quantize(&x[..k], xq, xd) };
      if kind == 1 { GemvVnni::Avx512(xq, xd) } else { GemvVnni::Avx2(xq, xd) }
    } else {
      GemvVnni::None
    }
  } else {
    GemvVnni::None
  };
  // Dynamic work-stealing blocks (~4 per thread, at least 2^16 MACs each, multiple of 4 rows) so
  // fast cores (e.g. Apple Silicon P-cores) or unpreempted threads absorb work without tail waits.
  let rows = l.n.div_ceil(super::threads() * 4).max((1 << 16) / k).next_multiple_of(4);
  let chunks = l.n.div_ceil(rows);
  let c_ptr = Out(c.as_mut_ptr());
  par_range(
    chunks,
    || (),
    |_, i| {
      let r0 = i * rows;
      let len = (l.n - r0).min(rows);
      // SAFETY: chunk `i` owns disjoint slice `r0..r0 + len` of `c`.
      let c = unsafe { c_ptr.slice_mut(r0, len) };
      if !l.has_bias && matches!(epilogue, Epilogue::Bias) {
        match &l.w {
          Weights::Q8(q8) => {
            #[cfg(target_arch = "x86_64")]
            gemv_q8_rows(q8, r0, x, &vnni, c);
            #[cfg(not(target_arch = "x86_64"))]
            q8.rows(r0, x, c);
          }
          Weights::F16(w) => {
            for (o, w) in c.iter_mut().zip(w[r0 * k..].chunks_exact(k)) {
              *o = dot_f32_f16(x, w);
            }
          }
          Weights::F32(w) => {
            for (o, w) in c.iter_mut().zip(w[r0 * k..].chunks_exact(k)) {
              *o = dot(w, x);
            }
          }
        }
        return;
      }
      let mut acc = [0.0f32; 64];
      let mut off = 0;
      while off < len {
        let strip = (len - off).min(64);
        let acc = &mut acc[..strip];
        let row = r0 + off;
        match &l.w {
          Weights::Q8(q8) => {
            #[cfg(target_arch = "x86_64")]
            gemv_q8_rows(q8, row, x, &vnni, acc);
            #[cfg(not(target_arch = "x86_64"))]
            q8.rows(row, x, acc);
          }
          Weights::F16(w) => {
            for (a, w) in acc.iter_mut().zip(w[row * k..].chunks_exact(k)) {
              *a = dot_f32_f16(x, w);
            }
          }
          Weights::F32(w) => {
            for (a, w) in acc.iter_mut().zip(w[row * k..].chunks_exact(k)) {
              *a = dot(w, x);
            }
          }
        }
        if !l.has_bias && matches!(epilogue, Epilogue::Residual(1.0)) {
          for (c, &a) in c[off..off + strip].iter_mut().zip(&*acc) {
            *c += a;
          }
        } else {
          finish(&mut c[off..off + strip], acc, &l.bias[row..], epilogue);
        }
        off += strip;
      }
    },
  );
}

/// `argmax_i (x · W[i] + b[i])`, breaking ties to the lowest index, without materializing the full
/// output vector.
pub fn gemv_argmax(x: &[f32], l: &Linear) -> u32 {
  let k = l.k;
  assert!(x.len() >= k);
  #[cfg(target_arch = "x86_64")]
  let (mut xq_stack, mut xd_stack) = ([0i16; 4096], [0.0f32; 128]);
  #[cfg(target_arch = "x86_64")]
  let (mut xq_heap, mut xd_heap) = (Vec::new(), Vec::new());
  #[cfg(target_arch = "x86_64")]
  let vnni = if let Weights::Q8(_) = &l.w {
    let kind = if super::x86::avx512_vnni_bw() {
      1u8
    } else if super::x86::vnni() == Some(super::x86::Vnni::Avx) {
      2u8
    } else {
      0u8
    };
    if kind != 0 {
      let (xq, xd): (&mut [i16], &mut [f32]) = if k <= 4096 {
        (&mut xq_stack[..k], &mut xd_stack[..k / 32])
      } else {
        xq_heap.resize(k, 0);
        xd_heap.resize(k / 32, 0.0);
        (&mut xq_heap, &mut xd_heap)
      };
      // SAFETY: CPU has AVX2+FMA.
      unsafe { x86::quantize(&x[..k], xq, xd) };
      if kind == 1 { GemvVnni::Avx512(xq, xd) } else { GemvVnni::Avx2(xq, xd) }
    } else {
      GemvVnni::None
    }
  } else {
    GemvVnni::None
  };
  let rows = l.n.div_ceil(super::threads() * 4).max((1 << 16) / k).next_multiple_of(4);
  let chunks = l.n.div_ceil(rows);
  let mut partials = vec![(0usize, f32::NEG_INFINITY); chunks];
  let p_ptr = Out(partials.as_mut_ptr());
  par_range(
    chunks,
    || (),
    |_, i| {
      let r0 = i * rows;
      let len = (l.n - r0).min(rows);
      let mut best_idx = r0;
      let mut best_val = f32::NEG_INFINITY;
      let mut acc = [0.0f32; 64];
      let mut off = 0;
      while off < len {
        let strip = (len - off).min(64);
        let acc = &mut acc[..strip];
        let row = r0 + off;
        match &l.w {
          Weights::Q8(q8) => {
            #[cfg(target_arch = "x86_64")]
            gemv_q8_rows(q8, row, x, &vnni, acc);
            #[cfg(not(target_arch = "x86_64"))]
            q8.rows(row, x, acc);
          }
          Weights::F16(w) => {
            for (a, w) in acc.iter_mut().zip(w[row * k..].chunks_exact(k)) {
              *a = dot_f32_f16(x, w);
            }
          }
          Weights::F32(w) => {
            for (a, w) in acc.iter_mut().zip(w[row * k..].chunks_exact(k)) {
              *a = dot(w, x);
            }
          }
        }
        if l.has_bias {
          for (j, (&a, &b)) in acc.iter().zip(&l.bias[row..]).enumerate() {
            let v = a + b;
            if v > best_val {
              best_val = v;
              best_idx = row + j;
            }
          }
        } else {
          for (j, &v) in acc.iter().enumerate() {
            if v > best_val {
              best_val = v;
              best_idx = row + j;
            }
          }
        }
        off += strip;
      }
      // SAFETY: chunk `i` owns slot `i` of `partials`.
      unsafe { *p_ptr.ptr().add(i) = (best_idx, best_val) };
    },
  );
  let (mut best_idx, mut best_val) = (0usize, f32::NEG_INFINITY);
  for &(idx, val) in &partials {
    if val > best_val {
      best_val = val;
      best_idx = idx;
    }
  }
  best_idx as u32
}

/// `x` rounded to the nearest f16 (ties to even), as the GPU's `to_half`: subnormal halves are
/// multiples of 2⁻²⁴, and values past the f16 range keep their exponent rather than become inf.
#[inline(always)]
fn to_half(x: f32) -> f32 {
  let b = x.to_bits();
  let normal = f32::from_bits((b + 0xfff + ((b >> 13) & 1)) & 0xffff_e000);
  if x.abs() < f32::from_bits(0x3880_0000) {
    (x * 16_777_216.0).round_ties_even() / 16_777_216.0
  } else {
    normal
  }
}

fn to_half_slice(src: &[f32], dst: &mut [f32]) {
  #[cfg(target_arch = "x86_64")]
  if super::x86::avx2() {
    // SAFETY: CPU has AVX2 and FMA.
    return unsafe { to_half_slice_avx2(src, dst) };
  }
  for (d, &s) in dst.iter_mut().zip(src) {
    *d = to_half(s);
  }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn to_half_slice_avx2(src: &[f32], dst: &mut [f32]) {
  for (d, &s) in dst.iter_mut().zip(src) {
    *d = to_half(s);
  }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn jobs_vnni(
  l: &Linear,
  q8: &Q8,
  aq: &[i16],
  ad: &[f32],
  k_stride: usize,
  c: &mut [f32],
  m: usize,
  epilogue: Epilogue,
  kq: usize,
  kd: usize,
  vnni: super::x86::Vnni,
) {
  let (n, k) = (l.n, l.k);
  let panels = n.div_ceil(NR);
  let bytes = 2 * kq + 4 * kd;
  let use_avx512 = vnni == super::x86::Vnni::Avx512 && super::x86::avx512f();
  let target_groups = 4 * super::threads();
  let mut per_group = (GROUP / bytes).clamp(1, panels);
  if panels.div_ceil(per_group) < target_groups {
    per_group = (panels / target_groups).max(if use_avx512 { 2 } else { 1 }).min(per_group);
  }
  if use_avx512 && per_group > 2 {
    per_group &= !1;
  }
  let groups = panels.div_ceil(per_group);
  let splits = target_groups.div_ceil(groups).min(m.div_ceil(8 * MR)).max(1);
  let rows = m.div_ceil(splits).next_multiple_of(MR);
  let c = Out(c.as_mut_ptr());
  let d_stride = k / 32;
  let pq_need = per_group * kq;
  let pd_need = per_group * kd;
  par_range(
    groups * splits,
    || (),
    |_, job| {
      GEMM_B_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let (pq, pd) = &mut *scratch;
        if pq.len() < pq_need {
          pq.resize(pq_need, 0);
        }
        if pd.len() < pd_need {
          pd.resize(pd_need, 0.0);
        }
        let (g, s) = (job / splits, job % splits);
        let ps = g * per_group..((g + 1) * per_group).min(panels);
        let count = ps.len();
        for (i, p) in ps.clone().enumerate() {
          x86::pack(q8, n, p, &mut pq[i * kq..][..kq], &mut pd[i * kd..][..kd]);
        }

        let (r0, r1) = (s * rows, ((s + 1) * rows).min(m));
        for row in (r0..r1).step_by(MR) {
          let at = |r: usize| (row + r).min(r1 - 1);
          let a = std::array::from_fn(|r| &aq[at(r) * k_stride..][..k]);
          let ad_r = std::array::from_fn(|r| &ad[at(r) * d_stride..][..d_stride]);
          let mut i = 0;
          if use_avx512 {
            while i + 1 < count {
              let p0 = ps.start + i;
              let p1 = p0 + 1;
              // SAFETY: CPU has AVX512F + AVX512VNNI + AVX512VL.
              let (acc0, acc1) = unsafe {
                x86::tile_i16_avx512_x2(
                  a,
                  ad_r,
                  &pq[i * kq..][..kq],
                  &pd[i * kd..][..kd],
                  &pq[(i + 1) * kq..][..kq],
                  &pd[(i + 1) * kd..][..kd],
                  k,
                )
              };
              let cols0 = NR * p0..(NR * p0 + NR).min(n);
              let cols1 = NR * p1..(NR * p1 + NR).min(n);
              // SAFETY: jobs write disjoint tiles of `c`, rows r0..r1 of their panels' columns.
              unsafe {
                c.store(&acc0, row..(row + MR).min(r1), cols0.clone(), n, &l.bias[cols0], epilogue);
                c.store(&acc1, row..(row + MR).min(r1), cols1.clone(), n, &l.bias[cols1], epilogue);
              }
              i += 2;
            }
          }
          while i < count {
            let p = ps.start + i;
            // SAFETY: the CPU has this VNNI.
            let acc = unsafe {
              if use_avx512 {
                x86::tile_i16_avx512(a, ad_r, &pq[i * kq..][..kq], &pd[i * kd..][..kd], k)
              } else {
                match vnni {
                  super::x86::Vnni::Avx => {
                    x86::tile_i16(a, ad_r, &pq[i * kq..][..kq], &pd[i * kd..][..kd], k)
                  }
                  super::x86::Vnni::Avx512 => {
                    x86::tile_i16_evex(a, ad_r, &pq[i * kq..][..kq], &pd[i * kd..][..kd], k)
                  }
                }
              }
            };
            let cols = NR * p..(NR * p + NR).min(n);
            // SAFETY: jobs write disjoint tiles of `c`, rows r0..r1 of their panels' columns.
            unsafe {
              c.store(&acc, row..(row + MR).min(r1), cols.clone(), n, &l.bias[cols], epilogue);
            }
            i += 1;
          }
        }
      });
    },
  );
}

/// Non-VNNI f32 GEMM over `l`'s panels with thread-local scratch and minimal redundant packing.
fn jobs_f32(
  l: &Linear,
  a: &[f32],
  k_stride: usize,
  c: &mut [f32],
  m: usize,
  epilogue: Epilogue,
  kb: usize,
) {
  let (n, k) = (l.n, l.k);
  let panels = n.div_ceil(NR);
  let bytes = 4 * kb;
  let target_groups = 4 * super::threads();
  let mut per_group = (GROUP / bytes).clamp(1, panels);
  if panels.div_ceil(per_group) < target_groups {
    per_group = (panels / target_groups).max(1).min(per_group);
  }
  let groups = panels.div_ceil(per_group);
  let splits = target_groups.div_ceil(groups).min(m.div_ceil(8 * MR)).max(1);
  let rows = m.div_ceil(splits).next_multiple_of(MR);
  let c = Out(c.as_mut_ptr());
  let b_need = per_group * kb;
  par_range(
    groups * splits,
    || (),
    |_, job| {
      GEMM_F32_B_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let (b, wide) = &mut *scratch;
        if b.len() < b_need {
          b.resize(b_need, 0.0);
        }
        if wide.len() < k {
          wide.resize(k, 0.0);
        }
        let (g, s) = (job / splits, job % splits);
        let ps = g * per_group..((g + 1) * per_group).min(panels);
        for (i, p) in ps.clone().enumerate() {
          l.pack(p, &mut b[i * kb..][..kb], &mut wide[..k]);
        }

        let (r0, r1) = (s * rows, ((s + 1) * rows).min(m));
        for row in (r0..r1).step_by(MR) {
          let at = |r: usize| (row + r).min(r1 - 1);
          let a_rows = std::array::from_fn(|r| &a[at(r) * k_stride..][..k]);
          for (i, p) in ps.clone().enumerate() {
            let acc = tile(a_rows, &b[i * kb..][..kb], k);
            let cols = NR * p..(NR * p + NR).min(n);
            // SAFETY: jobs write disjoint tiles of `c`, rows r0..r1 of their panels' columns.
            unsafe {
              c.store(&acc, row..(row + MR).min(r1), cols.clone(), n, &l.bias[cols], epilogue)
            };
          }
        }
      });
    },
  );
}

/// The panels `[k][NR]` of `b`, a matrix `[n][k]` (row stride `ld`) or with `transposed`
/// `[k][n]`, for `product`: zeros past n, and past the rows of `b` up to `k`.
pub fn panels(b: &[f32], ld: usize, n: usize, k: usize, rows: usize, transposed: bool) -> Vec<f32> {
  let num_panels = n.div_ceil(NR);
  let mut out = vec![0.0; num_panels * k * NR];
  panels_into(b, ld, n, k, rows, transposed, &mut out);
  out
}

/// Writes `panels` into pre-allocated `out` (`n.div_ceil(NR) * k * NR` floats), zeroing only
/// padding past `n` and `rows`.
pub fn panels_into(
  b: &[f32],
  ld: usize,
  n: usize,
  k: usize,
  rows: usize,
  transposed: bool,
  out: &mut [f32],
) {
  let num_panels = n.div_ceil(NR);
  let out = &mut out[..num_panels * k * NR];
  if transposed {
    for kk in 0..rows {
      let src = &b[kk * ld..];
      for p in 0..num_panels {
        let col0 = p * NR;
        let len = NR.min(n - col0);
        let dst = &mut out[(p * k + kk) * NR..][..NR];
        dst[..len].copy_from_slice(&src[col0..col0 + len]);
        if len < NR {
          dst[len..].fill(0.0);
        }
      }
    }
    if rows < k {
      for p in 0..num_panels {
        out[(p * k + rows) * NR..(p + 1) * k * NR].fill(0.0);
      }
    }
    return;
  }
  for (p, out) in out.chunks_exact_mut(k * NR).enumerate() {
    let valid = NR.min(n - NR * p);
    for j in 0..valid {
      let src = &b[(NR * p + j) * ld..][..rows];
      for (kk, out) in out.as_chunks_mut::<NR>().0.iter_mut().take(rows).enumerate() {
        out[j] = src[kk];
      }
    }
    if valid < NR {
      for out in out.as_chunks_mut::<NR>().0.iter_mut().take(rows) {
        out[valid..].fill(0.0);
      }
    }
    if rows < k {
      out[rows * NR..].fill(0.0);
    }
  }
}

/// `c = a·b` for `m` rows of `a` (row stride `lda`, `k` long) and `b` as `panels`, on this
/// thread: all the panels' columns of `c` (row stride `ldc`, at least as wide).
pub fn product(a: &[f32], lda: usize, m: usize, b: &[f32], k: usize, c: &mut [f32], ldc: usize) {
  product_strided(a, lda, m, b, k, k, c, ldc);
}

/// Like `product`, where each panel in `b` has row stride `b_rows` (`>= k`), reading only the
/// first `k` rows of each panel.
#[allow(clippy::too_many_arguments)]
pub fn product_strided(
  a: &[f32],
  lda: usize,
  m: usize,
  b: &[f32],
  b_rows: usize,
  k: usize,
  c: &mut [f32],
  ldc: usize,
) {
  // No rows or no summed dimension: nothing to write (and `b_rows` may then be 0).
  if m == 0 || k == 0 {
    return;
  }
  let panels = b.len() / (b_rows * NR);
  let width = panels * NR;
  let need = (m - 1)
    .checked_mul(ldc)
    .and_then(|rows| rows.checked_add(width))
    .expect("product: the output size overflows usize");
  assert!(width <= ldc && c.len() >= need, "product: c has {} values, needs {need}", c.len());
  let stride = b_rows * NR;
  #[cfg(target_arch = "x86_64")]
  let use_avx512 = super::x86::avx512f();
  for i in (0..m).step_by(MR) {
    let a = std::array::from_fn(|r| &a[(i + r).min(m - 1) * lda..][..k]);
    let mut p = 0;
    #[cfg(target_arch = "x86_64")]
    if use_avx512 {
      while p + 1 < panels {
        // SAFETY: CPU has AVX-512F and both panels are in bounds.
        let (acc0, acc1) = unsafe {
          x86::tile_f32_avx512_x2(
            a,
            &b[p * stride..][..k * NR],
            &b[(p + 1) * stride..][..k * NR],
            k,
          )
        };
        store_tile(c, &acc0, i..(i + MR).min(m), NR * p..NR * p + NR, ldc, Epilogue::Bias);
        store_tile(
          c,
          &acc1,
          i..(i + MR).min(m),
          NR * (p + 1)..NR * (p + 1) + NR,
          ldc,
          Epilogue::Bias,
        );
        p += 2;
      }
    }
    while p < panels {
      let acc = tile(a, &b[p * stride..][..k * NR], k);
      store_tile(c, &acc, i..(i + MR).min(m), NR * p..NR * p + NR, ldc, Epilogue::Bias);
      p += 1;
    }
  }
}

/// `epilogue(acc + 0)` into the rows `rows` and columns `cols` of `c` (row stride `ld`), with
/// safe slice writes: `c` holds at least the last row's `cols.end`.
fn store_tile(
  c: &mut [f32],
  acc: &[[f32; NR]; MR],
  rows: std::ops::Range<usize>,
  cols: std::ops::Range<usize>,
  ld: usize,
  epilogue: Epilogue,
) {
  let len = cols.len();
  store_tile_bias(c, acc, rows, cols, &ZEROS[..len], ld, epilogue);
}

fn store_tile_bias(
  c: &mut [f32],
  acc: &[[f32; NR]; MR],
  rows: std::ops::Range<usize>,
  cols: std::ops::Range<usize>,
  bias: &[f32],
  ld: usize,
  epilogue: Epilogue,
) {
  for (r, acc) in rows.zip(acc) {
    let c = &mut c[r * ld + cols.start..][..cols.len()];
    finish(c, &acc[..cols.len()], bias, epilogue);
  }
}

/// `c = epilogue(a·b + bias)` for `m` rows of `a` (row stride `lda`, `k` long) and `b` as
/// `panels` covering `n` output columns, on this thread. `bias` has at least `n` entries.
#[allow(clippy::too_many_arguments)]
pub fn product_bias(
  a: &[f32],
  lda: usize,
  m: usize,
  b: &[f32],
  n: usize,
  k: usize,
  bias: &[f32],
  c: &mut [f32],
  ldc: usize,
  epilogue: Epilogue,
) {
  if m == 0 || n == 0 || k == 0 {
    return;
  }
  let panels = n.div_ceil(NR);
  assert!(
    b.len() >= panels * k * NR && bias.len() >= n,
    "product_bias: b={} need={}, bias={} need={n}",
    b.len(),
    panels * k * NR,
    bias.len()
  );
  let need = (m - 1)
    .checked_mul(ldc)
    .and_then(|rows| rows.checked_add(n))
    .expect("product_bias: the output size overflows usize");
  assert!(n <= ldc && c.len() >= need, "product_bias: c has {} values, needs {need}", c.len());
  let stride = k * NR;
  #[cfg(target_arch = "x86_64")]
  let use_avx512 = super::x86::avx512f();
  for i in (0..m).step_by(MR) {
    let rows = i..(i + MR).min(m);
    let a = std::array::from_fn(|r| &a[(i + r).min(m - 1) * lda..][..k]);
    let mut p = 0;
    #[cfg(target_arch = "x86_64")]
    if use_avx512 {
      while p + 1 < panels {
        // SAFETY: CPU has AVX-512F and both panels are in bounds.
        let (acc0, acc1) = unsafe {
          x86::tile_f32_avx512_x2(
            a,
            &b[p * stride..][..stride],
            &b[(p + 1) * stride..][..stride],
            k,
          )
        };
        let col0 = NR * p;
        let len0 = NR.min(n - col0);
        store_tile_bias(
          c,
          &acc0,
          rows.clone(),
          col0..col0 + len0,
          &bias[col0..][..len0],
          ldc,
          epilogue,
        );
        let col1 = NR * (p + 1);
        let len1 = NR.min(n - col1);
        store_tile_bias(
          c,
          &acc1,
          rows.clone(),
          col1..col1 + len1,
          &bias[col1..][..len1],
          ldc,
          epilogue,
        );
        p += 2;
      }
    }
    while p < panels {
      let acc = tile(a, &b[p * stride..][..stride], k);
      let col = NR * p;
      let len = NR.min(n - col);
      store_tile_bias(c, &acc, rows.clone(), col..col + len, &bias[col..][..len], ldc, epilogue);
      p += 1;
    }
  }
}

const ZEROS: [f32; NR] = [0.0; NR];

/// Raw pointer wrapper for threads writing disjoint regions.
pub(crate) struct Out<T = f32>(pub(crate) *mut T);

impl<T> Clone for Out<T> {
  fn clone(&self) -> Self {
    *self
  }
}

impl<T> Copy for Out<T> {}

// SAFETY: the writers' regions don't overlap.
unsafe impl<T> Send for Out<T> {}
unsafe impl<T> Sync for Out<T> {}

impl<T> Out<T> {
  #[inline]
  pub(crate) fn ptr(self) -> *mut T {
    self.0
  }

  /// # Safety
  /// The returned slice must lie inside the underlying allocation and not alias any concurrent
  /// access.
  #[inline]
  #[allow(clippy::mut_from_ref)]
  pub(crate) unsafe fn slice_mut<'a>(&self, offset: usize, len: usize) -> &'a mut [T] {
    // SAFETY: guaranteed by caller.
    unsafe { std::slice::from_raw_parts_mut(self.0.add(offset), len) }
  }
}

impl Out<f32> {
  /// `epilogue(acc + bias)` into the rows `rows` and columns `cols` of `c` (row stride `ld`),
  /// `bias` from the first of `cols`.
  ///
  /// # Safety
  ///
  /// The tile is inside `c` and no other thread touches it.
  unsafe fn store(
    self,
    acc: &[[f32; NR]; MR],
    rows: std::ops::Range<usize>,
    cols: std::ops::Range<usize>,
    ld: usize,
    bias: &[f32],
    epilogue: Epilogue,
  ) {
    for (r, acc) in rows.zip(acc) {
      // SAFETY: as the caller promises.
      let c =
        unsafe { std::slice::from_raw_parts_mut(self.0.add(r * ld + cols.start), cols.len()) };
      finish(c, &acc[..cols.len()], bias, epilogue);
    }
  }
}

/// `c = epilogue(acc + bias)`, as long as `c`.
fn finish(c: &mut [f32], acc: &[f32], bias: &[f32], epilogue: Epilogue) {
  #[cfg(target_arch = "x86_64")]
  if super::x86::avx2() {
    // SAFETY: the CPU has AVX2 and FMA.
    return unsafe { finish_avx2(c, acc, bias, epilogue) };
  }
  finish_scalar(c, acc, bias, epilogue);
}

#[inline(always)]
fn finish_scalar(c: &mut [f32], acc: &[f32], bias: &[f32], epilogue: Epilogue) {
  let v = acc.iter().zip(bias).map(|(a, b)| a + b);
  match epilogue {
    Epilogue::Bias => c.iter_mut().zip(v).for_each(|(c, v)| *c = v),
    Epilogue::Silu => c.iter_mut().zip(v).for_each(|(c, v)| *c = ops::silu(v)),
    Epilogue::Relu => c.iter_mut().zip(v).for_each(|(c, v)| *c = v.max(0.0)),
    Epilogue::Residual(alpha) => c.iter_mut().zip(v).for_each(|(c, v)| *c += alpha * v),
    Epilogue::Gelu => c.iter_mut().zip(v).for_each(|(c, v)| *c = ops::gelu(v)),
    Epilogue::GeluResidual => c.iter_mut().zip(v).for_each(|(c, v)| *c += ops::gelu(v)),
    // As the GPU's: tanh(±10) is ±1 in f32.
    Epilogue::Tanh => c.iter_mut().zip(v).for_each(|(c, v)| *c = v.clamp(-10.0, 10.0).tanh()),
    Epilogue::SwishR => c.iter_mut().zip(v).for_each(|(c, v)| *c = ops::swish_r(v)),
    Epilogue::SwishL => c.iter_mut().zip(v).for_each(|(c, v)| *c = ops::swish_l(v)),
  }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn finish_avx2(c: &mut [f32], acc: &[f32], bias: &[f32], epilogue: Epilogue) {
  finish_scalar(c, acc, bias, epilogue);
}

/// `MR` rows of `a` times a panel `b` `[k][NR]`.
fn tile(a: [&[f32]; MR], b: &[f32], k: usize) -> [[f32; NR]; MR] {
  #[cfg(target_arch = "x86_64")]
  if super::x86::avx2() {
    // SAFETY: the CPU has AVX2 and FMA.
    return unsafe { x86::tile(a, b, k) };
  }

  #[cfg(target_arch = "aarch64")]
  return neon::tile(a, b, k);
  #[allow(unreachable_code)]
  {
    let mut acc = [[0.0; NR]; MR];
    for (kk, b) in b.as_chunks::<NR>().0.iter().take(k).enumerate() {
      for (acc, a) in acc.iter_mut().zip(a) {
        for (c, b) in acc.iter_mut().zip(b) {
          *c += a[kk] * b;
        }
      }
    }

    acc
  }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
  use std::arch::x86_64::*;

  use super::{MR, NR, Q8};

  /// Rows `x` per 32 values as i16 `q` and a scale `d`: q = round(x / d), d = max|x| / 32767.
  #[target_feature(enable = "avx2,fma")]
  pub fn quantize(x: &[f32], q: &mut [i16], d: &mut [f32]) {
    let abs = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MAX));
    for ((x, q), d) in x.as_chunks::<32>().0.iter().zip(q.as_chunks_mut::<32>().0).zip(d) {
      // SAFETY: four loads of 8 of the 32 floats; two stores of 16 of the 32 i16.
      unsafe {
        let v: [__m256; 4] = std::array::from_fn(|i| _mm256_loadu_ps(x.as_ptr().add(8 * i)));
        let m = v.iter().fold(_mm256_setzero_ps(), |m, v| _mm256_max_ps(m, _mm256_and_ps(*v, abs)));
        let m = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps::<1>(m));
        let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        let max = _mm_cvtss_f32(_mm_max_ss(m, _mm_shuffle_ps::<1>(m, m)));
        *d = max / 32767.0;
        let id = _mm256_set1_ps(if max > 0.0 { 32767.0 / max } else { 0.0 });
        let i = v.map(|v| _mm256_cvtps_epi32(_mm256_mul_ps(v, id)));
        // packs interleaves 128-bit lanes: 0..4 8..12 4..8 12..16, back in order by permute.
        let lo = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi32(i[0], i[1]));
        let hi = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi32(i[2], i[3]));
        _mm256_storeu_si256(q.as_mut_ptr().cast(), lo);
        _mm256_storeu_si256(q.as_mut_ptr().add(16).cast(), hi);
      }
    }
  }

  /// Panel `p` of `w` (`n` rows) for `tile_i16`: values `[k / 2][NR][2]` (two of k per lane) and
  /// scales `[k / 32][NR]`, zeros past the last row.
  pub fn pack(w: &Q8, n: usize, p: usize, q: &mut [i16], d: &mut [f32]) {
    if NR * p + NR <= n && crate::cpu::x86::avx2() {
      // SAFETY: full 16-row panel is in bounds and CPU has AVX2.
      return unsafe { pack_full_avx2(w, NR * p, q, d) };
    }
    let k = w.k;
    for j in 0..NR {
      let row = NR * p + j;
      let lanes = q.as_chunks_mut::<{ 2 * NR }>().0.iter_mut().map(|q| &mut q[2 * j..][..2]);
      let scales = d.iter_mut().skip(j).step_by(NR);
      if row >= n {
        lanes.for_each(|l| l.fill(0));
        scales.for_each(|d| *d = 0.0);
        continue;
      }

      for (l, w) in lanes.zip(w.q[row * k..][..k].as_chunks::<2>().0) {
        l.copy_from_slice(&[w[0] as i16, w[1] as i16]);
      }

      for (d, w) in scales.zip(&w.d[row * k / 32..][..k / 32]) {
        *d = *w;
      }
    }
  }

  /// AVX2-vectorized f32 packing of a full 16-row Q8_0 panel into `[k][16]` rounded to f16
  /// (`to_half`), transposing 4 rows × 4 floats in registers for contiguous 16-byte stores.
  #[target_feature(enable = "avx2,fma")]
  pub fn pack_q8_f32_avx2(w: &Q8, row0: usize, out: &mut [f32]) {
    let k = w.k;
    let blocks = k / 32;
    let op = out.as_mut_ptr();
    let round_const = _mm_set1_epi32(0xfff);
    let one = _mm_set1_epi32(1);
    let mask = _mm_set1_epi32(0xffff_e000u32 as i32);
    let abs_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff));
    let sub_thresh = _mm_set1_ps(f32::from_bits(0x3880_0000));
    let sub_scale = _mm_set1_ps(16_777_216.0);
    let sub_inv = _mm_set1_ps(1.0 / 16_777_216.0);
    for j0 in (0..NR).step_by(4) {
      let r0 = row0 + j0;
      // SAFETY: `r0 + 3 < n`, `k` is a multiple of 32, and `out` has `k * NR` floats.
      unsafe {
        let wp = [0, 1, 2, 3].map(|j| w.q.as_ptr().add((r0 + j) * k));
        let dp = [0, 1, 2, 3].map(|j| w.d.as_ptr().add((r0 + j) * blocks));
        for blk in 0..blocks {
          let sd = [0, 1, 2, 3].map(|j| _mm_set1_ps(*dp[j].add(blk)));
          for sub in 0..8 {
            let kk = blk * 32 + sub * 4;
            let mut vf = [_mm_setzero_ps(); 4];
            for j in 0..4 {
              let raw = wp[j].add(kk).cast::<i32>().read_unaligned();
              let v = _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_cvtsi32_si128(raw))), sd[j]);
              let bi = _mm_castps_si128(v);
              let add = _mm_add_epi32(round_const, _mm_and_si128(_mm_srli_epi32::<13>(bi), one));
              let norm = _mm_castsi128_ps(_mm_and_si128(_mm_add_epi32(bi, add), mask));
              let is_sub = _mm_cmplt_ps(_mm_and_ps(v, abs_mask), sub_thresh);
              let sub_v = _mm_mul_ps(
                _mm_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm_mul_ps(
                  v, sub_scale,
                )),
                sub_inv,
              );
              vf[j] = _mm_blendv_ps(norm, sub_v, is_sub);
            }
            let t0 = _mm_unpacklo_ps(vf[0], vf[1]);
            let t1 = _mm_unpackhi_ps(vf[0], vf[1]);
            let t2 = _mm_unpacklo_ps(vf[2], vf[3]);
            let t3 = _mm_unpackhi_ps(vf[2], vf[3]);
            let r0v = _mm_movelh_ps(t0, t2);
            let r1v = _mm_movehl_ps(t2, t0);
            let r2v = _mm_movelh_ps(t1, t3);
            let r3v = _mm_movehl_ps(t3, t1);
            let base = op.add(kk * NR + j0);
            _mm_storeu_ps(base, r0v);
            _mm_storeu_ps(base.add(NR), r1v);
            _mm_storeu_ps(base.add(2 * NR), r2v);
            _mm_storeu_ps(base.add(3 * NR), r3v);
          }
        }
      }
    }
  }

  /// AVX2-vectorized packing of a full 16-row panel into `[k / 2][16][2]` i16 and `[k / 32][16]`
  /// f32 scales: transposes 4 rows × 8 i32-pairs in registers for contiguous 16-byte stores.
  #[target_feature(enable = "avx2")]
  fn pack_full_avx2(w: &Q8, row0: usize, q: &mut [i16], d: &mut [f32]) {
    let k = w.k;
    let blocks = k / 32;
    let qp = q.as_mut_ptr();
    for j0 in (0..NR).step_by(4) {
      let r0 = row0 + j0;
      // SAFETY: `r0 + 3 < n`, `k` is a multiple of 32, and `q` has `k * NR` i16s.
      unsafe {
        let wp = [0, 1, 2, 3].map(|j| w.q.as_ptr().add((r0 + j) * k));
        for kk in (0..k).step_by(16) {
          let pair0 = kk / 2;
          let v0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(wp[0].add(kk).cast()));
          let v1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(wp[1].add(kk).cast()));
          let v2 = _mm256_cvtepi8_epi16(_mm_loadu_si128(wp[2].add(kk).cast()));
          let v3 = _mm256_cvtepi8_epi16(_mm_loadu_si128(wp[3].add(kk).cast()));
          let t0 = _mm256_unpacklo_epi32(v0, v1);
          let t1 = _mm256_unpackhi_epi32(v0, v1);
          let t2 = _mm256_unpacklo_epi32(v2, v3);
          let t3 = _mm256_unpackhi_epi32(v2, v3);
          let u0 = _mm256_unpacklo_epi64(t0, t2);
          let u1 = _mm256_unpackhi_epi64(t0, t2);
          let u2 = _mm256_unpacklo_epi64(t1, t3);
          let u3 = _mm256_unpackhi_epi64(t1, t3);
          let base = qp.add(pair0 * 2 * NR + 2 * j0);
          _mm_storeu_si128(base.cast(), _mm256_castsi256_si128(u0));
          _mm_storeu_si128(base.add(2 * NR).cast(), _mm256_castsi256_si128(u1));
          _mm_storeu_si128(base.add(4 * NR).cast(), _mm256_castsi256_si128(u2));
          _mm_storeu_si128(base.add(6 * NR).cast(), _mm256_castsi256_si128(u3));
          _mm_storeu_si128(base.add(8 * NR).cast(), _mm256_extracti128_si256::<1>(u0));
          _mm_storeu_si128(base.add(10 * NR).cast(), _mm256_extracti128_si256::<1>(u1));
          _mm_storeu_si128(base.add(12 * NR).cast(), _mm256_extracti128_si256::<1>(u2));
          _mm_storeu_si128(base.add(14 * NR).cast(), _mm256_extracti128_si256::<1>(u3));
        }
        for j in 0..4 {
          let src = &w.d[(r0 + j) * blocks..][..blocks];
          for (blk, &s) in src.iter().enumerate() {
            *d.get_unchecked_mut(blk * NR + j0 + j) = s;
          }
        }
      }
    }
  }

  /// `tile_i16` and `tile_i16_evex`, the same but for the instruction.
  macro_rules! tile_i16 {
    ($(#[$doc:meta])* $name:ident, $features:literal, $dpwssd:ident) => {
      $(#[$doc])*
      #[target_feature(enable = $features)]
      pub fn $name(
        a: [&[i16]; MR],
        ad: [&[f32]; MR],
        q: &[i16],
        d: &[f32],
        k: usize,
      ) -> [[f32; NR]; MR] {
        let a = a.map(|s| &s[..k]);
        let ad = ad.map(|s| &s[..k / 32]);
        let (q, d) = (&q[..k * NR], &d[..k / 32 * NR]);
        let mut acc = [[_mm256_setzero_ps(); 2]; MR];
        for blk in 0..k / 32 {
          let mut sum = [[_mm256_setzero_si256(); 2]; MR];
          for pair in 16 * blk..16 * blk + 16 {
            // SAFETY: 32 i16 of the panel's row pair, and two i16 of each row of `a`.
            unsafe {
              let b0 = _mm256_loadu_si256(q.as_ptr().add(pair * 2 * NR).cast());
              let b1 = _mm256_loadu_si256(q.as_ptr().add(pair * 2 * NR + NR).cast());
              for (s, a) in sum.iter_mut().zip(a) {
                let v = _mm256_set1_epi32(a.as_ptr().add(2 * pair).cast::<i32>().read_unaligned());
                s[0] = $dpwssd(s[0], v, b0);
                s[1] = $dpwssd(s[1], v, b1);
              }
            }
          }

          // SAFETY: the block's 16 scales.
          let (d0, d1) = unsafe {
            let d = d.as_ptr().add(blk * NR);
            (_mm256_loadu_ps(d), _mm256_loadu_ps(d.add(8)))
          };
          for ((acc, s), ad) in acc.iter_mut().zip(sum).zip(ad) {
            let da = _mm256_set1_ps(ad[blk]);
            acc[0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s[0]), _mm256_mul_ps(da, d0), acc[0]);
            acc[1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s[1]), _mm256_mul_ps(da, d1), acc[1]);
          }
        }

        let mut out = [[0.0; NR]; MR];
        for (out, acc) in out.iter_mut().zip(acc) {
          // SAFETY: 16 floats.
          unsafe {
            _mm256_storeu_ps(out.as_mut_ptr(), acc[0]);
            _mm256_storeu_ps(out.as_mut_ptr().add(8), acc[1]);
          }
        }

        out
      }
    };
  }

  tile_i16!(
    /// `MR` rows of `quantize`d `a` with their scales `ad` times a `pack`ed panel: per 32 of k,
    /// i16 products summed exactly in i32 (AVX-VNNI), then scaled into f32.
    tile_i16,
    "avx2,fma,avxvnni",
    _mm256_dpwssd_avx_epi32
  );
  tile_i16!(
    /// `tile_i16` with AVX512-VNNI's `vpdpwssd` on 256-bit vectors: the same sums.
    tile_i16_evex,
    "avx2,fma,avx512vnni,avx512vl",
    _mm256_dpwssd_epi32
  );

  /// 512-bit AVX512-VNNI single-panel tile (`MR × 16`), bit-exact with `tile_i16_evex`.
  #[target_feature(enable = "avx512f,avx512vnni,avx512vl")]
  pub fn tile_i16_avx512(
    a: [&[i16]; MR],
    ad: [&[f32]; MR],
    q: &[i16],
    d: &[f32],
    k: usize,
  ) -> [[f32; NR]; MR] {
    let blocks = k / 32;
    let ap = a.map(|s| s[..k].as_ptr());
    let adp = ad.map(|s| s[..blocks].as_ptr());
    let (qp, dp) = (q[..k * NR].as_ptr(), d[..blocks * NR].as_ptr());
    let mut acc = [_mm512_setzero_ps(); MR];
    for blk in 0..blocks {
      let mut sum = [_mm512_setzero_si512(); MR];
      for pair in 16 * blk..16 * blk + 16 {
        // SAFETY: 32 i16 of the panel's row pair, and two i16 of each row of `a`.
        unsafe {
          let b = _mm512_loadu_si512(qp.add(pair * 2 * NR).cast());
          for r in 0..MR {
            let v = _mm512_set1_epi32(ap[r].add(2 * pair).cast::<i32>().read_unaligned());
            sum[r] = _mm512_dpwssd_epi32(sum[r], v, b);
          }
        }
      }
      // SAFETY: the block's 16 scales and `adp[r][blk]` are in bounds (`blk < blocks`).
      unsafe {
        let sd = _mm512_loadu_ps(dp.add(blk * NR));
        for r in 0..MR {
          let da = _mm512_set1_ps(*adp[r].add(blk));
          acc[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum[r]), _mm512_mul_ps(da, sd), acc[r]);
        }
      }
    }
    let mut out = [[0.0; NR]; MR];
    for (out, acc) in out.iter_mut().zip(acc) {
      // SAFETY: 16 floats.
      unsafe { _mm512_storeu_ps(out.as_mut_ptr(), acc) };
    }
    out
  }

  /// 512-bit AVX512-VNNI paired 2-panel tile (`MR × 32`), reusing `a` broadcasts across both
  /// panels while staying bit-exact with `tile_i16_evex`.
  #[target_feature(enable = "avx512f,avx512vnni,avx512vl")]
  pub fn tile_i16_avx512_x2(
    a: [&[i16]; MR],
    ad: [&[f32]; MR],
    q0: &[i16],
    d0: &[f32],
    q1: &[i16],
    d1: &[f32],
    k: usize,
  ) -> ([[f32; NR]; MR], [[f32; NR]; MR]) {
    let blocks = k / 32;
    let ap = a.map(|s| s[..k].as_ptr());
    let adp = ad.map(|s| s[..blocks].as_ptr());
    let (q0p, d0p) = (q0[..k * NR].as_ptr(), d0[..blocks * NR].as_ptr());
    let (q1p, d1p) = (q1[..k * NR].as_ptr(), d1[..blocks * NR].as_ptr());
    let mut acc0 = [_mm512_setzero_ps(); MR];
    let mut acc1 = [_mm512_setzero_ps(); MR];
    for blk in 0..blocks {
      let mut sum0 = [_mm512_setzero_si512(); MR];
      let mut sum1 = [_mm512_setzero_si512(); MR];
      for pair in 16 * blk..16 * blk + 16 {
        // SAFETY: 32 i16 per panel row pair, and two i16 of each row of `a`.
        unsafe {
          let b0 = _mm512_loadu_si512(q0p.add(pair * 2 * NR).cast());
          let b1 = _mm512_loadu_si512(q1p.add(pair * 2 * NR).cast());
          for r in 0..MR {
            let v = _mm512_set1_epi32(ap[r].add(2 * pair).cast::<i32>().read_unaligned());
            sum0[r] = _mm512_dpwssd_epi32(sum0[r], v, b0);
            sum1[r] = _mm512_dpwssd_epi32(sum1[r], v, b1);
          }
        }
      }
      // SAFETY: 16 scales per panel block and `adp[r][blk]` are in bounds (`blk < blocks`).
      unsafe {
        let sd0 = _mm512_loadu_ps(d0p.add(blk * NR));
        let sd1 = _mm512_loadu_ps(d1p.add(blk * NR));
        for r in 0..MR {
          let da = _mm512_set1_ps(*adp[r].add(blk));
          acc0[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum0[r]), _mm512_mul_ps(da, sd0), acc0[r]);
          acc1[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum1[r]), _mm512_mul_ps(da, sd1), acc1[r]);
        }
      }
    }
    let mut out0 = [[0.0; NR]; MR];
    let mut out1 = [[0.0; NR]; MR];
    for r in 0..MR {
      // SAFETY: 16 floats per row.
      unsafe {
        _mm512_storeu_ps(out0[r].as_mut_ptr(), acc0[r]);
        _mm512_storeu_ps(out1[r].as_mut_ptr(), acc1[r]);
      }
    }
    (out0, out1)
  }

  /// 512-bit AVX-512F paired 2-panel f32 tile (`MR × 32`), bit-exact with `tile`.
  #[target_feature(enable = "avx512f")]
  pub fn tile_f32_avx512_x2(
    a: [&[f32]; MR],
    b0: &[f32],
    b1: &[f32],
    k: usize,
  ) -> ([[f32; NR]; MR], [[f32; NR]; MR]) {
    let a = a.map(|a| a[..k].as_ptr());
    let (b0, b1) = (&b0[..k * NR], &b1[..k * NR]);
    let mut acc0 = [_mm512_setzero_ps(); MR];
    let mut acc1 = [_mm512_setzero_ps(); MR];
    for kk in 0..k {
      // SAFETY: 16 floats per panel row kk, and element kk of each row of `a`.
      unsafe {
        let bv0 = _mm512_loadu_ps(b0.as_ptr().add(kk * NR));
        let bv1 = _mm512_loadu_ps(b1.as_ptr().add(kk * NR));
        for r in 0..MR {
          let v = _mm512_set1_ps(*a[r].add(kk));
          acc0[r] = _mm512_fmadd_ps(v, bv0, acc0[r]);
          acc1[r] = _mm512_fmadd_ps(v, bv1, acc1[r]);
        }
      }
    }
    let mut out0 = [[0.0; NR]; MR];
    let mut out1 = [[0.0; NR]; MR];
    for r in 0..MR {
      // SAFETY: 16 floats per row.
      unsafe {
        _mm512_storeu_ps(out0[r].as_mut_ptr(), acc0[r]);
        _mm512_storeu_ps(out1[r].as_mut_ptr(), acc1[r]);
      }
    }
    (out0, out1)
  }

  #[target_feature(enable = "avx2,fma")]
  pub fn tile(a: [&[f32]; MR], b: &[f32], k: usize) -> [[f32; NR]; MR] {
    let (a, b) = (a.map(|a| a[..k].as_ptr()), &b[..k * NR]);
    let mut acc = [[_mm256_setzero_ps(); 2]; MR];
    for kk in 0..k {
      // SAFETY: 16 floats of row kk of the panel, and element kk of each row of `a`.
      unsafe {
        let b0 = _mm256_loadu_ps(b.as_ptr().add(kk * NR));
        let b1 = _mm256_loadu_ps(b.as_ptr().add(kk * NR + 8));
        for (acc, a) in acc.iter_mut().zip(a) {
          let v = _mm256_broadcast_ss(&*a.add(kk));
          acc[0] = _mm256_fmadd_ps(v, b0, acc[0]);
          acc[1] = _mm256_fmadd_ps(v, b1, acc[1]);
        }
      }
    }

    let mut out = [[0.0; NR]; MR];
    for (out, acc) in out.iter_mut().zip(acc) {
      // SAFETY: 16 floats.
      unsafe {
        _mm256_storeu_ps(out.as_mut_ptr(), acc[0]);
        _mm256_storeu_ps(out.as_mut_ptr().add(8), acc[1]);
      }
    }

    out
  }
}

#[cfg(target_arch = "aarch64")]
mod neon {
  use std::arch::aarch64::*;

  use super::{MR, NR};

  pub fn tile(a: [&[f32]; MR], b: &[f32], k: usize) -> [[f32; NR]; MR] {
    let (a, b) = (a.map(|a| a[..k].as_ptr()), &b[..k * NR]);
    // SAFETY: NEON is part of aarch64; the loads read 16 floats of row kk of the panel and element
    // kk of each row of `a`.
    unsafe {
      let mut acc = [[vdupq_n_f32(0.0); 4]; MR];
      for kk in 0..k {
        let p = b.as_ptr().add(kk * NR);
        let bv = [vld1q_f32(p), vld1q_f32(p.add(4)), vld1q_f32(p.add(8)), vld1q_f32(p.add(12))];
        for (acc, a) in acc.iter_mut().zip(a) {
          let v = vld1q_dup_f32(a.add(kk));
          for (c, b) in acc.iter_mut().zip(bv) {
            *c = vfmaq_f32(*c, b, v);
          }
        }
      }

      let mut out = [[0.0; NR]; MR];
      for (out, acc) in out.iter_mut().zip(acc) {
        for (i, v) in acc.into_iter().enumerate() {
          vst1q_f32(out.as_mut_ptr().add(4 * i), v);
        }
      }

      out
    }
  }
}

#[cfg(test)]
mod tests {
  use half::f16;

  use crate::gguf::{Gguf, Type};
  use crate::gpu::Epilogue;

  fn naive(a: &[f32], w: &[f32], k: usize) -> Vec<f32> {
    a.chunks_exact(k).flat_map(|a| w.chunks_exact(k).map(|w| crate::cpu::dot(a, w))).collect()
  }

  #[test]
  fn gemm_matches_dot() {
    // 40 rows of 64: two and a half panels; 13 rows of a: two tiles and a short one.
    let (k, n, m) = (64, 40, 13);
    let v: Vec<f32> = (0..n * k).map(|i| (i * 7919 % 31) as f32 / 8.0 - 15.0 / 8.0).collect();
    let mut q8 = Vec::new();
    for b in v.as_chunks::<32>().0 {
      q8.extend(f16::from_f32(0.125).to_le_bytes());
      q8.extend(b.map(|v| (v * 8.0) as i8 as u8));
    }

    let f32s: Vec<u8> = v.iter().flat_map(|v| v.to_le_bytes()).collect();
    let f16s: Vec<u8> = v.iter().flat_map(|v| f16::from_f32(*v).to_le_bytes()).collect();
    let a: Vec<f32> = (0..m * k).map(|i| (i * 31 % 17) as f32 / 8.0 - 1.0).collect();
    let bias: Vec<f32> = (0..n).map(|i| i as f32 / 4.0).collect();
    let want = naive(&a, &v, k);
    for (ty, bytes) in [(Type::F32, f32s), (Type::F16, f16s), (Type::Q8_0, q8)] {
      let g = Gguf::with_tensors(&[("w", &[k, n], ty, &bytes)]);
      let l = super::Linear::new(&[g.tensor("w", &[k, n]).unwrap()], bias.clone()).unwrap();
      let mut c = vec![1.0; m * n];
      super::gemm(&a, &l, &mut c, m, Epilogue::Residual(0.5));
      for (i, (c, w)) in c.iter().zip(&want).enumerate() {
        let want = 1.0 + 0.5 * (w + bias[i % n]);
        assert!((c - want).abs() <= 1e-4 * want.abs().max(1.0), "{ty:?} {i}: {c} vs {want}");
      }
    }

    // Reuse F16 thread-local scratch across a wider then narrower `k`.
    for k2 in [128usize, 64] {
      let v2: Vec<f32> = (0..n * k2).map(|i| (i * 101 % 23) as f32 / 8.0 - 1.0).collect();
      let f16_2: Vec<u8> = v2.iter().flat_map(|v| f16::from_f32(*v).to_le_bytes()).collect();
      let a2: Vec<f32> = (0..m * k2).map(|i| (i * 29 % 13) as f32 / 8.0 - 0.5).collect();
      let g = Gguf::with_tensors(&[("w", &[k2, n], Type::F16, &f16_2)]);
      let l = super::Linear::new(&[g.tensor("w", &[k2, n]).unwrap()], vec![]).unwrap();
      let mut c = vec![0.0; m * n];
      super::gemm(&a2, &l, &mut c, m, Epilogue::Bias);
      for (i, (c, w)) in c.iter().zip(naive(&a2, &v2, k2)).enumerate() {
        assert!((c - w).abs() <= 1e-4 * w.abs().max(1.0), "F16 k={k2} {i}: {c} vs {w}");
      }
    }
  }

  #[test]
  fn halves_round_as_f16() {
    // Normal and subnormal halves, both signs, below the f16 maximum.
    for b in (0x3000_0000..0x4770_0000u32).step_by(4093) {
      for x in [f32::from_bits(b), -f32::from_bits(b)] {
        assert_eq!(super::to_half(x), f16::from_f32(x).to_f32(), "{x:e}");
      }
    }
  }

  #[test]
  fn gemv_matches_dot() {
    // 70 rows of 96: Q8_0 and F32 weights, an output block and a short one.
    let (k, n) = (96, 70);
    let v: Vec<f32> = (0..n * k).map(|i| (i * 7919 % 31) as f32 / 8.0 - 15.0 / 8.0).collect();
    let mut q8 = Vec::new();
    for b in v.as_chunks::<32>().0 {
      q8.extend(f16::from_f32(0.125).to_le_bytes());
      q8.extend(b.map(|v| (v * 8.0) as i8 as u8));
    }

    let f32s: Vec<u8> = v.iter().flat_map(|v| v.to_le_bytes()).collect();
    let x: Vec<f32> = (0..k).map(|i| (i * 31 % 17) as f32 / 8.0 - 1.0).collect();
    let bias: Vec<f32> = (0..n).map(|i| i as f32 / 4.0).collect();
    let want = naive(&x, &v, k);
    for (ty, bytes) in [(Type::F32, f32s), (Type::Q8_0, q8)] {
      let g = Gguf::with_tensors(&[("w", &[k, n], ty, &bytes)]);
      let l = super::Linear::new(&[g.tensor("w", &[k, n]).unwrap()], bias.clone()).unwrap();
      let mut c = vec![0.0; n];
      super::gemv(&x, &l, &mut c, Epilogue::Gelu);
      for (i, (c, w)) in c.iter().zip(&want).enumerate() {
        let want = super::ops::gelu(w + bias[i]);
        if ty == Type::F32 {
          assert_eq!(*c, want, "{ty:?} {i}");
        } else {
          assert!((c - want).abs() <= 5e-4 * want.abs().max(1.0), "{ty:?} {i}: {c} vs {want}");
        }
      }
      let mut raw = vec![0.0; n];
      super::gemv(&x, &l, &mut raw, Epilogue::Bias);
      let want_idx = (0..n).fold(0, |best, i| if raw[i] > raw[best] { i } else { best }) as u32;
      assert_eq!(super::gemv_argmax(&x, &l), want_idx, "{ty:?} argmax");
    }
  }

  fn f32_linear(dims: &[usize], values: &[f32], bias: Vec<f32>) -> super::Linear {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let g = Gguf::with_tensors(&[("w", dims, Type::F32, &bytes)]);
    super::Linear::new(&[g.tensor("w", dims).unwrap()], bias).unwrap()
  }

  #[test]
  fn gemm_without_rows_or_summed_dimension() {
    let (k, n) = (64, 8);
    let l = f32_linear(&[k, n], &vec![1.0; k * n], vec![]);
    // m == 0: no rows, and c keeps its values.
    let mut c = vec![7.0; n];
    super::gemm(&[], &l, &mut c, 0, Epilogue::Bias);
    assert_eq!(c, vec![7.0; n]);

    // k == 0: nothing is summed, so nothing is written either.
    let l = f32_linear(&[0, n], &[], vec![1.0; n]);
    let mut c = vec![7.0; n];
    super::gemm(&[], &l, &mut c, 1, Epilogue::Bias);
    assert_eq!(c, vec![7.0; n]);
  }

  #[test]
  #[should_panic(expected = "needs 8")]
  fn gemm_short_output_panics() {
    let (k, n, m) = (32, 4, 2);
    let l = f32_linear(&[k, n], &vec![1.0; k * n], vec![]);
    let mut c = vec![0.0; m * n - 1];
    super::gemm(&vec![1.0; m * k], &l, &mut c, m, Epilogue::Bias);
  }

  #[test]
  fn linear_q8_rows_agree_with_its_width() {
    // [64, 2, 2] flattens to rows of 128 for Linear, but Q8_0's rows are 64 wide.
    let bytes = vec![0u8; 8 * 34];
    let g = Gguf::with_tensors(&[("w", &[64, 2, 2], Type::Q8_0, &bytes)]);
    let t = g.tensor("w", &[64, 2, 2]).unwrap();
    assert_eq!(super::Q8::new(&[&t]).unwrap().k, 64);
    let err = match super::Linear::new(&[t], vec![]) {
      Ok(_) => panic!("a 3D Q8_0 weight was accepted"),
      Err(err) => err.to_string(),
    };
    assert!(err.contains("Q8_0 rows are 64 wide, not 128"), "{err}");
  }

  #[test]
  fn header_only_linear_validates_without_buffers() {
    let (k, n) = (32, 2);
    let q8 = vec![0u8; 2 * 34];
    let f16s = vec![0u8; k * n * 2];
    let f32s = vec![0u8; k * n * 4];
    let g = Gguf::with_tensors(&[
      ("q8", &[k, n], Type::Q8_0, &q8),
      ("f16", &[k, n], Type::F16, &f16s),
      ("f32", &[k, n], Type::F32, &f32s),
    ])
    .without_data();
    for name in ["q8", "f16", "f32"] {
      let t = g.tensor(name, &[k, n]).unwrap();
      assert!(!t.has_data(), "{name}");
      let l = super::Linear::new(&[t], vec![0.0; n]).unwrap();
      assert_eq!((l.n, l.k), (n, k), "{name}");
      match &l.w {
        super::Weights::Q8(q) => assert_eq!((q.q.capacity(), q.d.capacity()), (0, 0), "{name}"),
        super::Weights::F16(w) => assert_eq!(w.capacity(), 0, "{name}"),
        super::Weights::F32(w) => assert_eq!(w.capacity(), 0, "{name}"),
      }
    }

    // The bias is still validated without data.
    let t = g.tensor("f32", &[k, n]).unwrap();
    assert!(super::Linear::new(&[t], vec![0.0; n - 1]).is_err());
  }

  #[test]
  fn product_of_panels() {
    // b [k][n] with n = 20 (a panel and a part), 7 of its k = 9 rows given.
    let (m, k, n, rows) = (7, 9, 20, 7);
    let a: Vec<f32> = (0..m * k).map(|i| (i % 5) as f32 - 2.0).collect();
    let b: Vec<f32> = (0..rows * n).map(|i| (i % 7) as f32 / 2.0).collect();
    let panels = super::panels(&b, n, n, k, rows, true);
    let mut c = vec![0.0; m * 32];
    super::product(&a, k, m, &panels, k, &mut c, 32);
    for i in 0..m {
      for j in 0..n {
        let want: f32 = (0..rows).map(|kk| a[i * k + kk] * b[kk * n + j]).sum();
        assert_eq!(c[i * 32 + j], want, "{i} {j}");
      }
    }
  }
}
