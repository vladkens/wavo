// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Matrix products of the encoders on the CPU: `c = epilogue(a·Wᵀ + b)` with W kept in its GGUF
//! type. W is unpacked 16 rows at a time into f32 panels `[k][16]`, and a tile of 6 rows × 16
//! columns of fused multiply-adds (AVX2+FMA, NEON, else portable) runs over the rows of `a`. A job
//! unpacks a group of panels that fits the L2 cache once and runs them over a range of rows,
//! 6 rows of `a` at a time while they are in L1; threads take jobs as they come free. W and `a`
//! are rounded to f16 first, as the GPU's GEMM rounds them (a near-tie of ivrit he-long falls on
//! the other side otherwise); products of halves are exact in f32.
//!
//! With AVX-VNNI or AVX512-VNNI on x86_64, Q8_0 weights meet rows of `a` rounded per 32 values to
//! i16 instead: products summed exactly in i32, then scaled. On aarch64 with `FEAT_DotProd`, Q8_0
//! weights meet rows of `a` quantized to exact split-byte 15-bit signed integers (`hi * 256 + lo`)
//! summed in two `sdot` passes per 32-weight block (`WAVO_KERNELS=portable` selects the f32 tile).
//! Off Apple's CPUs, which have speed to spare, aarch64 rounds the rows to i8 instead: one pass, by
//! `smmla` with `FEAT_I8MM`; a Conformer's rows and weights get one scale per row there.
//! A Conformer's rows go through VNNI as 8 bits too, by one scale per row, nearly twice as fast.
//! For the rest, on an N100 VNNI is 7–10% faster than f32 FMA, on a Zen 4 on two cores 24–28%; the
//! fixtures hold. (i8 rows change a comma, a space or a word now and then, as often for the better:
//! docs/perf.md.)

use half::f16;
use half::slice::HalfFloatSliceExt;

use super::{Q8, dot, ops, par_each, par_each_n};
use crate::error::{Result, bail};
use crate::gguf::{Tensor, Type};
use crate::gpu::Epilogue;

/// Panel width: output columns per tile.
pub const NR: usize = 16;
/// Rows of `a` per tile.
const MR: usize = 6;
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
  /// Whether `gemm` rounds with one scale per row rather than per 32 values: `Linear::by_rows`.
  #[cfg_attr(not(any(target_arch = "aarch64", target_arch = "x86_64")), allow(dead_code))]
  by_rows: bool,
}

impl Linear {
  /// The weights `ws` (ggml dims `[k, …, rows]`) stacked along the output, and their biases (empty
  /// for none).
  pub fn new(ws: &[Tensor], bias: Vec<f32>) -> Result<Self> {
    Self::load(ws, bias, false)
  }

  /// `new` for the layers of a Conformer: where `gemm` rounds to i8 (ARM but Apple's, x86 with
  /// VNNI), the rows of W and of its input get one scale each, so a tile sums a whole row before it
  /// scales. Whisper loses words to that.
  pub fn by_rows(ws: &[Tensor], bias: Vec<f32>) -> Result<Self> {
    #[cfg(target_arch = "aarch64")]
    let by_rows = neon::i8_rows() && neon::dotprod();
    #[cfg(target_arch = "x86_64")]
    let by_rows = super::x86::vnni().is_some();
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let by_rows = false;
    Self::load(ws, bias, by_rows)
  }

  fn load(ws: &[Tensor], bias: Vec<f32>, by_rows: bool) -> Result<Self> {
    let k = ws[0].len() / ws[0].dims.last().unwrap();
    let n = ws.iter().map(|w| w.dims.last().unwrap()).sum::<usize>();
    if ws.iter().any(|w| w.ty != ws[0].ty || w.len() / w.dims.last().unwrap() != k) {
      bail!("stacked weights differ in type or shape");
    }
    if !bias.is_empty() && bias.len() != n {
      bail!("linear layer {k}→{n}: bias has {} values", bias.len());
    }
    let bias = if bias.is_empty() { vec![0.0; n] } else { bias };

    let w = match ws[0].ty {
      Type::Q8_0 => {
        #[cfg_attr(not(any(target_arch = "aarch64", target_arch = "x86_64")), allow(unused_mut))]
        let mut w = Q8::new(&ws.iter().collect::<Vec<_>>())?;
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        if by_rows {
          w.scale_by_rows();
        }
        Weights::Q8(w)
      }
      Type::F16 => {
        let mut w = Vec::with_capacity(n * k);
        for t in ws {
          t.read(2 << 20, |_, piece| {
            w.extend(piece.as_chunks::<2>().0.iter().map(|b| f16::from_le_bytes(*b)));
          })?;
        }

        #[cfg(target_arch = "aarch64")]
        if k.is_multiple_of(32) && neon::i8_rows() && neon::dotprod() {
          let w = Weights::Q8(Q8::from_f16(&w, k, if by_rows { k } else { 32 }));
          return Ok(Self { n, k, w, bias, by_rows });
        }
        #[cfg(target_arch = "x86_64")]
        if k.is_multiple_of(32) && by_rows {
          return Ok(Self { n, k, w: Weights::Q8(Q8::from_f16(&w, k, k)), bias, by_rows });
        }
        Weights::F16(w)
      }
      _ => Weights::F32(ws.iter().map(|w| w.to_f32()).collect::<Result<Vec<_>>>()?.concat()),
    };
    Ok(Self { n, k, w, bias, by_rows })
  }

  /// Row `r` of W in f32.
  pub fn row(&self, r: usize) -> Vec<f32> {
    let k = self.k;
    match &self.w {
      Weights::Q8(q8) => q8.row(r),
      Weights::F16(w) => w[r * k..][..k].iter().map(|w| w.to_f32()).collect(),
      Weights::F32(w) => w[r * k..][..k].to_vec(),
    }
  }

  /// Panel `p` into `out` `[k][NR]`: rows 16p.. of W, zeros past the last.
  fn pack(&self, p: usize, out: &mut [f32]) {
    let k = self.k;
    let base = NR * p;
    if base + NR <= self.n {
      match &self.w {
        Weights::Q8(q8) => {
          let blocks = k / 32;
          pack_blocks(out, base, |blk, row, dst_row| {
            let d = q8.d[row * blocks + blk];
            let qs = &q8.q[row * k + blk * 32..][..32];
            for (dst, &q) in dst_row.iter_mut().zip(qs) {
              *dst = to_half(q as f32 * d);
            }
          });
          return;
        }
        Weights::F16(w) => {
          pack_blocks(out, base, |blk, row, dst_row| {
            w[row * k + blk * 32..][..32].convert_to_f32_slice(dst_row);
          });
          pack_tail(w, base, k, out, f16::to_f32);
          return;
        }
        Weights::F32(w) => {
          pack_blocks(out, base, |blk, row, dst_row| {
            let src = &w[row * k + blk * 32..][..32];
            for (dst, &v) in dst_row.iter_mut().zip(src) {
              *dst = to_half(v);
            }
          });
          pack_tail(w, base, k, out, to_half);
          return;
        }
      }
    }

    for j in 0..NR {
      let row = base + j;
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
          for (w, out) in w[row * k..][..k].iter().zip(out.as_chunks_mut::<NR>().0) {
            out[j] = w.to_f32();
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

#[inline(always)]
fn transpose_panel4(tmp: &[[f32; 32]; 4], out_blk: &mut [f32], g: usize) {
  for b4 in (0..32).step_by(4) {
    let r0 = [tmp[0][b4], tmp[0][b4 + 1], tmp[0][b4 + 2], tmp[0][b4 + 3]];
    let r1 = [tmp[1][b4], tmp[1][b4 + 1], tmp[1][b4 + 2], tmp[1][b4 + 3]];
    let r2 = [tmp[2][b4], tmp[2][b4 + 1], tmp[2][b4 + 2], tmp[2][b4 + 3]];
    let r3 = [tmp[3][b4], tmp[3][b4 + 1], tmp[3][b4 + 2], tmp[3][b4 + 3]];
    for t in 0..4 {
      out_blk[(b4 + t) * NR + 4 * g..][..4].copy_from_slice(&[r0[t], r1[t], r2[t], r3[t]]);
    }
  }
}

#[inline(always)]
fn pack_blocks(out: &mut [f32], base: usize, mut load: impl FnMut(usize, usize, &mut [f32; 32])) {
  for (blk, out_blk) in out.as_chunks_mut::<{ 32 * NR }>().0.iter_mut().enumerate() {
    for g in 0..4 {
      let r0 = base + 4 * g;
      let mut tmp = [[0.0f32; 32]; 4];
      for (r, dst_row) in tmp.iter_mut().enumerate() {
        load(blk, r0 + r, dst_row);
      }
      transpose_panel4(&tmp, out_blk, g);
    }
  }
}

#[inline(always)]
fn pack_tail<T: Copy>(w: &[T], base: usize, k: usize, out: &mut [f32], to_f32: impl Fn(T) -> f32) {
  let rem = (k / 32) * 32;
  if rem < k {
    for j in 0..NR {
      let row = base + j;
      for kk in rem..k {
        out[kk * NR + j] = to_f32(w[row * k + kk]);
      }
    }
  }
}

/// `c = epilogue(a·Wᵀ + b)` for `m` rows of `a` `[m][k]` into `c` `[m][n]`. Panics if `a` or `c`
/// is shorter than its required shape, or if the dimensions overflow `usize`.
pub fn gemm(a: &[f32], l: &Linear, c: &mut [f32], m: usize, epilogue: Epilogue) {
  let k = l.k;
  let Some(input_len) = m.checked_mul(k) else { panic!("GEMM input dimensions overflow") };
  let Some(output_len) = m.checked_mul(l.n) else { panic!("GEMM output dimensions overflow") };
  assert!(a.len() >= input_len, "GEMM input is too short: need {input_len}, got {}", a.len());
  assert!(c.len() >= output_len, "GEMM output is too short: need {output_len}, got {}", c.len());
  if m == 0 || l.n == 0 {
    return;
  }
  // Transformer `fc2` down-projections (`k > 2n` into `Residual(1.0)`) follow GELU with large
  // activation outliers, where per-32 i16 quantization pushes `ivrit he-long` across its
  // near-tie; leave them to the f16-rounded f32 tile while keeping Conformer `Residual(0.5)`
  // down-projections on VNNI. aarch64 keeps them at 16 bits for the same reason.
  #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
  let fc2 = k > 2 * l.n && matches!(epilogue, Epilogue::Residual(alpha) if alpha > 0.5);
  #[cfg(target_arch = "x86_64")]
  if let Weights::Q8(q8) = &l.w
    && let Some(vnni) = super::x86::vnni()
    && !fc2
  {
    // A Conformer's: rows of `a` as u8, a scale per row.
    if l.by_rows {
      let (q, d) = (&mut vec![0u8; m * k], &mut vec![0.0; m]);
      let rows = m.div_ceil(4 * super::threads());
      let parts = a[..m * k].chunks(rows * k).zip(q.chunks_mut(rows * k)).zip(d.chunks_mut(rows));
      par_each(
        parts,
        || (),
        |_, ((a, q), d)| {
          for ((a, q), d) in a.chunks(k).zip(q.chunks_mut(k)).zip(d) {
            // SAFETY: the CPU has AVX2 and FMA.
            *d = unsafe { x86::quantize_u8(a, q) };
          }
        },
      );
      let (aq, ad) = (&*q, &*d);
      let kq = k * NR;
      return jobs(
        l,
        c,
        m,
        epilogue,
        kq + 8 * NR,
        |panels| (vec![0i8; panels * kq], vec![([0i32; NR], [0.0f32; NR]); panels]),
        |(q, d), i, p| d[i] = x86::pack_i8(q8, l.n, p, &mut q[i * kq..][..kq]),
        |(q, d), i, row, last| {
          let at = |r: usize| (row + r).min(last - 1);
          let a = std::array::from_fn(|r| &aq[at(r) * k..][..k]);
          let ad = std::array::from_fn(|r| ad[at(r)]);
          let q = &q[i * kq..][..kq];
          // SAFETY: the CPU has this VNNI.
          unsafe {
            match vnni {
              super::x86::Vnni::Avx => x86::tile_i8(a, ad, q, &d[i], k),
              super::x86::Vnni::Avx512 => x86::tile_i8_evex(a, ad, q, &d[i], k),
            }
          }
        },
      );
    }
    let (q, d) = (&mut vec![0; m * k], &mut vec![0.0; m * k / 32]);
    let rows = m.div_ceil(4 * super::threads());
    let parts =
      a[..m * k].chunks(rows * k).zip(q.chunks_mut(rows * k)).zip(d.chunks_mut(rows * k / 32));
    // SAFETY: the CPU has AVX-VNNI.
    par_each(parts, || (), |_, ((a, q), d)| unsafe { x86::quantize(a, q, d) });
    let (aq, ad) = (&*q, &*d);
    let (kq, kd) = (k * NR, k / 32 * NR);
    return jobs(
      l,
      c,
      m,
      epilogue,
      2 * kq + 4 * kd,
      |panels| (vec![0; panels * kq], vec![0.0; panels * kd]),
      |(q, d), i, p| x86::pack(q8, l.n, p, &mut q[i * kq..][..kq], &mut d[i * kd..][..kd]),
      |(q, d), i, row, last| {
        let at = |r: usize| (row + r).min(last - 1);
        let a = std::array::from_fn(|r| &aq[at(r) * k..][..k]);
        let ad = std::array::from_fn(|r| &ad[at(r) * k / 32..][..k / 32]);
        let (q, d) = (&q[i * kq..][..kq], &d[i * kd..][..kd]);
        // SAFETY: the CPU has this VNNI.
        unsafe {
          match vnni {
            super::x86::Vnni::Avx => x86::tile_i16(a, ad, q, d, k),
            super::x86::Vnni::Avx512 => x86::tile_i16_evex(a, ad, q, d, k),
          }
        }
      },
    );
  }
  #[cfg(target_arch = "aarch64")]
  if let Weights::Q8(q8) = &l.w
    && neon::dotprod()
  {
    if neon::i8_rows() && !fc2 {
      return gemm_i8(a, l, q8, c, m, epilogue);
    }
    let (hi, lo, d) = (&mut vec![0i8; m * k], &mut vec![0i8; m * k], &mut vec![0.0; m * k / 32]);
    let rows = m.div_ceil(4 * super::threads()).max(1);
    let parts = a[..m * k]
      .chunks(rows * k)
      .zip(hi.chunks_mut(rows * k))
      .zip(lo.chunks_mut(rows * k))
      .zip(d.chunks_mut(rows * k / 32));
    par_each(parts, || (), |_, (((a, hi), lo), d)| neon::quantize(a, hi, lo, d));
    let (ahi, alo, ad) = (&*hi, &*lo, &*d);
    let (kq, kd) = (k * NR, k / 32 * NR);
    return jobs(
      l,
      c,
      m,
      epilogue,
      kq + 4 * kd,
      |panels| (vec![0i8; panels * kq], vec![0.0; panels * kd]),
      |(q, d), i, p| neon::pack(q8, l.n, p, &mut q[i * kq..][..kq], &mut d[i * kd..][..kd]),
      |(q, d), i, row, last| {
        let at = |r: usize| (row + r).min(last - 1);
        let ahi = std::array::from_fn(|r| &ahi[at(r) * k..][..k]);
        let alo = std::array::from_fn(|r| &alo[at(r) * k..][..k]);
        let ad = std::array::from_fn(|r| &ad[at(r) * k / 32..][..k / 32]);
        let (q, d) = (&q[i * kq..][..kq], &d[i * kd..][..kd]);
        // SAFETY: `neon::dotprod()` checked `is_aarch64_feature_detected!("dotprod")`.
        unsafe { neon::tile_i16(ahi, alo, ad, q, d, k) }
      },
    );
  }
  let len = m * k;
  let a: Vec<f32> = if len >= 65_536 {
    let mut dst = vec![0.0; len];
    let chunk = len.div_ceil(super::threads()).max(16_384);
    par_each(
      dst.chunks_mut(chunk).zip(a[..len].chunks(chunk)),
      || (),
      |_, (dst, src)| {
        for (d, &x) in dst.iter_mut().zip(src) {
          *d = to_half(x);
        }
      },
    );
    dst
  } else {
    a[..len].iter().map(|&x| to_half(x)).collect()
  };
  let kb = k * NR;
  jobs(
    l,
    c,
    m,
    epilogue,
    4 * kb,
    |panels| vec![0.0; panels * kb],
    |b, i, p| l.pack(p, &mut b[i * kb..][..kb]),
    |b, i, row, last| {
      tile(std::array::from_fn(|r| &a[(row + r).min(last - 1) * k..][..k]), &b[i * kb..][..kb], k)
    },
  );
}

/// `gemm` over Q8_0 weights with the rows of `a` rounded to i8, per 32 values or by rows. The CPU
/// has `FEAT_DotProd`.
#[cfg(target_arch = "aarch64")]
fn gemm_i8(a: &[f32], l: &Linear, w: &Q8, c: &mut [f32], m: usize, epilogue: Epilogue) {
  let k = l.k;
  let (q, d) = (&mut vec![0i8; m * k], &mut vec![0.0; m * k / 32]);
  let rows = m.div_ceil(4 * super::threads());
  let parts =
    a[..m * k].chunks(rows * k).zip(q.chunks_mut(rows * k)).zip(d.chunks_mut(rows * k / 32));
  let per = if l.by_rows { k } else { 32 };
  par_each(parts, || (), |_, ((a, q), d)| neon::quantize_i8(a, q, d, per));
  let (aq, ad) = (&*q, &*d);
  let (kq, kd) = (k * NR, k / 32 * NR);
  let i8mm = neon::i8mm();
  jobs(
    l,
    c,
    m,
    epilogue,
    kq + 4 * kd,
    |panels| (vec![0i8; panels * kq], vec![0.0; panels * kd]),
    |(q, d), i, p| {
      let (q, d) = (&mut q[i * kq..][..kq], &mut d[i * kd..][..kd]);
      if i8mm { neon::pack_i8mm(w, l.n, p, q, d) } else { neon::pack(w, l.n, p, q, d) }
    },
    |(q, d), i, row, last| {
      let at = |r: usize| (row + r).min(last - 1);
      let a = std::array::from_fn(|r| &aq[at(r) * k..][..k]);
      let ad = std::array::from_fn(|r| &ad[at(r) * k / 32..][..k / 32]);
      let (q, d) = (&q[i * kq..][..kq], &d[i * kd..][..kd]);
      // SAFETY: the caller checked for `dotprod`, and `neon::i8mm()` for `i8mm`.
      unsafe {
        match (i8mm, l.by_rows) {
          (true, true) => neon::tile_i8mm::<true>(a, ad, q, d, k),
          (true, false) => neon::tile_i8mm::<false>(a, ad, q, d, k),
          (false, true) => neon::tile_i8::<true>(a, ad, q, d, k),
          (false, false) => neon::tile_i8::<false>(a, ad, q, d, k),
        }
      }
    },
  );
}

/// `c = epilogue(x·Wᵀ + b)` for one row `x` `[k]` into `c` `[n]`, in f32 as the GPU's `gemv`:
/// blocks of rows on performance cores when there is enough work for them. Panics if `x` or `c`
/// is shorter than its required shape.
pub fn gemv(x: &[f32], l: &Linear, c: &mut [f32], epilogue: Epilogue) {
  let k = l.k;
  assert_eq!(x.len(), k, "GEMV input must have {k} values, got {}", x.len());
  assert!(c.len() >= l.n, "GEMV output is too short: need {}, got {}", l.n, c.len());
  if l.n == 0 {
    return;
  }
  let workers = super::p_cores();
  // Fine-grained blocks (at least 64 rows and 2^17 multiply-adds) so small layers stay on few
  // threads while large vocab heads still load-balance dynamically across workers.
  let rows = ((1 << 17) / k).max(64).next_multiple_of(4);
  par_each_n(
    workers,
    c[..l.n].chunks_mut(rows).enumerate(),
    || (vec![0.0; rows], vec![0.0; k]),
    |(acc, wide), (i, c)| {
      let (r0, acc) = (i * rows, &mut acc[..c.len()]);
      match &l.w {
        Weights::Q8(q8) => q8.rows(r0, x, acc),
        Weights::F16(w) => {
          for (a, w) in acc.iter_mut().zip(w[r0 * k..].chunks_exact(k)) {
            w.convert_to_f32_slice(wide);
            *a = dot(wide, x);
          }
        }
        Weights::F32(w) => {
          for (a, w) in acc.iter_mut().zip(w[r0 * k..].chunks_exact(k)) {
            *a = dot(w, x);
          }
        }
      }

      finish(c, acc, &l.bias[r0..], epilogue);
    },
  );
}

/// `x` rounded to the nearest f16 (ties to even), as the GPU's `to_half`: subnormal halves are
/// multiples of 2⁻²⁴, and values past the f16 range keep their exponent rather than become inf.
#[inline]
fn to_half(x: f32) -> f32 {
  let b = x.to_bits();
  let normal = f32::from_bits(b.wrapping_add(0xfff + ((b >> 13) & 1)) & 0xffff_e000);
  // For |x| < 2⁻¹⁴, |x|·2²⁴ < 1024; adding and subtracting 2²³ rounds ties-to-even in plain
  // IEEE-754 arithmetic with no libm `rintf` call on baseline x86_64.
  let ax = x.abs();
  let sub = (((ax * 16_777_216.0 + 8_388_608.0) - 8_388_608.0) * (1.0 / 16_777_216.0)).copysign(x);
  if ax < f32::from_bits(0x3880_0000) { sub } else { normal }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PackedGroup {
  Empty,
  Group(usize),
}

struct PanelCache<S> {
  packed: PackedGroup,
  buf: S,
}

impl<S> PanelCache<S> {
  fn new(buf: S) -> Self {
    Self { packed: PackedGroup::Empty, buf }
  }

  fn load(
    &mut self,
    group: usize,
    panels: std::ops::Range<usize>,
    pack: &impl Fn(&mut S, usize, usize),
  ) -> &S {
    if self.packed != PackedGroup::Group(group) {
      for (i, p) in panels.enumerate() {
        pack(&mut self.buf, i, p);
      }
      self.packed = PackedGroup::Group(group);
    }
    &self.buf
  }
}

/// Runs a GEMM's jobs over `l`'s panels of `bytes` each: a job packs a group of panels that fits
/// the L2 cache into its `scratch` (made for so many panels) with `pack(scratch, index in the
/// group, panel)`, then takes `tile(scratch, index in the group, first row, end of its rows)` over
/// a range of rows, `MR` rows at a time.
#[allow(clippy::too_many_arguments)]
fn jobs<S>(
  l: &Linear,
  c: &mut [f32],
  m: usize,
  epilogue: Epilogue,
  bytes: usize,
  scratch: impl Fn(usize) -> S + Sync,
  pack: impl Fn(&mut S, usize, usize) + Sync,
  tile: impl Fn(&S, usize, usize, usize) -> [[f32; NR]; MR] + Sync,
) {
  let n = l.n;
  let Some(output_len) = m.checked_mul(n) else { panic!("GEMM output dimensions overflow") };
  assert!(c.len() >= output_len, "GEMM output is too short: need {output_len}, got {}", c.len());
  if m == 0 || n == 0 {
    return;
  }
  let panels = n.div_ceil(NR);
  let per_group = (GROUP / bytes).min(panels.div_ceil(4 * super::threads())).clamp(1, panels);
  let groups = panels.div_ceil(per_group);
  // Enough jobs to keep the threads busy to the end, each over at least 8 tiles of rows.
  let splits = (4 * super::threads()).div_ceil(groups).min(m.div_ceil(8 * MR)).max(1);
  let rows = m.div_ceil(splits).next_multiple_of(MR);
  let c = Out(c.as_mut_ptr());
  par_each(
    0..groups * splits,
    || PanelCache::new(scratch(per_group)),
    |cache, job| {
      let (g, s) = (job / splits, job % splits);
      let ps = g * per_group..((g + 1) * per_group).min(panels);
      let buf = cache.load(g, ps.clone(), &pack);

      let (r0, r1) = (s * rows, ((s + 1) * rows).min(m));
      for row in (r0..r1).step_by(MR) {
        for (i, p) in ps.clone().enumerate() {
          let acc = tile(buf, i, row, r1);
          let cols = NR * p..(NR * p + NR).min(n);
          // SAFETY: jobs write disjoint tiles of `c`, rows r0..r1 of their panels' columns.
          unsafe {
            c.store(&acc, row..(row + MR).min(r1), cols.clone(), n, &l.bias[cols], epilogue)
          };
        }
      }
    },
  );
}

/// The panels `[k][NR]` of `b`, a matrix `[n][k]` (row stride `ld`) or with `transposed`
/// `[k][n]`, for `product`: zeros past n, and past the rows of `b` up to `k`.
pub fn panels(b: &[f32], ld: usize, n: usize, k: usize, rows: usize, transposed: bool) -> Vec<f32> {
  let mut out = vec![0.0; n.div_ceil(NR) * k * NR];
  if transposed {
    for (p, out) in out.chunks_exact_mut(k * NR).enumerate() {
      let col0 = NR * p;
      let w = NR.min(n - col0);
      for (kk, dst) in out.as_chunks_mut::<NR>().0.iter_mut().take(rows).enumerate() {
        dst[..w].copy_from_slice(&b[kk * ld + col0..][..w]);
      }
    }
    return out;
  }

  for (p, out) in out.chunks_exact_mut(k * NR).enumerate() {
    let col0 = NR * p;
    let w = NR.min(n - col0);
    let g4 = w / 4;
    let rows4 = rows / 4 * 4;
    for g in 0..g4 {
      let r0 = col0 + 4 * g;
      let s0 = &b[r0 * ld..][..rows];
      let s1 = &b[(r0 + 1) * ld..][..rows];
      let s2 = &b[(r0 + 2) * ld..][..rows];
      let s3 = &b[(r0 + 3) * ld..][..rows];
      for kk in (0..rows4).step_by(4) {
        let a0 = [s0[kk], s0[kk + 1], s0[kk + 2], s0[kk + 3]];
        let a1 = [s1[kk], s1[kk + 1], s1[kk + 2], s1[kk + 3]];
        let a2 = [s2[kk], s2[kk + 1], s2[kk + 2], s2[kk + 3]];
        let a3 = [s3[kk], s3[kk + 1], s3[kk + 2], s3[kk + 3]];
        for t in 0..4 {
          out[(kk + t) * NR + 4 * g..][..4].copy_from_slice(&[a0[t], a1[t], a2[t], a3[t]]);
        }
      }
      for kk in rows4..rows {
        out[kk * NR + 4 * g..][..4].copy_from_slice(&[s0[kk], s1[kk], s2[kk], s3[kk]]);
      }
    }
    for j in g4 * 4..w {
      let src = &b[(col0 + j) * ld..][..rows];
      for (kk, &v) in src.iter().enumerate() {
        out[kk * NR + j] = v;
      }
    }
  }

  out
}

/// `c = a·b` for `m` rows of `a` (row stride `lda`, `k` long) and `b` as `panels`, on this
/// thread: all the panels' columns of `c` (row stride `ldc`, at least as wide).
pub fn product(a: &[f32], lda: usize, m: usize, b: &[f32], k: usize, c: &mut [f32], ldc: usize) {
  assert!(b.len() / k <= ldc && c.len() >= (m - 1) * ldc + b.len() / k);
  let out = Out(c.as_mut_ptr());
  for i in (0..m).step_by(MR) {
    let a = std::array::from_fn(|r| &a[(i + r).min(m - 1) * lda..][..k]);
    for (p, b) in b.chunks_exact(k * NR).enumerate() {
      let acc = tile(a, b, k);
      // SAFETY: rows below m of `c`, columns below the panels' width ≤ ldc (asserted).
      unsafe {
        out.store(&acc, i..(i + MR).min(m), NR * p..NR * p + NR, ldc, &ZEROS, Epilogue::Bias)
      };
    }
  }
}

const ZEROS: [f32; NR] = [0.0; NR];

/// `c` for threads writing disjoint tiles.
#[derive(Clone, Copy)]
struct Out(*mut f32);

// SAFETY: the writers' tiles don't overlap.
unsafe impl Send for Out {}
unsafe impl Sync for Out {}

impl Out {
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
    let w = cols.len();
    if w == NR {
      let bias: &[f32; NR] = bias[..NR].try_into().unwrap();
      for (r, acc) in rows.zip(acc) {
        // SAFETY: as the caller promises, `cols.len() == NR`.
        let c: &mut [f32; NR] =
          unsafe { &mut *self.0.add(r * ld + cols.start).cast::<[f32; NR]>() };
        finish(c, acc, bias, epilogue);
      }
      return;
    }
    for (r, acc) in rows.zip(acc) {
      // SAFETY: as the caller promises.
      let c = unsafe { std::slice::from_raw_parts_mut(self.0.add(r * ld + cols.start), w) };
      finish_tail(c, &acc[..w], bias, epilogue);
    }
  }
}

/// `c = epilogue(acc + bias)`, as long as `c`.
#[inline(always)]
fn finish(c: &mut [f32], acc: &[f32], bias: &[f32], epilogue: Epilogue) {
  let v = acc.iter().zip(bias).map(|(a, b)| a + b);
  match epilogue {
    Epilogue::Bias => c.iter_mut().zip(v).for_each(|(c, v)| *c = v),
    Epilogue::Silu => c.iter_mut().zip(v).for_each(|(c, v)| *c = ops::silu(v)),
    Epilogue::Relu => c.iter_mut().zip(v).for_each(|(c, v)| *c = v.max(0.0)),
    Epilogue::Residual(alpha) => c.iter_mut().zip(v).for_each(|(c, v)| *c = ops::fma(alpha, v, *c)),
    Epilogue::Gelu => c.iter_mut().zip(v).for_each(|(c, v)| *c = ops::gelu(v)),
    Epilogue::GeluResidual => c.iter_mut().zip(v).for_each(|(c, v)| *c += ops::gelu(v)),
    // As the GPU's: tanh(±10) is ±1 in f32.
    Epilogue::Tanh => c.iter_mut().zip(v).for_each(|(c, v)| *c = v.clamp(-10.0, 10.0).tanh()),
    Epilogue::SwishR => c.iter_mut().zip(v).for_each(|(c, v)| *c = ops::swish_r(v)),
    Epilogue::SwishL => c.iter_mut().zip(v).for_each(|(c, v)| *c = ops::swish_l(v)),
  }
}

#[inline(never)]
fn finish_tail(c: &mut [f32], acc: &[f32], bias: &[f32], epilogue: Epilogue) {
  finish(c, acc, bias, epilogue);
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
pub mod x86 {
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
  /// scales `[k / 32][NR]`, zeros past the last row. Packed one 32-weight block at a time so each
  /// 1 KiB block stays L1-resident across all `NR` rows.
  pub fn pack(w: &Q8, n: usize, p: usize, q: &mut [i16], d: &mut [f32]) {
    let k = w.k;
    let blocks = k / 32;
    let row0 = NR * p;
    let valid = NR.min(n.saturating_sub(row0));
    if valid < NR {
      q.fill(0);
      d.fill(0.0);
    }
    for (blk, (qb, db)) in
      q.as_chunks_mut::<{ 16 * 2 * NR }>().0.iter_mut().zip(d.as_chunks_mut::<NR>().0).enumerate()
    {
      let k0 = blk * 32;
      for j in 0..valid {
        let row = row0 + j;
        let src = &w.q[row * k + k0..][..32];
        for (t, dst) in qb.as_chunks_mut::<{ 2 * NR }>().0.iter_mut().enumerate() {
          dst[2 * j] = src[2 * t] as i16;
          dst[2 * j + 1] = src[2 * t + 1] as i16;
        }
        db[j] = w.d[row * blocks + blk];
      }
    }
  }

  /// `x` as i8 `q` with one scale `per` so many values (a multiple of 32), repeated in `d` for each
  /// 32 of them, as `neon::quantize_i8`. The CPU has a VNNI.
  pub fn quantize_i8(x: &[f32], q: &mut [i8], d: &mut [f32], per: usize) {
    let mut u = vec![0; per];
    for ((x, q), d) in x.chunks(per).zip(q.chunks_mut(per)).zip(d.chunks_mut(per / 32)) {
      // SAFETY: a CPU with a VNNI has AVX2 and FMA.
      d.fill(unsafe { quantize_u8(x, &mut u) });
      q.iter_mut().zip(&u).for_each(|(q, u)| *q = (u ^ 0x80) as i8);
    }
  }

  /// A row as u8 `q = round(x / d) + 128` and its scale d = max|x| / 127.
  #[target_feature(enable = "avx2,fma")]
  pub fn quantize_u8(x: &[f32], q: &mut [u8]) -> f32 {
    let abs = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MAX));
    let mut m = _mm256_setzero_ps();
    for x in x.as_chunks::<8>().0 {
      // SAFETY: 8 floats.
      m = _mm256_max_ps(m, _mm256_and_ps(unsafe { _mm256_loadu_ps(x.as_ptr()) }, abs));
    }
    let m = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps::<1>(m));
    let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    let max = _mm_cvtss_f32(_mm_max_ss(m, _mm_shuffle_ps::<1>(m, m)));
    let id = _mm256_set1_ps(if max > 0.0 { 127.0 / max } else { 0.0 });
    let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (x, q) in x.as_chunks::<32>().0.iter().zip(q.as_chunks_mut::<32>().0) {
      // SAFETY: four loads of 8 of the 32 floats, a store of 32 bytes.
      unsafe {
        let v: [__m256i; 4] = std::array::from_fn(|i| {
          _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x.as_ptr().add(8 * i)), id))
        });
        let b = _mm256_packs_epi16(_mm256_packs_epi32(v[0], v[1]), _mm256_packs_epi32(v[2], v[3]));
        let b = _mm256_xor_si256(_mm256_permutevar8x32_epi32(b, order), _mm256_set1_epi8(-128));
        _mm256_storeu_si256(q.as_mut_ptr().cast(), b);
      }
    }
    max / 127.0
  }

  /// Panel `p` for `tile_i8`: `[k / 4][NR][4]`, the -128 · sum of each column, and its scales.
  pub fn pack_i8(w: &Q8, n: usize, p: usize, q: &mut [i8]) -> ([i32; NR], [f32; NR]) {
    let k = w.k;
    let row0 = NR * p;
    let valid = NR.min(n.saturating_sub(row0));
    if valid < NR {
      q.fill(0);
    }
    let (mut comp, mut d) = ([0; NR], [0.0; NR]);
    for j in 0..valid {
      d[j] = w.d[(row0 + j) * k / 32];
    }
    for (blk, qb) in q.as_chunks_mut::<{ 32 * NR }>().0.iter_mut().enumerate() {
      for j in 0..valid {
        let src = &w.q[(row0 + j) * k + blk * 32..][..32];
        comp[j] -= 128 * src.iter().map(|&v| v as i32).sum::<i32>();
        for (g, s) in src.as_chunks::<4>().0.iter().enumerate() {
          qb[g * 64 + j * 4..][..4].copy_from_slice(s);
        }
      }
    }
    (comp, d)
  }

  /// `MR` rows of `quantize_u8`d `a` with their scales `ad` times a `pack_i8`ed panel: `vpdpbusd`
  /// takes u8 by i8, so each sum starts at what the 128 added to `a` adds to it, negated.
  macro_rules! tile_i8 {
    ($name:ident, $features:literal, $dpbusd:ident) => {
      #[target_feature(enable = $features)]
      pub fn $name(
        a: [&[u8]; MR],
        ad: [f32; MR],
        q: &[i8],
        (comp, d): &([i32; NR], [f32; NR]),
        k: usize,
      ) -> [[f32; NR]; MR] {
        let q = &q[..k * NR];
        let a = a.map(|a| a[..k].as_ptr());
        let mut out = [[0.0; NR]; MR];
        // SAFETY: 64 bytes of the panel and 4 of each row of `a` per step below k / 4.
        unsafe {
          let c = [comp.as_ptr(), comp.as_ptr().add(8)].map(|c| _mm256_loadu_si256(c.cast()));
          let mut sum = [c; MR];
          for g in 0..k / 4 {
            let b0 = _mm256_loadu_si256(q.as_ptr().add(g * 64).cast());
            let b1 = _mm256_loadu_si256(q.as_ptr().add(g * 64 + 32).cast());
            for (s, a) in sum.iter_mut().zip(a) {
              let v = _mm256_set1_epi32(a.add(4 * g).cast::<i32>().read_unaligned());
              s[0] = $dpbusd(s[0], v, b0);
              s[1] = $dpbusd(s[1], v, b1);
            }
          }
          for ((out, s), ad) in out.iter_mut().zip(sum).zip(ad) {
            let da = _mm256_set1_ps(ad);
            for i in 0..2 {
              let d = _mm256_mul_ps(da, _mm256_loadu_ps(d.as_ptr().add(8 * i)));
              let v = _mm256_mul_ps(_mm256_cvtepi32_ps(s[i]), d);
              _mm256_storeu_ps(out.as_mut_ptr().add(8 * i), v);
            }
          }
        }
        out
      }
    };
  }
  tile_i8!(tile_i8, "avx2,fma,avxvnni", _mm256_dpbusd_avx_epi32);
  tile_i8!(tile_i8_evex, "avx2,fma,avx512vnni,avx512vl", _mm256_dpbusd_epi32);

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
pub mod neon {
  use std::arch::aarch64::*;
  use std::sync::OnceLock;

  use super::{MR, NR, Q8, to_half};

  /// Whether this ARM64 CPU supports `sdot` (`FEAT_DotProd`), unless `WAVO_KERNELS=portable`
  /// asks for the f32 NEON tile.
  pub fn dotprod() -> bool {
    static DOTPROD: OnceLock<bool> = OnceLock::new();
    *DOTPROD.get_or_init(|| {
      std::arch::is_aarch64_feature_detected!("dotprod")
        && std::env::var_os("WAVO_KERNELS").is_none_or(|v| v != "portable")
    })
  }

  /// Whether rows of `a` are rounded to i8: everywhere but on Apple's CPUs, which stay exact.
  pub fn i8_rows() -> bool {
    cfg!(not(target_vendor = "apple"))
  }

  /// Whether this ARM64 CPU supports `smmla` (`FEAT_I8MM`).
  pub fn i8mm() -> bool {
    std::arch::is_aarch64_feature_detected!("i8mm")
  }

  /// Rows `x` per 32 values as exact 16-bit signed integers `q = hi * 256 + lo` (`hi` in
  /// `-127..=127`, `lo` in `-128..=127`) and scale `d = max|x| / 32639`.
  pub fn quantize(x: &[f32], hi: &mut [i8], lo: &mut [i8], d: &mut [f32]) {
    for (((x, hi), lo), d) in x
      .as_chunks::<32>()
      .0
      .iter()
      .zip(hi.as_chunks_mut::<32>().0)
      .zip(lo.as_chunks_mut::<32>().0)
      .zip(d)
    {
      let mut hx = [0.0f32; 32];
      for (dst, &v) in hx.iter_mut().zip(x) {
        *dst = to_half(v);
      }
      // SAFETY: NEON is part of aarch64; `hx`, `hi`, and `lo` each hold 32 elements.
      unsafe {
        let c128 = vdupq_n_s32(128);
        let xp = hx.as_ptr();
        let v = [
          vld1q_f32(xp),
          vld1q_f32(xp.add(4)),
          vld1q_f32(xp.add(8)),
          vld1q_f32(xp.add(12)),
          vld1q_f32(xp.add(16)),
          vld1q_f32(xp.add(20)),
          vld1q_f32(xp.add(24)),
          vld1q_f32(xp.add(28)),
        ];
        let m0 = vmaxq_f32(
          vmaxq_f32(vabsq_f32(v[0]), vabsq_f32(v[1])),
          vmaxq_f32(vabsq_f32(v[2]), vabsq_f32(v[3])),
        );
        let m1 = vmaxq_f32(
          vmaxq_f32(vabsq_f32(v[4]), vabsq_f32(v[5])),
          vmaxq_f32(vabsq_f32(v[6]), vabsq_f32(v[7])),
        );
        let max = vmaxvq_f32(vmaxq_f32(m0, m1));
        *d = max / 32639.0;
        let inv = if max > 0.0 { 32639.0 / max } else { 0.0 };
        for half in 0..2 {
          let mut hs = [vdup_n_s16(0); 4];
          let mut ls = [vdup_n_s16(0); 4];
          for j in 0..4 {
            let q = vcvtnq_s32_f32(vmulq_n_f32(v[half * 4 + j], inv));
            let h = vshrq_n_s32::<8>(vaddq_s32(q, c128));
            let l = vsubq_s32(q, vshlq_n_s32::<8>(h));
            hs[j] = vqmovn_s32(h);
            ls[j] = vqmovn_s32(l);
          }
          let h8 = vcombine_s8(
            vqmovn_s16(vcombine_s16(hs[0], hs[1])),
            vqmovn_s16(vcombine_s16(hs[2], hs[3])),
          );
          let l8 = vcombine_s8(
            vqmovn_s16(vcombine_s16(ls[0], ls[1])),
            vqmovn_s16(vcombine_s16(ls[2], ls[3])),
          );
          vst1q_s8(hi.as_mut_ptr().add(half * 16), h8);
          vst1q_s8(lo.as_mut_ptr().add(half * 16), l8);
        }
      }
    }
  }

  /// `x` as i8 `q` with one scale `per` so many values (a multiple of 32), repeated in `d` for each
  /// 32 of them: q = round(x / d), d = max|x| / 127.
  pub fn quantize_i8(x: &[f32], q: &mut [i8], d: &mut [f32], per: usize) {
    for ((x, q), d) in x.chunks(per).zip(q.chunks_mut(per)).zip(d.chunks_mut(per / 32)) {
      let (x, q) = (x.as_chunks::<16>().0, q.as_chunks_mut::<16>().0);
      // SAFETY: NEON is part of aarch64; four loads of 4 of the 16 floats, a store of 16 i8.
      unsafe {
        let load = |x: &[f32; 16]| -> [float32x4_t; 4] {
          std::array::from_fn(|i| vld1q_f32(x.as_ptr().add(4 * i)))
        };
        let mut max = [vdupq_n_f32(0.0); 4];
        for x in x {
          let v = load(x);
          max = std::array::from_fn(|i| vmaxq_f32(max[i], vabsq_f32(v[i])));
        }
        let max = vmaxvq_f32(vmaxq_f32(vmaxq_f32(max[0], max[1]), vmaxq_f32(max[2], max[3])));
        d.fill(max / 127.0);
        let inv = if max > 0.0 { 127.0 / max } else { 0.0 };
        for (x, q) in x.iter().zip(q) {
          let i = load(x).map(|v| vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v, inv))));
          let lo = vqmovn_s16(vcombine_s16(i[0], i[1]));
          let hi = vqmovn_s16(vcombine_s16(i[2], i[3]));
          vst1q_s8(q.as_mut_ptr(), vcombine_s8(lo, hi));
        }
      }
    }
  }

  /// Panel `p` of `w` (`n` rows) for `tile_i16` and `tile_i8`: values `[k / 4][NR][4]` (four of `k`
  /// per lane) and scales `[k / 32][NR]`, zeros past the last row.
  pub fn pack(w: &Q8, n: usize, p: usize, q: &mut [i8], d: &mut [f32]) {
    let k = w.k;
    let blocks = k / 32;
    let base = NR * p;
    let valid = NR.min(n.saturating_sub(base));
    if valid < NR {
      q.fill(0);
      d.fill(0.0);
    }
    for blk in 0..blocks {
      let d_out = &mut d[blk * NR..][..NR];
      let q_out = &mut q[blk * 32 * NR..][..32 * NR];
      for j in 0..valid {
        let row = base + j;
        d_out[j] = w.d[row * blocks + blk];
        let src = &w.q[row * k + blk * 32..][..32];
        for (g, src4) in src.as_chunks::<4>().0.iter().enumerate() {
          q_out[g * 64 + j * 4..][..4].copy_from_slice(src4);
        }
      }
    }
  }

  /// 3×`NR` `sdot` sub-tile over `blocks` 32-element blocks: split bytes, or with `LO` false only
  /// `ahi`, as whole values.
  ///
  /// # Safety
  /// Requires aarch64 `dotprod` support. Each pointer in `ahi` and `alo` must be valid for reads of
  /// `blocks * 32` elements, each pointer in `ad` for `blocks` elements, `q` for `blocks * 512`
  /// elements, and `d` for `blocks * NR` elements.
  #[target_feature(enable = "dotprod")]
  unsafe fn tile3<const LO: bool, const ROWS: bool>(
    ahi: [*const i8; 3],
    alo: [*const i8; 3],
    ad: [*const f32; 3],
    q: *const i8,
    d: *const f32,
    blocks: usize,
  ) -> [[f32; NR]; 3] {
    macro_rules! sdot {
      ($acc:expr, $b:expr, $a:expr, $lane:literal) => {{
        let mut acc = $acc;
        std::arch::asm!(
          concat!("sdot {acc:v}.4s, {b:v}.16b, {a:v}.4b[", stringify!($lane), "]"),
          acc = inout(vreg) acc,
          b = in(vreg) $b,
          a = in(vreg_low16) $a,
          options(pure, nomem, nostack),
        );
        acc
      }};
    }
    macro_rules! pass {
      ($sum:expr, $ap:expr, $qblk:expr, $off:expr) => {
        for half in 0..2 {
          let av = [
            vld1q_s8($ap[0].add($off + half * 16)),
            vld1q_s8($ap[1].add($off + half * 16)),
            vld1q_s8($ap[2].add($off + half * 16)),
          ];
          macro_rules! lane {
            ($l:literal) => {
              let qp = $qblk.add((half * 4 + $l) * 64);
              let b0 = vld1q_s8(qp);
              let b1 = vld1q_s8(qp.add(16));
              let b2 = vld1q_s8(qp.add(32));
              let b3 = vld1q_s8(qp.add(48));
              for r in 0..3 {
                $sum[r][0] = sdot!($sum[r][0], b0, av[r], $l);
                $sum[r][1] = sdot!($sum[r][1], b1, av[r], $l);
                $sum[r][2] = sdot!($sum[r][2], b2, av[r], $l);
                $sum[r][3] = sdot!($sum[r][3], b3, av[r], $l);
              }
            };
          }
          lane!(0);
          lane!(1);
          lane!(2);
          lane!(3);
        }
      };
    }

    // SAFETY: caller ensures `ahi`, `alo`, `ad`, `q`, `d` cover `blocks` 32-element blocks and
    // `dotprod` is enabled.
    unsafe {
      let mut acc = [[vdupq_n_f32(0.0); 4]; 3];
      let mut sum = [[vdupq_n_s32(0); 4]; 3];
      for blk in 0..blocks {
        if !ROWS {
          sum = [[vdupq_n_s32(0); 4]; 3];
        }
        let qblk = q.add(blk * 512);
        let off = blk * 32;
        pass!(sum, ahi, qblk, off);
        if LO {
          for v in sum.as_flattened_mut() {
            *v = vshlq_n_s32::<8>(*v);
          }
          pass!(sum, alo, qblk, off);
        }
        if ROWS && blk + 1 < blocks {
          continue;
        }
        let dp = d.add(blk * NR);
        let dv = [vld1q_f32(dp), vld1q_f32(dp.add(4)), vld1q_f32(dp.add(8)), vld1q_f32(dp.add(12))];
        for r in 0..3 {
          let da = vdupq_n_f32(*ad[r].add(blk));
          for c in 0..4 {
            acc[r][c] = vfmaq_f32(acc[r][c], vcvtq_f32_s32(sum[r][c]), vmulq_f32(da, dv[c]));
          }
        }
      }

      let mut out = [[0.0; NR]; 3];
      for (out, acc) in out.iter_mut().zip(acc) {
        for (i, v) in acc.into_iter().enumerate() {
          vst1q_f32(out.as_mut_ptr().add(4 * i), v);
        }
      }
      out
    }
  }

  /// `MR` rows of `quantize`d `a` (`hi * 256 + lo` with scales `ad`) times a `pack`ed Q8 panel,
  /// summed exactly in `i32` via `sdot`, then scaled into `f32`.
  ///
  /// # Safety
  /// Requires aarch64 `dotprod` support.
  #[target_feature(enable = "dotprod")]
  pub unsafe fn tile_i16(
    ahi: [&[i8]; MR],
    alo: [&[i8]; MR],
    ad: [&[f32]; MR],
    q: &[i8],
    d: &[f32],
    k: usize,
  ) -> [[f32; NR]; MR] {
    let blocks = k / 32;
    let (q, d) = (&q[..k * NR], &d[..blocks * NR]);
    let ahi0 = [ahi[0][..k].as_ptr(), ahi[1][..k].as_ptr(), ahi[2][..k].as_ptr()];
    let alo0 = [alo[0][..k].as_ptr(), alo[1][..k].as_ptr(), alo[2][..k].as_ptr()];
    let ad0 = [ad[0][..blocks].as_ptr(), ad[1][..blocks].as_ptr(), ad[2][..blocks].as_ptr()];
    let ahi1 = [ahi[3][..k].as_ptr(), ahi[4][..k].as_ptr(), ahi[5][..k].as_ptr()];
    let alo1 = [alo[3][..k].as_ptr(), alo[4][..k].as_ptr(), alo[5][..k].as_ptr()];
    let ad1 = [ad[3][..blocks].as_ptr(), ad[4][..blocks].as_ptr(), ad[5][..blocks].as_ptr()];
    // SAFETY: slices checked above to cover `blocks` 32-element blocks.
    let [r0, r1, r2] =
      unsafe { tile3::<true, false>(ahi0, alo0, ad0, q.as_ptr(), d.as_ptr(), blocks) };
    let [r3, r4, r5] =
      unsafe { tile3::<true, false>(ahi1, alo1, ad1, q.as_ptr(), d.as_ptr(), blocks) };
    [r0, r1, r2, r3, r4, r5]
  }

  /// `MR` rows of `quantize_i8`d `a` with their scales `ad` times a `pack`ed panel, by `sdot`.
  /// `ROWS`: the scales of a row are all the same, and its products are summed in i32 to the end.
  ///
  /// # Safety
  /// Requires aarch64 `dotprod` support.
  #[target_feature(enable = "dotprod")]
  pub unsafe fn tile_i8<const ROWS: bool>(
    a: [&[i8]; MR],
    ad: [&[f32]; MR],
    q: &[i8],
    d: &[f32],
    k: usize,
  ) -> [[f32; NR]; MR] {
    let blocks = k / 32;
    let (q, d) = (&q[..k * NR], &d[..blocks * NR]);
    let (a, ad) = (a.map(|a| a[..k].as_ptr()), ad.map(|d| d[..blocks].as_ptr()));
    let sub = |r: usize| {
      let (a, ad) = ([a[r], a[r + 1], a[r + 2]], [ad[r], ad[r + 1], ad[r + 2]]);
      // SAFETY: the slices above cover `blocks` 32-element blocks, and the caller has `dotprod`.
      unsafe { tile3::<false, ROWS>(a, a, ad, q.as_ptr(), d.as_ptr(), blocks) }
    };
    let ([r0, r1, r2], [r3, r4, r5]) = (sub(0), sub(3));
    [r0, r1, r2, r3, r4, r5]
  }

  /// Panel `p` of `w` (`n` rows) for `tile_i8mm`: per 32 of `k` its two halves of 8 columns, each
  /// `[4][4][2][8]` (eight of `k` for a pair of columns per vector), and scales `[k / 32][NR]`,
  /// zeros past the last row.
  pub fn pack_i8mm(w: &Q8, n: usize, p: usize, q: &mut [i8], d: &mut [f32]) {
    let k = w.k;
    let blocks = k / 32;
    let base = NR * p;
    let valid = NR.min(n.saturating_sub(base));
    if valid < NR {
      q.fill(0);
      d.fill(0.0);
    }
    for blk in 0..blocks {
      let d_out = &mut d[blk * NR..][..NR];
      let q_out = &mut q[blk * 32 * NR..][..32 * NR];
      for j in 0..valid {
        let row = base + j;
        d_out[j] = w.d[row * blocks + blk];
        let src = &w.q[row * k + blk * 32..][..32];
        for (g, src8) in src.as_chunks::<8>().0.iter().enumerate() {
          q_out[j / 8 * 256 + g * 64 + j % 8 * 8..][..8].copy_from_slice(src8);
        }
      }
    }
  }

  /// `tile_i8` with `smmla` over a `pack_i8mm`ed panel, bit-identical: 6 × 8 sub-tiles, a vector
  /// of sums per pair of rows and pair of columns.
  ///
  /// # Safety
  /// Requires aarch64 `i8mm` support.
  #[target_feature(enable = "i8mm")]
  pub unsafe fn tile_i8mm<const ROWS: bool>(
    a: [&[i8]; MR],
    ad: [&[f32]; MR],
    q: &[i8],
    d: &[f32],
    k: usize,
  ) -> [[f32; NR]; MR] {
    const PAIRS: usize = MR / 2;
    let blocks = k / 32;
    let (q, d) = (&q[..k * NR], &d[..blocks * NR]);
    let a = a.map(|a| a[..k].as_ptr());
    let ad = ad.map(|d| d[..blocks].as_ptr());
    // Eight of k in one block: left apart, LLVM moves the `smmla`s into one chain per sum.
    macro_rules! step {
      ($sum:expr, $a:expr, $g:expr, $qp:expr) => {
        std::arch::asm!(
          "ldp {b0:q}, {b1:q}, [{qp}]",
          "ldp {b2:q}, {b3:q}, [{qp}, #32]",
          "smmla {s00:v}.4s, {a0:v}.16b, {b0:v}.16b",
          "smmla {s10:v}.4s, {a1:v}.16b, {b0:v}.16b",
          "smmla {s20:v}.4s, {a2:v}.16b, {b0:v}.16b",
          "smmla {s01:v}.4s, {a0:v}.16b, {b1:v}.16b",
          "smmla {s11:v}.4s, {a1:v}.16b, {b1:v}.16b",
          "smmla {s21:v}.4s, {a2:v}.16b, {b1:v}.16b",
          "smmla {s02:v}.4s, {a0:v}.16b, {b2:v}.16b",
          "smmla {s12:v}.4s, {a1:v}.16b, {b2:v}.16b",
          "smmla {s22:v}.4s, {a2:v}.16b, {b2:v}.16b",
          "smmla {s03:v}.4s, {a0:v}.16b, {b3:v}.16b",
          "smmla {s13:v}.4s, {a1:v}.16b, {b3:v}.16b",
          "smmla {s23:v}.4s, {a2:v}.16b, {b3:v}.16b",
          qp = in(reg) $qp,
          a0 = in(vreg) $a[0][$g],
          a1 = in(vreg) $a[1][$g],
          a2 = in(vreg) $a[2][$g],
          b0 = out(vreg) _,
          b1 = out(vreg) _,
          b2 = out(vreg) _,
          b3 = out(vreg) _,
          s00 = inout(vreg) $sum[0][0],
          s01 = inout(vreg) $sum[0][1],
          s02 = inout(vreg) $sum[0][2],
          s03 = inout(vreg) $sum[0][3],
          s10 = inout(vreg) $sum[1][0],
          s11 = inout(vreg) $sum[1][1],
          s12 = inout(vreg) $sum[1][2],
          s13 = inout(vreg) $sum[1][3],
          s20 = inout(vreg) $sum[2][0],
          s21 = inout(vreg) $sum[2][1],
          s22 = inout(vreg) $sum[2][2],
          s23 = inout(vreg) $sum[2][3],
          options(readonly, nostack, preserves_flags),
        )
      };
    }
    macro_rules! pass {
      ($sum:expr, $ap:expr, $qp:expr, $off:expr) => {
        for quad in 0..2 {
          let at = $off + quad * 16;
          let a: [[int64x2_t; 2]; PAIRS] = std::array::from_fn(|p| {
            let r0 = vreinterpretq_s64_s8(vld1q_s8($ap[2 * p].add(at)));
            let r1 = vreinterpretq_s64_s8(vld1q_s8($ap[2 * p + 1].add(at)));
            [vtrn1q_s64(r0, r1), vtrn2q_s64(r0, r1)]
          });
          step!($sum, a, 0, $qp.add(quad * 128));
          step!($sum, a, 1, $qp.add(quad * 128 + 64));
        }
      };
    }

    let mut out = [[0.0; NR]; MR];
    // SAFETY: the slices above cover `blocks` 32-element blocks, and the caller has `i8mm`.
    unsafe {
      for half in 0..2 {
        let mut acc = [[vdupq_n_f32(0.0); 2]; MR];
        let mut sum = [[vdupq_n_s32(0); 4]; PAIRS];
        for blk in 0..blocks {
          if !ROWS {
            sum = [[vdupq_n_s32(0); 4]; PAIRS];
          }
          let qp = q.as_ptr().add(blk * 512 + half * 256);
          pass!(sum, a, qp, blk * 32);
          if ROWS && blk + 1 < blocks {
            continue;
          }
          let dp = d.as_ptr().add(blk * NR + half * 8);
          let dv = [vld1q_f32(dp), vld1q_f32(dp.add(4))];
          for (p, sum) in sum.iter().enumerate() {
            for c in 0..2 {
              let s0 = vreinterpretq_s64_s32(sum[2 * c]);
              let s1 = vreinterpretq_s64_s32(sum[2 * c + 1]);
              for (r, s) in [(2 * p, vtrn1q_s64(s0, s1)), (2 * p + 1, vtrn2q_s64(s0, s1))] {
                let da = vdupq_n_f32(*ad[r].add(blk));
                let s = vcvtq_f32_s32(vreinterpretq_s32_s64(s));
                acc[r][c] = vfmaq_f32(acc[r][c], s, vmulq_f32(da, dv[c]));
              }
            }
          }
        }
        for (out, acc) in out.iter_mut().zip(acc) {
          vst1q_f32(out.as_mut_ptr().add(half * 8), acc[0]);
          vst1q_f32(out.as_mut_ptr().add(half * 8 + 4), acc[1]);
        }
      }
    }
    out
  }

  pub fn tile(a: [&[f32]; MR], b: &[f32], k: usize) -> [[f32; NR]; MR] {
    let a = [
      a[0][..k].as_ptr(),
      a[1][..k].as_ptr(),
      a[2][..k].as_ptr(),
      a[3][..k].as_ptr(),
      a[4][..k].as_ptr(),
      a[5][..k].as_ptr(),
    ];
    let b = &b[..k * NR];
    // SAFETY: NEON is part of aarch64; the loads read 16 floats per k-row of `b` and up to 4
    // contiguous floats of each row of `a` below `k`.
    unsafe {
      let mut acc = [[vdupq_n_f32(0.0); 4]; MR];
      let k4 = k / 4 * 4;
      let mut kk = 0;
      while kk < k4 {
        let av = [
          vld1q_f32(a[0].add(kk)),
          vld1q_f32(a[1].add(kk)),
          vld1q_f32(a[2].add(kk)),
          vld1q_f32(a[3].add(kk)),
          vld1q_f32(a[4].add(kk)),
          vld1q_f32(a[5].add(kk)),
        ];
        macro_rules! step {
          ($lane:literal) => {
            let p = b.as_ptr().add((kk + $lane) * NR);
            let b0 = vld1q_f32(p);
            let b1 = vld1q_f32(p.add(4));
            for r in 0..MR {
              acc[r][0] = vfmaq_laneq_f32::<$lane>(acc[r][0], b0, av[r]);
              acc[r][1] = vfmaq_laneq_f32::<$lane>(acc[r][1], b1, av[r]);
            }
            let b2 = vld1q_f32(p.add(8));
            let b3 = vld1q_f32(p.add(12));
            for r in 0..MR {
              acc[r][2] = vfmaq_laneq_f32::<$lane>(acc[r][2], b2, av[r]);
              acc[r][3] = vfmaq_laneq_f32::<$lane>(acc[r][3], b3, av[r]);
            }
          };
        }
        step!(0);
        step!(1);
        step!(2);
        step!(3);
        kk += 4;
      }
      while kk < k {
        let p = b.as_ptr().add(kk * NR);
        let bv = [vld1q_f32(p), vld1q_f32(p.add(4)), vld1q_f32(p.add(8)), vld1q_f32(p.add(12))];
        for (acc, a) in acc.iter_mut().zip(a) {
          let v = vld1q_dup_f32(a.add(kk));
          for (c, b) in acc.iter_mut().zip(bv) {
            *c = vfmaq_f32(*c, b, v);
          }
        }
        kk += 1;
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

#[cfg(target_arch = "aarch64")]
pub use neon as simd;
#[cfg(target_arch = "x86_64")]
pub use x86 as simd;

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
    // Eighths with a 127/8 per 32 values, which F16 weights rounded to Q8_0 keep exactly.
    let v = |i: usize| if i.is_multiple_of(32) { 127.0 } else { (i * 7919 % 31) as f32 - 15.0 };
    let v: Vec<f32> = (0..n * k).map(|i| v(i) / 8.0).collect();
    let mut q8 = Vec::new();
    for b in v.as_chunks::<32>().0 {
      q8.extend(f16::from_f32(0.125).to_le_bytes());
      q8.extend(b.map(|v| (v * 8.0) as i8 as u8));
    }

    let f32s: Vec<u8> = v.iter().flat_map(|v| v.to_le_bytes()).collect();
    let f16s: Vec<u8> = v.iter().flat_map(|v| f16::from_f32(*v).to_le_bytes()).collect();
    // Whole numbers with a 127 per 32 values, which rows rounded to i8 or i16 keep exactly.
    let a = |i: usize| if i.is_multiple_of(32) { 127.0 } else { (i * 31 % 255) as f32 - 127.0 };
    let a: Vec<f32> = (0..m * k).map(a).collect();
    let bias: Vec<f32> = (0..n).map(|i| i as f32 / 4.0).collect();
    let want = naive(&a, &v, k);
    for (ty, bytes) in [(Type::F32, f32s), (Type::F16, f16s), (Type::Q8_0, q8)] {
      let g = Gguf::with_tensors(&[("w", &[k, n], ty, &bytes)]);
      for load in [super::Linear::new, super::Linear::by_rows] {
        let l = load(&[g.tensor("w", &[k, n]).unwrap()], bias.clone()).unwrap();
        let mut c = vec![1.0; m * n];
        super::gemm(&a, &l, &mut c, m, Epilogue::Residual(0.5));
        for (i, (c, w)) in c.iter().zip(&want).enumerate() {
          let want = 1.0 + 0.5 * (w + bias[i % n]);
          assert!((c - want).abs() <= 1e-4 * want.abs().max(1.0), "{ty:?} {i}: {c} vs {want}");
        }
      }
    }
  }

  #[test]
  fn gemm_empty_batch_and_short_output_are_checked() {
    let (k, n) = (32, 1);
    let mut q8 = Vec::new();
    q8.extend(f16::from_f32(1.0).to_le_bytes());
    q8.extend([0u8; 32]);
    let gguf = Gguf::with_tensors(&[("w", &[k, n], Type::Q8_0, &q8)]);
    let l = super::Linear::new(&[gguf.tensor("w", &[k, n]).unwrap()], vec![0.0]).unwrap();
    super::gemm(&[], &l, &mut [], 0, Epilogue::Bias);

    let a = vec![0.0; k];
    let mut short = [];
    let error = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      super::gemm(&a, &l, &mut short, 1, Epilogue::Bias);
    }));
    assert!(error.is_err());
  }

  #[cfg(target_arch = "aarch64")]
  #[test]
  fn gemm_dotprod_split_bytes_handle_i8_extremes() {
    const K: usize = 32;
    let mut q8 = Vec::new();
    for row in 0..4 {
      q8.extend(f16::from_f32(1.0).to_le_bytes());
      for col in 0..K {
        let q = match row {
          0 => 127,
          1 => -128,
          2 if col % 2 == 0 => 127,
          2 => -128,
          _ => 0,
        };
        q8.push(q as u8);
      }
    }
    let gguf = Gguf::with_tensors(&[("w", &[K, 4], Type::Q8_0, &q8)]);
    let l = super::Linear::new(&[gguf.tensor("w", &[K, 4]).unwrap()], vec![0.0; 4]).unwrap();
    let a = [1.0; K].into_iter().chain([-1.0; K]).collect::<Vec<_>>();
    let mut c = [0.0; 8];
    super::gemm(&a, &l, &mut c, 2, Epilogue::Bias);
    let want = [4064.0, -4096.0, -16.0, 0.0, -4064.0, 4096.0, 16.0, 0.0];
    for (got, want) in c.into_iter().zip(want) {
      assert!((got - want).abs() < 0.02, "{got} != {want}");
    }
  }

  #[cfg(target_arch = "x86_64")]
  #[test]
  fn vnni_i8_tiles_match_dot() {
    use super::{MR, NR, x86};
    use crate::cpu::x86::{Vnni, vnni};
    let Some(vnni) = vnni() else { return };
    // 21 rows: a full panel and a short one.
    let (k, n) = (96, 21);
    let v = |i: usize| f16::from_f32((i * 7919 % 255) as f32 / 9.0 - 14.0);
    let w: Vec<f16> = (0..n * k).map(v).collect();
    let w = crate::cpu::Q8::from_f16(&w, k, k);
    let a: Vec<f32> = (0..MR * k).map(|i| (i * 31 % 101) as f32 / 9.0 - 5.0).collect();
    let (mut aq, mut ad) = (vec![0; MR * k], [0.0; MR]);
    for ((a, q), d) in a.chunks(k).zip(aq.chunks_mut(k)).zip(&mut ad) {
      // SAFETY: a CPU with a VNNI has AVX2 and FMA.
      *d = unsafe { x86::quantize_u8(a, q) };
    }
    let rounded = |(i, &q): (usize, &u8)| (q as f32 - 128.0) * ad[i / k];
    let rounded: Vec<f32> = aq.iter().enumerate().map(rounded).collect();
    assert!(rounded.iter().zip(&a).all(|(r, a)| (r - a).abs() <= 0.51 * 6.3 / 127.0));
    let aq: [&[u8]; MR] = std::array::from_fn(|r| &aq[r * k..][..k]);
    for p in 0..2 {
      let mut q = vec![0; k * NR];
      let d = x86::pack_i8(&w, n, p, &mut q);
      // SAFETY: the CPU has this VNNI.
      let got = unsafe {
        match vnni {
          Vnni::Avx => x86::tile_i8(aq, ad, &q, &d, k),
          Vnni::Avx512 => x86::tile_i8_evex(aq, ad, &q, &d, k),
        }
      };
      for (r, got) in got.iter().enumerate() {
        for (j, got) in got.iter().enumerate() {
          let row = p * NR + j;
          let want = if row < n { naive(&rounded[r * k..][..k], &w.row(row), k)[0] } else { 0.0 };
          assert!((got - want).abs() <= 1e-4 * want.abs().max(100.0), "{r} {row}: {got} vs {want}");
        }
      }
    }
  }

  #[cfg(target_arch = "aarch64")]
  #[test]
  fn i8_tiles_match_dot() {
    use super::{MR, NR, neon};
    if !std::arch::is_aarch64_feature_detected!("dotprod") {
      return;
    }
    // 21 rows: a full panel and a short one.
    let (k, n) = (96, 21);
    let mut q8 = Vec::new();
    for b in 0..n * k / 32 {
      q8.extend(f16::from_f32(0.01 * (b % 7 + 1) as f32).to_le_bytes());
      q8.extend((0..32).map(|i| ((b * 32 + i) * 7919 % 256) as u8));
    }
    let g = Gguf::with_tensors(&[("w", &[k, n], Type::Q8_0, &q8)]);
    let mut w = crate::cpu::Q8::new(&[&g.tensor("w", &[k, n]).unwrap()]).unwrap();
    let a: Vec<f32> = (0..MR * k).map(|i| (i * 31 % 101) as f32 / 9.0 - 5.0).collect();
    for rows in [false, true] {
      if rows {
        let was: Vec<_> = (0..n).map(|r| w.row(r)).collect();
        w.scale_by_rows();
        // A weight moves by at most half a step of its row's scale, max|w| / 127.
        let near = |(r, was): (usize, &Vec<f32>)| {
          let step = was.iter().fold(0.0f32, |m, v| m.max(v.abs())) / 127.0;
          w.row(r).iter().zip(was).all(|(w, was)| (w - was).abs() <= 0.51 * step)
        };
        assert!(was.iter().enumerate().all(near));
      }
      let (mut aq, mut ad) = (vec![0; MR * k], vec![0.0; MR * k / 32]);
      neon::quantize_i8(&a, &mut aq, &mut ad, if rows { k } else { 32 });
      // What the rounded rows stand for: the tiles' products of it are exact but for f32 sums.
      let rounded: Vec<f32> = aq.iter().enumerate().map(|(i, &q)| q as f32 * ad[i / 32]).collect();
      assert!(rounded.iter().zip(&a).all(|(r, a)| (r - a).abs() <= 0.51 * 6.3 / 127.0));
      let aq: [&[i8]; MR] = std::array::from_fn(|r| &aq[r * k..][..k]);
      let ad: [&[f32]; MR] = std::array::from_fn(|r| &ad[r * k / 32..][..k / 32]);
      for p in 0..2 {
        let (mut q, mut d) = (vec![0; k * NR], vec![0.0; k / 32 * NR]);
        neon::pack(&w, n, p, &mut q, &mut d);
        let tile = if rows { neon::tile_i8::<true> } else { neon::tile_i8::<false> };
        // SAFETY: `dotprod` was checked above.
        let got = unsafe { tile(aq, ad, &q, &d, k) };
        for (r, got) in got.iter().enumerate() {
          for (j, got) in got.iter().enumerate() {
            let row = p * NR + j;
            let want = if row < n { naive(&rounded[r * k..][..k], &w.row(row), k)[0] } else { 0.0 };
            assert!((got - want).abs() < 1e-2, "{r} {row}: {got} vs {want}");
          }
        }
        if neon::i8mm() {
          neon::pack_i8mm(&w, n, p, &mut q, &mut d);
          let tile = if rows { neon::tile_i8mm::<true> } else { neon::tile_i8mm::<false> };
          // SAFETY: `i8mm` was just checked.
          assert_eq!(unsafe { tile(aq, ad, &q, &d, k) }, got, "panel {p}, by rows: {rows}");
        }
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
    assert!(super::to_half(f32::from_bits(0xffc0_0001)).is_nan());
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
        assert_eq!(*c, super::ops::gelu(w + bias[i]), "{ty:?} {i}");
      }
    }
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
