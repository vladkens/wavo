// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! The encoders' row-wise kernels on the CPU, as `src/gpu/ops.wgsl` and `attention.wgsl` compute
//! them, over time-major `[t][ch]` f32 activations, in plain arithmetic the compiler vectorizes.
//! Rows go to threads in chunks.

use std::cell::RefCell;

use half::f16;

use super::gemm::{NR, Out, panels, panels_into, product};
use super::{dot, par_each, par_each_n, par_range};
use crate::gpu::pos_rows;

thread_local! {
  static ATT_KV_SCRATCH: RefCell<(Vec<f32>, Vec<f32>)> = const { RefCell::new((Vec::new(), Vec::new())) };
  static ATT_WORK_SCRATCH: RefCell<(Vec<f32>, Vec<f32>, Vec<f32>)> = const { RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
}

/// Fused multiply-add when hardware FMA is available (`aarch64` or `+fma`), else `a * b + c`
/// so baseline `x86_64` autovectorizes to SSE2 instead of calling scalar `fmaf@PLT`.
#[inline(always)]
pub(crate) fn fma(a: f32, b: f32, c: f32) -> f32 {
  #[cfg(any(target_arch = "aarch64", target_feature = "fma"))]
  {
    a.mul_add(b, c)
  }
  #[cfg(not(any(target_arch = "aarch64", target_feature = "fma")))]
  {
    a * b + c
  }
}

/// `f64` companion to [`fma`], avoiding scalar `fma@PLT` on baseline `x86_64`.
#[inline(always)]
pub(crate) fn fma64(a: f64, b: f64, c: f64) -> f64 {
  #[cfg(any(target_arch = "aarch64", target_feature = "fma"))]
  {
    a.mul_add(b, c)
  }
  #[cfg(not(any(target_arch = "aarch64", target_feature = "fma")))]
  {
    a * b + c
  }
}

/// `ln(x)` for positive normal `x` (`>= 1e-10`) as Cephes' `logf` computes it (error <= 2 ULP),
/// without branches or calls so loops of it autovectorize to NEON / SSE2 / AVX2. Uses Estrin's
/// scheme to halve the dependency chain depth.
#[inline(always)]
pub fn ln(x: f32) -> f32 {
  const SQRT_HALF: u32 = 0x3f35_04f3;
  let bits = x.to_bits().wrapping_sub(SQRT_HALF);
  let e = (bits as i32 >> 23) as f32;
  let m = f32::from_bits((bits & 0x007f_ffff) + SQRT_HALF);
  let f = m - 1.0;
  let f2 = f * f;
  let f4 = f2 * f2;
  let p01 = fma(-2.499_999_4e-1, f, 3.333_333e-1);
  let p23 = fma(-1.666_805_7e-1, f, 2.000_071_5e-1);
  let p45 = fma(-1.242_014_1e-1, f, 1.424_932_3e-1);
  let p67 = fma(-1.151_461e-1, f, 1.167_699_9e-1);
  let p03 = fma(p23, f2, p01);
  let p47 = fma(p67, f2, p45);
  let p48 = fma(7.037_683_6e-2, f4, p47);
  let p = fma(p48, f4, p03);
  let poly = fma(p * f, f2, fma(-0.5, f2, f));
  fma(e, 0.693_359_4, fma(e, -2.121_944_4e-4, poly))
}

#[inline(always)]
fn map_chunks16_inplace(xs: &mut [f32], mut f: impl FnMut(f32) -> f32) {
  let (chunks, tail) = xs.as_chunks_mut::<16>();
  for c in chunks {
    for v in c.iter_mut() {
      *v = f(*v);
    }
  }
  for v in tail {
    *v = f(*v);
  }
}

#[inline(always)]
fn ln_clamp_body(xs: &mut [f32], lo: f32, hi: f32) {
  map_chunks16_inplace(xs, |v| {
    let x = if v < lo {
      lo
    } else if v > hi {
      hi
    } else {
      v
    };
    ln(x)
  });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn ln_clamp_avx2(xs: &mut [f32], lo: f32, hi: f32) {
  ln_clamp_body(xs, lo, hi);
}

/// Applies `ln(x.clamp(lo, hi))` in place in 16-wide chunks so NEON/AVX2 constants stay in
/// registers.
#[inline(never)]
pub fn ln_clamp_inplace(xs: &mut [f32], lo: f32, hi: f32) {
  if lo.is_finite()
    && hi.is_finite()
    && lo >= f32::MIN_POSITIVE
    && hi >= lo
    && xs.iter().all(|v| v.is_finite())
  {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
      // SAFETY: AVX2 support was verified at runtime above.
      return unsafe { ln_clamp_avx2(xs, lo, hi) };
    }
    ln_clamp_body(xs, lo, hi);
  } else {
    for v in xs {
      *v = v.clamp(lo, hi).ln();
    }
  }
}

#[inline(always)]
fn ln_add_body(xs: &mut [f32], eps: f32) {
  map_chunks16_inplace(xs, |v| ln(v + eps));
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn ln_add_avx2(xs: &mut [f32], eps: f32) {
  ln_add_body(xs, eps);
}

/// Applies `ln(x + eps)` in place in 16-wide chunks so NEON/AVX2 constants stay in registers.
#[inline(never)]
pub fn ln_add_inplace(xs: &mut [f32], eps: f32) {
  if eps.is_finite()
    && xs.iter().all(|v| {
      let x = *v + eps;
      x.is_finite() && x >= f32::MIN_POSITIVE
    })
  {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
      // SAFETY: AVX2 support was verified at runtime above.
      return unsafe { ln_add_avx2(xs, eps) };
    }
    ln_add_body(xs, eps);
  } else {
    for v in xs {
      *v = (*v + eps).ln();
    }
  }
}

#[inline(always)]
fn log10_floor_body(xs: &mut [f32], floor: f32) {
  map_chunks16_inplace(xs, |v| {
    let x = if v < floor { floor } else { v };
    ln(x) * std::f32::consts::LOG10_E
  });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn log10_floor_avx2(xs: &mut [f32], floor: f32) {
  log10_floor_body(xs, floor);
}

/// Applies `log10(max(x, floor))` in place in 16-wide chunks so NEON/AVX2 constants stay in
/// registers.
#[inline(never)]
pub fn log10_floor_inplace(xs: &mut [f32], floor: f32) {
  if floor.is_finite() && floor >= f32::MIN_POSITIVE && xs.iter().all(|v| v.is_finite()) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
      // SAFETY: AVX2 support was verified at runtime above.
      return unsafe { log10_floor_avx2(xs, floor) };
    }
    log10_floor_body(xs, floor);
  } else {
    for v in xs {
      let x = if *v < floor { floor } else { *v };
      *v = x.log10();
    }
  }
}

/// Compact sparse mel filterbank storing concatenated nonzero filter weights and `(first_bin, len)`
/// spans, validated at construction.
pub(crate) struct MelFilterbank<T> {
  weights: Vec<T>,
  spans: Vec<(u16, u16)>,
}

impl<T: From<f32>> MelFilterbank<T> {
  /// Compacts dense `[mels][bins]` mel filterbank weights into nonzero spans, converting weights
  /// to `T` (`f32` or `f64`). Panics if `bins == 0`, `bins > u16::MAX`, or `filters.len()` is not
  /// a multiple of `bins`.
  pub fn new(filters: &[f32], bins: usize) -> Self {
    assert!(bins > 0 && bins <= u16::MAX as usize, "mel filterbank bins out of range: {bins}");
    assert!(
      filters.len().is_multiple_of(bins),
      "mel filterbank length {} is not divisible by {bins} bins",
      filters.len()
    );
    let mut weights = Vec::new();
    let mut spans = Vec::with_capacity(filters.len() / bins);
    for f in filters.chunks_exact(bins) {
      if let (Some(lo), Some(hi)) =
        (f.iter().position(|&w| w != 0.0), f.iter().rposition(|&w| w != 0.0))
      {
        let len = hi + 1 - lo;
        weights.extend(f[lo..lo + len].iter().map(|&w| T::from(w)));
        spans.push((lo as u16, len as u16));
      } else {
        spans.push((0, 0));
      }
    }
    Self { weights, spans }
  }
}

impl<T> MelFilterbank<T> {
  /// Iterates `(first_bin, weights)` for each mel filter in order.
  pub fn filters(&self) -> impl Iterator<Item = (usize, &[T])> {
    let mut off = 0usize;
    self.spans.iter().map(move |&(lo, len)| {
      let len = len as usize;
      let ws = &self.weights[off..off + len];
      off += len;
      (lo as usize, ws)
    })
  }
}

impl<T: MelFloat> MelFilterbank<T> {
  /// Applies this filterbank to eight power spectra `power[bin][frame]` into `chunk` (`count` rows
  /// of `mels` floats, `1..=8`), keeping exact bin-order FMA per filter and 4×8 block transposes
  /// for contiguous stores.
  pub fn apply8(&self, power: &[[T; 8]], chunk: &mut [f32], count: usize) {
    mel_filter8(&self.weights, &self.spans, power, chunk, count);
  }
}

/// Dispatches `[frames][mels]` frame batches across up to 4 performance-core threads in multiples
/// of 8 frames when there are enough frames, otherwise runs inline. Panics if `mels` is zero or
/// `out.len()` is not divisible by `mels`.
pub fn par_frame_chunks(
  out: &mut [f32],
  mels: usize,
  frame0: usize,
  par_min_frames: usize,
  f: impl Fn(usize, &mut [f32]) + Sync,
) {
  assert!(mels > 0, "mel count must be nonzero");
  assert!(out.len().is_multiple_of(mels), "output length must be a multiple of mel count");
  let frames = out.len() / mels;
  if frames == 0 {
    return;
  }
  let n_threads = super::p_cores().clamp(1, 4);
  if frames >= par_min_frames.max(8 * n_threads) && n_threads > 1 {
    let per_frames = frames.div_ceil(n_threads).next_multiple_of(8);
    let per = per_frames * mels;
    let chunks = out.chunks_mut(per).enumerate().map(|(i, s)| (frame0 + i * per_frames, s));
    par_each_n(n_threads, chunks, || (), |_, (f0, slice)| f(f0, slice));
  } else {
    f(frame0, out);
  }
}

pub(crate) trait MelFloat: Copy {
  const ZERO: Self;
  fn fma(a: Self, b: Self, c: Self) -> Self;
  fn to_f32(self) -> f32;
}

impl MelFloat for f32 {
  const ZERO: Self = 0.0;

  #[inline(always)]
  fn fma(a: Self, b: Self, c: Self) -> Self {
    fma(a, b, c)
  }

  #[inline(always)]
  fn to_f32(self) -> f32 {
    self
  }
}

impl MelFloat for f64 {
  const ZERO: Self = 0.0;

  #[inline(always)]
  fn fma(a: Self, b: Self, c: Self) -> Self {
    fma64(a, b, c)
  }

  #[inline(always)]
  fn to_f32(self) -> f32 {
    self as f32
  }
}

#[inline(always)]
fn mel_dot8<T: MelFloat>(ws: &[T], power_span: &[[T; 8]]) -> [T; 8] {
  let mut acc = [T::ZERO; 8];
  for (&w, p) in ws.iter().zip(power_span) {
    for (a, &p) in acc.iter_mut().zip(p) {
      *a = T::fma(w, p, *a);
    }
  }
  acc
}

#[inline(always)]
fn mel_filter8_body<T: MelFloat>(
  weights: &[T],
  spans: &[(u16, u16)],
  power: &[[T; 8]],
  chunk: &mut [f32],
  count: usize,
) {
  let mels = spans.len();
  debug_assert!(chunk.len() == count * mels && (1..=8).contains(&count));

  let mut off = 0usize;
  if count == 8 {
    let mut it = chunk.chunks_exact_mut(mels);
    let rows: [&mut [f32]; 8] = std::array::from_fn(|_| it.next().unwrap());
    let (spans4, spans_tail) = spans.as_chunks::<4>();
    let mut parts = rows.map(|r| r.as_chunks_mut::<4>());
    for (idx, sp) in spans4.iter().enumerate() {
      let mut blk = [[0f32; 8]; 4];
      for (slot, &(lo, len)) in blk.iter_mut().zip(sp) {
        let (lo, len) = (lo as usize, len as usize);
        let ws = &weights[off..off + len];
        off += len;
        let e = mel_dot8(ws, &power[lo..lo + len]);
        for (dst, v) in slot.iter_mut().zip(e) {
          *dst = v.to_f32();
        }
      }
      for (l, (d, _)) in parts.iter_mut().enumerate() {
        d[idx] = [blk[0][l], blk[1][l], blk[2][l], blk[3][l]];
      }
    }
    for (m, &(lo, len)) in spans_tail.iter().enumerate() {
      let (lo, len) = (lo as usize, len as usize);
      let ws = &weights[off..off + len];
      off += len;
      let e = mel_dot8(ws, &power[lo..lo + len]);
      for (l, (_, t)) in parts.iter_mut().enumerate() {
        t[m] = e[l].to_f32();
      }
    }
  } else {
    for (m, &(lo, len)) in spans.iter().enumerate() {
      let (lo, len) = (lo as usize, len as usize);
      let ws = &weights[off..off + len];
      off += len;
      let e = mel_dot8(ws, &power[lo..lo + len]);
      for (l, row) in chunk.chunks_exact_mut(mels).enumerate() {
        row[m] = e[l].to_f32();
      }
    }
  }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn mel_filter8_avx2<T: MelFloat>(
  weights: &[T],
  spans: &[(u16, u16)],
  power: &[[T; 8]],
  chunk: &mut [f32],
  count: usize,
) {
  mel_filter8_body(weights, spans, power, chunk, count);
}

/// Applies compact sparse mel filterbank (`weights`, `spans`) to eight power spectra
/// `power[bin][frame]` into `chunk` (`count` rows of `spans.len()` floats, `1..=8`), keeping
/// exact bin-order FMA per filter and 4×8 block transposes for contiguous stores.
fn mel_filter8<T: MelFloat>(
  weights: &[T],
  spans: &[(u16, u16)],
  power: &[[T; 8]],
  chunk: &mut [f32],
  count: usize,
) {
  #[cfg(target_arch = "x86_64")]
  if is_x86_feature_detected!("avx2") {
    // SAFETY: AVX2 support was verified at runtime above.
    return unsafe { mel_filter8_avx2(weights, spans, power, chunk, count) };
  }
  mel_filter8_body(weights, spans, power, chunk, count);
}

/// Branchless maximum of finite `x` in 16-wide chunks (returns `f32::NEG_INFINITY` if empty).
#[inline]
pub fn max_slice(x: &[f32]) -> f32 {
  let mut acc = [f32::NEG_INFINITY; 16];
  let (chunks, tail) = x.as_chunks::<16>();
  for c in chunks {
    for (m, &v) in acc.iter_mut().zip(c) {
      if v > *m {
        *m = v;
      }
    }
  }
  let mut max = acc.into_iter().fold(f32::NEG_INFINITY, |a, b| if b > a { b } else { a });
  for &v in tail {
    if v > max {
      max = v;
    }
  }
  max
}

/// e^x as Cephes' `expf` computes it (relative error ~1e-7) without branches or calls, so loops
/// of it vectorize: x clamped to the normal range, n = round(x·log₂e) by adding 1.5·2²³, the
/// remainder by a polynomial, 2ⁿ from the exponent bits.
#[inline(always)]
pub fn exp(x: f32) -> f32 {
  const MAGIC: f32 = 12582912.0;
  let x = x.clamp(-87.0, 88.0);
  let t = x * std::f32::consts::LOG2_E + MAGIC;
  let n = t - MAGIC;
  let r = x - n * 0.693_359_4 + n * 2.121_944_4e-4;
  let p = 1.987_569_1e-4 * r + 1.398_199_9e-3;
  let p = ((((p * r + 8.333_452e-3) * r + 4.166_579_6e-2) * r + 0.166_666_65) * r + 0.5) * r * r;
  let scale = f32::from_bits(((t.to_bits() as i32 - 0x4B40_0000 + 127) << 23) as u32);
  (p + r + 1.0) * scale
}

#[inline(always)]
pub fn silu(x: f32) -> f32 {
  x / (1.0 + exp(-x))
}

/// GigaAM Zapformer's SwishR (`modeling_gigaam.py`): `silu(a·x + b) + c·x + d` of `[a, b, c, d]`.
pub const SWISH_R: [f32; 4] = [0.683_202_86, -0.316_02, -0.012_898_006_5, 0.133_248_58];
/// GigaAM Zapformer's SwishL, in its ConvNeXt block.
pub const SWISH_L: [f32; 4] = [0.639_521_6, -2.087_040_7, -0.021_007_253, 0.230_331_64];

#[inline(always)]
fn swish([a, b, c, d]: [f32; 4], x: f32) -> f32 {
  silu(a * x + b) + c * x + d
}

#[inline(always)]
pub fn swish_r(x: f32) -> f32 {
  swish(SWISH_R, x)
}

#[inline(always)]
pub fn swish_l(x: f32) -> f32 {
  swish(SWISH_L, x)
}

/// GELU with erf as the GPU's `gelu` computes it: Abramowitz–Stegun 7.1.26, as ggml-metal.
#[inline(always)]
pub fn gelu(x: f32) -> f32 {
  let z = (std::f32::consts::FRAC_1_SQRT_2 * x).abs();
  let t = 1.0 / (1.0 + 0.327_591_1 * z);
  let p = (((1.061_405_4 * t - 1.453_152) * t + 1.421_413_8) * t - 0.284_496_74) * t + 0.254_829_6;
  0.5 * x * (1.0 + x.signum() * (1.0 - p * t * exp(-z * z)))
}

/// Rows per job for `rows` rows: about four jobs per thread.
fn chunk(rows: usize) -> usize {
  rows.div_ceil(4 * super::threads()).max(1)
}

/// Mean and 1/√(variance + eps) of a row.
#[inline(always)]
fn moments_eps(x: &[f32], eps: f32) -> (f32, f32) {
  let n = x.len() as f32;
  let mean = sum(x.iter().copied()) / n;
  let var = sum(x.iter().map(|v| (v - mean) * (v - mean))) / n;
  (mean, 1.0 / (var + eps).sqrt())
}

/// Mean and 1/√(variance + 1e-5) of a row.
#[inline(always)]
fn moments(x: &[f32]) -> (f32, f32) {
  moments_eps(x, 1e-5)
}

/// A sum in 8 lanes, which vectorizes.
#[inline(always)]
fn sum(v: impl Iterator<Item = f32>) -> f32 {
  let mut acc = [0.0; 8];
  for (i, v) in v.enumerate() {
    acc[i % 8] += v;
  }

  acc.iter().sum()
}

/// LayerNorm (eps 1e-5) of the rows of `x` into `y`, both `[rows][w.len()]`; with `rope` (a table
/// `[t][cos | sin]` of head_dim / 2 frequencies each, `yr`, head_dim) also the same with rotary
/// embedding (NEOX split-half rotation inside each head) into `yr`.
pub fn layer_norm(
  x: &[f32],
  wb: (&[f32], &[f32]),
  y: &mut [f32],
  rope: Option<(&[f32], &mut [f32], usize)>,
) {
  layer_norm_eps(x, wb, y, rope, 1e-5);
}

#[inline(always)]
fn layer_norm_rows_scalar(x: &[f32], w: &[f32], b: &[f32], y: &mut [f32], eps: f32) {
  let cols = w.len();
  for (x, y) in x.chunks_exact(cols).zip(y.chunks_exact_mut(cols)) {
    let (mean, rstd) = moments_eps(x, eps);
    for (((y, x), w), b) in y.iter_mut().zip(x).zip(w).zip(b) {
      *y = (x - mean) * rstd * w + b;
    }
  }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn layer_norm_rows_avx2(x: &[f32], w: &[f32], b: &[f32], y: &mut [f32], eps: f32) {
  layer_norm_rows_scalar(x, w, b, y, eps);
}

#[inline(always)]
fn rms_norm_rows_scalar(x: &[f32], w: &[f32], y: &mut [f32], eps: f32) {
  let cols = w.len();
  for (x, y) in x.chunks_exact(cols).zip(y.chunks_exact_mut(cols)) {
    let r = 1.0 / (sum(x.iter().map(|v| v * v)) / cols as f32 + eps).sqrt();
    for ((y, x), w) in y.iter_mut().zip(x).zip(w) {
      *y = x * r * w;
    }
  }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn rms_norm_rows_avx2(x: &[f32], w: &[f32], y: &mut [f32], eps: f32) {
  rms_norm_rows_scalar(x, w, y, eps);
}

/// LayerNorm (with caller-supplied `eps`) of the rows of `x` into `y`, both `[rows][w.len()]`;
/// with `rope` (a table `[t][cos | sin]` of head_dim / 2 frequencies each, `yr`, head_dim) also
/// the same with rotary embedding (NEOX split-half rotation inside each head) into `yr`.
pub fn layer_norm_eps(
  x: &[f32],
  (w, b): (&[f32], &[f32]),
  y: &mut [f32],
  rope: Option<(&[f32], &mut [f32], usize)>,
  eps: f32,
) {
  let cols = w.len();
  let rows = chunk(x.len() / cols);
  let norm = |x: &[f32], y: &mut [f32]| {
    #[cfg(target_arch = "x86_64")]
    if super::x86::avx2() {
      // SAFETY: the CPU has AVX2 and FMA.
      return unsafe { layer_norm_rows_avx2(x, w, b, y, eps) };
    }
    layer_norm_rows_scalar(x, w, b, y, eps);
  };
  let Some((table, yr, hd)) = rope else {
    let jobs = x.chunks(rows * cols).zip(y.chunks_mut(rows * cols));
    return par_each(jobs, || (), |_, (x, y)| norm(x, y));
  };
  let half = hd / 2;
  let jobs = x.chunks(rows * cols).zip(y.chunks_mut(rows * cols)).zip(yr.chunks_mut(rows * cols));
  let jobs = jobs.zip(table.chunks(rows * hd));
  par_each(
    jobs,
    || (),
    |_, (((x, y), yr), table)| {
      norm(x, y);
      for ((y, yr), t) in y.chunks_exact(cols).zip(yr.chunks_exact_mut(cols)).zip(table.chunks(hd))
      {
        let (cos, sin) = t.split_at(half);
        for (y, yr) in y.chunks_exact(hd).zip(yr.chunks_exact_mut(hd)) {
          let (y0, y1) = y.split_at(half);
          let (r0, r1) = yr.split_at_mut(half);
          for i in 0..half {
            r0[i] = y0[i] * cos[i] - y1[i] * sin[i];
            r1[i] = y1[i] * cos[i] + y0[i] * sin[i];
          }
        }
      }
    },
  );
}

/// RMS norm of the rows of `x` into `y`, both `[rows][w.len()]`: `x · w / √(mean(x²) + eps)`.
pub fn rms_norm(x: &[f32], w: &[f32], y: &mut [f32], eps: f32) {
  let cols = w.len();
  let run = |x: &[f32], y: &mut [f32]| {
    #[cfg(target_arch = "x86_64")]
    if super::x86::avx2() {
      // SAFETY: the CPU has AVX2 and FMA.
      return unsafe { rms_norm_rows_avx2(x, w, y, eps) };
    }
    rms_norm_rows_scalar(x, w, y, eps);
  };
  let total_rows = x.len() / cols;
  if total_rows < 8 {
    run(x, y);
    return;
  }
  let rows = chunk(total_rows);
  par_each(x.chunks(rows * cols).zip(y.chunks_mut(rows * cols)), || (), |_, (x, y)| run(x, y));
}

/// The RMS norm of each attention head in place, as the GPU's `head_norm`: in each row of `x`
/// (`stride` floats apart), `heads` heads of `w.len()` from float `first`, `x · w / √(mean(x²) +
/// eps)`. With `table` (a row per row of `x`: head_dim / 2 cosines, then as many sines) then the
/// pairs (i, i + head_dim / 2) rotate.
pub fn head_norm(x: &mut [f32], dims: [usize; 3], w: &[f32], eps: f32, table: Option<&[f32]>) {
  head_norm_order(x, dims, w, eps, table, false);
}

/// Like [`head_norm`], applying NeoX RoPE before multiplying by learned norm weights `w` when
/// `rope_first` is true.
pub fn head_norm_order(
  x: &mut [f32],
  [stride, first, heads]: [usize; 3],
  w: &[f32],
  eps: f32,
  table: Option<&[f32]>,
  rope_first: bool,
) {
  let rows = x.len() / stride;
  let hd = w.len();
  let run = |x: &mut [f32], table: Option<&[f32]>| {
    #[cfg(target_arch = "x86_64")]
    if super::x86::avx2() {
      // SAFETY: the CPU has AVX2 and FMA.
      return unsafe { head_norm_avx2(x, stride, first, heads, w, eps, table, rope_first) };
    }
    head_norm_scalar(x, stride, first, heads, w, eps, table, rope_first);
  };
  if rows < 8 {
    run(x, table);
    return;
  }
  let per = chunk(rows);
  let chunks = rows.div_ceil(per);
  let x_ptr = Out(x.as_mut_ptr());
  par_range(
    chunks,
    || (),
    |_, ci| {
      let r0 = ci * per;
      let len = (rows - r0).min(per);
      // SAFETY: chunk `ci` owns disjoint rows `r0..r0 + len` of `x`.
      let slice = unsafe { x_ptr.slice_mut(r0 * stride, len * stride) };
      let tbl = table.map(|t| &t[r0 * hd..][..len * hd]);
      run(slice, tbl);
    },
  );
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn head_norm_scalar(
  x: &mut [f32],
  stride: usize,
  first: usize,
  heads: usize,
  w: &[f32],
  eps: f32,
  table: Option<&[f32]>,
  rope_first: bool,
) {
  let (hd, half) = (w.len(), w.len() / 2);
  for (j, row) in x.chunks_exact_mut(stride).enumerate() {
    for head in row[first..][..heads * hd].chunks_exact_mut(hd) {
      let r = 1.0 / (sum(head.iter().map(|v| v * v)) / hd as f32 + eps).sqrt();
      if rope_first && let Some(table) = table {
        let (cos, sin) = table[j * hd..][..hd].split_at(half);
        let (a, b) = head.split_at_mut(half);
        for i in 0..half {
          let (x0, x1) = (a[i] * r, b[i] * r);
          a[i] = (x0 * cos[i] - x1 * sin[i]) * w[i];
          b[i] = (x1 * cos[i] + x0 * sin[i]) * w[half + i];
        }
      } else {
        head.iter_mut().zip(w).for_each(|(x, w)| *x *= r * w);
        if let Some(table) = table {
          let (cos, sin) = table[j * hd..][..hd].split_at(half);
          let (a, b) = head.split_at_mut(half);
          for i in 0..half {
            let (x0, x1) = (a[i], b[i]);
            a[i] = x0 * cos[i] - x1 * sin[i];
            b[i] = x1 * cos[i] + x0 * sin[i];
          }
        }
      }
    }
  }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
fn head_norm_avx2(
  x: &mut [f32],
  stride: usize,
  first: usize,
  heads: usize,
  w: &[f32],
  eps: f32,
  table: Option<&[f32]>,
  rope_first: bool,
) {
  head_norm_scalar(x, stride, first, heads, w, eps, table, rope_first);
}

/// SwiGLU over rows of `h` `[rows][2·f]` into `g` `[rows][f]`: `g = silu(gate) * x`.
pub fn swiglu(h: &[f32], g: &mut [f32], f: usize) {
  let rows = g.len() / f;
  let run = |h: &[f32], g: &mut [f32]| {
    #[cfg(target_arch = "x86_64")]
    if super::x86::avx2() {
      // SAFETY: the CPU has AVX2 and FMA.
      return unsafe { swiglu_avx2(h, g, f) };
    }
    swiglu_scalar(h, g, f);
  };
  if rows < 4 {
    run(h, g);
    return;
  }
  let per = chunk(rows);
  let chunks = rows.div_ceil(per);
  let g_ptr = Out(g.as_mut_ptr());
  par_range(
    chunks,
    || (),
    |_, ci| {
      let r0 = ci * per;
      let len = (rows - r0).min(per);
      // SAFETY: chunk `ci` owns disjoint rows `r0..r0 + len` of `g`.
      let gs = unsafe { g_ptr.slice_mut(r0 * f, len * f) };
      run(&h[r0 * 2 * f..][..len * 2 * f], gs);
    },
  );
}

#[inline(always)]
fn swiglu_scalar(h: &[f32], g: &mut [f32], f: usize) {
  for (h, g) in h.chunks_exact(2 * f).zip(g.chunks_exact_mut(f)) {
    for ((g, &x), &gate) in g.iter_mut().zip(&h[..f]).zip(&h[f..]) {
      *g = silu(gate) * x;
    }
  }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn swiglu_avx2(h: &[f32], g: &mut [f32], f: usize) {
  swiglu_scalar(h, g, f);
}

/// Columns of a 3×3 conv over `x` `[t][f][ch]` with stride `s` in both axes, `pt` zero frames
/// before and `pb` after in time and `pf` bands on both sides: rows `[t'][f']` of `ch · 9`, column
/// `c · 9 + 3a + b` (a PyTorch Conv2d weight `[out][ch][3][3]` flattened, a over t and b over f),
/// or with `transposed` `c · 9 + 3b + a` (the weight of a conv over `[f][t]` images), as the GPU's
/// `im2col2d`.
pub fn im2col2d(
  x: &[f32],
  [t, f, ch]: [usize; 3],
  s: usize,
  [pt, pb, pf]: [usize; 3],
  transposed: bool,
) -> (Vec<f32>, usize, usize) {
  let to = (t + pt + pb - 3) / s + 1;
  let fo = (f + 2 * pf - 3) / s + 1;
  let mut col = vec![0.0; to * fo * ch * 9];
  let width = ch * 9;
  let taps = |a: usize, b: usize| if transposed { 3 * b + a } else { 3 * a + b };
  par_each(
    col.chunks_mut(fo * width).enumerate(),
    || (),
    |_, (i, rows)| {
      for (j, row) in rows.chunks_exact_mut(width).enumerate() {
        for a in 0..3 {
          let ti = s * i + a;
          if ti < pt || ti - pt >= t {
            continue;
          }

          for b in 0..3 {
            let fi = s * j + b;
            if fi < pf || fi - pf >= f {
              continue;
            }

            let src = &x[((ti - pt) * f + fi - pf) * ch..][..ch];
            for (c, v) in src.iter().enumerate() {
              row[c * 9 + taps(a, b)] = *v;
            }
          }
        }
      }
    },
  );
  (col, to, fo)
}

/// Columns for a conv1d with `[kernel, stride, pad]` over `x` `[t][ch]`: rows of `ch · kernel`,
/// `col[i][c · kernel + k] = x[stride · i + k − pad][c]` (a ggml conv weight `[kernel, ch, out]`).
pub fn im2col(x: &[f32], t: usize, ch: usize, [kernel, stride, pad]: [usize; 3]) -> Vec<f32> {
  let rows = (t + 2 * pad - kernel) / stride + 1;
  let mut col = vec![0.0; rows * ch * kernel];
  for (i, col) in col.chunks_exact_mut(ch * kernel).enumerate() {
    for k in 0..kernel {
      let s = stride * i + k;
      if s < pad || s - pad >= t {
        continue;
      }

      for (c, x) in x[(s - pad) * ch..][..ch].iter().enumerate() {
        col[c * kernel + k] = *x;
      }
    }
  }

  col
}

/// The Conformer conv module between the pointwise convs: GLU (first half · sigmoid(second half))
/// of `h` `[t][2·ch]` in place into its first halves, the depthwise conv (odd kernel, centred,
/// `dw` taps `[kernel][ch]` and bias), LayerNorm over channels (`layer_norm`) or a per-channel
/// affine `(g, b)`, SiLU, into `y` `[t][ch]`.
pub fn conv_glu(
  h: &mut [f32],
  (taps, bias): (&[f32], &[f32]),
  (g, beta): (&[f32], &[f32]),
  layer_norm: bool,
  y: &mut [f32],
) {
  let ch = bias.len();
  let (t, kernel) = (y.len() / ch, taps.len() / ch);
  let rows = chunk(t);
  par_each(
    h.chunks_mut(rows * 2 * ch),
    || (),
    |_, h| {
      for h in h.chunks_exact_mut(2 * ch) {
        let (x, gate) = h.split_at_mut(ch);
        for (x, gate) in x.iter_mut().zip(&*gate) {
          *x /= 1.0 + exp(-gate);
        }
      }
    },
  );
  let h = &*h;
  par_each(
    y.chunks_mut(rows * ch).enumerate(),
    || vec![0.0; ch],
    |acc, (j, y)| {
      for (i, y) in y.chunks_exact_mut(ch).enumerate() {
        let i = j * rows + i;
        acc.copy_from_slice(bias);
        for (k, taps) in taps.chunks_exact(ch).enumerate() {
          // Source frame plus the padding.
          let Some(src) = (i + k).checked_sub(kernel / 2).filter(|&s| s < t) else { continue };
          for ((a, w), x) in acc.iter_mut().zip(taps).zip(&h[src * 2 * ch..][..ch]) {
            *a += w * x;
          }
        }

        let (mean, rstd) = if layer_norm { moments(acc) } else { (0.0, 1.0) };
        for (((y, a), g), b) in y.iter_mut().zip(&*acc).zip(g).zip(beta) {
          *y = silu((a - mean) * rstd * g + b);
        }
      }
    },
  );
}

/// Query rows per step of `attention`: 24 queries × 1504 keys = 144 KiB so `keys + vals + s`
/// fits cleanly inside a 1 MiB L2 cache while staying a multiple of `MR = 6`.
const QUERIES: usize = 24;

/// Multi-head attention with any rotary positions already applied: row i's q at `qk[i · ld..]`,
/// its k at `qk[i · ld + ch..]` and its v at `v[i · ldv..]`, into `o` `[t][ch]`, scores scaled by
/// 1/√head_dim. Packs K/V panels per head in parallel into reusable thread-local scratch, then
/// splits `(head, query_block)` across pooled threads and writes directly into `o`.
pub fn attention(
  qk: &[f32],
  ld: usize,
  v: &[f32],
  ldv: usize,
  o: &mut [f32],
  t: usize,
  heads: usize,
) {
  let ch = o.len() / t;
  let (hd, tp) = (ch / heads, t.next_multiple_of(NR));
  let hp = hd.next_multiple_of(NR);
  let scale = 1.0 / (hd as f32).sqrt();
  let k_per = tp * hd;
  let v_per = hp * tp;

  ATT_KV_SCRATCH.with(|cell| {
    let mut kv = cell.borrow_mut();
    let (keys_all, vals_all) = &mut *kv;
    if keys_all.len() < heads * k_per {
      keys_all.resize(heads * k_per, 0.0);
    }
    if vals_all.len() < heads * v_per {
      vals_all.resize(heads * v_per, 0.0);
    }
    let k_ptr = Out(keys_all.as_mut_ptr());
    let v_ptr = Out(vals_all.as_mut_ptr());
    par_range(
      heads,
      || (),
      |_, h| {
        // SAFETY: each `h` owns disjoint slices of `keys_all` and `vals_all`.
        unsafe {
          let kd = k_ptr.slice_mut(h * k_per, k_per);
          let vd = v_ptr.slice_mut(h * v_per, v_per);
          panels_into(&qk[ch + h * hd..], ld, t, hd, hd, false, kd);
          panels_into(&v[h * hd..], ldv, hd, tp, t, true, vd);
        }
      },
    );

    let keys_ref = &keys_all[..heads * k_per];
    let vals_ref = &vals_all[..heads * v_per];
    let q_blocks = t.div_ceil(QUERIES);
    let o_ptr = Out(o.as_mut_ptr());
    let q_need = QUERIES * hd;
    let s_need = QUERIES * tp;
    let ob_need = QUERIES * hp;
    par_range(
      heads * q_blocks,
      || (),
      |_, job| {
        ATT_WORK_SCRATCH.with(|wcell| {
          let mut w = wcell.borrow_mut();
          let (q_blk, s, out_blk) = &mut *w;
          if q_blk.len() < q_need {
            q_blk.resize(q_need, 0.0);
          }
          if s.len() < s_need {
            s.resize(s_need, 0.0);
          }
          if out_blk.len() < ob_need {
            out_blk.resize(ob_need, 0.0);
          }
          let h = job / q_blocks;
          let qb = job % q_blocks;
          let i = qb * QUERIES;
          let m = QUERIES.min(t - i);
          // Copy query block contiguously so power-of-2 `ld` never aliases L1d cache sets.
          for a in 0..m {
            q_blk[a * hd..][..hd].copy_from_slice(&qk[(i + a) * ld + h * hd..][..hd]);
          }
          product(
            &q_blk[..m * hd],
            hd,
            m,
            &keys_ref[h * k_per..][..k_per],
            hd,
            &mut s[..m * tp],
            tp,
          );
          softmax(&mut s[..m * tp], m, t, scale);
          product(
            &s[..m * tp],
            tp,
            m,
            &vals_ref[h * v_per..][..v_per],
            tp,
            &mut out_blk[..m * hp],
            hp,
          );
          for a in 0..m {
            // SAFETY: `(h, qb)` jobs write disjoint `[i + a][h * hd .. (h + 1) * hd]` slices of
            // `o`.
            let dst = unsafe { o_ptr.slice_mut((i + a) * ch + h * hd, hd) };
            dst.copy_from_slice(&out_blk[a * hp..][..hd]);
          }
        });
      },
    );
  });
}

/// Multi-head attention with Transformer-XL relative positions over `qkv` `[t][q | k | v]`, with
/// `pos` the projected positions `[pos_rows(t)][ch]` (row r is position t + 15 − r) and `uv` the
/// biases u and v `[heads][head_dim]`, into `o` `[t][ch]`: score (i, j) is
/// `((q + u)_i·k_j + (q + v)_i·pos[j − i + t + 15]) / √head_dim`. One head per job; heads of a
/// multiple of 16 dims.
pub fn relative_attention(
  qkv: &[f32],
  pos: &[f32],
  uv: (&[f32], &[f32]),
  o: &mut [f32],
  t: usize,
  heads: usize,
) {
  let ch = o.len() / t;
  let (hd, tp) = (ch / heads, t.next_multiple_of(NR));
  // A step's queries i..i + m read the position rows t + 16 − i − m..2t + 15 − i.
  let pw = (t + QUERIES + 2 * NR).next_multiple_of(NR);
  let scale = 1.0 / (hd as f32).sqrt();
  let mut outs = vec![Vec::new(); heads];
  par_each(
    outs.iter_mut().enumerate(),
    || (vec![0.0; QUERIES * tp], vec![0.0; QUERIES * pw]),
    |(s, sp), (h, out)| {
      let keys = panels(&qkv[ch + h * hd..], 3 * ch, t, hd, hd, false);
      let values = panels(&qkv[2 * ch + h * hd..], 3 * ch, hd, tp, t, true);
      let positions = panels(&pos[h * hd..], ch, pos_rows(t), hd, hd, false);
      let q = |b: &[f32]| -> Vec<f32> {
        let b = &b[h * hd..][..hd];
        let rows = qkv.chunks_exact(3 * ch).map(|r| &r[h * hd..][..hd]);
        rows.flat_map(|q| q.iter().zip(b).map(|(q, b)| q + b)).collect()
      };
      let (qu, qv) = (q(uv.0), q(uv.1));
      *out = vec![0.0; t * hd];
      for i in (0..t).step_by(QUERIES) {
        let m = QUERIES.min(t - i);
        product(&qu[i * hd..], hd, m, &keys, hd, s, tp);
        let (p0, p1) = ((t + 16 - i - m) / NR, (2 * t + 15 - i).div_ceil(NR));
        product(&qv[i * hd..], hd, m, &positions[p0 * NR * hd..p1 * NR * hd], hd, sp, pw);
        for (a, (s, sp)) in s.chunks_exact_mut(tp).zip(sp.chunks_exact(pw)).take(m).enumerate() {
          // Query i + a, key j: position row j − i − a + t + 15, from p0·NR on.
          let sp = &sp[t + 15 - i - a - p0 * NR..][..t];
          s.iter_mut().zip(sp).for_each(|(s, p)| *s += p);
        }

        softmax(s, m, t, scale);
        product(s, tp, m, &values, tp, &mut out[i * hd..], hd);
      }
    },
  );
  gather(&outs, o, hd, hd);
}

/// Softmax of `row` × `scale` in place, with AVX2+FMA vectorization when available.
pub fn softmax_row(row: &mut [f32], scale: f32) {
  #[cfg(target_arch = "x86_64")]
  if super::x86::avx2() {
    // SAFETY: the CPU has AVX2 and FMA.
    return unsafe { softmax_row_avx2(row, scale) };
  }
  softmax_row_scalar(row, scale);
}

#[inline(always)]
fn softmax_row_scalar(row: &mut [f32], scale: f32) {
  let max = row.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x)) * scale;
  row.iter_mut().for_each(|x| *x = exp(*x * scale - max));
  let inv = 1.0 / sum(row.iter().copied());
  row.iter_mut().for_each(|x| *x *= inv);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) fn softmax_row_avx2(row: &mut [f32], scale: f32) {
  use std::arch::x86_64::*;

  let n = row.len();
  let n8 = n / 8 * 8;
  // SAFETY: all vector loads/stores are below `n8 <= n`.
  unsafe {
    let p = row.as_mut_ptr();
    let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
    for i in (0..n8).step_by(8) {
      vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(p.add(i)));
    }
    let m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps::<1>(vmax));
    let m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    let mut max = _mm_cvtss_f32(_mm_max_ss(m128, _mm_shuffle_ps::<1>(m128, m128)));
    for &x in &row[n8..] {
      max = max.max(x);
    }
    max *= scale;

    let vscale = _mm256_set1_ps(scale);
    let vmax_s = _mm256_set1_ps(max);
    let lo_clamp = _mm256_set1_ps(-87.0);
    let hi_clamp = _mm256_set1_ps(88.0);
    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let magic = _mm256_set1_ps(12582912.0);
    let ln2_hi = _mm256_set1_ps(-0.693_359_4);
    let ln2_lo = _mm256_set1_ps(2.121_944_4e-4);
    let c5 = _mm256_set1_ps(1.987_569_1e-4);
    let c4 = _mm256_set1_ps(1.398_199_9e-3);
    let c3 = _mm256_set1_ps(8.333_452e-3);
    let c2 = _mm256_set1_ps(4.166_579_6e-2);
    let c1 = _mm256_set1_ps(0.166_666_65);
    let c0 = _mm256_set1_ps(0.5);
    let one = _mm256_set1_ps(1.0);
    let bias = _mm256_set1_epi32(0x4B40_0000 - 127);

    let mut vsum = _mm256_setzero_ps();
    for i in (0..n8).step_by(8) {
      let x = _mm256_fmsub_ps(_mm256_loadu_ps(p.add(i)), vscale, vmax_s);
      let x = _mm256_min_ps(_mm256_max_ps(x, lo_clamp), hi_clamp);
      let t = _mm256_fmadd_ps(x, log2e, magic);
      let nf = _mm256_sub_ps(t, magic);
      let r = _mm256_fmadd_ps(nf, ln2_lo, _mm256_fmadd_ps(nf, ln2_hi, x));
      let q = _mm256_fmadd_ps(c5, r, c4);
      let q = _mm256_fmadd_ps(q, r, c3);
      let q = _mm256_fmadd_ps(q, r, c2);
      let q = _mm256_fmadd_ps(q, r, c1);
      let q = _mm256_fmadd_ps(q, r, c0);
      let r2 = _mm256_mul_ps(r, r);
      let poly = _mm256_fmadd_ps(q, r2, _mm256_add_ps(r, one));
      let e = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_sub_epi32(
        _mm256_castps_si256(t),
        bias,
      )));
      let y = _mm256_mul_ps(poly, e);
      _mm256_storeu_ps(p.add(i), y);
      vsum = _mm256_add_ps(vsum, y);
    }
    let s128 = _mm_add_ps(_mm256_castps256_ps128(vsum), _mm256_extractf128_ps::<1>(vsum));
    let s128 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
    let mut total = _mm_cvtss_f32(s128) + _mm_cvtss_f32(_mm_shuffle_ps::<1>(s128, s128));
    for x in &mut row[n8..] {
      *x = exp(*x * scale - max);
      total += *x;
    }
    let inv = 1.0 / total;
    let vinv = _mm256_set1_ps(inv);
    for i in (0..n8).step_by(8) {
      _mm256_storeu_ps(p.add(i), _mm256_mul_ps(_mm256_loadu_ps(p.add(i)), vinv));
    }
    for x in &mut row[n8..] {
      *x *= inv;
    }
  }
}

/// Softmax of `scores` × `scale` over the first `t` of each of `m` rows; the rest of a row is
/// zeroed.
fn softmax(scores: &mut [f32], m: usize, t: usize, scale: f32) {
  let tp = t.next_multiple_of(NR);
  for row in scores.chunks_exact_mut(tp).take(m) {
    let (row, pad) = row.split_at_mut(t);
    softmax_row(row, scale);
    pad.fill(0.0);
  }
}

/// The heads' outputs `[t][hp]` (the first head_dim of each row) into the rows
/// `[t][heads · head_dim]` of `o`.
fn gather(outs: &[Vec<f32>], o: &mut [f32], hd: usize, hp: usize) {
  let ch = outs.len() * hd;
  for (h, out) in outs.iter().enumerate() {
    for (o, out) in o.chunks_exact_mut(ch).zip(out.chunks_exact(hp)) {
      o[h * hd..][..hd].copy_from_slice(&out[..hd]);
    }
  }
}

/// One query per head, `q` `[heads][head_dim]` rounded to f16 as the GPU's `attend` rounds it,
/// over the first `n` positions of a cache `kv` (K, then V, each `[heads / group][cols][head_dim]`:
/// query head h reads K/V head h / group), into `o` `[heads][head_dim]`; scores scaled by
/// 1/√head_dim. Heads go to threads when the cache is long.
pub fn attend(
  q: &[f32],
  kv: &[f32],
  [cols, n]: [usize; 2],
  o: &mut [f32],
  heads: usize,
  group: usize,
) {
  let hd = q.len() / heads;
  let scale = 1.0 / (hd as f32).sqrt();
  let (k, v) = kv.split_at(heads / group * cols * hd);
  // Jobs of at least 2^16 multiply-adds.
  let per = heads.div_ceil(((heads * n * hd) >> 16).clamp(1, heads));
  par_each(
    o.chunks_mut(per * hd).enumerate(),
    || (vec![0.0; hd], vec![0.0; n]),
    |(qh, s), (j, o)| {
      for (i, o) in o.chunks_exact_mut(hd).enumerate() {
        let h = j * per + i;
        for (qh, q) in qh.iter_mut().zip(&q[h * hd..][..hd]) {
          *qh = f16::from_f32(*q).to_f32();
        }

        let at = h / group * cols * hd;
        let (k, v) = (&k[at..][..n * hd], &v[at..][..n * hd]);
        for (s, k) in s.iter_mut().zip(k.chunks_exact(hd)) {
          *s = dot(qh, k) * scale;
        }

        let max = s.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x));
        s.iter_mut().for_each(|x| *x = exp(*x - max));
        let inv = 1.0 / sum(s.iter().copied());
        o.fill(0.0);
        for (s, v) in s.iter().zip(v.chunks_exact(hd)) {
          o.iter_mut().zip(v).for_each(|(o, v)| *o += s * v);
        }

        o.iter_mut().for_each(|o| *o *= inv);
      }
    },
  );
}

/// Rotary embedding in place over rows `[q | k | v]` of `heads` heads of `hd`, row j at the
/// position of `table` row j (`rot` / 2 cosines, then as many sines): in q's and k's heads the
/// pairs (2i, 2i + 1) for 2i < `rot` rotate, or with `neox` (i, i + rot / 2), as the GPU's `rope`.
pub fn rope(qkv: &mut [f32], table: &[f32], [heads, hd, rot]: [usize; 3], neox: bool) {
  let half = rot / 2;
  let (pair, step) = if neox { (half, 1) } else { (1, 2) };
  for (row, t) in qkv.chunks_exact_mut(3 * heads * hd).zip(table.chunks_exact(rot)) {
    let (cos, sin) = t.split_at(half);
    for head in row[..2 * heads * hd].chunks_exact_mut(hd) {
      for i in 0..half {
        let (a, b) = (head[step * i], head[step * i + pair]);
        head[step * i] = a * cos[i] - b * sin[i];
        head[step * i + pair] = a * sin[i] + b * cos[i];
      }
    }
  }
}

/// GroupNorm with one group in place over `x` `[t][ch]`: normalized over all its values (eps
/// `eps`), then times `w` and plus `b` per channel. The moments are summed in f64.
pub fn group_norm(x: &mut [f32], (w, b): (&[f32], &[f32]), eps: f32) {
  let n = x.len() as f64;
  let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n;
  let var = x.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n;
  let (mean, rstd) = (mean as f32, 1.0 / (var as f32 + eps).sqrt());
  for row in x.chunks_exact_mut(w.len()) {
    for ((x, w), b) in row.iter_mut().zip(w).zip(b) {
      *x = (*x - mean) * rstd * w + b;
    }
  }
}
