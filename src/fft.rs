// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Real-input FFTs for the frontends' sizes (320, 400 and 512), written in plain autovectorizable
//! safe Rust with 8 frames packed across contiguous SIMD lanes (`[f32; 8]` / `[f64; 8]`):
//! `Rfft8<F>` is an 8-frame batched real-to-complex FFT packing each frame into an `n / 2`-point
//! mixed-radix `{2, 4, 5}` complex FFT with the windowed gather fused into stage 0.

use crate::cpu::ops::{fma, fma64};

pub(crate) trait FftFloat:
  Copy
  + Default
  + std::ops::Add<Output = Self>
  + std::ops::Sub<Output = Self>
  + std::ops::Mul<Output = Self>
  + std::ops::Neg<Output = Self>
{
  const ZERO: Self;
  const HALF: Self;
  const C1: Self;
  const S1: Self;
  const C2: Self;
  const S2: Self;
  fn from_f64(x: f64) -> Self;
  fn fma(a: Self, b: Self, c: Self) -> Self;
  fn store_power8<P: PowerOut>(v: [Self; 8], dst: &mut [P; 8]);
}

impl FftFloat for f32 {
  const ZERO: Self = 0.0;
  const HALF: Self = 0.5;
  const C1: Self = 0.309_017;
  const S1: Self = 0.951_056_54;
  const C2: Self = -0.809_017;
  const S2: Self = 0.587_785_24;

  #[inline(always)]
  fn from_f64(x: f64) -> Self {
    x as f32
  }

  #[inline(always)]
  fn fma(a: Self, b: Self, c: Self) -> Self {
    fma(a, b, c)
  }

  #[inline(always)]
  fn store_power8<P: PowerOut>(v: [Self; 8], dst: &mut [P; 8]) {
    P::store8_f32(v, dst);
  }
}

impl FftFloat for f64 {
  const ZERO: Self = 0.0;
  const HALF: Self = 0.5;
  const C1: Self = 0.309_016_994_374_947_45;
  const S1: Self = 0.951_056_516_295_153_5;
  const C2: Self = -0.809_016_994_374_947_5;
  const S2: Self = 0.587_785_252_292_473_1;

  #[inline(always)]
  fn from_f64(x: f64) -> Self {
    x
  }

  #[inline(always)]
  fn fma(a: Self, b: Self, c: Self) -> Self {
    fma64(a, b, c)
  }

  #[inline(always)]
  fn store_power8<P: PowerOut>(v: [Self; 8], dst: &mut [P; 8]) {
    P::store8_f64(v, dst);
  }
}

/// Stores eight power values (`f32` or `f64`) into `dst`.
pub(crate) trait PowerOut: Copy + Default {
  fn store8_f32(v: [f32; 8], dst: &mut [Self; 8]);
  fn store8_f64(v: [f64; 8], dst: &mut [Self; 8]);
}

impl PowerOut for f32 {
  #[inline(always)]
  fn store8_f32(v: [f32; 8], dst: &mut [f32; 8]) {
    *dst = v;
  }

  #[inline(always)]
  fn store8_f64(v: [f64; 8], dst: &mut [f32; 8]) {
    *dst = v.map(|x| x as f32);
  }
}

impl PowerOut for f64 {
  #[inline(always)]
  fn store8_f32(v: [f32; 8], dst: &mut [f64; 8]) {
    *dst = v.map(|x| x as f64);
  }

  #[inline(always)]
  fn store8_f64(v: [f64; 8], dst: &mut [f64; 8]) {
    *dst = v;
  }
}

#[derive(Clone, Copy)]
enum Radix {
  R2,
  R4,
  R5,
}

impl Radix {
  const fn factor(self) -> usize {
    match self {
      Self::R2 => 2,
      Self::R4 => 4,
      Self::R5 => 5,
    }
  }
}

#[derive(Clone, Copy)]
enum Stage0 {
  Radix4,
  Radix5,
}

enum Stage<F> {
  Radix2 { stride: usize, tw: Vec<[F; 2]> },
  Radix4 { stride: usize, tw: Vec<[F; 6]> },
  Radix5 { stride: usize, tw: Vec<[F; 8]> },
}

/// 8-frame batched real-to-complex FFT of even length `n >= 8` whose half `n / 2` factors into
/// 2 and 5 (covers GigaAM's 320, Whisper's 400, and Parakeet's 512).
pub(crate) struct Rfft8<F: FftFloat> {
  n: usize,
  /// Radix of stage 0 (4 or 5, fused with the windowed gather).
  stage0: Stage0,
  /// `2 * perm[i]` for `i in 0..n/2`: the even sample index of digit-reversed pair `i`.
  perm2: Vec<u32>,
  /// In-place mixed-radix stages after stage 0.
  stages: Vec<Stage<F>>,
  /// `(cos(2πk/n), sin(2πk/n))` for `k = 1..n/4`, used to unpack the real spectrum.
  unpack: Vec<[F; 2]>,
}

impl<F: FftFloat> Rfft8<F> {
  pub fn new(n: usize) -> Self {
    assert!(n >= 8 && n.is_multiple_of(2), "Rfft8 needs an even length >= 8, got {n}");
    let m = n / 2;
    let mut rem = m;
    let mut radices = Vec::new();
    while rem.is_multiple_of(5) {
      radices.push(Radix::R5);
      rem /= 5;
    }
    while rem.is_multiple_of(4) {
      radices.push(Radix::R4);
      rem /= 4;
    }
    while rem.is_multiple_of(2) {
      radices.push(Radix::R2);
      rem /= 2;
    }
    assert_eq!(rem, 1, "Rfft8 length {n} has unsupported odd factor {rem}");

    let mut perm2 = vec![0u32; m];
    for (i, slot) in perm2.iter_mut().enumerate() {
      let (mut x, mut p) = (i, 0usize);
      for &r in &radices {
        let factor = r.factor();
        p = p * factor + x % factor;
        x /= factor;
      }
      *slot = (2 * p) as u32;
    }

    let trig = |num: usize, den: usize| -> (F, F) {
      let phase = std::f64::consts::TAU * num as f64 / den as f64;
      (F::from_f64(phase.cos()), F::from_f64(phase.sin()))
    };

    let stage0 = match radices[0] {
      Radix::R4 => Stage0::Radix4,
      Radix::R5 => Stage0::Radix5,
      Radix::R2 => panic!("Rfft8 length {n} requires stage0 radix 4 or 5"),
    };
    let mut stages = Vec::with_capacity(radices.len().saturating_sub(1));
    let mut stride = radices[0].factor();
    for &r in &radices[1..] {
      let group = r.factor() * stride;
      let stage = match r {
        Radix::R2 => {
          let tw = (0..stride)
            .map(|u| {
              let (c, s) = trig(u, group);
              [c, s]
            })
            .collect();
          Stage::Radix2 { stride, tw }
        }
        Radix::R4 => {
          let tw = (0..stride)
            .map(|u| {
              let (c1, s1) = trig(u, group);
              let (c2, s2) = trig(2 * u, group);
              let (c3, s3) = trig(3 * u, group);
              [c1, s1, c2, s2, c3, s3]
            })
            .collect();
          Stage::Radix4 { stride, tw }
        }
        Radix::R5 => {
          let tw = (0..stride)
            .map(|u| {
              let (c1, s1) = trig(u, group);
              let (c2, s2) = trig(2 * u, group);
              let (c3, s3) = trig(3 * u, group);
              let (c4, s4) = trig(4 * u, group);
              [c1, s1, c2, s2, c3, s3, c4, s4]
            })
            .collect();
          Stage::Radix5 { stride, tw }
        }
      };
      stages.push(stage);
      stride = group;
    }

    let unpack = (1..=(m - 1) / 2)
      .map(|k| {
        let (c, s) = trig(k, n);
        [c, s]
      })
      .collect();
    Self { n, stage0, perm2, stages, unpack }
  }

  /// Packs eight `n`-sample frames multiplied by `window` (`n` long) directly through stage 0 into
  /// `re` and `im` (`n / 2` long each), then computes their power spectra `power` (`n / 2 + 1`).
  pub fn power_windowed<P: PowerOut>(
    &self,
    frames: [&[F]; 8],
    window: &[F],
    re: &mut [[F; 8]],
    im: &mut [[F; 8]],
    power: &mut [[P; 8]],
  ) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
      // SAFETY: AVX2 support was verified at runtime above.
      return unsafe { self.power_windowed_avx2(frames, window, re, im, power) };
    }
    let n = self.n;
    let m = n / 2;
    let fs = std::array::from_fn(|l| &frames[l][..n]);
    let w = &window[..n];
    let (re, im) = (&mut re[..m], &mut im[..m]);
    match self.stage0 {
      Stage0::Radix5 => load_stage_r5(fs, w, &self.perm2, re, im),
      Stage0::Radix4 => load_stage_r4(fs, w, &self.perm2, re, im),
    }
    for stage in &self.stages {
      match stage {
        Stage::Radix2 { stride, tw } => stage_r2(re, im, *stride, tw),
        Stage::Radix4 { stride, tw } => stage_r4(re, im, *stride, tw),
        Stage::Radix5 { stride, tw } => stage_r5(re, im, *stride, tw),
      }
    }
    self.unpack_power(re, im, &mut power[..=m]);
  }

  #[cfg(target_arch = "x86_64")]
  #[target_feature(enable = "avx2")]
  fn power_windowed_avx2<P: PowerOut>(
    &self,
    frames: [&[F]; 8],
    window: &[F],
    re: &mut [[F; 8]],
    im: &mut [[F; 8]],
    power: &mut [[P; 8]],
  ) {
    let n = self.n;
    let m = n / 2;
    let fs = std::array::from_fn(|l| &frames[l][..n]);
    let w = &window[..n];
    let (re, im) = (&mut re[..m], &mut im[..m]);
    match self.stage0 {
      Stage0::Radix5 => load_stage_r5_body(fs, w, &self.perm2, re, im),
      Stage0::Radix4 => load_stage_r4_body(fs, w, &self.perm2, re, im),
    }
    for stage in &self.stages {
      match stage {
        Stage::Radix2 { stride, tw } => stage_r2_body(re, im, *stride, tw),
        Stage::Radix4 { stride, tw } => stage_r4_body(re, im, *stride, tw),
        Stage::Radix5 { stride, tw } => stage_r5_body(re, im, *stride, tw),
      }
    }
    self.unpack_power_body(re, im, &mut power[..=m]);
  }

  #[inline(never)]
  fn unpack_power<P: PowerOut>(&self, re: &[[F; 8]], im: &[[F; 8]], power: &mut [[P; 8]]) {
    self.unpack_power_body(re, im, power);
  }

  #[inline(always)]
  fn unpack_power_body<P: PowerOut>(&self, re: &[[F; 8]], im: &[[F; 8]], power: &mut [[P; 8]]) {
    let m = self.n / 2;
    let half = m / 2;
    let (r0, i0) = (re[0], im[0]);
    let (mut dc, mut nyq) = ([F::ZERO; 8], [F::ZERO; 8]);
    for l in 0..8 {
      let a = r0[l] + i0[l];
      let b = r0[l] - i0[l];
      dc[l] = a * a;
      nyq[l] = b * b;
    }
    F::store_power8(dc, &mut power[0]);
    F::store_power8(nyq, &mut power[m]);
    if m.is_multiple_of(2) {
      let (rm, imv) = (re[half], im[half]);
      let mut pm = [F::ZERO; 8];
      for l in 0..8 {
        pm[l] = F::fma(rm[l], rm[l], imv[l] * imv[l]);
      }
      F::store_power8(pm, &mut power[half]);
    }

    let pairs = (m - 1) / 2;
    let (p_lo, p_hi) = power[1..m].split_at_mut(pairs);
    let hi_start = p_hi.len() - pairs;
    let p_hi = &mut p_hi[hi_start..];
    let re_lo = &re[1..1 + pairs];
    let re_hi = &re[m - pairs..m];
    let im_lo = &im[1..1 + pairs];
    let im_hi = &im[m - pairs..m];
    for ((((&ar, &ai), (&br, &bi)), (pk, pmk)), &[c, s]) in re_lo
      .iter()
      .zip(im_lo)
      .zip(re_hi.iter().rev().zip(im_hi.iter().rev()))
      .zip(p_lo.iter_mut().zip(p_hi.iter_mut().rev()))
      .zip(&self.unpack)
    {
      let (mut vk, mut vmk) = ([F::ZERO; 8], [F::ZERO; 8]);
      for l in 0..8 {
        let er = ar[l] + br[l];
        let ei = ai[l] - bi[l];
        let or = ai[l] + bi[l];
        let oi = br[l] - ar[l];
        let tr = F::fma(oi, s, or * c);
        let ti = F::fma(-or, s, oi * c);
        let xkr = (er + tr) * F::HALF;
        let xki = (ei + ti) * F::HALF;
        let xmr = (er - tr) * F::HALF;
        let xmi = (ti - ei) * F::HALF;
        vk[l] = F::fma(xkr, xkr, xki * xki);
        vmk[l] = F::fma(xmr, xmr, xmi * xmi);
      }
      F::store_power8(vk, pk);
      F::store_power8(vmk, pmk);
    }
  }
}

#[inline(always)]
fn gather_pair8<F: FftFloat>(fs: [&[F]; 8], p: usize) -> ([F; 8], [F; 8]) {
  let (a0, a1) = (&fs[0][p..p + 2], &fs[1][p..p + 2]);
  let (a2, a3) = (&fs[2][p..p + 2], &fs[3][p..p + 2]);
  let (a4, a5) = (&fs[4][p..p + 2], &fs[5][p..p + 2]);
  let (a6, a7) = (&fs[6][p..p + 2], &fs[7][p..p + 2]);
  (
    [a0[0], a1[0], a2[0], a3[0], a4[0], a5[0], a6[0], a7[0]],
    [a0[1], a1[1], a2[1], a3[1], a4[1], a5[1], a6[1], a7[1]],
  )
}

#[inline(always)]
fn gather_windowed_group<F: FftFloat, const R: usize>(
  fs: [&[F]; 8],
  w: &[F],
  ps: &[u32; R],
) -> ([[F; 8]; R], [[F; 8]; R]) {
  let (mut zr, mut zi) = ([[F::ZERO; 8]; R], [[F::ZERO; 8]; R]);
  for (k, &p) in ps.iter().enumerate() {
    let p = p as usize;
    let (gr, gi) = gather_pair8(fs, p);
    let (wr, wi) = (w[p], w[p + 1]);
    for l in 0..8 {
      zr[k][l] = gr[l] * wr;
      zi[k][l] = gi[l] * wi;
    }
  }
  (zr, zi)
}

#[inline(always)]
fn butterfly_r4<F: FftFloat>(zr: [[F; 8]; 4], zi: [[F; 8]; 4]) -> ([[F; 8]; 4], [[F; 8]; 4]) {
  let (mut yr, mut yi) = ([[F::ZERO; 8]; 4], [[F::ZERO; 8]; 4]);
  for l in 0..8 {
    let (a0r, a0i) = (zr[0][l] + zr[2][l], zi[0][l] + zi[2][l]);
    let (a1r, a1i) = (zr[0][l] - zr[2][l], zi[0][l] - zi[2][l]);
    let (b0r, b0i) = (zr[1][l] + zr[3][l], zi[1][l] + zi[3][l]);
    let (b1r, b1i) = (zr[1][l] - zr[3][l], zi[1][l] - zi[3][l]);
    yr[0][l] = a0r + b0r;
    yi[0][l] = a0i + b0i;
    yr[1][l] = a1r + b1i;
    yi[1][l] = a1i - b1r;
    yr[2][l] = a0r - b0r;
    yi[2][l] = a0i - b0i;
    yr[3][l] = a1r - b1i;
    yi[3][l] = a1i + b1r;
  }
  (yr, yi)
}

#[inline(always)]
fn load_stage_r4_body<F: FftFloat>(
  fs: [&[F]; 8],
  w: &[F],
  perm2: &[u32],
  re: &mut [[F; 8]],
  im: &mut [[F; 8]],
) {
  for ((gr, gi), ps) in re
    .as_chunks_mut::<4>()
    .0
    .iter_mut()
    .zip(im.as_chunks_mut::<4>().0)
    .zip(perm2.as_chunks::<4>().0)
  {
    let (zr, zi) = gather_windowed_group(fs, w, ps);
    let (yr, yi) = butterfly_r4(zr, zi);
    gr.copy_from_slice(&yr);
    gi.copy_from_slice(&yi);
  }
}

#[inline(never)]
fn load_stage_r4<F: FftFloat>(
  fs: [&[F]; 8],
  w: &[F],
  perm2: &[u32],
  re: &mut [[F; 8]],
  im: &mut [[F; 8]],
) {
  load_stage_r4_body(fs, w, perm2, re, im);
}

#[inline(always)]
fn butterfly_r5<F: FftFloat>(zr: [[F; 8]; 5], zi: [[F; 8]; 5]) -> ([[F; 8]; 5], [[F; 8]; 5]) {
  let (mut yr, mut yi) = ([[F::ZERO; 8]; 5], [[F::ZERO; 8]; 5]);
  for l in 0..8 {
    let (z0r, z0i) = (zr[0][l], zi[0][l]);
    let (z1r, z1i) = (zr[1][l], zi[1][l]);
    let (z2r, z2i) = (zr[2][l], zi[2][l]);
    let (z3r, z3i) = (zr[3][l], zi[3][l]);
    let (z4r, z4i) = (zr[4][l], zi[4][l]);
    let (t1r, t1i) = (z1r + z4r, z1i + z4i);
    let (t2r, t2i) = (z2r + z3r, z2i + z3i);
    let (t3r, t3i) = (z1r - z4r, z1i - z4i);
    let (t4r, t4i) = (z2r - z3r, z2i - z3i);
    yr[0][l] = z0r + (t1r + t2r);
    yi[0][l] = z0i + (t1i + t2i);
    let m1r = F::fma(t2r, F::C2, F::fma(t1r, F::C1, z0r));
    let m1i = F::fma(t2i, F::C2, F::fma(t1i, F::C1, z0i));
    let m2r = F::fma(t2r, F::C1, F::fma(t1r, F::C2, z0r));
    let m2i = F::fma(t2i, F::C1, F::fma(t1i, F::C2, z0i));
    let m3r = F::fma(t4i, F::S2, t3i * F::S1);
    let m3i = F::fma(t4r, F::S2, t3r * F::S1);
    let m4r = F::fma(-t4i, F::S1, t3i * F::S2);
    let m4i = F::fma(-t4r, F::S1, t3r * F::S2);
    yr[1][l] = m1r + m3r;
    yi[1][l] = m1i - m3i;
    yr[2][l] = m2r + m4r;
    yi[2][l] = m2i - m4i;
    yr[3][l] = m2r - m4r;
    yi[3][l] = m2i + m4i;
    yr[4][l] = m1r - m3r;
    yi[4][l] = m1i + m3i;
  }
  (yr, yi)
}

#[inline(always)]
fn load_stage_r5_body<F: FftFloat>(
  fs: [&[F]; 8],
  w: &[F],
  perm2: &[u32],
  re: &mut [[F; 8]],
  im: &mut [[F; 8]],
) {
  for ((gr, gi), ps) in re
    .as_chunks_mut::<5>()
    .0
    .iter_mut()
    .zip(im.as_chunks_mut::<5>().0)
    .zip(perm2.as_chunks::<5>().0)
  {
    let (zr, zi) = gather_windowed_group(fs, w, ps);
    let (yr, yi) = butterfly_r5(zr, zi);
    gr.copy_from_slice(&yr);
    gi.copy_from_slice(&yi);
  }
}

#[inline(never)]
fn load_stage_r5<F: FftFloat>(
  fs: [&[F]; 8],
  w: &[F],
  perm2: &[u32],
  re: &mut [[F; 8]],
  im: &mut [[F; 8]],
) {
  load_stage_r5_body(fs, w, perm2, re, im);
}

#[inline(always)]
fn stage_r2_body<F: FftFloat>(re: &mut [[F; 8]], im: &mut [[F; 8]], stride: usize, tw: &[[F; 2]]) {
  let tw = &tw[..stride];
  for (gr, gi) in re.chunks_exact_mut(2 * stride).zip(im.chunks_exact_mut(2 * stride)) {
    let (r0, r1) = gr.split_at_mut(stride);
    let (i0, i1) = gi.split_at_mut(stride);
    for ((((a, b), c), d), &[wc, ws]) in
      r0.iter_mut().zip(r1.iter_mut()).zip(i0.iter_mut()).zip(i1.iter_mut()).zip(tw)
    {
      let (xa, xb, xc, xd) = (*a, *b, *c, *d);
      let (mut ya, mut yb, mut yc, mut yd) =
        ([F::ZERO; 8], [F::ZERO; 8], [F::ZERO; 8], [F::ZERO; 8]);
      for l in 0..8 {
        let tr = F::fma(xd[l], ws, xb[l] * wc);
        let ti = F::fma(-xb[l], ws, xd[l] * wc);
        ya[l] = xa[l] + tr;
        yb[l] = xa[l] - tr;
        yc[l] = xc[l] + ti;
        yd[l] = xc[l] - ti;
      }
      *a = ya;
      *b = yb;
      *c = yc;
      *d = yd;
    }
  }
}

#[inline(never)]
fn stage_r2<F: FftFloat>(re: &mut [[F; 8]], im: &mut [[F; 8]], stride: usize, tw: &[[F; 2]]) {
  stage_r2_body(re, im, stride, tw);
}

#[inline(always)]
fn stage_r4_body<F: FftFloat>(re: &mut [[F; 8]], im: &mut [[F; 8]], stride: usize, tw: &[[F; 6]]) {
  let tw = &tw[..stride];
  for (gr, gi) in re.chunks_exact_mut(4 * stride).zip(im.chunks_exact_mut(4 * stride)) {
    let (r0, rest) = gr.split_at_mut(stride);
    let (r1, rest) = rest.split_at_mut(stride);
    let (r2, r3) = rest.split_at_mut(stride);
    let (i0, rest) = gi.split_at_mut(stride);
    let (i1, rest) = rest.split_at_mut(stride);
    let (i2, i3) = rest.split_at_mut(stride);
    let (yr, yi) = butterfly_r4([r0[0], r1[0], r2[0], r3[0]], [i0[0], i1[0], i2[0], i3[0]]);
    (r0[0], r1[0], r2[0], r3[0]) = (yr[0], yr[1], yr[2], yr[3]);
    (i0[0], i1[0], i2[0], i3[0]) = (yi[0], yi[1], yi[2], yi[3]);
    for (u, &[c1, s1, c2, s2, c3, s3]) in tw.iter().enumerate().skip(1) {
      let (x0r, x1r, x2r, x3r) = (r0[u], r1[u], r2[u], r3[u]);
      let (x0i, x1i, x2i, x3i) = (i0[u], i1[u], i2[u], i3[u]);
      let (mut y0r, mut y1r, mut y2r, mut y3r) =
        ([F::ZERO; 8], [F::ZERO; 8], [F::ZERO; 8], [F::ZERO; 8]);
      let (mut y0i, mut y1i, mut y2i, mut y3i) =
        ([F::ZERO; 8], [F::ZERO; 8], [F::ZERO; 8], [F::ZERO; 8]);
      for l in 0..8 {
        let (z0r, z0i) = (x0r[l], x0i[l]);
        let (z1r, z1i) = (F::fma(x1i[l], s1, x1r[l] * c1), F::fma(-x1r[l], s1, x1i[l] * c1));
        let (z2r, z2i) = (F::fma(x2i[l], s2, x2r[l] * c2), F::fma(-x2r[l], s2, x2i[l] * c2));
        let (z3r, z3i) = (F::fma(x3i[l], s3, x3r[l] * c3), F::fma(-x3r[l], s3, x3i[l] * c3));
        let (a0r, a0i) = (z0r + z2r, z0i + z2i);
        let (a1r, a1i) = (z0r - z2r, z0i - z2i);
        let (b0r, b0i) = (z1r + z3r, z1i + z3i);
        let (b1r, b1i) = (z1r - z3r, z1i - z3i);
        y0r[l] = a0r + b0r;
        y0i[l] = a0i + b0i;
        y1r[l] = a1r + b1i;
        y1i[l] = a1i - b1r;
        y2r[l] = a0r - b0r;
        y2i[l] = a0i - b0i;
        y3r[l] = a1r - b1i;
        y3i[l] = a1i + b1r;
      }
      r0[u] = y0r;
      r1[u] = y1r;
      r2[u] = y2r;
      r3[u] = y3r;
      i0[u] = y0i;
      i1[u] = y1i;
      i2[u] = y2i;
      i3[u] = y3i;
    }
  }
}

#[inline(never)]
fn stage_r4<F: FftFloat>(re: &mut [[F; 8]], im: &mut [[F; 8]], stride: usize, tw: &[[F; 6]]) {
  stage_r4_body(re, im, stride, tw);
}

#[inline(always)]
fn stage_r5_body<F: FftFloat>(re: &mut [[F; 8]], im: &mut [[F; 8]], stride: usize, tw: &[[F; 8]]) {
  let tw = &tw[..stride];
  for (gr, gi) in re.chunks_exact_mut(5 * stride).zip(im.chunks_exact_mut(5 * stride)) {
    let (r0, rest) = gr.split_at_mut(stride);
    let (r1, rest) = rest.split_at_mut(stride);
    let (r2, rest) = rest.split_at_mut(stride);
    let (r3, r4) = rest.split_at_mut(stride);
    let (i0, rest) = gi.split_at_mut(stride);
    let (i1, rest) = rest.split_at_mut(stride);
    let (i2, rest) = rest.split_at_mut(stride);
    let (i3, i4) = rest.split_at_mut(stride);
    let (yr, yi) =
      butterfly_r5([r0[0], r1[0], r2[0], r3[0], r4[0]], [i0[0], i1[0], i2[0], i3[0], i4[0]]);
    (r0[0], r1[0], r2[0], r3[0], r4[0]) = (yr[0], yr[1], yr[2], yr[3], yr[4]);
    (i0[0], i1[0], i2[0], i3[0], i4[0]) = (yi[0], yi[1], yi[2], yi[3], yi[4]);
    for (u, &[c1, s1, c2, s2, c3, s3, c4, s4]) in tw.iter().enumerate().skip(1) {
      let (x0r, x1r, x2r, x3r, x4r) = (r0[u], r1[u], r2[u], r3[u], r4[u]);
      let (x0i, x1i, x2i, x3i, x4i) = (i0[u], i1[u], i2[u], i3[u], i4[u]);
      let mut zr = [x0r, [F::ZERO; 8], [F::ZERO; 8], [F::ZERO; 8], [F::ZERO; 8]];
      let mut zi = [x0i, [F::ZERO; 8], [F::ZERO; 8], [F::ZERO; 8], [F::ZERO; 8]];
      for l in 0..8 {
        zr[1][l] = F::fma(x1i[l], s1, x1r[l] * c1);
        zi[1][l] = F::fma(-x1r[l], s1, x1i[l] * c1);
        zr[2][l] = F::fma(x2i[l], s2, x2r[l] * c2);
        zi[2][l] = F::fma(-x2r[l], s2, x2i[l] * c2);
        zr[3][l] = F::fma(x3i[l], s3, x3r[l] * c3);
        zi[3][l] = F::fma(-x3r[l], s3, x3i[l] * c3);
        zr[4][l] = F::fma(x4i[l], s4, x4r[l] * c4);
        zi[4][l] = F::fma(-x4r[l], s4, x4i[l] * c4);
      }
      let (yr, yi) = butterfly_r5(zr, zi);
      r0[u] = yr[0];
      r1[u] = yr[1];
      r2[u] = yr[2];
      r3[u] = yr[3];
      r4[u] = yr[4];
      i0[u] = yi[0];
      i1[u] = yi[1];
      i2[u] = yi[2];
      i3[u] = yi[3];
      i4[u] = yi[4];
    }
  }
}

#[inline(never)]
fn stage_r5<F: FftFloat>(re: &mut [[F; 8]], im: &mut [[F; 8]], stride: usize, tw: &[[F; 8]]) {
  stage_r5_body(re, im, stride, tw);
}

#[cfg(test)]
mod tests {
  use super::Rfft8;

  fn check_rfft8(n: usize) {
    let frames: [Vec<f32>; 8] = std::array::from_fn(|l| {
      (0..n).map(|i| (((i + l * 37) * 7919 % 1000) as f32 / 500.0 - 1.0) * 0.3).collect()
    });
    let window: Vec<f32> = (0..n)
      .map(|i| (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / n as f64).cos()) as f32)
      .collect();
    let m = n / 2;
    let mut re = vec![[0f32; 8]; m];
    let mut im = vec![[0f32; 8]; m];
    let mut power = vec![[0f32; 8]; m + 1];
    let refs: [&[f32]; 8] = std::array::from_fn(|l| &frames[l][..]);
    Rfft8::new(n).power_windowed(refs, &window, &mut re, &mut im, &mut power);
    for l in 0..8 {
      for (k, p) in power.iter().enumerate() {
        let (mut want_re, mut want_im) = (0f64, 0f64);
        for i in 0..n {
          let v = frames[l][i] as f64 * window[i] as f64;
          let phase = std::f64::consts::TAU * (k * i % n) as f64 / n as f64;
          want_re += v * phase.cos();
          want_im -= v * phase.sin();
        }
        let want = want_re * want_re + want_im * want_im;
        let got = p[l] as f64;
        assert!((got - want).abs() < 1e-3, "Rfft8 n={n} frame={l} bin={k}: got {got}, want {want}");
      }
    }
  }

  #[test]
  fn matches_a_dft() {
    for n in [8, 10, 320, 400, 512] {
      check_rfft8(n);
    }
    let n = 512;
    let frames: [Vec<f64>; 8] = std::array::from_fn(|l| {
      (0..n).map(|i| (((i + l * 37) * 7919 % 1000) as f64 / 500.0 - 1.0) * 0.3).collect()
    });
    let window: Vec<f64> =
      (0..n).map(|i| 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / n as f64).cos()).collect();
    let (mut re, mut im, mut power) =
      (vec![[0f64; 8]; n / 2], vec![[0f64; 8]; n / 2], vec![[0f32; 8]; n / 2 + 1]);
    let refs: [&[f64]; 8] = std::array::from_fn(|l| &frames[l][..]);
    Rfft8::new(n).power_windowed(refs, &window, &mut re, &mut im, &mut power);
    for l in 0..8 {
      for (k, p) in power.iter().enumerate() {
        let (mut want_re, mut want_im) = (0f64, 0f64);
        for i in 0..n {
          let v = frames[l][i] * window[i];
          let phase = std::f64::consts::TAU * (k * i % n) as f64 / n as f64;
          want_re += v * phase.cos();
          want_im -= v * phase.sin();
        }
        let want = (want_re * want_re + want_im * want_im) as f32;
        assert!((p[l] - want).abs() < 1e-5, "Rfft8<f64> frame={l} bin={k}");
      }
    }
  }

  #[test]
  fn f64_power_output_keeps_f64_precision() {
    let above_one = f64::from_bits(1.0f64.to_bits() + 1);
    let input = [above_one; 8];
    let mut output = [0.0f64; 8];
    <f64 as super::FftFloat>::store_power8(input, &mut output);
    assert_eq!(output, input);
  }

  #[test]
  fn unpack_power_scales_before_squaring() {
    let mut frame = [0.0f32; 10];
    frame[0] = 1e19;
    let window = [1.0f32; 10];
    let fs = [&frame[..]; 8];
    let (mut re, mut im) = ([[0.0f32; 8]; 5], [[0.0f32; 8]; 5]);
    let mut power = [[0.0f32; 8]; 6];
    Rfft8::new(10).power_windowed(fs, &window, &mut re, &mut im, &mut power);
    for (k, bin) in power.iter().enumerate() {
      assert!(bin[0].is_finite(), "bin {k} overflowed: {}", bin[0]);
      assert!((bin[0] - 1e38).abs() < 1e32, "bin {k}: {}", bin[0]);
    }
  }
}
