// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use std::sync::OnceLock;

use half::f16;

use super::device::{
  COOP, Driver, KernelChoice, PortableReason, Silicon, TensorSkip, Vendor, tensor_chip,
};
use super::pass::AttentionInput;
use super::tiers::{Matrix16, PortableGemmMode, RowTiling};
use super::*;
use crate::gguf::{
  Gguf, q5k_block, quantize_q4_0, quantize_q4_1, quantize_q4_k, quantize_q5_0, quantize_q5_1,
};

/// The portable path, then the fast one (also portable where the adapter doesn't offer it).
fn gpus() -> &'static [Gpu; 2] {
  static GPUS: OnceLock<[Gpu; 2]> = OnceLock::new();
  GPUS.get_or_init(|| {
    // `Gpu::new` honors WAVO_KERNELS, so compare against the plan it would pick, not always
    // the automatic one: a forced portable tier has no fast kernels to check.
    let forced = Forced::parse(
      std::env::var_os("WAVO_KERNELS").as_ref().map(|v| v.to_string_lossy()).as_deref(),
    )
    .unwrap();
    let fast = Gpu::new(true, None).unwrap();
    let f = &fast.fast;
    let ad = adapter().unwrap();
    let ad_info = ad.get_info();
    let facts = AdapterFacts::from_adapter(&ad, &ad_info);
    match KernelPlan::resolve(true, forced, &facts, &ad_info.name).unwrap() {
      KernelPlan::Matrix8(gemm) => {
        assert!(
          (gemm == Metal8Gemm::Tensor || f.gemm.is_some())
            && f.tier == Some(FastTier::Matrix8)
            && f.layer_norm.is_some()
            && f.conv_glu.is_some()
            && f.attention.is_some()
            && f.relative.is_some(),
          "a fast kernel failed its probe"
        );
        assert_eq!(f.has_tensor(), gemm == Metal8Gemm::Tensor, "the tensor GEMM failed its probe");
      }
      KernelPlan::Matrix16(_) => {
        assert!(
          f.gemm.is_some()
            && f.tier.is_some_and(|t| t.matrix_size() == MatrixSize::M16)
            && f.layer_norm.is_none()
            && f.conv_glu.is_none()
            && f.attention.is_some()
            && f.relative.is_some(),
          "a fast kernel failed its probe"
        );
        assert!(f.metal_gemm.is_none());
      }
      KernelPlan::NonCoop { f16_gemm, subgroup_attention } => {
        assert_eq!(fast.kernels.gemm.is_f16(), f16_gemm);
        if subgroup_attention {
          assert!(f.relative.is_some(), "relative_f16 failed its subgroup probe");
          assert!(f.attention.is_some(), "flash_sg failed its subgroup probe");
        }
      }
      KernelPlan::Portable(_) => {}
    }
    [Gpu::new(false, None).unwrap(), fast]
  })
}

#[test]
fn index_past_the_gpus() {
  assert!(matches!(Gpu::new(false, Some(usize::MAX)), Err(Error::Gpu(_))));
}

fn random(n: usize, seed: u32) -> Vec<f32> {
  let mut x = seed.wrapping_mul(2654435761) | 1;
  (0..n)
    .map(|_| {
      x ^= x << 13;
      x ^= x >> 17;
      x ^= x << 5;
      x as f32 / u32::MAX as f32 * 2.0 - 1.0
    })
    .collect()
}

fn up(gpu: &Gpu, data: &[f32]) -> Buffer {
  gpu.upload(data).unwrap()
}

/// Runs `record` with an output buffer that starts as `init`, and returns the output.
fn run(gpu: &Gpu, init: &[f32], record: impl FnOnce(&mut Pass, &Buffer)) -> Vec<f32> {
  let out = gpu.buffer(init.len());
  gpu.write(&out, init);
  let read = gpu.readback(init.len());
  gpu.run(&mut Groups::new(), &out, &read, init.len(), |p| record(p, &out)).unwrap()
}

fn assert_close(got: &[f32], want: &[f32]) {
  assert_near(got, want, 2e-5);
}

fn assert_near(got: &[f32], want: &[f32], tolerance: f32) {
  assert_eq!(got.len(), want.len());
  let scale = want.iter().fold(1f32, |m, x| m.max(x.abs()));
  for (i, (g, w)) in got.iter().zip(want).enumerate() {
    assert!((g - w).abs() <= tolerance * scale, "[{i}]: {g} vs {w}");
  }
}

fn layer_norm(x: &[f32], g: &[f32], b: &[f32]) -> Vec<f32> {
  layer_norm_eps(x, g, b, 1e-5)
}

fn layer_norm_eps(x: &[f32], g: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
  let n = g.len() as f32;
  (x.chunks(g.len()))
    .flat_map(|row| {
      let mean = row.iter().sum::<f32>() / n;
      let var = row.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / n;
      let rstd = 1.0 / (var + eps).sqrt();
      row.iter().zip(g).zip(b).map(move |((x, g), b)| (x - mean) * rstd * g + b)
    })
    .collect()
}

fn silu(x: f32) -> f32 {
  x / (1.0 + (-x).exp())
}

/// As gemm.wgsl's (its constants rounded to f32).
fn gelu(x: f32) -> f32 {
  let z = (std::f32::consts::FRAC_1_SQRT_2 * x).abs();
  let t = 1.0 / (1.0 + 0.327_591_1 * z);
  let p = ((((1.061_405_4 * t - 1.453_152) * t) + 1.421_413_8) * t - 0.284_496_74) * t;
  0.5 * x * (1.0 + x.signum() * (1.0 - (p + 0.254_829_6) * t * (-z * z).exp()))
}

fn epilogue(e: Epilogue, v: f32, c: f32) -> f32 {
  match e {
    Epilogue::Bias => v,
    Epilogue::Silu => silu(v),
    Epilogue::Relu => v.max(0.0),
    Epilogue::Residual(alpha) => c + alpha * v,
    Epilogue::Gelu => gelu(v),
    Epilogue::GeluResidual => c + gelu(v),
    Epilogue::Tanh => v.tanh(),
    Epilogue::SwishR => crate::cpu::ops::swish_r(v),
    Epilogue::SwishL => crate::cpu::ops::swish_l(v),
  }
}

const EPILOGUES: [Epilogue; 9] = [
  Epilogue::Bias,
  Epilogue::Silu,
  Epilogue::Relu,
  Epilogue::Residual(0.5),
  Epilogue::Gelu,
  Epilogue::GeluResidual,
  Epilogue::Tanh,
  Epilogue::SwishR,
  Epilogue::SwishL,
];

/// A random [n][k] weight as each GGUF type the GEMM loads. A block type is empty unless
/// `n * k` is a whole number of its blocks (32, or 256 for the K-quants); callers skip those.
fn weights(n: usize, k: usize) -> [(Type, Vec<u8>); WEIGHT_TYPES] {
  let w = random(n * k, 1);
  GemmWeight::ALL.map(|kind| {
    let ty = kind.gguf_type();
    (ty, weight(&w, ty))
  })
}

/// `w` encoded as GGUF `ty`, or empty when `w` isn't a whole number of its blocks.
fn weight(w: &[f32], ty: Type) -> Vec<u8> {
  let quant = |block: usize, encode: fn(&[f32]) -> Vec<u8>| {
    if w.len().is_multiple_of(block) { encode(w) } else { Vec::new() }
  };
  match ty {
    Type::F32 => bytemuck::cast_slice(w).to_vec(),
    Type::F16 => w.iter().flat_map(|x| f16::from_f32(*x).to_le_bytes()).collect(),
    Type::Q8_0 => (w.chunks(32))
      .flat_map(|block| {
        let d = block.iter().fold(0f32, |m, x| m.max(x.abs())) / 127.0;
        let q = block.iter().map(move |x| (x / d).round() as i8 as u8);
        f16::from_f32(d).to_le_bytes().into_iter().chain(q)
      })
      .collect(),
    Type::Q5_0 => quant(32, quantize_q5_0),
    Type::Q4_0 => quant(32, quantize_q4_0),
    Type::Q4_1 => quant(32, quantize_q4_1),
    Type::Q5_1 => quant(32, quantize_q5_1),
    Type::Q4_K => quant(256, quantize_q4_k),
    Type::Q6_K if w.len().is_multiple_of(256) => q6k_blocks(w.len() / 256),
    Type::Q5_K if w.len().is_multiple_of(256) => q5k_blocks(w.len() / 256),
    Type::Q6_K | Type::Q5_K => Vec::new(),
    Type::BF16 => unreachable!("{ty:?} is not a GEMM weight type"),
  }
}

#[test]
fn gemm_weight_abi() {
  // The numeric IDs are WTYPE in gemm.wgsl and the names are entry points in gemm_tensor.metal:
  // a registry typo must not redefine what the kernels expect.
  let abi = [
    (GemmWeight::F32, 0, "gemm_f32"),
    (GemmWeight::F16, 1, "gemm_f16"),
    (GemmWeight::Q8_0, 2, "gemm_q8"),
    (GemmWeight::Q5_0, 3, "gemm_q5"),
    (GemmWeight::Q4_0, 4, "gemm_q4"),
    (GemmWeight::Q4_1, 5, "gemm_q4_1"),
    (GemmWeight::Q5_1, 6, "gemm_q5_1"),
    (GemmWeight::Q4_K, 7, "gemm_q4_k"),
    (GemmWeight::Q6_K, 8, "gemm_q6_k"),
    (GemmWeight::Q5_K, 9, "gemm_q5_k"),
  ];
  assert_eq!(abi.map(|(w, _, _)| w), GemmWeight::ALL);
  for (w, id, entry) in abi {
    assert_eq!(w as u8 as u32, id, "{w:?}");
    assert_eq!(w.tensor_entry(), entry, "{w:?}");
  }
}

/// A valid Q6_K stream of `count` blocks: finite scales and codes.
fn q6k_blocks(count: usize) -> Vec<u8> {
  let mut out = vec![0u8; count * 210];
  for b in 0..count {
    let block = &mut out[b * 210..(b + 1) * 210];
    block[208..210].copy_from_slice(&f16::from_f32(1.0 / 256.0).to_le_bytes());
    for s in 0..16 {
      block[192 + s] = ((s as i8) - 8) as u8;
    }
    for ip in 0..2 {
      for il in 0..32 {
        let at = 128 * ip + il;
        let code = |i: usize| ((b * 3 + i) % 64) as u8;
        let (c0, c32, c64, c96) = (code(at), code(at + 32), code(at + 64), code(at + 96));
        block[64 * ip + il] = (c0 & 0x0f) | ((c64 & 0x0f) << 4);
        block[64 * ip + 32 + il] = (c32 & 0x0f) | ((c96 & 0x0f) << 4);
        block[128 + 32 * ip + il] =
          (c0 >> 4) | ((c32 >> 4) << 2) | ((c64 >> 4) << 4) | ((c96 >> 4) << 6);
      }
    }
  }
  out
}

/// A valid Q5_K stream of `count` blocks with finite scales.
fn q5k_blocks(count: usize) -> Vec<u8> {
  let mut out = vec![0u8; count * 176];
  for b in 0..count {
    let codes: [u8; 256] = std::array::from_fn(|i| ((b * 5 + i * 3) % 32) as u8);
    let scale: [u8; 8] = std::array::from_fn(|j| ((b + j * 3) % 63) as u8 + 1);
    let min: [u8; 8] = std::array::from_fn(|j| ((b * 2 + j * 5) % 63) as u8);
    let d = (1.0 / 4096.0) * (1 + (b % 4)) as f32;
    let block = q5k_block(d, 1.0 / 64.0, &scale, &min, &codes);
    out[b * 176..(b + 1) * 176].copy_from_slice(&block);
  }
  out
}

#[test]
fn tensor_chips() {
  let names = ["Apple M5", "Apple M5 Pro", "Apple M7 Max", "Apple A19 Pro", "Apple A20"];
  assert!(names.iter().all(|n| tensor_chip(n)));
  let names = ["Apple M2", "Apple M1 Ultra", "Apple A18 Pro", "NVIDIA GeForce RTX 4060", ""];
  assert!(!names.iter().any(|n| tensor_chip(n)));
  // Only the first chip word counts.
  assert!(!tensor_chip("Apple M2 A19"));
}

#[test]
fn device() {
  let device = gpus()[0].info();
  assert!(!device.name.is_empty(), "{device:?}");
  let apis: &[Api] = match std::env::consts::OS {
    "macos" => &[Api::Metal],
    "windows" => &[Api::Vulkan, Api::Dx12],
    _ => &[Api::Vulkan],
  };
  if std::env::var_os("WGPU_BACKEND").is_none() {
    assert!(apis.contains(&device.api), "{device:?}");
  }
  // `gpus` checks that every fast kernel the features allow passes its probe.
  assert_eq!(device.kernels, Kernels::Portable);
  assert_eq!(*gpus()[1].info(), Device { kernels: gpus()[1].info().kernels, ..device.clone() });
  // devices() reports the kernels the adapter allows, before probes; WAVO_KERNELS can force
  // gpus()[1] to another tier, so compare the rest of the device either way.
  let reported = devices(0).unwrap()[0].clone();
  if std::env::var_os("WAVO_KERNELS").is_none() {
    assert_eq!(reported, *gpus()[1].info());
  } else {
    assert_eq!(reported, Device { kernels: reported.kernels, ..gpus()[1].info().clone() });
  }
}

#[test]
fn forced_kernels() {
  let parse = |value| Forced::parse(value).unwrap();
  assert_eq!(parse(None), None);
  assert_eq!(parse(Some("")), None);
  assert_eq!(parse(Some("portable")), Some(Forced::Portable(PortableTile::Rows64)));
  assert_eq!(parse(Some("portable-32")), Some(Forced::Portable(PortableTile::Rows32)));
  assert_eq!(parse(Some("portable-cpu")), Some(Forced::Portable(PortableTile::Cpu)));
  assert_eq!(parse(Some("non-coop")), Some(Forced::NonCoop));
  assert_eq!(parse(Some("compact")), Some(Forced::Compact));
  assert_eq!(parse(Some("matrix8")), Some(Forced::Matrix8));
  assert_eq!(parse(Some("tensor")), Some(Forced::Tensor));

  // Not `bail!`, which says "invalid model".
  let unknown = Forced::parse(Some("Portable"));
  assert!(matches!(unknown, Err(Error::Gpu(e)) if e.contains("\"Portable\"")));

  // Nothing kept: portable and non-coop tiers need no cooperative matrix, the fast ones fail.
  let none = Fast::default();
  assert!(Forced::Portable(PortableTile::Rows64).kept(&none));
  assert!(Forced::NonCoop.kept(&none));
  assert!(Forced::Compact.kept(&none));
  assert!(!Forced::Matrix8.kept(&none) && !Forced::Tensor.kept(&none));
}

#[test]
fn failed_gemm_probe() {
  // A GEMM pair that fails its probe disables only that weight type and leaves the other fast
  // kernels in place.
  let gpu = &gpus()[1];
  let Some(tier) = gpu.fast.tier else {
    return;
  };
  let fg = FastGemm::new(tier);
  let shader = fg.module_for(&gpu.device, GemmWeight::F32, |l, e| panic!("{l}: {e}")).unwrap();
  let mut bad =
    fg.compile_pair(&gpu.device, &gpu.gemm_abi.layout, shader, GemmWeight::F32, None).unwrap();
  // The portable GEMM writes nothing for m = 0.
  let PortableGemm::F32(g) = &gpu.kernels.gemm else {
    panic!("cooperative adapter should use F32 fallback GEMM");
  };
  bad.short = Portable::get_f32_pipe(&gpu.device, g, GemmWeight::F32).clone();
  let mut rejected = Vec::new();
  assert!(gpu.probe_gemm_pair(tier, bad, &mut rejected).is_none());
  assert!(
    rejected.iter().any(|r| r.kernel == KernelId::GemmFast),
    "expected GemmFast probe rejection, got {rejected:?}"
  );

  let facts = kernel::Facts::from_device(&gpu.device, gpu.subgroups, gpu.probed_wave);
  let compiled = compile_fast(&gpu.device, tier, &facts, &gpu.kernels.ops, None).unwrap();
  let expected_ln = compiled.layer_norm.clone();
  let expected_cg = compiled.conv_glu.clone();
  let expected_att = compiled.attention.as_ref().map(|a| a.probe_target().0.clone());
  let expected_rel = compiled.relative.as_ref().map(|r| r.probe_target().0.clone());
  let fast = gpu.probe(tier, compiled);
  assert_eq!(fast.tier, Some(tier));
  assert!(fast.gemm.is_some());
  assert_eq!(fast.layer_norm, expected_ln);
  assert_eq!(fast.conv_glu, expected_cg);
  assert_eq!(fast.attention.as_ref().map(|a| a.probe_target().0.clone()), expected_att);
  assert_eq!(fast.relative.as_ref().map(|r| r.probe_target().0.clone()), expected_rel);
}

#[test]
fn f16_range_checks() {
  assert!(f32_fits_f16(0.0));
  assert!(f32_fits_f16(-0.0));
  assert!(f32_fits_f16(1e-40));
  assert!(f32_fits_f16(65504.0));
  assert!(f32_fits_f16(-65504.0));
  assert!(!f32_fits_f16(65504.004));
  assert!(!f32_fits_f16(65520.0));
  assert!(!f32_fits_f16(65536.0));
  assert!(!f32_fits_f16(-65536.0));
  assert!(!f32_fits_f16(1e20));
  assert!(!f32_fits_f16(f32::MAX));
  assert!(!f32_fits_f16(f32::INFINITY));
  assert!(!f32_fits_f16(f32::NEG_INFINITY));
  assert!(!f32_fits_f16(f32::NAN));

  assert_eq!(f16::from_bits(Q8_MAX_F16_SCALE).to_f32(), 511.75);
  assert_eq!(511.75 * 128.0, 65504.0);
  let q8_fits = |x: f16| q8_scale_abs(x.to_le_bytes()) <= Q8_MAX_F16_SCALE;
  assert!(q8_fits(f16::from_f32(0.0)));
  assert!(q8_fits(f16::from_f32(-0.0)));
  assert!(q8_fits(f16::from_f32(511.75)));
  assert!(q8_fits(f16::from_f32(-511.75)));
  assert!(!q8_fits(f16::from_f32(512.0)));
  assert!(!q8_fits(f16::from_f32(-512.0)));
  assert!(!q8_fits(f16::from_f32(1024.0)));
  assert!(!q8_fits(f16::INFINITY));
  assert!(!q8_fits(f16::NEG_INFINITY));
  assert!(!q8_fits(f16::NAN));

  let src = <kernels::GemmWideKernel as kernel::Kernel>::DEF.wgsl();
  let code: String = src.lines().filter(|l| !l.trim_start().starts_with("//")).collect();
  assert!(code.contains("override AT: u32 = 576u;"));
  assert!(code.contains("var<workgroup> at: array<vec4<f32>, AT>;"));
  assert!(code.contains("var<workgroup> wt: array<vec4<f32>, WT>;"));
  assert!(code.contains("at[i] = v;"));
  assert!(code.contains("wt[i] = v;"));
  assert!(code.contains("return at[i];"));
  assert!(code.contains("return wt[i];"));
  assert!(!code.contains("at16") && !code.contains("wt16"));
  assert!(!code.contains("(pack2x16float("));

  let src16 = <kernels::GemmKernel as kernel::Kernel>::DEF.wgsl();
  let code16: String = src16.lines().filter(|l| !l.trim_start().starts_with("//")).collect();
  assert!(code16.contains("var<workgroup> at16: array<vec2<u32>, AT>;"));
  assert!(code16.contains("var<workgroup> wt16: array<vec2<u32>, WT>;"));
  assert!(code16.contains(">= vec4(0x477ff000u)"));
  assert!(!code16.contains(">= vec4(0x477fe000u)"));
  assert!(code16.contains("fn exact_dot("));

  assert_eq!(tiers::wide_tile(tiers::PortableTile::Rows64, 16_384), (64, 32));
  assert_eq!(tiers::wide_tile(tiers::PortableTile::Rows32, 16_384), (64, 32));
  assert_eq!(tiers::wide_tile(tiers::PortableTile::Rows64, 25_599), (64, 32));
  assert_eq!(tiers::wide_tile(tiers::PortableTile::Rows64, 25_600), (128, 64));
  assert_eq!(tiers::wide_tile(tiers::PortableTile::Rows32, 25_600), (128, 32));
  let (wc, wr) = tiers::wide_tile(tiers::PortableTile::Rows64, 16_384);
  assert!((usize::from(wr) * 9 + usize::from(wc) * 8) * 16 <= 16_384);
}

/// Mirrors `gemm.wgsl`'s `to_half` for values with `|x| >= 2^-14`.
fn to_half_f32(x: f32) -> f32 {
  let b = x.to_bits();
  f32::from_bits((b.wrapping_add(0xfff + ((b >> 13) & 1))) & 0xffff_e000)
}

fn q8_row(scale: f32, q0: i8) -> Vec<u8> {
  let mut b = Vec::with_capacity(34);
  b.extend_from_slice(&f16::from_f32(scale).to_le_bytes());
  b.push(q0 as u8);
  b.resize(34, 0);
  b
}

fn check_gemm_exponent(gpu: &Gpu) {
  // 1. Exact review case: k=32, zero bias, a=[1,0,...], F32 W row=[65536,0,...], plus other
  // out-of-range magnitudes including negative, rounding midpoint, and 1e20.
  let (n, k) = (64, 32);
  let mut w_f32 = vec![0.0f32; n * k];
  w_f32[0] = 65536.0;
  w_f32[k] = -65536.0;
  w_f32[2 * k] = 65520.0;
  w_f32[3 * k] = 1e20;
  let file = Gguf::with_tensors(&[("w", &[k, n], Type::F32, bytemuck::cast_slice(&w_f32))]);
  let l_f32_ovf = gpu.linear(&[file.tensor("w", &[k, n]).unwrap()], &[]).unwrap();
  assert!(!l_f32_ovf.fits_f16);
  if gpu.fast_gemm(&l_f32_ovf, 1).is_none() && !gpu.fast.has_tensor() {
    let mut a = vec![0.0f32; k];
    a[0] = 1.0;
    let ab = up(gpu, &a);
    let got = run(gpu, &vec![0.0; n], |p, out| p.gemm(&ab, &l_f32_ovf, out, 1, Epilogue::Bias));
    assert_eq!(got[0], 65536.0, "{:?}", gpu.info());
    assert_eq!(got[1], -65536.0, "{:?}", gpu.info());
    assert_eq!(got[2], to_half_f32(65520.0), "{:?}", gpu.info());
    assert_eq!(got[3], to_half_f32(1e20), "{:?}", gpu.info());
    assert!(got[4..].iter().all(|&x| x == 0.0));

    // Both activation and weight outside binary16 range.
    let mut a_big = vec![0.0f32; k];
    a_big[0] = 65536.0;
    let ab_big = up(gpu, &a_big);
    let got = run(gpu, &vec![0.0; n], |p, out| p.gemm(&ab_big, &l_f32_ovf, out, 1, Epilogue::Bias));
    assert_eq!(got[0], 65536.0 * 65536.0, "{:?}", gpu.info());
    assert_eq!(got[1], -65536.0 * 65536.0, "{:?}", gpu.info());
  }

  // 2. Q8_0 weights exceeding binary16 range (scale=1024, q=±64 -> ±65536).
  let mut w_q8 = q8_row(1024.0, 64);
  w_q8.extend(q8_row(1024.0, -64));
  w_q8.resize(n * 34, 0);
  let file = Gguf::with_tensors(&[("w", &[k, n], Type::Q8_0, &w_q8)]);
  let l_q8_ovf = gpu.linear(&[file.tensor("w", &[k, n]).unwrap()], &[]).unwrap();
  assert!(!l_q8_ovf.fits_f16);
  if gpu.fast_gemm(&l_q8_ovf, 1).is_none() && !gpu.fast.has_tensor() {
    let mut a = vec![0.0f32; k];
    a[0] = 1.0;
    let ab = up(gpu, &a);
    let got = run(gpu, &vec![0.0; n], |p, out| p.gemm(&ab, &l_q8_ovf, out, 1, Epilogue::Bias));
    assert_eq!(got[0], 65536.0, "Q8_0 overflow {:?}", gpu.info());
    assert_eq!(got[1], -65536.0, "Q8_0 overflow {:?}", gpu.info());
    assert!(got[2..].iter().all(|&x| x == 0.0));
  }

  // 2b. Q6_K block with d=17, scale=127, code=-32 -> -69088 (outside binary16 range).
  {
    let (n, k) = (64, 256);
    let mut w_q6 = vec![0u8; n * 210];
    // Code bytes are stored as q + 32: all zeros => code -32; scale[0] = 127, d = 17.0.
    w_q6[192] = 127;
    w_q6[208..210].copy_from_slice(&f16::from_f32(17.0).to_le_bytes());
    let file = Gguf::with_tensors(&[("w", &[k, n], Type::Q6_K, &w_q6)]);
    let l_q6_ovf = gpu.linear(&[file.tensor("w", &[k, n]).unwrap()], &[]).unwrap();
    assert!(!l_q6_ovf.fits_f16);
    if gpu.fast_gemm(&l_q6_ovf, 1).is_none() && !gpu.fast.has_tensor() {
      let mut a = vec![0.0f32; k];
      a[0] = 1.0;
      let ab = up(gpu, &a);
      let got = run(gpu, &vec![0.0; n], |p, out| p.gemm(&ab, &l_q6_ovf, out, 1, Epilogue::Bias));
      assert_eq!(got[0], to_half_f32(-69088.0), "Q6_K overflow {:?}", gpu.info());
      assert!(got[0].is_finite(), "Q6_K overflow became {}", got[0]);
      assert!(got[1..].iter().all(|&x| x == 0.0));
    }
  }

  // 3. Activation overflow with in-range weights across F32, F16, and Q8_0 (k=32 and k=96,
  // with overflow in the final K step): col 0 multiplies the overflowed activation (1.0), col 1
  // has 0.0 at the overflowed slot and 2.0 at another slot (checks `inf * 0 = NaN` recovery),
  // plus Residual epilogue verifying no double write.
  for kk in [32usize, 96] {
    let ovf_k = kk - 32;
    let mut wf = vec![0.0f32; n * kk];
    wf[ovf_k] = 1.0;
    wf[kk + ovf_k + 1] = 2.0;
    let wf16: Vec<u8> = wf.iter().flat_map(|x| f16::from_f32(*x).to_le_bytes()).collect();
    let wq8: Vec<u8> = wf
      .chunks(32)
      .flat_map(|b| {
        let mut out = f16::from_f32(1.0).to_le_bytes().to_vec();
        out.extend(b.iter().map(|&x| x as i8 as u8));
        out
      })
      .collect();
    let mut a = vec![0.0f32; kk];
    a[ovf_k] = 65520.0;
    a[ovf_k + 1] = 1.0;
    let ab = up(gpu, &a);
    for (ty, bytes) in [
      (Type::F32, bytemuck::cast_slice(&wf)),
      (Type::F16, wf16.as_slice()),
      (Type::Q8_0, wq8.as_slice()),
    ] {
      let file = Gguf::with_tensors(&[("w", &[kk, n], ty, bytes)]);
      let l = gpu.linear(&[file.tensor("w", &[kk, n]).unwrap()], &[]).unwrap();
      assert!(l.fits_f16);
      if gpu.fast_gemm(&l, 1).is_none() && !gpu.fast.has_tensor() {
        let got = run(gpu, &vec![0.0; n], |p, out| p.gemm(&ab, &l, out, 1, Epilogue::Bias));
        assert_eq!(got[0], 65536.0, "{ty:?} k={kk} {:?}", gpu.info());
        assert_eq!(got[1], 2.0, "{ty:?} k={kk} inf*0 recovery {:?}", gpu.info());
        assert!(got[2..].iter().all(|&x| x == 0.0));
        let got =
          run(gpu, &vec![10.0; n], |p, out| p.gemm(&ab, &l, out, 1, Epilogue::Residual(0.5)));
        assert_eq!(got[0], 10.0 + 0.5 * 65536.0, "{ty:?} k={kk} residual {:?}", gpu.info());
        assert_eq!(got[1], 11.0, "{ty:?} k={kk} residual col 1 {:?}", gpu.info());
      }
    }
  }

  // 4. ROWS=64 activation overflow in a0 (row 0 = +65520, row 16 = -65520 on the same thread so
  // `c0 + c1` sums `+inf + -inf = NaN`) and a1 (row 63 = +65536, row 1 = 65519 in-range -> 65504)
  // on gemm_f16.wgsl. For m=64, n=4096: m8*cols=64 and m4*32==m8*64, so F16 picks ROWS=64.
  if gpu.kernels.gemm.is_f16() {
    let (m, n, k) = (64, 4096, 32);
    let mut wf = vec![0.0f32; n * k];
    wf[0] = 1.0;
    wf[k + 1] = 2.0;
    let mut a = vec![0.0f32; m * k];
    a[0] = 65520.0;
    a[1] = 1.0;
    a[k] = 65519.0;
    a[16 * k] = -65520.0;
    a[63 * k] = 65536.0;
    let ab = up(gpu, &a);
    let wf16: Vec<u8> = wf.iter().flat_map(|x| f16::from_f32(*x).to_le_bytes()).collect();
    let wq8: Vec<u8> = wf
      .chunks(32)
      .flat_map(|b| {
        let mut out = f16::from_f32(1.0).to_le_bytes().to_vec();
        out.extend(b.iter().map(|&x| x as i8 as u8));
        out
      })
      .collect();
    for (ty, bytes) in [
      (Type::F32, bytemuck::cast_slice(&wf)),
      (Type::F16, wf16.as_slice()),
      (Type::Q8_0, wq8.as_slice()),
    ] {
      let file = Gguf::with_tensors(&[("w", &[k, n], ty, bytes)]);
      let l = gpu.linear(&[file.tensor("w", &[k, n]).unwrap()], &[]).unwrap();
      assert!(l.fits_f16);
      let got = run(gpu, &vec![0.0; m * n], |p, out| p.gemm(&ab, &l, out, m, Epilogue::Bias));
      assert_eq!(got[0], 65536.0, "ROWS=64 {ty:?} row 0");
      assert_eq!(got[1], 2.0, "ROWS=64 {ty:?} row 0 col 1");
      assert_eq!(got[n], 65504.0, "ROWS=64 {ty:?} row 1 (in-range 65519 -> 65504)");
      assert_eq!(got[16 * n], -65536.0, "ROWS=64 {ty:?} row 16 (+inf + -inf)");
      assert_eq!(got[63 * n], 65536.0, "ROWS=64 {ty:?} row 63");
      assert_eq!(got[2 * n], 0.0, "ROWS=64 {ty:?} row 2");
    }
  }
}

#[test]
fn gemm_preserves_exponent() {
  // Check default portable and fast plans first (e.g. NonCoop F16 on RX 5700 XT, Matrix16
  // small-GEMM Rows32 fallback on Radeon 760M).
  for gpu in gpus() {
    check_gemm_exponent(gpu);
  }
  // Explicitly exercise every applicable portable GEMM mode on the active adapter.
  let ad = adapter().unwrap();
  let info = ad.get_info();
  let facts = AdapterFacts::from_adapter(&ad, &info);
  let mut plans: Vec<KernelPlan> = [PortableTile::Rows64, PortableTile::Rows32, PortableTile::Cpu]
    .into_iter()
    .filter_map(|t| KernelPlan::resolve(true, Some(Forced::Portable(t)), &facts, &info.name).ok())
    .collect();
  if facts.features.contains(wgpu::Features::SHADER_F16) {
    plans.push(KernelPlan::NonCoop { f16_gemm: true, subgroup_attention: false });
  }
  for plan in plans {
    let ad = adapter().unwrap();
    let info = ad.get_info();
    let facts = AdapterFacts::from_adapter(&ad, &info);
    let gpu = Gpu::from_plan(&ad, &info, &facts, plan).unwrap();
    check_gemm_exponent(&gpu);
  }
}

#[test]
fn wide_compact_tile_runs_f32_overflow_and_q5k() {
  let gpu = gpus().first().unwrap();
  let (m, n, k) = (35usize, 128, 256);
  let a = random(m * k, 1);
  let ab = up(gpu, &a);
  let bias = random(n, 2);
  let src = <kernels::GemmWideKernel as kernel::Kernel>::DEF.wgsl();
  let mod_f32 = module(&gpu.device, &src);
  let run_compact = |l: &Linear, ty: GemmWeight| {
    let constants =
      [("WTYPE", ty.wtype()), ("ROWS", 32.0), ("COLS", 64.0), ("AT", 288.0), ("WT", 512.0)];
    let pipe = pipeline_with_layout(
      &gpu.device,
      &mod_f32,
      "gemm_wide_compact",
      "main",
      &constants,
      Some(&gpu.gemm_abi.layout),
      None,
    );
    let weight = l.weight.buffer();
    let scales = l.weight.scales().unwrap_or(&l.bias);
    let params = kernels::GemmParams {
      m: m as u32,
      n: l.cols as u32,
      k: l.k as u32,
      mode: 0,
      alpha: 0.0,
      dual: 0,
      offset: 0,
      src_k: 0,
    };
    let grid = [l.n.div_ceil(64) as u32, m.div_ceil(32) as u32, 1];
    run(gpu, &vec![0.0; m * n], |p, out| {
      let bind = kernels::GemmBind { a4: &ab, norm_w4: &l.bias, c: out, w2: weight, scales };
      p.dispatch_typed_shared::<kernels::Gemm>(&pipe, &gpu.gemm_abi.bgl, &bind, &params, grid);
    })
  };

  // Out-of-range F32 weights across both 64-col tiles and both 32-row tiles.
  let mut w_f32 = vec![0.0f32; n * k];
  w_f32[0] = 65536.0;
  w_f32[65 * k + 7] = -65536.0;
  w_f32[127 * k + 255] = 1e20;
  let file = Gguf::with_tensors(&[("w", &[k, n], Type::F32, bytemuck::cast_slice(&w_f32))]);
  let l_f32 = gpu.linear(&[file.tensor("w", &[k, n]).unwrap()], &bias).unwrap();
  assert!(!l_f32.fits_f16);
  let got = run_compact(&l_f32, GemmWeight::F32);
  let mut want = vec![0.0f32; m * n];
  for r in 0..m {
    for c in 0..n {
      let mut acc = 0.0f32;
      for i in 0..k {
        acc += to_half_f32(a[r * k + i]) * to_half_f32(w_f32[c * k + i]);
      }
      want[r * n + c] = acc + bias[c];
    }
  }
  assert_close(&got, &want);

  // Q5_K weights matching the non-coop F16 fallback path on 16 KiB adapters.
  let q5k_bytes = q5k_blocks(n * k / 256);
  let file = Gguf::with_tensors(&[("w", &[k, n], Type::Q5_K, &q5k_bytes)]);
  let w_q5k = file.tensor("w", &[k, n]).unwrap().to_f32().unwrap();
  let l_q5k = gpu.linear(&[file.tensor("w", &[k, n]).unwrap()], &bias).unwrap();
  let got = run_compact(&l_q5k, GemmWeight::Q5_K);
  let mut want = vec![0.0f32; m * n];
  for r in 0..m {
    for c in 0..n {
      let mut acc = 0.0f32;
      for i in 0..k {
        acc += to_half_f32(a[r * k + i]) * to_half_f32(w_q5k[c * k + i]);
      }
      want[r * n + c] = acc + bias[c];
    }
  }
  assert_close(&got, &want);
}

#[test]
fn gemm() {
  // 164 rows: the GEMM pads them to 192 output columns, which come out as epilogue(0); a
  // 128-wide tile of the fast GEMM passes them. 288 rows (a multiple of 32, not of 64): the rows
  // of c are 288 wide, and a tile passes them too.
  for (n, cols) in [(164, 192), (288, 288)] {
    let k = 96;
    let bias = random(n, 2);
    // 64 more biases: the first 64 outputs again at columns cols.., with no epilogue.
    let dual: Vec<f32> = bias.iter().copied().chain(random(64, 5)).collect();
    // Each weight is stored as two halves stacked along n, like q over k.
    let wd = [k, n / 2];
    for (ty, bytes) in weights(n, k) {
      // A K-quant half may split a block even when the whole matrix is whole blocks.
      if formats::packed_spec(ty).is_some_and(|spec| spec.elems == 256) {
        continue;
      }
      let (w1, w2) = bytes.split_at(bytes.len() / 2);
      let file = Gguf::with_tensors(&[("w1", &wd, ty, w1), ("w2", &wd, ty, w2)]);
      let t = |name| file.tensor(name, &wd).unwrap();
      // The GEMM rounds W to f16.
      let half = |x: &f32| f16::from_f32(*x).to_f32();
      let wf: Vec<f32> = [t("w1").to_f32().unwrap(), t("w2").to_f32().unwrap()].concat();
      let wf: Vec<f32> = wf.iter().map(half).collect();
      // With the bias, without (zeros), and with dual outputs.
      for b in [&bias[..], &[], &dual] {
        let width = if b.len() > n { cols + 64 } else { cols };
        for gpu in gpus() {
          let l = gpu.linear(&[t("w1"), t("w2")], b).unwrap();
          assert_eq!(l.width(), width);
          // 2100 rows take the fast path's 8F-row tiles.
          for m in [1, 37, 70, 2100] {
            let a = random(m * k, 3);
            // Every GEMM rounds a to f16, as kernel_mul_mm does. gemv does not.
            let ar: Vec<f32> = a.iter().map(half).collect();
            // One row more than written: it must stay as it was.
            let c = random(m * width + 1, 4);
            let ab = up(gpu, &a);
            for e in EPILOGUES {
              let dot =
                |r: usize, j: usize| (0..k).map(|x| ar[r * k + x] * wf[j * k + x]).sum::<f32>();
              let want: Vec<f32> = (0..c.len())
                .map(|i| {
                  let (r, j) = (i / width, i % width);
                  if r == m {
                    c[i]
                  } else if j >= cols {
                    b[n + j - cols] + dot(r, j - cols)
                  } else {
                    let v = if j < n { b.get(j).unwrap_or(&0.0) + dot(r, j) } else { 0.0 };
                    epilogue(e, v, c[i])
                  }
                })
                .collect();
              assert_close(&run(gpu, &c, |p, out| p.gemm(&ab, &l, out, m, e)), &want);
            }
          }
        }
      }
    }
  }
}

#[test]
fn layer_norm_and_rope() {
  let (rows, cols, hd) = (37, 192, 48);
  let x = random(rows * cols, 5);
  let (g, b) = (random(cols, 6), random(cols, 7));
  let rope = random(rows * hd, 8);
  let y = layer_norm(&x, &g, &b);
  let yr: Vec<f32> = (0..rows * cols)
    .map(|i| {
      let (t, d, half) = (i / cols, i % hd, hd / 2);
      let (cos, sin) = (rope[t * hd + d % half], rope[t * hd + half + d % half]);
      if d < half { y[i] * cos - y[i + half] * sin } else { y[i] * cos + y[i - half] * sin }
    })
    .collect();
  for gpu in gpus() {
    let n = gpu.channels(&g, &b).unwrap();
    let (xb, rb) = (up(gpu, &x), up(gpu, &rope));
    let zeros = vec![0.0; rows * cols];
    assert_close(&run(gpu, &zeros, |p, y| p.layer_norm(&xb, &n, y, rows, cols, None)), &y);
    let tiny = x.iter().map(|v| v * 1e-3).collect::<Vec<_>>();
    let tiny_b = up(gpu, &tiny);
    let want_1e6 = layer_norm_eps(&tiny, &g, &b, 1e-6);
    assert_close(
      &run(gpu, &zeros, |p, y| p.layer_norm_eps(&tiny_b, &n, y, (rows, cols), None, 1e-6)),
      &want_1e6,
    );
    let got = run(gpu, &zeros[..cols], |p, y| p.layer_norm_row(&xb, &n, y, cols));
    assert_close(&got, &y[..cols]);
    let yb = gpu.buffer(rows * cols);
    let got = run(gpu, &zeros, |p, yr| p.layer_norm(&xb, &n, &yb, rows, cols, Some((&rb, yr, hd))));
    assert_close(&got, &yr);
  }
}

#[test]
fn im2col() {
  // Moonshine's first conv over raw samples: kernel 127, stride 64.
  let shapes =
    [(37, 20, [5, 2, 2]), (37, 20, [3, 1, 1]), (37, 20, [3, 2, 1]), (900, 1, [127, 64, 0])];
  for (t_in, ch, [kernel, stride, pad]) in shapes {
    let x = random(t_in * ch, 9);
    let t_out = (t_in + 2 * pad - kernel) / stride + 1;
    // Rows of 100, 60 or 127 columns, padded with zeros to 128, 64 or 128.
    let width = (ch * kernel).next_multiple_of(32);
    let want: Vec<f32> = (0..t_out * width)
      .map(|i| {
        let (t, c, k) = (i / width, i % width / kernel, i % width % kernel);
        let s = (stride * t + k).wrapping_sub(pad);
        if s < t_in && c < ch { x[s * ch + c] } else { 0.0 }
      })
      .collect();
    for gpu in gpus() {
      let xb = up(gpu, &x);
      let shape = [kernel, stride, pad];
      let got = run(gpu, &vec![0.0; want.len()], |p, col| p.im2col(&xb, col, t_in, ch, shape));
      assert_close(&got, &want);
    }
  }
}

/// The K-quant GEMM, GEMV and embedding checks shared by the Q4_K, Q6_K and Q5_K tests.
/// 64×256 keeps every block inside a row. 8×288 shares a block across rows (2304 weights, nine
/// blocks) and pads the outputs to 64. The embedding case needs a bias buffer at least k long,
/// which 256 rows gives.
fn check_k_gemm(ty: Type, expected_id: u32) {
  let half = |x: &f32| f16::from_f32(*x).to_f32();
  for (n, k, cols) in [(64, 256, 64), (8, 288, 64)] {
    let bytes = weight(&random(n * k, 1), ty);
    let bias = random(n, 2);
    let file = Gguf::with_tensors(&[("w", &[k, n], ty, &bytes)]);
    let t = file.tensor("w", &[k, n]).unwrap();
    let wf = t.to_f32().unwrap();
    let rounded: Vec<f32> = wf.iter().map(half).collect();
    for gpu in gpus() {
      let l = gpu.linear(&[file.tensor("w", &[k, n]).unwrap()], &bias).unwrap();
      assert_eq!(l.weight.kind() as usize, expected_id as usize);
      for m in [1, 37] {
        let a = random(m * k, 3);
        // Portable and fast GEMM both round a to f16. gemv below does not.
        let ar: Vec<f32> = a.iter().map(half).collect();
        let c = random(m * cols + 1, 4);
        let ab = up(gpu, &a);
        for e in [Epilogue::Bias, Epilogue::Silu] {
          let want: Vec<f32> = (0..c.len())
            .map(|i| {
              let (r, j) = (i / cols, i % cols);
              if r == m {
                c[i]
              } else {
                let v = if j < n {
                  bias[j] + (0..k).map(|x| ar[r * k + x] * rounded[j * k + x]).sum::<f32>()
                } else {
                  0.0
                };
                epilogue(e, v, c[i])
              }
            })
            .collect();
          let got = run(gpu, &c, |p, out| p.gemm(&ab, &l, out, m, e));
          assert_close(&got, &want);
        }
      }
      let a = random(k, 3);
      let ab = up(gpu, &a);
      let c = random(3 + cols + 1, 4);
      let want: Vec<f32> = (0..c.len())
        .map(|i| match i.checked_sub(3) {
          Some(j) if j < n => bias[j] + (0..k).map(|x| a[x] * wf[j * k + x]).sum::<f32>(),
          Some(j) if j < cols => 0.0,
          _ => c[i],
        })
        .collect();
      assert_close(&run(gpu, &c, |p, out| p.gemv(&ab, &l, out, Epilogue::Bias, 3)), &want);
    }
  }

  let (n, k) = (256, 256);
  let bytes = weight(&random(n * k, 8), ty);
  let bias = random(n, 2);
  let file = Gguf::with_tensors(&[("w", &[k, n], ty, &bytes)]);
  let wf = file.tensor("w", &[k, n]).unwrap().to_f32().unwrap();
  let pos = random(2 * k, 6);
  for gpu in gpus() {
    let l = gpu.linear(&[file.tensor("w", &[k, n]).unwrap()], &bias).unwrap();
    let pb = up(gpu, &pos);
    let ids = up(gpu, &[f32::from_bits(1), f32::from_bits(7)]);
    let want: Vec<f32> = (0..k).map(|i| wf[7 * k + i] + pos[k + i] + bias[i]).collect();
    assert_close(&run(gpu, &vec![0.0; k], |p, out| p.embed(&l, &pb, out, (&ids, 1), k)), &want);
  }
}

#[test]
fn q4_k_gemm() {
  check_k_gemm(Type::Q4_K, 7);
}

#[test]
fn q6_k_gemm() {
  check_k_gemm(Type::Q6_K, 8);
}

#[test]
fn q5_k_gemm() {
  check_k_gemm(Type::Q5_K, 9);
}

#[test]
fn gemm_padded_k() {
  // k = 40 is padded to 64 at load; input rows are 64 wide with zeros after 40, as from im2col.
  // Q4 and Q5 stay packed. F32, F16, and Q8_0 still gain zero columns in F32. A linear layer
  // refuses the unaligned row: its inputs are not padded.
  let half = |x: &f32| f16::from_f32(*x).to_f32();
  let run_shape = |rows: usize, k: usize, m: usize| {
    let cols = if rows.is_multiple_of(32) { rows } else { rows.next_multiple_of(64) };
    let kp = k.next_multiple_of(32);
    let mut a = random(m * kp, 3);
    a.chunks_mut(kp).for_each(|row| row[k..].fill(0.0));
    for (ty, bytes) in weights(rows, k) {
      // A type whose block doesn't divide `rows * k` (the K-quants here) has no bytes.
      if bytes.is_empty() {
        continue;
      }
      let file = Gguf::with_tensors(&[("w", &[k, rows], ty, &bytes)]);
      let t = file.tensor("w", &[k, rows]).unwrap();
      let wf: Vec<f32> = t.to_f32().unwrap().iter().map(half).collect();
      // Only the 32-element block formats stay packed; the K-quants take the F32 pad.
      let spec = formats::packed_spec(ty).filter(|spec| spec.elems == 32);
      for gpu in gpus() {
        assert!(gpu.linear(std::slice::from_ref(&t), &[]).is_err());
        let l = gpu.conv(file.tensor("w", &[k, rows]).unwrap(), &[]).unwrap();
        assert_eq!(l.k, kp);
        assert_eq!(l.src_k, if spec.is_some() { k } else { 0 });
        let expect_ty = spec.map_or(0, |spec| spec.gemm_weight() as usize);
        assert_eq!(l.weight.kind() as usize, expect_ty, "{ty:?}");
        assert_eq!(l.weight.scales().is_some(), spec.is_some());
        if let Some(spec) = spec {
          let blocks = l.n * k / spec.elems + 1;
          assert_eq!(l.weight.buffer().size(), (blocks * spec.data_bytes) as u64, "{ty:?}");
        }
        // Every GEMM rounds a to f16, as kernel_mul_mm does. gemv does not.
        let ar: Vec<f32> = a.iter().map(half).collect();
        let want: Vec<f32> = (0..m * cols)
          .map(|i| {
            let (r, j) = (i / cols, i % cols);
            if j >= rows { 0.0 } else { (0..k).map(|x| ar[r * kp + x] * wf[j * k + x]).sum() }
          })
          .collect();
        let ab = up(gpu, &a);
        let got = run(gpu, &vec![0.0; m * cols], |p, c| p.gemm(&ab, &l, c, m, Epilogue::Bias));
        assert_close(&got, &want);
      }
    }
  };
  // 64 rows, inner 40: every column of the quad past 40 is padding.
  run_shape(64, 40, 37);
  // 16 rows, inner 34: the quad at column 32 holds two stored codes and two padding lanes,
  // and outputs past the 16 rows are the zero padding rows.
  run_shape(16, 34, 5);
  // One row of 40 is not a whole number of blocks.
  let zeros = [0u8; 18];
  let file = Gguf::with_tensors(&[("w", &[40, 1], Type::Q4_0, &zeros)]);
  match gpus()[0].conv(file.tensor("w", &[40, 1]).unwrap(), &[]) {
    Err(err) => assert!(err.to_string().contains("not a whole number of blocks"), "{err}"),
    Ok(_) => panic!("a partial Q4_0 block was uploaded"),
  }
}

#[test]
fn gemv_and_embed() {
  // 100 rows padded to 128 by `linear`; 288, a multiple of 32, written as they are.
  for (n, cols) in [(100, 128), (288, 288)] {
    let k = 96;
    let bias = random(n, 2);
    let a = random(k, 3);
    let pos = random(2 * k, 6);
    for (ty, bytes) in weights(n, k) {
      // A type whose block doesn't divide `n * k` (the K-quants at 100 rows) has no bytes.
      if bytes.is_empty() {
        continue;
      }
      let file = Gguf::with_tensors(&[("w", &[k, n], ty, &bytes)]);
      let t = file.tensor("w", &[k, n]).unwrap();
      let w = t.to_f32().unwrap();
      for gpu in gpus() {
        let l = gpu.linear(&[file.tensor("w", &[k, n]).unwrap()], &bias).unwrap();
        let ab = up(gpu, &a);
        // Outputs from 3 on, and one past them that stays; the gemv doesn't round W.
        let c = random(3 + cols + 1, 4);
        for e in EPILOGUES {
          let want: Vec<f32> = (0..c.len())
            .map(|i| match i.checked_sub(3) {
              Some(j) if j < n => {
                epilogue(e, bias[j] + (0..k).map(|x| a[x] * w[j * k + x]).sum::<f32>(), c[i])
              }
              Some(j) if j < cols => epilogue(e, 0.0, c[i]),
              _ => c[i],
            })
            .collect();
          assert_close(&run(gpu, &c, |p, out| p.gemv(&ab, &l, out, e, 3)), &want);
        }
        let pb = up(gpu, &pos);
        let ids = up(gpu, &[f32::from_bits(5), f32::from_bits(7)]);
        let want: Vec<f32> = (0..k).map(|i| w[7 * k + i] + pos[k + i] + bias[i]).collect();
        assert_close(&run(gpu, &vec![0.0; k], |p, out| p.embed(&l, &pb, out, (&ids, 1), k)), &want);
        // Rows 1 and 2 from ids[1..3], each plus the same position row; row 0 stays.
        let ids = up(gpu, &[5, 7, 2].map(f32::from_bits));
        let mut want = vec![0.5; k];
        for id in [7, 2] {
          want.extend((0..k).map(|i| w[id * k + i] + pos[k + i] + bias[i]));
        }
        let init = vec![0.5; 3 * k];
        let got = run(gpu, &init, |p, out| p.embed_rows(&l, &pb, (out, 1), (&ids, 1), 2, k));
        assert_close(&got, &want);
      }
    }
  }
}

#[test]
fn gemv_batch_matches_gemv() {
  let k = 256;
  let n = 100;
  let cols = 128;
  let bias = random(n, 21);
  for (ty, bytes) in weights(n, k) {
    let file = Gguf::with_tensors(&[("w", &[k, n], ty, &bytes)]);
    let t = file.tensor("w", &[k, n]).unwrap();
    let w = t.to_f32().unwrap();
    for gpu in gpus() {
      let l = gpu.linear(&[file.tensor("w", &[k, n]).unwrap()], &bias).unwrap();
      for m in [1usize, 3, 8, 11] {
        let a = random(m * k, 30 + m as u32);
        let ab = up(gpu, &a);
        let c = random(m * cols, 40 + m as u32);
        for e in [Epilogue::Bias, Epilogue::Residual(1.0)] {
          let want: Vec<f32> = (0..m * cols)
            .map(|idx| {
              let r = idx / cols;
              let j = idx % cols;
              let raw = if j < n {
                bias[j] + (0..k).map(|x| a[r * k + x] * w[j * k + x]).sum::<f32>()
              } else {
                0.0
              };
              epilogue(e, raw, c[idx])
            })
            .collect();
          let got = run(gpu, &c, |p, out| p.gemv_batch(&ab, &l, out, m, e));
          assert_close(&got, &want);
        }
      }
    }
  }

  // 2D grid: gemv_b8 dispatches [min(wgs, 65535), ceil(wgs / 65535), 1] workgroups, where `wgs`
  // is the padded output width over 8 rows each. `n = 65535 * 8 + 8` gives `wgs = 65536`, so
  // the last workgroup runs at wg.y = 1: the old 65_537 stayed at 8192 workgroups, wg.y = 0.
  // k = 32 and m = 2 keep it cheap.
  let (n, k, m) = (65_535usize * 8 + 8, 32usize, 2usize);
  let bias = random(n, 77);
  let w = random(n * k, 80);
  for ty in [Type::F32, Type::Q8_0] {
    let bytes = weight(&w, ty);
    let file = Gguf::with_tensors(&[("w", &[k, n], ty, &bytes)]);
    let t = file.tensor("w", &[k, n]).unwrap();
    let w = t.to_f32().unwrap();
    for gpu in gpus() {
      let l = gpu.linear(&[file.tensor("w", &[k, n]).unwrap()], &bias).unwrap();
      let wgs = l.cols.div_ceil(8);
      assert_eq!(
        (wgs.min(65_535), wgs.div_ceil(65_535)),
        (65_535, 2),
        "the case must dispatch workgroups at wg.y > 0"
      );
      assert!(n > 65_535 * 8, "rows past the wg.y = 0 boundary");
      let a = random(m * k, 78);
      let ab = up(gpu, &a);
      let c = random(m * l.width(), 79);
      let want: Vec<f32> = (0..m * l.width())
        .map(|idx| {
          let r = idx / l.width();
          let j = idx % l.width();
          let raw = if j < n {
            bias[j] + (0..k).map(|x| a[r * k + x] * w[j * k + x]).sum::<f32>()
          } else {
            0.0
          };
          epilogue(Epilogue::Bias, raw, c[idx])
        })
        .collect();
      let got = run(gpu, &c, |p, out| p.gemv_batch(&ab, &l, out, m, Epilogue::Bias));
      assert_close(&got, &want);
    }
  }
}

#[test]
fn gemv_batch_rms_matches_reference() {
  let (k, pairs, eps) = (256usize, 64usize, 1e-6f32);
  let nw = random(k, 131);
  for (ty, bu) in weights(pairs, k) {
    let (_, bg) = weights(pairs, k).into_iter().find(|(t, _)| *t == ty).unwrap();
    let f_u = Gguf::with_tensors(&[("u", &[k, pairs], ty, &bu)]);
    let f_g = Gguf::with_tensors(&[("g", &[k, pairs], ty, &bg)]);
    let wu = f_u.tensor("u", &[k, pairs]).unwrap().to_f32().unwrap();
    let wg = f_g.tensor("g", &[k, pairs]).unwrap().to_f32().unwrap();
    for gpu in gpus() {
      let ch = gpu.channels(&nw, &vec![0.0; k]).unwrap();
      let plain = gpu.linear(&[f_u.tensor("u", &[k, pairs]).unwrap()], &[]).unwrap();
      let inter = gpu
        .linear_interleaved(
          &f_u.tensor("u", &[k, pairs]).unwrap(),
          &f_g.tensor("g", &[k, pairs]).unwrap(),
        )
        .unwrap();
      let stride = inter.cols / 2;
      for m in [1usize, 2, 3, 4, 8, 11] {
        let a = random(m * k, 140 + m as u32);
        let ab = up(gpu, &a);
        let mut xn = vec![0.0f32; m * k];
        for r in 0..m {
          let row = &a[r * k..(r + 1) * k];
          let rms = (row.iter().map(|v| v * v).sum::<f32>() / k as f32 + eps).sqrt();
          for j in 0..k {
            xn[r * k + j] = row[j] / rms * nw[j];
          }
        }
        let want_plain: Vec<f32> = (0..m * plain.cols)
          .map(|idx| {
            let (r, j) = (idx / plain.cols, idx % plain.cols);
            if j >= pairs {
              return 0.0;
            }
            (0..k).map(|x| xn[r * k + x] * wu[j * k + x]).sum::<f32>()
          })
          .collect();
        let got_plain = run(gpu, &vec![0.0; m * plain.cols], |p, out| {
          p.gemv_batch_rms(&ab, &ch, &plain, out, m, GemvRmsArgs { eps, swiglu: false })
        });
        assert_close(&got_plain, &want_plain);

        let want_sw: Vec<f32> = (0..m * stride)
          .map(|idx| {
            let (r, j) = (idx / stride, idx % stride);
            if j >= pairs {
              return 0.0;
            }
            let upv = (0..k).map(|x| xn[r * k + x] * wu[j * k + x]).sum::<f32>();
            let gate = (0..k).map(|x| xn[r * k + x] * wg[j * k + x]).sum::<f32>();
            silu(gate) * upv
          })
          .collect();
        let got_sw = run(gpu, &vec![0.0; m * stride], |p, out| {
          p.gemv_batch_rms(&ab, &ch, &inter, out, m, GemvRmsArgs { eps, swiglu: true })
        });
        assert_close(&got_sw, &want_sw);
      }
    }
  }
}

#[test]
fn gemv_rms_and_interleaved_swiglu() {
  let eps = 1e-6f32;
  for k in [96, 1024] {
    let half = 64;
    let x = random(k, 11 + k as u32);
    let nw = random(k, 12 + k as u32);
    let rms = (x.iter().map(|v| v * v).sum::<f32>() / k as f32 + eps).sqrt();
    let xn: Vec<f32> = x.iter().zip(&nw).map(|(v, w)| v / rms * w).collect();
    for ((ty, bu), (_, bg)) in weights(half, k)
      .into_iter()
      .zip(weights(half, k))
      .filter(|((ty, _), _)| matches!(ty, Type::F32 | Type::F16 | Type::Q8_0))
    {
      let f_u = Gguf::with_tensors(&[("u", &[k, half], ty, &bu)]);
      let f_g = Gguf::with_tensors(&[("g", &[k, half], ty, &bg)]);
      let wu = f_u.tensor("u", &[k, half]).unwrap().to_f32().unwrap();
      let wg = f_g.tensor("g", &[k, half]).unwrap().to_f32().unwrap();
      let dot_row = |w: &[f32], r: usize| (0..k).map(|i| xn[i] * w[r * k + i]).sum::<f32>();
      let want_rms: Vec<f32> = (0..half).map(|r| dot_row(&wu, r)).collect();
      let want_glu: Vec<f32> = (0..half).map(|r| silu(dot_row(&wg, r)) * dot_row(&wu, r)).collect();
      for gpu in gpus() {
        let nc = gpu.channels(&nw, &vec![0.0; k]).unwrap();
        let xb = up(gpu, &x);
        let lu = gpu.linear(&[f_u.tensor("u", &[k, half]).unwrap()], &[]).unwrap();
        let got = run(gpu, &vec![0.0; half], |p, out| {
          p.gemv_rms(&xb, &nc, &lu, out, 0, GemvRmsArgs { eps, swiglu: false })
        });
        assert_close(&got, &want_rms);

        let lug = gpu
          .linear_interleaved(
            &f_u.tensor("u", &[k, half]).unwrap(),
            &f_g.tensor("g", &[k, half]).unwrap(),
          )
          .unwrap();
        let got = run(gpu, &vec![0.0; half], |p, out| {
          p.gemv_rms(&xb, &nc, &lug, out, 0, GemvRmsArgs { eps, swiglu: true })
        });
        assert_close(&got, &want_glu);
      }
    }
  }
  // Interleaved swiglu_rows_layout over 3 rows of 300 pairs.
  let (rows, ch) = (3, 300);
  let h = random(rows * 2 * ch, 19);
  let want: Vec<f32> = (0..rows * ch)
    .map(|i| {
      let (r, c) = (i / ch, i % ch);
      let base = r * 2 * ch + 2 * c;
      silu(h[base + 1]) * h[base]
    })
    .collect();
  for gpu in gpus() {
    let hb = up(gpu, &h);
    let got =
      run(gpu, &vec![0.0; rows * ch], |p, out| p.swiglu_rows_layout(&hb, out, rows, ch, true));
    assert_close(&got, &want);
  }
}

#[test]
fn gemma3_rms_add_matches_norm_then_add() {
  let eps = 1e-6f32;
  for cols in [256, 300, 1024] {
    let x = random(cols, 21 + cols as u32);
    let t = random(cols, 22 + cols as u32);
    let w = random(cols, 23 + cols as u32);
    let mean = t.iter().map(|v| v * v).sum::<f32>() / cols as f32;
    let r = 1.0 / (mean + eps).sqrt();
    let want: Vec<f32> = x.iter().zip(&t).zip(&w).map(|((x, t), w)| x + t * r * w).collect();
    for gpu in gpus() {
      let tb = up(gpu, &t);
      let ch = gpu.channels(&w, &vec![0.0; cols]).unwrap();
      let got = run(gpu, &x, |p, out| {
        p.g3_rms_add(out, &tb, &ch, G3RmsAddArgs { rows: 1, cols, offset: 0, eps })
      });
      assert_close(&got, &want);
    }
  }
}

#[test]
fn gemma3_kv_pack_and_attend_match_f32() {
  let half = |x: f32| f16::from_f32(x).to_f32();
  // 3 rows at position 297 (n = 300: two key parts), 8 Q heads over 4 K/V heads of 256 (the
  // largest head, where one pair per lane leaves 2 groups), then 4 over 2 of 64 (8 groups);
  // over the whole history and in a window of 8.
  let (rows, pos, cols) = (3usize, 297usize, 320usize);
  let n = pos + rows;
  for (heads, kv_heads, hd) in [(8usize, 4usize, 256usize), (4, 2, 64)] {
    let (q_dim, kv_dim, group) = (heads * hd, kv_heads * hd, heads / kv_heads);
    let (q, k, v) = (
      random(rows * q_dim, 31 + hd as u32),
      random(n * kv_dim, 32 + hd as u32),
      random(n * kv_dim, 33 + hd as u32),
    );
    let k16: Vec<f32> = k.iter().map(|x| half(*x)).collect();
    let v16: Vec<f32> = v.iter().map(|x| half(*x)).collect();
    let scale = 1.0 / (hd as f32).sqrt();
    for window in [0usize, 8] {
      let mut want = vec![0.0; rows * q_dim];
      for r in 0..rows {
        let keys = pos + r + 1;
        let start = if window == 0 { 0 } else { keys.saturating_sub(window) };
        for h in 0..heads {
          let kh = h / group;
          let q_h = &q[r * q_dim + h * hd..][..hd];
          let s: Vec<f32> = (start..keys)
            .map(|j| (0..hd).map(|c| q_h[c] * k16[j * kv_dim + kh * hd + c]).sum::<f32>() * scale)
            .collect();
          let mx = s.iter().fold(f32::MIN, |m, x| m.max(*x));
          let e: Vec<f32> = s.iter().map(|x| (x - mx).exp()).collect();
          let sum: f32 = e.iter().sum();
          for c in 0..hd {
            want[r * q_dim + h * hd + c] = (start..keys)
              .enumerate()
              .map(|(i, j)| e[i] * v16[j * kv_dim + kh * hd + c])
              .sum::<f32>()
              / sum;
          }
        }
      }
      for gpu in gpus() {
        let (qb, k0, v0, k1, v1) = (
          up(gpu, &q),
          up(gpu, &k[..pos * kv_dim]),
          up(gpu, &v[..pos * kv_dim]),
          up(gpu, &k[pos * kv_dim..]),
          up(gpu, &v[pos * kv_dim..]),
        );
        let cache = gpu.buffer(cols * kv_heads * hd);
        // All rows at once, then a row at a time (one row's scratch).
        for &r_len in &[rows, 1] {
          let len = r_len * attend_len(n, heads, hd);
          let part = gpu.buffer(len);
          let got = run(gpu, &vec![0.0; rows * q_dim], |p, o| {
            p.g3_kv_pack(&k0, &v0, &cache, G3KvPackArgs { rows: pos, pos: 0, kv_heads, hd, cols });
            p.g3_kv_pack(&k1, &v1, &cache, G3KvPackArgs { rows, pos, kv_heads, hd, cols });
            p.g3_attend(
              &qb,
              &cache,
              (&part, len),
              o,
              G3AttendArgs {
                keys: [n, cols],
                query: [rows, q_dim],
                heads: [heads, hd, group],
                window,
              },
            );
          });
          for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
              (g - w).abs() < 1e-2,
              "hd {hd}, window {window}, {r_len} rows per pass, [{i}]: {g} vs {w}"
            );
          }
        }
      }
    }
  }
}

#[test]
fn attend_and_pack() {
  let half = |x: f32| f16::from_f32(x).to_f32();
  // Moonshine's heads of 36; the kernel splits the keys into parts of 256.
  let keys = 4100;
  for (heads, hd) in [(2, 40), (3, 36)] {
    let d = heads * hd;
    // Rows of K then V of all heads, f16.
    let kv = random(keys * 2 * d, 7);
    let q = random(d, 8);
    for gpu in gpus() {
      let (qb, xb) = (up(gpu, &q), up(gpu, &kv));
      let cache = gpu.buffer(keys * d);
      let part = gpu.buffer(attend_len(keys, heads, hd));
      for n in [1, 37, 256, 257, 1500, 2049, keys] {
        let mut want = vec![0.0; d];
        for h in 0..heads {
          let s: Vec<f32> = (0..n)
            .map(|j| {
              let k = |c: usize| half(kv[j * 2 * d + h * hd + c]);
              (0..hd).map(|c| half(q[h * hd + c]) * k(c)).sum::<f32>()
            })
            .map(|v| v / (hd as f32).sqrt())
            .collect();
          let mx = s.iter().fold(f32::MIN, |m, x| m.max(*x));
          let e: Vec<f32> = s.iter().map(|x| (x - mx).exp()).collect();
          let sum: f32 = e.iter().sum();
          for c in 0..hd {
            want[h * hd + c] =
              (0..n).map(|j| e[j] * half(kv[j * 2 * d + d + h * hd + c])).sum::<f32>() / sum;
          }
        }
        let got = run(gpu, &vec![0.0; d], |p, o| {
          p.pack(&xb, &cache, PackArgs { src: [0, 2 * d], rows: keys, d, cache: [keys, 0] });
          p.attend(&qb, &cache, &part, o, AttendArgs { cache: [n, keys], heads: [heads, hd, 1] });
        });
        assert_close(&got, &want);
      }
    }
  }
  // Rows of K then V (d = 6) from x[3..], 13 floats apart, into a cache of 7 positions; one row
  // at position 4, or 2 rows at 5 and 6.
  let x = random(3 + 13 * 2, 7);
  let h = |x: f32| f16::from_f32(x).to_bits() as u32;
  for gpu in gpus() {
    let xb = up(gpu, &x);
    for (rows, col) in [(1, 4), (2, 5)] {
      let y = random(7 * 6, 9);
      let got = run(gpu, &y, |p, out| {
        p.pack(&xb, out, PackArgs { src: [3, 13], rows, d: 6, cache: [7, col] })
      });
      let mut want: Vec<u32> = y.iter().map(|v| v.to_bits()).collect();
      for j in 0..rows {
        let pair = |i: usize| h(x[3 + 13 * j + 2 * i]) | h(x[4 + 13 * j + 2 * i]) << 16;
        for i in 0..3 {
          want[i * 7 + col + j] = pair(i);
          want[3 * 7 + (col + j) * 3 + i] = pair(3 + i);
        }
      }
      let got: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
      assert_eq!(got, want, "pack {rows} rows");
    }
  }
}

#[test]
fn attend_rows_causally() {
  let half = |x: f32| f16::from_f32(x).to_f32();
  // 3 rows of 4 query heads of 64 over 2 K/V heads (attend+combine path) and 37 rows of 128
  // dims (flash_causal path), with 7 floats past each row's q.
  for (heads, group, hd, cols, n, rows) in [(4, 2, 64, 600, 530, 3), (4, 2, 128, 128, 70, 37)] {
    let (q, kv) = (heads * hd, heads / group * hd);
    let stride = q + 7;
    let x = random(n * 2 * kv, 40 + hd as u32);
    let qs = random(rows * stride, 41 + hd as u32);
    let mut want = vec![0.0; rows * q];
    for r in 0..rows {
      let keys = n - rows + 1 + r;
      for h in 0..heads {
        let at = |j: usize, c: usize| j * 2 * kv + h / group * hd + c;
        let s: Vec<f32> = (0..keys)
          .map(|j| (0..hd).map(|c| half(qs[r * stride + h * hd + c]) * half(x[at(j, c)])).sum())
          .map(|v: f32| v / (hd as f32).sqrt())
          .collect();
        let mx = s.iter().fold(f32::MIN, |m, x| m.max(*x));
        let e: Vec<f32> = s.iter().map(|x| (x - mx).exp()).collect();
        let sum: f32 = e.iter().sum();
        for c in 0..hd {
          want[r * q + h * hd + c] =
            (0..keys).map(|j| e[j] * half(x[at(j, c) + kv])).sum::<f32>() / sum;
        }
      }
    }
    for gpu in gpus() {
      let (qb, xb) = (up(gpu, &qs), up(gpu, &x));
      let cache = gpu.buffer(cols * kv);
      // All rows at once, then in groups of 2 and 1 (the scratch of 2 rows, short of 3).
      let lens: &[usize] = if rows == 3 { &[rows, 2] } else { &[rows] };
      for &r_len in lens {
        let len = r_len * attend_len(n, heads, hd);
        let part = gpu.buffer(len);
        let got = run(gpu, &vec![0.0; rows * q], |p, o| {
          p.pack(&xb, &cache, PackArgs { src: [0, 2 * kv], rows: n, d: kv, cache: [cols, 0] });
          p.attend_rows(
            &qb,
            &cache,
            (&part, len),
            o,
            [rows, stride],
            AttendArgs { cache: [n, cols], heads: [heads, hd, group] },
          );
        });
        assert_close(&got, &want);
      }
    }
  }
}

#[test]
fn gemma4_attend_rows_matches_f32() {
  let half = |x: f32| f16::from_f32(x).to_f32();
  // (heads, kv_heads, hd, cols, pos, window, rows): multi-row prefill, a sliding window, decode,
  // and counts past one 256-key tile of the online softmax.
  let cases = [
    (2, 1, 256, 64, 20, 0, 3),
    (2, 1, 256, 64, 20, 8, 3),
    (2, 1, 512, 64, 20, 0, 1),
    (2, 1, 512, 320, 300, 0, 3),
    (4, 2, 256, 320, 300, 280, 2),
  ];
  for (case, &(heads, kvh, hd, cols, pos, window, rows)) in cases.iter().enumerate() {
    let pairs = hd / 2;
    let group = heads / kvh;
    let q = random(rows * heads * hd, 60 + case as u32);
    let (kk, vv) =
      (random(cols * kvh * hd, 70 + case as u32), random(cols * kvh * hd, 80 + case as u32));
    let mut want = vec![0.0; rows * heads * hd];
    for r in 0..rows {
      let at = pos + r;
      let start = if window > 0 && at + 1 > window { at + 1 - window } else { 0 };
      let count = at + 1 - start;
      for h in 0..heads {
        let kh = h / group;
        let k = |j: usize, c: usize| half(kk[((start + j) * kvh + kh) * hd + c]);
        let v = |j: usize, c: usize| half(vv[((start + j) * kvh + kh) * hd + c]);
        let row = (r * heads + h) * hd;
        let s: Vec<f32> =
          (0..count).map(|j| (0..hd).map(|c| q[row + c] * k(j, c)).sum::<f32>()).collect();
        let mx = s.iter().fold(f32::MIN, |m, x| m.max(*x));
        let e: Vec<f32> = s.iter().map(|x| (x - mx).exp()).collect();
        let sum: f32 = e.iter().sum();
        for c in 0..hd {
          want[row + c] = (0..count).map(|j| e[j] * v(j, c)).sum::<f32>() / sum;
        }
      }
    }
    for gpu in gpus() {
      let (qb, kkv, vvb) = (up(gpu, &q), up(gpu, &kk), up(gpu, &vv));
      let (k, v) = (gpu.buffer(cols * kvh * pairs), gpu.buffer(cols * kvh * pairs));
      let got = run(gpu, &vec![0.0; rows * heads * hd], |p, o| {
        p.g4_pack(&kkv, &k, hd, cols * kvh, 0);
        p.g4_pack(&vvb, &v, hd, cols * kvh, 0);
        p.g4_attend(
          &qb,
          &k,
          &v,
          o,
          pos,
          G4AttendArgs { dims: [heads, kvh, hd], cols, window, rows },
        );
      });
      let err = got.iter().zip(&want).fold(0f32, |m, (g, w)| m.max((g - w).abs()));
      assert!(err < 1e-2, "case {case}: max error {err}");
    }
  }
}

#[test]
fn im2col2d_images() {
  // Three images [7][5] of 3 channels, pixels 4 floats apart; the columns of images 1 and 2, 1
  // frame of padding before, 2 after and a band on each side, at stride 2, as the CPU's.
  let (t, f, ch, cs) = (7, 5, 3, 4);
  let x = random(3 * t * f * cs, 42);
  let pads = [1, 2, 1];
  for transposed in [false, true] {
    let mut want = Vec::new();
    for image in 1..3 {
      let px: Vec<f32> =
        (0..t * f * ch).map(|e| x[(image * t * f + e / ch) * cs + e % ch]).collect();
      let (col, _, _) = crate::cpu::ops::im2col2d(&px, [t, f, ch], 2, pads, transposed);
      for row in col.chunks_exact(ch * 9) {
        want.extend(row);
        want.extend([0.0; 5]);
      }
    }
    for gpu in gpus() {
      let xb = up(gpu, &x);
      let mut shape = [0; 2];
      let got = run(gpu, &vec![1.0; want.len()], |p, col| {
        shape = p.im2col2d(
          &xb,
          col,
          Im2col2dArgs { shape: [t, f, ch, cs], stride: 2, pads, images: [1, 2], transposed },
        );
      });
      assert_eq!(shape, [4, 3]);
      assert_eq!(got, want, "transposed {transposed}");
    }
  }
}

#[test]
fn conv_glu() {
  let (t, ch) = (37, 192);
  let h = random(t * 2 * ch, 10);
  let (g, b) = (random(ch, 13), random(ch, 14));
  let glu = |s: usize, c: usize| h[s * 2 * ch + c] / (1.0 + (-h[s * 2 * ch + ch + c]).exp());
  for (kernel, norm) in [(5, ConvNorm::LayerNorm), (9, ConvNorm::Affine)] {
    let (w, wb) = (random(ch * kernel, 11), random(ch, 12));
    let pad = kernel / 2;
    let dw: Vec<f32> = (0..t * ch)
      .map(|i| {
        let (r, c) = (i / ch, i % ch);
        let taps = (0..kernel).filter(|k| (r + k).wrapping_sub(pad) < t);
        wb[c] + taps.map(|k| w[c * kernel + k] * glu(r + k - pad, c)).sum::<f32>()
      })
      .collect();
    let want: Vec<f32> = match norm {
      ConvNorm::LayerNorm => layer_norm(&dw, &g, &b),
      ConvNorm::Affine => dw.iter().enumerate().map(|(i, x)| x * g[i % ch] + b[i % ch]).collect(),
    };
    let want: Vec<f32> = want.into_iter().map(silu).collect();
    for gpu in gpus() {
      let (n, dw, hb) =
        (gpu.channels(&g, &b).unwrap(), gpu.channels(&w, &wb).unwrap(), up(gpu, &h));
      let got = run(gpu, &vec![0.0; t * ch], |p, y| {
        p.conv_glu(&hb, &dw, &n, y, ConvGluArgs { kernel, norm, t, ch })
      });
      assert_close(&got, &want);
    }
  }
}

#[test]
fn attention() {
  // head_dim 56: the flash kernel's last 8 columns stay out.
  for (t, hd) in [(37usize, 48), (100, 48), (100, 56), (5, 36), (70, 52), (100, 64), (40, 80)] {
    let heads = 2;
    let d = heads * hd;
    // The fast path reads rows up to t rounded up to 64 (8×8: and 4 floats past the last v row).
    // Values exact in f16, as the 16×16 tier rounds them (and the probabilities) to f16.
    let half = |x: f32| f16::from_f32(x).to_f32();
    let qk: Vec<f32> = random(t.next_multiple_of(64) * 2 * d, 15).into_iter().map(half).collect();
    let v: Vec<f32> = random(t.next_multiple_of(64) * d + 4, 16).into_iter().map(half).collect();
    let scale = 1.0 / (hd as f32).sqrt();
    let mut want = vec![0.0; t * d];
    for h in 0..heads {
      for i in 0..t {
        let q = &qk[i * 2 * d + h * hd..][..hd];
        let s: Vec<f32> = (0..t)
          .map(|j| {
            scale * q.iter().zip(&qk[j * 2 * d + d + h * hd..]).map(|(a, b)| a * b).sum::<f32>()
          })
          .collect();
        let mx = s.iter().fold(f32::MIN, |m, x| m.max(*x));
        let e: Vec<f32> = s.iter().map(|x| (x - mx).exp()).collect();
        let sum: f32 = e.iter().sum();
        for c in 0..hd {
          want[i * d + h * hd + c] = (0..t).map(|j| e[j] / sum * v[j * d + h * hd + c]).sum();
        }
      }
    }
    for gpu in gpus() {
      let (qb, vb) = (up(gpu, &qk), up(gpu, &v));
      let s = gpu.buffer(gpu.scores_len(t, heads, hd, false));
      let got = run(gpu, &vec![0.0; t * d], |p, o| {
        p.attention(
          &qb,
          AttentionInput::Split(&vb),
          &s,
          o,
          AttentionArgs { t, heads, head_dim: hd },
        )
      });
      let wide = gpu.fast.attention.as_ref().is_some_and(|a| a.supports(hd) && a.packs_f16());
      assert_near(&got, &want, if wide { 1e-3 } else { 2e-5 });
    }
  }
}

#[test]
fn relative_attention() {
  for (t, heads, hd) in [(5usize, 2, 40), (37, 2, 40), (100, 3, 128)] {
    let d = heads * hd;
    // The fast path reads rows of qkv up to t rounded up to 64 and 64 rows of pos past the end.
    let (qkv, pos) =
      (random(t.next_multiple_of(64) * 4 * d, 17), random((pos_rows(t) + 64) * d, 18));
    let scale = 1.0 / (hd as f32).sqrt();
    let dot = |a: &[f32], b: &[f32]| a[..hd].iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    let mut want = vec![0.0; t * d];
    for h in 0..heads {
      for i in 0..t {
        let row = |j: usize, part: usize| &qkv[j * 4 * d + part * d + h * hd..];
        let s: Vec<f32> = (0..t)
          .map(|j| {
            (dot(row(i, 0), row(j, 1)) + dot(row(i, 3), &pos[(j + t + 15 - i) * d + h * hd..]))
              * scale
          })
          .collect();
        let mx = s.iter().fold(f32::MIN, |m, x| m.max(*x));
        let e: Vec<f32> = s.iter().map(|x| (x - mx).exp()).collect();
        let sum: f32 = e.iter().sum();
        for c in 0..hd {
          want[i * d + h * hd + c] = (0..t).map(|j| e[j] / sum * row(j, 2)[c]).sum();
        }
      }
    }
    for gpu in gpus() {
      let (qb, pb) = (up(gpu, &qkv), up(gpu, &pos));
      let s = gpu.buffer(gpu.scores_len(t, heads, hd, true));
      let got = run(gpu, &vec![0.0; t * d], |p, o| {
        p.attention(
          &qb,
          AttentionInput::Relative(&pb),
          &s,
          o,
          AttentionArgs { t, heads, head_dim: hd },
        )
      });
      let wide = gpu.fast.relative.as_ref().is_some_and(|r| r.supports(hd) && r.packs_f16());
      assert_near(&got, &want, if wide { 1e-3 } else { 2e-5 });
    }
  }
}

/// 3×3 stride-2 conv with padding 1 per channel over `x` `[t][f][ch]`, `w` `[9][ch]`.
fn depthwise(x: &[f32], w: &[f32], b: &[f32], t: usize, f: usize, ch: usize) -> Vec<f32> {
  let fo = half(f);
  (0..half(t) * fo * ch)
    .map(|e| {
      let (r, j, c) = (e / (fo * ch), e / ch % fo, e % ch);
      let taps = (0..9).filter_map(|k| {
        let (ti, fi) = ((2 * r + k / 3).checked_sub(1)?, (2 * j + k % 3).checked_sub(1)?);
        (ti < t && fi < f).then(|| w[k * ch + c] * x[(ti * f + fi) * ch + c])
      });
      b[c] + taps.sum::<f32>()
    })
    .collect()
}

#[test]
fn subsampling() {
  let (t, f, ch) = (29, 11, 5);
  let mel = random(t * f, 19);
  let ws: Vec<_> = (0..6).map(|i| random(ch * 9, 20 + i)).collect();
  let [w0, b0, w2, b2, w5, b5] =
    std::array::from_fn(|i| &ws[i][..if i % 2 == 0 { ch * 9 } else { ch }]);
  let wide: Vec<f32> = mel.iter().flat_map(|&v| std::iter::repeat_n(v, ch)).collect();
  let (t2, f2) = (half(half(t)), half(half(f)));
  let x = random(t * f * ch, 26);
  let flat: Vec<f32> =
    (0..t * f * ch).map(|e| x[(e / (f * ch) * f + e % f) * ch + e % (f * ch) / f]).collect();
  // The whole image, and the first 28 rows: conv2's 8th output row is then masked to zero.
  for valid in [t, t - 1] {
    let first: Vec<f32> = (depthwise(&wide[..valid * f * ch], w0, b0, valid, f, ch).into_iter())
      .map(|v| v.max(0.0))
      .collect();
    let mut second = depthwise(&first, w2, b2, half(valid), half(f), ch);
    second.resize(t2 * f2 * ch, 0.0);
    // Four output rows of conv5.
    let want = depthwise(&second, w5, b5, t2, f2, ch);
    for gpu in gpus() {
      let [c0, c2, c5] = [(w0, b0), (w2, b2), (w5, b5)].map(|(w, b)| gpu.channels(w, b).unwrap());
      let mb = up(gpu, &mel);
      // Two chunks of two rows, each from five rows of conv2's output.
      let chunk = gpu.buffer(5 * f2 * ch);
      let got = run(gpu, &vec![0.0; want.len()], |p, y| {
        for t0 in [0, 2] {
          p.depthwise(
            &mb,
            Some((&c0, false)),
            &c2,
            &chunk,
            DepthwiseArgs { image: [valid, f, ch], t0, rows: 5 },
          );
          p.depthwise(&chunk, None, &c5, y, DepthwiseArgs { image: [t2, f2, ch], t0, rows: 2 });
        }
      });
      assert_close(&got, &want);
    }
  }
  // From row 0, and from row 2 after two rows that stay.
  for row in [0, 2] {
    let mut want = vec![0.5; row * f * ch];
    want.extend(&flat);
    for gpu in gpus() {
      let xb = up(gpu, &x);
      let got = run(gpu, &vec![0.5; want.len()], |p, y| p.flatten(&xb, (y, row), t, f, ch));
      assert_close(&got, &want);
    }
  }
}

#[test]
fn rope() {
  // Rows [q | k | v] of 3 heads of 10, the first 6 dims of q's and k's heads rotating, from
  // position 2; GPT-J's pairs (2i, 2i + 1) and GPT-NeoX's (i, i + 3).
  let (rows, heads, hd, rot, pos) = (5, 3, 10, 6, 2);
  let stride = 3 * heads * hd;
  let x = random(rows * stride, 30);
  let table = random((pos + rows) * rot, 31);
  for neox in [false, true] {
    let want: Vec<f32> = (0..x.len())
      .map(|e| {
        let (r, i) = (e / stride, e % stride);
        let d = i % hd;
        if i >= 2 * heads * hd || d >= rot {
          return x[e];
        }
        let t = &table[(pos + r) * rot..];
        // The pair's index, and whether d is its first; the other is `step` away.
        let (pair, first, step) =
          if neox { (d % (rot / 2), d < rot / 2, rot / 2) } else { (d / 2, d % 2 == 0, 1) };
        let (c, s) = (t[pair], t[rot / 2 + pair]);
        if first { x[e] * c - x[e + step] * s } else { x[e - step] * s + x[e] * c }
      })
      .collect();
    for gpu in gpus() {
      let tb = up(gpu, &table);
      let got = run(gpu, &x, |p, xb| p.rope(&tb, xb, rows, pos, [heads, hd, rot], neox));
      assert_close(&got, &want);
    }
  }
}

#[test]
fn group_norm_swiglu_argmax() {
  let (t, ch) = (37, 20);
  let x = random(t * ch, 32);
  let (w, b) = (random(ch, 33), random(ch, 34));
  let n = x.len() as f32;
  let mean = x.iter().sum::<f32>() / n;
  let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
  let rstd = 1.0 / (var + 1e-5).sqrt();
  let norm: Vec<f32> =
    x.iter().enumerate().map(|(i, v)| (v - mean) * rstd * w[i % ch] + b[i % ch]).collect();
  // One row of 300 values and 300 gates, in place: the gates stay.
  let h = &x[..600];
  let glu: Vec<f32> =
    (0..600).map(|i| if i < 300 { h[i] * silu(h[300 + i]) } else { h[i] }).collect();
  // The largest value twice: the lower index wins.
  let mut logits = random(1000, 35);
  logits[700] = 2.0;
  logits[300] = 2.0;
  for gpu in gpus() {
    let c = gpu.channels(&w, &b).unwrap();
    assert_close(&run(gpu, &x, |p, xb| p.group_norm(xb, &c, t, ch, 1e-5)), &norm);
    assert_close(&run(gpu, h, |p, hb| p.swiglu(hb, 300)), &glu);
    let lb = up(gpu, &logits);
    let got = run(gpu, &[0.0], |p, out| p.argmax(&lb, (out, 0), 1000));
    assert_eq!(got[0].to_bits(), 300);
    let got = run(gpu, &[0.0; 3], |p, out| p.argmax(&lb, (out, 2), 500));
    assert_eq!((got[0], got[1], got[2].to_bits()), (0.0, 0.0, 300));
    // Ties inside a quad, then in the tail past the last quad.
    let mut ties = random(1003, 36);
    (ties[401], ties[402]) = (3.0, 3.0);
    let got = run(gpu, &[0.0], |p, out| p.argmax(&up(gpu, &ties), (out, 0), 1003));
    assert_eq!(got[0].to_bits(), 401);
    (ties[1001], ties[1002]) = (4.0, 4.0);
    let got = run(gpu, &[0.0], |p, out| p.argmax(&up(gpu, &ties), (out, 0), 1003));
    assert_eq!(got[0].to_bits(), 1001);
    // Two-stage parallel argmax (n > 4096): lowest index wins across workgroups.
    let mut big = random(20_000, 36);
    big[19_123] = 5.0;
    big[4_097] = 5.0;
    let bb = up(gpu, &big);
    let got = run(gpu, &[0.0; 2], |p, out| p.argmax(&bb, (out, 1), big.len()));
    assert_eq!((got[0], got[1].to_bits()), (0.0, 4_097));
  }
}

#[test]
fn driver_from_adapter_info() {
  use wgpu::{AdapterInfo, Backend, DeviceType};
  let info = |backend, vendor, driver: &str| AdapterInfo {
    vendor,
    driver: driver.into(),
    ..AdapterInfo::new(DeviceType::DiscreteGpu, backend)
  };
  let cases = [
    (Backend::Metal, 0, "", Driver::Metal),
    (Backend::Dx12, 0x1002, "32.0.15.9144", Driver::Dx12),
    (Backend::Vulkan, 0x1002, "radv", Driver::Radv),
    (Backend::Vulkan, 0x1002, "AMD proprietary driver", Driver::AmdProprietary),
    (Backend::Vulkan, 0x1002, "AMD open-source driver", Driver::Amd),
    (Backend::Vulkan, 0x1002, "?", Driver::AmdProprietary),
    (Backend::Vulkan, 0x10de, "NVIDIA", Driver::Nvidia),
    (Backend::Vulkan, 0x10de, "NVK", Driver::Nvk),
    (Backend::Vulkan, 0x10de, "?", Driver::Nvidia),
    (Backend::Vulkan, 0x8086, "Intel open-source Mesa driver", Driver::Intel),
    (Backend::Vulkan, 0x8086, "Intel Corporation", Driver::Intel),
    (Backend::Vulkan, 0x8086, "?", Driver::Intel),
    (Backend::Vulkan, 0x10005, "llvmpipe", Driver::Llvmpipe),
    (Backend::Vulkan, 0x10005, "?", Driver::Llvmpipe),
    (Backend::Vulkan, 0x106b, "MoltenVK", Driver::MoltenVk),
    (Backend::Vulkan, 0x9999, "?", Driver::Other),
    (Backend::Gl, 0x1002, "radv", Driver::Other),
  ];
  for (backend, vendor, driver, want) in cases {
    assert_eq!(Driver::from(&info(backend, vendor, driver)), want);
  }

  let silicon = |vendor, device, name: &str| {
    Silicon::from(&AdapterInfo {
      name: name.into(),
      vendor,
      device,
      ..AdapterInfo::new(DeviceType::IntegratedGpu, Backend::Vulkan)
    })
  };
  assert_eq!(silicon(0x1002, 0x15bf, "AMD Radeon 760M"), Silicon::AmdPhoenix);
  assert_eq!(silicon(0x10de, 0x15bf, "Other"), Silicon::Generic);
  assert_eq!(silicon(0, 0, "Apple M5 Pro"), Silicon::AppleM5OrNewer);
  assert_eq!(silicon(0, 0, "Apple M2"), Silicon::Generic);
}

fn coop_matrix(n: u32, ab_type: wgpu::CooperativeScalarType) -> wgpu::CooperativeMatrixProperties {
  wgpu::CooperativeMatrixProperties {
    m_size: n,
    n_size: n,
    k_size: n,
    ab_type,
    cr_type: wgpu::CooperativeScalarType::F32,
    saturating_accumulation: false,
  }
}

fn check_tier(facts: &AdapterFacts, want_choice: KernelChoice, want_desc: &str) {
  let got = choose_kernels(facts);
  assert_eq!(got, want_choice);
  assert_eq!(got.describe(), want_desc);
}

#[test]
fn tier_selection_metal_and_dx12() {
  use wgpu::{Backend, CooperativeScalarType as Scalar, DeviceType, Features};
  let pass = COOP | Features::PASSTHROUGH_SHADERS;
  let apple = [coop_matrix(8, Scalar::F32), coop_matrix(8, Scalar::F16)];
  let metal = |silicon, features, subgroups| AdapterFacts {
    backend: Backend::Metal,
    driver: Driver::Metal,
    vendor: Vendor::Other(0),
    silicon,
    device_type: DeviceType::IntegratedGpu,
    features,
    subgroups,
    matrices: apple.to_vec(),
  };
  check_tier(
    &metal(Silicon::AppleM5OrNewer, pass, [4, 64]),
    KernelChoice::Tensor,
    "8x8 matrices, Metal 4 tensor GEMM",
  );
  check_tier(
    &metal(Silicon::Generic, pass, [4, 64]),
    KernelChoice::Matrix8(TensorSkip::ChipTooOld),
    "8x8 matrices: the tensor GEMM is for Apple M5 / A19 and newer",
  );
  check_tier(
    &metal(Silicon::Generic, COOP, [4, 64]),
    KernelChoice::Matrix8(TensorSkip::NoPassthroughShaders),
    "8x8 matrices: no passthrough shaders for the tensor GEMM",
  );
  // Wave64-only adapter with 8×8 matrices cannot run 32-lane Matrix8 kernels
  check_tier(
    &metal(Silicon::Generic, COOP, [64, 64]),
    KernelChoice::Portable(PortableReason::Matrix8NeedsWave32),
    "portable: the 8x8 fast kernels need 32-lane subgroups",
  );
  // DX12 on Windows
  check_tier(
    &AdapterFacts {
      backend: Backend::Dx12,
      driver: Driver::Dx12,
      vendor: Vendor::Amd,
      silicon: Silicon::Generic,
      device_type: DeviceType::DiscreteGpu,
      features: Features::SUBGROUP | Features::SHADER_F16,
      subgroups: [4, 128],
      matrices: vec![],
    },
    KernelChoice::Portable(PortableReason::MissingFeatures(
      Features::SUBGROUP_BARRIER | Features::EXPERIMENTAL_COOPERATIVE_MATRIX,
    )),
    "portable: no subgroup barriers, cooperative matrices",
  );
}

#[test]
fn tier_selection_vulkan() {
  use wgpu::{Backend, CooperativeScalarType as Scalar, DeviceType};
  let m16 = [coop_matrix(16, Scalar::F16)];
  let vk = |driver, vendor, silicon, device_type, subgroups, matrices: &[_]| AdapterFacts {
    backend: Backend::Vulkan,
    driver,
    vendor,
    silicon,
    device_type,
    features: COOP,
    subgroups,
    matrices: matrices.to_vec(),
  };
  let nv = |subgroups| {
    vk(Driver::Nvidia, Vendor::Nvidia, Silicon::Generic, DeviceType::DiscreteGpu, subgroups, &m16)
  };
  let radv = |silicon, device_type, subgroups, matrices: &[_]| {
    vk(Driver::Radv, Vendor::Amd, silicon, device_type, subgroups, matrices)
  };
  check_tier(&nv([32, 32]), KernelChoice::Matrix16(Matrix16::Wave32), "16x16 matrices");
  // Wave64-only NVIDIA cannot run Wave32 16×16 kernels
  check_tier(
    &nv([64, 64]),
    KernelChoice::Portable(PortableReason::NvidiaNeedsWave32),
    "portable: NVIDIA 16x16 matrices need 32-lane subgroups",
  );
  // AMD GCN
  check_tier(
    &radv(Silicon::Generic, DeviceType::DiscreteGpu, [64, 64], &[]),
    KernelChoice::Portable(PortableReason::NoMatrixShapes),
    "portable: no 8x8 or 16x16 matrices into f32",
  );
  // AMD RDNA on Windows, whose driver crashes compiling 16×16 matrices
  check_tier(
    &vk(
      Driver::AmdProprietary,
      Vendor::Amd,
      Silicon::Generic,
      DeviceType::DiscreteGpu,
      [32, 64],
      &m16,
    ),
    KernelChoice::Portable(PortableReason::UnsupportedMatrix16Driver(Vendor::Amd)),
    "portable: 16x16 matrices run on NVIDIA and RADV only so far, vendor 0x1002",
  );
  // AMD Phoenix (Radeon 760M) on Linux RADV gets paired row tiles
  check_tier(
    &radv(Silicon::AmdPhoenix, DeviceType::IntegratedGpu, [32, 64], &m16),
    KernelChoice::Matrix16(Matrix16::Wave64(RowTiling::Paired)),
    "16x16 matrices",
  );
  // Other AMD RDNA 3/4 on Linux RADV uses single row tiles
  check_tier(
    &radv(Silicon::Generic, DeviceType::DiscreteGpu, [32, 64], &m16),
    KernelChoice::Matrix16(Matrix16::Wave64(RowTiling::Single)),
    "16x16 matrices",
  );
  // Wave32-only RADV cannot run Wave64 16×16 kernels
  check_tier(
    &radv(Silicon::AmdPhoenix, DeviceType::IntegratedGpu, [32, 32], &m16),
    KernelChoice::Portable(PortableReason::RadvNeedsWave64),
    "portable: RADV 16x16 matrices need 64-lane subgroups",
  );
  check_tier(
    &vk(Driver::Intel, Vendor::Intel, Silicon::Generic, DeviceType::IntegratedGpu, [8, 32], &[]),
    KernelChoice::Portable(PortableReason::NoMatrixShapes),
    "portable: no 8x8 or 16x16 matrices into f32",
  );
  check_tier(
    &vk(Driver::Llvmpipe, Vendor::Llvmpipe, Silicon::Generic, DeviceType::Cpu, [8, 8], &[]),
    KernelChoice::Portable(PortableReason::Cpu),
    "portable, CPU tiles",
  );
}

#[test]
fn kernel_plan_selection() {
  use wgpu::{Backend, CooperativeScalarType as Scalar, DeviceType, Features};
  let facts =
    |backend, driver, vendor, silicon, device_type, features, subgroups, matrices: &[_]| {
      AdapterFacts {
        backend,
        driver,
        vendor,
        silicon,
        device_type,
        features,
        subgroups,
        matrices: matrices.to_vec(),
      }
    };

  // Non-cooperative Vulkan GPU (e.g. RADV Navi 10) with f16 + subgroups >= 8.
  let navi10 = facts(
    Backend::Vulkan,
    Driver::Radv,
    Vendor::Amd,
    Silicon::Generic,
    DeviceType::DiscreteGpu,
    Features::SHADER_F16 | Features::SUBGROUP,
    [32, 64],
    &[],
  );
  let plan = KernelPlan::resolve(true, None, &navi10, "RX 5700 XT").unwrap();
  assert_eq!(plan, KernelPlan::NonCoop { f16_gemm: true, subgroup_attention: true });
  assert_eq!(plan.portable_gemm_mode(), PortableGemmMode::F16);
  assert_eq!(
    plan.required_features(),
    Features::IMMEDIATES | Features::SHADER_F16 | Features::SUBGROUP
  );
  assert!(plan.fast_tier().is_none());

  // `fast == false` and `WAVO_KERNELS=portable*` stay strictly on F32 portable without extras.
  let no_fast = KernelPlan::resolve(false, None, &navi10, "RX 5700 XT").unwrap();
  assert_eq!(no_fast, KernelPlan::Portable(PortableTile::Rows64));
  assert_eq!(no_fast.required_features(), Features::IMMEDIATES);
  for tile in [PortableTile::Rows64, PortableTile::Rows32, PortableTile::Cpu] {
    let forced =
      KernelPlan::resolve(true, Some(Forced::Portable(tile)), &navi10, "RX 5700 XT").unwrap();
    assert_eq!(forced, KernelPlan::Portable(tile));
    assert_eq!(forced.portable_gemm_mode(), PortableGemmMode::F32(tile));
    assert_eq!(forced.required_features(), Features::IMMEDIATES);
  }

  // Subgroups narrower than 8 lanes cannot run the 8-lane subgroup attention shuffles.
  let narrow_sg = facts(
    Backend::Vulkan,
    Driver::Intel,
    Vendor::Intel,
    Silicon::Generic,
    DeviceType::IntegratedGpu,
    Features::SHADER_F16 | Features::SUBGROUP,
    [4, 32],
    &[],
  );
  assert_eq!(
    KernelPlan::resolve(true, None, &narrow_sg, "Intel").unwrap(),
    KernelPlan::NonCoop { f16_gemm: true, subgroup_attention: false }
  );

  // Subgroups without shader-f16 keep F32 portable GEMM and enable subgroup attention.
  let sg_only = facts(
    Backend::Vulkan,
    Driver::Radv,
    Vendor::Amd,
    Silicon::Generic,
    DeviceType::DiscreteGpu,
    Features::SUBGROUP,
    [32, 64],
    &[],
  );
  let sg_plan = KernelPlan::resolve(true, None, &sg_only, "RX").unwrap();
  assert_eq!(sg_plan, KernelPlan::NonCoop { f16_gemm: false, subgroup_attention: true });
  assert_eq!(sg_plan.portable_gemm_mode(), PortableGemmMode::F32(PortableTile::Rows64));
  assert_eq!(sg_plan.required_features(), Features::IMMEDIATES | Features::SUBGROUP);

  // DX12 skips subgroup attention even when SUBGROUP is exposed.
  let dx12 = facts(
    Backend::Dx12,
    Driver::Dx12,
    Vendor::Amd,
    Silicon::Generic,
    DeviceType::DiscreteGpu,
    Features::SHADER_F16 | Features::SUBGROUP,
    [32, 64],
    &[],
  );
  assert_eq!(
    KernelPlan::resolve(true, None, &dx12, "DX12").unwrap(),
    KernelPlan::NonCoop { f16_gemm: true, subgroup_attention: false }
  );

  // CPU adapters stay on CPU 64×64 tiles even if they advertise SHADER_F16 / SUBGROUP.
  let cpu = facts(
    Backend::Vulkan,
    Driver::Llvmpipe,
    Vendor::Llvmpipe,
    Silicon::Generic,
    DeviceType::Cpu,
    Features::SHADER_F16 | Features::SUBGROUP,
    [8, 8],
    &[],
  );
  let cpu_plan = KernelPlan::resolve(true, None, &cpu, "llvmpipe").unwrap();
  assert_eq!(cpu_plan, KernelPlan::Portable(PortableTile::Cpu));
  assert_eq!(cpu_plan.required_features(), Features::IMMEDIATES);
  assert!(
    KernelPlan::resolve(true, Some(Forced::Portable(PortableTile::Rows64)), &cpu, "llvmpipe")
      .is_err()
  );
  assert!(
    KernelPlan::resolve(true, Some(Forced::Portable(PortableTile::Rows32)), &cpu, "llvmpipe")
      .is_err()
  );
  assert_eq!(
    KernelPlan::resolve(true, Some(Forced::Portable(PortableTile::Cpu)), &cpu, "llvmpipe").unwrap(),
    KernelPlan::Portable(PortableTile::Cpu)
  );

  // Cooperative 16×16: NVIDIA Wave32 and RADV Phoenix Wave64 use Matrix16 + 128×32 fallback;
  // unsupported 16×16 drivers (e.g. AMD proprietary on Windows) stay on NonCoop f16+subgroup.
  let m16 = [coop_matrix(16, Scalar::F16)];
  let nvidia = facts(
    Backend::Vulkan,
    Driver::Nvidia,
    Vendor::Nvidia,
    Silicon::Generic,
    DeviceType::DiscreteGpu,
    COOP,
    [32, 32],
    &m16,
  );
  let nv_plan = KernelPlan::resolve(true, None, &nvidia, "RTX").unwrap();
  assert_eq!(nv_plan, KernelPlan::Matrix16(Matrix16::Wave32));
  assert_eq!(nv_plan.portable_gemm_mode(), PortableGemmMode::F32(PortableTile::Rows32));
  assert_eq!(nv_plan.required_features(), Features::IMMEDIATES | COOP);
  assert_eq!(nv_plan.fast_tier(), Some(FastTier::Matrix16(Matrix16::Wave32)));

  let radv_phoenix = facts(
    Backend::Vulkan,
    Driver::Radv,
    Vendor::Amd,
    Silicon::AmdPhoenix,
    DeviceType::IntegratedGpu,
    COOP,
    [32, 64],
    &m16,
  );
  let phoenix_plan = KernelPlan::resolve(true, None, &radv_phoenix, "780M").unwrap();
  assert_eq!(phoenix_plan, KernelPlan::Matrix16(Matrix16::Wave64(RowTiling::Paired)));
  assert_eq!(phoenix_plan.portable_gemm_mode(), PortableGemmMode::F32(PortableTile::Rows32));
  assert_eq!(
    phoenix_plan.fast_tier(),
    Some(FastTier::Matrix16(Matrix16::Wave64(RowTiling::Paired)))
  );

  let amd_prop = facts(
    Backend::Vulkan,
    Driver::AmdProprietary,
    Vendor::Amd,
    Silicon::AmdPhoenix,
    DeviceType::IntegratedGpu,
    COOP,
    [32, 64],
    &m16,
  );
  assert_eq!(
    KernelPlan::resolve(true, None, &amd_prop, "AMD").unwrap(),
    KernelPlan::NonCoop { f16_gemm: true, subgroup_attention: true }
  );

  // Apple M5 upgrades to tensor unless Forced::Matrix8 downgrades it (to Simd when passthrough
  // is present, or Coop otherwise).
  let m8 = [coop_matrix(8, Scalar::F32), coop_matrix(8, Scalar::F16)];
  let m5 = facts(
    Backend::Metal,
    Driver::Metal,
    Vendor::Other(0),
    Silicon::AppleM5OrNewer,
    DeviceType::IntegratedGpu,
    COOP | Features::PASSTHROUGH_SHADERS,
    [4, 64],
    &m8,
  );
  let m5_plan = KernelPlan::resolve(true, None, &m5, "Apple M5").unwrap();
  assert_eq!(m5_plan, KernelPlan::Matrix8(Metal8Gemm::Tensor));
  assert_eq!(m5_plan.portable_gemm_mode(), PortableGemmMode::F32(PortableTile::Rows64));
  assert_eq!(
    m5_plan.required_features(),
    Features::IMMEDIATES | COOP | Features::PASSTHROUGH_SHADERS
  );
  let m5_no_tensor = KernelPlan::resolve(true, Some(Forced::Matrix8), &m5, "Apple M5").unwrap();
  assert_eq!(m5_no_tensor, KernelPlan::Matrix8(Metal8Gemm::Simd));
  assert_eq!(
    m5_no_tensor.required_features(),
    Features::IMMEDIATES | COOP | Features::PASSTHROUGH_SHADERS
  );
  let m4_coop = facts(
    Backend::Metal,
    Driver::Metal,
    Vendor::Other(0),
    Silicon::Generic,
    DeviceType::IntegratedGpu,
    COOP,
    [4, 64],
    &m8,
  );
  let m4_plan = KernelPlan::resolve(true, None, &m4_coop, "Apple M4").unwrap();
  assert_eq!(m4_plan, KernelPlan::Matrix8(Metal8Gemm::Coop));
  assert_eq!(m4_plan.required_features(), Features::IMMEDIATES | COOP);
}

#[test]
fn attention_tier_rules() {
  let probe = |hd| kernels::probe_flash_params(hd);
  assert!(!(kernels::FLASH_COOP8.0[0].takes)(&probe(0)));
  assert!(!(kernels::FLASH_COOP8.0[0].takes)(&probe(16)));
  assert!((kernels::FLASH_COOP8.0[0].takes)(&probe(32)));
  assert!((kernels::FLASH_COOP8.0[0].takes)(&probe(48)));
  assert!((kernels::FLASH_COOP8.0[0].takes)(&probe(96)));
  assert!(!(kernels::FLASH_COOP8.0[0].takes)(&probe(80)));
  assert!((kernels::ATTENTION_FAST.0[0].takes)(&probe(8)));
  assert!(!(kernels::ATTENTION_FAST.0[0].takes)(&probe(12)));
  assert!((kernels::ATTENTION_FAST.0[0].takes)(&probe(128)));

  for c in [&kernels::FLASH_F16_W32.0[0], &kernels::FLASH_F16_W64.0[0]] {
    assert!(!(c.takes)(&probe(0)));
    assert!((c.takes)(&probe(4)));
    assert!((c.takes)(&probe(64)));
    assert!(!(c.takes)(&probe(80)));
  }
  assert!(!(kernels::FLASH_SG.0[0].takes)(&probe(0)));
  assert!((kernels::FLASH_SG.0[0].takes)(&probe(4)));
  assert!((kernels::FLASH_SG.0[0].takes)(&probe(64)));
  assert!(!(kernels::FLASH_SG.0[0].takes)(&probe(80)));
  assert!(!(kernels::RELATIVE_F16.0[0].takes)(&probe(0)));
  assert!((kernels::RELATIVE_F16.0[0].takes)(&probe(4)));
  assert!((kernels::RELATIVE_F16.0[0].takes)(&probe(128)));
  assert!(!(kernels::RELATIVE_F16.0[0].takes)(&probe(132)));

  let mut p65 = probe(64);
  p65.t = 65;
  assert_eq!((kernels::FLASH_COOP8.0[0].grid)(&p65)[0], 2);
  assert_eq!((kernels::ATTENTION_FAST.0[0].grid)(&p65)[0], 5);
  assert_eq!((kernels::FLASH_F16_W32.0[0].grid)(&p65)[0], 2);
  assert_eq!((kernels::RELATIVE_F16.0[0].grid)(&p65)[0], 3);
  assert_eq!((kernels::FLASH_SG.0[0].grid)(&p65)[0], 3);

  for ok in [[8.0, 16.0], [16.0, 8.0], [32.0, 4.0], [64.0, 2.0], [128.0, 1.0]] {
    assert!(Gpu::subgroup_aligned(SubgroupLayout::from(ok)));
  }
  for bad in [[0.0, 4.0], [4.0, 32.0], [32.0, 2.0], [64.0, 4.0]] {
    assert!(!Gpu::subgroup_aligned(SubgroupLayout::from(bad)));
  }
}

#[test]
fn decoder_compiles_only_requested_weight_pipelines() {
  let gpu = Gpu::new(false, None).unwrap();
  assert_eq!(gpu.decoder_pipeline_count(), 0);
  let _ = gpu.decoder();
  assert_eq!(gpu.decoder_pipeline_count(), 0, "decoder() must not eagerly compile all 140");

  let (n, k) = (64usize, 256usize);
  let bias = vec![0.0f32; n];
  let q8_bytes =
    weights(n, k).into_iter().find(|(ty, _)| *ty == Type::Q8_0).map(|(_, b)| b).unwrap();
  let f_q8 = Gguf::with_tensors(&[("w", &[k, n], Type::Q8_0, &q8_bytes)]);
  let l_q8 = gpu.linear(&[f_q8.tensor("w", &[k, n]).unwrap()], &bias).unwrap();
  let x = up(&gpu, &vec![0.1f32; 4 * k]);
  let _ = run(&gpu, &vec![0.0f32; n], |p, out| p.gemv(&x, &l_q8, out, Epilogue::Bias, 0));
  assert_eq!(gpu.decoder_pipeline_count(), 1);

  let q4_bytes =
    weights(n, k).into_iter().find(|(ty, _)| *ty == Type::Q4_0).map(|(_, b)| b).unwrap();
  let f_q4 = Gguf::with_tensors(&[("w", &[k, n], Type::Q4_0, &q4_bytes)]);
  let l_q4 = gpu.linear(&[f_q4.tensor("w", &[k, n]).unwrap()], &bias).unwrap();
  let _ = run(&gpu, &vec![0.0f32; 4 * n], |p, out| p.gemv_batch(&x, &l_q4, out, 4, Epilogue::Bias));
  assert_eq!(gpu.decoder_pipeline_count(), 2);
}

#[test]
fn rel_attn_stream_matches_cpu() {
  let cases = [
    (14usize, 70usize, 70usize, 2usize, 128usize),
    (14, 70, 0, 2, 128),
    (13, 70, 35, 2, 128),
    (3, 10, 5, 2, 64),
    (5, 8, 4, 1, 160),
  ];
  for (idx, &(t_q, t_cache, valid_cache, heads, hd)) in cases.iter().enumerate() {
    let ch = heads * hd;
    let t_virt = t_cache + t_q;
    let first_valid = t_cache - valid_cache;
    let qkv = random(t_q * 4 * ch, 100 + idx as u32);
    let kc = random(t_cache * ch, 200 + idx as u32);
    let vc = random(t_cache * ch, 300 + idx as u32);
    let pos = random((t_cache + 2 * t_q - 1) * ch, 400 + idx as u32);
    let scale = 1.0 / (hd as f32).sqrt();
    let mut want = vec![0.0f32; t_q * ch];
    for qi in 0..t_q {
      for h in 0..heads {
        let h_off = h * hd;
        let qu = &qkv[qi * 4 * ch + h_off..][..hd];
        let qv = &qkv[qi * 4 * ch + 3 * ch + h_off..][..hd];
        let p_base = (t_q - 1 - qi) * ch + h_off;
        let scores: Vec<f32> = (first_valid..t_virt)
          .map(|j| {
            let k = if j < t_cache {
              &kc[j * ch + h_off..][..hd]
            } else {
              &qkv[(j - t_cache) * 4 * ch + ch + h_off..][..hd]
            };
            let pr = &pos[p_base + j * ch..][..hd];
            (0..hd).map(|c| qu[c] * k[c] + qv[c] * pr[c]).sum::<f32>() * scale
          })
          .collect();
        let mx = scores.iter().fold(f32::MIN, |m, &x| m.max(x));
        let exps: Vec<f32> = scores.iter().map(|&x| (x - mx).exp()).collect();
        let sum: f32 = exps.iter().sum();
        for c in 0..hd {
          want[qi * ch + h_off + c] = (first_valid..t_virt)
            .enumerate()
            .map(|(si, j)| {
              let v = if j < t_cache {
                vc[j * ch + h_off + c]
              } else {
                qkv[(j - t_cache) * 4 * ch + 2 * ch + h_off + c]
              };
              exps[si] * v
            })
            .sum::<f32>()
            / sum;
        }
      }
    }
    for gpu in gpus() {
      let (qb, kcb, vcb, pb) = (up(gpu, &qkv), up(gpu, &kc), up(gpu, &vc), up(gpu, &pos));
      let got = run(gpu, &vec![0.0; t_q * ch], |p, o| {
        p.rel_attn_stream(&qb, &kcb, &vcb, &pb, o, [t_q, t_cache, valid_cache, heads, hd]);
      });
      assert_close(&got, &want);
    }
  }
}

#[test]
fn causal_conv_glu_matches_cpu() {
  for (idx, &(t_q, ch, kernel)) in
    [(14usize, 128usize, 9usize), (3, 70, 9), (5, 32, 1)].iter().enumerate()
  {
    let k_pad = kernel - 1;
    let h = random(t_q * 2 * ch, 500 + idx as u32);
    let cache_in = random(k_pad.max(1) * ch, 510 + idx as u32);
    let dw = random(ch * kernel, 520 + idx as u32);
    let (g, b) = (random(ch, 530 + idx as u32), random(ch, 540 + idx as u32));
    let glu = |t: usize, c: usize| {
      let base = t * 2 * ch;
      h[base + c] / (1.0 + (-h[base + ch + c]).exp())
    };
    let mut conv = vec![0.0f32; t_q * ch];
    for t in 0..t_q {
      for c in 0..ch {
        let mut acc = 0.0f32;
        for k in 0..kernel {
          let vidx = t + k;
          let xv = if vidx < k_pad { cache_in[vidx * ch + c] } else { glu(vidx - k_pad, c) };
          acc += dw[c * kernel + k] * xv;
        }
        conv[t * ch + c] = acc;
      }
    }
    let want_y: Vec<f32> = layer_norm(&conv, &g, &b).into_iter().map(silu).collect();
    let mut want_cache = vec![0.0f32; k_pad * ch];
    for r in 0..k_pad {
      for c in 0..ch {
        let src = t_q + r;
        want_cache[r * ch + c] =
          if src < k_pad { cache_in[src * ch + c] } else { glu(src - k_pad, c) };
      }
    }
    for gpu in gpus() {
      let (hb, cib, dwb) = (up(gpu, &h), up(gpu, &cache_in), up(gpu, &dw));
      let norm = gpu.channels(&g, &b).unwrap();
      let y = gpu.buffer(t_q * ch);
      let cache_out = gpu.buffer(k_pad.max(1) * ch);
      gpu.write(&cache_out, &vec![0.0; k_pad.max(1) * ch]);
      let y_read = gpu.readback(t_q * ch);
      let c_read = gpu.readback(k_pad.max(1) * ch);
      let got_y = gpu
        .run(&mut Groups::new(), &y, &y_read, t_q * ch, |p| {
          p.causal_conv_glu(&hb, [&cib, &cache_out], &dwb, &norm, &y, [t_q, ch, kernel]);
        })
        .unwrap();
      assert_close(&got_y, &want_y);
      if k_pad > 0 {
        let got_cache = gpu
          .run(&mut Groups::new(), &cache_out, &c_read, k_pad * ch, |p| {
            p.causal_conv_glu(&hb, [&cib, &cache_out], &dwb, &norm, &y, [t_q, ch, kernel]);
          })
          .unwrap();
        assert_close(&got_cache, &want_cache);
      }
    }
  }
}

#[test]
fn fddt_matches_cpu() {
  for (idx, &(t, ch)) in [(5usize, 1280usize), (5, 13)].iter().enumerate() {
    let x = random(t * ch, 600 + idx as u32);
    let w = random(4 * ch, 610 + idx as u32);
    let b = random(4 * ch, 620 + idx as u32);
    let mask = random(4 * t, 630 + idx as u32);
    let mut want = x.clone();
    for r in 0..t {
      for c in 0..ch {
        let ws: f32 = (0..4).map(|k| mask[k * t + r] * w[k * ch + c]).sum();
        let bs: f32 = (0..4).map(|k| mask[k * t + r] * b[k * ch + c]).sum();
        want[r * ch + c] = x[r * ch + c] * ws + bs;
      }
    }
    for gpu in gpus() {
      let (wb, bb, mb) = (up(gpu, &w), up(gpu, &b), up(gpu, &mask));
      let got = run(gpu, &x, |p, xb| p.fddt(xb, &wb, &bb, &mb, t, ch));
      assert_close(&got, &want);
    }
  }
}

#[test]
fn argmax_rows_matches_cpu() {
  let (rows, n, stride) = (44usize, 5000usize, 5056usize);
  let mut x = random(rows * stride, 700);
  let mut want = vec![0u32; rows];
  for r in 0..rows {
    // Sentinel larger than random values in the padding columns must be ignored.
    x[r * stride + n] = 99.0;
    if r == 0 {
      x[r * stride + 300] = 5.0;
      x[r * stride + 300 + 256] = 5.0;
    } else if r == 7 {
      x[r * stride + 4998] = 7.0;
      x[r * stride + 4999] = 7.0;
    } else if r == 19 {
      x[r * stride + 17] = 6.0;
      x[r * stride + 4017] = 6.0;
    }
    let row = &x[r * stride..][..n];
    let mut best = 0usize;
    for i in 1..n {
      if row[i] > row[best] {
        best = i;
      }
    }
    want[r] = best as u32;
  }
  for gpu in gpus() {
    let xb = up(gpu, &x);
    let got = run(gpu, &vec![0.0; rows], |p, out| p.argmax_rows(&xb, stride, out, rows, n));
    let got_bits: Vec<u32> = got.into_iter().map(f32::to_bits).collect();
    assert_eq!(got_bits, want);
  }
}
