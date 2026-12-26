// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! GEMM, GEMV, embed, compact overflow fallback, and cooperative-matrix GEMM interfaces,
//! specialization axes, shared fragments, and lazy `Slots<K>` caches.

use super::{ACTIVATIONS, HALF, HALF_PACK4};
use crate::gpu::WEIGHT_TYPES;
use crate::gpu::formats::GemmWeight;
use crate::gpu::kernel::{Abi, Axis, Frag, Interface, Slots, interface, msl_params};
use crate::gpu::tiers::{FastTier, Matrix16, PortableTile, RowTiling};

// Shared GEMM/GEMV weight-decoder fragments split by family (`dense`, `block32`, `kquant`).
pub(super) static WEIGHTS_DENSE: Frag =
  Frag { src: include_str!("../wgsl/weights_dense.wgsl"), uses: &[] };
pub(super) static WEIGHTS_BLOCK32: Frag =
  Frag { src: include_str!("../wgsl/weights_block32.wgsl"), uses: &[&WEIGHTS_DENSE] };
pub(super) static WEIGHTS_KQUANT: Frag =
  Frag { src: include_str!("../wgsl/weights_kquant.wgsl"), uses: &[] };
pub(super) static WEIGHTS: Frag =
  Frag { src: include_str!("../wgsl/weights.wgsl"), uses: &[&WEIGHTS_BLOCK32, &WEIGHTS_KQUANT] };
pub(in crate::gpu) static GEMM_EPILOGUE: Frag =
  Frag { src: include_str!("../wgsl/gemm_epilogue.wgsl"), uses: &[&ACTIVATIONS] };
pub(super) static STAGING_F16: Frag =
  Frag { src: include_str!("../wgsl/staging_f16.wgsl"), uses: &[&HALF_PACK4] };
pub(super) static STAGING_F32: Frag =
  Frag { src: include_str!("../wgsl/staging_f32.wgsl"), uses: &[] };
pub(super) static FAST_STAGE_PACKED: Frag = Frag {
  src: include_str!("../wgsl/fast_stage_packed.wgsl"),
  uses: &[&GEMM_WTYPE, &GEMM_BIND_W, &WEIGHTS],
};
pub(super) static FAST_STAGE_F16: Frag =
  Frag { src: include_str!("../wgsl/fast_stage_f16.wgsl"), uses: &[] };

const METAL_COMMON: &str = include_str!("../gemm_common.metal");
const GEMM_TENSOR_BODY: &str = include_str!("../gemm_tensor.metal");
const GEMM_SIMD_BODY: &str = include_str!("../gemm_simd.metal");

const METAL_TENSOR_PRELUDE: &str = concat!(
  "#include <metal_stdlib>\n",
  "#include <metal_tensor>\n",
  "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n",
  "using namespace metal;\n",
  "using namespace mpp::tensor_ops;\n",
);

const METAL_SIMD_PRELUDE: &str = concat!("#include <metal_stdlib>\n", "using namespace metal;\n");

fn assemble_msl(prelude: &str, parts: &[&str]) -> String {
  let cap = prelude.len() + 1 + parts.iter().map(|s| s.len() + 2).sum::<usize>();
  let mut out = String::with_capacity(cap);
  for p in std::iter::once(prelude).chain(parts.iter().copied()) {
    out.push_str(p);
    if !p.ends_with('\n') {
      out.push('\n');
    }
    out.push('\n');
  }
  out
}

fn msl_gemm_constants() -> String {
  use std::fmt::Write as _;
  let mut out = String::new();
  for &w in &GemmWeight::ALL {
    let _ = writeln!(out, "constant constexpr int {} = {};", w.msl_const(), w as u8);
  }
  out.push('\n');
  for &(name, mode) in &crate::gpu::Epilogue::MSL_MODES {
    let _ = writeln!(out, "constant constexpr uint {name} = {mode}u;");
  }
  out
}

pub(in crate::gpu) fn gemm_tensor_source(weights: &[GemmWeight]) -> String {
  use std::fmt::Write as _;
  let params = msl_params(Gemm::PARAMS);
  let consts = msl_gemm_constants();
  let mut inst = String::new();
  for &w in weights {
    let _ = writeln!(
      inst,
      "template [[host_name(\"{}\")]] kernel void gemm<{}>(constant Params &, device half *, device const float *, device float *, device const char *, device const half *, uint3, ushort);",
      w.tensor_entry(),
      w.msl_const(),
    );
  }
  assemble_msl(METAL_TENSOR_PRELUDE, &[&params, &consts, METAL_COMMON, GEMM_TENSOR_BODY, &inst])
}

pub(in crate::gpu) fn gemm_simd_source(weights: &[GemmWeight]) -> String {
  use std::fmt::Write as _;
  let params = msl_params(Gemm::PARAMS);
  let consts = msl_gemm_constants();
  let mut inst = String::new();
  for &w in weights {
    let _ = writeln!(
      inst,
      "template [[host_name(\"{}\")]] kernel void gemm<{}>(constant Params &, device const float *, device const float *, device float *, device const char *, device const half *, uint3, ushort, ushort);",
      w.tensor_entry(),
      w.msl_const(),
    );
  }
  assemble_msl(METAL_SIMD_PRELUDE, &[&params, &consts, METAL_COMMON, GEMM_SIMD_BODY, &inst])
}

pub(super) static GEMM_WTYPE: Frag = Frag { src: "override WTYPE: u32;", uses: &[] };
pub(super) static GEMM_BIND_A: Frag =
  Frag { src: "@group(0) @binding(0) var<storage, read> a: array<f32>;", uses: &[] };
pub(super) static GEMM_BIND_BIAS: Frag =
  Frag { src: "@group(0) @binding(1) var<storage, read> bias: array<f32>;", uses: &[] };
pub(super) static GEMM_BIND_W: Frag =
  Frag { src: "@group(0) @binding(3) var<storage, read> w: array<u32>;", uses: &[] };
pub(super) static GEMM_RED256: Frag =
  Frag { src: "var<workgroup> red: array<f32, 256>;", uses: &[] };
pub(super) static RED8: Frag = Frag { src: "var<workgroup> red8: array<f32, 8>;", uses: &[] };
pub(super) static GEMM_DOT_K: Frag = Frag { src: include_str!("gemm_dot_k.wgsl"), uses: &[] };
pub(super) static GEMM_DOT8: Frag = Frag {
  src: include_str!("gemm_dot8.wgsl"),
  uses: &[&GEMM_WTYPE, &GEMM_BIND_W, &WEIGHTS, &GEMM_DOT_K],
};
pub(super) static GEMM_W_WORDS: Frag = Frag {
  src: include_str!("gemm_w_words.wgsl"),
  uses: &[&GEMM_WTYPE, &GEMM_BIND_W, &WEIGHTS, &HALF],
};
pub(super) static GEMM_LOAD_W8: Frag =
  Frag { src: include_str!("gemm_load_w8.wgsl"), uses: &[&GEMM_WTYPE, &GEMM_BIND_W, &WEIGHTS] };
pub(in crate::gpu) static GEMM_GROUP_SUM: Frag =
  Frag { src: include_str!("gemm_group_sum.wgsl"), uses: &[&GEMM_RED256] };
pub(in crate::gpu) static GEMM_GROUP_SUM_SG: Frag =
  Frag { src: include_str!("gemm_group_sum_sg.wgsl"), uses: &[] };
pub(in crate::gpu) static GEMM_SUM64: Frag =
  Frag { src: include_str!("gemm_sum64.wgsl"), uses: &[&GEMM_RED256] };
pub(in crate::gpu) static GEMM_SUM64_SG: Frag =
  Frag { src: include_str!("gemm_sum64_sg.wgsl"), uses: &[&RED8] };
pub(super) static GEMV_B8_LDS: Frag = Frag {
  src: concat!(
    "override M_MAX: u32 = 8u;\n",
    "var<workgroup> a_lds: array<vec4<f32>, 64u * M_MAX>;",
  ),
  uses: &[],
};
pub(super) static GEMV_B8_Q_RED: Frag =
  Frag { src: "var<workgroup> q_red: array<f32, 24u>;", uses: &[] };

pub(super) static F16_GEMM_HELPERS: Frag =
  Frag { src: include_str!("f16_gemm_helpers.wgsl"), uses: &[&GEMM_EPILOGUE] };
pub(super) static F16_Q8_HELPERS: Frag =
  Frag { src: include_str!("f16_q8_helpers.wgsl"), uses: &[&F16_GEMM_HELPERS] };
pub(super) static GEMM_F16_TILE: Frag =
  Frag { src: include_str!("gemm_f16_tile.wgsl"), uses: &[&F16_GEMM_HELPERS] };
pub(super) static GEMM_F16_16K_TILE: Frag =
  Frag { src: include_str!("gemm_f16_16k_tile.wgsl"), uses: &[&F16_GEMM_HELPERS] };
pub(super) static GEMM_F16_16K_EXACT_TILE: Frag =
  Frag { src: include_str!("gemm_f16_16k_exact_tile.wgsl"), uses: &[&F16_GEMM_HELPERS] };

pub(super) static COOP8_F16_ALIASES: Frag = Frag {
  src: concat!(
    "const F: u32 = 8u;\n",
    "alias AM = coop_mat8x8<f16, A>;\n",
    "alias BM = coop_mat8x8<f16, B>;\n",
    "alias CM = coop_mat8x8<f32, C>;",
  ),
  uses: &[],
};
pub(super) static COOP16_F16_ALIASES: Frag = Frag {
  src: concat!(
    "const F: u32 = 16u;\n",
    "alias AM = coop_mat16x16<f16, A>;\n",
    "alias BM = coop_mat16x16<f16, B>;\n",
    "alias CM = coop_mat16x16<f32, C>;",
  ),
  uses: &[],
};

// Specialization axes.

impl Axis for GemmWeight {
  const COUNT: usize = WEIGHT_TYPES;

  fn index(self) -> usize {
    self as usize
  }

  fn constants(index: usize, out: &mut Vec<(&'static str, f64)>) {
    out.push(("WTYPE", index as f64));
  }
}

/// Tight 3-slot specialization axis for K-quant-only kernels (`gemv_k`, `gemv_k_sg`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(in crate::gpu) enum KQuant {
  Q4K = 0,
  Q6K = 1,
  Q5K = 2,
}

impl KQuant {
  pub(in crate::gpu) const fn from_weight(w: GemmWeight) -> Self {
    match w {
      GemmWeight::Q4_K => Self::Q4K,
      GemmWeight::Q6_K => Self::Q6K,
      GemmWeight::Q5_K => Self::Q5K,
      _ => panic!("not a K-quant weight"),
    }
  }
}

impl Axis for KQuant {
  const COUNT: usize = 3;

  fn index(self) -> usize {
    self as usize
  }

  fn constants(index: usize, out: &mut Vec<(&'static str, f64)>) {
    let wtype = match index {
      0 => GemmWeight::Q4_K as u8,
      1 => GemmWeight::Q6_K as u8,
      2 => GemmWeight::Q5_K as u8,
      _ => unreachable!("KQuant index out of bounds"),
    };
    out.push(("WTYPE", f64::from(wtype)));
  }
}

/// Tile geometry (`cols × rows`) for `gemm_tile.wgsl`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum GemmTile {
  Cols128Rows64 = 0,
  Cols128Rows32 = 1,
  Cols64Rows64 = 2,
  Cols64Rows32 = 3,
}

impl GemmTile {
  pub(in crate::gpu) const fn from_dims(cols: u16, rows: u16) -> Self {
    match (cols, rows) {
      (128, 64) => Self::Cols128Rows64,
      (128, 32) => Self::Cols128Rows32,
      (64, 64) => Self::Cols64Rows64,
      (64, 32) => Self::Cols64Rows32,
      _ => panic!("unsupported GEMM tile geometry"),
    }
  }

  pub(in crate::gpu) const fn dims(self) -> (u16, u16) {
    match self {
      Self::Cols128Rows64 => (128, 64),
      Self::Cols128Rows32 => (128, 32),
      Self::Cols64Rows64 => (64, 64),
      Self::Cols64Rows32 => (64, 32),
    }
  }
}

impl Axis for GemmTile {
  const COUNT: usize = 4;

  fn index(self) -> usize {
    self as usize
  }

  fn constants(index: usize, out: &mut Vec<(&'static str, f64)>) {
    let tile = match index {
      0 => Self::Cols128Rows64,
      1 => Self::Cols128Rows32,
      2 => Self::Cols64Rows64,
      3 => Self::Cols64Rows32,
      _ => unreachable!("GemmTile index out of bounds"),
    };
    let (cols, rows) = tile.dims();
    // One f16 quad per k-step is `cols * 8` entries; activation stride is 9 quads per row.
    out.push(("ROWS", f64::from(rows)));
    out.push(("COLS", f64::from(cols)));
    out.push(("AT", f64::from(rows * 9)));
    out.push(("WT", f64::from(cols * 8)));
  }
}

/// Compile-time batch-row ceiling for `gemv_b8*` specializations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum BatchCap {
  M2 = 0,
  M4 = 1,
  M8 = 2,
}

impl BatchCap {
  /// Tightest specialization for `rows`, which is 1..=8 because `dispatch_gemv_batch` chunks `m`
  /// in eights; anything above 8 still gets `M8`.
  pub(in crate::gpu) const fn for_rows(rows: usize) -> Self {
    if rows <= 2 {
      Self::M2
    } else if rows <= 4 {
      Self::M4
    } else {
      Self::M8
    }
  }
}

impl Axis for BatchCap {
  const COUNT: usize = 3;

  fn index(self) -> usize {
    self as usize
  }

  fn constants(index: usize, out: &mut Vec<(&'static str, f64)>) {
    let max_rows = match index {
      0 => 2.0,
      1 => 4.0,
      2 => 8.0,
      _ => unreachable!("BatchCap index out of bounds"),
    };
    out.push(("M_MAX", max_rows));
  }
}

/// Row tile height specialization for `gemm_f16_{q8,f16,f32}.wgsl`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum F16Rows {
  Rows64 = 0,
  Rows32 = 1,
}

impl Axis for F16Rows {
  const COUNT: usize = 2;

  fn index(self) -> usize {
    self as usize
  }

  fn constants(index: usize, out: &mut Vec<(&'static str, f64)>) {
    let rows = match index {
      0 => 64.0,
      1 => 32.0,
      _ => unreachable!("F16Rows index out of bounds"),
    };
    out.push(("ROWS", rows));
  }
}

/// `4F` (`Short`) or `8F` (`Tall`) row height for cooperative-matrix `gemm_fast.wgsl`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum FastRowM8 {
  Short = 0,
  Tall = 1,
}

impl Axis for FastRowM8 {
  const COUNT: usize = 2;

  fn index(self) -> usize {
    self as usize
  }

  fn constants(index: usize, out: &mut Vec<(&'static str, f64)>) {
    let rows = match index {
      0 => 32.0,
      1 => 64.0,
      _ => unreachable!("FastRowM8 index out of bounds"),
    };
    out.push(("ROWS", rows));
  }
}

/// `4F` (`Short`) or `8F` (`Tall`) row height for 16×16 Wave32 `gemm_fast.wgsl`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum FastRowM16 {
  Short = 0,
  Tall = 1,
}

impl Axis for FastRowM16 {
  const COUNT: usize = 2;

  fn index(self) -> usize {
    self as usize
  }

  fn constants(index: usize, out: &mut Vec<(&'static str, f64)>) {
    let rows = match index {
      0 => 64.0,
      1 => 128.0,
      _ => unreachable!("FastRowM16 index out of bounds"),
    };
    out.push(("ROWS", rows));
  }
}

/// Row height and pairing specialization for 16×16 Wave64 `gemm_fast.wgsl` (`KS = 32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum FastW64Axis {
  ShortSingle = 0,
  TallSingle = 1,
  ShortPaired = 2,
  TallPaired = 3,
}

impl FastW64Axis {
  pub(in crate::gpu) const fn from_tiling(tiling: RowTiling, tall: bool) -> Self {
    match (tiling, tall) {
      (RowTiling::Single, false) => Self::ShortSingle,
      (RowTiling::Single, true) => Self::TallSingle,
      (RowTiling::Paired, false) => Self::ShortPaired,
      (RowTiling::Paired, true) => Self::TallPaired,
    }
  }
}

impl Axis for FastW64Axis {
  const COUNT: usize = 4;

  fn index(self) -> usize {
    self as usize
  }

  fn constants(index: usize, out: &mut Vec<(&'static str, f64)>) {
    let (rows, paired) = match index {
      0 => (64.0, false),
      1 => (128.0, false),
      2 => (64.0, true),
      3 => (128.0, true),
      _ => unreachable!("FastW64Axis index out of bounds"),
    };
    out.push(("ROWS", rows));
    out.push(("KS", 32.0));
    if paired {
      out.push(("PAIR_ROWS", 1.0));
    }
  }
}

// Interfaces.

interface! {
  /// Metal 4 tensor GEMM `f32` -> `f16` input cast (`gemm_tensor.metal::cast`).
  pub(in crate::gpu) Cast,
  CastParams {
    n4: u32,
  },
  CastBind {
    a: read vec4<f32>,
    h: read_write vec2<u32>,
  },
}

interface! {
  /// Shared 8-word, 5-binding interface for `gemm`, `gemm_wide`, `gemm_cpu`, `gemm_fast`, Metal
  /// `gemm_simd`/`gemm_tensor`, and all 5-binding `gemv*` kernels.
  pub(in crate::gpu) Gemm,
  GemmParams {
    m: u32,
    n: u32,
    k: u32,
    mode: u32,
    alpha: f32,
    dual: u32,
    offset: u32,
    src_k: u32,
  },
  GemmBind {
    a4: read vec4<f32>,
    norm_w4: read vec4<f32>,
    c: read_write f32,
    w2: read vec2<u32>,
    scales: read u32,
  },
}

impl GemmParams {
  pub(in crate::gpu) const fn compact(self) -> GemmCompactParams {
    GemmCompactParams {
      m: self.m,
      n: self.n,
      k: self.k,
      mode: self.mode,
      alpha: self.alpha,
      dual: self.dual,
    }
  }
}

interface! {
  /// 6-binding embedding lookup (`embed.wgsl`): shares `GemmParams`, adds `ids: array<u32>`.
  pub(in crate::gpu) Embed,
  params: Gemm,
  EmbedBind {
    a4: read vec4<f32>,
    norm_w4: read vec4<f32>,
    c: read_write f32,
    w2: read vec2<u32>,
    scales: read u32,
    ids: read u32,
  },
}

interface! {
  /// 6-word, 5-binding interface for `gemm_f16_q8.wgsl`.
  pub(in crate::gpu) GemmF16Q8,
  GemmCompactParams {
    m: u32,
    n: u32,
    k: u32,
    mode: u32,
    alpha: f32,
    dual: u32,
  },
  GemmF16Q8Bind {
    a4: read vec4<f32>,
    bias: read f32,
    c: read_write f32,
    w2: read vec2<u32>,
    scales_u32: read u32,
  },
}

interface! {
  /// 4-binding interface for `gemm_f16_f16.wgsl`.
  pub(in crate::gpu) GemmF16F16,
  params: GemmF16Q8,
  GemmF16F16Bind {
    a4: read vec4<f32>,
    bias: read f32,
    c: read_write f32,
    wf16: read vec4<f16>,
  },
}

interface! {
  /// 4-binding interface for `gemm_f16_f32.wgsl`.
  pub(in crate::gpu) GemmF16F32,
  params: GemmF16Q8,
  GemmF16F32Bind {
    a4: read vec4<f32>,
    bias: read f32,
    c: read_write f32,
    wf32: read vec4<f32>,
  },
}

interface! {
  /// 7-binding interface for compact `gemm_f16_16k_*.wgsl` with indirect overflow buffers.
  pub(in crate::gpu) GemmF16Ovf,
  params: GemmF16Q8,
  GemmF16OvfBind {
    a4: read vec4<f32>,
    bias: read f32,
    c: read_write f32,
    w2: read vec2<u32>,
    scales_u32: read u32,
    ovf_ind: read_write atomic<u32>,
    ovf_bits: read_write atomic<u32>,
  },
}

interface! {
  /// 7-binding interface for compact F32 `gemm_f16_16k_f32.wgsl` with indirect overflow buffers.
  pub(in crate::gpu) GemmF16OvfF32,
  params: GemmF16Q8,
  GemmF16OvfF32Bind {
    a4: read vec4<f32>,
    bias: read f32,
    c: read_write f32,
    wf32: read vec4<f32>,
    scales_u32: read u32,
    ovf_ind: read_write atomic<u32>,
    ovf_bits: read_write atomic<u32>,
  },
}

interface! {
  /// 6-binding interface for indirect exact fallback `gemm_f16_16k_exact_*.wgsl`.
  pub(in crate::gpu) GemmF16Exact,
  params: GemmF16Q8,
  GemmF16ExactBind {
    a4: read vec4<f32>,
    bias: read f32,
    c: read_write f32,
    w2: read vec2<u32>,
    scales_u32: read u32,
    ovf_bits: read_write atomic<u32>,
  },
}

interface! {
  /// 6-binding interface for indirect exact fallback `gemm_f16_16k_exact_f32.wgsl`.
  pub(in crate::gpu) GemmF16ExactF32,
  params: GemmF16Q8,
  GemmF16ExactF32Bind {
    a4: read vec4<f32>,
    bias: read f32,
    c: read_write f32,
    wf32: read vec4<f32>,
    scales_u32: read u32,
    ovf_bits: read_write atomic<u32>,
  },
}

interface! {
  /// Parameterless 1-binding reset kernel for compact overflow indirect dispatch args.
  pub(in crate::gpu) CompactReset,
  no_params,
  CompactResetBind {
    ind: read_write u32,
  },
}

/// Returns the `Def` for a cooperative-matrix [`FastTier`] and weight type.
pub(in crate::gpu) const fn fast_gemm_def(
  tier: FastTier,
  ty: GemmWeight,
) -> &'static crate::gpu::kernel::Def {
  use crate::gpu::kernel::Kernel;
  let f16 = matches!(ty, GemmWeight::F16);
  match (tier, f16) {
    (FastTier::Matrix8, false) => super::GemmFastM8PackedKernel::DEF,
    (FastTier::Matrix8, true) => super::GemmFastM8F16Kernel::DEF,
    (FastTier::Matrix16(Matrix16::Wave32), false) => super::GemmFastM16W32PackedKernel::DEF,
    (FastTier::Matrix16(Matrix16::Wave32), true) => super::GemmFastM16W32F16Kernel::DEF,
    (FastTier::Matrix16(Matrix16::Wave64(_)), false) => super::GemmFastM16W64PackedKernel::DEF,
    (FastTier::Matrix16(Matrix16::Wave64(_)), true) => super::GemmFastM16W64F16Kernel::DEF,
  }
}

/// Override constants for one `(tier, ty, tall)` cooperative-matrix GEMM specialization.
pub(in crate::gpu) fn fast_gemm_constants(
  tier: FastTier,
  ty: GemmWeight,
  tall: bool,
) -> Vec<(&'static str, f64)> {
  let mut out = Vec::with_capacity(4);
  if ty != GemmWeight::F16 {
    GemmWeight::constants(ty.index(), &mut out);
  }
  match tier {
    FastTier::Matrix8 => {
      let row = if tall { FastRowM8::Tall } else { FastRowM8::Short };
      FastRowM8::constants(row.index(), &mut out);
    }
    FastTier::Matrix16(Matrix16::Wave32) => {
      let row = if tall { FastRowM16::Tall } else { FastRowM16::Short };
      FastRowM16::constants(row.index(), &mut out);
    }
    FastTier::Matrix16(Matrix16::Wave64(tiling)) => {
      FastW64Axis::constants(FastW64Axis::from_tiling(tiling, tall).index(), &mut out);
    }
  }
  out
}

/// Lazy per-weight caches for portable `gemm`, `gemm_wide`, and `gemm_cpu` sharing one `Abi<Gemm>`.
pub(in crate::gpu) struct GemmKernels {
  pub(in crate::gpu) abi: Abi<Gemm>,
  pub(in crate::gpu) tile: PortableTile,
  pub(in crate::gpu) f16_staged: Slots<super::GemmKernel>,
  pub(in crate::gpu) f32_staged: Slots<super::GemmWideKernel>,
  pub(in crate::gpu) cpu: Slots<super::GemmCpuKernel>,
}

impl GemmKernels {
  pub(in crate::gpu) fn new(abi: Abi<Gemm>, tile: PortableTile) -> Self {
    Self { abi, tile, f16_staged: Slots::new(), f32_staged: Slots::new(), cpu: Slots::new() }
  }
}

/// Shared explicit layouts and lazy per-variant `Slots<K>` replacing `GemvCache`.
pub(in crate::gpu) struct GemvKernels {
  pub(in crate::gpu) abi: Abi<Gemm>,
  pub(in crate::gpu) embed_abi: Abi<Embed>,
  subgroup: bool,
  plain: Slots<super::GemvKernel>,
  plain_sg: Slots<super::GemvSgKernel>,
  wide: Slots<super::GemvWideKernel>,
  wide_sg: Slots<super::GemvWideSgKernel>,
  kquant: Slots<super::GemvKKernel>,
  kquant_sg: Slots<super::GemvKSgKernel>,
  wide_rms: Slots<super::GemvWideRmsKernel>,
  wide_rms_sg: Slots<super::GemvWideRmsSgKernel>,
  wide_rms_swiglu: Slots<super::GemvWideRmsSwiGluKernel>,
  wide_rms_swiglu_sg: Slots<super::GemvWideRmsSwiGluSgKernel>,
  b8: Slots<super::GemvB8Kernel>,
  b8_sg: Slots<super::GemvB8SgKernel>,
  b8_rms: Slots<super::GemvB8RmsKernel>,
  b8_rms_sg: Slots<super::GemvB8RmsSgKernel>,
  b8_rms_swiglu: Slots<super::GemvB8RmsSwiGluKernel>,
  b8_rms_swiglu_sg: Slots<super::GemvB8RmsSwiGluSgKernel>,
  embed: Slots<super::EmbedKernel>,
  #[cfg(test)]
  compiled: std::sync::atomic::AtomicUsize,
}

impl GemvKernels {
  pub(in crate::gpu) fn new(device: &wgpu::Device, abi: Abi<Gemm>, subgroup: bool) -> Self {
    Self {
      abi,
      embed_abi: Abi::new(device),
      subgroup,
      plain: Slots::new(),
      plain_sg: Slots::new(),
      wide: Slots::new(),
      wide_sg: Slots::new(),
      kquant: Slots::new(),
      kquant_sg: Slots::new(),
      wide_rms: Slots::new(),
      wide_rms_sg: Slots::new(),
      wide_rms_swiglu: Slots::new(),
      wide_rms_swiglu_sg: Slots::new(),
      b8: Slots::new(),
      b8_sg: Slots::new(),
      b8_rms: Slots::new(),
      b8_rms_sg: Slots::new(),
      b8_rms_swiglu: Slots::new(),
      b8_rms_swiglu_sg: Slots::new(),
      embed: Slots::new(),
      #[cfg(test)]
      compiled: std::sync::atomic::AtomicUsize::new(0),
    }
  }

  fn get_slot<'a, K: crate::gpu::kernel::Kernel>(
    &'a self,
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    slots: &'a Slots<K>,
    variant: K::Axis,
  ) -> &'a crate::gpu::Pipeline {
    #[cfg(test)]
    let was_present = slots.is_cached(variant);
    let pipe =
      slots.get(device, layout, variant).unwrap_or_else(|e| panic!("{} failed: {e}", K::DEF.name));
    #[cfg(test)]
    if !was_present {
      self.compiled.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    pipe
  }

  pub(in crate::gpu) fn plain(
    &self,
    device: &wgpu::Device,
    w: GemmWeight,
  ) -> &crate::gpu::Pipeline {
    if self.subgroup {
      self.get_slot(device, &self.abi.layout, &self.plain_sg, w)
    } else {
      self.get_slot(device, &self.abi.layout, &self.plain, w)
    }
  }

  pub(in crate::gpu) fn wide(&self, device: &wgpu::Device, w: GemmWeight) -> &crate::gpu::Pipeline {
    if self.subgroup {
      self.get_slot(device, &self.abi.layout, &self.wide_sg, w)
    } else {
      self.get_slot(device, &self.abi.layout, &self.wide, w)
    }
  }

  pub(in crate::gpu) fn kquant(
    &self,
    device: &wgpu::Device,
    w: GemmWeight,
  ) -> &crate::gpu::Pipeline {
    let kq = KQuant::from_weight(w);
    if self.subgroup {
      self.get_slot(device, &self.abi.layout, &self.kquant_sg, kq)
    } else {
      self.get_slot(device, &self.abi.layout, &self.kquant, kq)
    }
  }

  pub(in crate::gpu) fn wide_rms(
    &self,
    device: &wgpu::Device,
    w: GemmWeight,
  ) -> &crate::gpu::Pipeline {
    if self.subgroup {
      self.get_slot(device, &self.abi.layout, &self.wide_rms_sg, w)
    } else {
      self.get_slot(device, &self.abi.layout, &self.wide_rms, w)
    }
  }

  pub(in crate::gpu) fn wide_rms_swiglu(
    &self,
    device: &wgpu::Device,
    w: GemmWeight,
  ) -> &crate::gpu::Pipeline {
    if self.subgroup {
      self.get_slot(device, &self.abi.layout, &self.wide_rms_swiglu_sg, w)
    } else {
      self.get_slot(device, &self.abi.layout, &self.wide_rms_swiglu, w)
    }
  }

  pub(in crate::gpu) fn b8(
    &self,
    device: &wgpu::Device,
    w: GemmWeight,
    cap: BatchCap,
  ) -> &crate::gpu::Pipeline {
    if self.subgroup {
      self.get_slot(device, &self.abi.layout, &self.b8_sg, (w, cap))
    } else {
      self.get_slot(device, &self.abi.layout, &self.b8, (w, cap))
    }
  }

  pub(in crate::gpu) fn b8_rms(
    &self,
    device: &wgpu::Device,
    w: GemmWeight,
    cap: BatchCap,
  ) -> &crate::gpu::Pipeline {
    if self.subgroup {
      self.get_slot(device, &self.abi.layout, &self.b8_rms_sg, (w, cap))
    } else {
      self.get_slot(device, &self.abi.layout, &self.b8_rms, (w, cap))
    }
  }

  pub(in crate::gpu) fn b8_rms_swiglu(
    &self,
    device: &wgpu::Device,
    w: GemmWeight,
    cap: BatchCap,
  ) -> &crate::gpu::Pipeline {
    if self.subgroup {
      self.get_slot(device, &self.abi.layout, &self.b8_rms_swiglu_sg, (w, cap))
    } else {
      self.get_slot(device, &self.abi.layout, &self.b8_rms_swiglu, (w, cap))
    }
  }

  pub(in crate::gpu) fn embed(
    &self,
    device: &wgpu::Device,
    w: GemmWeight,
  ) -> &crate::gpu::Pipeline {
    self.get_slot(device, &self.embed_abi.layout, &self.embed, w)
  }

  #[cfg(test)]
  pub(in crate::gpu) fn compiled_count(&self) -> usize {
    self.compiled.load(std::sync::atomic::Ordering::Relaxed)
  }
}
