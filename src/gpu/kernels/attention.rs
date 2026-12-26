// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Attention kernel interfaces, shared fragments, LDS constants, and `Op<I>` tier chains.

use super::{
  AttentionFastKernel, FLASH_SG_TILE, FlashCoop8Kernel, FlashF16W32Kernel, FlashF16W64Kernel,
  FlashPortableKernel, FlashSgKernel, HALF_PACK4, LANE_REDUCE8, PV_OUT, Relative16kKernel,
  RelativeF16Kernel, RelativePortableKernel, STORE_FP,
};
use crate::gpu::KernelId;
use crate::gpu::kernel::{Candidate, Facts, Frag, Op, interface};
use crate::gpu::tiers::F16_COMPACT_LDS;

/// Cooperative 8×8 F32 matrix aliases shared by `flash_coop8` and `attention_fast`.
pub(super) static COOP8_F32_ALIASES: Frag = Frag {
  src: concat!(
    "alias AM = coop_mat8x8<f32, A>;\n",
    "alias BM = coop_mat8x8<f32, B>;\n",
    "alias CM = coop_mat8x8<f32, C>;",
  ),
  uses: &[],
};

/// Shared `fp`/`fx` probability tile and workgroup-memory online softmax for portable flash and
/// relative attention.
pub(super) static ONLINE_SOFTMAX_FX: Frag =
  Frag { src: include_str!("online_softmax_fx.wgsl"), uses: &[] };

/// Fixed-32-key P×V accumulator over f16-packed `fk` (`flash_sg`).
pub(in crate::gpu) static PV_ACC_FK_32: Frag = Frag {
  src: concat!(
    "fn pv_acc_fk(lx: u32, ly: u32) -> PvOut {\n",
    "  var a0 = vec4(0.0);\n",
    "  var b0 = vec4(0.0);\n",
    "  var a1 = vec4(0.0);\n",
    "  var b1 = vec4(0.0);\n",
    "  for (var j = 0u; j < 32u; j++) {\n",
    "    let pj = fp[j * 16u + ly];\n",
    "    let va = unpack4(fk[j * 16u + lx]);\n",
    "    let vb = unpack4(fk[j * 16u + 8u + lx]);\n",
    "    a0 += pj.x * va;\n",
    "    b0 += pj.x * vb;\n",
    "    a1 += pj.y * va;\n",
    "    b1 += pj.y * vb;\n",
    "  }\n",
    "  return PvOut(a0, b0, a1, b1);\n",
    "}\n",
  ),
  uses: &[&PV_OUT, &HALF_PACK4, &FLASH_SG_TILE],
};

/// Fixed-32-key P×V accumulator over f32 `fk` (`flash_portable`).
pub(in crate::gpu) static PV_ACC_FK_F32: Frag = Frag {
  src: concat!(
    "fn pv_acc_fk(lx: u32, ly: u32) -> PvOut {\n",
    "  var a0 = vec4(0.0);\n",
    "  var b0 = vec4(0.0);\n",
    "  var a1 = vec4(0.0);\n",
    "  var b1 = vec4(0.0);\n",
    "  for (var j = 0u; j < 32u; j++) {\n",
    "    let pj = fp[j * 16u + ly];\n",
    "    let va = fk[j * 16u + lx];\n",
    "    let vb = fk[j * 16u + 8u + lx];\n",
    "    a0 += pj.x * va;\n",
    "    b0 += pj.x * vb;\n",
    "    a1 += pj.y * va;\n",
    "    b1 += pj.y * vb;\n",
    "  }\n",
    "  return PvOut(a0, b0, a1, b1);\n",
    "}\n",
  ),
  uses: &[&PV_OUT],
};

/// Fixed-32-key P×V accumulator over f32 `rq` (`relative_portable`).
pub(in crate::gpu) static PV_ACC_RQ: Frag = Frag {
  src: concat!(
    "fn pv_acc_rq(lx: u32, ly: u32) -> PvOut {\n",
    "  var a0 = vec4(0.0);\n",
    "  var b0 = vec4(0.0);\n",
    "  var a1 = vec4(0.0);\n",
    "  var b1 = vec4(0.0);\n",
    "  for (var j = 0u; j < 32u; j++) {\n",
    "    let pj = fp[j * 16u + ly];\n",
    "    let va = rq[j * 16u + lx];\n",
    "    let vb = rq[j * 16u + 8u + lx];\n",
    "    a0 += pj.x * va;\n",
    "    b0 += pj.x * vb;\n",
    "    a1 += pj.y * va;\n",
    "    b1 += pj.y * vb;\n",
    "  }\n",
    "  return PvOut(a0, b0, a1, b1);\n",
    "}\n",
  ),
  uses: &[&PV_OUT],
};

/// Fixed-32-key P×V accumulator over f16-packed `rr2` (`relative_f16`).
pub(in crate::gpu) static PV_ACC_RR2: Frag = Frag {
  src: concat!(
    "fn pv_acc_rr2(lx: u32, ly: u32) -> PvOut {\n",
    "  var a0 = vec4(0.0);\n",
    "  var b0 = vec4(0.0);\n",
    "  var a1 = vec4(0.0);\n",
    "  var b1 = vec4(0.0);\n",
    "  for (var j = 0u; j < 32u; j++) {\n",
    "    let pj = fp[j * 16u + ly];\n",
    "    let va = unpack4(rr2[j * 16u + lx]);\n",
    "    let vb = unpack4(rr2[j * 16u + 8u + lx]);\n",
    "    a0 += pj.x * va;\n",
    "    b0 += pj.x * vb;\n",
    "    a1 += pj.y * va;\n",
    "    b1 += pj.y * vb;\n",
    "  }\n",
    "  return PvOut(a0, b0, a1, b1);\n",
    "}\n",
  ),
  uses: &[&PV_OUT, &HALF_PACK4, &LANE_REDUCE8, &STORE_FP],
};

/// Workgroup storage of portable `flash` (`fq` 8 KiB + `fk` 8 KiB + `fp` 4 KiB + `fx` 1 KiB).
pub(in crate::gpu) const FLASH_LDS: u32 = 1024 * 8 + 512 * 16 + 512 * 8 + 256 * 4;
/// Workgroup storage of portable `relative` (`rq` 8 KiB + `rk` 4 KiB + `rr` 8 KiB + `fp` 4 KiB +
/// `fx` 1 KiB).
pub(in crate::gpu) const RELATIVE_LDS: u32 = 512 * 16 + 512 * 8 + 1024 * 8 + 512 * 8 + 256 * 4;
/// Workgroup storage of compact `relative_16k` (`rr` 1 KiB + `fx` 512 B + `fp` 512 B).
pub(in crate::gpu) const RELATIVE_16K_LDS: u32 = 128 * 8 + 128 * 4 + 256 * 2;
/// Workgroup storage of subgroup `flash_sg` (`fk` 4 KiB + `fp` 4 KiB).
pub(in crate::gpu) const FLASH_SG_LDS: u32 = 512 * 8 + 512 * 8;
/// Workgroup storage of subgroup `relative_f16` (`rk` 2 KiB + `rr2` 4 KiB + `fp` 4 KiB).
pub(in crate::gpu) const RELATIVE_F16_LDS: u32 = 256 * 8 + 512 * 8 + 512 * 8;
/// Workgroup storage of 8×8 coop `flash_coop8` (`sc` 8 KiB + `xs` 1.5 KiB + `qt` 2 KiB).
pub(in crate::gpu) const FLASH_COOP8_LDS: u32 = 2048 * 4 + 384 * 4 + 512 * 4;
/// Workgroup storage of 16×16 coop f16 `flash_f16` (`kv` 9 KiB + `sc` 9 KiB + `rows` 512 B).
pub(in crate::gpu) const FLASH_F16_LDS: u32 = (2 * 64 * 36) * 2 + (64 * 36) * 4 + 128 * 4;
/// Workgroup storage of 8×8 coop `attention_fast` (`sc` 5184 B + `acc` 8 KiB).
pub(in crate::gpu) const ATTENTION_FAST_LDS: u32 = 1296 * 4 + 2048 * 4;

interface! {
  /// Portable attention score matrix `s[heads][t][t] = scale * q·k (+ relative pos term)`.
  pub(in crate::gpu) Scores,
  ScoresParams {
    t: u32,
    ch: u32,
    head_dim: u32,
    scale: f32,
    stride: u32,
    relative: u32,
  },
  ScoresBind {
    sc_qk: read f32,
    sc_pos: read f32,
    sc_s: read_write f32,
  },
}

interface! {
  /// Portable attention value multiply `o[t][ch] = s·v`.
  pub(in crate::gpu) Values,
  ValuesParams {
    t: u32,
    ch: u32,
    head_dim: u32,
    v_stride: u32,
    v_offset: u32,
  },
  ValuesBind {
    va_s: read f32,
    va_v: read f32,
    va_o: read_write f32,
  },
}

interface! {
  /// `vec4<f32>` flash attention (`flash_portable` and `flash_sg`).
  pub(in crate::gpu) FlashVec4,
  FlashParams {
    t: u32,
    ch: u32,
    head_dim: u32,
    scale: f32,
    stride: u32,
    v_stride: u32,
    v_offset: u32,
  },
  FlashVec4Bind {
    fl_qk: read vec4<f32>,
    fl_v: read vec4<f32>,
    fl_o: read_write vec4<f32>,
  },
}

interface! {
  /// 16×16 cooperative-matrix f16 flash attention (`flash_f16`).
  pub(in crate::gpu) FlashF16,
  params: FlashVec4,
  FlashF16Bind {
    qk: read vec4<f32>,
    v: read vec4<f32>,
    o: read_write f32,
  },
}

interface! {
  /// 8×8 cooperative-matrix f32 flash attention (`flash_coop8`).
  pub(in crate::gpu) FlashCoop8,
  params: FlashVec4,
  FlashCoop8Bind {
    qk: read f32,
    v: read f32,
    o: read_write f32,
  },
}

interface! {
  /// `vec4<f32>` relative flash attention (`relative_portable` and `relative_16k`).
  pub(in crate::gpu) RelativeVec4,
  params: FlashVec4,
  RelativeVec4Bind {
    rl_qk: read vec4<f32>,
    rl_pos: read vec4<f32>,
    rl_o: read_write vec4<f32>,
  },
}

interface! {
  /// 4-binding `vec4<f32>` subgroup relative attention (`relative_f16`).
  pub(in crate::gpu) RelativeF16,
  params: FlashVec4,
  RelativeF16Bind {
    rl_qk: read vec4<f32>,
    rl_v: read vec4<f32>,
    rl_pos: read vec4<f32>,
    rl_o: read_write vec4<f32>,
  },
}

interface! {
  /// 4-binding scalar `f32` 8×8 cooperative relative attention (`attention_fast`).
  pub(in crate::gpu) AttentionFast,
  params: FlashVec4,
  AttentionFastBind {
    att_qk: read f32,
    att_v: read f32,
    att_pos: read f32,
    att_o: read_write f32,
  },
}

pub(in crate::gpu) const fn probe_flash_params(head_dim: usize) -> FlashParams {
  FlashParams {
    t: 1,
    ch: head_dim as u32,
    head_dim: head_dim as u32,
    scale: 1.0,
    stride: 0,
    v_stride: 0,
    v_offset: 0,
  }
}

fn flash_portable_fits(f: &Facts) -> std::result::Result<(), &'static str> {
  if f.max_lds < FLASH_LDS {
    return Err("workgroup storage under 21 KiB");
  }
  Ok(())
}

fn flash_portable_takes(p: &FlashParams) -> bool {
  p.head_dim >= 4 && p.head_dim <= 64 && p.head_dim.is_multiple_of(4)
}

fn relative_portable_fits(f: &Facts) -> std::result::Result<(), &'static str> {
  if f.max_lds < RELATIVE_LDS {
    return Err("workgroup storage under 25 KiB");
  }
  Ok(())
}

fn relative_16k_fits(f: &Facts) -> std::result::Result<(), &'static str> {
  if f.max_lds < RELATIVE_16K_LDS {
    return Err("workgroup storage under 2 KiB");
  }
  if f.max_lds >= F16_COMPACT_LDS {
    return Err("compact relative_16k reserved for < 24 KiB workgroup storage");
  }
  Ok(())
}

fn relative_takes(p: &FlashParams) -> bool {
  p.head_dim >= 4 && p.head_dim <= 128 && p.head_dim.is_multiple_of(4)
}

fn flash_sg_fits(f: &Facts) -> std::result::Result<(), &'static str> {
  if f.effective_min_subgroup() < 8 {
    return Err("min subgroup size under 8 lanes");
  }
  if f.max_lds < FLASH_SG_LDS {
    return Err("workgroup storage under 8 KiB");
  }
  Ok(())
}

fn relative_f16_fits(f: &Facts) -> std::result::Result<(), &'static str> {
  if f.effective_min_subgroup() < 8 {
    return Err("min subgroup size under 8 lanes");
  }
  if f.max_lds < RELATIVE_F16_LDS {
    return Err("workgroup storage under 10 KiB");
  }
  Ok(())
}

fn flash_coop8_fits(f: &Facts) -> std::result::Result<(), &'static str> {
  if f.max_lds < FLASH_COOP8_LDS {
    return Err("workgroup storage under 11.5 KiB");
  }
  Ok(())
}

fn flash_coop8_takes(p: &FlashParams) -> bool {
  p.head_dim >= 32
    && (p.head_dim.is_multiple_of(32) || (p.head_dim <= 64 && p.head_dim.is_multiple_of(4)))
}

fn flash_f16_fits(f: &Facts) -> std::result::Result<(), &'static str> {
  if f.max_lds < FLASH_F16_LDS {
    return Err("workgroup storage under 18.5 KiB");
  }
  Ok(())
}

fn attention_fast_fits(f: &Facts) -> std::result::Result<(), &'static str> {
  if f.backend != wgpu::Backend::Metal {
    return Err("attention_fast is Metal-only");
  }
  if f.max_lds < ATTENTION_FAST_LDS {
    return Err("workgroup storage under 13.1 KiB");
  }
  Ok(())
}

fn attention_fast_takes(p: &FlashParams) -> bool {
  p.head_dim >= 8 && p.head_dim <= 128 && p.head_dim.is_multiple_of(8)
}

/// Portable tier chain for non-relative flash attention (`flash_portable`).
pub(in crate::gpu) static FLASH_PORTABLE: Op<FlashVec4> =
  Op(&[Candidate::of::<FlashPortableKernel>(None, flash_portable_fits, flash_portable_takes)]);

/// Portable tier chain for relative flash attention (`relative_portable` -> `relative_16k`).
pub(in crate::gpu) static RELATIVE_PORTABLE: Op<RelativeVec4> = Op(&[
  Candidate::of::<RelativePortableKernel>(None, relative_portable_fits, relative_takes),
  Candidate::of::<Relative16kKernel>(
    Some(KernelId::Relative16k),
    relative_16k_fits,
    relative_takes,
  ),
]);

/// Fast tier chain for non-cooperative subgroup flash attention (`flash_sg`).
pub(in crate::gpu) static FLASH_SG: Op<FlashVec4> = Op(&[Candidate::of::<FlashSgKernel>(
  Some(KernelId::FlashSg),
  flash_sg_fits,
  flash_portable_takes,
)]);

/// Fast tier chain for subgroup relative flash attention (`relative_f16`).
pub(in crate::gpu) static RELATIVE_F16: Op<RelativeF16> =
  Op(&[Candidate::of::<RelativeF16Kernel>(
    Some(KernelId::RelativeF16),
    relative_f16_fits,
    relative_takes,
  )]);

/// Fast tier chain for 8×8 cooperative flash attention (`flash_coop8`).
pub(in crate::gpu) static FLASH_COOP8: Op<FlashCoop8> = Op(&[Candidate::of::<FlashCoop8Kernel>(
  Some(KernelId::FlashFast),
  flash_coop8_fits,
  flash_coop8_takes,
)]);

/// Fast tier chain for 16×16 cooperative f16 flash attention (Wave32).
pub(in crate::gpu) static FLASH_F16_W32: Op<FlashF16> = Op(&[Candidate::of::<FlashF16W32Kernel>(
  Some(KernelId::FlashFast),
  flash_f16_fits,
  flash_portable_takes,
)]);

/// Fast tier chain for 16×16 cooperative f16 flash attention (Wave64).
pub(in crate::gpu) static FLASH_F16_W64: Op<FlashF16> = Op(&[Candidate::of::<FlashF16W64Kernel>(
  Some(KernelId::FlashFast),
  flash_f16_fits,
  flash_portable_takes,
)]);

/// Fast tier chain for 16×16 cooperative f16 flash attention (Wave32 / Wave64).
pub(in crate::gpu) static FLASH_F16: Op<FlashF16> = Op(&[
  Candidate::of::<FlashF16W32Kernel>(
    Some(KernelId::FlashFast),
    flash_f16_fits,
    flash_portable_takes,
  ),
  Candidate::of::<FlashF16W64Kernel>(
    Some(KernelId::FlashFast),
    flash_f16_fits,
    flash_portable_takes,
  ),
]);

/// Fast tier chain for 8×8 cooperative relative attention (`attention_fast`).
pub(in crate::gpu) static ATTENTION_FAST: Op<AttentionFast> =
  Op(&[Candidate::of::<AttentionFastKernel>(
    Some(KernelId::RelativeFast),
    attention_fast_fits,
    attention_fast_takes,
  )]);
