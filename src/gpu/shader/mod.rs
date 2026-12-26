// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Composable WGSL shader assembly.
//!
//! Replaces `swap_fns` and literal `.replace(...)` patches with explicit, typed fragment lists
//! so shared weight readers, activations, staging layouts, and portable/subgroup reductions have
//! one source of truth each.

mod attention;
mod combine;
mod emit;
mod gemm;
mod gemv_b8;
mod models;
#[cfg(test)]
pub(crate) mod tests;
mod tiger;

pub(super) use attention::{
  attention_fast_source, attention_source, flash_coop8_source, flash_f16_source, flash_sg_source,
  ops_fast_source, relative_16k_source, relative_f16_source,
};
#[cfg(test)]
pub(super) use attention::{ops_test_source, rel_attn_stream_sg_source};
pub(in crate::gpu) use emit::{PV_OUT_STRUCT, STORE_FP};
#[cfg(test)]
use emit::{PortableGroupSum, ReduceOp, emit_group_sum, emit_reduce, emit_reduce256_pair};
#[cfg(test)]
use gemm::{GEMM_BODY, GEMM_FAST_BODY};
pub(super) use gemm::{
  compact_reset_source, gemm_f16_compact_exact_source, gemm_f16_compact_source, gemm_f16_source,
  gemm_fast_source, gemm_simd_source, gemm_source, gemm_tensor_source,
};
pub(super) use models::{
  cohere_source, decode_source, gemma3_source, gemma4_source, qwen3_batch_source, qwen35_source,
  zap_source,
};
pub(super) use tiger::tiger_source;

/// Reduction strategy selected from adapter subgroup capabilities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Reduction {
  Portable,
  Subgroup,
}

/// Workgroup `W` tile staging precision for `gemm.wgsl`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WtStaging {
  /// Two binary16 pairs per `vec4` (saves LDS, matches ggml-metal rounding).
  F16,
  /// Full `vec4<f32>` staging for weights outside binary16's finite range.
  F32,
}

/// Weight-staging entry point for `gemm_fast.wgsl`.
///
/// Naga forbids one entry point from statically referencing both `@binding(3)` views (`w` and
/// `wf16`), so each module selects one tiny shim calling `stage_w_tile` or `stage_wf16_tile`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FastStage {
  Packed,
  F16,
}

pub(super) const WEIGHTS: &str = include_str!("../wgsl/weights.wgsl");
pub(in crate::gpu) const ACTIVATIONS: &str = include_str!("../wgsl/activations.wgsl");
pub(in crate::gpu) const ARGMAX: &str = include_str!("../wgsl/argmax.wgsl");
pub(in crate::gpu) const ARGMAX_SCAN: &str = include_str!("../wgsl/argmax_scan.wgsl");
pub(in crate::gpu) const HALF: &str = include_str!("../wgsl/half.wgsl");
pub(in crate::gpu) const HALF_PACK4: &str = include_str!("../wgsl/half_pack4.wgsl");
pub(super) const PARAMS: &str = include_str!("../wgsl/params.wgsl");
pub(in crate::gpu) const ROPE: &str = include_str!("../wgsl/rope.wgsl");
pub(in crate::gpu) const LANE_REDUCE8: &str = include_str!("../wgsl/lane_reduce8.wgsl");
pub(in crate::gpu) const FLASH_SG_TILE: &str = include_str!("../wgsl/flash_sg_tile.wgsl");
pub(super) const F16_GEMM_COMMON: &str = include_str!("../wgsl/f16_gemm_common.wgsl");
pub(super) const GEMM_EPILOGUE: &str = include_str!("../wgsl/gemm_epilogue.wgsl");
#[cfg(test)]
pub(super) const OPS_COMMON: &str = include_str!("../wgsl/ops_common.wgsl");
pub(super) const OPS_NORM_CONV: &str = include_str!("../wgsl/ops_norm_conv.wgsl");
pub(in crate::gpu) const NORM_HELPER: &str = include_str!("../wgsl/norm_helper.wgsl");
pub(in crate::gpu) const CONV_GLU_HELPER: &str = include_str!("../wgsl/conv_glu_helper.wgsl");
pub(in crate::gpu) const REDUCE256: &str = include_str!("../kernels/reduce256.wgsl");
pub(in crate::gpu) const REDUCE256_SG: &str = include_str!("../kernels/reduce256_sg.wgsl");
pub(in crate::gpu) const ROW1024: &str = "var<workgroup> row: array<f32, 1024>;";
pub(super) const STAGING_F16: &str = include_str!("../wgsl/staging_f16.wgsl");
pub(super) const STAGING_F32: &str = include_str!("../wgsl/staging_f32.wgsl");
pub(super) const FAST_STAGE_PACKED: &str = include_str!("../wgsl/fast_stage_packed.wgsl");
pub(super) const FAST_STAGE_F16: &str = include_str!("../wgsl/fast_stage_f16.wgsl");
pub(super) const METAL_COMMON: &str = include_str!("../gemm_common.metal");

/// Joins WGSL fragments in order with blank-line separators; any `enable` directives live in
/// `prelude` so they always precede module declarations.
pub(super) fn assemble(prelude: &[&str], parts: &[&str]) -> String {
  let cap = prelude.iter().chain(parts.iter()).map(|s| s.len() + 1).sum();
  let mut out = String::with_capacity(cap);
  for p in prelude.iter().chain(parts.iter()) {
    out.push_str(p);
    if !p.ends_with('\n') {
      out.push('\n');
    }
    out.push('\n');
  }
  out
}
