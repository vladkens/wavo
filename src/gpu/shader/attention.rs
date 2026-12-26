// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Attention, flash attention, relative attention, spatial, and encoder ops shader assembly.

use super::emit::{
  PV_OUT_STRUCT, ReduceOp, STORE_FP, emit_attn_params, emit_ops_params, emit_pv_acc, emit_reduce,
};
use super::{
  ACTIVATIONS, ARGMAX, FLASH_SG_TILE, HALF_PACK4, LANE_REDUCE8, OPS_COMMON, OPS_NORM_CONV, ROPE,
  Reduction, assemble,
};

const ATTENTION_BODY: &str = include_str!("../attention.wgsl");
const ATTENTION_FAST_BODY: &str = include_str!("../attention_fast.wgsl");
const FLASH_COOP8_BODY: &str = include_str!("../flash.wgsl");
const FLASH_F16_BODY: &str = include_str!("../flash_f16.wgsl");
const FLASH_SG_BODY: &str = include_str!("../flash_sg.wgsl");
#[cfg(test)]
const REL_ATTN_STREAM_SG_BODY: &str = include_str!("../rel_attn_stream_sg.wgsl");
const RELATIVE_F16_BODY: &str = include_str!("../relative_f16.wgsl");
const RELATIVE_16K_BODY: &str = include_str!("../relative_16k.wgsl");
const SPATIAL_BODY: &str = include_str!("../spatial.wgsl");
const OPS_BODY: &str = include_str!("../ops.wgsl");
#[cfg(test)]
const OPS_TEST_BODY: &str = include_str!("../ops_test.wgsl");
const OPS_FAST_BODY: &str = include_str!("../ops_fast.wgsl");

const COOP8_F32_PRELUDE: &str = concat!(
  "enable wgpu_cooperative_matrix;\n",
  "alias AM = coop_mat8x8<f32, A>;\n",
  "alias BM = coop_mat8x8<f32, B>;\n",
  "alias CM = coop_mat8x8<f32, C>;\n",
);

pub(in crate::gpu) fn attention_source() -> String {
  let pv_fk = emit_pv_acc("pv_acc_fk", "fk", false, Some(32));
  let pv_rq = emit_pv_acc("pv_acc_rq", "rq", false, Some(32));
  assemble(&[], &[emit_attn_params(true), ATTENTION_BODY, STORE_FP, PV_OUT_STRUCT, &pv_fk, &pv_rq])
}

pub(in crate::gpu) fn attention_fast_source() -> String {
  assemble(&[COOP8_F32_PRELUDE], &[emit_attn_params(true), ATTENTION_FAST_BODY])
}

pub(in crate::gpu) fn flash_coop8_source() -> String {
  assemble(&[COOP8_F32_PRELUDE], &[emit_attn_params(false), FLASH_COOP8_BODY])
}

pub(in crate::gpu) fn flash_f16_source(prelude: &str) -> String {
  assemble(&[prelude], &[emit_attn_params(false), FLASH_F16_BODY])
}

pub(in crate::gpu) fn flash_sg_source() -> String {
  let pv_fk = emit_pv_acc("pv_acc_fk", "fk", true, Some(32));
  assemble(
    &[],
    &[
      emit_attn_params(false),
      HALF_PACK4,
      LANE_REDUCE8,
      FLASH_SG_TILE,
      FLASH_SG_BODY,
      STORE_FP,
      PV_OUT_STRUCT,
      &pv_fk,
    ],
  )
}

#[cfg(test)]
pub(in crate::gpu) fn rel_attn_stream_sg_source() -> String {
  assemble(&[], &[emit_ops_params(true), REL_ATTN_STREAM_SG_BODY])
}

pub(in crate::gpu) fn relative_f16_source() -> String {
  let pv_rr2 = emit_pv_acc("pv_acc_rr2", "rr2", true, Some(32));
  assemble(
    &[],
    &[
      emit_attn_params(true),
      HALF_PACK4,
      LANE_REDUCE8,
      RELATIVE_F16_BODY,
      STORE_FP,
      PV_OUT_STRUCT,
      &pv_rr2,
    ],
  )
}

pub(in crate::gpu) fn relative_16k_source() -> String {
  assemble(&["enable f16;"], &[emit_attn_params(false), RELATIVE_16K_BODY])
}

pub(in crate::gpu) fn spatial_source() -> String {
  assemble(&[], &[SPATIAL_BODY, ACTIVATIONS])
}

pub(in crate::gpu) fn ops_source(reduction: Reduction) -> String {
  let r256 = emit_reduce("reduce", 256, "red", ReduceOp::Dynamic, reduction);
  assemble(
    &[],
    &[emit_ops_params(true), OPS_COMMON, OPS_NORM_CONV, OPS_BODY, ACTIVATIONS, ARGMAX, ROPE, &r256],
  )
}

#[cfg(test)]
pub(in crate::gpu) fn ops_test_source(reduction: Reduction) -> String {
  let r256 = emit_reduce("reduce", 256, "red", ReduceOp::Dynamic, reduction);
  assemble(&[], &[emit_ops_params(true), OPS_COMMON, OPS_TEST_BODY, ACTIVATIONS, ARGMAX, &r256])
}

pub(in crate::gpu) fn ops_fast_source() -> String {
  assemble(&[], &[emit_ops_params(false), OPS_NORM_CONV, OPS_FAST_BODY, ACTIVATIONS, ROPE])
}
