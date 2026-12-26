// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Remaining unmigrated encoder ops, test ops, and streaming relative-attention shader assembly.

use super::emit::emit_ops_params;
use super::{ACTIVATIONS, CONV_GLU_HELPER, NORM_HELPER, OPS_NORM_CONV, ROPE, assemble};
#[cfg(test)]
use super::{ARGMAX, ARGMAX_SCAN, OPS_COMMON, REDUCE256, REDUCE256_SG, ROW1024, Reduction};

#[cfg(test)]
const REL_ATTN_STREAM_SG_BODY: &str = include_str!("../rel_attn_stream_sg.wgsl");
#[cfg(test)]
const OPS_TEST_BODY: &str = include_str!("../ops_test.wgsl");
const OPS_FAST_BODY: &str = include_str!("../ops_fast.wgsl");

#[cfg(test)]
pub(in crate::gpu) fn rel_attn_stream_sg_source() -> String {
  assemble(&[], &[emit_ops_params(true), REL_ATTN_STREAM_SG_BODY])
}

#[cfg(test)]
pub(in crate::gpu) fn ops_test_source(reduction: Reduction) -> String {
  let r256 = match reduction {
    Reduction::Portable => REDUCE256,
    Reduction::Subgroup => REDUCE256_SG,
  };
  assemble(
    &[],
    &[
      emit_ops_params(true),
      OPS_COMMON,
      ROW1024,
      OPS_TEST_BODY,
      ACTIVATIONS,
      ARGMAX,
      ARGMAX_SCAN,
      r256,
    ],
  )
}

pub(in crate::gpu) fn ops_fast_source() -> String {
  assemble(
    &[],
    &[
      emit_ops_params(false),
      OPS_NORM_CONV,
      NORM_HELPER,
      CONV_GLU_HELPER,
      OPS_FAST_BODY,
      ACTIVATIONS,
      ROPE,
    ],
  )
}
