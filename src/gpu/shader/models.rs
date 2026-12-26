// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Model-specific WGSL shader assembly (`tiger`, `qwen35`, and `qwen3_batch`).

use super::combine::{
  CombineSpec, emit_combine, emit_combine_decls, emit_kv_dot_k, emit_kv_dot_k_pair, emit_kv_v_acc,
  emit_kv_v_acc_pair, emit_lane_phys,
};
use super::emit::{
  PortableGroupSum, ReduceOp, emit_group_sum, emit_max32, emit_reduce, emit_reduce256_pair,
};
use super::{ACTIVATIONS, ARGMAX, HALF, PARAMS, ROPE, Reduction, assemble};

const QWEN35_BODY: &str = include_str!("../qwen35.wgsl");
const QWEN3_BATCH_BODY: &str = include_str!("../qwen3_batch.wgsl");

pub(in crate::gpu) fn qwen35_source(reduction: Reduction) -> String {
  let gs = emit_group_sum(PortableGroupSum::WholeGroup, reduction);
  let t64 = emit_reduce("total", 64, "red", ReduceOp::Sum, reduction);
  let r256 = emit_reduce("reduce256", 256, "att_red", ReduceOp::Dynamic, reduction);
  let lp = emit_lane_phys(32);
  let dot_k = emit_kv_dot_k("kv_dot_k", "att_q", "at_kv", true);
  let v_acc = emit_kv_v_acc("kv_v_acc", "att_s", "at_kv");
  let cb = emit_combine(&CombineSpec {
    entry: "combine_gated",
    wg: 256,
    reduce_fn: "reduce256",
    hd_expr: "p.b",
    parts_expr: "((p.a & 0x7fffffffu) + KEYS - 1u) / KEYS",
    out_base_expr: "((p.f + wg.y) * num_workgroups.x + wg.x) * hd",
    gate_base_expr: Some("(p.f + wg.y) * p.g + wg.x * 2u * hd + hd"),
    active_mask_expr: None,
    has_p1_and_gt256: false,
    check_wc_pos: true,
  });
  let cb_b = emit_combine(&CombineSpec {
    entry: "combine_gated_b",
    wg: 256,
    reduce_fn: "reduce256",
    hd_expr: "p.b",
    parts_expr: "((p.a & 0x7fffffffu) + KEYS - 1u) / KEYS",
    out_base_expr: "(wg.y * num_workgroups.x + wg.x) * hd",
    gate_base_expr: Some("wg.y * p.f + wg.x * 2u * hd + hd"),
    active_mask_expr: Some("p.g"),
    has_p1_and_gt256: false,
    check_wc_pos: true,
  });
  assemble(
    &[],
    &[
      PARAMS,
      QWEN35_BODY,
      HALF,
      ACTIVATIONS,
      ARGMAX,
      ROPE,
      &lp,
      &gs,
      &t64,
      &r256,
      &dot_k,
      &v_acc,
      emit_combine_decls(true),
      &cb,
      &cb_b,
    ],
  )
}

pub(in crate::gpu) fn qwen3_batch_source(reduction: Reduction) -> String {
  let s64 = emit_reduce("sum64", 64, "red", ReduceOp::Sum, reduction);
  let m32 = emit_max32(reduction);
  let r256 = emit_reduce("reduce256", 256, "red", ReduceOp::Dynamic, reduction);
  let r256p = emit_reduce256_pair(reduction);
  let r128 = emit_reduce("reduce128", 128, "red", ReduceOp::Dynamic, reduction);
  let lp = emit_lane_phys(16);
  let dot_k = emit_kv_dot_k("kv_dot_k", "q0", "at_kv", true);
  let dot_k_pair = emit_kv_dot_k_pair("kv_dot_k_pair", "q0", "q1", "at_kv", true);
  let v_acc = emit_kv_v_acc("kv_v_acc", "s0", "at_kv");
  let v_acc_pair = emit_kv_v_acc_pair("kv_v_acc_pair", "s0", "s1", "at_kv");
  let cb = emit_combine(&CombineSpec {
    entry: "combine_b",
    wg: 128,
    reduce_fn: "reduce128",
    hd_expr: "p.b",
    parts_expr: "(p.a + max(p.h >> 16u, 1u) * KEYS - 1u) / (max(p.h >> 16u, 1u) * KEYS)",
    out_base_expr: "head * hd",
    gate_base_expr: None,
    active_mask_expr: None,
    has_p1_and_gt256: false,
    check_wc_pos: true,
  });
  assemble(
    &[],
    &[
      PARAMS,
      QWEN3_BATCH_BODY,
      HALF,
      ROPE,
      &lp,
      &s64,
      &m32,
      &r256,
      &r256p,
      &r128,
      &dot_k,
      &dot_k_pair,
      &v_acc,
      &v_acc_pair,
      emit_combine_decls(false),
      &cb,
    ],
  )
}
