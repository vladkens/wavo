// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! GPU-free shader validation, backend translation, and noop tier-plan checks.
//!
//! Lives outside `gpu::` so `--skip gpu` never skips these checks.

use crate::gpu::shader_checks;

#[test]
fn assembled_shaders_validate_and_translate_all_backends() {
  shader_checks::assembled_shaders_validate_and_translate_all_backends();
}

#[test]
fn noop_tier_plans_construct_cleanly() {
  shader_checks::noop_tier_plans_construct_cleanly();
}

#[test]
fn gemm_and_gemm_fast_bodies_share_no_duplicate_helpers() {
  shader_checks::gemm_and_gemm_fast_bodies_share_no_duplicate_helpers();
}

#[test]
fn metal_sources_share_helpers_without_duplicates() {
  shader_checks::metal_sources_share_helpers_without_duplicates();
}

#[test]
fn reductions_barrier_before_reusing_workgroup_memory() {
  shader_checks::reductions_barrier_before_reusing_workgroup_memory();
}

#[test]
fn portable_sources_contain_no_subgroup_ops_or_tanh() {
  shader_checks::portable_sources_contain_no_subgroup_ops_or_tanh();
}

#[test]
fn pass3_shared_helpers_and_tiger_templates_are_wired() {
  shader_checks::pass3_shared_helpers_and_tiger_templates_are_wired();
}

#[test]
fn kernel_frag_dedup_packed_and_interface() {
  shader_checks::kernel_frag_dedup_packed_and_interface();
}

#[test]
fn kernel_op_tiers_and_slots_on_noop() {
  shader_checks::kernel_op_tiers_and_slots_on_noop();
}

#[test]
fn naga_reflection_matches_interfaces() {
  shader_checks::naga_reflection_matches_interfaces();
}

#[test]
fn spirv_stats_within_bounds() {
  shader_checks::spirv_stats_within_bounds();
}

#[test]
#[ignore]
fn dump_kernel_stats() {
  shader_checks::dump_kernel_stats();
}
