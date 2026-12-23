// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// F16-packed A and W workgroup staging for gemm.wgsl (12.5 KiB total at 64×128, fitting two
// workgroups per 32 KiB core). Activation overflow (`|a| >= 65520`, ±inf, or NaN) is flagged on
// IEEE-754 bits before `pack2x16float` — never inferred from ±inf/NaN, because drivers like RADV
// truncate `pack2x16float(65536.0)` to finite `65504.0` — and recomputed via `exact_dot` in F32.
// Values in (65504, 65520) round to ±65504 in `to_half` and pack cleanly.

var<workgroup> at16: array<vec2<u32>, AT>;
var<workgroup> wt16: array<vec2<u32>, WT>;
var<workgroup> a_ovf: atomic<u32>;

// Exact for normals already passed through `to_half`, whose low 13 mantissa bits are zero (so
// truncation and round-to-even agree). Subnormals (< 2^-14) rely on hardware f16 denorms; HLSL's
// `f32tof16` flushes them if the driver does not preserve denorms.
fn pack_q16(v: vec4<f32>) -> vec2<u32> {
  return vec2(pack2x16float(vec2(v.x, v.y)), pack2x16float(vec2(v.z, v.w)));
}

fn unpack_q16(p: vec2<u32>) -> vec4<f32> {
  return vec4(unpack2x16float(p.x), unpack2x16float(p.y));
}

fn store_at(i: u32, v: vec4<f32>) {
  at16[i] = pack_q16(v);
}

fn load_at(i: u32) -> vec4<f32> {
  return unpack_q16(at16[i]);
}

fn store_wt(i: u32, v: vec4<f32>) {
  wt16[i] = pack_q16(v);
}

fn load_wt(i: u32) -> vec4<f32> {
  return unpack_q16(wt16[i]);
}

fn reset_a_ovf(lid: u32) {
  if (lid == 0u) {
    atomicStore(&a_ovf, 0u);
  }
}

fn flag_a_ovf(v: vec4<f32>) -> bool {
  return any((bitcast<vec4<u32>>(v) & vec4(0x7fffffffu)) >= vec4(0x477ff000u));
}

fn resolve_a_ovf(ovf: bool) -> bool {
  if (ovf) {
    atomicStore(&a_ovf, 1u);
  }
  workgroupBarrier();
  return atomicLoad(&a_ovf) != 0u;
}
