// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Full F32 A and W workgroup staging for gemm.wgsl (preserves exponents past binary16 range).

var<workgroup> at: array<vec4<f32>, 576>;
var<workgroup> wt: array<vec4<f32>, WT>;

fn store_at(i: u32, v: vec4<f32>) {
  at[i] = v;
}

fn load_at(i: u32) -> vec4<f32> {
  return at[i];
}

fn store_wt(i: u32, v: vec4<f32>) {
  wt[i] = v;
}

fn load_wt(i: u32) -> vec4<f32> {
  return wt[i];
}

fn reset_a_ovf(_lid: u32) {}

fn flag_a_ovf(_v: vec4<f32>) -> bool {
  return false;
}

fn resolve_a_ovf(_ovf: bool) -> bool {
  return false;
}
