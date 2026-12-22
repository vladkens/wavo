// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Full F32 W workgroup staging for gemm.wgsl (preserves exponents past binary16 range).

var<workgroup> wt: array<vec4<f32>, WT>;

fn store_wt(i: u32, v: vec4<f32>) {
  wt[i] = v;
}

fn load_wt(i: u32) -> vec4<f32> {
  return wt[i];
}
