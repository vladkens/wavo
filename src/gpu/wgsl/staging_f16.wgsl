// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// F16-packed W workgroup staging for gemm.wgsl.

var<workgroup> wt16: array<vec2<u32>, WT>;

fn store_wt(i: u32, v: vec4<f32>) {
  wt16[i] = vec2(pack2x16float(vec2(v.x, v.y)), pack2x16float(vec2(v.z, v.w)));
}

fn load_wt(i: u32) -> vec4<f32> {
  let p = wt16[i];
  return vec4(unpack2x16float(p.x), unpack2x16float(p.y));
}
