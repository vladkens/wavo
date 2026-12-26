// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared K-quant integer dot-product helpers for GEMV kernels.

fn dot_k8(c: vec2<u32>, a0: vec4<f32>, a1: vec4<f32>) -> f32 {
  return dot(vec4<f32>(unpack4xU8(c.x)), a0) + dot(vec4<f32>(unpack4xU8(c.y)), a1);
}

fn dot_k16_codes(c: vec4<u32>, a0: vec4<f32>, a1: vec4<f32>, a2: vec4<f32>, a3: vec4<f32>) -> f32 {
  return dot_k8(c.xy, a0, a1) + dot_k8(c.zw, a2, a3);
}
