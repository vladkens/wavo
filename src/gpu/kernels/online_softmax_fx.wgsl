// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared probability tile and 8-lane workgroup-memory online softmax for portable flash and
// relative attention.

// Probabilities as [key][query] pairs.
var<workgroup> fp: array<vec2<f32>, 512>;
// Per thread column x, a value per query: [x][query].
var<workgroup> fx: array<f32, 256>;

fn fx_max(lx: u32, r0: u32, m: vec2<f32>, x0: vec4<f32>, x1: vec4<f32>) -> vec2<f32> {
  fx[lx * 32u + r0] = max(max(x0.x, x0.y), max(x0.z, x0.w));
  fx[lx * 32u + r0 + 1u] = max(max(x1.x, x1.y), max(x1.z, x1.w));
  workgroupBarrier();
  var top = m;
  for (var i = 0u; i < 8u; i++) {
    top = max(top, vec2(fx[i * 32u + r0], fx[i * 32u + r0 + 1u]));
  }
  return top;
}

fn fx_sum(lx: u32, r0: u32, sum: vec2<f32>) -> vec2<f32> {
  fx[lx * 32u + r0] = sum.x;
  fx[lx * 32u + r0 + 1u] = sum.y;
  workgroupBarrier();
  var total = vec2(0.0);
  for (var i = 0u; i < 8u; i++) {
    total += vec2(fx[i * 32u + r0], fx[i * 32u + r0 + 1u]);
  }
  return total;
}

struct OnlineSoftmax {
  m: vec2<f32>,
  alpha: vec2<f32>,
  e0: vec4<f32>,
  e1: vec4<f32>,
  sum: vec2<f32>,
}

fn online_softmax_fx(
  lx: u32,
  r0: u32,
  m: vec2<f32>,
  sum: vec2<f32>,
  x0: vec4<f32>,
  x1: vec4<f32>,
) -> OnlineSoftmax {
  let top = fx_max(lx, r0, m, x0, x1);
  let alpha = exp(m - top);
  let e0 = exp(x0 - top.x);
  let e1 = exp(x1 - top.y);
  let next_sum = sum * alpha + vec2(dot(e0, vec4(1.0)), dot(e1, vec4(1.0)));
  return OnlineSoftmax(top, alpha, e0, e1, next_sum);
}
