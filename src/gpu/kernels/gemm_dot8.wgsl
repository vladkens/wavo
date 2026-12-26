// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// a[8j..8j + 8]·W[row][8j..8j + 8]. Q8_0 scales the int8 sum once per 8 weights, as ggml's
// `mul_mv` does; Q4 and Q5 dequantize each code. W is not rounded.

fn dot8(row: u32, j: u32, a0: vec4<f32>, a1: vec4<f32>) -> f32 {
  let x = row * p.k + 8u * j;
  switch WTYPE {
    case 0u: {
      let w0 = vec4(w[x], w[x + 1u], w[x + 2u], w[x + 3u]);
      let w1 = vec4(w[x + 4u], w[x + 5u], w[x + 6u], w[x + 7u]);
      return dot(bitcast<vec4<f32>>(w0), a0) + dot(bitcast<vec4<f32>>(w1), a1);
    }
    case 1u: {
      let h = x / 2u;
      let w0 = vec4(unpack2x16float(w[h]), unpack2x16float(w[h + 1u]));
      return dot(w0, a0) + dot(vec4(unpack2x16float(w[h + 2u]), unpack2x16float(w[h + 3u])), a1);
    }
    case 2u: {
      let q = x / 4u;
      let d = dot(vec4<f32>(unpack4xI8(w[q])), a0) + dot(vec4<f32>(unpack4xI8(w[q + 1u])), a1);
      return d * scale(x / 32u);
    }
    case 7u: {
      // x is a multiple of 8: one interleaved word holds all eight nibbles.
      let c = q4k_u8x8(w[x >> 3u]);
      let s = q4k_q5k_dm(x);
      let sa = a0 + a1;
      return dot_k8(c, a0, a1) * s.x - (sa.x + sa.y + sa.z + sa.w) * s.y;
    }
    case 8u: {
      // x is a multiple of 8: one interleaved low word and 16 high bits hold the eight codes.
      let block = x >> 8u;
      let local = x & 255u;
      let base_w = block * 48u;
      let qh = w[base_w + 32u + (local >> 4u)] >> ((local & 8u) >> 1u);
      let c = q6k_u8x8(w[base_w + (local >> 3u)], qh);
      let sa = a0 + a1;
      return (dot_k8(c, a0, a1) - 32.0 * (sa.x + sa.y + sa.z + sa.w)) * q6k_scale(x);
    }
    case 9u: {
      // x is a multiple of 8: one interleaved low word and 8 high bits hold the eight codes.
      let block = x >> 8u;
      let local = x & 255u;
      let base_w = block * 40u;
      let qh = w[base_w + 32u + (local >> 5u)] >> ((local >> 2u) & 6u);
      let c = q5k_u8x8(w[base_w + (local >> 3u)], qh);
      let s = q4k_q5k_dm(x);
      let sa = a0 + a1;
      return dot_k8(c, a0, a1) * s.x - (sa.x + sa.y + sa.z + sa.w) * s.y;
    }
    default: {
      return dot(packed_at(row, 8u * j, p.src_k), a0) + dot(packed_at(row, 8u * j + 4u, p.src_k), a1);
    }
  }
}
