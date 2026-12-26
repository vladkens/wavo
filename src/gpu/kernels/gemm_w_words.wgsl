// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared 4-weight loader and f16-rounding helper for gemm_tile.wgsl and gemm_cpu.wgsl.

// The words of W[n][k..k + 4]; for Q8_0 one, the word of its block's scale and the block's
// parity. Q4 and Q5 return the four dequantized weights as bits. Zeros from row p.n on.
fn w_words(n: u32, k: u32) -> vec4<u32> {
  if (n >= p.n) {
    return vec4(0u);
  }
  let x = n * p.k + k;
  switch WTYPE {
    case 0u: { return vec4(w[x], w[x + 1u], w[x + 2u], w[x + 3u]); }
    case 1u: { return vec4(w[x / 2u], w[x / 2u + 1u], 0u, 0u); }
    case 2u: { return vec4(w[x / 4u], scales[x / 64u], (x / 32u) & 1u, 0u); }
    default: { return bitcast<vec4<u32>>(packed_at(n, k, p.src_k)); }
  }
}

// The 4 weights of `w_words`, rounded. A packed type arrives already dequantized as f32 bits.
fn w_floats(v: vec4<u32>) -> vec4<f32> {
  var x = bitcast<vec4<f32>>(v);
  if WTYPE == 1u {
    x = vec4(unpack2x16float(v.x), unpack2x16float(v.y));
  } else if WTYPE == 2u {
    let s = unpack2x16float(v.y);
    x = vec4<f32>(unpack4xI8(v.x)) * select(s.x, s.y, v.z == 1u);
  }
  return half4(x);
}
