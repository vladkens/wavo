// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Row r of c from float n on = W[ids[m + r]] + a[offset..] + bias for k values: a row of an
// embedding table in its GGUF type, plus a position's row. Grid: (k / 256, rows).

@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= p.k) {
    return;
  }
  let src = src_stride();
  let x = ids[p.m + id.y] * src + i;
  var v: f32;
  if (p.src_k != 0u && i >= p.src_k) {
    v = 0.0;
  } else {
    switch WTYPE {
      case 0u: { v = bitcast<f32>(w[x]); }
      case 1u: { v = unpack2x16float(w[x / 2u])[x % 2u]; }
      case 2u: { v = f32(unpack4xI8(w[x / 4u])[x % 4u]) * scale(x / 32u); }
      default: { v = lane(packed_at(0u, x & ~3u, 0u), x); }
    }
  }
  c[p.n + id.y * p.k + i] = v + a[p.offset + i] + bias[i];
}
