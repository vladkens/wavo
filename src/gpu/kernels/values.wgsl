// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Portable multi-head attention values: o [t][ch] = s.v in blocks of up to 128 head dims.

// [16 queries][16 keys] probabilities (padded) and [16 keys][w] values of a block of w <= 128
// dims.
var<workgroup> ps: array<f32, 272>;
var<workgroup> vs: array<f32, 2048>;

// One workgroup per 16 queries (wg.x) of one head (wg.y); thread (x, y) owns query y and
// columns x + 16u of each block.
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let hd = p.head_dim;
  let h = wg.y;
  let i = wg.x * 16u + l.y;
  for (var c0 = 0u; c0 < hd; c0 += 128u) {
    let w = min(hd - c0, 128u);
    var acc: array<f32, 8>;
    for (var j0 = 0u; j0 < p.t; j0 += 16u) {
      var pv = 0.0;
      if (i < p.t && j0 + l.x < p.t) {
        pv = va_s[(h * p.t + i) * p.t + j0 + l.x];
      }
      ps[l.y * 17u + l.x] = pv;
      // The same trip count for all threads: FXC (DX12) rejects the barrier below after a loop
      // whose length varies.
      for (var e0 = 0u; e0 < 16u * w; e0 += 256u) {
        let e = e0 + l.y * 16u + l.x;
        if (e < 16u * w) {
          var x = 0.0;
          if (j0 + e / w < p.t) {
            x = va_v[(j0 + e / w) * p.v_stride + p.v_offset + h * hd + c0 + e % w];
          }
          vs[e] = x;
        }
      }
      workgroupBarrier();
      for (var jj = 0u; jj < 16u; jj++) {
        let pj = ps[l.y * 17u + jj];
        for (var u = 0u; u < 8u; u++) {
          let c = l.x + 16u * u;
          if (c < w) {
            acc[u] += pj * vs[jj * w + c];
          }
        }
      }
      workgroupBarrier();
    }
    if (i < p.t) {
      for (var u = 0u; u < 8u; u++) {
        let c = l.x + 16u * u;
        if (c < w) {
          va_o[i * p.ch + h * hd + c0 + c] = acc[u];
        }
      }
    }
  }
}
