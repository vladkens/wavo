// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Portable multi-head attention scores: scale * q.k into s [heads][t][t]. For relative positions,
// adds (q + v)_i.P[j - i + t + 15] before the scale, P being the projected positions [2t + 15][ch].

// [16][w + 1] tiles of query rows and key rows, w <= 64 dims of a block: 8 KiB together, within
// the 16 KiB some GPUs offer.
var<workgroup> qs: array<f32, 1040>;
var<workgroup> ks: array<f32, 1040>;

// One workgroup per 16x16 scores of one head.
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let hd = p.head_dim;
  let h = wg.z;
  let i0 = wg.y * 16u;
  let j0 = wg.x * 16u;
  var acc = 0.0;
  for (var c0 = 0u; c0 < hd; c0 += 64u) {
    let w = min(hd - c0, 64u);
    // The same trip count for all threads: FXC (DX12) rejects a barrier after a loop whose length
    // varies.
    for (var e0 = 0u; e0 < 16u * w; e0 += 256u) {
      let e = e0 + l.y * 16u + l.x;
      if (e < 16u * w) {
        let r = e / w;
        let c = c0 + e % w;
        var q = 0.0;
        var k = 0.0;
        if (i0 + r < p.t) {
          q = sc_qk[(i0 + r) * p.stride + h * hd + c];
        }
        if (j0 + r < p.t) {
          k = sc_qk[(j0 + r) * p.stride + p.ch + h * hd + c];
        }
        qs[r * (w + 1u) + c - c0] = q;
        ks[r * (w + 1u) + c - c0] = k;
      }
    }
    workgroupBarrier();
    for (var c = 0u; c < w; c++) {
      acc += qs[l.y * (w + 1u) + c] * ks[l.x * (w + 1u) + c];
    }
    workgroupBarrier();
  }
  let i = i0 + l.y;
  let j = j0 + l.x;
  if (i < p.t && j < p.t) {
    if (p.relative != 0u) {
      let qv = i * p.stride + 3u * p.ch + h * hd;
      let pr = (j + p.t + 15u - i) * p.ch + h * hd;
      var pos = 0.0;
      for (var c = 0u; c < hd; c++) {
        pos += sc_qk[qv + c] * sc_pos[pr + c];
      }
      acc += pos;
    }
    sc_s[(h * p.t + i) * p.t + j] = acc * p.scale;
  }
}
