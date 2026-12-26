// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// RMS norm of head wg.x of row wg.y in place, with optional NeoX rotary embedding.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let hd = p.hd;
  let half = hd / 2u;
  let at = wg.y * p.stride + p.first + wg.x * hd;
  // mode == 3: no learned norm, only the rotation (a model without q/k head norms). The reduction
  // still runs (a barrier is never under a branch), but its result and the weights are ignored.
  let skip = p.mode == 3u;
  let e = select(p.w_off, p.w_off + hd, wg.x >= p.split);
  var s = 0.0;
  for (var i = lid; i < hd; i += 64u) {
    let v = hn_x[at + i];
    s += v * v;
  }
  let r = select(1.0, 1.0 / sqrt(sum64(s, lid) / f32(hd) + p.eps), !skip);
  let t = (p.pos + wg.y) * hd;
  for (var i = lid; i < half; i += 64u) {
    let i0 = select(i, 2u * i, skip);
    let i1 = select(half + i, 2u * i + 1u, skip);
    let w0 = select(hn_w[e + i], 1.0, skip);
    let w1 = select(hn_w[e + half + i], 1.0, skip);
    if (p.mode == 1u || p.mode == 2u || skip) {
      let rot = norm_rotate_pair(
        hn_x[at + i0],
        hn_x[at + i1],
        w0,
        w1,
        hn_t[t + i],
        hn_t[t + half + i],
        r,
        p.mode == 2u,
      );
      hn_x[at + i0] = rot.x;
      hn_x[at + i1] = rot.y;
    } else {
      hn_x[at + i0] = hn_x[at + i0] * r * w0;
      hn_x[at + i1] = hn_x[at + i1] * r * w1;
    }
  }
}
