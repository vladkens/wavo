// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Stage 1 of batched per-lane argmax: emits `(value_bits, index)` pairs per chunk.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let part = wg.x;
  let lane = wg.y;
  let parts = p.parts;
  if (((p.active_mask >> lane) & 1u) == 0u) {
    if (lid == 0u) {
      let o = (lane * parts + part) * 2u;
      ambp_out[o] = bitcast<u32>(-3.0e38);
      ambp_out[o + 1u] = 0xffffffffu;
    }
    return;
  }
  let n = p.n;
  let base = lane * p.stride;
  var best_v = -3.0e38;
  var best_i = 0xffffffffu;
  var i = part * 256u + lid;
  let step = parts * 256u;
  for (; i + 3u * step < n; i += 4u * step) {
    let i0 = i;
    let v0 = ambp_x[base + i0];
    let i1 = i + step;
    let v1 = ambp_x[base + i1];
    let i2 = i + 2u * step;
    let v2 = ambp_x[base + i2];
    let i3 = i + 3u * step;
    let v3 = ambp_x[base + i3];
    if (v0 > best_v || (v0 == best_v && i0 < best_i)) { best_v = v0; best_i = i0; }
    if (v1 > best_v || (v1 == best_v && i1 < best_i)) { best_v = v1; best_i = i1; }
    if (v2 > best_v || (v2 == best_v && i2 < best_i)) { best_v = v2; best_i = i2; }
    if (v3 > best_v || (v3 == best_v && i3 < best_i)) { best_v = v3; best_i = i3; }
  }
  for (; i < n; i += step) {
    let v = ambp_x[base + i];
    if (v > best_v || (v == best_v && i < best_i)) {
      best_v = v;
      best_i = i;
    }
  }
  argmax_reduce256(best_v, best_i, lid);
  if (lid == 0u) {
    let o = (lane * parts + part) * 2u;
    ambp_out[o] = bitcast<u32>(am_v[0]);
    ambp_out[o + 1u] = am_i[0];
  }
}
