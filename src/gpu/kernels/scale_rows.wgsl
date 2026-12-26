// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Per-frame row scaling: sr_y[t][c] = sr_x[t][c] * sr_m[t].
// Grid: (ceil(ch / 256), t, 1).

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let c = wg.x * 256u + lid;
  let t = wg.y;
  if (c >= p.ch || t >= p.t) {
    return;
  }
  let idx = t * p.ch + c;
  sr_y[idx] = sr_x[idx] * sr_m[t];
}
