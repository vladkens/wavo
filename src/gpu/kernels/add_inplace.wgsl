// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Elementwise residual add over [t][ch] rows: add_dst[idx] += add_src[idx].
// Grid: (ceil(ch / 256), t, 1).

@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let c = id.x;
  let t = id.y;
  if (c >= p.ch || t >= p.t) {
    return;
  }
  let idx = t * p.ch + c;
  add_dst[idx] += add_src[idx];
}
