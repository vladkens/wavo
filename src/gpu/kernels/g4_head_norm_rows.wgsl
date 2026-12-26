// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Gemma 4 per-head RMS norm followed by NeoX RoPE at per-row position pos[wg.y].

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let hd = p.hd;
  let half = hd / 2u;
  let at = wg.y * p.stride + p.first + wg.x * hd;
  var s = 0.0;
  for (var i = lid; i < hd; i += 64u) {
    let v = g4_x[at + i];
    s += v * v;
  }
  let r = 1.0 / sqrt(sum64(s, lid) / f32(hd) + p.eps);
  let t = g4_pos[wg.y] * hd;
  for (var i = lid; i < half; i += 64u) {
    let rot = rope_rot(
      g4_x[at + i] * r * g4_w[p.w_off + i],
      g4_x[at + half + i] * r * g4_w[p.w_off + half + i],
      g4_table[t + i],
      g4_table[t + half + i],
    );
    g4_x[at + i] = rot.x;
    g4_x[at + half + i] = rot.y;
  }
}
