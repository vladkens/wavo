// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Zapformer interleaved rotary embedding in place over pairs (2i, 2i + 1).

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let pairs = p.hd / 2u;
  let e = wg.x * 256u + lid;
  if (e >= p.heads * pairs) {
    return;
  }
  let r = wg.y;
  let i = e % pairs;
  let at = r * p.stride + (e / pairs) * p.hd + 2u * i;
  let rot = rope_rot(ro_x[at], ro_x[at + 1u], ro_t[r * p.hd + i], ro_t[r * p.hd + pairs + i]);
  ro_x[at] = rot.x;
  ro_x[at + 1u] = rot.y;
}
