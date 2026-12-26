// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Rotary embedding in place over rows x [t][ch]: in the first p.heads heads, for 2i < p.rot,
// the pair (2i, 2i + 1) (GPT-J, `GGML_ROPE_TYPE_NORMAL`), or with p.neox = 1 the pair
// (i, i + p.rot / 2) (GPT-NeoX), rotates by row r's position p.pos + r, from a table of
// p.rot / 2 cosines, then sines, per position.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let half = p.rot / 2u;
  let e = wg.x * 256u + lid;
  if (e >= p.heads * half) {
    return;
  }
  let i = e % half;
  let neox = p.neox == 1u;
  let o = wg.y * p.ch + e / half * p.head_dim + select(2u * i, i, neox);
  let o2 = o + select(1u, half, neox);
  let row = (p.pos + wg.y) * p.rot;
  let r = rope_rot(rp_x[o], rp_x[o2], rp_table[row + i], rp_table[row + half + i]);
  rp_x[o] = r.x;
  rp_x[o2] = r.y;
}
