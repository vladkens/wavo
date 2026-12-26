// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Generic adaptive average pool 1D add for depth != 5 (packed F16x2 source -> F32 dst).

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let hp = wg.x * WG + lid;
  let cp = p.c / 2u;
  if (hp >= cp) {
    return;
  }
  let o = wg.z;
  let pos = wg.y;
  let dst_len = p.dst_len;
  let src_len = p.src_len;
  let base = o * src_len * cp;
  let rng = avg_pool_bounds(pos, src_len, dst_len);
  let inv = 1.0 / f32(max(rng.y - rng.x, 1u));
  var acc = vec2(0.0);
  for (var i = rng.x; i < rng.y; i++) {
    acc += unpack2x16float(apa_src[base + i * cp + hp]) * inv;
  }
  let dst_idx = (o * dst_len + pos) * cp + hp;
  if (p.overwrite != 0u) {
    apa_out[dst_idx] = acc;
  } else {
    apa_out[dst_idx] += acc;
  }
}
