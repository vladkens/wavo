// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Adaptive average pool 1D summing 5 packed F16x2 pyramid levels into F32 global_f.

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
  var acc = vec2(0.0);

  let r0 = avg_pool_bounds(pos, p.len0, dst_len);
  let inv0 = 1.0 / f32(max(r0.y - r0.x, 1u));
  for (var i = r0.x; i < r0.y; i++) { acc += unpack2x16float(aph_s0[(o * p.len0 + i) * cp + hp]) * inv0; }

  let r1 = avg_pool_bounds(pos, p.len1, dst_len);
  let inv1 = 1.0 / f32(max(r1.y - r1.x, 1u));
  for (var i = r1.x; i < r1.y; i++) { acc += unpack2x16float(aph_s1[(o * p.len1 + i) * cp + hp]) * inv1; }

  let r2 = avg_pool_bounds(pos, p.len2, dst_len);
  let inv2 = 1.0 / f32(max(r2.y - r2.x, 1u));
  for (var i = r2.x; i < r2.y; i++) { acc += unpack2x16float(aph_s2[(o * p.len2 + i) * cp + hp]) * inv2; }

  let r3 = avg_pool_bounds(pos, p.len3, dst_len);
  let inv3 = 1.0 / f32(max(r3.y - r3.x, 1u));
  for (var i = r3.x; i < r3.y; i++) { acc += unpack2x16float(aph_s3[(o * p.len3 + i) * cp + hp]) * inv3; }

  let r4 = avg_pool_bounds(pos, p.len4, dst_len);
  let inv4 = 1.0 / f32(max(r4.y - r4.x, 1u));
  for (var i = r4.x; i < r4.y; i++) { acc += unpack2x16float(aph_s4[(o * p.len4 + i) * cp + hp]) * inv4; }

  aph_out[(o * dst_len + pos) * cp + hp] = acc;
}
