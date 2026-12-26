// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared Cohere head-norm + NeoX rotary pair helper.

fn norm_rotate_pair(
  x0: f32,
  x1: f32,
  w0: f32,
  w1: f32,
  cs: f32,
  sn: f32,
  r: f32,
  rope_first: bool,
) -> vec2<f32> {
  if (rope_first) {
    let rot = rope_rot(x0 * r, x1 * r, cs, sn);
    return vec2(rot.x * w0, rot.y * w1);
  }
  return rope_rot(x0 * r * w0, x1 * r * w1, cs, sn);
}
