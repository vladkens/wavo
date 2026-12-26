// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Subgroup LayerNorm, four rows per workgroup (one 32-lane subgroup per row). The rotary output
// recomputes the normalized partner element instead of exchanging it. A dispatch with t == 0 is a
// probe: it writes the subgroup size and count to the first two floats of the output.

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lane: u32,
  @builtin(subgroup_id) sg: u32,
  @builtin(subgroup_invocation_id) sl: u32,
  @builtin(subgroup_size) width: u32,
  @builtin(num_subgroups) count: u32,
) {
  if (p.t == 0u) {
    if (lane == 0u) {
      norm_y[0] = f32(width);
      norm_y[1] = f32(count);
    }
    return;
  }
  // Rows past the end compute on the last row and skip the stores.
  let r = wg.x * 4u + sg;
  let t = min(r, p.t - 1u);
  var s = 0.0;
  for (var i = sl; i < p.ch; i += 32u) {
    s += norm_x[t * p.ch + i];
  }
  let mean = subgroupAdd(s) / f32(p.ch);
  var q = 0.0;
  for (var i = sl; i < p.ch; i += 32u) {
    let d = norm_x[t * p.ch + i] - mean;
    q += d * d;
  }
  let st = vec2(mean, inverseSqrt(subgroupAdd(q) / f32(p.ch) + p.scale));
  if (r >= p.t) {
    return;
  }
  for (var i = sl; i < p.ch; i += 32u) {
    norm_y[t * p.ch + i] = normalized(t, i, st);
  }
  if (p.head_dim == 0u) {
    return;
  }
  let half = p.head_dim / 2u;
  for (var i = sl; i < p.ch; i += 32u) {
    let d = i % p.head_dim;
    let f = d % half;
    let cs = rope[t * p.head_dim + f];
    let sn = rope[t * p.head_dim + half + f];
    var vr: f32;
    if (d < half) {
      vr = rope_rot(normalized(t, i, st), normalized(t, i + half, st), cs, sn).x;
    } else {
      vr = rope_rot(normalized(t, i - half, st), normalized(t, i, st), cs, sn).y;
    }
    norm_yr[t * p.ch + i] = vr;
  }
}
