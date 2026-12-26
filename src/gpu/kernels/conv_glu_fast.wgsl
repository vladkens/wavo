// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Subgroup Conformer conv module middle (see conv_glu.wgsl), four frames per workgroup (one
// 32-lane subgroup per row). A dispatch with t == 0 is a probe: it writes the subgroup size and
// count to the first two floats of the output.

// Each lane keeps its own channels of its subgroup's row.
var<workgroup> rows: array<f32, 4096>;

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
      conv_y[0] = f32(width);
      conv_y[1] = f32(count);
    }
    return;
  }
  let r = wg.x * 4u + sg;
  let t = min(r, p.t - 1u);
  let row = sg * 1024u;
  let pad = p.kernel / 2u;
  var s = 0.0;
  for (var i = sl; i < p.ch; i += 32u) {
    let acc = conv_glu_acc(t, i, pad);
    // Without a LayerNorm the row needs no statistics, so it may be past 1024 channels.
    if (p.layer_norm == 0u) {
      if (r < p.t) {
        conv_y[t * p.ch + i] = silu(acc * conv_g[i] + conv_beta[i]);
      }
    } else {
      rows[row + i] = acc;
      s += acc;
    }
  }
  if (p.layer_norm == 0u) {
    return;
  }
  let mean = subgroupAdd(s) / f32(p.ch);
  var q = 0.0;
  for (var i = sl; i < p.ch; i += 32u) {
    let d = rows[row + i] - mean;
    q += d * d;
  }
  let rstd = inverseSqrt(subgroupAdd(q) / f32(p.ch) + 1e-5);
  if (r < p.t) {
    for (var i = sl; i < p.ch; i += 32u) {
      conv_y[t * p.ch + i] = silu((rows[row + i] - mean) * rstd * conv_g[i] + conv_beta[i]);
    }
  }
}
