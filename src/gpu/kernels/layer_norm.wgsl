// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// LayerNorm (eps in p.scale) of row t, one workgroup per row. With head_dim > 0 it also writes the
// normalized row with rotary embedding: NEOX split-half rotation inside each head, using a
// [t][cos | sin] table of head_dim / 2 frequencies each.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let t = wg.x;
  let base = t * p.ch;
  var s = 0.0;
  for (var i = lid; i < p.ch; i += 256u) {
    s += norm_x[base + i];
  }
  let mean = reduce(s, lid, false) / f32(p.ch);
  var q = 0.0;
  for (var i = lid; i < p.ch; i += 256u) {
    let d = norm_x[base + i] - mean;
    q += d * d;
  }
  let st = vec2(mean, inverseSqrt(reduce(q, lid, false) / f32(p.ch) + p.scale));
  for (var i = lid; i < p.ch; i += 256u) {
    let v = normalized(t, i, st);
    norm_y[base + i] = v;
    if (p.head_dim != 0u) {
      row[i] = v;
    }
  }
  // Before the return: FXC (DX12) rejects a barrier after a return under a loop it deems varying.
  workgroupBarrier();
  if (p.head_dim == 0u) {
    return;
  }
  let half = p.head_dim / 2u;
  for (var i = lid; i < p.ch; i += 256u) {
    let d = i % p.head_dim;
    let f = d % half;
    let cs = rope[t * p.head_dim + f];
    let sn = rope[t * p.head_dim + half + f];
    var v: f32;
    if (d < half) {
      v = rope_rot(row[i], row[i + half], cs, sn).x;
    } else {
      v = rope_rot(row[i - half], row[i], cs, sn).y;
    }
    norm_yr[base + i] = v;
  }
}
