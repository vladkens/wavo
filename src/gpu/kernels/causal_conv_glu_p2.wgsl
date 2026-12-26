// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Pass 2 of streaming causal Conformer conv module (portable, FXC-safe): in-place LayerNorm
// (eps in p.scale) + SiLU over [T_q][ch] (arbitrary ch, no 1024 cap).

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let base = wg.x * p.ch;
  var s = 0.0;
  for (var i = lid; i < p.ch; i += 256u) {
    s += ccg_y_p2[base + i];
  }
  let mean = reduce(s, lid, false) / f32(p.ch);
  var q = 0.0;
  for (var i = lid; i < p.ch; i += 256u) {
    let d = ccg_y_p2[base + i] - mean;
    q += d * d;
  }
  let rstd = inverseSqrt(reduce(q, lid, false) / f32(p.ch) + p.scale);
  for (var i = lid; i < p.ch; i += 256u) {
    ccg_y_p2[base + i] = silu((ccg_y_p2[base + i] - mean) * rstd * ccg_g_p2[i] + ccg_beta_p2[i]);
  }
}
