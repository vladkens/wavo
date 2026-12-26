// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// [t][f][ch] to [t][ch·f]: y[t0 + t][c·f + j] = x[t][j][c]. One workgroup per row t.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let n = p.f * p.ch;
  for (var e = lid; e < n; e += 256u) {
    fl_y[(p.t0 + wg.x) * n + e] = fl_x[wg.x * n + (e % p.f) * p.ch + e / p.f];
  }
}
