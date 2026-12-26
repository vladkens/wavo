// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// GroupNorm with one group, in place over x [t][ch] as one workgroup: the mean and variance of all
// t·ch values, then (x − mean)/√(var + eps) · w[c] + b[c], eps in p.eps.

@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_index) lid: u32) {
  let n = p.t * p.ch;
  var s = 0.0;
  for (var i = lid; i < n; i += 256u) {
    s += gn_x[i];
  }
  let mean = reduce(s, lid, false) / f32(n);
  var q = 0.0;
  for (var i = lid; i < n; i += 256u) {
    let d = gn_x[i] - mean;
    q += d * d;
  }
  let rstd = 1.0 / sqrt(reduce(q, lid, false) / f32(n) + p.eps);
  for (var i = lid; i < n; i += 256u) {
    gn_x[i] = (gn_x[i] - mean) * rstd * gn_w[i % p.ch] + gn_b[i % p.ch];
  }
}
