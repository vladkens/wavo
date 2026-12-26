// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Per-sequence GlobLN + optional PReLU reading F32 [other, len, c] and writing packed F16x2 u32.

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let o = wg.y * 65535u + wg.x;
  let valid = o < p.other_len;
  let len = p.len;
  let c = p.c;
  let cp = c / 2u;
  let base_h = o * len * cp;
  let inv_l = 1.0 / f32(max(len, 1u));

  var mv: vec2<f32>;
  if (cp == 128u) {
    var mc = vec2(0.0);
    if (valid) {
      let anchor = gh_x[base_h + lid];
      var s1 = vec2(0.0);
      var s2 = vec2(0.0);
      for (var t = 1u; t < len; t++) {
        let d = gh_x[base_h + t * cp + lid] - anchor;
        s1 += d;
        s2 += d * d;
      }
      mc = collapse_vec2_moments(anchor, s1, s2, len, inv_l);
    }
    mv = moments_eq(len, mc.x, mc.y, p.eps, lid);
  } else {
    var t_acc = vec3(0.0);
    if (valid) {
      for (var hp = lid; hp < cp; hp += 128u) {
        let anchor = gh_x[base_h + hp];
        var s1 = vec2(0.0);
        var s2 = vec2(0.0);
        for (var t = 1u; t < len; t++) {
          let d = gh_x[base_h + t * cp + hp] - anchor;
          s1 += d;
          s2 += d * d;
        }
        let mc = collapse_vec2_moments(anchor, s1, s2, len, inv_l);
        t_acc = chan_merge(t_acc, f32(2u * len), mc.x, mc.y);
      }
    }
    mv = moments(t_acc.x, t_acc.y, t_acc.z, p.eps, lid);
  }
  if (valid) {
    let mean = mv.x;
    let rstd = mv.y;
    let do_prelu = p.do_prelu != 0u;
    let alpha = p.prelu_alpha;
    for (var hp = lid; hp < cp; hp += 128u) {
      let scale = rstd * gh_w[hp];
      let bias = gh_b[hp] - mean * scale;
      for (var t = 0u; t < len; t++) {
        let idx = base_h + t * cp + hp;
        var y = gh_x[idx] * scale + bias;
        if (do_prelu) {
          y = prelu_vec2(y, alpha);
        }
        gh_out[idx] = pack_f16x2(y);
      }
    }
  }
}
