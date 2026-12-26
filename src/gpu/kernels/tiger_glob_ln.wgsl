// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Per-sequence GlobLN (GroupNorm(1, C, eps)) in place over x [other, len, c], optional PReLU.

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let o = wg.y * 65535u + wg.x;
  let valid = o < p.other_len;
  let len = p.len;
  let c = p.c;
  let base = o * len * c;
  let inv_l = 1.0 / f32(max(len, 1u));

  var mv: vec2<f32>;
  if (c == 256u) {
    var m_ch = 0.0;
    var v_ch = 0.0;
    if (valid) {
      let anchor = gln_x[base + lid];
      var s1 = 0.0;
      var s2 = 0.0;
      for (var t = 1u; t < len; t++) {
        let d = gln_x[base + t * c + lid] - anchor;
        s1 += d;
        s2 += d * d;
      }
      m_ch = anchor + s1 * inv_l;
      v_ch = max(s2 - s1 * s1 * inv_l, 0.0);
    }
    mv = moments_eq(len, m_ch, v_ch, p.eps, lid);
  } else {
    var t_acc = vec3(0.0);
    if (valid) {
      for (var ch = lid; ch < c; ch += 256u) {
        let anchor = gln_x[base + ch];
        var s1 = 0.0;
        var s2 = 0.0;
        for (var t = 1u; t < len; t++) {
          let d = gln_x[base + t * c + ch] - anchor;
          s1 += d;
          s2 += d * d;
        }
        t_acc = chan_push_shifted(t_acc, vec3(anchor, s1, s2), len, inv_l);
      }
    }
    mv = moments(t_acc.x, t_acc.y, t_acc.z, p.eps, lid);
  }
  let mean = mv.x;
  let rstd = mv.y;
  let do_prelu = p.do_prelu != 0u;
  let alpha = p.prelu_alpha;

  if (valid) {
    for (var ch = lid; ch < c; ch += 256u) {
      let nw = gln_w[ch];
      let nb = gln_b[ch];
      for (var t = 0u; t < len; t++) {
        let idx = base + t * c + ch;
        var y = (gln_x[idx] - mean) * rstd * nw + nb;
        if (do_prelu) {
          y = prelu_val(y, alpha);
        }
        gln_x[idx] = y;
      }
    }
  }
}
