// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Split-attention combine for `q3b_attend` and `q3b_attend_q8`.

var<workgroup> cb_w: array<f32, 256>;

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) num_workgroups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let hd = p.hd;
  let part_keys = max(q3b_ht_tpw(p.heads_tpw), 1u) * KEYS;
  let parts = (p.max_n + part_keys - 1u) / part_keys;
  let head = wg.y * num_workgroups.x + wg.x;
  let stride = hd + 2u;
  let base = head * parts * stride;
  let out_base = head * hd;
  var mc = -3.0e38;
  var lc = 0.0;
  if (lid < parts) {
    let at = base + lid * stride + hd;
    mc = cb_part[at];
    lc = cb_part[at + 1u];
  }
  if (parts <= 128u) {
    let m = reduce128(mc, lid, true);
    let w = select(0.0, exp(mc - m), lid < parts);
    cb_w[lid] = w;
    let inv = 1.0 / reduce128(w * lc, lid, false);
    for (var i = lid; i < hd; i += 128u) {
      var o = 0.0;
      for (var c = 0u; c < parts; c++) {
        let wc = cb_w[c];
        if (wc > 0.0) { o += wc * cb_part[base + c * stride + i]; }
      }
      cb_o[out_base + i] = o * inv;
    }
    return;
  }
  if (lid == 0u) {
    var m = -3.0e38;
    for (var c = 0u; c < parts; c++) { m = max(m, cb_part[base + c * stride + hd]); }
    var l = 0.0;
    for (var c = 0u; c < parts; c++) {
      let at = base + c * stride + hd;
      let w = exp(cb_part[at] - m);
      cb_w[c] = w;
      l += w * cb_part[at + 1u];
    }
    let inv = 1.0 / l;
    for (var c = 0u; c < parts; c++) { cb_w[c] *= inv; }
  }
  workgroupBarrier();
  for (var i = lid; i < hd; i += 128u) {
    var o = 0.0;
    for (var c = 0u; c < parts; c++) {
      let wc = cb_w[c];
      if (wc > 0.0) { o += wc * cb_part[base + c * stride + i]; }
    }
    cb_o[out_base + i] = o;
  }
}
