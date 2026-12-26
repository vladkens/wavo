// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Decoder split-attention combine (matches emit_combine with wg=128, has_p1_and_gt256=true).

var<workgroup> cb_w: array<f32, 256>;

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) num_workgroups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let hd = p.dim;
  let parts = (p.n + KEYS - 1u) / KEYS;
  let head = wg.y * num_workgroups.x + wg.x;
  let stride = hd + 2u;
  let base = head * parts * stride;
  let out_base = (p.src * num_workgroups.x + head) * hd;
  if (parts == 1u) {
    for (var i = lid; i < hd; i += 128u) {
      cb_o[out_base + i] = cb_part[base + i] / cb_part[base + hd + 1u];
    }
    return;
  }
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
        o += cb_w[c] * cb_part[base + c * stride + i];
      }
      cb_o[out_base + i] = o * inv;
    }
    return;
  }
  if (parts > 256u) {
    if (lid == 0u) {
      var m = -3.0e38;
      for (var c = 0u; c < parts; c++) { m = max(m, cb_part[base + c * stride + hd]); }
      var l = 0.0;
      for (var c = 0u; c < parts; c++) {
        let at = base + c * stride + hd;
        l += exp(cb_part[at] - m) * cb_part[at + 1u];
      }
      cb_w[0] = m;
      cb_w[1] = 1.0 / l;
    }
    workgroupBarrier();
    let m = cb_w[0];
    let inv = cb_w[1];
    for (var i = lid; i < hd; i += 128u) {
      var o = 0.0;
      for (var c = 0u; c < parts; c++) {
        let w = exp(cb_part[base + c * stride + hd] - m) * inv;
        o += w * cb_part[base + c * stride + i];
      }
      cb_o[out_base + i] = o;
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
      o += cb_w[c] * cb_part[base + c * stride + i];
    }
    cb_o[out_base + i] = o;
  }
}
