// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Gemma 3 split-attention combine (matches emit_combine with wg=256, check_wc_pos=true).

var<workgroup> cb_w: array<f32, 256>;

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) num_workgroups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let hd = p.hd;
  let parts = (p.keys + KEYS - 1u) / KEYS;
  let head = wg.y * num_workgroups.x + wg.x;
  let stride = hd + 2u;
  let base = head * parts * stride;
  let out_base = ((p.first + wg.y) * num_workgroups.x + wg.x) * hd;
  var mc = -3.0e38;
  var lc = 0.0;
  if (lid < parts) {
    let at = base + lid * stride + hd;
    mc = cb_part[at];
    lc = cb_part[at + 1u];
  }
  let m = reduce(mc, lid, true);
  let w = select(0.0, exp(mc - m), lid < parts);
  cb_w[lid] = w;
  let inv = 1.0 / reduce(w * lc, lid, false);
  for (var i = lid; i < hd; i += 256u) {
    var o = 0.0;
    for (var c = 0u; c < parts; c++) {
      let wc = cb_w[c];
      if (wc > 0.0) { o += wc * cb_part[base + c * stride + i]; }
    }
    cb_o[out_base + i] = o * inv;
  }
}
