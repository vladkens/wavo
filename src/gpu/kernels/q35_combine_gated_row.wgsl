// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared gated split-attention combine helper (expects `cb_part`, `cb_q`, `cb_o`, `reduce`, `sigmoid`).

var<workgroup> cb_w: array<f32, 256>;

fn combine_gated_row(
  hd: u32,
  parts: u32,
  base: u32,
  out_base: u32,
  gate_base: u32,
  lid: u32,
) {
  let stride = hd + 2u;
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
    cb_o[out_base + i] = (o * inv) * sigmoid(cb_q[gate_base + i]);
  }
}
