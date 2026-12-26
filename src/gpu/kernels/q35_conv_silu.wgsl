// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Causal depthwise conv1d + SiLU over `[rows][in_stride]`, updating state in place.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let c = wg.x * 256u + lid;
  let conv_dim = p.conv_dim;
  if (c >= conv_dim) {
    return;
  }
  let rows = p.rows;
  let k = p.conv_k;
  let stride = p.in_stride;
  let start = p.start_row;
  let state_off = p.state_off;
  let reset = p.reset != 0u;
  if (k == 4u) {
    let sb = state_off + c * 3u;
    let wb = c * 4u;
    var s0 = select(cs_state[sb], 0.0, reset);
    var s1 = select(cs_state[sb + 1u], 0.0, reset);
    var s2 = select(cs_state[sb + 2u], 0.0, reset);
    let w0 = cs_w[wb];
    let w1 = cs_w[wb + 1u];
    let w2 = cs_w[wb + 2u];
    let w3 = cs_w[wb + 3u];
    for (var ri = 0u; ri < rows; ri++) {
      let r = start + ri;
      let x = cs_in[r * stride + c];
      let y = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
      cs_out[r * conv_dim + c] = silu(y);
      s0 = s1;
      s1 = s2;
      s2 = x;
    }
    cs_state[sb] = s0;
    cs_state[sb + 1u] = s1;
    cs_state[sb + 2u] = s2;
    return;
  }
  let st_len = k - 1u;
  let sb = state_off + c * st_len;
  let wb = c * k;
  var st: array<f32, 16>;
  for (var i = 0u; i < st_len; i++) {
    st[i] = select(cs_state[sb + i], 0.0, reset);
  }
  for (var ri = 0u; ri < rows; ri++) {
    let r = start + ri;
    let x = cs_in[r * stride + c];
    var y = x * cs_w[wb + st_len];
    for (var i = 0u; i < st_len; i++) {
      y += st[i] * cs_w[wb + i];
    }
    cs_out[r * conv_dim + c] = silu(y);
    for (var i = 0u; i + 1u < st_len; i++) {
      st[i] = st[i + 1u];
    }
    if (st_len > 0u) {
      st[st_len - 1u] = x;
    }
  }
  for (var i = 0u; i < st_len; i++) {
    cs_state[sb + i] = st[i];
  }
}
