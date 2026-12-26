// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared Gated DeltaNet recurrence step helpers (expects `gr_qkv`, `gr_state`, `gr_out`, `group_sum`).

fn gdn_step_128(
  m_in: vec4<f32>,
  q_base: u32,
  k_base: u32,
  v_val: f32,
  dec: f32,
  beta: f32,
  out_idx: u32,
  scale: f32,
  lid: u32,
) -> vec4<f32> {
  var m = m_in * dec;
  let k0 = gr_qkv[k_base + lid];
  let k1 = gr_qkv[k_base + lid + 32u];
  let k2 = gr_qkv[k_base + lid + 64u];
  let k3 = gr_qkv[k_base + lid + 96u];
  let pred = group_sum(m.x * k0 + m.y * k1 + m.z * k2 + m.w * k3, lid);
  let delta = (v_val - pred) * beta;
  m += vec4(k0, k1, k2, k3) * delta;
  let q0 = gr_qkv[q_base + lid];
  let q1 = gr_qkv[q_base + lid + 32u];
  let q2 = gr_qkv[q_base + lid + 64u];
  let q3 = gr_qkv[q_base + lid + 96u];
  let out_val = group_sum(m.x * q0 + m.y * q1 + m.z * q2 + m.w * q3, lid) * scale;
  if (lid == 0u) {
    gr_out[out_idx] = out_val;
  }
  return m;
}

fn gdn_step_generic(
  state_base: u32,
  q_base: u32,
  k_base: u32,
  v_val: f32,
  hd: u32,
  dec: f32,
  beta: f32,
  out_idx: u32,
  scale: f32,
  zero_prev: bool,
  lid: u32,
) {
  var pred_part = 0.0;
  for (var i = lid; i < hd; i += 32u) {
    let prev = select(gr_state[state_base + i], 0.0, zero_prev);
    let mv = prev * dec;
    gr_state[state_base + i] = mv;
    pred_part += mv * gr_qkv[k_base + i];
  }
  let pred = group_sum(pred_part, lid);
  let delta = (v_val - pred) * beta;
  var out_part = 0.0;
  for (var i = lid; i < hd; i += 32u) {
    let mv = gr_state[state_base + i] + delta * gr_qkv[k_base + i];
    gr_state[state_base + i] = mv;
    out_part += mv * gr_qkv[q_base + i];
  }
  let out_val = group_sum(out_part, lid) * scale;
  if (lid == 0u) {
    gr_out[out_idx] = out_val;
  }
}
