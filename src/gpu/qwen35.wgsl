// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Qwen3.5 hybrid kernels (Gated DeltaNet recurrent layers + gated full attention with partial
// NeoX RoPE and head_dim up to 256), portable WGSL with no extensions.

// One immediate struct for all kernels: naga sizes a module's immediates from its first one.
struct Params {
  a: u32,
  b: u32,
  c: u32,
  d: u32,
  e: u32,
  f: u32,
  g: u32,
  h: u32,
}

var<immediate> p: Params;

var<workgroup> red: array<f32, 64>;

fn total(v: f32, lid: u32) -> f32 {
  red[lid] = v;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (lid < s) {
      red[lid] += red[lid + s];
    }
    workgroupBarrier();
  }
  let r = red[0];
  workgroupBarrier();
  return r;
}

// Sum across a 32-thread workgroup (the portable version; `Gpu::qwen35` swaps in the
// subgroup version on hardware with subgroups).
fn group_sum(s: f32, lid: u32) -> f32 {
  red[lid] = s;
  workgroupBarrier();
  for (var h = 16u; h > 0u; h >>= 1u) {
    if (lid < h) {
      red[lid] += red[lid + h];
    }
    workgroupBarrier();
  }
  let r = red[0];
  workgroupBarrier();
  return r;
}

fn silu(x: f32) -> f32 {
  return x / (1.0 + exp(-x));
}

fn sigmoid(x: f32) -> f32 {
  return 1.0 / (1.0 + exp(-x));
}

fn softplus(x: f32) -> f32 {
  if (x > 0.0) {
    return x + log(1.0 + exp(-x));
  }
  return log(1.0 + exp(x));
}

// gemm.wgsl's rounding to the nearest f16: pack2x16float truncates on DX12 (RTX 4060).
fn to_half(x: f32) -> f32 {
  let b = bitcast<u32>(x);
  let normal = bitcast<f32>((b + 0xfffu + ((b >> 13u) & 1u)) & 0xffffe000u);
  return select(normal, round(x * 0x1p24) * 0x1p-24, abs(x) < 0x1p-14);
}

// Causal depthwise conv1d over `rows` rows starting at `p.e` of the first `conv_dim` channels of
// `cs_in` (`[total_rows][stride]`), updating `cs_state` at offset `p.f` (`[conv_dim][conv_k - 1]`)
// and writing SiLU(conv) into `cs_out` (`[total_rows][conv_dim]`). When `p.g != 0`, initial state
// is zeroed in registers instead of reading `cs_state`.
// a: rows, b: conv_dim, c: conv_k, d: in_stride, e: start_row, f: state_off, g: reset.
// Grid: (ceil(conv_dim / 256), 1, 1).

@group(0) @binding(0) var<storage, read> cs_in: array<f32>;
@group(0) @binding(1) var<storage, read> cs_w: array<f32>;
@group(0) @binding(2) var<storage, read_write> cs_state: array<f32>;
@group(0) @binding(3) var<storage, read_write> cs_out: array<f32>;

@compute @workgroup_size(256)
fn conv_silu(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let c = wg.x * 256u + lid;
  let conv_dim = p.b;
  if (c >= conv_dim) {
    return;
  }
  let rows = p.a;
  let k = p.c;
  let stride = p.d;
  let start = p.e;
  let state_off = p.f;
  let reset = p.g != 0u;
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

// Fused L2 norm of Q and K heads in `gp_qkv` (`x / sqrt(sum(x^2) + eps)`) plus decay `g` and
// `beta` in `gp_ba`: `g = ssm_a * softplus(alpha + dt_bias)`, `beta = sigmoid(beta_raw)`.
// a: conv_dim, b: num_k_heads, c: head_k_dim, d: num_v_heads, e: ba_stride, f: eps bits.
// Grid: (2 * num_k_heads + 1, rows, 1).

@group(0) @binding(0) var<storage, read_write> gp_qkv: array<f32>;
@group(0) @binding(1) var<storage, read_write> gp_ba: array<f32>;
@group(0) @binding(2) var<storage, read> gp_dt_a: array<f32>;

@compute @workgroup_size(64)
fn gdn_prep(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let r = wg.y;
  let hk_total = 2u * p.b;
  if (wg.x < hk_total) {
    let hd = p.c;
    let base = r * p.a + wg.x * hd;
    var s = 0.0;
    for (var i = lid; i < hd; i += 64u) {
      let v = gp_qkv[base + i];
      s += v * v;
    }
    let inv = inverseSqrt(total(s, lid) + bitcast<f32>(p.f));
    for (var i = lid; i < hd; i += 64u) {
      gp_qkv[base + i] *= inv;
    }
    return;
  }
  let hv = p.d;
  let ba_base = r * p.e + p.g;
  for (var h = lid; h < hv; h += 64u) {
    let alpha = gp_ba[ba_base + h];
    let beta_raw = gp_ba[ba_base + hv + h];
    let dt_bias = gp_dt_a[h];
    let ssm_a = gp_dt_a[hv + h];
    gp_ba[ba_base + h] = ssm_a * softplus(alpha + dt_bias);
    gp_ba[ba_base + hv + h] = sigmoid(beta_raw);
  }
}

// Gated DeltaNet recurrence over `rows` tokens starting at `p.h` for lane `p.e >> 16`.
// State `gr_state` is `[batch][H_v][S_v][S_k]`. Uses 32 threads (1 Wave32 = 0 barriers with
// `group_sum`, 4 elements/thread when `S_k == 128`). Bit 31 of `p.a` resets initial state to 0.
// a: rows | (reset << 31), b: conv_dim, c: num_k_heads, d: head_dim (S_k == S_v),
// e: num_v_heads | (lane << 16), f: ba_stride, g: scale bits (1 / sqrt(S_v)), h: start_row.
// Grid: (S_v, H_v, 1).

@group(0) @binding(0) var<storage, read> gr_qkv: array<f32>;
@group(0) @binding(1) var<storage, read> gr_ba: array<f32>;
@group(0) @binding(2) var<storage, read_write> gr_state: array<f32>;
@group(0) @binding(3) var<storage, read_write> gr_out: array<f32>;

@compute @workgroup_size(32)
fn gdn_recur(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let rows = p.a & 0x7fffffffu;
  let reset = (p.a >> 31u) != 0u;
  let conv_dim = p.b;
  let num_k_heads = p.c;
  let hd = p.d;
  let num_v_heads = p.e & 0xffffu;
  let lane = p.e >> 16u;
  let ba_stride = p.f & 0xffffu;
  let ba_off = p.f >> 16u;
  let scale = bitcast<f32>(p.g);
  let start_row = p.h;
  let j = wg.x;
  let hv = wg.y;
  let hk = hv % num_k_heads;
  let key_dim = num_k_heads * hd;
  let state_base = ((lane * num_v_heads + hv) * hd + j) * hd;

  if (hd == 128u) {
    var m0 = select(gr_state[state_base + lid], 0.0, reset);
    var m1 = select(gr_state[state_base + lid + 32u], 0.0, reset);
    var m2 = select(gr_state[state_base + lid + 64u], 0.0, reset);
    var m3 = select(gr_state[state_base + lid + 96u], 0.0, reset);
    for (var ri = 0u; ri < rows; ri++) {
      let r = start_row + ri;
      let row_qkv = r * conv_dim;
      let q_base = row_qkv + hk * 128u;
      let k_base = row_qkv + key_dim + hk * 128u;
      let v_val = gr_qkv[row_qkv + 2u * key_dim + hv * 128u + j];
      let dec = exp(gr_ba[r * ba_stride + ba_off + hv]);
      let beta = gr_ba[r * ba_stride + ba_off + num_v_heads + hv];
      m0 *= dec;
      m1 *= dec;
      m2 *= dec;
      m3 *= dec;
      let k0 = gr_qkv[k_base + lid];
      let k1 = gr_qkv[k_base + lid + 32u];
      let k2 = gr_qkv[k_base + lid + 64u];
      let k3 = gr_qkv[k_base + lid + 96u];
      let pred = group_sum(m0 * k0 + m1 * k1 + m2 * k2 + m3 * k3, lid);
      let delta = (v_val - pred) * beta;
      m0 += delta * k0;
      m1 += delta * k1;
      m2 += delta * k2;
      m3 += delta * k3;
      let q0 = gr_qkv[q_base + lid];
      let q1 = gr_qkv[q_base + lid + 32u];
      let q2 = gr_qkv[q_base + lid + 64u];
      let q3 = gr_qkv[q_base + lid + 96u];
      let out_val = group_sum(m0 * q0 + m1 * q1 + m2 * q2 + m3 * q3, lid) * scale;
      if (lid == 0u) {
        gr_out[(r * num_v_heads + hv) * 128u + j] = out_val;
      }
    }
    gr_state[state_base + lid] = m0;
    gr_state[state_base + lid + 32u] = m1;
    gr_state[state_base + lid + 64u] = m2;
    gr_state[state_base + lid + 96u] = m3;
    return;
  }

  for (var ri = 0u; ri < rows; ri++) {
    let r = start_row + ri;
    let row_qkv = r * conv_dim;
    let q_base = row_qkv + hk * hd;
    let k_base = row_qkv + key_dim + hk * hd;
    let v_val = gr_qkv[row_qkv + 2u * key_dim + hv * hd + j];
    let dec = exp(gr_ba[r * ba_stride + ba_off + hv]);
    let beta = gr_ba[r * ba_stride + ba_off + num_v_heads + hv];
    var pred_part = 0.0;
    for (var i = lid; i < hd; i += 32u) {
      let prev = select(gr_state[state_base + i], 0.0, reset && ri == 0u);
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
      gr_out[(r * num_v_heads + hv) * hd + j] = out_val;
    }
  }
}

// Per-head gated RMSNorm in place on `ng_x` (`[rows][H_v * S_v]`):
// `x[r, h, i] = rms_norm(x[r, h, :], w, eps)[i] * silu(z[r, h, i])`, reading `z` at offset
// `conv_dim` inside `ng_z` (`[rows][qkvz_stride]`).
// a: num_v_heads, b: head_v_dim, c: qkvz_stride, d: conv_dim, e: eps bits.
// Grid: (num_v_heads, rows, 1).

@group(0) @binding(0) var<storage, read_write> ng_x: array<f32>;
@group(0) @binding(1) var<storage, read> ng_z: array<f32>;
@group(0) @binding(2) var<storage, read> ng_w: array<f32>;

@compute @workgroup_size(64)
fn norm_gated(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let h = wg.x;
  let r = wg.y;
  let hv = p.a;
  let hd = p.b;
  let x_base = (r * hv + h) * hd;
  let z_base = r * p.c + p.d + h * hd;
  var s = 0.0;
  for (var i = lid; i < hd; i += 64u) {
    let v = ng_x[x_base + i];
    s += v * v;
  }
  let inv = inverseSqrt(total(s, lid) / f32(hd) + bitcast<f32>(p.e));
  for (var i = lid; i < hd; i += 64u) {
    let z = ng_z[z_base + i];
    ng_x[x_base + i] = ng_x[x_base + i] * inv * ng_w[i] * silu(z);
  }
}

// Full-attention prep for 1 or many rows: per-head RMSNorm + partial NeoX RoPE on Q (in place,
// leaving each head's interleaved gate untouched) and K (packed into F16 KV cache), plus F16 V
// cache pack. Layout of `ap_qkv` row (`stride` floats):
//   `[Q_0 (hd), G_0 (hd), ..., Q_{H-1}, G_{H-1}, K_0..K_{KH-1}, V_0..V_{KH-1}]`.
// a: heads, b: kv_heads, c: hd (<= 256), d: rope_dim, e: eps bits, f: cols, g: pos, h: stride.
// Grid: (heads + 2 * kv_heads, rows, 1).

@group(0) @binding(0) var<storage, read_write> ap_qkv: array<f32>;
@group(0) @binding(1) var<storage, read> ap_w: array<f32>;
@group(0) @binding(2) var<storage, read> ap_rope: array<f32>;
@group(0) @binding(3) var<storage, read_write> ap_kv: array<u32>;

var<workgroup> ap_tmp: array<f32, 256>;

@compute @workgroup_size(64)
fn attn_prep(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let heads = p.a & 0xffffu;
  let kvh = p.a >> 16u;
  let start_row = p.b;
  let hd = p.c & 0xffffu;
  let rope_dim = p.c >> 16u;
  let kv_lane_idx = p.d;
  let half_rot = rope_dim / 2u;
  let cols = p.f;
  let p_pos = p.g + wg.y;
  let row_base = (start_row + wg.y) * p.h;
  let q_total = heads * 2u * hd;
  let kv_len = kvh * hd;
  let pairs = hd / 2u;
  let kv_pairs = kvh * pairs;
  let kv_lane = kv_lane_idx * kvh * hd * cols;
  let h = wg.x;

  if (h >= heads + kvh) {
    let vh = h - heads - kvh;
    let src = row_base + q_total + kv_len + vh * hd;
    let dst = kv_lane + kv_pairs * cols + p_pos * kv_pairs + vh * pairs;
    for (var i = lid; i < pairs; i += 64u) {
      let v0 = to_half(ap_qkv[src + 2u * i]);
      let v1 = to_half(ap_qkv[src + 2u * i + 1u]);
      ap_kv[dst + i] = pack2x16float(vec2(v0, v1));
    }
    return;
  }

  let is_k = h >= heads;
  let idx = select(h, h - heads, is_k);
  let at = row_base + select(idx * 2u * hd, q_total + idx * hd, is_k);
  let w_off = select(0u, hd, is_k);
  var s = 0.0;
  for (var i = lid; i < hd; i += 64u) {
    let v = ap_qkv[at + i];
    s += v * v;
  }
  let inv = inverseSqrt(total(s, lid) / f32(hd) + bitcast<f32>(p.e));
  let t = p_pos * rope_dim;
  for (var i = lid; i < half_rot; i += 64u) {
    let x0 = ap_qkv[at + i] * inv * ap_w[w_off + i];
    let x1 = ap_qkv[at + half_rot + i] * inv * ap_w[w_off + half_rot + i];
    let cs = ap_rope[t + i];
    let sn = ap_rope[t + half_rot + i];
    let r0 = x0 * cs - x1 * sn;
    let r1 = x1 * cs + x0 * sn;
    if (is_k) {
      ap_tmp[i] = r0;
      ap_tmp[half_rot + i] = r1;
    } else {
      ap_qkv[at + i] = r0;
      ap_qkv[at + half_rot + i] = r1;
    }
  }
  for (var i = rope_dim + lid; i < hd; i += 64u) {
    let val = ap_qkv[at + i] * inv * ap_w[w_off + i];
    if (is_k) {
      ap_tmp[i] = val;
    } else {
      ap_qkv[at + i] = val;
    }
  }
  if (is_k) {
    workgroupBarrier();
    let dst_base = kv_lane + idx * pairs * cols + p_pos;
    for (var i = lid; i < pairs; i += 64u) {
      let v0 = to_half(ap_tmp[2u * i]);
      let v1 = to_half(ap_tmp[2u * i + 1u]);
      ap_kv[dst_base + i * cols] = pack2x16float(vec2(v0, v1));
    }
  }
}

// Causal GQA attention for head_dim up to 256 over the F16 KV cache, with fused `* sigmoid(gate)`
// where each query head h in `at_q` is `[Q_h (hd) | Gate_h (hd)]`.
// a: n (last row key count), b: hd, c: scale bits, d: cols, e: group, f: src row, g: stride.
// Grid: (ceil(n / 256), heads, r_chunk).

const KEYS: u32 = 256u;

@group(0) @binding(0) var<storage, read> at_q: array<f32>;
@group(0) @binding(1) var<storage, read> at_kv: array<u32>;
@group(0) @binding(2) var<storage, read_write> at_part: array<f32>;
@group(0) @binding(3) var<storage, read_write> at_o: array<f32>;

var<workgroup> att_q: array<f32, 256>;
var<workgroup> att_s: array<f32, 256>;
var<workgroup> att_red: array<f32, 256>;
var<workgroup> att_rv: array<vec2<f32>, 256>;

fn reduce256(v: f32, lid: u32, is_max: bool) -> f32 {
  att_red[lid] = v;
  workgroupBarrier();
  for (var h = 128u; h > 0u; h >>= 1u) {
    if (lid < h) {
      if (is_max) {
        att_red[lid] = max(att_red[lid], att_red[lid + h]);
      } else {
        att_red[lid] += att_red[lid + h];
      }
    }
    workgroupBarrier();
  }
  let r = att_red[0];
  workgroupBarrier();
  return r;
}

@compute @workgroup_size(256)
fn attend_gated(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) num_workgroups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let hd = p.b;
  let pairs = hd / 2u;
  let scale = bitcast<f32>(p.c);
  let cols = p.d;
  let group = max(p.e, 1u);
  let h = wg.y;
  let r = wg.z;
  let kv = h / group;
  let v_stride = (num_workgroups.y / group) * pairs;
  let kv_lane = p.h * 2u * v_stride * cols;
  let k0 = kv_lane + kv * pairs * cols;
  let v0 = kv_lane + v_stride * cols + kv * pairs;
  let q_base = (p.f + r) * p.g + h * 2u * hd;
  if (lid < hd) {
    att_q[lid] = at_q[q_base + lid];
  }
  workgroupBarrier();

  let j0 = wg.x * KEYS;
  let keys = p.a + r + 1u - num_workgroups.z;
  var n = 0u;
  if (keys > j0) {
    n = min(keys - j0, KEYS);
  }
  var x = -3.0e38;
  if (lid < n) {
    var acc = 0.0;
    let kp = k0 + j0 + lid;
    var i = 0u;
    for (; i + 7u < pairs; i += 8u) {
      let kv0 = unpack2x16float(at_kv[kp + i * cols]);
      let kv1 = unpack2x16float(at_kv[kp + (i + 1u) * cols]);
      let kv2 = unpack2x16float(at_kv[kp + (i + 2u) * cols]);
      let kv3 = unpack2x16float(at_kv[kp + (i + 3u) * cols]);
      let kv4 = unpack2x16float(at_kv[kp + (i + 4u) * cols]);
      let kv5 = unpack2x16float(at_kv[kp + (i + 5u) * cols]);
      let kv6 = unpack2x16float(at_kv[kp + (i + 6u) * cols]);
      let kv7 = unpack2x16float(at_kv[kp + (i + 7u) * cols]);
      acc += att_q[2u * i] * kv0.x + att_q[2u * i + 1u] * kv0.y;
      acc += att_q[2u * i + 2u] * kv1.x + att_q[2u * i + 3u] * kv1.y;
      acc += att_q[2u * i + 4u] * kv2.x + att_q[2u * i + 5u] * kv2.y;
      acc += att_q[2u * i + 6u] * kv3.x + att_q[2u * i + 7u] * kv3.y;
      acc += att_q[2u * i + 8u] * kv4.x + att_q[2u * i + 9u] * kv4.y;
      acc += att_q[2u * i + 10u] * kv5.x + att_q[2u * i + 11u] * kv5.y;
      acc += att_q[2u * i + 12u] * kv6.x + att_q[2u * i + 13u] * kv6.y;
      acc += att_q[2u * i + 14u] * kv7.x + att_q[2u * i + 15u] * kv7.y;
    }
    for (; i < pairs; i++) {
      let k = unpack2x16float(at_kv[kp + i * cols]);
      acc += att_q[2u * i] * k.x + att_q[2u * i + 1u] * k.y;
    }
    x = acc * scale;
  }
  let m = reduce256(x, lid, true);
  var e = 0.0;
  if (lid < n) {
    e = exp(x - m);
  }
  att_s[lid] = e;
  let l = reduce256(e, lid, false);

  let groups = 256u / pairs;
  let c = lid % pairs;
  let g = lid / pairs;
  var o = vec2(0.0);
  if (g < groups) {
    let vp = v0 + j0 * v_stride + c;
    var j = g;
    let step = groups;
    for (; j + 3u * step < n; j += 4u * step) {
      let w0 = unpack2x16float(at_kv[vp + j * v_stride]);
      let w1 = unpack2x16float(at_kv[vp + (j + step) * v_stride]);
      let w2 = unpack2x16float(at_kv[vp + (j + 2u * step) * v_stride]);
      let w3 = unpack2x16float(at_kv[vp + (j + 3u * step) * v_stride]);
      o += att_s[j] * w0 + att_s[j + step] * w1 + att_s[j + 2u * step] * w2 + att_s[j + 3u * step] * w3;
    }
    for (; j < n; j += step) {
      o += att_s[j] * unpack2x16float(at_kv[vp + j * v_stride]);
    }
  }
  att_rv[lid] = o;
  workgroupBarrier();

  let parts = (p.a + KEYS - 1u) / KEYS;
  let part = ((r * num_workgroups.y + h) * parts + wg.x) * (hd + 2u);
  if (lid < pairs) {
    var t = vec2(0.0);
    for (var k = 0u; k < groups; k++) {
      t += att_rv[k * pairs + lid];
    }
    if (parts == 1u) {
      let gate_base = q_base + hd + 2u * lid;
      let at = ((p.f + r) * num_workgroups.y + h) * hd + 2u * lid;
      at_o[at] = (t.x / l) * sigmoid(at_q[gate_base]);
      at_o[at + 1u] = (t.y / l) * sigmoid(at_q[gate_base + 1u]);
    } else {
      at_part[part + 2u * lid] = t.x;
      at_part[part + 2u * lid + 1u] = t.y;
    }
  }
  if (lid == 0u) {
    at_part[part + hd] = m;
    at_part[part + hd + 1u] = l;
  }
}

// Merges `attend_gated` parts when `n > KEYS` and applies `* sigmoid(gate)` into `cb_o`.
// a: n, b: hd, f: src row, g: stride. Grid: (heads, r_chunk, 1).

@group(0) @binding(0) var<storage, read> cb_part: array<f32>;
@group(0) @binding(1) var<storage, read> cb_q: array<f32>;
@group(0) @binding(2) var<storage, read_write> cb_o: array<f32>;

var<workgroup> cb_w: array<f32, 256>;

@compute @workgroup_size(256)
fn combine_gated(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) num_workgroups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let hd = p.b;
  let max_n = p.a & 0x7fffffffu;
  let parts = (max_n + KEYS - 1u) / KEYS;
  let h = wg.x;
  let r = wg.y;
  let head = r * num_workgroups.x + h;
  let base = head * parts * (hd + 2u);
  let p_stride = hd + 2u;
  let gate_base = (p.f + r) * p.g + h * 2u * hd + hd;
  let out_base = ((p.f + r) * num_workgroups.x + h) * hd;

  var mc = -3.0e38;
  var lc = 0.0;
  if (lid < parts) {
    let at = base + lid * p_stride + hd;
    mc = cb_part[at];
    lc = cb_part[at + 1u];
  }
  let m = reduce256(mc, lid, true);
  let w = select(0.0, exp(mc - m), lid < parts);
  cb_w[lid] = w;
  let inv = 1.0 / reduce256(w * lc, lid, false);
  if (lid < hd) {
    var o = 0.0;
    for (var c = 0u; c < parts; c++) {
      let wc = cb_w[c];
      if (wc > 0.0) {
        o += wc * cb_part[base + c * p_stride + lid];
      }
    }
    cb_o[out_base + lid] = (o * inv) * sigmoid(cb_q[gate_base + lid]);
  }
}

// --- Batched single-step decode kernels (B lanes per pass, inactive lanes left untouched) ---

// Copies `count` u32 elements from `cp_src[src_off..]` to `cp_dst[dst_off..]`.
// a: count, b: src_off, c: dst_off. Grid: (min(groups, 65535), ceil(groups / 65535), 1).
@group(0) @binding(0) var<storage, read> cp_src: array<u32>;
@group(0) @binding(1) var<storage, read_write> cp_dst: array<u32>;

@compute @workgroup_size(256)
fn copy_u32(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let i = (wg.y * 65535u + wg.x) * 256u + lid;
  if (i < p.a) {
    cp_dst[p.c + i] = cp_src[p.b + i];
  }
}

// Batched single-row causal depthwise conv1d + SiLU over `batch` lanes.
// When bit 31 of `p.a` is set, compact row `wg.y` maps to physical state lane `(p.e >> 4*wg.y) & 0xf`.
// a: conv_dim | (use_map << 31), b: conv_k, c: in_stride, d: active_mask, e: lane_map.
// Grid: (ceil(conv_dim / 256), batch, 1).
@compute @workgroup_size(256)
fn conv_silu_b(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let lane = wg.y;
  if (((p.d >> lane) & 1u) == 0u) {
    return;
  }
  let c = wg.x * 256u + lid;
  let use_map = (p.a >> 31u) != 0u;
  let conv_dim = p.a & 0x7fffffffu;
  if (c >= conv_dim) {
    return;
  }
  let phys = select(lane, (p.e >> (4u * lane)) & 0xfu, use_map);
  let k = p.b;
  let st_len = k - 1u;
  let in_base = lane * p.c + c;
  let out_base = lane * conv_dim + c;
  let state_lane = phys * conv_dim * st_len;
  let wb = c * k;
  let x = cs_in[in_base];
  if (k == 4u) {
    let sb = state_lane + c * 3u;
    let s0 = cs_state[sb];
    let s1 = cs_state[sb + 1u];
    let s2 = cs_state[sb + 2u];
    let y = s0 * cs_w[wb] + s1 * cs_w[wb + 1u] + s2 * cs_w[wb + 2u] + x * cs_w[wb + 3u];
    cs_out[out_base] = silu(y);
    cs_state[sb] = s1;
    cs_state[sb + 1u] = s2;
    cs_state[sb + 2u] = x;
    return;
  }
  let sb = state_lane + c * st_len;
  var y = x * cs_w[wb + st_len];
  for (var i = 0u; i < st_len; i++) {
    y += cs_state[sb + i] * cs_w[wb + i];
  }
  cs_out[out_base] = silu(y);
  for (var i = 0u; i + 1u < st_len; i++) {
    cs_state[sb + i] = cs_state[sb + i + 1u];
  }
  if (st_len > 0u) {
    cs_state[sb + st_len - 1u] = x;
  }
}

// Batched single-row Gated DeltaNet recurrence over `batch` lanes.
// When bit 31 of `p.a` is set, compact row `wg.z` maps to physical state lane `(p.h >> 4*wg.z) & 0xf`.
// a: conv_dim | (use_map << 31), b: num_k_heads, c: head_dim, d: num_v_heads,
// e: ba_stride | (ba_off << 16), f: scale bits, g: active_mask, h: lane_map.
// Grid: (head_dim, num_v_heads, batch).
@compute @workgroup_size(32)
fn gdn_recur_b(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let lane = wg.z;
  if (((p.g >> lane) & 1u) == 0u) {
    return;
  }
  let use_map = (p.a >> 31u) != 0u;
  let conv_dim = p.a & 0x7fffffffu;
  let phys = select(lane, (p.h >> (4u * lane)) & 0xfu, use_map);
  let num_k_heads = p.b;
  let hd = p.c;
  let num_v_heads = p.d;
  let ba_stride = p.e & 0xffffu;
  let ba_off = p.e >> 16u;
  let scale = bitcast<f32>(p.f);
  let j = wg.x;
  let hv = wg.y;
  let hk = hv % num_k_heads;
  let key_dim = num_k_heads * hd;
  let state_base = ((phys * num_v_heads + hv) * hd + j) * hd;
  let row_qkv = lane * conv_dim;
  let q_base = row_qkv + hk * hd;
  let k_base = row_qkv + key_dim + hk * hd;
  let v_val = gr_qkv[row_qkv + 2u * key_dim + hv * hd + j];
  let dec = exp(gr_ba[lane * ba_stride + ba_off + hv]);
  let beta = gr_ba[lane * ba_stride + ba_off + num_v_heads + hv];

  if (hd == 128u) {
    var m0 = gr_state[state_base + lid] * dec;
    var m1 = gr_state[state_base + lid + 32u] * dec;
    var m2 = gr_state[state_base + lid + 64u] * dec;
    var m3 = gr_state[state_base + lid + 96u] * dec;
    let k0 = gr_qkv[k_base + lid];
    let k1 = gr_qkv[k_base + lid + 32u];
    let k2 = gr_qkv[k_base + lid + 64u];
    let k3 = gr_qkv[k_base + lid + 96u];
    let pred = group_sum(m0 * k0 + m1 * k1 + m2 * k2 + m3 * k3, lid);
    let delta = (v_val - pred) * beta;
    m0 += delta * k0;
    m1 += delta * k1;
    m2 += delta * k2;
    m3 += delta * k3;
    let q0 = gr_qkv[q_base + lid];
    let q1 = gr_qkv[q_base + lid + 32u];
    let q2 = gr_qkv[q_base + lid + 64u];
    let q3 = gr_qkv[q_base + lid + 96u];
    let out_val = group_sum(m0 * q0 + m1 * q1 + m2 * q2 + m3 * q3, lid) * scale;
    gr_state[state_base + lid] = m0;
    gr_state[state_base + lid + 32u] = m1;
    gr_state[state_base + lid + 64u] = m2;
    gr_state[state_base + lid + 96u] = m3;
    if (lid == 0u) {
      gr_out[(lane * num_v_heads + hv) * 128u + j] = out_val;
    }
    return;
  }

  var pred_part = 0.0;
  for (var i = lid; i < hd; i += 32u) {
    let mv = gr_state[state_base + i] * dec;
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
    gr_out[(lane * num_v_heads + hv) * hd + j] = out_val;
  }
}

@group(0) @binding(4) var<storage, read> ab_pos: array<u32>;

// Batched single-row full-attention prep over `batch` lanes using per-lane `ab_pos[phys]`.
// a: heads | (kv_heads << 16), b: lane_map, c: hd | (rope_dim << 16), d: use_map, e: eps bits,
// f: cols, g: stride, h: active_mask. Grid: (heads + 2 * kv_heads, batch, 1).
@compute @workgroup_size(64)
fn attn_prep_b(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let lane = wg.y;
  if (((p.h >> lane) & 1u) == 0u) {
    return;
  }
  let heads = p.a & 0xffffu;
  let kvh = p.a >> 16u;
  let hd = p.c & 0xffffu;
  let rope_dim = p.c >> 16u;
  let phys = select(lane, (p.b >> (4u * lane)) & 0xfu, p.d != 0u);
  let half_rot = rope_dim / 2u;
  let cols = p.f;
  let p_pos = ab_pos[phys];
  let row_base = lane * p.g;
  let q_total = heads * 2u * hd;
  let kv_len = kvh * hd;
  let pairs = hd / 2u;
  let kv_pairs = kvh * pairs;
  let kv_lane = phys * kvh * hd * cols;
  let h = wg.x;

  if (h >= heads + kvh) {
    let vh = h - heads - kvh;
    let src = row_base + q_total + kv_len + vh * hd;
    let dst = kv_lane + kv_pairs * cols + p_pos * kv_pairs + vh * pairs;
    for (var i = lid; i < pairs; i += 64u) {
      let v0 = to_half(ap_qkv[src + 2u * i]);
      let v1 = to_half(ap_qkv[src + 2u * i + 1u]);
      ap_kv[dst + i] = pack2x16float(vec2(v0, v1));
    }
    return;
  }

  let is_k = h >= heads;
  let idx = select(h, h - heads, is_k);
  let at = row_base + select(idx * 2u * hd, q_total + idx * hd, is_k);
  let w_off = select(0u, hd, is_k);
  var s = 0.0;
  for (var i = lid; i < hd; i += 64u) {
    let v = ap_qkv[at + i];
    s += v * v;
  }
  let inv = inverseSqrt(total(s, lid) / f32(hd) + bitcast<f32>(p.e));
  let t = p_pos * rope_dim;
  for (var i = lid; i < half_rot; i += 64u) {
    let x0 = ap_qkv[at + i] * inv * ap_w[w_off + i];
    let x1 = ap_qkv[at + half_rot + i] * inv * ap_w[w_off + half_rot + i];
    let cs = ap_rope[t + i];
    let sn = ap_rope[t + half_rot + i];
    let r0 = x0 * cs - x1 * sn;
    let r1 = x1 * cs + x0 * sn;
    if (is_k) {
      ap_tmp[i] = r0;
      ap_tmp[half_rot + i] = r1;
    } else {
      ap_qkv[at + i] = r0;
      ap_qkv[at + half_rot + i] = r1;
    }
  }
  for (var i = rope_dim + lid; i < hd; i += 64u) {
    let val = ap_qkv[at + i] * inv * ap_w[w_off + i];
    if (is_k) {
      ap_tmp[i] = val;
    } else {
      ap_qkv[at + i] = val;
    }
  }
  if (is_k) {
    workgroupBarrier();
    let dst_base = kv_lane + idx * pairs * cols + p_pos;
    for (var i = lid; i < pairs; i += 64u) {
      let v0 = to_half(ap_tmp[2u * i]);
      let v1 = to_half(ap_tmp[2u * i + 1u]);
      ap_kv[dst_base + i * cols] = pack2x16float(vec2(v0, v1));
    }
  }
}

// Batched causal GQA attention over `batch` lanes using per-lane `ab_pos[phys]`.
// When bit 31 of `p.a` is set, compact row `wg.z` maps to physical KV lane `(p.h >> 4*wg.z) & 0xf`.
// a: max_n | (use_map << 31), b: hd, c: scale bits, d: cols, e: group, f: stride, g: active_mask,
// h: lane_map. Grid: (ceil(max_n / 256), heads, batch).
@compute @workgroup_size(256)
fn attend_gated_b(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) num_workgroups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let lane = wg.z;
  if (((p.g >> lane) & 1u) == 0u) {
    return;
  }
  let use_map = (p.a >> 31u) != 0u;
  let max_n = p.a & 0x7fffffffu;
  let phys = select(lane, (p.h >> (4u * lane)) & 0xfu, use_map);
  let hd = p.b;
  let pairs = hd / 2u;
  let scale = bitcast<f32>(p.c);
  let cols = p.d;
  let group = max(p.e, 1u);
  let h = wg.y;
  let kv = h / group;
  let kvh = num_workgroups.y / group;
  let kv_lane = phys * kvh * hd * cols;
  let k0 = kv_lane + kv * pairs * cols;
  let v_stride = kvh * pairs;
  let v0 = kv_lane + v_stride * cols + kv * pairs;
  let q_base = lane * p.f + h * 2u * hd;

  let j0 = wg.x * KEYS;
  let keys = ab_pos[phys] + 1u;
  let parts = (max_n + KEYS - 1u) / KEYS;
  let part = ((lane * num_workgroups.y + h) * parts + wg.x) * (hd + 2u);
  if (lid < hd) {
    att_q[lid] = at_q[q_base + lid];
  }
  workgroupBarrier();

  let n = select(0u, min(keys - j0, KEYS), keys > j0);
  var x = -3.0e38;
  if (lid < n) {
    var acc = 0.0;
    let kp = k0 + j0 + lid;
    var i = 0u;
    for (; i + 7u < pairs; i += 8u) {
      let kv0 = unpack2x16float(at_kv[kp + i * cols]);
      let kv1 = unpack2x16float(at_kv[kp + (i + 1u) * cols]);
      let kv2 = unpack2x16float(at_kv[kp + (i + 2u) * cols]);
      let kv3 = unpack2x16float(at_kv[kp + (i + 3u) * cols]);
      let kv4 = unpack2x16float(at_kv[kp + (i + 4u) * cols]);
      let kv5 = unpack2x16float(at_kv[kp + (i + 5u) * cols]);
      let kv6 = unpack2x16float(at_kv[kp + (i + 6u) * cols]);
      let kv7 = unpack2x16float(at_kv[kp + (i + 7u) * cols]);
      acc += att_q[2u * i] * kv0.x + att_q[2u * i + 1u] * kv0.y;
      acc += att_q[2u * i + 2u] * kv1.x + att_q[2u * i + 3u] * kv1.y;
      acc += att_q[2u * i + 4u] * kv2.x + att_q[2u * i + 5u] * kv2.y;
      acc += att_q[2u * i + 6u] * kv3.x + att_q[2u * i + 7u] * kv3.y;
      acc += att_q[2u * i + 8u] * kv4.x + att_q[2u * i + 9u] * kv4.y;
      acc += att_q[2u * i + 10u] * kv5.x + att_q[2u * i + 11u] * kv5.y;
      acc += att_q[2u * i + 12u] * kv6.x + att_q[2u * i + 13u] * kv6.y;
      acc += att_q[2u * i + 14u] * kv7.x + att_q[2u * i + 15u] * kv7.y;
    }
    for (; i < pairs; i++) {
      let k = unpack2x16float(at_kv[kp + i * cols]);
      acc += att_q[2u * i] * k.x + att_q[2u * i + 1u] * k.y;
    }
    x = acc * scale;
  }
  let m = reduce256(x, lid, true);
  var e = 0.0;
  if (lid < n) {
    e = exp(x - m);
  }
  att_s[lid] = e;
  let l = reduce256(e, lid, false);

  let groups = 256u / pairs;
  let c = lid % pairs;
  let g = lid / pairs;
  var o = vec2(0.0);
  if (g < groups) {
    let vp = v0 + j0 * v_stride + c;
    var j = g;
    let step = groups;
    for (; j + 3u * step < n; j += 4u * step) {
      let w0 = unpack2x16float(at_kv[vp + j * v_stride]);
      let w1 = unpack2x16float(at_kv[vp + (j + step) * v_stride]);
      let w2 = unpack2x16float(at_kv[vp + (j + 2u * step) * v_stride]);
      let w3 = unpack2x16float(at_kv[vp + (j + 3u * step) * v_stride]);
      o += att_s[j] * w0 + att_s[j + step] * w1 + att_s[j + 2u * step] * w2 + att_s[j + 3u * step] * w3;
    }
    for (; j < n; j += step) {
      o += att_s[j] * unpack2x16float(at_kv[vp + j * v_stride]);
    }
  }
  att_rv[lid] = o;
  workgroupBarrier();

  if (lid < pairs) {
    var t = vec2(0.0);
    for (var k = 0u; k < groups; k++) {
      t += att_rv[k * pairs + lid];
    }
    if (parts == 1u) {
      let gate_base = q_base + hd + 2u * lid;
      let at = (lane * num_workgroups.y + h) * hd + 2u * lid;
      at_o[at] = (t.x / l) * sigmoid(at_q[gate_base]);
      at_o[at + 1u] = (t.y / l) * sigmoid(at_q[gate_base + 1u]);
    } else {
      at_part[part + 2u * lid] = t.x;
      at_part[part + 2u * lid + 1u] = t.y;
    }
  }
  if (lid == 0u) {
    at_part[part + hd] = m;
    at_part[part + hd + 1u] = l;
  }
}

// Merges `attend_gated_b` parts when `max_n > KEYS` and applies `* sigmoid(gate)`.
// a: max_n, b: hd, f: stride, g: active_mask. Grid: (heads, batch, 1).
// `parts = ceil(max_n / KEYS)` must be <= 256 (one workgroup, 256 threads).
@compute @workgroup_size(256)
fn combine_gated_b(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) num_workgroups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let lane = wg.y;
  if (((p.g >> lane) & 1u) == 0u) {
    return;
  }
  let hd = p.b;
  let max_n = p.a & 0x7fffffffu;
  let parts = (max_n + KEYS - 1u) / KEYS;
  let h = wg.x;
  let head = lane * num_workgroups.x + h;
  let base = head * parts * (hd + 2u);
  let p_stride = hd + 2u;
  let gate_base = lane * p.f + h * 2u * hd + hd;
  let out_base = (lane * num_workgroups.x + h) * hd;

  var mc = -3.0e38;
  var lc = 0.0;
  if (lid < parts) {
    let at = base + lid * p_stride + hd;
    mc = cb_part[at];
    lc = cb_part[at + 1u];
  }
  let m = reduce256(mc, lid, true);
  let w = select(0.0, exp(mc - m), lid < parts);
  cb_w[lid] = w;
  let inv = 1.0 / reduce256(w * lc, lid, false);
  if (lid < hd) {
    var o = 0.0;
    for (var c = 0u; c < parts; c++) {
      let wc = cb_w[c];
      if (wc > 0.0) {
        o += wc * cb_part[base + c * p_stride + lid];
      }
    }
    cb_o[out_base + lid] = (o * inv) * sigmoid(cb_q[gate_base + lid]);
  }
}

// Two-stage per-lane argmax: `argmax_b_part` reduces `parts` chunks into a scratch buffer of
// (value_bits, index) pairs, then `argmax_b_merge` reduces those parts with exact lowest-ID
// tie-breaking (matching the old single-pass argmax_b).

@group(0) @binding(0) var<storage, read> ambp_x: array<f32>;
@group(0) @binding(1) var<storage, read_write> ambp_out: array<u32>;

var<workgroup> amb_v: array<f32, 256>;
var<workgroup> amb_i: array<u32, 256>;

// a: n, b: stride, c: active_mask, d: parts. Grid: (parts, batch, 1).
@compute @workgroup_size(256)
fn argmax_b_part(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let part = wg.x;
  let lane = wg.y;
  let parts = p.d;
  if (((p.c >> lane) & 1u) == 0u) {
    if (lid == 0u) {
      let o = (lane * parts + part) * 2u;
      ambp_out[o] = bitcast<u32>(-3.0e38);
      ambp_out[o + 1u] = 0xffffffffu;
    }
    return;
  }
  let n = p.a;
  let base = lane * p.b;
  var best_v = -3.0e38;
  var best_i = 0xffffffffu;
  var i = part * 256u + lid;
  let step = parts * 256u;
  for (; i + 3u * step < n; i += 4u * step) {
    let i0 = i;
    let v0 = ambp_x[base + i0];
    let i1 = i + step;
    let v1 = ambp_x[base + i1];
    let i2 = i + 2u * step;
    let v2 = ambp_x[base + i2];
    let i3 = i + 3u * step;
    let v3 = ambp_x[base + i3];
    if (v0 > best_v || (v0 == best_v && i0 < best_i)) { best_v = v0; best_i = i0; }
    if (v1 > best_v || (v1 == best_v && i1 < best_i)) { best_v = v1; best_i = i1; }
    if (v2 > best_v || (v2 == best_v && i2 < best_i)) { best_v = v2; best_i = i2; }
    if (v3 > best_v || (v3 == best_v && i3 < best_i)) { best_v = v3; best_i = i3; }
  }
  for (; i < n; i += step) {
    let v = ambp_x[base + i];
    if (v > best_v || (v == best_v && i < best_i)) {
      best_v = v;
      best_i = i;
    }
  }
  amb_v[lid] = best_v;
  amb_i[lid] = best_i;
  workgroupBarrier();
  for (var h = 128u; h > 0u; h >>= 1u) {
    if (lid < h) {
      let rv = amb_v[lid + h];
      let ri = amb_i[lid + h];
      let lv = amb_v[lid];
      let li = amb_i[lid];
      if (rv > lv || (rv == lv && ri < li)) {
        amb_v[lid] = rv;
        amb_i[lid] = ri;
      }
    }
    workgroupBarrier();
  }
  if (lid == 0u) {
    let o = (lane * parts + part) * 2u;
    ambp_out[o] = bitcast<u32>(amb_v[0]);
    ambp_out[o + 1u] = amb_i[0];
  }
}

// a: out_off, b: active_mask, c: parts. Grid: (batch, 1, 1).
@group(0) @binding(0) var<storage, read> ambm_in: array<u32>;
@group(0) @binding(1) var<storage, read_write> ambm_out: array<u32>;

@compute @workgroup_size(256)
fn argmax_b_merge(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let lane = wg.x;
  let parts = p.c;
  if (((p.b >> lane) & 1u) == 0u) {
    return;
  }
  var best_v = -3.0e38;
  var best_i = 0xffffffffu;
  for (var i = lid; i < parts; i += 256u) {
    let o = (lane * parts + i) * 2u;
    let v = bitcast<f32>(ambm_in[o]);
    let idx = ambm_in[o + 1u];
    if (v > best_v || (v == best_v && idx < best_i)) {
      best_v = v;
      best_i = idx;
    }
  }
  amb_v[lid] = best_v;
  amb_i[lid] = best_i;
  workgroupBarrier();
  for (var h = 128u; h > 0u; h >>= 1u) {
    if (lid < h) {
      let rv = amb_v[lid + h];
      let ri = amb_i[lid + h];
      let lv = amb_v[lid];
      let li = amb_i[lid];
      if (rv > lv || (rv == lv && ri < li)) {
        amb_v[lid] = rv;
        amb_i[lid] = ri;
      }
    }
    workgroupBarrier();
  }
  if (lid == 0u) {
    ambm_out[p.a + lane] = select(0u, amb_i[0], amb_i[0] != 0xffffffffu);
  }
}

// Increments `ip_pos[lane]` by 1 for each active lane in `p.b` (`active_mask`).
// a: batch, b: active_mask. Grid: (1, 1, 1).
@group(0) @binding(0) var<storage, read_write> ip_pos: array<u32>;

@compute @workgroup_size(32)
fn inc_pos(@builtin(local_invocation_index) lid: u32) {
  if (lid < p.a && ((p.b >> lid) & 1u) != 0u) {
    ip_pos[lid] += 1u;
  }
}
