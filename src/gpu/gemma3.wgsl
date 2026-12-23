// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Gemma 3 kernels (GeGLU feed-forward, sliding-window GQA attention over an F16 KV cache with
// NeoX RoPE packed per head), portable WGSL with no extensions.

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

// gemm.wgsl's rounding to the nearest f16: pack2x16float truncates on DX12 (RTX 4060).
fn to_half(x: f32) -> f32 {
  let b = bitcast<u32>(x);
  let normal = bitcast<f32>((b + 0xfffu + ((b >> 13u) & 1u)) & 0xffffe000u);
  return select(normal, round(x * 0x1p24) * 0x1p-24, abs(x) < 0x1p-14);
}

fn tanh_f(x: f32) -> f32 {
  // Via exp, so it stays on FXC (DX12), which has no tanh intrinsic.
  return 1.0 - 2.0 / (exp(2.0 * x) + 1.0);
}

fn gelu_tanh(x: f32) -> f32 {
  return 0.5 * x * (1.0 + tanh_f(0.7978845608 * (x + 0.044715 * x * x * x)));
}

// --- GeGLU -------------------------------------------------------------------
// a: d_ff. Grid: (ceil(d_ff / 256), rows, 1).
// out = gelu(gate) * up, row-major [rows][d_ff].

@group(0) @binding(0) var<storage, read> gl_up: array<f32>;
@group(0) @binding(1) var<storage, read> gl_gate: array<f32>;
@group(0) @binding(2) var<storage, read_write> gl_out: array<f32>;

@compute @workgroup_size(256)
fn geglu(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let ch = p.a;
  let i = wg.x * 256u + lid;
  if (i >= ch) {
    return;
  }
  let at = wg.y * ch + i;
  gl_out[at] = gelu_tanh(gl_gate[at]) * gl_up[at];
}

// --- scale -------------------------------------------------------------------
// a: n, b: factor bits, c: offset. Grid: (ceil(n / 256), 1, 1).
// x[offset + i] *= factor.

@group(0) @binding(0) var<storage, read_write> sc_x: array<f32>;

@compute @workgroup_size(256)
fn scale(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let i = wg.x * 256u + lid;
  if (i >= p.a) {
    return;
  }
  sc_x[p.c + i] *= bitcast<f32>(p.b);
}

// --- kv_pack -----------------------------------------------------------------
// a: kv_heads, b: hd, c: cols, d: first position, e: source row. Grid: (kv_heads, rows, 1).
// Packs K then V, by position, as pairs of F16: K at [pos][head][pair], V after
// cols * kv_heads * hd / 2 words. Row `row` of the source starts at `(e + row)` rows in, so a
// batched lane packs its own row without copying it out first.

@group(0) @binding(0) var<storage, read> kp_k: array<f32>;
@group(0) @binding(1) var<storage, read> kp_v: array<f32>;
@group(0) @binding(2) var<storage, read_write> kp_kv: array<u32>;

@compute @workgroup_size(64)
fn kv_pack(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let kvh = p.a;
  let hd = p.b;
  let pairs = hd / 2u;
  let h = wg.x;
  let row = wg.y;
  let src = (p.e + row) * kvh * hd + h * hd;
  let k_len = p.c * kvh * pairs;
  let dst = (p.d + row) * kvh * pairs + h * pairs;
  for (var i = lid; i < pairs; i += 64u) {
    let k0 = to_half(kp_k[src + 2u * i]);
    let k1 = to_half(kp_k[src + 2u * i + 1u]);
    kp_kv[dst + i] = pack2x16float(vec2(k0, k1));
    let v0 = to_half(kp_v[src + 2u * i]);
    let v1 = to_half(kp_v[src + 2u * i + 1u]);
    kp_kv[k_len + dst + i] = pack2x16float(vec2(v0, v1));
  }
}

// --- attend ------------------------------------------------------------------
// a: n (the last row's key count), b: hd, c: scale bits, d: cols, e: group,
// f: first row, g: query stride, h: sliding window (0 = every key).
// Grid: (ceil(n / 256), heads, rows).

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
fn attend(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) num_workgroups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let hd = p.b;
  let pairs = hd / 2u;
  let att_scale = bitcast<f32>(p.c);
  let cols = p.d;
  let group = max(p.e, 1u);
  let h = wg.y;
  let r = wg.z;
  let kv = h / group;
  let kvh = num_workgroups.y / group;
  let stride = kvh * pairs;
  let k_len = cols * stride;
  let q_base = (p.f + r) * p.g + h * hd;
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
  let start = select(0u, max(keys, p.h) - p.h, p.h > 0u && keys > p.h);
  var x = -3.0e38;
  if (lid < n && j0 + lid >= start) {
    var acc = 0.0;
    let kp = (j0 + lid) * stride + kv * pairs;
    var i = 0u;
    for (; i + 7u < pairs; i += 8u) {
      let kv0 = unpack2x16float(at_kv[kp + i]);
      let kv1 = unpack2x16float(at_kv[kp + i + 1u]);
      let kv2 = unpack2x16float(at_kv[kp + i + 2u]);
      let kv3 = unpack2x16float(at_kv[kp + i + 3u]);
      let kv4 = unpack2x16float(at_kv[kp + i + 4u]);
      let kv5 = unpack2x16float(at_kv[kp + i + 5u]);
      let kv6 = unpack2x16float(at_kv[kp + i + 6u]);
      let kv7 = unpack2x16float(at_kv[kp + i + 7u]);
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
      let k = unpack2x16float(at_kv[kp + i]);
      acc += att_q[2u * i] * k.x + att_q[2u * i + 1u] * k.y;
    }
    x = acc * att_scale;
  }
  let m = reduce256(x, lid, true);
  var e = 0.0;
  if (lid < n && j0 + lid >= start) {
    e = exp(x - m);
  }
  att_s[lid] = e;
  let l = reduce256(e, lid, false);

  let groups = 256u / pairs;
  let c = lid % pairs;
  let g = lid / pairs;
  var o = vec2(0.0);
  if (g < groups) {
    let vp = k_len + kv * pairs + c + j0 * stride;
    var j = g;
    let step = groups;
    for (; j + 3u * step < n; j += 4u * step) {
      let w0 = unpack2x16float(at_kv[vp + j * stride]);
      let w1 = unpack2x16float(at_kv[vp + (j + step) * stride]);
      let w2 = unpack2x16float(at_kv[vp + (j + 2u * step) * stride]);
      let w3 = unpack2x16float(at_kv[vp + (j + 3u * step) * stride]);
      o += att_s[j] * w0 + att_s[j + step] * w1 + att_s[j + 2u * step] * w2 + att_s[j + 3u * step] * w3;
    }
    for (; j < n; j += step) {
      o += att_s[j] * unpack2x16float(at_kv[vp + j * stride]);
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
      let at = ((p.f + r) * num_workgroups.y + h) * hd + 2u * lid;
      at_o[at] = t.x / l;
      at_o[at + 1u] = t.y / l;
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

// --- combine -----------------------------------------------------------------
// Merges attend's parts when n > KEYS. a: n, b: hd, f: first row, g: query stride.
// Grid: (heads, rows, 1).

@group(0) @binding(0) var<storage, read> cb_part: array<f32>;
@group(0) @binding(1) var<storage, read_write> cb_o: array<f32>;

var<workgroup> cb_w: array<f32, 256>;

@compute @workgroup_size(256)
fn combine(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) num_workgroups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let hd = p.b;
  let parts = (p.a + KEYS - 1u) / KEYS;
  let h = wg.x;
  let r = wg.y;
  let head = r * num_workgroups.x + h;
  let base = head * parts * (hd + 2u);
  let p_stride = hd + 2u;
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
    cb_o[out_base + lid] = o * inv;
  }
}

// --- rms_add -----------------------------------------------------------------
// a: cols, b: offset, c: eps bits. Grid: (rows, 1, 1).
// x[offset + row·cols + i] += RMSNorm(t, w)[i], in place on x (one binding, no aliasing).

@group(0) @binding(0) var<storage, read_write> ra_x: array<f32>;
@group(0) @binding(1) var<storage, read> ra_t: array<f32>;
@group(0) @binding(2) var<storage, read> ra_w: array<f32>;

@compute @workgroup_size(256)
fn rms_add(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let cols = p.a;
  let base = p.b + wg.x * cols;
  var s = 0.0;
  for (var i = lid; i < cols; i += 256u) {
    let v = ra_t[base + i];
    s += v * v;
  }
  let r = inverseSqrt(reduce256(s, lid, false) / f32(cols) + bitcast<f32>(p.c));
  for (var i = lid; i < cols; i += 256u) {
    ra_x[base + i] += ra_t[base + i] * r * ra_w[i];
  }
}
