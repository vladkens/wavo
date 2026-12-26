// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Cohere Transcribe kernels over time-major F32 activations: the RMS norm of each attention head
// (q_norm and k_norm) with the rotary embedding after it, and SwiGLU over rows.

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

// Head wg.x of row wg.y in place: x · w / √(mean(x²) + eps) over its hd values, then with g = 1
// rotated as GPT-NeoX does, the pairs (i, i + hd/2) by the table's [position][cos | sin] of hd/2
// frequencies each, at position f + wg.y. a: floats per row, b: the first head's first float,
// c: hd, d: eps bits, e: the norm's offset in w, f: the first position, g: 1 to rotate, h: the
// first head normed by the hd values after e instead (k's heads after q's).

@group(0) @binding(0) var<storage, read_write> hn_x: array<f32>;
@group(0) @binding(1) var<storage, read> hn_w: array<f32>;
@group(0) @binding(2) var<storage, read> hn_t: array<f32>;

@compute @workgroup_size(64)
fn head_norm(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let hd = p.c;
  let half = hd / 2u;
  let at = wg.y * p.a + p.b + wg.x * hd;
  let e = select(p.e, p.e + hd, wg.x >= p.h);
  var s = 0.0;
  for (var i = lid; i < hd; i += 64u) {
    let v = hn_x[at + i];
    s += v * v;
  }
  let r = 1.0 / sqrt(total(s, lid) / f32(hd) + bitcast<f32>(p.d));
  let t = (p.f + wg.y) * hd;
  for (var i = lid; i < half; i += 64u) {
    let x0 = hn_x[at + i] * r * hn_w[e + i];
    let x1 = hn_x[at + half + i] * r * hn_w[e + half + i];
    if (p.g == 1u) {
      let cs = hn_t[t + i];
      let sn = hn_t[t + half + i];
      hn_x[at + i] = x0 * cs - x1 * sn;
      hn_x[at + half + i] = x1 * cs + x0 * sn;
    } else {
      hn_x[at + i] = x0;
      hn_x[at + half + i] = x1;
    }
  }
}

// SwiGLU over rows: y[r][c] = SiLU(h[r][a + c]) · h[r][c] for c < a, rows of h [x | gate] 2·a
// wide. Grid: (a / 256, rows).

@group(0) @binding(0) var<storage, read> sw_h: array<f32>;
@group(0) @binding(1) var<storage, read_write> sw_y: array<f32>;

@compute @workgroup_size(256)
fn swiglu_rows(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let c = wg.x * 256u + lid;
  if (c < p.a) {
    let g = sw_h[wg.y * 2u * p.a + p.a + c];
    sw_y[wg.y * p.a + c] = g / (1.0 + exp(-g)) * sw_h[wg.y * 2u * p.a + c];
  }
}
