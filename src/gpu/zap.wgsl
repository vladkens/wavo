// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// GigaAM Zapformer kernels (GigaAM-v4, Multilingual-v2) over time-major F32 activations: the
// frontend's 3×3 convs (columns for the GEMM) and causal depthwise ConvNeXt conv, the RMS norms,
// the sigmoid gates of the attention, the conv module, and the stack's projections.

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

var<workgroup> red: array<f32, 256>;

fn total(v: f32, lid: u32) -> f32 {
  red[lid] = v;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid < s) {
      red[lid] += red[lid + s];
    }
    workgroupBarrier();
  }
  let r = red[0];
  workgroupBarrier();
  return r;
}

fn total64(v: f32, lid: u32) -> f32 {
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

fn sigmoid(x: f32) -> f32 {
  return 1.0 / (1.0 + exp(-x));
}

// SiLU, SwishR and SwishL as gemm.wgsl's epilogues.
fn silu(v: f32) -> f32 {
  return v / (1.0 + exp(-v));
}

fn swish_r(v: f32) -> f32 {
  return silu(0.683202862739563 * v - 0.31602001190185547) - 0.012898006476461887 * v
    + 0.133248575988922;
}

fn swish_l(v: f32) -> f32 {
  return silu(0.639521598815918 * v - 2.087040662765503) - 0.021007252857089043 * v
    + 0.2303316444158554;
}

// 0: SiLU, 1: SwishR, 2: SwishL.
fn act(mode: u32, v: f32) -> f32 {
  if (mode == 1u) {
    return swish_r(v);
  }
  if (mode == 2u) {
    return swish_l(v);
  }
  return silu(v);
}

// Columns of a 3×3 conv over images x [t][f][ch] (pixels cs floats apart), stride s in both
// axes, pt zero frames before and zeros past frame t, pf bands on both sides: output row (i, j) is
// column c·9 + 3a + b (c·9 + 3b + a with the taps transposed), the row padded with zeros to
// `width` (a multiple of 32). Image wg.z reads image first + wg.z of x and writes its rows after
// those of the images before it. a: t, b: f, c: ch, d: stride, e: pt | pf << 8 | transposed << 15
// | first << 16, f: cs, g: output bands, h: width. Grid: (bands · width / 256, output frames,
// images).

@group(0) @binding(0) var<storage, read> ic_x: array<f32>;
@group(0) @binding(1) var<storage, read_write> ic_col: array<f32>;

@compute @workgroup_size(256)
fn im2col2d(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) groups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let e = wg.x * 256u + lid;
  if (e >= p.g * p.h) {
    return;
  }
  let i = wg.y;
  let j = e / p.h;
  let col = e % p.h;
  var v = 0.0;
  if (col < p.c * 9u) {
    let ch = col / 9u;
    var r = col % 9u;
    if (((p.e >> 15u) & 1u) == 1u) {
      r = r % 3u * 3u + r / 3u;
    }
    let pt = p.e & 0xffu;
    let pf = (p.e >> 8u) & 0x7fu;
    let ti = p.d * i + r / 3u;
    let fi = p.d * j + r % 3u;
    if (ti >= pt && ti - pt < p.a && fi >= pf && fi - pf < p.b) {
      let image = ((p.e >> 16u) + wg.z) * p.a * p.b;
      v = ic_x[(image + (ti - pt) * p.b + fi - pf) * p.f + ch];
    }
  }
  ic_col[((wg.z * groups.y + i) * p.g + j) * p.h + col] = v;
}

// The ConvNeXt block's depthwise 3×3 conv, causal in time (2 frames before), 1 band each side,
// + bias, over x [t][f][ch] (weight [ch][3][3]). a: t, b: f, c: ch. Grid: (f · ch / 256, t).

@group(0) @binding(0) var<storage, read> dw_x: array<f32>;
@group(0) @binding(1) var<storage, read> dw_w: array<f32>;
@group(0) @binding(2) var<storage, read> dw_b: array<f32>;
@group(0) @binding(3) var<storage, read_write> dw_y: array<f32>;

@compute @workgroup_size(256)
fn dw2d(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let e = wg.x * 256u + lid;
  if (e >= p.b * p.c) {
    return;
  }
  let i = wg.y;
  let j = e / p.c;
  let ch = e % p.c;
  var v = dw_b[ch];
  for (var a = 0u; a < 3u; a++) {
    if (i + a < 2u) {
      continue;
    }
    let ti = i + a - 2u;
    for (var b = 0u; b < 3u; b++) {
      if (j + b < 1u || j + b - 1u >= p.b) {
        continue;
      }
      v += dw_w[ch * 9u + 3u * a + b] * dw_x[(ti * p.b + j + b - 1u) * p.c + ch];
    }
  }
  dw_y[(i * p.b + j) * p.c + ch] = v;
}

// RMS norm of row wg.x of x [rows][cols]: x · w / √(mean(x²) + eps) into y, and with c = 1 the
// row copied to rn_c too. a: cols, b: eps bits, c: copy.

@group(0) @binding(0) var<storage, read> rn_x: array<f32>;
@group(0) @binding(1) var<storage, read> rn_w: array<f32>;
@group(0) @binding(2) var<storage, read_write> rn_y: array<f32>;
@group(0) @binding(3) var<storage, read_write> rn_c: array<f32>;

@compute @workgroup_size(256)
fn rms_norm(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let base = wg.x * p.a;
  var s = 0.0;
  for (var i = lid; i < p.a; i += 256u) {
    let v = rn_x[base + i];
    s += v * v;
  }
  let r = inverseSqrt(total(s, lid) / f32(p.a) + bitcast<f32>(p.b));
  for (var i = lid; i < p.a; i += 256u) {
    let v = rn_x[base + i];
    rn_y[base + i] = v * r * rn_w[i];
    if (p.c == 1u) {
      rn_c[base + i] = v;
    }
  }
}

@group(0) @binding(0) var<storage, read> rn_x4: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> rn_w4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> rn_y4: array<vec4<f32>>;

// Single-wave (64-thread) RMS norm for one row when cols % 4 == 0 and no copy is needed.
@compute @workgroup_size(64)
fn rms_norm_row(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let n4 = p.a / 4u;
  let base4 = wg.x * n4;
  var s = 0.0;
  for (var i = lid; i < n4; i += 64u) {
    let v = rn_x4[base4 + i];
    s += dot(v, v);
  }
  let r = inverseSqrt(total64(s, lid) / f32(p.a) + bitcast<f32>(p.b));
  for (var i = lid; i < n4; i += 64u) {
    rn_y4[base4 + i] = rn_x4[base4 + i] * r * rn_w4[i];
  }
}

// A Zapformer layer's end, in place over its input x: v = x + 0.25·(y − x), x = RMS norm of v
// (eps 1e-6) · w + b (the norm's weight with the language FiLM folded in), and the stack's
// bypass += alpha · x. a: cols, b: alpha bits.

@group(0) @binding(0) var<storage, read_write> mx_x: array<f32>;
@group(0) @binding(1) var<storage, read> mx_y: array<f32>;
@group(0) @binding(2) var<storage, read> mx_w: array<f32>;
@group(0) @binding(3) var<storage, read> mx_b: array<f32>;
@group(0) @binding(4) var<storage, read_write> mx_byp: array<f32>;

@compute @workgroup_size(256)
fn mix_norm(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let base = wg.x * p.a;
  var s = 0.0;
  for (var i = lid; i < p.a; i += 256u) {
    let x = mx_x[base + i];
    let v = x + 0.25 * (mx_y[base + i] - x);
    s += v * v;
  }
  let r = inverseSqrt(total(s, lid) / f32(p.a) + 1e-6);
  let alpha = bitcast<f32>(p.b);
  for (var i = lid; i < p.a; i += 256u) {
    let x = mx_x[base + i];
    let o = (x + 0.25 * (mx_y[base + i] - x)) * r * mx_w[i] + mx_b[i];
    mx_x[base + i] = o;
    mx_byp[base + i] += alpha * o;
  }
}

// o[r][c] = x[r·sx + ox + c] · sigmoid(g[r·sg + og + c]) for c < cols. a: cols, b: sx, c: ox,
// d: sg, e: og, f: so. Grid: (cols / 256, rows).

@group(0) @binding(0) var<storage, read> gt_x: array<f32>;
@group(0) @binding(1) var<storage, read> gt_g: array<f32>;
@group(0) @binding(2) var<storage, read_write> gt_o: array<f32>;

@compute @workgroup_size(256)
fn gate(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let c = wg.x * 256u + lid;
  if (c >= p.a) {
    return;
  }
  let r = wg.y;
  gt_o[r * p.f + c] = gt_x[r * p.b + p.c + c] * sigmoid(gt_g[r * p.d + p.e + c]);
}

// The conv module's weighted mean: m[c] = w[c] · mean over rows of a[r·stride + c]. a: rows,
// b: cols, c: stride. A workgroup takes 64 columns, 4 lanes of rows each.

@group(0) @binding(0) var<storage, read> cm_a: array<f32>;
@group(0) @binding(1) var<storage, read> cm_w: array<f32>;
@group(0) @binding(2) var<storage, read_write> cm_m: array<f32>;

@compute @workgroup_size(256)
fn col_mean(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let c = wg.x * 64u + lid % 64u;
  var s = 0.0;
  if (c < p.b) {
    for (var r = lid / 64u; r < p.a; r += 4u) {
      s += cm_a[r * p.c + c];
    }
  }
  red[lid] = s;
  workgroupBarrier();
  if (lid < 64u && c < p.b) {
    let sum = red[lid] + red[lid + 64u] + red[lid + 128u] + red[lid + 192u];
    cm_m[c] = sum / f32(p.a) * cm_w[c];
  }
}

// The conv module between its linear layers, over a [t][x | gate] of 2·e: the depthwise conv
// (odd kernel k, centred, taps [k][e]) + bias + the weighted mean m, times sigmoid(gate), then
// the activation. a: t, b: e, c: k, d: activation. Grid: (e / 256, t).

@group(0) @binding(0) var<storage, read> zc_a: array<f32>;
@group(0) @binding(1) var<storage, read> zc_w: array<f32>;
@group(0) @binding(2) var<storage, read> zc_b: array<f32>;
@group(0) @binding(3) var<storage, read> zc_m: array<f32>;
@group(0) @binding(4) var<storage, read_write> zc_z: array<f32>;

@compute @workgroup_size(256)
fn zap_conv(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let c = wg.x * 256u + lid;
  if (c >= p.b) {
    return;
  }
  let i = wg.y;
  let ctx = (p.c - 1u) / 2u;
  var v = zc_b[c] + zc_m[c];
  for (var tap = 0u; tap < p.c; tap++) {
    let j = i + tap;
    if (j < ctx || j - ctx >= p.a) {
      continue;
    }
    v += zc_w[tap * p.b + c] * zc_a[(j - ctx) * 2u * p.b + c];
  }
  zc_z[i * p.b + c] = act(p.d, v * sigmoid(zc_a[i * 2u * p.b + p.b + c]));
}

// A stack's projected input h: x = s1 · h, then h = s0 · h (the bypass). a: n, b: s0 bits,
// c: s1 bits. Grid: n / 256 (as rows of 65535 workgroups).

@group(0) @binding(0) var<storage, read_write> sc_h: array<f32>;
@group(0) @binding(1) var<storage, read_write> sc_x: array<f32>;

@compute @workgroup_size(256)
fn scale2(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let i = (wg.y * 65535u + wg.x) * 256u + lid;
  if (i >= p.a) {
    return;
  }
  let h = sc_h[i];
  sc_x[i] = bitcast<f32>(p.c) * h;
  sc_h[i] = bitcast<f32>(p.b) * h;
}

// Zeros x[a..a + b].

@group(0) @binding(0) var<storage, read_write> zr_x: array<f32>;

@compute @workgroup_size(256)
fn zero(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x < p.b) {
    zr_x[p.a + id.x] = 0.0;
  }
}

// Interleaved rotary embedding in place: in the first c heads of hd (q's, then k's) of row wg.y
// of x (rows a floats apart), the pairs (2i, 2i + 1) rotate by the table's [t][cos | sin] of hd/2
// frequencies each. a: stride, b: hd, c: heads. Grid: (c · hd / 2 / 256, rows).

@group(0) @binding(0) var<storage, read> ro_t: array<f32>;
@group(0) @binding(1) var<storage, read_write> ro_x: array<f32>;

@compute @workgroup_size(256)
fn rope_pairs(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let pairs = p.b / 2u;
  let e = wg.x * 256u + lid;
  if (e >= p.c * pairs) {
    return;
  }
  let r = wg.y;
  let i = e % pairs;
  let at = r * p.a + (e / pairs) * p.b + 2u * i;
  let cs = ro_t[r * p.b + i];
  let sn = ro_t[r * p.b + pairs + i];
  let x0 = ro_x[at];
  let x1 = ro_x[at + 1u];
  ro_x[at] = x0 * cs - x1 * sn;
  ro_x[at + 1u] = x0 * sn + x1 * cs;
}
