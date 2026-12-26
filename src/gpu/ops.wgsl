// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Row-wise and convolution kernels over time-major [t][ch] F32 activations.

// LayerNorm (eps in p.scale) of row t, one workgroup per row. With head_dim > 0 it also writes the
// normalized row with rotary embedding: NEOX split-half rotation inside each head, using a
// [t][cos | sin] table of head_dim / 2 frequencies each.

@compute @workgroup_size(256)
fn layer_norm(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let t = wg.x;
  let base = t * p.ch;
  var s = 0.0;
  for (var i = lid; i < p.ch; i += 256u) {
    s += norm_x[base + i];
  }
  let mean = reduce(s, lid, false) / f32(p.ch);
  var q = 0.0;
  for (var i = lid; i < p.ch; i += 256u) {
    let d = norm_x[base + i] - mean;
    q += d * d;
  }
  let st = vec2(mean, inverseSqrt(reduce(q, lid, false) / f32(p.ch) + p.scale));
  for (var i = lid; i < p.ch; i += 256u) {
    let v = normalized(t, i, st);
    norm_y[base + i] = v;
    if (p.head_dim != 0u) {
      row[i] = v;
    }
  }
  // Before the return: FXC (DX12) rejects a barrier after a return under a loop it deems varying.
  workgroupBarrier();
  if (p.head_dim == 0u) {
    return;
  }
  let half = p.head_dim / 2u;
  for (var i = lid; i < p.ch; i += 256u) {
    let d = i % p.head_dim;
    let f = d % half;
    let cs = rope[t * p.head_dim + f];
    let sn = rope[t * p.head_dim + half + f];
    var v: f32;
    if (d < half) {
      v = rope_rot(row[i], row[i + half], cs, sn).x;
    } else {
      v = rope_rot(row[i - half], row[i], cs, sn).y;
    }
    norm_yr[base + i] = v;
  }
}

// im2col for a conv1d over x [t][ch]: col[i][c · kernel + k] = x[stride · i + k − pad][c], matching
// a ggml conv weight [kernel, ch, out]. Rows are padded with zeros to a multiple of 32 columns, as
// `Gpu::conv` pads the weight (80 mels: 240 → 256).

@group(0) @binding(0) var<storage, read> col_x: array<f32>;
@group(0) @binding(1) var<storage, read_write> col_y: array<f32>;

@compute @workgroup_size(256)
fn im2col(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let i = wg.y;
  let e = wg.x * 256u + lid;
  let width = (p.ch * p.kernel + 31u) / 32u * 32u;
  if (e >= width) {
    return;
  }
  // Source frame plus the padding.
  let s = p.stride * i + e % p.kernel;
  var v = 0.0;
  if (e < p.ch * p.kernel && s >= p.pad && s - p.pad < p.t) {
    v = col_x[(s - p.pad) * p.ch + e / p.kernel];
  }
  col_y[i * width + e] = v;
}

// Conformer conv module between the pointwise convs, one workgroup per frame: GLU (first half ·
// sigmoid(second half)) of h [t][2·ch], depthwise conv (odd kernel, centred, weight [ch][kernel])
// plus bias, LayerNorm over channels or a per-channel affine, SiLU.

@compute @workgroup_size(256)
fn conv_glu(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let t = wg.x;
  let pad = p.kernel / 2u;
  var s = 0.0;
  for (var i = lid; i < p.ch; i += 256u) {
    let acc = conv_glu_acc(t, i, pad);
    // Without a LayerNorm the row needs no statistics, so it may be past 1024 channels.
    if (p.layer_norm == 0u) {
      conv_y[t * p.ch + i] = silu(acc * conv_g[i] + conv_beta[i]);
    } else {
      row[i] = acc;
      s += acc;
    }
  }
  if (p.layer_norm == 0u) {
    return;
  }
  let mean = reduce(s, lid, false) / f32(p.ch);
  var q = 0.0;
  for (var i = lid; i < p.ch; i += 256u) {
    let d = row[i] - mean;
    q += d * d;
  }
  let rstd = inverseSqrt(reduce(q, lid, false) / f32(p.ch) + 1e-5);
  for (var i = lid; i < p.ch; i += 256u) {
    conv_y[t * p.ch + i] = silu((row[i] - mean) * rstd * conv_g[i] + conv_beta[i]);
  }
}

// Rotary embedding in place over rows x [t][ch]: in the first p.stride heads, for 2i < p.kernel,
// the pair (2i, 2i + 1) (GPT-J, `GGML_ROPE_TYPE_NORMAL`), or with p.layer_norm = 1 the pair
// (i, i + p.kernel / 2) (GPT-NeoX), rotates by row r's position p.pad + r, from a table of
// p.kernel / 2 cosines, then sines, per position.

@group(0) @binding(0) var<storage, read> rp_table: array<f32>;
@group(0) @binding(1) var<storage, read_write> rp_x: array<f32>;

@compute @workgroup_size(256)
fn rotary(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let half = p.kernel / 2u;
  let e = wg.x * 256u + lid;
  if (e >= p.stride * half) {
    return;
  }
  let i = e % half;
  let neox = p.layer_norm == 1u;
  let o = wg.y * p.ch + e / half * p.head_dim + select(2u * i, i, neox);
  let o2 = o + select(1u, half, neox);
  let row = (p.pad + wg.y) * p.kernel;
  let r = rope_rot(rp_x[o], rp_x[o2], rp_table[row + i], rp_table[row + half + i]);
  rp_x[o] = r.x;
  rp_x[o2] = r.y;
}

// GroupNorm with one group, in place over x [t][ch] as one workgroup: the mean and variance of all
// t·ch values, then (x − mean)/√(var + eps) · w[c] + b[c], eps in p.scale.

@group(0) @binding(0) var<storage, read_write> gn_x: array<f32>;
@group(0) @binding(1) var<storage, read> gn_w: array<f32>;
@group(0) @binding(2) var<storage, read> gn_b: array<f32>;

@compute @workgroup_size(256)
fn group_norm(@builtin(local_invocation_index) lid: u32) {
  let n = p.t * p.ch;
  var s = 0.0;
  for (var i = lid; i < n; i += 256u) {
    s += gn_x[i];
  }
  let mean = reduce(s, lid, false) / f32(n);
  var q = 0.0;
  for (var i = lid; i < n; i += 256u) {
    let d = gn_x[i] - mean;
    q += d * d;
  }
  let rstd = 1.0 / sqrt(reduce(q, lid, false) / f32(n) + p.scale);
  for (var i = lid; i < n; i += 256u) {
    gn_x[i] = (gn_x[i] - mean) * rstd * gn_w[i % p.ch] + gn_b[i % p.ch];
  }
}

// SwiGLU in place over one row h [x | gate] of 2·ch: h[c] = SiLU(gate[c]) · x[c].

@group(0) @binding(0) var<storage, read_write> sw_h: array<f32>;

@compute @workgroup_size(256)
fn swiglu(@builtin(global_invocation_id) id: vec3<u32>) {
  let c = id.x;
  if (c < p.ch) {
    sw_h[c] = silu(sw_h[p.ch + c]) * sw_h[c];
  }
}

// ReLU in place over x[0..p.t].

@group(0) @binding(0) var<storage, read_write> rl_x: array<f32>;

@compute @workgroup_size(256)
fn relu(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x < p.t) {
    rl_x[id.x] = max(rl_x[id.x], 0.0);
  }
}

// The index of the largest of x[p.head_dim..p.head_dim + p.t], the lowest one on a tie, as the
// bits of am_out[p.ch]: the maximum, then the largest −i where it occurs (exact in f32 below
// 2^24). The offset lets a batch's lane read its own row of logits; it is 0 for one sequence.

// One pass: each thread keeps the first of its largest, over 4 loads at a time in index order.
@compute @workgroup_size(256)
fn argmax(@builtin(local_invocation_index) lid: u32) {
  var mx = -3.0e38;
  var at = 0u;
  let base = p.head_dim;
  for (var i = lid; i < p.t; i += 1024u) {
    // Loads past the end read the last value, skipped below.
    let e = p.t - 1u;
    let v = vec4(
      am_x[base + i],
      am_x[base + min(i + 256u, e)],
      am_x[base + min(i + 512u, e)],
      am_x[base + min(i + 768u, e)],
    );
    for (var k = 0u; k < 4u; k++) {
      let j = i + 256u * k;
      if (j < p.t && v[k] > mx) {
        mx = v[k];
        at = j;
      }
    }
  }
  let m = reduce(mx, lid, true);
  let first = reduce(select(-3.0e38, -f32(at), mx == m), lid, true);
  if (lid == 0u) {
    am_out[p.ch] = u32(-first);
  }
}

// Two-stage parallel argmax for large vocabularies (n > 4096): 64 workgroups read x once in
// parallel and emit (max_value_bits, lowest_index) pairs; argmax_merge reduces the 64 pairs.

@compute @workgroup_size(256)
fn argmax_part(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  argmax_scan(p.head_dim, wg.x * 256u + lid, 64u * 256u, lid);
  if (lid == 0u) {
    am_out[2u * wg.x] = bitcast<u32>(am_v[0]);
    am_out[2u * wg.x + 1u] = am_i[0];
  }
}

@group(0) @binding(0) var<storage, read> amm_part: array<u32>;

@compute @workgroup_size(64)
fn argmax_merge(@builtin(local_invocation_index) lid: u32) {
  am_v[lid] = bitcast<f32>(amm_part[2u * lid]);
  am_i[lid] = amm_part[2u * lid + 1u];
  workgroupBarrier();
  for (var h = 32u; h > 0u; h >>= 1u) {
    argmax_step(lid, h);
    workgroupBarrier();
  }
  if (lid == 0u) {
    am_out[p.ch] = select(0u, am_i[0], am_i[0] != 0xffffffffu);
  }
}

// Writes the call's number p.ch to slot p.t of mk_marks once mk_after (bound only to order this
// after its last writer) is written: proof that a submission ran to its end.

@group(0) @binding(0) var<storage, read> mk_after: array<f32>;
@group(0) @binding(1) var<storage, read_write> mk_marks: array<u32>;

@compute @workgroup_size(1)
fn mark() {
  mk_marks[p.t] = p.ch | (bitcast<u32>(mk_after[0]) & 0u);
}

// Copies `p.head_dim` floats per row from `cc_src` (stride `p.kernel`) into `cc_dst`
// (stride `p.layer_norm`, column offset `p.stride`) for `p.t` rows.
// Grid: (ceil(cols / 256), rows, 1).
@group(0) @binding(0) var<storage, read> cc_src: array<f32>;
@group(0) @binding(1) var<storage, read_write> cc_dst: array<f32>;

@compute @workgroup_size(256)
fn copy_cols(@builtin(global_invocation_id) id: vec3<u32>) {
  let col = id.x;
  let row = id.y;
  if (col >= p.head_dim || row >= p.t) {
    return;
  }
  cc_dst[row * p.layer_norm + p.stride + col] = cc_src[row * p.kernel + col];
}
