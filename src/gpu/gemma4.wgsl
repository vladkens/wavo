// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Gemma 4 helpers: elementwise combine (GELU · up, residual add, PLE mix), a fused
// RMSNorm + residual + scale, F16 KV packing and a portable causal attention over the packed
// cache, with an optional sliding window. No subgroup operations, so every adapter (and FXC
// through naga) compiles it; the reductions are subgroup ones where the adapter has them.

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

@group(0) @binding(0) var<storage, read_write> g4_a: array<f32>;
@group(0) @binding(1) var<storage, read_write> g4_b: array<f32>;
@group(0) @binding(2) var<storage, read_write> g4_c: array<f32>;
@group(0) @binding(3) var<storage, read_write> g4_d: array<f32>;
// Per-row positions of a batched decode step, as u32 bits (written as f32 bits from the CPU).
@group(0) @binding(4) var<storage, read> g4_pos: array<u32>;

var<workgroup> g4_red: array<f32, 64>;
/// Keys per tile of `g4_attend_rows`, and the softmax weights of one tile.
const G4_TILE: u32 = 256u;
var<workgroup> g4_w: array<f32, 256>;

// GELU, the tanh form (`gelu_pytorch_tanh`): 0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³))).
fn g4_gelu(x: f32) -> f32 {
  let k = 0.7978845608028654;
  return 0.5 * x * (1.0 + tanh(k * (x + 0.044715 * x * x * x)));
}

// o = gelu(a) · b[row · p.b + p.c + i] for p.a columns of p rows: the FFN's GeGLU (stride p.b = p.a,
// offset 0) and the PLE gate (one 256-wide slice of the per-layer rows).
@compute @workgroup_size(256)
fn g4_gelu_mul(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let i = wg.x * 256u + lid;
  if (i < p.a) {
    let row = wg.y;
    g4_c[row * p.a + i] = g4_gelu(g4_a[row * p.a + i]) * g4_b[row * p.b + p.c + i];
  }
}

// o = (a + b · p.b) · p.c over p.a elements: the per-layer input mix, with p.b the token
// embedding's √(ple) and p.c the 1/√2 of the two components.
@compute @workgroup_size(256)
fn g4_ple(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let i = (wg.y * 65535u + wg.x) * 256u + lid;
  if (i < p.a) {
    g4_c[i] = (g4_a[i] + g4_b[i] * bitcast<f32>(p.b)) * bitcast<f32>(p.c);
  }
}

// dst = (x + rms_norm(out, norm_w) · p.c) over p.a columns of each row: the post-norm residual add
// with an optional output scale, one 64-thread workgroup per row. Binding order is out (a),
// norm_w (b), x (c), dst (d); all four are distinct buffers.
@compute @workgroup_size(64)
fn g4_rms_add_scale(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let cols = p.a;
  let base = wg.x * cols;
  var sq = 0.0;
  for (var i = lid; i < cols; i += 64u) {
    let v = g4_a[base + i];
    sq += v * v;
  }
  let inv = inverseSqrt(g4_sum(sq, lid) / f32(cols) + bitcast<f32>(p.d));
  let s = bitcast<f32>(p.c);
  for (var i = lid; i < cols; i += 64u) {
    g4_d[base + i] = (g4_c[base + i] + g4_a[base + i] * inv * g4_b[i]) * s;
  }
}

// dst[(p.c + row) · p.a + i] = the F16 pair of src[row · p.b + 2i], src[.. + 1]: packs a
// head-normed K/V row into the cache, two halves per word. p.a pairs per row, p.b source row
// length, p.c destination first row. dst is g4_b, src g4_a.
@compute @workgroup_size(256)
fn g4_pack(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let i = wg.x * 256u + lid;
  if (i < p.a) {
    let row = wg.y;
    let s = row * p.b + i * 2u;
    g4_b[(p.c + row) * p.a + i] = bitcast<f32>(pack2x16float(vec2<f32>(g4_a[s], g4_a[s + 1u])));
  }
}

// Like g4_pack, one row per lane at its own position: dst[(row · p.c + pos[row]) · p.a + i] =
// the F16 pair of src[row · p.b + 2i], pos read from g4_c. p.a pairs per row, p.b source row
// length, p.c rows per lane (cache columns). src is g4_a, dst g4_b.
@compute @workgroup_size(256)
fn g4_pack_rows(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let i = wg.x * 256u + lid;
  if (i < p.a) {
    let row = wg.y;
    let s = row * p.b + i * 2u;
    let at = (row * p.c + bitcast<u32>(g4_c[row])) * p.a + i;
    g4_b[at] = bitcast<f32>(pack2x16float(vec2<f32>(g4_a[s], g4_a[s + 1u])));
  }
}

// Head wg.x of row wg.y in place: the RMS norm over hd values with w from p.e, then the NeoX
// pairs (i, i + hd/2) rotated by the table row of this row's position, read from g4_d.
// p.a: floats per row, p.b: the first head's first float, p.c: hd, p.d: eps bits, p.e: w offset.
@compute @workgroup_size(64)
fn g4_head_norm_rows(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let hd = p.c;
  let half = hd / 2u;
  let at = wg.y * p.a + p.b + wg.x * hd;
  var s = 0.0;
  for (var i = lid; i < hd; i += 64u) {
    let v = g4_a[at + i];
    s += v * v;
  }
  let r = 1.0 / sqrt(g4_sum(s, lid) / f32(hd) + bitcast<f32>(p.d));
  let t = bitcast<u32>(g4_d[wg.y]) * hd;
  for (var i = lid; i < half; i += 64u) {
    let w0 = g4_b[p.e + i];
    let w1 = g4_b[p.e + half + i];
    let x0 = g4_a[at + i] * r * w0;
    let x1 = g4_a[at + half + i] * r * w1;
    let cs = g4_c[t + i];
    let sn = g4_c[t + half + i];
    g4_a[at + i] = x0 * cs - x1 * sn;
    g4_a[at + half + i] = x1 * cs + x0 * sn;
  }
}

// One (head, row) of causal attention over an F16 KV cache: `pos` is the query's position and
// `base` the first cache row of its lane. p.a head_dim (<= 512), p.b heads, p.c kv_heads,
// p.f sliding window (0: none).
//
// Keys come in tiles of G4_TILE: one thread per key computes its full vec2 dot, the tile's max
// folds into an online softmax (running max, sum and a register-held output rescaled when it
// rises), then the tile's weights are applied to the output. Every K and V word is read once and
// the output stays in registers: hd <= 512 gives each thread at most four vec2 pairs.
fn g4_attend_row(row: u32, h: u32, pos: u32, base: u32, lid: u32) {
  let hd = p.a;
  let heads = p.b;
  let kvh = p.c;
  let kh = h / (heads / kvh);
  let qb = row * heads * hd + h * hd;
  let ob = qb;
  var start = 0u;
  if (p.f != 0u && pos + 1u > p.f) {
    start = pos + 1u - p.f;
  }
  let count = pos + 1u - start;
  let pairs = hd / 2u;

  // This thread's output pairs (0 checks all of hd = 512), kept in registers.
  let c0 = lid;
  let c1 = lid + 64u;
  let c2 = lid + 128u;
  let c3 = lid + 192u;
  var o0 = vec2(0.0);
  var o1 = vec2(0.0);
  var o2 = vec2(0.0);
  var o3 = vec2(0.0);
  var mx = -3.0e38;
  var lsum = 0.0;

  let tiles = (count + G4_TILE - 1u) / G4_TILE;
  for (var tile = 0u; tile < tiles; tile++) {
    let t0 = tile * G4_TILE;
    let tn = min(G4_TILE, count - t0);
    // Scores of the tile, one thread per key, each K word read once.
    for (var t = lid; t < tn; t += 64u) {
      let kw = (((base + start + t0 + t) * kvh + kh) * hd) / 2u;
      var s = 0.0;
      for (var i = 0u; i < pairs; i++) {
        let kp = unpack2x16float(bitcast<u32>(g4_b[kw + i]));
        s += dot(vec2(g4_a[qb + 2u * i], g4_a[qb + 2u * i + 1u]), kp);
      }
      g4_w[t] = s;
    }
    workgroupBarrier();
    var tm = -3.0e38;
    for (var t = lid; t < tn; t += 64u) {
      tm = max(tm, g4_w[t]);
    }
    let nm = max(mx, g4_max(tm, lid));
    // Rescale the running sum and output to the raised max, then exponentiate the tile.
    let corr = exp(mx - nm);
    mx = nm;
    lsum *= corr;
    o0 *= corr;
    o1 *= corr;
    o2 *= corr;
    o3 *= corr;
    for (var t = lid; t < tn; t += 64u) {
      let w = exp(g4_w[t] - mx);
      g4_w[t] = w;
      lsum += w;
    }
    workgroupBarrier();
    // Apply the tile's weights to this thread's pairs, each V word read once.
    for (var t = 0u; t < tn; t++) {
      let w = g4_w[t];
      let vw = (((base + start + t0 + t) * kvh + kh) * hd) / 2u;
      if (c0 < pairs) {
        o0 += w * unpack2x16float(bitcast<u32>(g4_c[vw + c0]));
      }
      if (c1 < pairs) {
        o1 += w * unpack2x16float(bitcast<u32>(g4_c[vw + c1]));
      }
      if (c2 < pairs) {
        o2 += w * unpack2x16float(bitcast<u32>(g4_c[vw + c2]));
      }
      if (c3 < pairs) {
        o3 += w * unpack2x16float(bitcast<u32>(g4_c[vw + c3]));
      }
    }
    workgroupBarrier();
  }

  // The tile max is reduced across the workgroup, so `mx` is the same in every thread: summing
  // the threads' running sums merges their online softmaxes. Write each output pair once, and
  // nothing (not NaN) for an empty window.
  let total = g4_sum(lsum, lid);
  let s = select(0.0, 1.0 / total, total > 0.0);
  if (c0 < pairs) {
    g4_d[ob + 2u * c0] = o0.x * s;
    g4_d[ob + 2u * c0 + 1u] = o0.y * s;
  }
  if (c1 < pairs) {
    g4_d[ob + 2u * c1] = o1.x * s;
    g4_d[ob + 2u * c1 + 1u] = o1.y * s;
  }
  if (c2 < pairs) {
    g4_d[ob + 2u * c2] = o2.x * s;
    g4_d[ob + 2u * c2 + 1u] = o2.y * s;
  }
  if (c3 < pairs) {
    g4_d[ob + 2u * c3] = o3.x * s;
    g4_d[ob + 2u * c3 + 1u] = o3.y * s;
  }
}

// Causal attention of p.b query rows, one workgroup per (head, row): row r sits at position
// p.e + r and reads the cache from row p.h on.
@compute @workgroup_size(64)
fn g4_attend_rows(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  g4_attend_row(wg.y, wg.x, p.e + wg.y, p.h, lid);
}

// Causal attention of p.b rows, each lane its own cache: row r sits at g4_pos[r] and reads its
// cache rows from r * p.h (p.h: cache columns per lane).
@compute @workgroup_size(64)
fn g4_attend_rows_pos(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  g4_attend_row(wg.y, wg.x, g4_pos[wg.y], wg.y * p.h, lid);
}
