// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Linear layer c = epilogue(a·Wᵀ + bias): `a` is row-major [m][k] F32, W is [n][k] in its GGUF
// type. A workgroup computes a ROWS×COLS tile of c. K advances 32 per step (one block of 32). W
// has a multiple of 64 rows and k is a multiple of 32. A Q4 or Q5 conv whose stored row is
// shorter sets `src_k`; columns from there to `k` are zero. c's rows are n + dual
// wide, and outputs from n on (W's zero rows) are not written. W and `a` are rounded to f16, as
// ggml-metal's `kernel_mul_mm` (`ggml/src/ggml-metal/kernels/mul_mm.metal`) does.

// Rows of the GEMM's tile: 64, or 32 (more workgroups).
override ROWS: u32 = 64u;
// Columns of the tile: 128, or 64. Q4_K uses 64 so one workgroup holds fewer weight quads.
override COLS: u32 = 128u;
// ROWS * 9 activation k-quads (stride 9 avoids bank conflicts).
override AT: u32 = 576u;
// 32 k-steps by COLS/4 column quads.
override WT: u32 = 1024u;

// Recomputes one output element directly in F32 with exponent-preserving `half4`/`w_floats`
// rounding when `staging_f16.wgsl` flags an activation past binary16 range.
fn exact_dot(m: u32, n: u32) -> f32 {
  var acc = 0.0;
  for (var k = 0u; k < p.k; k += 4u) {
    acc += dot(half4(a4[(m * p.k + k) / 4u]), w_floats(w_words(n, k)));
  }
  return acc;
}

fn epilogue_checked(m: u32, n: u32, acc: f32, use_exact: bool) {
  var v = acc;
  if (n < p.n && use_exact) {
    v = exact_dot(m, n);
  }
  epilogue(m * (p.n + p.dual), n, v);
}

fn store(m: u32, n0: u32, acc: vec4<f32>, use_exact: bool) {
  if (m < p.m) {
    epilogue_checked(m, n0, acc.x, use_exact);
    epilogue_checked(m, n0 + 1u, acc.y, use_exact);
    epilogue_checked(m, n0 + 2u, acc.z, use_exact);
    epilogue_checked(m, n0 + 3u, acc.w, use_exact);
  }
}

// What a thread stages per K step: a quads of rows r and r + 32, and W words of 4 rows.
struct Fetch {
  a0: vec4<f32>,
  a1: vec4<f32>,
  w0: vec4<u32>,
  w1: vec4<u32>,
  w2: vec4<u32>,
  w3: vec4<u32>,
}

// Thread lid's share of the K step from k0: a rows m0 + lid / 8 (and + 32) at quad lid % 8, W rows
// from n0 + 4·(lid / 8) at the quad lid % 8.
fn fetch(m0: u32, n0: u32, k0: u32, lid: u32) -> Fetch {
  var f: Fetch;
  let r = m0 + lid / 8u;
  let k = k0 + 4u * (lid % 8u);
  if (r < p.m) {
    f.a0 = half4(a4[(r * p.k + k) / 4u]);
  }
  if (ROWS == 64u && r + 32u < p.m) {
    f.a1 = half4(a4[((r + 32u) * p.k + k) / 4u]);
  }
  // Column quad lid/8. A 64-column tile has 16 quads; the other threads only load a.
  if (lid / 8u < COLS / 4u) {
    let n = n0 + 4u * (lid / 8u);
    f.w0 = w_words(n, k);
    f.w1 = w_words(n + 1u, k);
    f.w2 = w_words(n + 2u, k);
    f.w3 = w_words(n + 3u, k);
  }
  return f;
}

// A workgroup computes a ROWS×COLS tile of c: thread (tx, ty) = (lid % 16, lid / 16) rows ty + 16i
// and columns 4tx.., four of them, and for COLS == 128 also 64 + 4tx.., summed over k in order.
// The next K step's loads are issued before this one's products, which hides their latency on GPUs
// with few workgroups.
@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let n0 = wg.x * COLS;
  let m0 = wg.y * ROWS;
  let tx = lid % 16u;
  let ty = lid / 16u;
  var c00: vec4<f32>;
  var c01: vec4<f32>;
  var c10: vec4<f32>;
  var c11: vec4<f32>;
  var c20: vec4<f32>;
  var c21: vec4<f32>;
  var c30: vec4<f32>;
  var c31: vec4<f32>;
  let r = lid / 8u;
  let kq = 4u * (lid % 8u);
  reset_a_ovf(lid);
  var a_ovf_local = false;
  var f = fetch(m0, n0, 0u, lid);
  let stride = COLS / 4u;
  for (var k0 = 0u; k0 < p.k; k0 += 32u) {
    a_ovf_local = a_ovf_local || flag_a_ovf(f.a0);
    store_at(r * 9u + kq / 4u, f.a0);
    if (ROWS == 64u) {
      a_ovf_local = a_ovf_local || flag_a_ovf(f.a1);
      store_at((r + 32u) * 9u + kq / 4u, f.a1);
    }
    // W transposed to [k][column quad].
    if (r < stride) {
      let x0 = w_floats(f.w0);
      let x1 = w_floats(f.w1);
      let x2 = w_floats(f.w2);
      let x3 = w_floats(f.w3);
      store_wt(kq * stride + r, vec4(x0.x, x1.x, x2.x, x3.x));
      store_wt((kq + 1u) * stride + r, vec4(x0.y, x1.y, x2.y, x3.y));
      store_wt((kq + 2u) * stride + r, vec4(x0.z, x1.z, x2.z, x3.z));
      store_wt((kq + 3u) * stride + r, vec4(x0.w, x1.w, x2.w, x3.w));
    }
    if (k0 + 32u < p.k) {
      f = fetch(m0, n0, k0 + 32u, lid);
    }
    workgroupBarrier();
    for (var kq = 0u; kq < 8u; kq++) {
      let a0 = load_at(ty * 9u + kq);
      let a1 = load_at((ty + 16u) * 9u + kq);
      var a2: vec4<f32>;
      var a3: vec4<f32>;
      if (ROWS == 64u) {
        a2 = load_at((ty + 32u) * 9u + kq);
        a3 = load_at((ty + 48u) * 9u + kq);
      }
      let bbase = (4u * kq) * stride + tx;
      let b0_0 = load_wt(bbase);
      let b0_1 = load_wt(bbase + stride);
      let b0_2 = load_wt(bbase + 2u * stride);
      let b0_3 = load_wt(bbase + 3u * stride);
      c00 += a0.x * b0_0 + a0.y * b0_1 + a0.z * b0_2 + a0.w * b0_3;
      c10 += a1.x * b0_0 + a1.y * b0_1 + a1.z * b0_2 + a1.w * b0_3;
      if (ROWS == 64u) {
        c20 += a2.x * b0_0 + a2.y * b0_1 + a2.z * b0_2 + a2.w * b0_3;
        c30 += a3.x * b0_0 + a3.y * b0_1 + a3.z * b0_2 + a3.w * b0_3;
      }
      if (COLS == 128u) {
        let b1_0 = load_wt(bbase + 16u);
        let b1_1 = load_wt(bbase + stride + 16u);
        let b1_2 = load_wt(bbase + 2u * stride + 16u);
        let b1_3 = load_wt(bbase + 3u * stride + 16u);
        c01 += a0.x * b1_0 + a0.y * b1_1 + a0.z * b1_2 + a0.w * b1_3;
        c11 += a1.x * b1_0 + a1.y * b1_1 + a1.z * b1_2 + a1.w * b1_3;
        if (ROWS == 64u) {
          c21 += a2.x * b1_0 + a2.y * b1_1 + a2.z * b1_2 + a2.w * b1_3;
          c31 += a3.x * b1_0 + a3.y * b1_1 + a3.z * b1_2 + a3.w * b1_3;
        }
      }
    }
    if (k0 + 32u < p.k) {
      workgroupBarrier();
    }
  }
  let use_exact = resolve_a_ovf(a_ovf_local);
  let n = n0 + 4u * tx;
  store(m0 + ty, n, c00, use_exact);
  store(m0 + ty + 16u, n, c10, use_exact);
  if (COLS == 128u) {
    store(m0 + ty, n + 64u, c01, use_exact);
    store(m0 + ty + 16u, n + 64u, c11, use_exact);
  }
  if (ROWS == 64u) {
    store(m0 + ty + 32u, n, c20, use_exact);
    store(m0 + ty + 48u, n, c30, use_exact);
    if (COLS == 128u) {
      store(m0 + ty + 32u, n + 64u, c21, use_exact);
      store(m0 + ty + 48u, n + 64u, c31, use_exact);
    }
  }
}
