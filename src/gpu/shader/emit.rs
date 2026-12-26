// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Shared WGSL emitters for immediate parameter structs, attention `PV` accumulators, and
//! portable/subgroup reductions.

use super::Reduction;

pub(in crate::gpu) const STORE_FP: &str = "\
fn store_fp(lx: u32, ly: u32, e0: vec4<f32>, e1: vec4<f32>) {
  fp[4u * lx * 16u + ly] = vec2(e0.x, e1.x);
  fp[(4u * lx + 1u) * 16u + ly] = vec2(e0.y, e1.y);
  fp[(4u * lx + 2u) * 16u + ly] = vec2(e0.z, e1.z);
  fp[(4u * lx + 3u) * 16u + ly] = vec2(e0.w, e1.w);
}";

pub(in crate::gpu) const PV_OUT_STRUCT: &str = "\
struct PvOut {
  a0: vec4<f32>,
  b0: vec4<f32>,
  a1: vec4<f32>,
  b1: vec4<f32>,
}";

pub(super) const fn emit_gemm_params(full: bool) -> &'static str {
  if full {
    "\
struct Params {
  m: u32,
  // Output columns per row of c (before the dual ones); embed: c's first output.
  n: u32,
  k: u32,
  // With v = a·Wᵀ + bias, c = v, 1: SiLU(v), 2: ReLU(v), 3: c + alpha·v, 4: GELU(v), 5: c + GELU(v),
  // 6: tanh(v), 7: SwishR(v), 8: SwishL(v) (GigaAM Zapformer).
  mode: u32,
  alpha: f32,
  // Rows of c are n + dual wide: outputs j < dual are written again at n + j with bias[n + j].
  dual: u32,
  // gemv: c's first output; embed: the first float of the position's row in `a`.
  offset: u32,
  // Q4 and Q5 conv rows shorter than `k`: the file's blocks use this stride, and columns from
  // here to `k` are zero. 0 means the stored row is already `k` wide.
  src_k: u32,
}

var<immediate> p: Params;"
  } else {
    "\
struct Params {
  m: u32,
  n: u32,
  k: u32,
  mode: u32,
  alpha: f32,
  dual: u32,
}

var<immediate> p: Params;"
  }
}

pub(super) const fn emit_attn_params(with_relative: bool) -> &'static str {
  if with_relative {
    "\
struct Params {
  t: u32,
  ch: u32,
  head_dim: u32,
  scale: f32,
  stride: u32,
  // v [t][..] rows: their stride and the offset of v in them.
  v_stride: u32,
  v_offset: u32,
  relative: u32,
}

var<immediate> p: Params;"
  } else {
    "\
struct Params {
  t: u32,
  ch: u32,
  head_dim: u32,
  scale: f32,
  stride: u32,
  v_stride: u32,
  v_offset: u32,
}

var<immediate> p: Params;"
  }
}

pub(super) const fn emit_ops_params(full: bool) -> &'static str {
  if full {
    "\
// One immediate struct for all kernels: naga sizes a module's immediates from its first one.
struct Params {
  t: u32,
  ch: u32,
  head_dim: u32,
  scale: f32,
  // conv_glu: the depthwise kernel size, and 1 for LayerNorm or 0 for the affine x·g + b.
  kernel: u32,
  layer_norm: u32,
  // im2col: the conv's stride and padding (and `kernel`).
  stride: u32,
  pad: u32,
}

var<immediate> p: Params;"
  } else {
    "\
struct Params {
  t: u32,
  ch: u32,
  head_dim: u32,
  scale: f32,
  // conv_glu: the depthwise kernel size, and 1 for LayerNorm or 0 for the affine x·g + b.
  kernel: u32,
  layer_norm: u32,
}

var<immediate> p: Params;"
  }
}

pub(super) fn emit_pv_acc(
  name: &str,
  v_buf: &str,
  f16_packed: bool,
  fixed_keys: Option<u32>,
) -> String {
  let (sig, limit) = match fixed_keys {
    Some(n) => (format!("fn {name}(lx: u32, ly: u32) -> PvOut"), format!("{n}u")),
    None => (format!("fn {name}(n_keys: u32, lx: u32, ly: u32) -> PvOut"), "n_keys".to_string()),
  };
  let load = |idx: &str| {
    if f16_packed { format!("unpack4({v_buf}[{idx}])") } else { format!("{v_buf}[{idx}]") }
  };
  format!(
    "{sig} {{\n\
  var a0 = vec4(0.0);\n\
  var b0 = vec4(0.0);\n\
  var a1 = vec4(0.0);\n\
  var b1 = vec4(0.0);\n\
  for (var j = 0u; j < {limit}; j++) {{\n\
    let pj = fp[j * 16u + ly];\n\
    let va = {};\n\
    let vb = {};\n\
    a0 += pj.x * va;\n\
    b0 += pj.x * vb;\n\
    a1 += pj.y * va;\n\
    b1 += pj.y * vb;\n\
  }}\n\
  return PvOut(a0, b0, a1, b1);\n\
}}\n",
    load("j * 16u + lx"),
    load("j * 16u + 8u + lx"),
  )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ReduceOp {
  Sum,
  Max,
  Dynamic,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PortableGroupSum {
  /// Independent 32-lane groups inside a wider workgroup (`gemm.wgsl`).
  PerGroup,
  /// Single 32-thread workgroup (`qwen35.wgsl`).
  WholeGroup,
}

pub(super) fn emit_reduce(name: &str, wg: u32, buf: &str, op: ReduceOp, red: Reduction) -> String {
  use std::fmt::Write as _;
  let sig = match op {
    ReduceOp::Dynamic => format!("fn {name}(v: f32, lid: u32, is_max: bool) -> f32"),
    ReduceOp::Sum | ReduceOp::Max => format!("fn {name}(v: f32, lid: u32) -> f32"),
  };
  let mut out = String::with_capacity(512);
  let _ = writeln!(out, "{sig} {{");
  match red {
    Reduction::Portable => {
      let _ = writeln!(out, "  {buf}[lid] = v;\n  workgroupBarrier();");
      let _ = writeln!(out, "  for (var s = {}u; s > 0u; s >>= 1u) {{", wg / 2);
      let _ = writeln!(out, "    if (lid < s) {{");
      match op {
        ReduceOp::Sum => {
          let _ = writeln!(out, "      {buf}[lid] += {buf}[lid + s];");
        }
        ReduceOp::Max => {
          let _ = writeln!(out, "      {buf}[lid] = max({buf}[lid], {buf}[lid + s]);");
        }
        ReduceOp::Dynamic => {
          let _ = writeln!(
            out,
            "      if (is_max) {{ {buf}[lid] = max({buf}[lid], {buf}[lid + s]); }} else {{ {buf}[lid] += {buf}[lid + s]; }}"
          );
        }
      }
      let _ = writeln!(out, "    }}\n    workgroupBarrier();\n  }}");
      let _ = writeln!(out, "  let r = {buf}[0];\n  workgroupBarrier();\n  return r;\n}}");
    }
    Reduction::Subgroup => {
      let _ = writeln!(out, "  let width = subgroupAdd(1u);");
      match op {
        ReduceOp::Sum => {
          let _ = writeln!(out, "  let r = subgroupAdd(v);");
        }
        ReduceOp::Max => {
          let _ = writeln!(out, "  let r = subgroupMax(v);");
        }
        ReduceOp::Dynamic => {
          let _ = writeln!(out, "  let r = select(subgroupAdd(v), subgroupMax(v), is_max);");
        }
      }
      let _ =
        writeln!(out, "  if (width >= {wg}u) {{\n    workgroupBarrier();\n    return r;\n  }}");
      let _ = writeln!(out, "  let count = {wg}u / width;");
      if wg > 64 {
        let _ = writeln!(
          out,
          "  let sl = lid % width;\n  if (sl == 0u) {{ {buf}[lid / width] = r; }}\n  workgroupBarrier();"
        );
        match op {
          ReduceOp::Sum => {
            let _ = writeln!(
              out,
              "  var t = 0.0;\n  if (count <= width) {{\n    t = subgroupAdd(select(0.0, {buf}[select(0u, sl, sl < count)], sl < count));\n  }} else {{\n    for (var i = 0u; i < count; i++) {{ t += {buf}[i]; }}\n  }}"
            );
          }
          ReduceOp::Max => {
            let _ = writeln!(
              out,
              "  var t: f32;\n  if (count <= width) {{\n    t = subgroupMax(select(-3.0e38, {buf}[select(0u, sl, sl < count)], sl < count));\n  }} else {{\n    t = {buf}[0];\n    for (var i = 1u; i < count; i++) {{ t = max(t, {buf}[i]); }}\n  }}"
            );
          }
          ReduceOp::Dynamic => {
            let _ = writeln!(
              out,
              "  var t: f32;\n  if (count <= width) {{\n    let p = {buf}[select(0u, sl, sl < count)];\n    let pad = select(0.0, -3.0e38, is_max);\n    let masked = select(pad, p, sl < count);\n    t = select(subgroupAdd(masked), subgroupMax(masked), is_max);\n  }} else {{\n    t = {buf}[0];\n    for (var i = 1u; i < count; i++) {{\n      if (is_max) {{ t = max(t, {buf}[i]); }} else {{ t += {buf}[i]; }}\n    }}\n  }}"
            );
          }
        }
      } else {
        let _ = writeln!(
          out,
          "  if (lid % width == 0u) {{ {buf}[lid / width] = r; }}\n  workgroupBarrier();"
        );
        match op {
          ReduceOp::Sum => {
            let _ = writeln!(
              out,
              "  var t = 0.0;\n  for (var i = 0u; i < count; i++) {{ t += {buf}[i]; }}"
            );
          }
          ReduceOp::Max => {
            let _ = writeln!(
              out,
              "  var t = {buf}[0];\n  for (var i = 1u; i < count; i++) {{ t = max(t, {buf}[i]); }}"
            );
          }
          ReduceOp::Dynamic => {
            let _ = writeln!(
              out,
              "  var t = {buf}[0];\n  for (var i = 1u; i < count; i++) {{\n    if (is_max) {{ t = max(t, {buf}[i]); }} else {{ t += {buf}[i]; }}\n  }}"
            );
          }
        }
      }
      let _ = writeln!(out, "  workgroupBarrier();\n  return t;\n}}");
    }
  }
  out
}

/// The 32-lane `red[]` reduction of `group_sum`, for portable adapters and narrow subgroups.
fn group_sum_portable(mode: PortableGroupSum) -> &'static str {
  match mode {
    PortableGroupSum::PerGroup => {
      "  let lane = lid % 32u;
  red[lid] = s;
  workgroupBarrier();
  for (var h = 16u; h > 0u; h >>= 1u) {
    if (lane < h) { red[lid] += red[lid + h]; }
    workgroupBarrier();
  }
  let r = red[lid - lane];
  workgroupBarrier();
  return r;"
    }
    PortableGroupSum::WholeGroup => {
      "  red[lid] = s;
  workgroupBarrier();
  for (var h = 16u; h > 0u; h >>= 1u) {
    if (lid < h) { red[lid] += red[lid + h]; }
    workgroupBarrier();
  }
  let r = red[0];
  workgroupBarrier();
  return r;"
    }
  }
}

pub(super) fn emit_group_sum(mode: PortableGroupSum, red: Reduction) -> String {
  match red {
    Reduction::Subgroup => format!(
      "fn group_sum(s: f32, lid: u32) -> f32 {{
  let width = subgroupAdd(1u);
  if (width == 32u) {{ return subgroupAdd(s); }}
  if (width >= 64u) {{
    var t = s + subgroupShuffleXor(s, 16u);
    t += subgroupShuffleXor(t, 8u);
    t += subgroupShuffleXor(t, 4u);
    t += subgroupShuffleXor(t, 2u);
    return t + subgroupShuffleXor(t, 1u);
  }}
{}
}}\n",
      group_sum_portable(mode)
    ),
    Reduction::Portable => {
      format!("fn group_sum(s: f32, lid: u32) -> f32 {{\n{}\n}}\n", group_sum_portable(mode))
    }
  }
}

pub(super) fn emit_max32(red: Reduction) -> String {
  let portable = "  red[lid] = v;
  workgroupBarrier();
  let half_off = lid & 32u;
  let sub = lid & 31u;
  for (var s = 16u; s > 0u; s >>= 1u) {
    if (sub < s) {
      red[half_off + sub] = max(red[half_off + sub], red[half_off + sub + s]);
    }
    workgroupBarrier();
  }
  let r = red[half_off];
  workgroupBarrier();
  return r;";
  match red {
    Reduction::Portable => format!("fn max32(v: f32, lid: u32) -> f32 {{\n{portable}\n}}\n"),
    Reduction::Subgroup => format!(
      "fn max32(v: f32, lid: u32) -> f32 {{
  let width = subgroupAdd(1u);
  if (width == 32u) {{ return subgroupMax(v); }}
  if (width >= 64u) {{
    var t = max(v, subgroupShuffleXor(v, 16u));
    t = max(t, subgroupShuffleXor(t, 8u));
    t = max(t, subgroupShuffleXor(t, 4u));
    t = max(t, subgroupShuffleXor(t, 2u));
    return max(t, subgroupShuffleXor(t, 1u));
  }}
{portable}
}}\n"
    ),
  }
}

pub(super) fn emit_reduce256_pair(red: Reduction) -> String {
  match red {
    Reduction::Portable => "fn reduce256_pair(v0: f32, v1: f32, lid: u32, is_max: bool) -> vec2<f32> {
  red[lid] = v0;
  red2[lid] = v1;
  workgroupBarrier();
  for (var h = 128u; h > 0u; h >>= 1u) {
    if (lid < h) {
      if (is_max) {
        red[lid] = max(red[lid], red[lid + h]);
        red2[lid] = max(red2[lid], red2[lid + h]);
      } else {
        red[lid] += red[lid + h];
        red2[lid] += red2[lid + h];
      }
    }
    workgroupBarrier();
  }
  let r = vec2(red[0], red2[0]);
  workgroupBarrier();
  return r;
}\n"
    .to_string(),
    Reduction::Subgroup => "fn reduce256_pair(v0: f32, v1: f32, lid: u32, is_max: bool) -> vec2<f32> {
  let width = subgroupAdd(1u);
  let r0 = select(subgroupAdd(v0), subgroupMax(v0), is_max);
  let r1 = select(subgroupAdd(v1), subgroupMax(v1), is_max);
  if (width >= 256u) {
    workgroupBarrier();
    return vec2(r0, r1);
  }
  let count = 256u / width;
  let sl = lid % width;
  if (sl == 0u) { red[lid / width] = r0; red2[lid / width] = r1; }
  workgroupBarrier();
  var t0: f32;
  var t1: f32;
  if (count <= width) {
    let p0 = red[select(0u, sl, sl < count)];
    let p1 = red2[select(0u, sl, sl < count)];
    let pad = select(0.0, -3.0e38, is_max);
    let m0 = select(pad, p0, sl < count);
    let m1 = select(pad, p1, sl < count);
    t0 = select(subgroupAdd(m0), subgroupMax(m0), is_max);
    t1 = select(subgroupAdd(m1), subgroupMax(m1), is_max);
  } else {
    t0 = red[0];
    t1 = red2[0];
    for (var i = 1u; i < count; i++) {
      if (is_max) { t0 = max(t0, red[i]); t1 = max(t1, red2[i]); } else { t0 += red[i]; t1 += red2[i]; }
    }
  }
  workgroupBarrier();
  return vec2(t0, t1);
}\n"
    .to_string(),
  }
}
