// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Composable WGSL shader assembly.
//!
//! Replaces `swap_fns` and literal `.replace(...)` patches with explicit, typed fragment lists
//! so shared weight readers, activations, staging layouts, and portable/subgroup reductions have
//! one source of truth each.

/// Reduction strategy selected from adapter subgroup capabilities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reduction {
  Portable,
  Subgroup,
}

/// Workgroup `W` tile staging precision for `gemm.wgsl`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WtStaging {
  /// Two binary16 pairs per `vec4` (saves LDS, matches ggml-metal rounding).
  F16,
  /// Full `vec4<f32>` staging for weights outside binary16's finite range.
  F32,
}

/// Weight-staging entry point for `gemm_fast.wgsl`.
///
/// Naga forbids one entry point from statically referencing both `@binding(3)` views (`w` and
/// `wf16`), so each module selects one tiny shim calling `stage_w_tile` or `stage_wf16_tile`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FastStage {
  Packed,
  F16,
}

const WEIGHTS: &str = include_str!("wgsl/weights.wgsl");
const ACTIVATIONS: &str = include_str!("wgsl/activations.wgsl");
const STAGING_F16: &str = include_str!("wgsl/staging_f16.wgsl");
const STAGING_F32: &str = include_str!("wgsl/staging_f32.wgsl");
const FAST_STAGE_PACKED: &str = include_str!("wgsl/fast_stage_packed.wgsl");
const FAST_STAGE_F16: &str = include_str!("wgsl/fast_stage_f16.wgsl");

const GEMM_BODY: &str = include_str!("gemm.wgsl");
const GEMM_CPU: &str = include_str!("gemm_cpu.wgsl");
const GEMM_FAST_BODY: &str = include_str!("gemm_fast.wgsl");
const DECODE_BODY: &str = include_str!("decode.wgsl");
const OPS_BODY: &str = include_str!("ops.wgsl");
const ZAP_BODY: &str = include_str!("zap.wgsl");
const COHERE_BODY: &str = include_str!("cohere.wgsl");
const QWEN35_BODY: &str = include_str!("qwen35.wgsl");
const GEMMA4_BODY: &str = include_str!("gemma4.wgsl");
const QWEN3_BATCH_BODY: &str = include_str!("qwen3_batch.wgsl");

const GEMM_REDUCE_PORTABLE: &str = include_str!("wgsl/reduce/gemm_portable.wgsl");
const GEMM_REDUCE_SUBGROUP: &str = include_str!("wgsl/reduce/gemm_subgroup.wgsl");
const DECODE_REDUCE_PORTABLE: &str = include_str!("wgsl/reduce/decode_portable.wgsl");
const DECODE_REDUCE_SUBGROUP: &str = include_str!("wgsl/reduce/decode_subgroup.wgsl");
const OPS_REDUCE_PORTABLE: &str = include_str!("wgsl/reduce/ops_portable.wgsl");
const OPS_REDUCE_SUBGROUP: &str = include_str!("wgsl/reduce/ops_subgroup.wgsl");
const ZAP_REDUCE_PORTABLE: &str = include_str!("wgsl/reduce/zap_portable.wgsl");
const ZAP_REDUCE_SUBGROUP: &str = include_str!("wgsl/reduce/zap_subgroup.wgsl");
const COHERE_REDUCE_PORTABLE: &str = include_str!("wgsl/reduce/cohere_portable.wgsl");
const COHERE_REDUCE_SUBGROUP: &str = include_str!("wgsl/reduce/cohere_subgroup.wgsl");
const QWEN35_REDUCE_PORTABLE: &str = include_str!("wgsl/reduce/qwen35_portable.wgsl");
const QWEN35_REDUCE_SUBGROUP: &str = include_str!("wgsl/reduce/qwen35_subgroup.wgsl");
const GEMMA4_REDUCE_PORTABLE: &str = include_str!("wgsl/reduce/gemma4_portable.wgsl");
const GEMMA4_REDUCE_SUBGROUP: &str = include_str!("wgsl/reduce/gemma4_subgroup.wgsl");
const QWEN3_BATCH_REDUCE_PORTABLE: &str = include_str!("wgsl/reduce/qwen3_batch_portable.wgsl");
const QWEN3_BATCH_REDUCE_SUBGROUP: &str = include_str!("wgsl/reduce/qwen3_batch_subgroup.wgsl");

/// Joins WGSL fragments in order with blank-line separators; any `enable` directives live in
/// `prelude` so they always precede module declarations.
fn assemble(prelude: &[&str], parts: &[&str]) -> String {
  let cap = prelude.iter().chain(parts.iter()).map(|s| s.len() + 1).sum();
  let mut out = String::with_capacity(cap);
  for p in prelude.iter().chain(parts.iter()) {
    out.push_str(p);
    if !p.ends_with('\n') {
      out.push('\n');
    }
    out.push('\n');
  }
  out
}

pub(crate) fn gemm_source(staging: WtStaging, reduction: Reduction, cpu_tile: bool) -> String {
  let st = match staging {
    WtStaging::F16 => STAGING_F16,
    WtStaging::F32 => STAGING_F32,
  };
  let red = match reduction {
    Reduction::Portable => GEMM_REDUCE_PORTABLE,
    Reduction::Subgroup => GEMM_REDUCE_SUBGROUP,
  };
  let gemv_b8 =
    [emit_gemv_b8(B8Kind::Plain), emit_gemv_b8(B8Kind::Rms), emit_gemv_b8(B8Kind::RmsSwiGlu)];
  if cpu_tile {
    assemble(
      &[],
      &[GEMM_BODY, WEIGHTS, ACTIVATIONS, st, red, &gemv_b8[0], &gemv_b8[1], &gemv_b8[2], GEMM_CPU],
    )
  } else {
    assemble(
      &[],
      &[GEMM_BODY, WEIGHTS, ACTIVATIONS, st, red, &gemv_b8[0], &gemv_b8[1], &gemv_b8[2]],
    )
  }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum B8Kind {
  Plain,
  Rms,
  RmsSwiGlu,
}

/// Generates one of the 8-row unrolled `gemv_b8*` kernels from a single template so LDS staging,
/// `load_w8` unpacking, and lane-0..7 reduction stay in lockstep across all three entry points.
fn emit_gemv_b8(kind: B8Kind) -> String {
  use std::fmt::Write as _;

  let rms = kind != B8Kind::Plain;
  let swiglu = kind == B8Kind::RmsSwiGlu;
  let name = match kind {
    B8Kind::Plain => "gemv_b8",
    B8Kind::Rms => "gemv_b8_rms",
    B8Kind::RmsSwiGlu => "gemv_b8_rms_swiglu",
  };
  let (acc0, acc1) = if swiglu { ("u", "g") } else { ("s0_", "s1_") };
  let (w0a, w0b, w1a, w1b) =
    if swiglu { ("wua", "wub", "wga", "wgb") } else { ("w0a", "w0b", "w1a", "w1b") };
  let (row_a, row_b) = if swiglu { ("up_row", "gate_row") } else { ("r0w", "r1w") };
  let (base_a, base_b) = if swiglu { ("up_w2", "gate_w2") } else { ("r0_w2", "r1_w2") };
  let mut out = String::with_capacity(4096);

  let _ = writeln!(
    out,
    "@compute @workgroup_size(128)\n\
fn {name}(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {{\n\
  let lane = lid % 32u;\n\
  let grp = lid / 32u;"
  );
  if swiglu {
    let _ = writeln!(
      out,
      "  let pair = (wg.y * 65535u + wg.x) * 4u + grp;\n\
  let valid = pair < p.n;\n\
  let pw = min(pair, p.n - 1u);\n\
  let up_row = 2u * pw;\n\
  let gate_row = up_row + 1u;"
    );
  } else {
    let _ = writeln!(
      out,
      "  let row0 = (wg.y * 65535u + wg.x) * 8u + grp * 2u;\n\
  let row1 = row0 + 1u;\n\
  let valid0 = row0 < p.n;\n\
  let valid1 = row1 < p.n;\n\
  let r0w = min(row0, p.n - 1u);\n\
  let r1w = min(row1, p.n - 1u);"
    );
  }
  let _ =
    writeln!(out, "  let m = min(p.m, 8u);\n  let r0 = p.offset;\n  let a_stride = p.k / 4u;");
  if !swiglu {
    let _ = writeln!(out, "  let c_stride = p.n + p.dual;");
  }
  if rms {
    let _ = writeln!(out, "  var q0 = 0.0; var q1 = 0.0; var q2 = 0.0; var q3 = 0.0;");
  }
  for acc in [acc0, acc1] {
    let _ = write!(out, " ");
    for i in 0..8 {
      let _ = write!(out, " var {acc}{i} = 0.0;");
    }
    out.push('\n');
  }

  let emit_lds_loop = |out: &mut String, pad: &str, trailing_barrier: bool| {
    let _ = writeln!(
      out,
      "{pad}let nj = p.k / 8u;\n\
{pad}let {base_a} = {row_a} * nj;\n\
{pad}let {base_b} = {row_b} * nj;\n\
{pad}let l_row = lid >> 6u;\n\
{pad}let l_col = lid & 63u;\n\
{pad}let is_hi = (l_col & 1u) != 0u;\n\
{pad}let col_h = l_col >> 1u;\n\
{pad}for (var base = 0u; base < nj; base += 32u) {{\n\
{pad}  let tile_q = 2u * base;\n\
{pad}  let load_ok = (tile_q + l_col) < a_stride;"
    );
    if rms {
      let _ = writeln!(
        out,
        "{pad}  var nw = vec4<f32>(0.0);\n\
{pad}  if (load_ok) {{ nw = norm_w4[tile_q + l_col]; }}"
      );
      for slot in 0..4usize {
        let base_r = slot * 2;
        let cond = if slot == 0 {
          "l_row < m && load_ok".to_string()
        } else {
          format!("M_MAX > {base_r}u && ({base_r}u + l_row) < m && load_ok")
        };
        let rr = if slot == 0 { "l_row".to_string() } else { format!("{base_r}u + l_row") };
        let _ = writeln!(
          out,
          "{pad}  if ({cond}) {{\n\
{pad}    let rr = {rr};\n\
{pad}    let xv = a4[(r0 + rr) * a_stride + tile_q + l_col];\n\
{pad}    q{slot} += dot(xv, xv);\n\
{pad}    if (is_hi) {{ a_lds_hi[rr * 32u + col_h] = xv * nw; }} else {{ a_lds_lo[rr * 32u + col_h] = xv * nw; }}\n\
{pad}  }}"
        );
      }
    } else {
      let _ = writeln!(
        out,
        "{pad}  for (var mr = 0u; mr < M_MAX; mr += 2u) {{\n\
{pad}    let rr = mr + l_row;\n\
{pad}    if (rr < m && load_ok) {{\n\
{pad}      let xv = a4[(r0 + rr) * a_stride + tile_q + l_col];\n\
{pad}      if (is_hi) {{ a_lds_hi[rr * 32u + col_h] = xv; }} else {{ a_lds_lo[rr * 32u + col_h] = xv; }}\n\
{pad}    }}\n\
{pad}  }}"
      );
    }
    let _ = writeln!(
      out,
      "{pad}  workgroupBarrier();\n\
{pad}  let j = base + lane;\n\
{pad}  if (j < nj) {{\n\
{pad}    var {w0a}: vec4<f32>; var {w0b}: vec4<f32>;\n\
{pad}    var {w1a}: vec4<f32>; var {w1b}: vec4<f32>;\n\
{pad}    if (WTYPE == 2u) {{\n\
{pad}      let i0 = {base_a} + j;\n\
{pad}      let i1 = {base_b} + j;\n\
{pad}      let sc0 = scale(i0 >> 2u);\n\
{pad}      let sc1 = scale(i1 >> 2u);\n\
{pad}      let wp0 = w2[i0];\n\
{pad}      let wp1 = w2[i1];\n\
{pad}      {w0a} = vec4<f32>(unpack4xI8(wp0.x)) * sc0;\n\
{pad}      {w0b} = vec4<f32>(unpack4xI8(wp0.y)) * sc0;\n\
{pad}      {w1a} = vec4<f32>(unpack4xI8(wp1.x)) * sc1;\n\
{pad}      {w1b} = vec4<f32>(unpack4xI8(wp1.y)) * sc1;\n\
{pad}    }} else {{\n\
{pad}      let ww0 = load_w8({row_a}, j);\n\
{pad}      let ww1 = load_w8({row_b}, j);\n\
{pad}      {w0a} = ww0.a; {w0b} = ww0.b;\n\
{pad}      {w1a} = ww1.a; {w1b} = ww1.b;\n\
{pad}    }}\n\
{pad}    let va0 = a_lds_lo[lane]; let vb0 = a_lds_hi[lane];\n\
{pad}    {acc0}0 += dot({w0a}, va0) + dot({w0b}, vb0);\n\
{pad}    {acc1}0 += dot({w1a}, va0) + dot({w1b}, vb0);"
    );
    for i in 1..8usize {
      let off = i * 32;
      let _ = writeln!(
        out,
        "{pad}    if (M_MAX > {i}u && m > {i}u) {{\n\
{pad}      let va = a_lds_lo[{off}u + lane]; let vb = a_lds_hi[{off}u + lane];\n\
{pad}      {acc0}{i} += dot({w0a}, va) + dot({w0b}, vb);\n\
{pad}      {acc1}{i} += dot({w1a}, va) + dot({w1b}, vb);\n\
{pad}    }}"
      );
    }
    let _ = writeln!(out, "{pad}  }}");
    if trailing_barrier {
      let _ = writeln!(out, "{pad}  workgroupBarrier();");
    } else {
      let _ = writeln!(out, "{pad}  if (base + 32u < nj) {{ workgroupBarrier(); }}");
    }
    let _ = writeln!(out, "{pad}}}");
  };

  if kind == B8Kind::Plain {
    let _ = writeln!(out, "  if (WTYPE >= 2u) {{");
    emit_lds_loop(&mut out, "    ", false);
    let _ = writeln!(
      out,
      "  }} else {{\n\
    let nq = p.k / 4u;\n\
    for (var j = lane; j < nq; j += 32u) {{\n\
      let w0 = load_w4(r0w, j);\n\
      let w1 = load_w4(r1w, j);\n\
      let a0 = a4[r0 * a_stride + j];\n\
      s0_0 += dot(w0, a0); s1_0 += dot(w1, a0);"
    );
    for i in 1..8usize {
      let _ = writeln!(
        out,
        "      if (M_MAX > {i}u && m > {i}u) {{ let av = a4[(r0 + {i}u) * a_stride + j]; s0_{i} += dot(w0, av); s1_{i} += dot(w1, av); }}"
      );
    }
    let _ = writeln!(out, "    }}\n  }}");
  } else {
    emit_lds_loop(&mut out, "  ", true);
  }

  if rms {
    let _ = writeln!(
      out,
      "  let gq0 = group_sum(q0, lid);\n\
  if (lane == 0u) {{ a_lds_lo[0u][grp] = gq0; }}"
    );
    for slot in 1..4usize {
      let guard = slot * 2;
      let _ = writeln!(
        out,
        "  if (M_MAX > {guard}u) {{\n\
    let gq{slot} = group_sum(q{slot}, lid);\n\
    if (lane == 0u) {{ a_lds_lo[{slot}u][grp] = gq{slot}; }}\n\
  }}"
      );
    }
    let _ = writeln!(
      out,
      "  workgroupBarrier();\n\
  let inv_k = 1.0 / f32(p.k);\n\
  if (lid < M_MAX) {{\n\
    let qv = a_lds_lo[lid >> 1u];\n\
    let ss = select(qv.x + qv.y, qv.z + qv.w, (lid & 1u) != 0u);\n\
    a_lds_hi[lid >> 2u][lid & 3u] = inverseSqrt(ss * inv_k + p.alpha);\n\
  }}\n\
  workgroupBarrier();"
    );
  } else {
    let _ = writeln!(out, "  let bv0 = bias[r0w];\n  let bv1 = bias[r1w];");
  }

  const COMPS: [&str; 4] = ["x", "y", "z", "w"];
  for i in 0..8usize {
    let rr = if i == 0 { "r0".to_string() } else { format!("(r0 + {i}u)") };
    let iv_expr = format!("a_lds_hi[{}u].{}", i / 4, COMPS[i % 4]);
    let emit_store = |out: &mut String, pad: &str| match kind {
      B8Kind::Plain => {
        let _ = writeln!(
          out,
          "{pad}let t0 = group_sum(s0_{i}, lid); let t1 = group_sum(s1_{i}, lid);\n\
{pad}if (lane == 0u) {{\n\
{pad}  if (valid0) {{ store_one({rr} * c_stride + row0, t0 + bv0); }}\n\
{pad}  if (valid1) {{ store_one({rr} * c_stride + row1, t1 + bv1); }}\n\
{pad}}}"
        );
      }
      B8Kind::Rms => {
        let _ = writeln!(
          out,
          "{pad}let iv = {iv_expr};\n\
{pad}let t0 = group_sum(s0_{i}, lid) * iv; let t1 = group_sum(s1_{i}, lid) * iv;\n\
{pad}if (lane == 0u) {{\n\
{pad}  if (valid0) {{ c[{rr} * c_stride + row0] = t0; }}\n\
{pad}  if (valid1) {{ c[{rr} * c_stride + row1] = t1; }}\n\
{pad}}}"
        );
      }
      B8Kind::RmsSwiGlu => {
        let _ = writeln!(
          out,
          "{pad}let iv = {iv_expr};\n\
{pad}let t = group_sum(u{i}, lid) * iv; let v = group_sum(g{i}, lid) * iv;\n\
{pad}if (lane == 0u && valid) {{ c[{rr} * p.n + pair] = (v / (1.0 + exp(-v))) * t; }}"
        );
      }
    };
    if i == 0 {
      emit_store(&mut out, "  ");
    } else {
      let _ = writeln!(out, "  if (M_MAX > {i}u && m > {i}u) {{");
      emit_store(&mut out, "    ");
      let _ = writeln!(out, "  }}");
    }
  }
  out.push_str("}\n");
  out
}

pub(crate) fn gemm_fast_source(prelude: &str, stage: FastStage) -> String {
  let entry = match stage {
    FastStage::Packed => FAST_STAGE_PACKED,
    FastStage::F16 => FAST_STAGE_F16,
  };
  assemble(&[prelude], &[GEMM_FAST_BODY, WEIGHTS, ACTIVATIONS, entry])
}

pub(crate) fn decode_source(reduction: Reduction) -> String {
  let red = match reduction {
    Reduction::Portable => DECODE_REDUCE_PORTABLE,
    Reduction::Subgroup => DECODE_REDUCE_SUBGROUP,
  };
  assemble(&[], &[DECODE_BODY, red])
}

pub(crate) fn ops_source(reduction: Reduction) -> String {
  let red = match reduction {
    Reduction::Portable => OPS_REDUCE_PORTABLE,
    Reduction::Subgroup => OPS_REDUCE_SUBGROUP,
  };
  assemble(&[], &[OPS_BODY, red])
}

pub(crate) fn zap_source(reduction: Reduction) -> String {
  let red = match reduction {
    Reduction::Portable => ZAP_REDUCE_PORTABLE,
    Reduction::Subgroup => ZAP_REDUCE_SUBGROUP,
  };
  assemble(&[], &[ZAP_BODY, red])
}

pub(crate) fn cohere_source(reduction: Reduction) -> String {
  let red = match reduction {
    Reduction::Portable => COHERE_REDUCE_PORTABLE,
    Reduction::Subgroup => COHERE_REDUCE_SUBGROUP,
  };
  assemble(&[], &[COHERE_BODY, red])
}

pub(crate) fn qwen35_source(reduction: Reduction) -> String {
  let red = match reduction {
    Reduction::Portable => QWEN35_REDUCE_PORTABLE,
    Reduction::Subgroup => QWEN35_REDUCE_SUBGROUP,
  };
  assemble(&[], &[QWEN35_BODY, red])
}

pub(crate) fn gemma4_source(reduction: Reduction) -> String {
  let red = match reduction {
    Reduction::Portable => GEMMA4_REDUCE_PORTABLE,
    Reduction::Subgroup => GEMMA4_REDUCE_SUBGROUP,
  };
  assemble(&[], &[GEMMA4_BODY, red])
}

pub(crate) fn qwen3_batch_source(reduction: Reduction) -> String {
  let red = match reduction {
    Reduction::Portable => QWEN3_BATCH_REDUCE_PORTABLE,
    Reduction::Subgroup => QWEN3_BATCH_REDUCE_SUBGROUP,
  };
  assemble(&[], &[QWEN3_BATCH_BODY, red])
}

#[cfg(test)]
mod tests {
  use std::collections::BTreeSet;

  use super::*;

  fn top_level_fns(src: &str) -> Vec<&str> {
    let mut names = Vec::new();
    for line in src.lines() {
      let line = line.trim_start();
      if let Some(rest) = line.strip_prefix("fn ")
        && let Some(end) = rest.find('(')
      {
        names.push(rest[..end].trim());
      }
    }
    names
  }

  fn assert_valid_module(label: &str, src: &str) {
    let mut seen = BTreeSet::new();
    for name in top_level_fns(src) {
      assert!(seen.insert(name), "{label}: duplicate fn `{name}`");
    }
    let mut past_directives = false;
    for line in src.lines() {
      let t = line.trim();
      if t.is_empty() || t.starts_with("//") {
        continue;
      }
      if t.starts_with("enable ") {
        assert!(!past_directives, "{label}: enable directive after declaration: {t}");
      } else {
        past_directives = true;
      }
    }
  }

  #[test]
  fn assembled_shaders_have_unique_fns_and_leading_directives() {
    let m8_prelude = concat!(
      "enable f16;\n",
      "enable wgpu_cooperative_matrix;\n",
      "const F: u32 = 8u;\n",
      "alias AM = coop_mat8x8<f16, A>;\n",
      "alias BM = coop_mat8x8<f16, B>;\n",
      "alias CM = coop_mat8x8<f32, C>;\n",
    );
    for st in [WtStaging::F16, WtStaging::F32] {
      for red in [Reduction::Portable, Reduction::Subgroup] {
        for cpu in [false, true] {
          assert_valid_module(&format!("gemm({st:?},{red:?},{cpu})"), &gemm_source(st, red, cpu));
        }
      }
    }
    for stage in [FastStage::Packed, FastStage::F16] {
      let src = gemm_fast_source(m8_prelude, stage);
      assert_valid_module(&format!("gemm_fast({stage:?})"), &src);
      let want = match stage {
        FastStage::Packed => "stage_w_tile(n0, k0, lane);",
        FastStage::F16 => "stage_wf16_tile(n0, k0, lane);",
      };
      assert!(src.contains(want), "missing {want}");
    }
    for red in [Reduction::Portable, Reduction::Subgroup] {
      assert_valid_module(&format!("decode({red:?})"), &decode_source(red));
      assert_valid_module(&format!("ops({red:?})"), &ops_source(red));
      assert_valid_module(&format!("zap({red:?})"), &zap_source(red));
      assert_valid_module(&format!("cohere({red:?})"), &cohere_source(red));
      assert_valid_module(&format!("qwen35({red:?})"), &qwen35_source(red));
      assert_valid_module(&format!("gemma4({red:?})"), &gemma4_source(red));
      assert_valid_module(&format!("qwen3_batch({red:?})"), &qwen3_batch_source(red));
    }
  }

  #[test]
  fn gemm_and_gemm_fast_bodies_share_no_duplicate_helpers() {
    let a: BTreeSet<&str> = top_level_fns(GEMM_BODY).into_iter().collect();
    let b: BTreeSet<&str> = top_level_fns(GEMM_FAST_BODY).into_iter().collect();
    let overlap: Vec<&str> = a.intersection(&b).copied().collect();
    assert_eq!(overlap, vec!["gemm"], "unexpected duplicated helpers: {overlap:?}");
  }

  #[test]
  fn portable_sources_contain_no_subgroup_ops() {
    let ops = ["subgroupAdd(", "subgroupMax(", "subgroupShuffleXor("];
    for (name, src) in [
      ("gemm", gemm_source(WtStaging::F16, Reduction::Portable, false)),
      ("gemm_f32_wt", gemm_source(WtStaging::F32, Reduction::Portable, false)),
      ("gemm_cpu", gemm_source(WtStaging::F16, Reduction::Portable, true)),
      ("decode", decode_source(Reduction::Portable)),
      ("ops", ops_source(Reduction::Portable)),
      ("zap", zap_source(Reduction::Portable)),
      ("cohere", cohere_source(Reduction::Portable)),
      ("qwen35", qwen35_source(Reduction::Portable)),
      ("gemma4", gemma4_source(Reduction::Portable)),
      ("qwen3_batch", qwen3_batch_source(Reduction::Portable)),
    ] {
      for op in ops {
        assert!(!src.contains(op), "portable {name} contains subgroup op `{op}`");
      }
    }
  }
}
