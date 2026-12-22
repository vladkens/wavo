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
  if cpu_tile {
    assemble(&[], &[GEMM_BODY, WEIGHTS, ACTIVATIONS, st, red, GEMM_CPU])
  } else {
    assemble(&[], &[GEMM_BODY, WEIGHTS, ACTIVATIONS, st, red])
  }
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
