// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Lock-free on-demand specialization caches for weight-typed GPU pipelines.
//!
//! Replaces eager compilation of all 140 decoder weight variants and 20 fast-GEMM variants with
//! `OnceLock`-backed per-weight slots: a loaded model compiles only the `(op, weight)` pipelines
//! it actually dispatches, and warm lookups are a single array index plus atomic acquire load.

use std::sync::OnceLock;

use super::{GemmWeight, Pipeline, WEIGHT_TYPES};

/// Per-`GemmWeight` pipeline slots compiled lazily on first use.
pub(super) struct LazyByWeight([OnceLock<Pipeline>; WEIGHT_TYPES]);

impl LazyByWeight {
  pub(super) const fn new() -> Self {
    Self([const { OnceLock::new() }; WEIGHT_TYPES])
  }

  /// Returns the pipeline for `w`, compiling it once on first request.
  pub(super) fn get_or_init(
    &self,
    w: GemmWeight,
    init: impl FnOnce(GemmWeight) -> Pipeline,
  ) -> &Pipeline {
    self.0[w as usize].get_or_init(|| init(w))
  }

  /// Number of weight specializations compiled so far (for diagnostics and tests).
  #[cfg(test)]
  pub(super) fn compiled_count(&self) -> usize {
    self.0.iter().filter(|slot| slot.get().is_some()).count()
  }
}

/// Compile-time batch-row ceiling for `gemv_b8*` specializations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BatchCap {
  M2 = 0,
  M4 = 1,
  M8 = 2,
}

impl BatchCap {
  pub(super) const fn for_rows(rows: usize) -> Self {
    if rows <= 2 {
      Self::M2
    } else if rows <= 4 {
      Self::M4
    } else {
      Self::M8
    }
  }

  pub(super) const fn max_rows(self) -> f64 {
    match self {
      Self::M2 => 2.0,
      Self::M4 => 4.0,
      Self::M8 => 8.0,
    }
  }
}

/// Logical operation families specialized per `GemmWeight` in `gemm.wgsl`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GemvOp {
  Plain,
  Wide,
  WideRms,
  WideRmsSwiGlu,
  Batch(BatchCap),
  BatchRms(BatchCap),
  BatchRmsSwiGlu(BatchCap),
  Embed,
}

impl GemvOp {
  const fn entry(self) -> &'static str {
    match self {
      Self::Plain => "gemv",
      Self::Wide => "gemv_wide",
      Self::WideRms => "gemv_wide_rms",
      Self::WideRmsSwiGlu => "gemv_wide_rms_swiglu",
      Self::Batch(_) => "gemv_b8",
      Self::BatchRms(_) => "gemv_b8_rms",
      Self::BatchRmsSwiGlu(_) => "gemv_b8_rms_swiglu",
      Self::Embed => "embed",
    }
  }

  const fn batch_cap(self) -> Option<BatchCap> {
    match self {
      Self::Batch(c) | Self::BatchRms(c) | Self::BatchRmsSwiGlu(c) => Some(c),
      _ => None,
    }
  }
}

/// Lazy specialization cache for `gemm.wgsl`'s decoder entry points.
pub(super) struct GemvCache {
  module: wgpu::ShaderModule,
  plain: LazyByWeight,
  wide: LazyByWeight,
  wide_rms: LazyByWeight,
  wide_rms_swiglu: LazyByWeight,
  batch: [LazyByWeight; 3],
  batch_rms: [LazyByWeight; 3],
  batch_rms_swiglu: [LazyByWeight; 3],
  embed: LazyByWeight,
}

impl GemvCache {
  pub(super) fn new(module: wgpu::ShaderModule) -> Self {
    Self {
      module,
      plain: LazyByWeight::new(),
      wide: LazyByWeight::new(),
      wide_rms: LazyByWeight::new(),
      wide_rms_swiglu: LazyByWeight::new(),
      batch: [const { LazyByWeight::new() }; 3],
      batch_rms: [const { LazyByWeight::new() }; 3],
      batch_rms_swiglu: [const { LazyByWeight::new() }; 3],
      embed: LazyByWeight::new(),
    }
  }

  fn slot(&self, op: GemvOp) -> &LazyByWeight {
    match op {
      GemvOp::Plain => &self.plain,
      GemvOp::Wide => &self.wide,
      GemvOp::WideRms => &self.wide_rms,
      GemvOp::WideRmsSwiGlu => &self.wide_rms_swiglu,
      GemvOp::Batch(c) => &self.batch[c as usize],
      GemvOp::BatchRms(c) => &self.batch_rms[c as usize],
      GemvOp::BatchRmsSwiGlu(c) => &self.batch_rms_swiglu[c as usize],
      GemvOp::Embed => &self.embed,
    }
  }

  pub(super) fn get(&self, device: &wgpu::Device, op: GemvOp, w: GemmWeight) -> &Pipeline {
    self.slot(op).get_or_init(w, |w| match op.batch_cap() {
      Some(cap) => super::pipeline(
        device,
        &self.module,
        op.entry(),
        &[("WTYPE", w.wtype()), ("M_MAX", cap.max_rows())],
      ),
      None => super::pipeline(device, &self.module, op.entry(), &[("WTYPE", w.wtype())]),
    })
  }

  /// Total number of `(op, weight)` pipelines compiled so far (out of 140 possible).
  #[cfg(test)]
  pub(super) fn compiled_count(&self) -> usize {
    let single = [&self.plain, &self.wide, &self.wide_rms, &self.wide_rms_swiglu, &self.embed];
    let groups = [&self.batch, &self.batch_rms, &self.batch_rms_swiglu];
    single.iter().map(|s| s.compiled_count()).sum::<usize>()
      + groups.iter().flat_map(|g| g.iter()).map(LazyByWeight::compiled_count).sum::<usize>()
  }
}
