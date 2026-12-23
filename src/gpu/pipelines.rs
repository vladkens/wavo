// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Lock-free on-demand specialization caches for weight-typed GPU pipelines.
//!
//! Replaces eager compilation of all 140 decoder weight variants with `OnceLock`-backed
//! per-weight slots: a loaded model compiles only the `(op, weight)` pipelines it actually
//! dispatches, and warm lookups are a single array index plus atomic acquire load. The fast GEMM's
//! per-weight pipelines are still compiled eagerly when their tier is probed.

use std::sync::OnceLock;

use super::{GemmWeight, Pipeline, WEIGHT_TYPES};

/// Per-`GemmWeight` pipeline slots compiled lazily on first use.
pub(super) struct LazyByWeight([OnceLock<Pipeline>; WEIGHT_TYPES]);

impl LazyByWeight {
  pub(super) const fn new() -> Self {
    Self([const { OnceLock::new() }; WEIGHT_TYPES])
  }

  /// Returns the pipeline for `w`, compiling it once on first request.
  pub(super) fn get_or_init(&self, w: GemmWeight, init: impl FnOnce() -> Pipeline) -> &Pipeline {
    self.0[w as usize].get_or_init(init)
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
  /// The tightest specialization for `rows`, which is 1..=8 because `dispatch_gemv_batch` chunks
  /// `m` in eights; anything above 8 still gets `M8`.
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
  /// Number of distinct `(op, batch ceiling)` specializations.
  pub(super) const COUNT: usize = 14;

  /// This op's slot in [`GemvCache`]'s table; every variant maps to a distinct index below
  /// [`Self::COUNT`].
  const fn index(self) -> usize {
    match self {
      Self::Plain => 0,
      Self::Wide => 1,
      Self::WideRms => 2,
      Self::WideRmsSwiGlu => 3,
      Self::Embed => 4,
      Self::Batch(c) => 5 + c as usize,
      Self::BatchRms(c) => 8 + c as usize,
      Self::BatchRmsSwiGlu(c) => 11 + c as usize,
    }
  }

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
      Self::Plain | Self::Wide | Self::WideRms | Self::WideRmsSwiGlu | Self::Embed => None,
    }
  }
}

/// Lazy specialization cache for `gemm.wgsl`'s decoder entry points. All 5-buffer GEMV ops
/// share one explicit `PipelineLayout` / `BindGroupLayout` so `wgpu-core`'s `Binder` hits its
/// `Arc::ptr_eq` fast path and bind groups stay valid across `BatchCap` / op transitions.
pub(super) struct GemvCache {
  module: wgpu::ShaderModule,
  bgl: wgpu::BindGroupLayout,
  layout: wgpu::PipelineLayout,
  slots: [LazyByWeight; GemvOp::COUNT],
}

impl GemvCache {
  pub(super) fn new(device: &wgpu::Device, module: wgpu::ShaderModule) -> Self {
    let storage = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
      binding,
      visibility: wgpu::ShaderStages::COMPUTE,
      ty: wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only },
        has_dynamic_offset: false,
        min_binding_size: None,
      },
      count: None,
    };
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
      label: Some("gemv_shared_bgl"),
      entries: &[
        storage(0, true),
        storage(1, true),
        storage(2, false),
        storage(3, true),
        storage(4, true),
      ],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
      label: Some("gemv_shared_layout"),
      bind_group_layouts: &[Some(&bgl)],
      immediate_size: 32,
    });
    Self { module, bgl, layout, slots: [const { LazyByWeight::new() }; GemvOp::COUNT] }
  }

  pub(super) fn shared_layout(&self) -> &wgpu::BindGroupLayout {
    &self.bgl
  }

  fn slot(&self, op: GemvOp) -> &LazyByWeight {
    &self.slots[op.index()]
  }

  pub(super) fn get(&self, device: &wgpu::Device, op: GemvOp, w: GemmWeight) -> &Pipeline {
    let cap = op.batch_cap();
    let shared = !matches!(op, GemvOp::Embed);
    let layout = shared.then_some(&self.layout);
    self.slot(op).get_or_init(w, || match cap {
      Some(cap) => super::pipeline_with_layout(
        device,
        &self.module,
        op.entry(),
        &[("WTYPE", w.wtype()), ("M_MAX", cap.max_rows())],
        layout,
      ),
      None => super::pipeline_with_layout(
        device,
        &self.module,
        op.entry(),
        &[("WTYPE", w.wtype())],
        layout,
      ),
    })
  }

  /// Total number of `(op, weight)` pipelines compiled so far (out of 140 possible).
  #[cfg(test)]
  pub(super) fn compiled_count(&self) -> usize {
    self.slots.iter().map(LazyByWeight::compiled_count).sum()
  }
}
