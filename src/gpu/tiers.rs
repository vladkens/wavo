// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use std::sync::OnceLock;

pub(super) use super::formats::GemmWeight;
use super::kernel::{Abi, ActiveOp, Slots};
use super::kernels::{FlashCausal, Softmax, SoftmaxKernel};
use super::pass::{Cohere, Gemma3, Gemma4, Qwen3Batch, Qwen35, Tiger, Zap};
use super::pipelines::{GemvCache, LazyByWeight};
use super::shader::{self, FastStage, Reduction, WtStaging};
use super::{
  Buffer, KernelId, KernelRejection, Linear, Pipeline, RejectionReason, WEIGHT_TYPES, module,
  pipeline,
};
use crate::{Error, Result};

/// Valid `gemm.wgsl` / `gemm_cpu.wgsl` tile geometries (`cols × rows`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PortableTile {
  /// 128 × 64 (`gemm.wgsl`, `ROWS = 64`).
  Rows64,
  /// 128 × 32 (`gemm.wgsl`, `ROWS = 32`), used as the 16×16 tier's small-GEMM fallback.
  Rows32,
  /// 64 × 64 (`gemm_cpu.wgsl`, `gemm64`), used on CPU adapters.
  Cpu,
}

impl PortableTile {
  pub(super) const fn dims(self) -> (u16, u16) {
    match self {
      Self::Rows64 => (128, 64),
      Self::Rows32 => (128, 32),
      Self::Cpu => (64, 64),
    }
  }

  /// Tile geometry for `w`: Q4_K stages half as many columns, so its kernels compile at 64
  /// columns.
  pub(super) const fn dims_for(self, w: GemmWeight) -> (u16, u16) {
    let (cols, rows) = self.dims();
    match (w, self) {
      (GemmWeight::Q4_K, Self::Rows64 | Self::Rows32) => (64, rows),
      _ => (cols, rows),
    }
  }
}

/// Which portable GEMM shader and tile geometry `Portable::new` compiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PortableGemmMode {
  /// `gemm.wgsl` (or `gemm_cpu.wgsl` for [`PortableTile::Cpu`]).
  F32(PortableTile),
  /// `gemm_f16.wgsl` (64 × 64 and 64 × 32 tiles) on non-cooperative GPUs with `SHADER_F16`.
  F16,
}

/// Portable GEMM pipelines: either `gemm.wgsl` (`F32`) or `gemm_f16.wgsl` (`F16`) on
/// non-cooperative GPUs with `SHADER_F16`, compiled lazily per weight type on first use.
pub(super) enum PortableGemm {
  /// `gemm.wgsl` (`gemm` or `gemm64`), all 5 bindings.
  F32 { module: wgpu::ShaderModule, pipes: LazyByWeight, tile: PortableTile },
  /// `gemm_f16.wgsl` (64-column tiles, 4 bindings for F32/F16 and 5 for `Q8_0`), specialized for
  /// 64- and 32-row tiles (or compact `gemm_f16_16k.wgsl` 64×64 with a separate indirect exact
  /// overflow module when `exact` is `Some` on adapters with `< 24 KiB` workgroup storage). Only
  /// the probe pipeline (`rows64` when compact, `rows32` otherwise) compiles upfront.
  F16 {
    module: wgpu::ShaderModule,
    rows64: F16GemmTile,
    rows32: F16GemmTile,
    exact: Option<CompactExact>,
  },
}

/// Separate exact F32 fallback pipelines for compact `gemm_f16_16k.wgsl`.
pub(super) struct CompactExact {
  module: wgpu::ShaderModule,
  pipes: F16WeightPipes,
}

impl CompactExact {
  /// Exact F32 fallback pipelines for compact `gemm_f16_16k.wgsl`.
  fn new(device: &wgpu::Device) -> Self {
    let module = super::module(device, &shader::gemm_f16_compact_exact_source());
    Self { module, pipes: F16WeightPipes::new() }
  }

  pub(super) fn get_or_init(&self, device: &wgpu::Device, w: GemmWeight) -> Option<&Pipeline> {
    let entry = match w {
      GemmWeight::F32 => "exact_f32",
      GemmWeight::F16 => "exact_f16",
      GemmWeight::Q8_0 => "exact_q8",
      _ => return None,
    };
    self.pipes.get_or_init(w, || pipeline(device, &self.module, entry, &[]))
  }

  pub(super) fn probe_pipe(&self) -> Option<&Pipeline> {
    self.pipes.probe_pipe()
  }
}

/// Indirect dispatch args, per-workgroup overflow bitmask, and reset kernel for compact kernels
/// that spill out-of-range workgroups to an indirect exact fallback module.
pub(super) struct OverflowGuard {
  pub(super) ind: Buffer,
  pub(super) bits: Buffer,
  pub(super) reset: Pipeline,
}

impl OverflowGuard {
  /// `u32` words in the overflow bitmask (`4096 * 32 = 131,072` workgroups).
  pub(super) const WORDS: usize = 4096;
  pub(super) const MAX_WGS: usize = Self::WORDS * 32;

  pub(super) fn new(device: &wgpu::Device) -> Self {
    let make = |size, usage| {
      let b = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage,
        mapped_at_creation: true,
      });
      let zeros = vec![0u8; size as usize];
      b.get_mapped_range_mut(..)
        .expect("freshly created buffer is mapped")
        .slice(..)
        .copy_from_slice(&zeros);
      b.unmap();
      b
    };
    let reset_mod = module(device, shader::compact_reset_source());
    Self {
      ind: make(16, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT),
      bits: make((Self::WORDS * 4) as u64, wgpu::BufferUsages::STORAGE),
      reset: pipeline(device, &reset_mod, "reset_ovf", &[]),
    }
  }

  /// Whether `grid` fits inside the bitmask (`<= MAX_WGS` workgroups).
  pub(super) const fn can_track(grid: [usize; 3]) -> bool {
    let Some(xy) = grid[0].checked_mul(grid[1]) else {
      return false;
    };
    let Some(n) = xy.checked_mul(grid[2]) else {
      return false;
    };
    n <= Self::MAX_WGS
  }
}

/// Lazy pipeline slots for the three weight types handled by `gemm_f16*.wgsl`.
struct F16WeightPipes {
  f32: OnceLock<Pipeline>,
  f16: OnceLock<Pipeline>,
  q8: OnceLock<Pipeline>,
}

impl F16WeightPipes {
  const fn new() -> Self {
    Self { f32: OnceLock::new(), f16: OnceLock::new(), q8: OnceLock::new() }
  }

  const fn slot(&self, w: GemmWeight) -> Option<&OnceLock<Pipeline>> {
    match w {
      GemmWeight::F32 => Some(&self.f32),
      GemmWeight::F16 => Some(&self.f16),
      GemmWeight::Q8_0 => Some(&self.q8),
      _ => None,
    }
  }

  fn get_or_init(&self, w: GemmWeight, init: impl FnOnce() -> Pipeline) -> Option<&Pipeline> {
    Some(self.slot(w)?.get_or_init(init))
  }

  fn probe_pipe(&self) -> Option<&Pipeline> {
    self.f16.get()
  }
}

/// `gemm_f16*.wgsl` pipelines for one tile geometry: one lazy slot per weight type it reads.
pub(super) struct F16GemmTile {
  rows: u16,
  pipes: F16WeightPipes,
}

impl F16GemmTile {
  const fn new(rows: u16) -> Self {
    Self { rows, pipes: F16WeightPipes::new() }
  }

  /// The pipeline for `w`, compiling it on first use; `None` for unsupported weight types.
  pub(super) fn get_or_init(
    &self,
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    w: GemmWeight,
  ) -> Option<&Pipeline> {
    self.pipes.get_or_init(w, || {
      let entry = w.f16_entry().expect("gemm_f16 tile weights have an entry");
      pipeline(device, module, entry, &[("ROWS", f64::from(self.rows))])
    })
  }

  /// The precompiled probe pipeline (`F16` only, populated by `compile_f16_gemm`).
  pub(super) fn probe_pipe(&self) -> Option<&Pipeline> {
    self.pipes.probe_pipe()
  }
}

impl PortableGemm {
  /// Picks the portable GEMM pipeline (compiling it on first use), active buffer bindings,
  /// dispatch grid and immediate length (in `u32` words) for `l` × `m`.
  pub(super) fn dispatch<'a>(
    &'a self,
    device: &wgpu::Device,
    l: &Linear,
    m: usize,
    buffers: &'a [&'a Buffer; 5],
  ) -> Option<(&'a Pipeline, &'a [&'a Buffer], [usize; 3], usize)> {
    let ty = l.weight.kind();
    match self {
      Self::F16 { module, rows64, rows32, exact } => {
        let cols = l.n.div_ceil(64);
        let (tile, rows) = if exact.is_some() {
          (rows64, 64)
        } else {
          let (m4, m8) = (m.div_ceil(32), m.div_ceil(64));
          // Prefer 32-row tiles when 64-row tiles leave too few workgroups or pad more rows.
          let use_32 = m8 * cols < 64 || (m <= 224 && m4 * 32 < m8 * 64);
          if use_32 { (rows32, 32) } else { (rows64, 64) }
        };
        let pipe = tile.get_or_init(device, module, ty)?;
        // `gemm_w_f32` and `gemm_w_f16` bind 4 slots; `gemm_q8` binds all 5 (including scales).
        let bind = match ty {
          GemmWeight::Q8_0 => &buffers[..],
          _ => &buffers[..4],
        };
        // `gemm_f16*.wgsl`'s `Params` is 6 words (no `offset` or `src_k`).
        Some((pipe, bind, [cols, m.div_ceil(rows), 1], 6))
      }
      Self::F32 { module, pipes, tile } => {
        let (cols, rows) = tile.dims_for(ty);
        let pipe = pipes.get_or_init(ty, || Portable::compile_f32_pipe(device, module, *tile, ty));
        Some((
          pipe,
          &buffers[..],
          [l.n.div_ceil(usize::from(cols)), m.div_ceil(usize::from(rows)), 1],
          8,
        ))
      }
    }
  }
}

/// Test-only `ops_test.wgsl` kernels, compiled lazily on first test use instead of eagerly in
/// [`Portable::new`].
#[cfg(test)]
pub(super) struct OpsTest {
  pub(super) argmax_rows: Pipeline,
  pub(super) fddt: Pipeline,
  pub(super) fddt4: Pipeline,
  pub(super) add_inplace: Pipeline,
  pub(super) causal_conv2d: Pipeline,
  pub(super) scale_rows: Pipeline,
  pub(super) causal_conv_glu_p1: Pipeline,
  pub(super) causal_conv_glu_p2: Pipeline,
  pub(super) rel_attn_stream: Pipeline,
  pub(super) shift_kv_cache: Pipeline,
}

#[cfg(test)]
impl OpsTest {
  fn compile(device: &wgpu::Device) -> Self {
    let m = module(device, &shader::ops_test_source(Reduction::Portable));
    let k = |entry: &str| pipeline(device, &m, entry, &[]);
    Self {
      argmax_rows: k("argmax_rows"),
      fddt: k("fddt"),
      fddt4: k("fddt4"),
      add_inplace: k("add_inplace"),
      causal_conv2d: k("causal_conv2d"),
      scale_rows: k("scale_rows"),
      causal_conv_glu_p1: k("causal_conv_glu_p1"),
      causal_conv_glu_p2: k("causal_conv_glu_p2"),
      rel_attn_stream: k("rel_attn_stream"),
      shift_kv_cache: k("shift_kv_cache"),
    }
  }
}

/// The portable kernels, which every adapter runs; `Fast` replaces some of them.
pub(super) struct Portable {
  pub(super) gemm: PortableGemm,
  pub(super) layer_norm: Pipeline,
  pub(super) im2col: Pipeline,
  pub(super) conv_glu: Pipeline,
  /// `None` when the adapter's workgroup memory can't hold them (16 KiB GPUs): attention then
  /// keeps the scores in memory, as it already does for wider heads.
  pub(super) flash: Option<Pipeline>,
  pub(super) relative: Option<Pipeline>,
  pub(super) relative_queries: usize,
  pub(super) scores: Pipeline,
  pub(super) softmax_abi: Abi<Softmax>,
  pub(super) softmax: Slots<SoftmaxKernel>,
  pub(super) values: Pipeline,
  pub(super) depthwise: Pipeline,
  pub(super) first_depthwise: Pipeline,
  pub(super) flatten: Pipeline,
  pub(super) rope: Pipeline,
  pub(super) group_norm: Pipeline,
  pub(super) swiglu: Pipeline,
  pub(super) relu: Pipeline,
  pub(super) argmax: Pipeline,
  pub(super) argmax_part: Pipeline,
  pub(super) argmax_merge: Pipeline,
  pub(super) mark: Pipeline,
  pub(super) copy_cols: Pipeline,
  /// Compiled on first use in tests only: test-only `ops_test.wgsl` kernels.
  #[cfg(test)]
  ops_test: OnceLock<OpsTest>,
  /// Retained when `gemm.wgsl` was compiled eagerly; `None` on `PortableGemm::F16` so encoder-only
  /// models skip compiling `gemm.wgsl`.
  pub(super) gemm_module: Option<wgpu::ShaderModule>,
  /// Exponent-preserving `gemm.wgsl` (`wt: array<vec4<f32>, 1024>`), compiled lazily on first use
  /// by a [`Linear`] whose weights are not guaranteed to fit binary16.
  pub(super) gemm_wide: OnceLock<ByWeight<Pipeline>>,
  /// Compiled on first use: only encoder–decoder models need them.
  pub(super) decoder: OnceLock<Decoder>,
  /// Compiled on first use: only GigaAM's Zapformer needs them.
  pub(super) zap: OnceLock<Zap>,
  /// Compiled on first use: only Cohere Transcribe needs them.
  pub(super) cohere: OnceLock<Cohere>,
  /// Compiled on first use: only Qwen3.5 hybrid translation models need them.
  pub(super) qwen35: OnceLock<Qwen35>,
  /// Compiled on first use: only Gemma 3 translation models need them.
  pub(super) gemma3: OnceLock<Gemma3>,
  /// Compiled on first use: batched Qwen3/MOSS decoder kernels.
  pub(super) qwen3_batch: OnceLock<Qwen3Batch>,
  /// Compiled on first use: only Gemma 4 translation models need them.
  pub(super) gemma4: OnceLock<Gemma4>,
  /// Compiled on first use: only DBS-TIGER-DnR separator needs them.
  pub(super) tiger: OnceLock<Tiger>,
}

/// Workgroup storage bytes of the full `128×64` F32-staged `gemm_wide` tile
/// (`576` activation quads + `1024` weight quads, 16 bytes each).
const WIDE_FULL_LDS: u32 = (576 + 1024) * 16;

/// Workgroup storage of `attention.wgsl`'s `flash` (`fq` 8 KiB + `fk` 8 KiB + `fp` 4 KiB + `fx`
/// 1 KiB) and `relative` (`rq` 8 KiB + `rk` 4 KiB + `rr` 8 KiB + `fp` 4 KiB + `fx` 1 KiB).
const FLASH_LDS: u32 = 1024 * 8 + 512 * 16 + 512 * 8 + 256 * 4;
const RELATIVE_LDS: u32 = 512 * 16 + 512 * 8 + 1024 * 8 + 512 * 8 + 256 * 4;
/// Compact `relative_16k.wgsl` (`rr` 1 KiB + `fx` 512 B + `fp` 512 B).
const RELATIVE_16K_LDS: u32 = 128 * 8 + 128 * 4 + 256 * 2;
/// Adapters below this workgroup storage limit run compact 2 KiB `gemm_f16_16k.wgsl` (64×64 only).
const F16_COMPACT_LDS: u32 = 24 * 1024;

/// Tile geometry `(cols, rows)` for `gemm_wide` given the adapter's workgroup storage limit.
/// Adapters below [`WIDE_FULL_LDS`] (e.g. mobile 16 KiB Vulkan parts) drop to `64×32`
/// (`AT = 288, WT = 512`, 12,800 B).
pub(super) const fn wide_tile(tile: PortableTile, max_lds: u32) -> (u16, u16) {
  if max_lds < WIDE_FULL_LDS { (64, 32) } else { tile.dims() }
}

impl Portable {
  pub(super) fn compile_f16_gemm(device: &wgpu::Device) -> CompileResult<PortableGemm> {
    let compact = device.limits().max_compute_workgroup_storage_size < F16_COMPACT_LDS;
    try_compile(device, || {
      let src = if compact { shader::gemm_f16_compact_source() } else { shader::gemm_f16_source() };
      let m = module(device, &src);
      let rows64 = F16GemmTile::new(64);
      let rows32 = F16GemmTile::new(32);
      // Compile only the pipeline `probe_non_coop` dispatches; the others compile on first use.
      let exact = if compact {
        rows64.get_or_init(device, &m, GemmWeight::F16);
        let ex = CompactExact::new(device);
        ex.get_or_init(device, GemmWeight::F16);
        Some(ex)
      } else {
        rows32.get_or_init(device, &m, GemmWeight::F16);
        None
      };
      PortableGemm::F16 { module: m, rows64, rows32, exact }
    })
  }

  fn compile_gemm_tile_pipe(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    cols: u16,
    rows: u16,
    w: GemmWeight,
  ) -> Pipeline {
    // One f16 quad per k-step is `cols * 8` entries; activation stride is 9 quads per row.
    let constants = [
      ("WTYPE", w.wtype()),
      ("ROWS", f64::from(rows)),
      ("COLS", f64::from(cols)),
      ("AT", f64::from(rows * 9)),
      ("WT", f64::from(cols * 8)),
    ];
    pipeline(device, module, "gemm", &constants)
  }

  pub(super) fn compile_f32_pipe(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    tile: PortableTile,
    w: GemmWeight,
  ) -> Pipeline {
    match tile {
      PortableTile::Cpu => pipeline(device, module, "gemm64", &[("WTYPE", w.wtype())]),
      PortableTile::Rows64 | PortableTile::Rows32 => {
        let (cols, rows) = tile.dims_for(w);
        Self::compile_gemm_tile_pipe(device, module, cols, rows, w)
      }
    }
  }

  pub(super) fn compile_f32_gemm(
    device: &wgpu::Device,
    tile: PortableTile,
  ) -> (wgpu::ShaderModule, PortableGemm) {
    let cpu_tile = matches!(tile, PortableTile::Cpu);
    let gemm_module =
      module(device, &shader::gemm_source(WtStaging::F16, Reduction::Portable, cpu_tile));
    let gemm = PortableGemm::F32 { module: gemm_module.clone(), pipes: LazyByWeight::new(), tile };
    (gemm_module, gemm)
  }

  /// Dispatches the exponent-preserving GEMM (`wt` in F32) for weights that may exceed binary16.
  pub(super) fn dispatch_wide<'a>(
    &'a self,
    device: &wgpu::Device,
    l: &Linear,
    m: usize,
    buffers: &'a [&'a Buffer; 5],
  ) -> (&'a Pipeline, &'a [&'a Buffer], [usize; 3]) {
    let ty = l.weight.kind();
    let tile = match &self.gemm {
      // `gemm_cpu.wgsl` already stages weights in F32 (`wt64: array<f32, 2112>`).
      PortableGemm::F32 { module, pipes, tile: PortableTile::Cpu } => {
        let (cols, rows) = PortableTile::Cpu.dims();
        let pipe =
          pipes.get_or_init(ty, || Self::compile_f32_pipe(device, module, PortableTile::Cpu, ty));
        return (
          pipe,
          &buffers[..],
          [l.n.div_ceil(usize::from(cols)), m.div_ceil(usize::from(rows)), 1],
        );
      }
      PortableGemm::F32 { tile, .. } => *tile,
      PortableGemm::F16 { .. } => PortableTile::Rows64,
    };
    let (cols, rows) = wide_tile(tile, device.limits().max_compute_workgroup_storage_size);
    let pipes = self.gemm_wide.get_or_init(|| {
      let m = module(device, &shader::gemm_source(WtStaging::F32, Reduction::Portable, false));
      ByWeight::new(|w| Self::compile_gemm_tile_pipe(device, &m, cols, rows, w))
    });
    (
      pipes.get(ty),
      &buffers[..],
      [l.n.div_ceil(usize::from(cols)), m.div_ceil(usize::from(rows)), 1],
    )
  }

  pub(super) fn new(
    device: &wgpu::Device,
    gemm_mode: PortableGemmMode,
  ) -> Result<(Self, Vec<KernelRejection>)> {
    let max_lds = device.limits().max_compute_workgroup_storage_size;
    let ops = module(device, &shader::ops_source(Reduction::Portable));
    let attention = module(device, &shader::attention_source());
    let spatial = module(device, &shader::spatial_source());
    let mut rejected = Vec::new();
    let (gemm_module, gemm) = match gemm_mode {
      PortableGemmMode::F16 => match Self::compile_f16_gemm(device) {
        Ok(gemm) => (None, gemm),
        Err(reason) => {
          let kernel =
            if max_lds < F16_COMPACT_LDS { KernelId::GemmF16Compact } else { KernelId::GemmF16 };
          rejected.push(KernelRejection::new(kernel, reason));
          let (m, gemm) = Self::compile_f32_gemm(device, PortableTile::Rows64);
          (Some(m), gemm)
        }
      },
      PortableGemmMode::F32(tile) => {
        let (m, gemm) = Self::compile_f32_gemm(device, tile);
        (Some(m), gemm)
      }
    };
    let (relative, relative_queries) = if max_lds >= RELATIVE_LDS {
      (Some(pipeline(device, &attention, "relative", &[])), 32)
    } else if max_lds >= RELATIVE_16K_LDS
      && matches!(gemm, PortableGemm::F16 { exact: Some(_), .. })
    {
      match keep_or_reject(
        compile_pipeline(device, &shader::relative_16k_source(), "relative"),
        KernelId::Relative16k,
        &mut rejected,
      ) {
        Some(p) => (Some(p), 16),
        None => (None, 32),
      }
    } else {
      (None, 32)
    };
    let softmax_abi = Abi::<Softmax>::new(device);
    let softmax = Slots::<SoftmaxKernel>::new();
    if let Err(err) = softmax.get(device, &softmax_abi.layout, ()) {
      return Err(Error::Gpu(format!("portable softmax failed: {err}")));
    }
    Ok((
      Self {
        gemm,
        layer_norm: pipeline(device, &ops, "layer_norm", &[]),
        im2col: pipeline(device, &ops, "im2col", &[]),
        conv_glu: pipeline(device, &ops, "conv_glu", &[]),
        flash: (max_lds >= FLASH_LDS).then(|| pipeline(device, &attention, "flash", &[])),
        relative,
        relative_queries,
        scores: pipeline(device, &attention, "scores", &[]),
        softmax_abi,
        softmax,
        values: pipeline(device, &attention, "values", &[]),
        depthwise: pipeline(device, &spatial, "depthwise", &[]),
        first_depthwise: pipeline(device, &spatial, "first_depthwise", &[]),
        flatten: pipeline(device, &spatial, "flatten", &[]),
        rope: pipeline(device, &ops, "rotary", &[]),
        group_norm: pipeline(device, &ops, "group_norm", &[]),
        swiglu: pipeline(device, &ops, "swiglu", &[]),
        relu: pipeline(device, &ops, "relu", &[]),
        argmax: pipeline(device, &ops, "argmax", &[]),
        argmax_part: pipeline(device, &ops, "argmax_part", &[]),
        argmax_merge: pipeline(device, &ops, "argmax_merge", &[]),
        mark: pipeline(device, &ops, "mark", &[]),
        copy_cols: pipeline(device, &ops, "copy_cols", &[]),
        #[cfg(test)]
        ops_test: OnceLock::new(),
        gemm_module,
        gemm_wide: OnceLock::new(),
        decoder: OnceLock::new(),
        zap: OnceLock::new(),
        cohere: OnceLock::new(),
        qwen35: OnceLock::new(),
        gemma3: OnceLock::new(),
        qwen3_batch: OnceLock::new(),
        gemma4: OnceLock::new(),
        tiger: OnceLock::new(),
      },
      rejected,
    ))
  }

  #[cfg(test)]
  pub(super) fn ops_test(&self, device: &wgpu::Device) -> &OpsTest {
    self.ops_test.get_or_init(|| OpsTest::compile(device))
  }

  /// The flash kernel for heads of `head_dim`, when this adapter's workgroup memory holds it.
  pub(super) fn portable_flash(&self, head_dim: usize, relative: bool) -> Option<&Pipeline> {
    if head_dim > if relative { 128 } else { 64 } || !head_dim.is_multiple_of(4) {
      return None;
    }
    if relative { self.relative.as_ref() } else { self.flash.as_ref() }
  }
}

/// Compiled fast GEMM pipeline pair for one weight type: 4F-row (`short`) and 8F-row (`tall`).
#[derive(Clone)]
pub(super) struct GemmPair {
  pub(super) short: Pipeline,
  pub(super) tall: Pipeline,
}

/// Lazy cache of per-weight fast GEMM pipeline pairs for a cooperative-matrix [`FastTier`].
///
/// Neither `gemm_fast.wgsl` module nor any per-weight pipeline compiles at device load: each
/// weight type compiles and probes once on demand when first uploaded or dispatched.
pub(super) struct FastGemm {
  pub(super) tier: FastTier,
  packed_module: OnceLock<CompileResult<wgpu::ShaderModule>>,
  f16_module: OnceLock<CompileResult<wgpu::ShaderModule>>,
  pairs: ByWeight<OnceLock<Option<GemmPair>>>,
}

impl FastGemm {
  pub(super) fn new(tier: FastTier) -> Self {
    Self {
      tier,
      packed_module: OnceLock::new(),
      f16_module: OnceLock::new(),
      pairs: ByWeight::new(|_| OnceLock::new()),
    }
  }

  pub(super) fn get_or_init(
    &self,
    ty: GemmWeight,
    init: impl FnOnce() -> Option<GemmPair>,
  ) -> Option<&GemmPair> {
    self.pairs.get(ty).get_or_init(init).as_ref()
  }

  /// Returns the cached shader module for `ty`, compiling it once on first request and reporting
  /// a compile error through `on_err` only on the failing compilation.
  pub(super) fn module_for(
    &self,
    device: &wgpu::Device,
    ty: GemmWeight,
    on_err: impl FnOnce(KernelId, RejectionReason),
  ) -> Option<&wgpu::ShaderModule> {
    // Naga 30 lacks width-changing `bitcast<vec2<f16>>(u32)`, so F16 weights use a second typed
    // view (`wf16`) at @binding(3) instead of round-tripping through `unpack2x16float`. WGSL
    // forbids one entry point from statically referencing both bindings at the same slot, so
    // compile a separate module selecting `fast_stage_f16.wgsl` rather than duplicating `fn gemm`.
    let (slot, stage) = match ty {
      GemmWeight::F16 => (&self.f16_module, FastStage::F16),
      _ => (&self.packed_module, FastStage::Packed),
    };
    slot
      .get_or_init(|| {
        let res = try_compile(device, || {
          module(device, &shader::gemm_fast_source(self.tier.gemm_prelude(), stage))
        });
        if let Err(ref reason) = res {
          on_err(KernelId::GemmFast, reason.clone());
        }
        res
      })
      .as_ref()
      .ok()
  }

  /// Compiles the `4F` (`short`) and `8F` (`tall`) cooperative GEMM pipelines for `ty`.
  pub(super) fn compile_pair(
    &self,
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    ty: GemmWeight,
  ) -> CompileResult<GemmPair> {
    let f = self.tier.matrix_size().dim();
    try_compile(device, || {
      let pipe = |rows: u16| {
        let mut constants = vec![("WTYPE", ty.wtype()), ("ROWS", f64::from(rows))];
        constants.extend_from_slice(self.tier.gemm_overrides());
        pipeline(device, shader, "gemm", &constants)
      };
      GemmPair { short: pipe(4 * f), tall: pipe(8 * f) }
    })
  }

  /// Number of fast GEMM pipelines currently kept (2 per initialized weight type).
  #[cfg(test)]
  pub(super) fn compiled_count(&self) -> usize {
    self.pairs.0.iter().filter(|s| s.get().is_some_and(Option::is_some)).count() * 2
  }
}

/// Compiled non-GEMM fast kernels (before their subgroup layout probes).
///
/// With F = 16 only flash attention and relative attention (`relative_f16.wgsl` on packed f16
/// tiles) compile: on an RTX 4060 the fast `LayerNorm` and `conv_glu` were slower. Fast GEMMs
/// live in [`FastGemm`] and compile lazily per weight type.
#[derive(Clone)]
pub(super) struct FastPipelines {
  pub(super) layer_norm: Option<Pipeline>,
  pub(super) conv_glu: Option<Pipeline>,
  pub(super) attention: Option<Pipeline>,
  pub(super) relative: Option<Pipeline>,
  pub(super) relative_error: Option<RejectionReason>,
}

/// Cooperative-matrix tile edge length for fast kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MatrixSize {
  /// 8×8 cooperative matrices (Apple GPUs).
  M8,
  /// 16×16 cooperative matrices (NVIDIA and AMD RADV GPUs).
  M16,
}

impl MatrixSize {
  pub(super) const fn dim(self) -> u16 {
    match self {
      Self::M8 => 8,
      Self::M16 => 16,
    }
  }

  pub(super) const fn attention_tier(self) -> AttentionTier {
    match self {
      Self::M8 => AttentionTier::Matrix8,
      Self::M16 => AttentionTier::Matrix16,
    }
  }
}

/// One entry per [`GemmWeight`], indexed by enum instead of raw ints.
#[derive(Clone)]
pub(super) struct ByWeight<T>([T; WEIGHT_TYPES]);

impl<T> ByWeight<T> {
  pub(super) fn new(f: impl FnMut(GemmWeight) -> T) -> Self {
    Self(GemmWeight::ALL.map(f))
  }

  pub(super) const fn get(&self, w: GemmWeight) -> &T {
    &self.0[w as usize]
  }
}

/// Whether the 16×16 Wave64 cooperative GEMM pairs two row tiles per workgroup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RowTiling {
  Single,
  Paired,
}

/// 16×16 cooperative-matrix subgroup width and GEMM row tiling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Matrix16 {
  /// 32-lane subgroups (NVIDIA Vulkan).
  Wave32,
  /// 64-lane subgroups (AMD RADV Vulkan).
  Wave64(RowTiling),
}

impl Matrix16 {
  pub(super) const fn flash_f16_prelude(self) -> &'static str {
    match self {
      Self::Wave32 => {
        concat!("enable f16;\n", "enable wgpu_cooperative_matrix;\n", "const WG: u32 = 128u;\n")
      }
      Self::Wave64(_) => {
        concat!("enable f16;\n", "enable wgpu_cooperative_matrix;\n", "const WG: u32 = 256u;\n")
      }
    }
  }
}

/// Supported cooperative-matrix tile size and subgroup layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FastTier {
  /// 8×8 cooperative matrices on 32-lane subgroups (Apple GPUs).
  Matrix8,
  /// 16×16 cooperative matrices on 32- or 64-lane subgroups.
  Matrix16(Matrix16),
}

impl FastTier {
  pub(super) const fn matrix_size(self) -> MatrixSize {
    match self {
      Self::Matrix8 => MatrixSize::M8,
      Self::Matrix16(_) => MatrixSize::M16,
    }
  }

  pub(super) const fn wave(self) -> u16 {
    match self {
      Self::Matrix8 | Self::Matrix16(Matrix16::Wave32) => 32,
      Self::Matrix16(Matrix16::Wave64(_)) => 64,
    }
  }

  pub(super) const fn gemm_prelude(self) -> &'static str {
    match self {
      Self::Matrix8 => concat!(
        "enable f16;\n",
        "enable wgpu_cooperative_matrix;\n",
        "const F: u32 = 8u;\n",
        "alias AM = coop_mat8x8<f16, A>;\n",
        "alias BM = coop_mat8x8<f16, B>;\n",
        "alias CM = coop_mat8x8<f32, C>;\n",
      ),
      Self::Matrix16(_) => concat!(
        "enable f16;\n",
        "enable wgpu_cooperative_matrix;\n",
        "const F: u32 = 16u;\n",
        "alias AM = coop_mat16x16<f16, A>;\n",
        "alias BM = coop_mat16x16<f16, B>;\n",
        "alias CM = coop_mat16x16<f32, C>;\n",
      ),
    }
  }

  pub(super) const fn gemm_overrides(self) -> &'static [(&'static str, f64)] {
    match self {
      Self::Matrix8 | Self::Matrix16(Matrix16::Wave32) => &[],
      Self::Matrix16(Matrix16::Wave64(RowTiling::Single)) => &[("WG", 256.0), ("KS", 32.0)],
      Self::Matrix16(Matrix16::Wave64(RowTiling::Paired)) => {
        &[("WG", 256.0), ("KS", 32.0), ("PAIR_ROWS", 1.0)]
      }
    }
  }
}

/// Result of compiling or probing a GPU kernel/tier, carrying a typed [`RejectionReason`].
pub(super) type CompileResult<T> = std::result::Result<T, RejectionReason>;

/// Keeps `Ok(value)` or pushes a [`KernelRejection`] onto `rejected` and returns `None`.
pub(super) fn keep_or_reject<T>(
  result: CompileResult<T>,
  kernel: KernelId,
  rejected: &mut Vec<KernelRejection>,
) -> Option<T> {
  match result {
    Ok(v) => Some(v),
    Err(reason) => {
      rejected.push(KernelRejection::new(kernel, reason));
      None
    }
  }
}

/// Runs `build` inside wgpu's per-thread internal and validation error scopes; returns
/// [`RejectionReason::Compile`] with joined error text if any error fired.
pub(super) fn try_compile<T>(device: &wgpu::Device, build: impl FnOnce() -> T) -> CompileResult<T> {
  // Error scopes are per thread and pop in LIFO order.
  let scopes = [wgpu::ErrorFilter::Internal, wgpu::ErrorFilter::Validation]
    .map(|f| device.push_error_scope(f));
  let out = build();
  let errors: Vec<String> = scopes
    .into_iter()
    .rev()
    .filter_map(|s| pollster::block_on(s.pop()))
    .map(|e| {
      let msg = e.to_string();
      let trimmed = msg.trim();
      if trimmed.is_empty() { format!("{e:?}") } else { trimmed.to_owned() }
    })
    .collect();
  if errors.is_empty() { Ok(out) } else { Err(RejectionReason::Compile(errors.join("; "))) }
}

/// Compiles the non-GEMM fast kernels for `tier`; fast GEMMs compile lazily per weight type via
/// [`FastGemm`]. Returns the error text if the core cooperative kernels fail.
pub(super) fn compile_fast(device: &wgpu::Device, tier: FastTier) -> CompileResult<FastPipelines> {
  let mut fast = try_compile(device, || {
    let (layer_norm, conv_glu, attention, relative) = match tier {
      FastTier::Matrix8 => {
        let ops = module(device, &shader::ops_fast_source());
        let relative = module(device, &shader::attention_fast_source());
        let flash = module(device, &shader::flash_coop8_source());
        (
          Some(pipeline(device, &ops, "layer_norm", &[])),
          Some(pipeline(device, &ops, "conv_glu", &[])),
          Some(pipeline(device, &flash, "flash", &[])),
          Some(pipeline(device, &relative, "attention", &[])),
        )
      }
      FastTier::Matrix16(m16) => {
        let source = shader::flash_f16_source(m16.flash_f16_prelude());
        let flash = module(device, &source);
        (None, None, Some(pipeline(device, &flash, "flash", &[])), None)
      }
    };
    FastPipelines { layer_norm, conv_glu, attention, relative, relative_error: None }
  })?;
  if matches!(tier, FastTier::Matrix16(_)) {
    // Isolated error scope so a `relative_f16` failure never disables `gemm_fast` / `flash_f16`.
    match compile_pipeline(device, &shader::relative_f16_source(), "relative") {
      Ok(pipe) => fast.relative = Some(pipe),
      Err(reason) => fast.relative_error = Some(reason),
    }
  }
  Ok(fast)
}

/// Compiles a single WGSL entry point inside error scopes; returns the error text if validation
/// or compilation fails.
pub(super) fn compile_pipeline(
  device: &wgpu::Device,
  source: &str,
  entry: &str,
) -> CompileResult<Pipeline> {
  try_compile(device, || {
    let shader = module(device, source);
    pipeline(device, &shader, entry, &[])
  })
}

/// Kernels for one decoder token: `gemv` and `embed` per weight type, `attend`, `combine`, `pack`
/// and, with the fast tier, a LayerNorm of one row. With the fast tier their reductions are
/// subgroup.wgsl's.
pub(super) struct Decoder {
  pub(super) layer_norm: Option<Pipeline>,
  pub(super) gemvs: GemvCache,
  pub(super) attend: Pipeline,
  pub(super) combine: Pipeline,
  pub(super) flash_causal: Option<ActiveOp<FlashCausal>>,
  pub(super) pack: Pipeline,
}

/// Which fast attention kernel family a probed pipeline belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AttentionTier {
  /// Non-cooperative subgroup fast attention (`flash_sg.wgsl` / `relative_f16.wgsl`).
  Subgroup,
  /// 8×8 cooperative matrices (Apple: `flash.wgsl` / `attention_fast.wgsl`).
  Matrix8,
  /// 16×16 cooperative matrices (NVIDIA / RADV Wave64: `flash_f16.wgsl` / `relative_f16.wgsl`).
  Matrix16,
}

impl AttentionTier {
  /// Whether this tier supports `head_dim` for standard (`relative == false`) or relative
  /// attention.
  pub(super) const fn supports(self, head_dim: usize, relative: bool) -> bool {
    match (self, relative) {
      // Apple's kernel takes wider heads in blocks of 64 v columns.
      (Self::Matrix8, false) => {
        head_dim >= 32
          && (head_dim.is_multiple_of(32) || (head_dim <= 64 && head_dim.is_multiple_of(4)))
      }
      (Self::Matrix8, true) => head_dim >= 8 && head_dim <= 128 && head_dim.is_multiple_of(8),
      (Self::Matrix16 | Self::Subgroup, false) => {
        head_dim >= 4 && head_dim <= 64 && head_dim.is_multiple_of(4)
      }
      (Self::Matrix16 | Self::Subgroup, true) => {
        head_dim >= 4 && head_dim <= 128 && head_dim.is_multiple_of(4)
      }
    }
  }

  /// Queries processed per workgroup by this tier's fast kernel.
  pub(super) const fn queries(self, relative: bool) -> usize {
    match (self, relative) {
      (Self::Subgroup, _) | (Self::Matrix16, true) => 32,
      (Self::Matrix8 | Self::Matrix16, false) => 64,
      (Self::Matrix8, true) => 16,
    }
  }

  /// Whether this tier packs K/V tiles in f16 (wider tolerance in unit tests).
  #[cfg(test)]
  pub(super) const fn packs_f16(self) -> bool {
    match self {
      Self::Matrix8 => false,
      Self::Matrix16 | Self::Subgroup => true,
    }
  }
}

/// Dispatch shape for one subgroup-layout probe inside [`Gpu::run_probes`].
pub(super) struct ProbeSpec<'a> {
  pub(super) pipeline: Option<&'a Pipeline>,
  pub(super) bindings: usize,
  pub(super) output: usize,
  pub(super) params: usize,
}

impl<'a> ProbeSpec<'a> {
  pub(super) const GEMM_PARAMS: usize = 8;
  pub(super) const CONV_GLU_PARAMS: usize = 6;
  pub(super) const FLASH_PARAMS: usize = 7;
  pub(super) const RELATIVE_PARAMS: usize = 8;

  pub(super) const fn gemm(pipeline: &'a Pipeline) -> Self {
    Self { pipeline: Some(pipeline), bindings: 5, output: 2, params: Self::GEMM_PARAMS }
  }

  pub(super) const fn layer_norm(pipeline: Option<&'a Pipeline>) -> Self {
    Self { pipeline, bindings: 6, output: 3, params: 4 }
  }

  pub(super) const fn conv_glu(pipeline: Option<&'a Pipeline>) -> Self {
    Self { pipeline, bindings: 6, output: 5, params: Self::CONV_GLU_PARAMS }
  }

  pub(super) const fn flash(pipeline: Option<&'a Pipeline>) -> Self {
    Self { pipeline, bindings: 3, output: 2, params: Self::FLASH_PARAMS }
  }

  pub(super) const fn relative(pipeline: Option<&'a Pipeline>) -> Self {
    Self { pipeline, bindings: 4, output: 3, params: Self::RELATIVE_PARAMS }
  }
}

#[derive(Default)]
pub(super) struct Fast {
  /// Active cooperative-matrix tier after its upfront subgroup-layout probe passed.
  pub(super) tier: Option<FastTier>,
  /// Lazy per-weight fast GEMM cache; `None` when no cooperative tier is active or when
  /// `MetalGemm::Tensor` passed its probe on Apple M5+.
  pub(super) gemm: Option<FastGemm>,
  pub(super) layer_norm: Option<Pipeline>,
  pub(super) conv_glu: Option<Pipeline>,
  /// Flash attention paired with its tier: `flash.wgsl` (`Matrix8`, `head_dim` 32..=64 or multiple
  /// of 32), `flash_f16.wgsl` (`Matrix16`, `head_dim` ≤ 64), or `flash_sg.wgsl` (`Subgroup`,
  /// `head_dim` ≤ 64), all in steps of 4.
  pub(super) attention: Option<(AttentionTier, Pipeline)>,
  /// Flash attention with relative positions paired with its tier: `attention_fast.wgsl`
  /// (`Matrix8`, `head_dim` 8..=128 in steps of 8) or `relative_f16.wgsl` (`Matrix16`/`Subgroup`,
  /// `head_dim` ≤ 128 in steps of 4).
  pub(super) relative: Option<(AttentionTier, Pipeline)>,
  /// Metal passthrough GEMM (tensor or simdgroup) replacing the 8×8 cooperative one.
  pub(super) metal_gemm: Option<MetalGemm>,
  /// Subgroup `rel_attn_stream_sg` pipeline for `head_dim = 128` after its alignment probe.
  #[cfg(test)]
  pub(super) rel_attn_stream: Option<Pipeline>,
  /// `ops_source(Reduction::Subgroup)` LayerNorm and LayerNorm-mode `conv_glu` on non-cooperative
  /// subgroup-capable GPUs (`subgroups[0] >= 32`).
  pub(super) layer_norm_sg: Option<Pipeline>,
  pub(super) conv_glu_ln_sg: Option<Pipeline>,
}

impl Fast {
  pub(super) const fn has_tensor(&self) -> bool {
    matches!(self.metal_gemm, Some(MetalGemm::Tensor(_)))
  }
}

/// Metal passthrough GEMM replacing the 8×8 cooperative one on Apple GPUs.
pub(super) enum MetalGemm {
  /// The GEMM on the Metal 4 tensor API, in place of the 8×8 one at any size.
  Tensor(TensorGemm),
  /// `gemm_simd.metal` per weight type, in place of the 8×8 one on Apple GPUs without the tensor
  /// API.
  Simd(ByWeight<Pipeline>),
}

/// `gemm_tensor.metal`: `cast` and per weight type the GEMM.
pub(super) struct TensorGemm {
  pub(super) cast: Pipeline,
  pub(super) gemm: ByWeight<Pipeline>,
}

#[cfg(test)]
mod probe_tests {
  use super::ProbeSpec;

  fn params_fields(wgsl: &str) -> usize {
    let start = wgsl.find("struct Params {").expect("Params struct present");
    let body = &wgsl[start..];
    let body = &body[..body.find('}').expect("Params struct closes")];
    body.lines().filter(|l| l.contains(':') && !l.trim_start().starts_with("//")).count()
  }

  #[test]
  fn probe_param_counts_match_shader_structs() {
    use super::super::shader::{self, FastStage};
    use super::{FastTier, Matrix16};

    assert_eq!(
      ProbeSpec::GEMM_PARAMS,
      params_fields(&shader::gemm_fast_source(FastTier::Matrix8.gemm_prelude(), FastStage::Packed))
    );
    assert_eq!(ProbeSpec::CONV_GLU_PARAMS, params_fields(&shader::ops_fast_source()));
    assert_eq!(ProbeSpec::FLASH_PARAMS, params_fields(&shader::flash_coop8_source()));
    assert_eq!(
      ProbeSpec::FLASH_PARAMS,
      params_fields(&shader::flash_f16_source(Matrix16::Wave32.flash_f16_prelude()))
    );
    assert_eq!(ProbeSpec::FLASH_PARAMS, params_fields(&shader::flash_sg_source()));
    assert_eq!(ProbeSpec::FLASH_PARAMS, params_fields(&shader::relative_16k_source()));
    assert_eq!(ProbeSpec::RELATIVE_PARAMS, params_fields(&shader::attention_fast_source()));
    assert_eq!(ProbeSpec::RELATIVE_PARAMS, params_fields(&shader::relative_f16_source()));
    assert_eq!(ProbeSpec::RELATIVE_PARAMS, params_fields(&shader::attention_source()));
  }
}
