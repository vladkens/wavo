// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use std::sync::OnceLock;

pub(super) use super::formats::GemmWeight;
use super::pass::{Cohere, Gemma3, Gemma4, Qwen3Batch, Qwen35, Zap};
use super::pipelines::GemvCache;
use super::shader::{self, FastStage, Reduction, WtStaging};
use super::{Buffer, Linear, Pipeline, WEIGHT_TYPES, module, pipeline};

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
/// non-cooperative GPUs with `SHADER_F16`.
pub(super) enum PortableGemm {
  /// `gemm.wgsl` (`gemm` or `gemm64`), all 5 bindings.
  F32 { pipes: ByWeight<Pipeline>, tile: PortableTile },
  /// `gemm_f16.wgsl` (64-column tiles, 4 bindings for F32/F16 and 5 for `Q8_0`), specialized for
  /// 64- and 32-row tiles.
  F16 { rows64: F16GemmTile, rows32: F16GemmTile },
}

/// `gemm_f16.wgsl` pipelines for one tile geometry: one per weight type it reads.
pub(super) struct F16GemmTile {
  f32: Pipeline,
  f16: Pipeline,
  q8: Pipeline,
}

impl F16GemmTile {
  /// The pipeline for `w`; `None` for weight types `gemm_f16.wgsl` doesn't read.
  pub(super) const fn get(&self, w: GemmWeight) -> Option<&Pipeline> {
    match w {
      GemmWeight::F32 => Some(&self.f32),
      GemmWeight::F16 => Some(&self.f16),
      GemmWeight::Q8_0 => Some(&self.q8),
      _ => None,
    }
  }
}

impl PortableGemm {
  /// Picks the portable GEMM pipeline, active buffer bindings, dispatch grid and immediate length
  /// (in `u32` words) for `l` × `m`.
  pub(super) fn dispatch<'a>(
    &'a self,
    l: &Linear,
    m: usize,
    buffers: &'a [&'a Buffer; 5],
  ) -> Option<(&'a Pipeline, &'a [&'a Buffer], [usize; 3], usize)> {
    let ty = l.weight.kind();
    match self {
      Self::F16 { rows64, rows32 } => {
        let cols = l.n.div_ceil(64);
        let (m4, m8) = (m.div_ceil(32), m.div_ceil(64));
        // Prefer 32-row tiles when 64-row tiles leave too few workgroups or pad more rows.
        let use_32 = m8 * cols < 64 || (m <= 224 && m4 * 32 < m8 * 64);
        let (tile, rows) = if use_32 { (rows32, 32) } else { (rows64, 64) };
        let pipe = tile.get(ty)?;
        // `gemm_w_f32` and `gemm_w_f16` bind 4 slots; `gemm_q8` binds all 5 (including scales).
        let bind = match ty {
          GemmWeight::Q8_0 => &buffers[..],
          _ => &buffers[..4],
        };
        // `gemm_f16.wgsl`'s `Params` is 6 words (no `offset` or `src_k`).
        Some((pipe, bind, [cols, m.div_ceil(rows), 1], 6))
      }
      Self::F32 { pipes, tile } => {
        let (cols, rows) = tile.dims_for(ty);
        Some((
          pipes.get(ty),
          &buffers[..],
          [l.n.div_ceil(usize::from(cols)), m.div_ceil(usize::from(rows)), 1],
          8,
        ))
      }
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
  pub(super) scores: Pipeline,
  pub(super) softmax: Pipeline,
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
}

/// Workgroup storage bytes of the full `128×64` F32-staged `gemm_wide` tile
/// (`576` activation quads + `1024` weight quads, 16 bytes each).
const WIDE_FULL_LDS: u32 = (576 + 1024) * 16;

/// Workgroup storage of `attention.wgsl`'s `flash` (`fq` 8 KiB + `fk` 8 KiB + `fp` 4 KiB + `fx`
/// 1 KiB) and `relative` (`rq` 8 KiB + `rk` 4 KiB + `rr` 8 KiB + `fp` 4 KiB + `fx` 1 KiB).
const FLASH_LDS: u32 = 1024 * 8 + 512 * 16 + 512 * 8 + 256 * 4;
const RELATIVE_LDS: u32 = 512 * 16 + 512 * 8 + 1024 * 8 + 512 * 8 + 256 * 4;

/// Tile geometry `(cols, rows)` for `gemm_wide` given the adapter's workgroup storage limit.
/// Adapters below [`WIDE_FULL_LDS`] (e.g. mobile 16 KiB Vulkan parts) drop to `64×32`
/// (`AT = 288, WT = 512`, 12,800 B).
pub(super) const fn wide_tile(tile: PortableTile, max_lds: u32) -> (u16, u16) {
  if max_lds < WIDE_FULL_LDS { (64, 32) } else { tile.dims() }
}

impl Portable {
  pub(super) fn compile_f16_gemm(device: &wgpu::Device) -> Option<PortableGemm> {
    try_compile(device, || {
      let m = module(device, include_str!("gemm_f16.wgsl"));
      let tile = |rows: u16| {
        let compile = |w: GemmWeight| {
          let entry = w.f16_entry().expect("gemm_f16 tile weights have an entry");
          pipeline(device, &m, entry, &[("ROWS", f64::from(rows))])
        };
        F16GemmTile {
          f32: compile(GemmWeight::F32),
          f16: compile(GemmWeight::F16),
          q8: compile(GemmWeight::Q8_0),
        }
      };
      PortableGemm::F16 { rows64: tile(64), rows32: tile(32) }
    })
  }

  pub(super) fn compile_f32_gemm(
    device: &wgpu::Device,
    tile: PortableTile,
  ) -> (wgpu::ShaderModule, PortableGemm) {
    let gemm_module = match tile {
      PortableTile::Cpu => {
        module(device, &shader::gemm_source(WtStaging::F16, Reduction::Portable, true))
      }
      PortableTile::Rows64 | PortableTile::Rows32 => {
        module(device, &shader::gemm_source(WtStaging::F16, Reduction::Portable, false))
      }
    };
    let pipes = match tile {
      PortableTile::Cpu => {
        ByWeight::new(|w| pipeline(device, &gemm_module, "gemm64", &[("WTYPE", w.wtype())]))
      }
      PortableTile::Rows64 | PortableTile::Rows32 => {
        ByWeight::new(|w| {
          let (cols, rows) = tile.dims_for(w);
          // One f16 quad per k-step is `cols * 8` entries; activation stride is 9 quads per row.
          let constants = [
            ("WTYPE", w.wtype()),
            ("ROWS", f64::from(rows)),
            ("COLS", f64::from(cols)),
            ("AT", f64::from(rows * 9)),
            ("WT", f64::from(cols * 8)),
          ];
          pipeline(device, &gemm_module, "gemm", &constants)
        })
      }
    };
    (gemm_module, PortableGemm::F32 { pipes, tile })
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
      PortableGemm::F32 { pipes, tile: PortableTile::Cpu } => {
        let (cols, rows) = PortableTile::Cpu.dims();
        return (
          pipes.get(ty),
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
      ByWeight::new(|w| {
        let constants = [
          ("WTYPE", w.wtype()),
          ("ROWS", f64::from(rows)),
          ("COLS", f64::from(cols)),
          ("AT", f64::from(rows * 9)),
          ("WT", f64::from(cols * 8)),
        ];
        pipeline(device, &m, "gemm", &constants)
      })
    });
    (
      pipes.get(ty),
      &buffers[..],
      [l.n.div_ceil(usize::from(cols)), m.div_ceil(usize::from(rows)), 1],
    )
  }

  pub(super) fn new(device: &wgpu::Device, gemm_mode: PortableGemmMode) -> Self {
    let max_lds = device.limits().max_compute_workgroup_storage_size;
    let ops = module(device, &shader::ops_source(Reduction::Portable));
    let attention = module(device, include_str!("attention.wgsl"));
    let spatial = module(device, include_str!("spatial.wgsl"));
    let (gemm_module, gemm) = match gemm_mode {
      PortableGemmMode::F16 => match Self::compile_f16_gemm(device) {
        Some(gemm) => (None, gemm),
        None => {
          let (m, gemm) = Self::compile_f32_gemm(device, PortableTile::Rows64);
          (Some(m), gemm)
        }
      },
      PortableGemmMode::F32(tile) => {
        let (m, gemm) = Self::compile_f32_gemm(device, tile);
        (Some(m), gemm)
      }
    };
    Self {
      gemm,
      layer_norm: pipeline(device, &ops, "layer_norm", &[]),
      im2col: pipeline(device, &ops, "im2col", &[]),
      conv_glu: pipeline(device, &ops, "conv_glu", &[]),
      flash: (max_lds >= FLASH_LDS).then(|| pipeline(device, &attention, "flash", &[])),
      relative: (max_lds >= RELATIVE_LDS).then(|| pipeline(device, &attention, "relative", &[])),
      scores: pipeline(device, &attention, "scores", &[]),
      softmax: pipeline(device, &ops, "softmax", &[]),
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
      gemm_module,
      gemm_wide: OnceLock::new(),
      decoder: OnceLock::new(),
      zap: OnceLock::new(),
      cohere: OnceLock::new(),
      qwen35: OnceLock::new(),
      gemma3: OnceLock::new(),
      qwen3_batch: OnceLock::new(),
      gemma4: OnceLock::new(),
    }
  }

  /// The flash kernel for heads of `head_dim`, when this adapter's workgroup memory holds it.
  pub(super) fn portable_flash(&self, head_dim: usize, relative: bool) -> Option<&Pipeline> {
    if head_dim > if relative { 128 } else { 64 } || !head_dim.is_multiple_of(4) {
      return None;
    }
    if relative { self.relative.as_ref() } else { self.flash.as_ref() }
  }
}

/// Compiled fast GEMM pipelines: 4F-row (`short`) and 8F-row (`tall`) tiles per weight type.
#[derive(Clone)]
pub(super) struct FastGemm {
  pub(super) size: MatrixSize,
  pub(super) short: ByWeight<Pipeline>,
  pub(super) tall: ByWeight<Pipeline>,
}

/// Compiled fast kernels (before their subgroup layout probes).
///
/// With F = 16 only the GEMM, flash attention, and relative attention (`relative_f16.wgsl` on
/// packed f16 tiles) compile: on an RTX 4060 the fast `LayerNorm` and `conv_glu` were slower.
#[derive(Clone)]
pub(super) struct FastPipelines {
  pub(super) gemm: FastGemm,
  pub(super) layer_norm: Option<Pipeline>,
  pub(super) conv_glu: Option<Pipeline>,
  pub(super) attention: Option<Pipeline>,
  pub(super) relative: Option<Pipeline>,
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

  #[cfg(test)]
  pub(super) const fn get_mut(&mut self, w: GemmWeight) -> &mut T {
    &mut self.0[w as usize]
  }

  pub(super) fn each_ref(&self) -> [&T; WEIGHT_TYPES] {
    self.0.each_ref()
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

/// Runs `build` inside wgpu's per-thread internal and validation error scopes; returns `None` if
/// any error fired.
pub(super) fn try_compile<T>(device: &wgpu::Device, build: impl FnOnce() -> T) -> Option<T> {
  // Error scopes are per thread and pop in LIFO order.
  let scopes = [wgpu::ErrorFilter::Internal, wgpu::ErrorFilter::Validation]
    .map(|f| device.push_error_scope(f));
  let out = build();
  let errors = scopes.into_iter().rev().filter_map(|s| pollster::block_on(s.pop())).count();
  (errors == 0).then_some(out)
}

/// Compiles the fast kernels for `tier`; `None` if the core cooperative kernels fail.
pub(super) fn compile_fast(device: &wgpu::Device, tier: FastTier) -> Option<FastPipelines> {
  let mut fast = try_compile(device, || {
    let size = tier.matrix_size();
    let f = size.dim();
    let packed_module =
      module(device, &shader::gemm_fast_source(tier.gemm_prelude(), FastStage::Packed));
    // Naga 30 lacks width-changing `bitcast<vec2<f16>>(u32)`, so F16 weights use a second typed
    // view (`wf16`) at @binding(3) instead of round-tripping through `unpack2x16float`. WGSL
    // forbids one entry point from statically referencing both bindings at the same slot, so
    // compile a separate module selecting `fast_stage_f16.wgsl` rather than duplicating `fn gemm`.
    let f16_module = module(device, &shader::gemm_fast_source(tier.gemm_prelude(), FastStage::F16));
    let compile_row = |rows: u16| {
      ByWeight::new(|ty| {
        let shader = match ty {
          GemmWeight::F16 => &f16_module,
          _ => &packed_module,
        };
        let mut constants = vec![("WTYPE", ty.wtype()), ("ROWS", f64::from(rows))];
        constants.extend_from_slice(tier.gemm_overrides());
        pipeline(device, shader, "gemm", &constants)
      })
    };
    let gemm = FastGemm { size, short: compile_row(4 * f), tall: compile_row(8 * f) };
    let (layer_norm, conv_glu, attention, relative) = match tier {
      FastTier::Matrix8 => {
        let ops = module(device, include_str!("ops_fast.wgsl"));
        let relative = module(device, include_str!("attention_fast.wgsl"));
        let flash = module(device, include_str!("flash.wgsl"));
        (
          Some(pipeline(device, &ops, "layer_norm", &[])),
          Some(pipeline(device, &ops, "conv_glu", &[])),
          Some(pipeline(device, &flash, "flash", &[])),
          Some(pipeline(device, &relative, "attention", &[])),
        )
      }
      FastTier::Matrix16(m16) => {
        let source = format!("{}{}", m16.flash_f16_prelude(), include_str!("flash_f16.wgsl"));
        let flash = module(device, &source);
        (None, None, Some(pipeline(device, &flash, "flash", &[])), None)
      }
    };
    FastPipelines { gemm, layer_norm, conv_glu, attention, relative }
  })?;
  if matches!(tier, FastTier::Matrix16(_)) {
    // Isolated error scope so a `relative_f16` failure never disables `gemm_fast` / `flash_f16`.
    fast.relative = compile_pipeline(device, include_str!("relative_f16.wgsl"), "relative");
  }
  Some(fast)
}

/// Compiles a single WGSL entry point inside error scopes; `None` if validation or compilation
/// fails.
pub(super) fn compile_pipeline(
  device: &wgpu::Device,
  source: &str,
  entry: &str,
) -> Option<Pipeline> {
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
  pub(super) flash_causal: Option<Pipeline>,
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
  /// Kept fast GEMM pipelines paired with their cooperative-matrix tile size.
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
    assert_eq!(ProbeSpec::GEMM_PARAMS, params_fields(include_str!("gemm_fast.wgsl")));
    assert_eq!(ProbeSpec::CONV_GLU_PARAMS, params_fields(include_str!("ops_fast.wgsl")));
    assert_eq!(ProbeSpec::FLASH_PARAMS, params_fields(include_str!("flash.wgsl")));
    assert_eq!(ProbeSpec::RELATIVE_PARAMS, params_fields(include_str!("attention_fast.wgsl")));
  }
}
