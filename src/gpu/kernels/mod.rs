// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Declarative GPU kernel interfaces, fragments, and tier chains built on [`super::kernel`].

use super::kernel::{Candidate, Caps, Facts, Frag, Op, interface, kernels, packed};
use super::{KernelId, shader};

pub(super) static HALF: Frag = Frag { src: shader::HALF, uses: &[] };
pub(super) static HALF_PACK4: Frag = Frag { src: shader::HALF_PACK4, uses: &[] };
pub(super) static LANE_REDUCE8: Frag = Frag { src: shader::LANE_REDUCE8, uses: &[] };
pub(super) static FLASH_SG_TILE: Frag = Frag { src: shader::FLASH_SG_TILE, uses: &[&HALF_PACK4] };
pub(super) static STORE_FP: Frag = Frag { src: shader::STORE_FP, uses: &[] };
pub(super) static PV_OUT: Frag = Frag { src: shader::PV_OUT_STRUCT, uses: &[] };
pub(super) static PV_ACC: Frag =
  Frag { src: include_str!("pv_acc.wgsl"), uses: &[&PV_OUT, &HALF_PACK4, &FLASH_SG_TILE] };
pub(super) static REDUCE256: Frag = Frag { src: include_str!("reduce256.wgsl"), uses: &[] };

packed!(pub(super) Shape("shape") = SHAPE {
  heads: 0..16,
  group: 16..24,
  hd: 24..32,
});

interface! {
  /// Causal grouped-query attention over `decode.wgsl`'s F16 KV cache.
  pub(super) FlashCausal,
  FlashCausalParams {
    rows: u32,
    pos: u32,
    cols: u32,
    stride: u32,
    shape: Shape,
    scale: f32,
    kv_off: u32,
  },
  FlashCausalBind {
    q: read f32,
    kv: read u32,
    o: read_write f32,
  },
}

interface! {
  /// Row-wise in-place softmax over attention scores `[heads][t][t]`.
  pub(super) Softmax,
  SoftmaxParams { t: u32, heads: u32 },
  SoftmaxBind { s: read_write f32 },
}

kernels! {
  /// Tiled subgroup causal GQA flash attention (32×32 tiles, 8 KiB LDS, `head_dim <= 128`).
  FlashCausalKernel = "flash_causal": FlashCausal {
    body: "flash_causal.wgsl",
    uses: [HALF, HALF_PACK4, LANE_REDUCE8, FLASH_SG_TILE, STORE_FP, PV_ACC, SHAPE],
    needs: Caps::SUBGROUP,
    wg: 128,
    axis: (),
    grid: |p| [p.rows.div_ceil(32), p.shape.heads(), 1],
  }
  /// Portable row-wise softmax with shared-memory reduction.
  SoftmaxKernel = "softmax": Softmax {
    body: "softmax.wgsl",
    uses: [REDUCE256],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.t, p.heads, 1],
  }
}

fn flash_causal_fits(f: &Facts) -> std::result::Result<(), &'static str> {
  if f.min_subgroup < 8 || !f.min_subgroup.is_multiple_of(8) {
    return Err("min subgroup size must be a positive multiple of 8");
  }
  if f.max_subgroup > 128 {
    return Err("max subgroup size exceeds workgroup size 128");
  }
  if f.max_lds < 8192 {
    return Err("workgroup storage under 8 KiB");
  }
  Ok(())
}

fn flash_causal_takes(p: &FlashCausalParams) -> bool {
  let hd = p.shape.hd();
  p.rows >= 16 && p.shape.group() > 0 && hd <= 128 && hd.is_multiple_of(8)
}

/// Tier chain for causal GQA flash attention in `Pass::attend_rows_at`.
pub(super) static FLASH_CAUSAL: Op<FlashCausal> = Op(&[Candidate::of::<FlashCausalKernel>(
  Some(KernelId::FlashCausal),
  flash_causal_fits,
  flash_causal_takes,
)]);
