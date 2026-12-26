// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Qwen3.5 hybrid Gated DeltaNet + gated full-attention kernel interfaces, shared fragments,
//! packed bit-fields, and lazy pipeline slots.

use super::{
  ACTIVATIONS, ATTEND_KEYS_CONST, HALF, KV_DOT_K_T, KV_V_ACC, Q35ArgmaxBMergeKernel,
  Q35ArgmaxBPartKernel, Q35AttendGatedBKernel, Q35AttendGatedBSgKernel, Q35AttendGatedKernel,
  Q35AttendGatedSgKernel, Q35AttnPrepBKernel, Q35AttnPrepBSgKernel, Q35AttnPrepKernel,
  Q35AttnPrepSgKernel, Q35CombineGatedBKernel, Q35CombineGatedBSgKernel, Q35CombineGatedKernel,
  Q35CombineGatedSgKernel, Q35ConvSiluBKernel, Q35ConvSiluKernel, Q35CopyU32Kernel,
  Q35GdnPrepKernel, Q35GdnPrepSgKernel, Q35GdnRecurBKernel, Q35GdnRecurBSgKernel,
  Q35GdnRecurKernel, Q35GdnRecurSgKernel, Q35IncPosKernel, Q35NormGatedKernel,
  Q35NormGatedSgKernel, ROPE,
};
use crate::gpu::kernel::{Abi, Frag, Scalar, Slots, interface, packed};

/// Shared Gated DeltaNet recurrence step helpers (calls `group_sum`).
pub(super) static Q35_GDN_STEP: Frag = Frag { src: include_str!("q35_gdn_step.wgsl"), uses: &[] };
/// Shared full-attention Q/K RMSNorm + partial NeoX RoPE + F16 KV pack helper (calls `sum64`).
pub(super) static Q35_ATTN_PREP_IMPL: Frag =
  Frag { src: include_str!("q35_attn_prep_impl.wgsl"), uses: &[&HALF, &ROPE] };
/// Shared causal gated GQA attention helper (calls `reduce`, `kv_dot_k`, `kv_v_acc`, `sigmoid`).
pub(super) static Q35_ATTEND_IMPL: Frag = Frag {
  src: include_str!("q35_attend_impl.wgsl"),
  uses: &[&ATTEND_KEYS_CONST, &KV_DOT_K_T, &KV_V_ACC, &ACTIVATIONS],
};
/// Shared gated split-attention combine helper (calls `reduce`, `sigmoid`).
pub(super) static Q35_COMBINE_GATED_ROW: Frag = Frag {
  src: include_str!("q35_combine_gated_row.wgsl"),
  uses: &[&ATTEND_KEYS_CONST, &ACTIVATIONS],
};

/// Packed `(rows: 0..31, reset: 31..32)` for `q35_gdn_recur`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub(in crate::gpu) struct Q35RowsReset(u32);

// SAFETY: `repr(transparent)` over a single `u32`.
unsafe impl Scalar for Q35RowsReset {
  const WGSL: &'static str = "u32";
  const MSL: &'static str = "uint";
}

impl Q35RowsReset {
  pub(in crate::gpu) const fn new(rows: usize, reset: usize) -> Option<Self> {
    if (rows as u64) >> 31 != 0 || (reset as u64) >> 1 != 0 {
      return None;
    }
    Some(Self((rows as u32) | ((reset as u32) << 31)))
  }

  #[cfg(test)]
  pub(in crate::gpu) const fn rows(self) -> u32 {
    self.0 & 0x7fff_ffff
  }

  #[cfg(test)]
  pub(in crate::gpu) const fn reset(self) -> u32 {
    self.0 >> 31
  }
}

pub(in crate::gpu) static Q35_ROWS_RESET: Frag = Frag {
  uses: &[],
  src: concat!(
    "fn q35_rr_rows(x: u32) -> u32 { return extractBits(x, 0u, 31u); }\n",
    "fn q35_rr_reset(x: u32) -> u32 { return extractBits(x, 31u, 1u); }\n",
  ),
};

/// Packed `(num_v_heads: 0..16, lane: 16..32)` for `q35_gdn_recur`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub(in crate::gpu) struct Q35HeadLane(u32);

// SAFETY: `repr(transparent)` over a single `u32`.
unsafe impl Scalar for Q35HeadLane {
  const WGSL: &'static str = "u32";
  const MSL: &'static str = "uint";
}

impl Q35HeadLane {
  pub(in crate::gpu) const fn new(num_v_heads: usize, lane: usize) -> Option<Self> {
    if (num_v_heads as u64) >> 16 != 0 || (lane as u64) >> 16 != 0 {
      return None;
    }
    Some(Self((num_v_heads as u32) | ((lane as u32) << 16)))
  }

  pub(in crate::gpu) const fn num_v_heads(self) -> u32 {
    self.0 & 0xffff
  }

  #[cfg(test)]
  pub(in crate::gpu) const fn lane(self) -> u32 {
    self.0 >> 16
  }
}

pub(in crate::gpu) static Q35_HEAD_LANE: Frag = Frag {
  uses: &[],
  src: concat!(
    "fn q35_hl_num_v_heads(x: u32) -> u32 { return extractBits(x, 0u, 16u); }\n",
    "fn q35_hl_lane(x: u32) -> u32 { return extractBits(x, 16u, 16u); }\n",
  ),
};

/// Packed `(stride: 0..16, off: 16..32)` for `q35_gdn_recur` and `q35_gdn_recur_b`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub(in crate::gpu) struct Q35BaLayout(u32);

// SAFETY: `repr(transparent)` over a single `u32`.
unsafe impl Scalar for Q35BaLayout {
  const WGSL: &'static str = "u32";
  const MSL: &'static str = "uint";
}

impl Q35BaLayout {
  pub(in crate::gpu) const fn new(stride: usize, off: usize) -> Option<Self> {
    if (stride as u64) >> 16 != 0 || (off as u64) >> 16 != 0 {
      return None;
    }
    Some(Self((stride as u32) | ((off as u32) << 16)))
  }

  #[cfg(test)]
  pub(in crate::gpu) const fn stride(self) -> u32 {
    self.0 & 0xffff
  }

  #[cfg(test)]
  pub(in crate::gpu) const fn off(self) -> u32 {
    self.0 >> 16
  }
}

pub(in crate::gpu) static Q35_BA_LAYOUT: Frag = Frag {
  uses: &[],
  src: concat!(
    "fn q35_ba_stride(x: u32) -> u32 { return extractBits(x, 0u, 16u); }\n",
    "fn q35_ba_off(x: u32) -> u32 { return extractBits(x, 16u, 16u); }\n",
  ),
};

packed!(pub(in crate::gpu) Q35HeadCounts("q35_hc") = Q35_HEAD_COUNTS {
  heads: 0..16,
  kv_heads: 16..32,
});

/// Packed `(hd: 0..16, rope_dim: 16..32)` for `q35_attn_prep` and `q35_attn_prep_b`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub(in crate::gpu) struct Q35HeadRope(u32);

// SAFETY: `repr(transparent)` over a single `u32`.
unsafe impl Scalar for Q35HeadRope {
  const WGSL: &'static str = "u32";
  const MSL: &'static str = "uint";
}

impl Q35HeadRope {
  pub(in crate::gpu) const fn new(hd: usize, rope_dim: usize) -> Option<Self> {
    if (hd as u64) >> 16 != 0 || (rope_dim as u64) >> 16 != 0 {
      return None;
    }
    Some(Self((hd as u32) | ((rope_dim as u32) << 16)))
  }

  #[cfg(test)]
  pub(in crate::gpu) const fn hd(self) -> u32 {
    self.0 & 0xffff
  }

  #[cfg(test)]
  pub(in crate::gpu) const fn rope_dim(self) -> u32 {
    self.0 >> 16
  }
}

pub(in crate::gpu) static Q35_HEAD_ROPE: Frag = Frag {
  uses: &[],
  src: concat!(
    "fn q35_hr_hd(x: u32) -> u32 { return extractBits(x, 0u, 16u); }\n",
    "fn q35_hr_rope_dim(x: u32) -> u32 { return extractBits(x, 16u, 16u); }\n",
  ),
};

interface! {
  /// Causal depthwise conv1d + SiLU (`q35_conv_silu`).
  pub(in crate::gpu) Q35Conv,
  Q35ConvParams {
    rows: u32,
    conv_dim: u32,
    conv_k: u32,
    in_stride: u32,
    start_row: u32,
    state_off: u32,
    reset: u32,
  },
  Q35ConvBind {
    cs_in: read f32,
    cs_w: read f32,
    cs_state: read_write f32,
    cs_out: read_write f32,
  },
}

interface! {
  /// Fused Q/K L2 norm + decay/beta prep (`q35_gdn_prep`).
  pub(in crate::gpu) Q35GdnPrep,
  Q35GdnPrepParams {
    conv_dim: u32,
    num_k_heads: u32,
    head_k_dim: u32,
    num_v_heads: u32,
    ba_stride: u32,
    eps: f32,
    ba_off: u32,
  },
  Q35GdnPrepBind {
    gp_qkv: read_write f32,
    gp_ba: read_write f32,
    gp_dt_a: read f32,
  },
}

interface! {
  /// Gated DeltaNet recurrence (`q35_gdn_recur`).
  pub(in crate::gpu) Q35GdnRecur,
  Q35GdnRecurParams {
    rows_reset: Q35RowsReset,
    conv_dim: u32,
    num_k_heads: u32,
    hd: u32,
    head_lane: Q35HeadLane,
    ba: Q35BaLayout,
    scale: f32,
    start_row: u32,
  },
  Q35GdnRecurBind {
    gr_qkv: read f32,
    gr_ba: read f32,
    gr_state: read_write f32,
    gr_out: read_write f32,
  },
}

interface! {
  /// Per-head gated RMSNorm in place (`q35_norm_gated`).
  pub(in crate::gpu) Q35NormGated,
  Q35NormGatedParams {
    num_v_heads: u32,
    hd: u32,
    qkvz_stride: u32,
    conv_dim: u32,
    eps: f32,
  },
  Q35NormGatedBind {
    ng_x: read_write f32,
    ng_z: read f32,
    ng_w: read f32,
  },
}

interface! {
  /// Full-attention Q/K RMSNorm + partial NeoX RoPE + F16 KV pack (`q35_attn_prep`).
  pub(in crate::gpu) Q35AttnPrep,
  Q35AttnPrepParams {
    counts: Q35HeadCounts,
    start_row: u32,
    dims: Q35HeadRope,
    lane: u32,
    eps: f32,
    cols: u32,
    pos: u32,
    stride: u32,
  },
  Q35AttnPrepBind {
    ap_qkv: read_write f32,
    ap_w: read f32,
    ap_rope: read f32,
    ap_kv: read_write u32,
  },
}

interface! {
  /// Causal gated GQA attention over F16 KV cache (`q35_attend_gated`).
  pub(in crate::gpu) Q35Attend,
  Q35AttendParams {
    keys: u32,
    hd: u32,
    scale: f32,
    cols: u32,
    group: u32,
    start_row: u32,
    stride: u32,
    lane: u32,
  },
  Q35AttendBind {
    at_q: read f32,
    at_kv: read u32,
    at_part: read_write f32,
    at_o: read_write f32,
  },
}

interface! {
  /// Split-attention gated combine (`q35_combine_gated`), sharing `Q35AttendParams`.
  pub(in crate::gpu) Q35Combine,
  params: Q35Attend,
  Q35CombineBind {
    cb_part: read f32,
    cb_q: read f32,
    cb_o: read_write f32,
  },
}

interface! {
  /// Element-wise `u32` range copy (`q35_copy_u32`).
  pub(in crate::gpu) Q35CopyU32,
  Q35CopyU32Params {
    count: u32,
    src_off: u32,
    dst_off: u32,
  },
  Q35CopyU32Bind {
    cp_src: read u32,
    cp_dst: read_write u32,
  },
}

interface! {
  /// Batched single-row causal depthwise conv1d + SiLU (`q35_conv_silu_b`).
  pub(in crate::gpu) Q35ConvB,
  Q35ConvBParams {
    conv_dim: u32,
    conv_k: u32,
    in_stride: u32,
    active_mask: u32,
    lane_map: u32,
  },
  Q35ConvBBind {
    cs_in: read f32,
    cs_w: read f32,
    cs_state: read_write f32,
    cs_out: read_write f32,
  },
}

interface! {
  /// Batched single-row Gated DeltaNet recurrence (`q35_gdn_recur_b`).
  pub(in crate::gpu) Q35GdnRecurB,
  Q35GdnRecurBParams {
    conv_dim: u32,
    num_k_heads: u32,
    hd: u32,
    num_v_heads: u32,
    ba: Q35BaLayout,
    scale: f32,
    active_mask: u32,
    lane_map: u32,
  },
  Q35GdnRecurBBind {
    gr_qkv: read f32,
    gr_ba: read f32,
    gr_state: read_write f32,
    gr_out: read_write f32,
  },
}

interface! {
  /// Batched full-attention Q/K RMSNorm + partial NeoX RoPE + F16 KV pack (`q35_attn_prep_b`).
  pub(in crate::gpu) Q35AttnPrepB,
  Q35AttnPrepBParams {
    counts: Q35HeadCounts,
    lane_map: u32,
    dims: Q35HeadRope,
    eps: f32,
    cols: u32,
    stride: u32,
    active_mask: u32,
  },
  Q35AttnPrepBBind {
    ap_qkv: read_write f32,
    ap_w: read f32,
    ap_rope: read f32,
    ap_kv: read_write u32,
    ab_pos: read u32,
  },
}

interface! {
  /// Batched causal gated GQA attention over F16 KV cache (`q35_attend_gated_b`).
  pub(in crate::gpu) Q35AttendB,
  Q35AttendBParams {
    max_n: u32,
    hd: u32,
    scale: f32,
    cols: u32,
    group: u32,
    stride: u32,
    active_mask: u32,
    lane_map: u32,
  },
  Q35AttendBBind {
    at_q: read f32,
    at_kv: read u32,
    at_part: read_write f32,
    at_o: read_write f32,
    ab_pos: read u32,
  },
}

interface! {
  /// Batched split-attention gated combine (`q35_combine_gated_b`), sharing `Q35AttendBParams`.
  pub(in crate::gpu) Q35CombineB,
  params: Q35AttendB,
  Q35CombineBBind {
    cb_part: read f32,
    cb_q: read f32,
    cb_o: read_write f32,
  },
}

interface! {
  /// Stage-1 batched per-lane argmax (`q35_argmax_b_part`).
  pub(in crate::gpu) Q35ArgmaxBPart,
  Q35ArgmaxBPartParams {
    n: u32,
    stride: u32,
    active_mask: u32,
    parts: u32,
  },
  Q35ArgmaxBPartBind {
    ambp_x: read f32,
    ambp_out: read_write u32,
  },
}

interface! {
  /// Stage-2 batched per-lane argmax merge (`q35_argmax_b_merge`).
  pub(in crate::gpu) Q35ArgmaxBMerge,
  Q35ArgmaxBMergeParams {
    out_off: u32,
    active_mask: u32,
    parts: u32,
  },
  Q35ArgmaxBMergeBind {
    ambm_in: read u32,
    ambm_out: read_write u32,
  },
}

interface! {
  /// Increments active lanes' positions in place (`q35_inc_pos`).
  pub(in crate::gpu) Q35IncPos,
  Q35IncPosParams {
    batch: u32,
    active_mask: u32,
  },
  Q35IncPosBind {
    ip_pos: read_write u32,
  },
}

/// Shared explicit layouts and lazy pipeline caches for Qwen3.5 kernels.
pub(in crate::gpu) struct Qwen35 {
  pub(in crate::gpu) sg: bool,
  pub(in crate::gpu) conv_abi: Abi<Q35Conv>,
  pub(in crate::gpu) conv_silu: Slots<Q35ConvSiluKernel>,
  pub(in crate::gpu) gdn_prep_abi: Abi<Q35GdnPrep>,
  pub(in crate::gpu) gdn_prep: Slots<Q35GdnPrepKernel>,
  pub(in crate::gpu) gdn_prep_sg: Slots<Q35GdnPrepSgKernel>,
  pub(in crate::gpu) gdn_recur_abi: Abi<Q35GdnRecur>,
  pub(in crate::gpu) gdn_recur: Slots<Q35GdnRecurKernel>,
  pub(in crate::gpu) gdn_recur_sg: Slots<Q35GdnRecurSgKernel>,
  pub(in crate::gpu) norm_gated_abi: Abi<Q35NormGated>,
  pub(in crate::gpu) norm_gated: Slots<Q35NormGatedKernel>,
  pub(in crate::gpu) norm_gated_sg: Slots<Q35NormGatedSgKernel>,
  pub(in crate::gpu) attn_prep_abi: Abi<Q35AttnPrep>,
  pub(in crate::gpu) attn_prep: Slots<Q35AttnPrepKernel>,
  pub(in crate::gpu) attn_prep_sg: Slots<Q35AttnPrepSgKernel>,
  pub(in crate::gpu) attend_abi: Abi<Q35Attend>,
  pub(in crate::gpu) attend_gated: Slots<Q35AttendGatedKernel>,
  pub(in crate::gpu) attend_gated_sg: Slots<Q35AttendGatedSgKernel>,
  pub(in crate::gpu) combine_abi: Abi<Q35Combine>,
  pub(in crate::gpu) combine_gated: Slots<Q35CombineGatedKernel>,
  pub(in crate::gpu) combine_gated_sg: Slots<Q35CombineGatedSgKernel>,
  pub(in crate::gpu) copy_u32_abi: Abi<Q35CopyU32>,
  pub(in crate::gpu) copy_u32: Slots<Q35CopyU32Kernel>,
  pub(in crate::gpu) conv_b_abi: Abi<Q35ConvB>,
  pub(in crate::gpu) conv_silu_b: Slots<Q35ConvSiluBKernel>,
  pub(in crate::gpu) gdn_recur_b_abi: Abi<Q35GdnRecurB>,
  pub(in crate::gpu) gdn_recur_b: Slots<Q35GdnRecurBKernel>,
  pub(in crate::gpu) gdn_recur_b_sg: Slots<Q35GdnRecurBSgKernel>,
  pub(in crate::gpu) attn_prep_b_abi: Abi<Q35AttnPrepB>,
  pub(in crate::gpu) attn_prep_b: Slots<Q35AttnPrepBKernel>,
  pub(in crate::gpu) attn_prep_b_sg: Slots<Q35AttnPrepBSgKernel>,
  pub(in crate::gpu) attend_b_abi: Abi<Q35AttendB>,
  pub(in crate::gpu) attend_gated_b: Slots<Q35AttendGatedBKernel>,
  pub(in crate::gpu) attend_gated_b_sg: Slots<Q35AttendGatedBSgKernel>,
  pub(in crate::gpu) combine_b_abi: Abi<Q35CombineB>,
  pub(in crate::gpu) combine_gated_b: Slots<Q35CombineGatedBKernel>,
  pub(in crate::gpu) combine_gated_b_sg: Slots<Q35CombineGatedBSgKernel>,
  pub(in crate::gpu) argmax_b_part_abi: Abi<Q35ArgmaxBPart>,
  pub(in crate::gpu) argmax_b_part: Slots<Q35ArgmaxBPartKernel>,
  pub(in crate::gpu) argmax_b_merge_abi: Abi<Q35ArgmaxBMerge>,
  pub(in crate::gpu) argmax_b_merge: Slots<Q35ArgmaxBMergeKernel>,
  pub(in crate::gpu) inc_pos_abi: Abi<Q35IncPos>,
  pub(in crate::gpu) inc_pos: Slots<Q35IncPosKernel>,
}

impl Qwen35 {
  /// Allocates explicit layouts without compiling shaders; pipelines compile lazily on first use.
  pub(in crate::gpu) fn new(device: &wgpu::Device, sg: bool) -> Self {
    Self {
      sg,
      conv_abi: Abi::new(device),
      conv_silu: Slots::new(),
      gdn_prep_abi: Abi::new(device),
      gdn_prep: Slots::new(),
      gdn_prep_sg: Slots::new(),
      gdn_recur_abi: Abi::new(device),
      gdn_recur: Slots::new(),
      gdn_recur_sg: Slots::new(),
      norm_gated_abi: Abi::new(device),
      norm_gated: Slots::new(),
      norm_gated_sg: Slots::new(),
      attn_prep_abi: Abi::new(device),
      attn_prep: Slots::new(),
      attn_prep_sg: Slots::new(),
      attend_abi: Abi::new(device),
      attend_gated: Slots::new(),
      attend_gated_sg: Slots::new(),
      combine_abi: Abi::new(device),
      combine_gated: Slots::new(),
      combine_gated_sg: Slots::new(),
      copy_u32_abi: Abi::new(device),
      copy_u32: Slots::new(),
      conv_b_abi: Abi::new(device),
      conv_silu_b: Slots::new(),
      gdn_recur_b_abi: Abi::new(device),
      gdn_recur_b: Slots::new(),
      gdn_recur_b_sg: Slots::new(),
      attn_prep_b_abi: Abi::new(device),
      attn_prep_b: Slots::new(),
      attn_prep_b_sg: Slots::new(),
      attend_b_abi: Abi::new(device),
      attend_gated_b: Slots::new(),
      attend_gated_b_sg: Slots::new(),
      combine_b_abi: Abi::new(device),
      combine_gated_b: Slots::new(),
      combine_gated_b_sg: Slots::new(),
      argmax_b_part_abi: Abi::new(device),
      argmax_b_part: Slots::new(),
      argmax_b_merge_abi: Abi::new(device),
      argmax_b_merge: Slots::new(),
      inc_pos_abi: Abi::new(device),
      inc_pos: Slots::new(),
    }
  }
}
