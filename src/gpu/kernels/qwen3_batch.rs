// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Batched single-step Qwen3/MOSS decoder kernel interfaces, shared fragments, packed bit-fields,
//! and lazy pipeline slots.

use super::{
  HALF, Q3bAttendKernel, Q3bAttendQ8Kernel, Q3bAttendQ8SgKernel, Q3bAttendSgKernel,
  Q3bCombineKernel, Q3bCombineSgKernel, Q3bPackQ8AtKernel, Q3bPackQ8AtSgKernel,
  Q3bQkvNormPackKernel, Q3bQkvNormPackQ8Kernel, Q3bQkvNormPackQ8SgKernel, Q3bQkvNormPackSgKernel,
  REDUCE256, REDUCE256_SG, ROPE,
};
use crate::gpu::kernel::{Abi, Frag, Scalar, Slots, interface};

/// Second workgroup reduction scratch buffer for paired 256-thread reductions.
pub(super) static Q3B_RED2: Frag = Frag { src: "var<workgroup> red2: array<f32, 256>;", uses: &[] };
/// Portable max reduction over each 32-thread half of a 64-thread workgroup (uses `red`).
pub(super) static Q3B_MAX32: Frag = Frag { src: include_str!("q3b_max32.wgsl"), uses: &[] };
/// Subgroup max reduction over each 32-thread half of a 64-thread workgroup (uses `red`).
pub(super) static Q3B_MAX32_SG: Frag = Frag { src: include_str!("q3b_max32_sg.wgsl"), uses: &[] };
/// Portable paired 256-thread dynamic reduction (`reduce256_pair`).
pub(super) static Q3B_REDUCE256_PAIR: Frag =
  Frag { src: include_str!("q3b_reduce256_pair.wgsl"), uses: &[&REDUCE256, &Q3B_RED2] };
/// Subgroup paired 256-thread dynamic reduction (`reduce256_pair`).
pub(super) static Q3B_REDUCE256_PAIR_SG: Frag =
  Frag { src: include_str!("q3b_reduce256_pair_sg.wgsl"), uses: &[&REDUCE256_SG, &Q3B_RED2] };
/// Shared workgroup score buffers (`att_s`, `s1`) for paired batched attention.
pub(super) static Q3B_SCORES: Frag = Frag {
  src: "var<workgroup> att_s: array<f32, 256>;\nvar<workgroup> s1: array<f32, 256>;",
  uses: &[],
};
/// Shared Q/K RMSNorm + RoPE helper for `qkv_norm_pack_b*` (calls `sum64`).
pub(super) static Q3B_NORM_ROPE: Frag =
  Frag { src: include_str!("q3b_norm_rope.wgsl"), uses: &[&ROPE] };
/// Shared per-32-element Q8_0 KV quantization helper (calls `max32`).
pub(super) static Q3B_Q8_PACK: Frag =
  Frag { src: include_str!("q3b_q8_pack.wgsl"), uses: &[&HALF] };
/// Paired 8-wide unrolled F16 K dot product over `att_q`, `q1`, and transposed `at_kv`.
pub(super) static Q3B_KV_DOT_K_PAIR: Frag =
  Frag { src: include_str!("q3b_kv_dot_k_pair.wgsl"), uses: &[] };
/// Paired 4-wide unrolled F16 V accumulation over `att_s`, `s1`, and `at_kv`.
pub(super) static Q3B_KV_V_ACC_PAIR: Frag =
  Frag { src: include_str!("q3b_kv_v_acc_pair.wgsl"), uses: &[] };

/// Packed `(rope_dim: 0..30, no_norm: 30..31, rope_first: 31..32)` for `q3b_qkv_norm_pack*`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub(in crate::gpu) struct Q3bRopeSpec(u32);

// SAFETY: `repr(transparent)` over a single `u32`.
unsafe impl Scalar for Q3bRopeSpec {
  const WGSL: &'static str = "u32";
  const MSL: &'static str = "uint";
}

impl Q3bRopeSpec {
  pub(in crate::gpu) const fn new(
    rope_dim: usize,
    no_norm: usize,
    rope_first: usize,
  ) -> Option<Self> {
    if (rope_dim as u64) >> 30 != 0 || (no_norm as u64) >> 1 != 0 || (rope_first as u64) >> 1 != 0 {
      return None;
    }
    Some(Self((rope_dim as u32) | ((no_norm as u32) << 30) | ((rope_first as u32) << 31)))
  }

  #[cfg(test)]
  pub(in crate::gpu) const fn rope_dim(self) -> u32 {
    self.0 & 0x3fff_ffff
  }

  #[cfg(test)]
  pub(in crate::gpu) const fn no_norm(self) -> u32 {
    (self.0 >> 30) & 1
  }

  #[cfg(test)]
  pub(in crate::gpu) const fn rope_first(self) -> u32 {
    self.0 >> 31
  }
}

pub(in crate::gpu) static Q3B_ROPE_SPEC: Frag = Frag {
  uses: &[],
  src: concat!(
    "fn q3b_rs_rope_dim(x: u32) -> u32 { return extractBits(x, 0u, 30u); }\n",
    "fn q3b_rs_no_norm(x: u32) -> u32 { return extractBits(x, 30u, 1u); }\n",
    "fn q3b_rs_rope_first(x: u32) -> u32 { return extractBits(x, 31u, 1u); }\n",
  ),
};

/// Packed `(heads: 0..16, tpw: 16..32)` for `q3b_attend*` and `q3b_combine`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub(in crate::gpu) struct Q3bHeadsTpw(u32);

// SAFETY: `repr(transparent)` over a single `u32`.
unsafe impl Scalar for Q3bHeadsTpw {
  const WGSL: &'static str = "u32";
  const MSL: &'static str = "uint";
}

impl Q3bHeadsTpw {
  pub(in crate::gpu) const fn new(heads: usize, tpw: usize) -> Option<Self> {
    if (heads as u64) >> 16 != 0 || (tpw as u64) >> 16 != 0 {
      return None;
    }
    Some(Self((heads as u32) | ((tpw as u32) << 16)))
  }

  #[cfg(test)]
  pub(in crate::gpu) const fn heads(self) -> u32 {
    self.0 & 0xffff
  }

  pub(in crate::gpu) const fn tpw(self) -> u32 {
    self.0 >> 16
  }
}

pub(in crate::gpu) static Q3B_HEADS_TPW: Frag = Frag {
  uses: &[],
  src: concat!(
    "fn q3b_ht_heads(x: u32) -> u32 { return extractBits(x, 0u, 16u); }\n",
    "fn q3b_ht_tpw(x: u32) -> u32 { return extractBits(x, 16u, 16u); }\n",
  ),
};

interface! {
  /// Batched Q/K RMSNorm + RoPE + F16 KV cache pack (`q3b_qkv_norm_pack`).
  pub(in crate::gpu) Q3bQkv,
  Q3bQkvParams {
    heads: u32,
    kv_heads: u32,
    hd: u32,
    eps: f32,
    cols: u32,
    stride: u32,
    lane_map: u32,
    rope: Q3bRopeSpec,
  },
  Q3bQkvBind {
    qnp_x: read_write f32,
    qnp_w: read f32,
    qnp_rope: read f32,
    qnp_kv: read_write u32,
    qnp_pos: read u32,
  },
}

interface! {
  /// Batched Q/K RMSNorm + RoPE + Q8_0 KV cache pack (`q3b_qkv_norm_pack_q8`).
  pub(in crate::gpu) Q3bQkvQ8,
  params: Q3bQkv,
  Q3bQkvQ8Bind {
    qnp_x: read_write f32,
    qnp_w: read f32,
    qnp_rope: read f32,
    qnp_kv: read_write u32,
    qnp_pos: read u32,
    qnp_sc: read_write u32,
  },
}

interface! {
  /// GQA-paired batched attention over contiguous F16 KV cache (`q3b_attend`).
  pub(in crate::gpu) Q3bAttend,
  Q3bAttendParams {
    max_n: u32,
    hd: u32,
    scale: f32,
    cols: u32,
    group: u32,
    stride: u32,
    lane_map: u32,
    heads_tpw: Q3bHeadsTpw,
  },
  Q3bAttendBind {
    at_q: read f32,
    at_kv: read u32,
    at_part: read_write f32,
    at_o: read_write f32,
    at_pos: read u32,
  },
}

interface! {
  /// GQA-paired batched attention over per-32-element Q8_0 KV cache (`q3b_attend_q8`).
  pub(in crate::gpu) Q3bAttendQ8,
  params: Q3bAttend,
  Q3bAttendQ8Bind {
    at_q: read f32,
    at_kv: read u32,
    at_part: read_write f32,
    at_o: read_write f32,
    at_pos: read u32,
    at_sc: read u32,
  },
}

interface! {
  /// Split-attention combine for `q3b_attend` and `q3b_attend_q8` (`q3b_combine`).
  pub(in crate::gpu) Q3bCombine,
  params: Q3bAttend,
  Q3bCombineBind {
    cb_part: read f32,
    cb_o: read_write f32,
  },
}

interface! {
  /// Quantizes F32 K/V rows into per-32-element Q8_0 KV cache (`q3b_pack_q8_at`).
  pub(in crate::gpu) Q3bPackQ8,
  Q3bPackQ8Params {
    rows: u32,
    kv_heads: u32,
    hd: u32,
    cols: u32,
    pos: u32,
    src_off: u32,
    stride: u32,
    lane: u32,
  },
  Q3bPackQ8Bind {
    pq8_x: read f32,
    pq8_kv: read_write u32,
    pq8_sc: read_write u32,
  },
}

/// Shared explicit layouts and lazy pipeline caches for batched Qwen3/MOSS kernels.
pub(in crate::gpu) struct Qwen3Batch {
  pub(in crate::gpu) sg: bool,
  pub(in crate::gpu) qkv_abi: Abi<Q3bQkv>,
  pub(in crate::gpu) qkv_norm_pack: Slots<Q3bQkvNormPackKernel>,
  pub(in crate::gpu) qkv_norm_pack_sg: Slots<Q3bQkvNormPackSgKernel>,
  pub(in crate::gpu) qkv_q8_abi: Abi<Q3bQkvQ8>,
  pub(in crate::gpu) qkv_norm_pack_q8: Slots<Q3bQkvNormPackQ8Kernel>,
  pub(in crate::gpu) qkv_norm_pack_q8_sg: Slots<Q3bQkvNormPackQ8SgKernel>,
  pub(in crate::gpu) attend_abi: Abi<Q3bAttend>,
  pub(in crate::gpu) attend: Slots<Q3bAttendKernel>,
  pub(in crate::gpu) attend_sg: Slots<Q3bAttendSgKernel>,
  pub(in crate::gpu) attend_q8_abi: Abi<Q3bAttendQ8>,
  pub(in crate::gpu) attend_q8: Slots<Q3bAttendQ8Kernel>,
  pub(in crate::gpu) attend_q8_sg: Slots<Q3bAttendQ8SgKernel>,
  pub(in crate::gpu) combine_abi: Abi<Q3bCombine>,
  pub(in crate::gpu) combine: Slots<Q3bCombineKernel>,
  pub(in crate::gpu) combine_sg: Slots<Q3bCombineSgKernel>,
  pub(in crate::gpu) pack_q8_abi: Abi<Q3bPackQ8>,
  pub(in crate::gpu) pack_q8_at: Slots<Q3bPackQ8AtKernel>,
  pub(in crate::gpu) pack_q8_at_sg: Slots<Q3bPackQ8AtSgKernel>,
}

impl Qwen3Batch {
  /// Allocates explicit layouts without compiling shaders; pipelines compile lazily on first use.
  pub(in crate::gpu) fn new(device: &wgpu::Device, sg: bool) -> Self {
    Self {
      sg,
      qkv_abi: Abi::new(device),
      qkv_norm_pack: Slots::new(),
      qkv_norm_pack_sg: Slots::new(),
      qkv_q8_abi: Abi::new(device),
      qkv_norm_pack_q8: Slots::new(),
      qkv_norm_pack_q8_sg: Slots::new(),
      attend_abi: Abi::new(device),
      attend: Slots::new(),
      attend_sg: Slots::new(),
      attend_q8_abi: Abi::new(device),
      attend_q8: Slots::new(),
      attend_q8_sg: Slots::new(),
      combine_abi: Abi::new(device),
      combine: Slots::new(),
      combine_sg: Slots::new(),
      pack_q8_abi: Abi::new(device),
      pack_q8_at: Slots::new(),
      pack_q8_at_sg: Slots::new(),
    }
  }
}
