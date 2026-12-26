// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Cohere Transcribe kernel interfaces, shared fragment, and lazy pipeline slots.

use super::{
  CohereHeadNormKernel, CohereHeadNormSgKernel, CohereQkvNormPackKernel, CohereQkvNormPackSgKernel,
  CohereSwigluRowsKernel, ROPE,
};
use crate::gpu::kernel::{Abi, Frag, Slots, interface};

/// Shared RMS-norm + NeoX rotary pair helper for `cohere_head_norm` and `cohere_qkv_norm_pack`.
pub(super) static COHERE_NORM_ROTATE_PAIR: Frag =
  Frag { src: include_str!("cohere_norm_rotate_pair.wgsl"), uses: &[&ROPE] };

interface! {
  /// Per-head RMS norm with optional NeoX rotary embedding (`cohere_head_norm`).
  pub(in crate::gpu) CohereHeadNorm,
  CohereHeadNormParams {
    stride: u32,
    first: u32,
    hd: u32,
    eps: f32,
    w_off: u32,
    pos: u32,
    mode: u32,
    split: u32,
  },
  CohereHeadNormBind {
    hn_x: read_write f32,
    hn_w: read f32,
    hn_t: read f32,
  },
}

interface! {
  /// Fused single-token q/k RMS norm, NeoX RoPE, and F16 KV cache pack (`cohere_qkv_norm_pack`).
  pub(in crate::gpu) CohereQkvNormPack,
  CohereQkvNormPackParams {
    heads: u32,
    kv_heads: u32,
    hd: u32,
    eps: f32,
    cols: u32,
    pos: u32,
    rope_first: u32,
    skip_norm: u32,
  },
  CohereQkvNormPackBind {
    hn_x: read_write f32,
    hn_w: read f32,
    hn_t: read f32,
    qp_kv: read_write u32,
  },
}

interface! {
  /// Row-wise SwiGLU for split or interleaved `[x, gate]` rows (`cohere_swiglu_rows`).
  pub(in crate::gpu) CohereSwigluRows,
  CohereSwigluRowsParams {
    ch: u32,
    interleaved: u32,
  },
  CohereSwigluRowsBind {
    sw_h: read f32,
    sw_y: read_write f32,
  },
}

/// Shared explicit layouts and lazy pipeline caches for Cohere Transcribe kernels.
pub(in crate::gpu) struct Cohere {
  pub(in crate::gpu) sg: bool,
  pub(in crate::gpu) head_norm_abi: Abi<CohereHeadNorm>,
  pub(in crate::gpu) head_norm: Slots<CohereHeadNormKernel>,
  pub(in crate::gpu) head_norm_sg: Slots<CohereHeadNormSgKernel>,
  pub(in crate::gpu) qkv_norm_pack_abi: Abi<CohereQkvNormPack>,
  pub(in crate::gpu) qkv_norm_pack: Slots<CohereQkvNormPackKernel>,
  pub(in crate::gpu) qkv_norm_pack_sg: Slots<CohereQkvNormPackSgKernel>,
  pub(in crate::gpu) swiglu_rows_abi: Abi<CohereSwigluRows>,
  pub(in crate::gpu) swiglu_rows: Slots<CohereSwigluRowsKernel>,
}

impl Cohere {
  /// Allocates explicit layouts without compiling shaders; pipelines compile lazily on first use.
  pub(in crate::gpu) fn new(device: &wgpu::Device, sg: bool) -> Self {
    Self {
      sg,
      head_norm_abi: Abi::new(device),
      head_norm: Slots::new(),
      head_norm_sg: Slots::new(),
      qkv_norm_pack_abi: Abi::new(device),
      qkv_norm_pack: Slots::new(),
      qkv_norm_pack_sg: Slots::new(),
      swiglu_rows_abi: Abi::new(device),
      swiglu_rows: Slots::new(),
    }
  }
}
