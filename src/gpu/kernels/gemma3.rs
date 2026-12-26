// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Gemma 3 kernel interfaces and lazy pipeline slots (all portable).

use super::{
  G3AttendKernel, G3CombineKernel, G3GegluKernel, G3KvPackKernel, G3RmsAddKernel, G3ScaleKernel,
};
use crate::gpu::kernel::{Abi, Slots, interface};

interface! {
  /// Row-wise GeGLU (`g3_geglu`).
  pub(in crate::gpu) G3Geglu,
  G3GegluParams { ch: u32 },
  G3GegluBind {
    gl_up: read f32,
    gl_gate: read f32,
    gl_out: read_write f32,
  },
}

interface! {
  /// In-place slice scaling (`g3_scale`).
  pub(in crate::gpu) G3Scale,
  G3ScaleParams {
    n: u32,
    factor: f32,
    offset: u32,
  },
  G3ScaleBind { sc_x: read_write f32 },
}

interface! {
  /// Packs K and V rows into an F16 KV cache by position (`g3_kv_pack`).
  pub(in crate::gpu) G3KvPack,
  G3KvPackParams {
    kv_heads: u32,
    hd: u32,
    cols: u32,
    pos: u32,
    src_row: u32,
  },
  G3KvPackBind {
    kp_k: read f32,
    kp_v: read f32,
    kp_kv: read_write u32,
  },
}

interface! {
  /// Sliding-window causal GQA attention over an F16 KV cache (`g3_attend`).
  pub(in crate::gpu) G3Attend,
  G3AttendParams {
    keys: u32,
    hd: u32,
    scale: f32,
    cols: u32,
    group: u32,
    first: u32,
    stride: u32,
    window: u32,
  },
  G3AttendBind {
    at_q: read f32,
    at_kv: read u32,
    at_part: read_write f32,
    at_o: read_write f32,
  },
}

interface! {
  /// Split-attention combine for Gemma 3 (`g3_combine`), sharing `G3AttendParams`.
  pub(in crate::gpu) G3Combine,
  params: G3Attend,
  G3CombineBind {
    cb_part: read f32,
    cb_o: read_write f32,
  },
}

interface! {
  /// In-place residual add of `RMSNorm(t, w, eps)` (`g3_rms_add`).
  pub(in crate::gpu) G3RmsAdd,
  G3RmsAddParams {
    cols: u32,
    offset: u32,
    eps: f32,
  },
  G3RmsAddBind {
    ra_x: read_write f32,
    ra_t: read f32,
    ra_w: read f32,
  },
}

/// Shared explicit layouts and lazy pipeline caches for Gemma 3 kernels.
pub(in crate::gpu) struct Gemma3 {
  pub(in crate::gpu) geglu_abi: Abi<G3Geglu>,
  pub(in crate::gpu) geglu: Slots<G3GegluKernel>,
  pub(in crate::gpu) scale_abi: Abi<G3Scale>,
  pub(in crate::gpu) scale: Slots<G3ScaleKernel>,
  pub(in crate::gpu) kv_pack_abi: Abi<G3KvPack>,
  pub(in crate::gpu) kv_pack: Slots<G3KvPackKernel>,
  pub(in crate::gpu) attend_abi: Abi<G3Attend>,
  pub(in crate::gpu) attend: Slots<G3AttendKernel>,
  pub(in crate::gpu) combine_abi: Abi<G3Combine>,
  pub(in crate::gpu) combine: Slots<G3CombineKernel>,
  pub(in crate::gpu) rms_add_abi: Abi<G3RmsAdd>,
  pub(in crate::gpu) rms_add: Slots<G3RmsAddKernel>,
}

impl Gemma3 {
  /// Allocates explicit layouts without compiling shaders; pipelines compile lazily on first use.
  pub(in crate::gpu) fn new(device: &wgpu::Device) -> Self {
    Self {
      geglu_abi: Abi::new(device),
      geglu: Slots::new(),
      scale_abi: Abi::new(device),
      scale: Slots::new(),
      kv_pack_abi: Abi::new(device),
      kv_pack: Slots::new(),
      attend_abi: Abi::new(device),
      attend: Slots::new(),
      combine_abi: Abi::new(device),
      combine: Slots::new(),
      rms_add_abi: Abi::new(device),
      rms_add: Slots::new(),
    }
  }
}
