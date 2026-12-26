// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Decoder attention, split-attention combine, and F16 KV cache packer interfaces and slots.

use super::{
  DecodeAttendKernel, DecodeAttendSgKernel, DecodeCombineKernel, DecodeCombineSgKernel,
  DecodePackKernel,
};
use crate::gpu::kernel::{Abi, Slots, interface};

interface! {
  /// Causal GQA attention over transposed F16 K/V cache (`decode_attend`).
  pub(in crate::gpu) DecodeAttend,
  DecodeAttendParams {
    n: u32,
    dim: u32,
    scale: f32,
    cols: u32,
    group: u32,
    src: u32,
    stride: u32,
    kv_off: u32,
  },
  DecodeAttendBind {
    at_q: read f32,
    at_kv: read u32,
    at_part: read_write f32,
    at_o: read_write f32,
  },
}

interface! {
  /// Split-attention combine for `decode_attend` (`decode_combine`).
  pub(in crate::gpu) DecodeCombine,
  params: DecodeAttend,
  DecodeCombineBind {
    cb_part: read f32,
    cb_o: read_write f32,
  },
}

interface! {
  /// Packs K (transposed) and V (row-major) F32 rows into an F16 KV cache (`decode_pack`).
  pub(in crate::gpu) DecodePack,
  DecodePackParams {
    rows: u32,
    dim: u32,
    cols: u32,
    col: u32,
    src: u32,
    stride: u32,
    kv_off: u32,
  },
  DecodePackBind {
    pk_x: read f32,
    pk_y: read_write u32,
  },
}

/// Shared explicit layouts and lazy pipeline caches for decoder attention/KV kernels.
pub(in crate::gpu) struct Decode {
  pub(in crate::gpu) sg: bool,
  pub(in crate::gpu) attend_abi: Abi<DecodeAttend>,
  pub(in crate::gpu) attend: Slots<DecodeAttendKernel>,
  pub(in crate::gpu) attend_sg: Slots<DecodeAttendSgKernel>,
  pub(in crate::gpu) combine_abi: Abi<DecodeCombine>,
  pub(in crate::gpu) combine: Slots<DecodeCombineKernel>,
  pub(in crate::gpu) combine_sg: Slots<DecodeCombineSgKernel>,
  pub(in crate::gpu) pack_abi: Abi<DecodePack>,
  pub(in crate::gpu) pack: Slots<DecodePackKernel>,
}

impl Decode {
  /// Allocates explicit layouts without compiling shaders; pipelines compile lazily on first use.
  pub(in crate::gpu) fn new(device: &wgpu::Device, sg: bool) -> Self {
    Self {
      sg,
      attend_abi: Abi::new(device),
      attend: Slots::new(),
      attend_sg: Slots::new(),
      combine_abi: Abi::new(device),
      combine: Slots::new(),
      combine_sg: Slots::new(),
      pack_abi: Abi::new(device),
      pack: Slots::new(),
    }
  }
}
