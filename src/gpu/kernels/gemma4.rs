// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Gemma 4 kernel interfaces, shared online-softmax attention fragment, and lazy pipeline slots.

use super::{
  G4AttendRowsKernel, G4AttendRowsPosKernel, G4AttendRowsPosSgKernel, G4AttendRowsSgKernel,
  G4GeluMulKernel, G4HeadNormRowsKernel, G4HeadNormRowsSgKernel, G4PackKernel, G4PackRowsKernel,
  G4PleKernel, G4RmsAddScaleKernel, G4RmsAddScaleSgKernel,
};
use crate::gpu::kernel::{Abi, Frag, Slots, interface};

/// Shared online-softmax causal attention helper for `g4_attend_rows` and `g4_attend_rows_pos`.
pub(super) static G4_ATTEND_ROW: Frag = Frag { src: include_str!("g4_attend_row.wgsl"), uses: &[] };

interface! {
  /// GeGLU / PLE gate (`g4_gelu_mul`).
  pub(in crate::gpu) G4GeluMul,
  G4GeluMulParams {
    cols: u32,
    b_stride: u32,
    b_off: u32,
  },
  G4GeluMulBind {
    g4_a: read f32,
    g4_b: read f32,
    g4_o: read_write f32,
  },
}

interface! {
  /// Per-layer input mix (`g4_ple`).
  pub(in crate::gpu) G4Ple,
  G4PleParams {
    n: u32,
    tok_scale: f32,
    scale: f32,
  },
  G4PleBind {
    g4_ctx: read f32,
    g4_tok: read f32,
    g4_o: read_write f32,
  },
}

interface! {
  /// Post-norm residual add with optional output scale (`g4_rms_add_scale`).
  pub(in crate::gpu) G4RmsAddScale,
  G4RmsAddScaleParams {
    cols: u32,
    scale: f32,
    eps: f32,
  },
  G4RmsAddScaleBind {
    g4_out: read f32,
    g4_w: read f32,
    g4_x: read f32,
    g4_dst: read_write f32,
  },
}

interface! {
  /// Packs F32 K or V rows as F16 pairs into `g4_dst` (`g4_pack`).
  pub(in crate::gpu) G4Pack,
  G4PackParams {
    pairs: u32,
    src_stride: u32,
    dst_row: u32,
  },
  G4PackBind {
    g4_src: read f32,
    g4_dst: read_write u32,
  },
}

interface! {
  /// Batched F16 KV row packer reading per-lane positions from `g4_pos` (`g4_pack_rows`).
  pub(in crate::gpu) G4PackRows,
  params: G4Pack,
  G4PackRowsBind {
    g4_src: read f32,
    g4_dst: read_write u32,
    g4_pos: read u32,
  },
}

interface! {
  /// Per-head RMS norm followed by NeoX RoPE at `g4_pos[row]` (`g4_head_norm_rows`).
  pub(in crate::gpu) G4HeadNormRows,
  G4HeadNormRowsParams {
    stride: u32,
    first: u32,
    hd: u32,
    eps: f32,
    w_off: u32,
  },
  G4HeadNormRowsBind {
    g4_x: read_write f32,
    g4_w: read f32,
    g4_table: read f32,
    g4_pos: read u32,
  },
}

interface! {
  /// Causal attention over F16-packed KV caches (`g4_attend_rows`).
  pub(in crate::gpu) G4Attend,
  G4AttendParams {
    head_dim: u32,
    heads: u32,
    kv_heads: u32,
    pos: u32,
    window: u32,
    base: u32,
  },
  G4AttendBind {
    g4_q: read f32,
    g4_k: read u32,
    g4_v: read u32,
    g4_o: read_write f32,
  },
}

interface! {
  /// Batched causal attention reading per-lane positions from `g4_pos` (`g4_attend_rows_pos`).
  pub(in crate::gpu) G4AttendPos,
  params: G4Attend,
  G4AttendPosBind {
    g4_q: read f32,
    g4_k: read u32,
    g4_v: read u32,
    g4_o: read_write f32,
    g4_pos: read u32,
  },
}

/// Shared explicit layouts and lazy pipeline caches for Gemma 4 kernels.
pub(in crate::gpu) struct Gemma4 {
  pub(in crate::gpu) sg: bool,
  pub(in crate::gpu) gelu_mul_abi: Abi<G4GeluMul>,
  pub(in crate::gpu) gelu_mul: Slots<G4GeluMulKernel>,
  pub(in crate::gpu) ple_abi: Abi<G4Ple>,
  pub(in crate::gpu) ple: Slots<G4PleKernel>,
  pub(in crate::gpu) rms_add_scale_abi: Abi<G4RmsAddScale>,
  pub(in crate::gpu) rms_add_scale: Slots<G4RmsAddScaleKernel>,
  pub(in crate::gpu) rms_add_scale_sg: Slots<G4RmsAddScaleSgKernel>,
  pub(in crate::gpu) pack_abi: Abi<G4Pack>,
  pub(in crate::gpu) pack: Slots<G4PackKernel>,
  pub(in crate::gpu) pack_rows_abi: Abi<G4PackRows>,
  pub(in crate::gpu) pack_rows: Slots<G4PackRowsKernel>,
  pub(in crate::gpu) head_norm_rows_abi: Abi<G4HeadNormRows>,
  pub(in crate::gpu) head_norm_rows: Slots<G4HeadNormRowsKernel>,
  pub(in crate::gpu) head_norm_rows_sg: Slots<G4HeadNormRowsSgKernel>,
  pub(in crate::gpu) attend_abi: Abi<G4Attend>,
  pub(in crate::gpu) attend: Slots<G4AttendRowsKernel>,
  pub(in crate::gpu) attend_sg: Slots<G4AttendRowsSgKernel>,
  pub(in crate::gpu) attend_pos_abi: Abi<G4AttendPos>,
  pub(in crate::gpu) attend_pos: Slots<G4AttendRowsPosKernel>,
  pub(in crate::gpu) attend_pos_sg: Slots<G4AttendRowsPosSgKernel>,
}

impl Gemma4 {
  /// Allocates explicit layouts without compiling shaders; pipelines compile lazily on first use.
  pub(in crate::gpu) fn new(device: &wgpu::Device, sg: bool) -> Self {
    Self {
      sg,
      gelu_mul_abi: Abi::new(device),
      gelu_mul: Slots::new(),
      ple_abi: Abi::new(device),
      ple: Slots::new(),
      rms_add_scale_abi: Abi::new(device),
      rms_add_scale: Slots::new(),
      rms_add_scale_sg: Slots::new(),
      pack_abi: Abi::new(device),
      pack: Slots::new(),
      pack_rows_abi: Abi::new(device),
      pack_rows: Slots::new(),
      head_norm_rows_abi: Abi::new(device),
      head_norm_rows: Slots::new(),
      head_norm_rows_sg: Slots::new(),
      attend_abi: Abi::new(device),
      attend: Slots::new(),
      attend_sg: Slots::new(),
      attend_pos_abi: Abi::new(device),
      attend_pos: Slots::new(),
      attend_pos_sg: Slots::new(),
    }
  }
}
