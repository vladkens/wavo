// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! GigaAM Zapformer kernel interfaces, packed flags, and lazy pipeline slots.

use super::{
  ZapColMeanKernel, ZapConvKernel, ZapDw2dKernel, ZapGateKernel, ZapIm2col2dKernel,
  ZapMixNormKernel, ZapMixNormSgKernel, ZapRmsNormKernel, ZapRmsNormRowKernel,
  ZapRmsNormRowSgKernel, ZapRmsNormSgKernel, ZapRopePairsKernel, ZapScale2Kernel, ZapZeroKernel,
};
use crate::gpu::kernel::{Abi, Frag, Scalar, Slots, interface};

/// Packed `im2col2d` padding and image flags (`pt: 0..8`, `pf: 8..15`, `transposed: 15..16`,
/// `first: 16..32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub(in crate::gpu) struct Im2col2dFlags(u32);

// SAFETY: `repr(transparent)` over a single `u32`.
unsafe impl Scalar for Im2col2dFlags {
  const WGSL: &'static str = "u32";
  const MSL: &'static str = "uint";
}

impl Im2col2dFlags {
  /// Returns `None` when any value does not fit in its bit field.
  pub(in crate::gpu) const fn new(
    pt: usize,
    pf: usize,
    transposed: usize,
    first: usize,
  ) -> Option<Self> {
    if (pt as u64) >> 8 != 0
      || (pf as u64) >> 7 != 0
      || (transposed as u64) >> 1 != 0
      || (first as u64) >> 16 != 0
    {
      return None;
    }
    Some(Self(
      (pt as u32) | ((pf as u32) << 8) | ((transposed as u32) << 15) | ((first as u32) << 16),
    ))
  }

  #[cfg(test)]
  pub(in crate::gpu) const fn pt(self) -> u32 {
    self.0 & 0xff
  }

  #[cfg(test)]
  pub(in crate::gpu) const fn pf(self) -> u32 {
    (self.0 >> 8) & 0x7f
  }

  #[cfg(test)]
  pub(in crate::gpu) const fn transposed(self) -> u32 {
    (self.0 >> 15) & 1
  }

  #[cfg(test)]
  pub(in crate::gpu) const fn first(self) -> u32 {
    (self.0 >> 16) & 0xffff
  }
}

pub(in crate::gpu) static IM2COL2D_FLAGS: Frag = Frag {
  uses: &[],
  src: concat!(
    "fn ic_pt(x: u32) -> u32 { return extractBits(x, 0u, 8u); }\n",
    "fn ic_pf(x: u32) -> u32 { return extractBits(x, 8u, 7u); }\n",
    "fn ic_transposed(x: u32) -> u32 { return extractBits(x, 15u, 1u); }\n",
    "fn ic_first(x: u32) -> u32 { return extractBits(x, 16u, 16u); }\n",
  ),
};

interface! {
  /// 3×3 2D conv `im2col` over batched images (`zap_im2col2d`).
  pub(in crate::gpu) ZapIm2col2d,
  ZapIm2col2dParams {
    t: u32,
    f: u32,
    ch: u32,
    stride: u32,
    pad_flags: Im2col2dFlags,
    cs: u32,
    fo: u32,
    width: u32,
  },
  ZapIm2col2dBind {
    ic_x: read f32,
    ic_col: read_write f32,
  },
}

interface! {
  /// Causal depthwise 3×3 ConvNeXt conv + bias (`zap_dw2d`).
  pub(in crate::gpu) ZapDw2d,
  ZapDw2dParams {
    t: u32,
    f: u32,
    ch: u32,
  },
  ZapDw2dBind {
    dw_x: read f32,
    dw_w: read f32,
    dw_b: read f32,
    dw_y: read_write f32,
  },
}

interface! {
  /// Row-wise RMS norm with optional input copy (`zap_rms_norm`).
  pub(in crate::gpu) ZapRmsNorm,
  ZapRmsNormParams {
    cols: u32,
    eps: f32,
    copy: u32,
  },
  ZapRmsNormBind {
    rn_x: read f32,
    rn_w: read f32,
    rn_y: read_write f32,
    rn_c: read_write f32,
  },
}

interface! {
  /// Single-wave `vec4` RMS norm without copy (`zap_rms_norm_row`).
  pub(in crate::gpu) ZapRmsNormRow,
  params: ZapRmsNorm,
  ZapRmsNormRowBind {
    rn_x4: read vec4<f32>,
    rn_w4: read vec4<f32>,
    rn_y4: read_write vec4<f32>,
  },
}

interface! {
  /// Layer-end residual mix, RMS norm, and bypass accumulation (`zap_mix_norm`).
  pub(in crate::gpu) ZapMixNorm,
  ZapMixNormParams {
    cols: u32,
    alpha: f32,
  },
  ZapMixNormBind {
    mx_x: read_write f32,
    mx_y: read f32,
    mx_w: read f32,
    mx_b: read f32,
    mx_byp: read_write f32,
  },
}

interface! {
  /// Strided sigmoid gate (`zap_gate`).
  pub(in crate::gpu) ZapGate,
  ZapGateParams {
    cols: u32,
    sx: u32,
    ox: u32,
    sg: u32,
    og: u32,
    so: u32,
  },
  ZapGateBind {
    gt_x: read f32,
    gt_g: read f32,
    gt_o: read_write f32,
  },
}

interface! {
  /// Conv-module weighted column mean (`zap_col_mean`).
  pub(in crate::gpu) ZapColMean,
  ZapColMeanParams {
    rows: u32,
    cols: u32,
    stride: u32,
  },
  ZapColMeanBind {
    cm_a: read f32,
    cm_w: read f32,
    cm_m: read_write f32,
  },
}

interface! {
  /// Centered depthwise conv + weighted mean + sigmoid gate + activation (`zap_conv`).
  pub(in crate::gpu) ZapConv,
  ZapConvParams {
    t: u32,
    ch: u32,
    kernel: u32,
    act: u32,
  },
  ZapConvBind {
    zc_a: read f32,
    zc_w: read f32,
    zc_b: read f32,
    zc_m: read f32,
    zc_z: read_write f32,
  },
}

interface! {
  /// Split stack input scaling (`zap_scale2`).
  pub(in crate::gpu) ZapScale2,
  ZapScale2Params {
    n: u32,
    s0: f32,
    s1: f32,
  },
  ZapScale2Bind {
    sc_h: read_write f32,
    sc_x: read_write f32,
  },
}

interface! {
  /// Range zero fill (`zap_zero`).
  pub(in crate::gpu) ZapZero,
  ZapZeroParams {
    start: u32,
    n: u32,
  },
  ZapZeroBind { zr_x: read_write f32 },
}

interface! {
  /// Interleaved rotary embedding over pairs `(2i, 2i + 1)` (`zap_rope_pairs`).
  pub(in crate::gpu) ZapRopePairs,
  ZapRopePairsParams {
    stride: u32,
    hd: u32,
    heads: u32,
  },
  ZapRopePairsBind {
    ro_t: read f32,
    ro_x: read_write f32,
  },
}

/// Shared explicit layouts and lazy pipeline caches for GigaAM Zapformer kernels.
pub(in crate::gpu) struct Zap {
  pub(in crate::gpu) sg: bool,
  pub(in crate::gpu) im2col2d_abi: Abi<ZapIm2col2d>,
  pub(in crate::gpu) im2col2d: Slots<ZapIm2col2dKernel>,
  pub(in crate::gpu) dw2d_abi: Abi<ZapDw2d>,
  pub(in crate::gpu) dw2d: Slots<ZapDw2dKernel>,
  pub(in crate::gpu) rms_norm_abi: Abi<ZapRmsNorm>,
  pub(in crate::gpu) rms_norm: Slots<ZapRmsNormKernel>,
  pub(in crate::gpu) rms_norm_sg: Slots<ZapRmsNormSgKernel>,
  pub(in crate::gpu) rms_norm_row_abi: Abi<ZapRmsNormRow>,
  pub(in crate::gpu) rms_norm_row: Slots<ZapRmsNormRowKernel>,
  pub(in crate::gpu) rms_norm_row_sg: Slots<ZapRmsNormRowSgKernel>,
  pub(in crate::gpu) mix_norm_abi: Abi<ZapMixNorm>,
  pub(in crate::gpu) mix_norm: Slots<ZapMixNormKernel>,
  pub(in crate::gpu) mix_norm_sg: Slots<ZapMixNormSgKernel>,
  pub(in crate::gpu) gate_abi: Abi<ZapGate>,
  pub(in crate::gpu) gate: Slots<ZapGateKernel>,
  pub(in crate::gpu) col_mean_abi: Abi<ZapColMean>,
  pub(in crate::gpu) col_mean: Slots<ZapColMeanKernel>,
  pub(in crate::gpu) conv_abi: Abi<ZapConv>,
  pub(in crate::gpu) conv: Slots<ZapConvKernel>,
  pub(in crate::gpu) scale2_abi: Abi<ZapScale2>,
  pub(in crate::gpu) scale2: Slots<ZapScale2Kernel>,
  pub(in crate::gpu) zero_abi: Abi<ZapZero>,
  pub(in crate::gpu) zero: Slots<ZapZeroKernel>,
  pub(in crate::gpu) rope_abi: Abi<ZapRopePairs>,
  pub(in crate::gpu) rope: Slots<ZapRopePairsKernel>,
}

impl Zap {
  /// Allocates explicit layouts without compiling shaders; pipelines compile lazily on first use.
  pub(in crate::gpu) fn new(device: &wgpu::Device, sg: bool) -> Self {
    Self {
      sg,
      im2col2d_abi: Abi::new(device),
      im2col2d: Slots::new(),
      dw2d_abi: Abi::new(device),
      dw2d: Slots::new(),
      rms_norm_abi: Abi::new(device),
      rms_norm: Slots::new(),
      rms_norm_sg: Slots::new(),
      rms_norm_row_abi: Abi::new(device),
      rms_norm_row: Slots::new(),
      rms_norm_row_sg: Slots::new(),
      mix_norm_abi: Abi::new(device),
      mix_norm: Slots::new(),
      mix_norm_sg: Slots::new(),
      gate_abi: Abi::new(device),
      gate: Slots::new(),
      col_mean_abi: Abi::new(device),
      col_mean: Slots::new(),
      conv_abi: Abi::new(device),
      conv: Slots::new(),
      scale2_abi: Abi::new(device),
      scale2: Slots::new(),
      zero_abi: Abi::new(device),
      zero: Slots::new(),
      rope_abi: Abi::new(device),
      rope: Slots::new(),
    }
  }
}
