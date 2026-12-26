// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! DBS-TIGER-DnR portable FXC-safe kernel interfaces, packed flags, and lazy pipeline slots.

use super::{
  TigerAddPackResKernel, TigerAvgPool5HKernel, TigerAvgPoolAddHKernel, TigerConcatTransposeKernel,
  TigerDwConvNormHKernel, TigerDwConvNormImsF32Kernel, TigerDwConvNormImsHKernel,
  TigerDwConvNormKernel, TigerDwConvNormPairHKernel, TigerDwConvNormPairKernel, TigerGlobLnKernel,
  TigerGlobLnToHKernel, TigerLnAddResInplaceKernel, TigerLnAddResPackKernel,
  TigerLnAddResTransposeKernel, TigerOutProjPostKernel, TigerQkvPostKernel,
  TigerQkvPostTiledKernel, TigerScatterCtxKernel, TigerSoftmaxRowsKernel,
};
use crate::gpu::kernel::{Abi, Frag, Scalar, Slots, interface};

/// Shared Tiger scalar/vec2 helpers (Chan merge, safe sigmoid, PReLU, F16x2 pack).
pub(super) static TIGER_COMMON: Frag =
  Frag { src: include_str!("tiger_common.wgsl"), uses: &[&super::ACTIVATIONS] };
/// Shared workgroup Chan/Welford moment reductions parameterized by `WG`.
pub(super) static TIGER_MOMENTS: Frag =
  Frag { src: include_str!("tiger_moments.wgsl"), uses: &[&TIGER_COMMON] };
/// Paired equal-length Chan/Welford moment reduction parameterized by `WG`.
pub(super) static TIGER_MOMENTS_PAIR: Frag =
  Frag { src: include_str!("tiger_moments_pair.wgsl"), uses: &[&TIGER_MOMENTS] };
/// Shared adaptive average pool 1D source range helper.
pub(super) static TIGER_AVG_POOL: Frag =
  Frag { src: include_str!("tiger_avg_pool.wgsl"), uses: &[] };
/// Shared Q/K/V padding zeroer for `qkv_post` and `qkv_post_tiled`.
pub(super) static TIGER_QKV_COMMON: Frag =
  Frag { src: include_str!("tiger_qkv_common.wgsl"), uses: &[] };
/// Shared 64-thread LayerNorm4D(eps=1e-5) moments helper for Tiger residual kernels.
pub(super) static TIGER_LN_STATS: Frag = Frag {
  src: include_str!("tiger_ln_stats.wgsl"),
  uses: &[&TIGER_COMMON, &super::GEMM_RED256, &super::GEMM_SUM64],
};
/// Shared packed F16x2 depthwise Conv1d stats and apply passes.
pub(super) static TIGER_DW_H_CONV: Frag =
  Frag { src: include_str!("tiger_dw_h_conv.wgsl"), uses: &[&TIGER_COMMON] };
/// Packed F16x2 store helper for `dw_conv_norm_ims_h`.
pub(super) static TIGER_IMS_STORE_H: Frag = Frag {
  src: "fn ims_store(idx: u32, v: vec2<f32>) { imh_out[idx] = pack_f16x2(v); }",
  uses: &[&TIGER_COMMON],
};
/// F32 store helper for `dw_conv_norm_ims_h_f32`.
pub(super) static TIGER_IMS_STORE_F32: Frag =
  Frag { src: "fn ims_store(idx: u32, v: vec2<f32>) { imh_out[idx] = v; }", uses: &[] };

/// Packed `dw_conv_norm` / `dw_conv_norm_h` flags (`stride: 0..4`, `kernel: 4..8`,
/// `has_bias: 8..9`, `do_sig: 9..10`, `do_relu: 10..11`, `skip_norm: 11..12`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub(in crate::gpu) struct TigerDwConvFlags(u32);

// SAFETY: `repr(transparent)` over a single `u32`.
unsafe impl Scalar for TigerDwConvFlags {
  const WGSL: &'static str = "u32";
  const MSL: &'static str = "uint";
}

impl TigerDwConvFlags {
  /// Returns `None` when any value does not fit in its bit field.
  pub(in crate::gpu) const fn new(
    stride: usize,
    kernel: usize,
    has_bias: usize,
    do_sig: usize,
    do_relu: usize,
    skip_norm: usize,
  ) -> Option<Self> {
    if (stride as u64) >> 4 != 0
      || (kernel as u64) >> 4 != 0
      || (has_bias as u64) >> 1 != 0
      || (do_sig as u64) >> 1 != 0
      || (do_relu as u64) >> 1 != 0
      || (skip_norm as u64) >> 1 != 0
    {
      return None;
    }
    Some(Self(
      (stride as u32)
        | ((kernel as u32) << 4)
        | ((has_bias as u32) << 8)
        | ((do_sig as u32) << 9)
        | ((do_relu as u32) << 10)
        | ((skip_norm as u32) << 11),
    ))
  }

  #[cfg(test)]
  pub(in crate::gpu) const fn stride(self) -> u32 {
    self.0 & 0xf
  }

  #[cfg(test)]
  pub(in crate::gpu) const fn kernel(self) -> u32 {
    (self.0 >> 4) & 0xf
  }

  #[cfg(test)]
  pub(in crate::gpu) const fn has_bias(self) -> u32 {
    (self.0 >> 8) & 1
  }

  #[cfg(test)]
  pub(in crate::gpu) const fn do_sig(self) -> u32 {
    (self.0 >> 9) & 1
  }

  #[cfg(test)]
  pub(in crate::gpu) const fn do_relu(self) -> u32 {
    (self.0 >> 10) & 1
  }

  #[cfg(test)]
  pub(in crate::gpu) const fn skip_norm(self) -> u32 {
    (self.0 >> 11) & 1
  }
}

pub(in crate::gpu) static TIGER_DW_CONV_FLAGS: Frag = Frag {
  uses: &[],
  src: concat!(
    "fn tdw_stride(x: u32) -> u32 { return extractBits(x, 0u, 4u); }\n",
    "fn tdw_kernel(x: u32) -> u32 { return extractBits(x, 4u, 4u); }\n",
    "fn tdw_has_bias(x: u32) -> u32 { return extractBits(x, 8u, 1u); }\n",
    "fn tdw_do_sig(x: u32) -> u32 { return extractBits(x, 9u, 1u); }\n",
    "fn tdw_do_relu(x: u32) -> u32 { return extractBits(x, 10u, 1u); }\n",
    "fn tdw_skip_norm(x: u32) -> u32 { return extractBits(x, 11u, 1u); }\n",
  ),
};

/// Packed `scatter_ctx` head offset and last-head flag (`h_off: 0..16`, `is_last: 16..17`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub(in crate::gpu) struct TigerScatterFlag(u32);

// SAFETY: `repr(transparent)` over a single `u32`.
unsafe impl Scalar for TigerScatterFlag {
  const WGSL: &'static str = "u32";
  const MSL: &'static str = "uint";
}

impl TigerScatterFlag {
  /// Returns `None` when any value does not fit in its bit field.
  pub(in crate::gpu) const fn new(h_off: usize, is_last: usize) -> Option<Self> {
    if (h_off as u64) >> 16 != 0 || (is_last as u64) >> 1 != 0 {
      return None;
    }
    Some(Self((h_off as u32) | ((is_last as u32) << 16)))
  }

  #[cfg(test)]
  pub(in crate::gpu) const fn h_off(self) -> u32 {
    self.0 & 0xffff
  }

  #[cfg(test)]
  pub(in crate::gpu) const fn is_last(self) -> u32 {
    (self.0 >> 16) & 1
  }
}

pub(in crate::gpu) static TIGER_SCATTER_FLAG: Frag = Frag {
  uses: &[],
  src: concat!(
    "fn tsc_h_off(x: u32) -> u32 { return extractBits(x, 0u, 16u); }\n",
    "fn tsc_is_last(x: u32) -> u32 { return extractBits(x, 16u, 1u); }\n",
  ),
};

pub(super) const fn tiger_grid_2d(groups: u32) -> [u32; 3] {
  let x = if groups == 0 {
    1
  } else if groups > 65535 {
    65535
  } else {
    groups
  };
  let y = groups.div_ceil(65535);
  let y = if y == 0 { 1 } else { y };
  [x, y, 1]
}

interface! {
  /// Per-sequence `GlobLN(1, c, eps)` + optional `PReLU` in place over F32 `[other, len, c]`.
  pub(in crate::gpu) TigerGlobLn,
  TigerGlobLnParams {
    len: u32,
    c: u32,
    eps: f32,
    do_prelu: u32,
    prelu_alpha: f32,
    other_len: u32,
  },
  TigerGlobLnBind {
    gln_x: read_write f32,
    gln_w: read f32,
    gln_b: read f32,
  },
}

interface! {
  /// Per-sequence `GlobLN` + optional `PReLU` reading F32 and writing packed F16x2 `u32` pairs.
  pub(in crate::gpu) TigerGlobLnToH,
  params: TigerGlobLn,
  TigerGlobLnToHBind {
    gh_x: read vec2<f32>,
    gh_w: read vec2<f32>,
    gh_b: read vec2<f32>,
    gh_out: read_write u32,
  },
}

interface! {
  /// Adaptive average pool 1D summing 5 packed F16x2 pyramid levels into F32 output.
  pub(in crate::gpu) TigerAvgPool5H,
  TigerAvgPool5HParams {
    other_len: u32,
    c: u32,
    dst_len: u32,
    len0: u32,
    len1: u32,
    len2: u32,
    len3: u32,
    len4: u32,
  },
  TigerAvgPool5HBind {
    aph_s0: read u32,
    aph_s1: read u32,
    aph_s2: read u32,
    aph_s3: read u32,
    aph_s4: read u32,
    aph_out: read_write vec2<f32>,
  },
}

interface! {
  /// Generic adaptive average pool 1D add for depth != 5 (packed F16x2 source -> F32 dst).
  pub(in crate::gpu) TigerAvgPoolAddH,
  TigerAvgPoolAddHParams {
    other_len: u32,
    c: u32,
    dst_len: u32,
    src_len: u32,
    overwrite: u32,
  },
  TigerAvgPoolAddHBind {
    apa_src: read u32,
    apa_out: read_write vec2<f32>,
  },
}

interface! {
  /// Optional `concat_block` fused with `[d0, d1, d_k] -> [d1, d0, d_k]` transpose.
  pub(in crate::gpu) TigerConcatTranspose,
  TigerConcatTransposeParams {
    d0: u32,
    d1: u32,
    d: u32,
    d_k: u32,
    prelu_alpha: f32,
    do_concat: u32,
    mix_stride: u32,
  },
  TigerConcatTransposeBind {
    ct_mix: read f32,
    ct_x: read f32,
    ct_w: read f32,
    ct_b: read f32,
    ct_dst: read_write f32,
  },
}

interface! {
  /// Residual add and stride pack from `ap_src` (`d_n`) + `ap_res` (`d_k`) -> `ap_dst` (`d_k`).
  pub(in crate::gpu) TigerAddPackRes,
  TigerAddPackResParams {
    rows: u32,
    d: u32,
    d_n: u32,
    d_k: u32,
  },
  TigerAddPackResBind {
    ap_src: read f32,
    ap_res: read f32,
    ap_dst: read_write f32,
  },
}

interface! {
  /// Fused Q/K/V `PReLU` + `LayerNorm4D(eps=1e-5)` into padded `Q`, `K`, and transposed `V^T`.
  pub(in crate::gpu) TigerQkvPost,
  TigerQkvPostParams {
    seq_len: u32,
    other_len: u32,
    hc: u32,
    vh: u32,
    qkv_all_n: u32,
    qk_dim_p: u32,
    seq_len_k: u32,
    head_idx: u32,
  },
  TigerQkvPostBind {
    qp_in: read f32,
    qp_hp: read f32,
    qp_q: read_write f32,
    qp_k: read_write f32,
    qp_vt: read_write f32,
  },
}

interface! {
  /// Row softmax over `sm_s [seq_len, scores_ld]`, zeroing `[seq_len..seq_len_k)`.
  pub(in crate::gpu) TigerSoftmaxRows,
  TigerSoftmaxRowsParams {
    seq_len: u32,
    scores_ld: u32,
    seq_len_k: u32,
    scale: f32,
  },
  TigerSoftmaxRowsBind {
    sm_s: read_write f32,
  },
}

interface! {
  /// Scatters head context `sc_ctx [seq_len, v_dim_n]` into `sc_out [other_len, seq_len, d_k]`.
  pub(in crate::gpu) TigerScatterCtx,
  TigerScatterCtxParams {
    seq_len: u32,
    other_len: u32,
    vh: u32,
    v_dim_n: u32,
    d_k: u32,
    head_flag: TigerScatterFlag,
    d: u32,
  },
  TigerScatterCtxBind {
    sc_ctx: read f32,
    sc_out: read_write f32,
  },
}

interface! {
  /// F32 depthwise `Conv1d` + optional `GlobLN` (`skip_norm` path used by `globalatt.dw`).
  pub(in crate::gpu) TigerDwConv,
  TigerDwConvParams {
    in_len: u32,
    c: u32,
    flags: TigerDwConvFlags,
    other_len: u32,
    eps: f32,
  },
  TigerDwConvBind {
    dw_x: read f32,
    dw_w: read f32,
    dw_b: read f32,
    dw_nw: read f32,
    dw_nb: read f32,
    dw_out: read_write f32,
  },
}

interface! {
  /// Packed F16x2 depthwise `Conv1d` + `GlobLN`.
  pub(in crate::gpu) TigerDwConvH,
  params: TigerDwConv,
  TigerDwConvHBind {
    dw_x: read u32,
    dw_w: read vec2<f32>,
    dw_b: read f32,
    dw_nw: read vec2<f32>,
    dw_nb: read vec2<f32>,
    dw_out: read_write u32,
  },
}

interface! {
  /// Fused IMS gate + val depthwise conv reading F32 input and writing packed F16x2 `u32` pairs.
  pub(in crate::gpu) TigerDwPair,
  TigerDwPairParams {
    in_len: u32,
    c: u32,
    kernel: u32,
    other_len: u32,
    eps: f32,
  },
  TigerDwPairBind {
    gp_x: read f32,
    gp_p: read f32,
    gp_gv: read_write u32,
  },
}

interface! {
  /// Fused IMS gate + val depthwise conv reading packed F16x2 input and writing `vec2<u32>`.
  pub(in crate::gpu) TigerDwPairH,
  params: TigerDwPair,
  TigerDwPairHBind {
    gph_x: read u32,
    gph_p: read vec2<f32>,
    gph_gv: read_write vec2<u32>,
  },
}

interface! {
  /// Fused `InjectionMultiSum` reading packed F16x2 and writing packed F16x2 output.
  pub(in crate::gpu) TigerDwImsH,
  TigerDwImsParams {
    loc_len: u32,
    glo_len: u32,
    c: u32,
    kernel: u32,
    other_len: u32,
    eps: f32,
  },
  TigerDwImsHBind {
    dw_x: read u32,
    dw_w: read vec2<f32>,
    imh_nw: read vec2<f32>,
    imh_nb: read vec2<f32>,
    imh_gv: read vec2<u32>,
    imh_out: read_write u32,
  },
}

interface! {
  /// Fused `InjectionMultiSum` reading packed F16x2 and writing F32 `vec2<f32>` output.
  pub(in crate::gpu) TigerDwImsF32,
  params: TigerDwImsH,
  TigerDwImsF32Bind {
    dw_x: read u32,
    dw_w: read vec2<f32>,
    imh_nw: read vec2<f32>,
    imh_nb: read vec2<f32>,
    imh_gv: read vec2<u32>,
    imh_out: read_write vec2<f32>,
  },
}

interface! {
  /// Fused `out_proj` `PReLU` + `LayerNorm4D(eps=1e-5)` + residual add into `ln_dst`.
  pub(in crate::gpu) TigerOutProjPost,
  TigerOutProjPostParams {
    rows: u32,
    d: u32,
    d_n: u32,
    d_k: u32,
    prelu_alpha: f32,
  },
  TigerOutProjPostBind {
    ln_src: read f32,
    ln_nw: read f32,
    ln_nb: read f32,
    ln_dst: read_write f32,
  },
}

interface! {
  /// `LayerNorm4D(ln_src, eps=1e-5) + ln_res` transposed `[d0, d1, d_k] -> [d1, d0, d_k]`.
  pub(in crate::gpu) TigerLnAddResTranspose,
  TigerLnAddResTransposeParams {
    d0: u32,
    d1: u32,
    d: u32,
    d_k: u32,
  },
  TigerLnAddResTransposeBind {
    ln_src: read f32,
    ln_res: read f32,
    ln_nw: read f32,
    ln_nb: read f32,
    ln_dst: read_write f32,
  },
}

interface! {
  /// In-place `ln_dst += LayerNorm4D(ln_src, eps=1e-5)`.
  pub(in crate::gpu) TigerLnAddResInplace,
  TigerLnResParams {
    rows: u32,
    d: u32,
    d_k: u32,
  },
  TigerLnAddResInplaceBind {
    ln_src: read f32,
    ln_nw: read f32,
    ln_nb: read f32,
    ln_dst: read_write f32,
  },
}

interface! {
  /// Final-iteration `ln_dst = ln_res + LayerNorm4D(ln_src, eps=1e-5)` packed `[rows, d]`.
  pub(in crate::gpu) TigerLnAddResPack,
  params: TigerLnAddResInplace,
  TigerLnAddResPackBind {
    ln_src: read f32,
    ln_res: read f32,
    ln_nw: read f32,
    ln_nb: read f32,
    ln_dst: read_write f32,
  },
}

/// Shared explicit layouts and lazy pipeline caches for DBS-TIGER-DnR kernels.
pub(in crate::gpu) struct Tiger {
  pub(in crate::gpu) glob_ln_abi: Abi<TigerGlobLn>,
  pub(in crate::gpu) glob_ln: Slots<TigerGlobLnKernel>,
  pub(in crate::gpu) glob_ln_to_h_abi: Abi<TigerGlobLnToH>,
  pub(in crate::gpu) glob_ln_to_h: Slots<TigerGlobLnToHKernel>,
  pub(in crate::gpu) dw_conv_abi: Abi<TigerDwConv>,
  pub(in crate::gpu) dw_conv_norm: Slots<TigerDwConvNormKernel>,
  pub(in crate::gpu) dw_conv_h_abi: Abi<TigerDwConvH>,
  pub(in crate::gpu) dw_conv_norm_h: Slots<TigerDwConvNormHKernel>,
  pub(in crate::gpu) dw_pair_abi: Abi<TigerDwPair>,
  pub(in crate::gpu) dw_conv_norm_pair: Slots<TigerDwConvNormPairKernel>,
  pub(in crate::gpu) dw_pair_h_abi: Abi<TigerDwPairH>,
  pub(in crate::gpu) dw_conv_norm_pair_h: Slots<TigerDwConvNormPairHKernel>,
  pub(in crate::gpu) dw_ims_h_abi: Abi<TigerDwImsH>,
  pub(in crate::gpu) dw_conv_norm_ims_h: Slots<TigerDwConvNormImsHKernel>,
  pub(in crate::gpu) dw_ims_f32_abi: Abi<TigerDwImsF32>,
  pub(in crate::gpu) dw_conv_norm_ims_f32: Slots<TigerDwConvNormImsF32Kernel>,
  pub(in crate::gpu) avg_pool5_h_abi: Abi<TigerAvgPool5H>,
  pub(in crate::gpu) avg_pool5_h: Slots<TigerAvgPool5HKernel>,
  pub(in crate::gpu) avg_pool_add_h_abi: Abi<TigerAvgPoolAddH>,
  pub(in crate::gpu) avg_pool_add_h: Slots<TigerAvgPoolAddHKernel>,
  pub(in crate::gpu) concat_transpose_abi: Abi<TigerConcatTranspose>,
  pub(in crate::gpu) concat_transpose: Slots<TigerConcatTransposeKernel>,
  pub(in crate::gpu) add_pack_res_abi: Abi<TigerAddPackRes>,
  pub(in crate::gpu) add_pack_res: Slots<TigerAddPackResKernel>,
  pub(in crate::gpu) qkv_post_abi: Abi<TigerQkvPost>,
  pub(in crate::gpu) qkv_post: Slots<TigerQkvPostKernel>,
  pub(in crate::gpu) qkv_post_tiled: Slots<TigerQkvPostTiledKernel>,
  pub(in crate::gpu) softmax_rows_abi: Abi<TigerSoftmaxRows>,
  pub(in crate::gpu) softmax_rows: Slots<TigerSoftmaxRowsKernel>,
  pub(in crate::gpu) scatter_ctx_abi: Abi<TigerScatterCtx>,
  pub(in crate::gpu) scatter_ctx: Slots<TigerScatterCtxKernel>,
  pub(in crate::gpu) out_proj_post_abi: Abi<TigerOutProjPost>,
  pub(in crate::gpu) out_proj_post: Slots<TigerOutProjPostKernel>,
  pub(in crate::gpu) ln_add_res_transpose_abi: Abi<TigerLnAddResTranspose>,
  pub(in crate::gpu) ln_add_res_transpose: Slots<TigerLnAddResTransposeKernel>,
  pub(in crate::gpu) ln_add_res_inplace_abi: Abi<TigerLnAddResInplace>,
  pub(in crate::gpu) ln_add_res_inplace: Slots<TigerLnAddResInplaceKernel>,
  pub(in crate::gpu) ln_add_res_pack_abi: Abi<TigerLnAddResPack>,
  pub(in crate::gpu) ln_add_res_pack: Slots<TigerLnAddResPackKernel>,
}

impl Tiger {
  /// Allocates explicit layouts without compiling shaders; pipelines compile lazily on first use.
  pub(in crate::gpu) fn new(device: &wgpu::Device) -> Self {
    Self {
      glob_ln_abi: Abi::new(device),
      glob_ln: Slots::new(),
      glob_ln_to_h_abi: Abi::new(device),
      glob_ln_to_h: Slots::new(),
      dw_conv_abi: Abi::new(device),
      dw_conv_norm: Slots::new(),
      dw_conv_h_abi: Abi::new(device),
      dw_conv_norm_h: Slots::new(),
      dw_pair_abi: Abi::new(device),
      dw_conv_norm_pair: Slots::new(),
      dw_pair_h_abi: Abi::new(device),
      dw_conv_norm_pair_h: Slots::new(),
      dw_ims_h_abi: Abi::new(device),
      dw_conv_norm_ims_h: Slots::new(),
      dw_ims_f32_abi: Abi::new(device),
      dw_conv_norm_ims_f32: Slots::new(),
      avg_pool5_h_abi: Abi::new(device),
      avg_pool5_h: Slots::new(),
      avg_pool_add_h_abi: Abi::new(device),
      avg_pool_add_h: Slots::new(),
      concat_transpose_abi: Abi::new(device),
      concat_transpose: Slots::new(),
      add_pack_res_abi: Abi::new(device),
      add_pack_res: Slots::new(),
      qkv_post_abi: Abi::new(device),
      qkv_post: Slots::new(),
      qkv_post_tiled: Slots::new(),
      softmax_rows_abi: Abi::new(device),
      softmax_rows: Slots::new(),
      scatter_ctx_abi: Abi::new(device),
      scatter_ctx: Slots::new(),
      out_proj_post_abi: Abi::new(device),
      out_proj_post: Slots::new(),
      ln_add_res_transpose_abi: Abi::new(device),
      ln_add_res_transpose: Slots::new(),
      ln_add_res_inplace_abi: Abi::new(device),
      ln_add_res_inplace: Slots::new(),
      ln_add_res_pack_abi: Abi::new(device),
      ln_add_res_pack: Slots::new(),
    }
  }
}
