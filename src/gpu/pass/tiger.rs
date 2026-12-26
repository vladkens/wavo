// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::super::{Buffer, Gpu, Linear, LinearWeight, kernels};
use super::Pass;

fn tiger(gpu: &Gpu) -> &kernels::Tiger {
  gpu.kernels.tiger.get_or_init(|| kernels::Tiger::new(&gpu.device))
}

/// Constructs a temporary [`Linear`] view over an activation buffer `[n_pad, k]` (already padded
/// to `k % 32 == 0` and `n_pad % 64 == 0`) with zeroed `bias` for `Pass::gemm`.
pub(crate) fn tiger_linear_view(weight: &Buffer, bias: &Buffer, cols: usize, k: usize) -> Linear {
  assert!(k.is_multiple_of(32), "tiger_linear_view k={k} must be a multiple of 32");
  let n = cols.next_multiple_of(64);
  let out_cols = if cols.is_multiple_of(32) { cols } else { n };
  Linear {
    n,
    cols: out_cols,
    k,
    src_k: 0,
    dual: 0,
    fits_f16: true,
    weight: LinearWeight::F32(weight.clone()),
    bias: bias.clone(),
  }
}

/// Parameters for [`Pass::tiger_glob_ln`].
#[derive(Clone, Copy)]
pub(crate) struct TigerGlobLnArgs {
  pub other: usize,
  pub len: usize,
  pub c: usize,
  pub eps: f32,
  pub prelu: Option<f32>,
}

/// Parameters for [`Pass::tiger_dw_conv_norm`].
#[derive(Clone, Copy)]
pub(crate) struct TigerDwConvArgs {
  pub other: usize,
  pub in_len: usize,
  pub c: usize,
  pub kernel: usize,
  pub stride: usize,
  pub sigmoid: bool,
  pub relu: bool,
}

/// Parameters for [`Pass::tiger_dw_conv_norm_pair`].
#[derive(Clone, Copy)]
pub(crate) struct TigerConvDims {
  pub other: usize,
  pub in_len: usize,
  pub c: usize,
  pub kernel: usize,
}

/// Parameters for [`Pass::tiger_dw_conv_norm_ims_h`].
#[derive(Clone, Copy)]
pub(crate) struct TigerImsArgs {
  pub other: usize,
  pub local_len: usize,
  pub global_len: usize,
  pub c: usize,
  pub kernel: usize,
}

/// Parameters for [`Pass::tiger_avg_pool_add_h`].
#[derive(Clone, Copy)]
pub(crate) struct TigerAvgPoolArgs {
  pub other: usize,
  pub c: usize,
  pub src_len: usize,
  pub dst_len: usize,
  pub overwrite: bool,
}

/// Transpose shape shared by [`Pass::tiger_concat_transpose`] and
/// [`Pass::tiger_ln_add_res_transpose`].
#[derive(Clone, Copy)]
pub(crate) struct TigerTransposeDims {
  pub d0: usize,
  pub d1: usize,
  pub d: usize,
  pub d_k: usize,
}

/// Pack dimensions shared by [`Pass::tiger_add_pack_res`] and [`Pass::tiger_out_proj_post`].
#[derive(Clone, Copy)]
pub(crate) struct TigerPackDims {
  pub rows: usize,
  pub d: usize,
  pub d_n: usize,
  pub d_k: usize,
}

/// Dimensions shared by [`Pass::tiger_ln_add_res_inplace`] and [`Pass::tiger_ln_add_res_pack`].
#[derive(Clone, Copy)]
pub(crate) struct TigerLnResDims {
  pub rows: usize,
  pub d: usize,
  pub d_k: usize,
}

/// Parameters for [`Pass::tiger_qkv_post`].
#[derive(Clone, Copy)]
pub(crate) struct TigerQkvPostArgs {
  pub seq_len: usize,
  pub other_len: usize,
  pub hc: usize,
  pub vh: usize,
  pub qkv_all_n: usize,
  pub qk_dim_p: usize,
  pub seq_len_k: usize,
  pub head_idx: usize,
}

/// Parameters for [`Pass::tiger_scatter_ctx`].
#[derive(Clone, Copy)]
pub(crate) struct TigerScatterCtxArgs {
  pub seq_len: usize,
  pub other_len: usize,
  pub vh: usize,
  pub v_dim_n: usize,
  pub d: usize,
  pub d_k: usize,
  pub head_idx: usize,
  pub is_last: bool,
}

fn glob_ln_params(args: TigerGlobLnArgs) -> kernels::TigerGlobLnParams {
  let (do_prelu, prelu_alpha) = match args.prelu {
    Some(a) => (1u32, a),
    None => (0u32, 0.0),
  };
  kernels::TigerGlobLnParams {
    len: args.len as u32,
    c: args.c as u32,
    eps: args.eps,
    do_prelu,
    prelu_alpha,
    other_len: args.other as u32,
  }
}

fn dw_conv_params(
  args: TigerDwConvArgs,
  has_bias: bool,
  has_norm: bool,
) -> kernels::TigerDwConvParams {
  let flags = kernels::TigerDwConvFlags::new(
    args.stride,
    args.kernel,
    has_bias as usize,
    args.sigmoid as usize,
    args.relu as usize,
    (!has_norm) as usize,
  )
  .expect("tiger dw_conv flags out of range");
  kernels::TigerDwConvParams {
    in_len: args.in_len as u32,
    c: args.c as u32,
    flags,
    other_len: args.other as u32,
    eps: 1e-8,
  }
}

fn pair_conv_params(args: TigerConvDims) -> kernels::TigerDwPairParams {
  kernels::TigerDwPairParams {
    in_len: args.in_len as u32,
    c: args.c as u32,
    kernel: args.kernel as u32,
    other_len: args.other as u32,
    eps: 1e-8,
  }
}

impl Pass<'_> {
  /// Per-sequence `GlobLN(1, c, eps)` in place over `x` `[other, len, c]`, with optional `PReLU`.
  pub(crate) fn tiger_glob_ln(
    &mut self,
    x: &Buffer,
    nw: &Buffer,
    nb: &Buffer,
    args: TigerGlobLnArgs,
  ) {
    let t = tiger(self.gpu);
    self.run_portable(
      kernels::TigerGlobLnKernel,
      &t.glob_ln_abi,
      &t.glob_ln,
      &kernels::TigerGlobLnBind { gln_x: x, gln_w: nw, gln_b: nb },
      &glob_ln_params(args),
    );
  }

  /// Per-sequence `GlobLN(1, c, eps)` + optional `PReLU` reading F32 `x` and writing packed
  /// F16x2 `u32` pairs to `out_h`.
  pub(crate) fn tiger_glob_ln_to_h(
    &mut self,
    x: &Buffer,
    nw: &Buffer,
    nb: &Buffer,
    out_h: &Buffer,
    args: TigerGlobLnArgs,
  ) {
    let t = tiger(self.gpu);
    self.run_portable(
      kernels::TigerGlobLnToHKernel,
      &t.glob_ln_to_h_abi,
      &t.glob_ln_to_h,
      &kernels::TigerGlobLnToHBind { gh_x: x, gh_w: nw, gh_b: nb, gh_out: out_h },
      &glob_ln_params(args),
    );
  }

  /// Depthwise `Conv1d` (`k=1|5`, `stride=1|2`, `pad=k/2`) + optional `ReLU` over F32
  /// `[other, in_len, c]` (`skip_norm` path used by `globalatt.dw`).
  pub(crate) fn tiger_dw_conv_norm(
    &mut self,
    x: &Buffer,
    dw_w: &Buffer,
    dw_b: Option<&Buffer>,
    norm: Option<(&Buffer, &Buffer)>,
    out: &Buffer,
    args: TigerDwConvArgs,
  ) {
    let b_buf = dw_b.unwrap_or(&self.gpu.spare);
    let (nw, nb) = norm.unwrap_or((&self.gpu.spare, &self.gpu.spare));
    let t = tiger(self.gpu);
    self.run_portable(
      kernels::TigerDwConvNormKernel,
      &t.dw_conv_abi,
      &t.dw_conv_norm,
      &kernels::TigerDwConvBind { dw_x: x, dw_w, dw_b: b_buf, dw_nw: nw, dw_nb: nb, dw_out: out },
      &dw_conv_params(args, dw_b.is_some(), norm.is_some()),
    );
  }

  /// Depthwise `Conv1d` + `GlobLN` over packed F16x2 `u32` input and output buffers.
  pub(crate) fn tiger_dw_conv_norm_h(
    &mut self,
    x_h: &Buffer,
    dw_w: &Buffer,
    dw_b: Option<&Buffer>,
    (nw, nb): (&Buffer, &Buffer),
    out_h: &Buffer,
    args: TigerDwConvArgs,
  ) {
    let b_buf = dw_b.unwrap_or(&self.gpu.spare);
    let t = tiger(self.gpu);
    self.run_portable(
      kernels::TigerDwConvNormHKernel,
      &t.dw_conv_h_abi,
      &t.dw_conv_norm_h,
      &kernels::TigerDwConvHBind {
        dw_x: x_h,
        dw_w,
        dw_b: b_buf,
        dw_nw: nw,
        dw_nb: nb,
        dw_out: out_h,
      },
      &dw_conv_params(args, dw_b.is_some(), true),
    );
  }

  /// Fused IMS `gate` + `val` depthwise conv reading F32 `x` and packing `(gate, val)` as F16x2
  /// `u32` pairs into `out_gv`.
  pub(crate) fn tiger_dw_conv_norm_pair(
    &mut self,
    x: &Buffer,
    params_buf: &Buffer,
    out_gv: &Buffer,
    args: TigerConvDims,
  ) {
    let t = tiger(self.gpu);
    self.run_portable(
      kernels::TigerDwConvNormPairKernel,
      &t.dw_pair_abi,
      &t.dw_conv_norm_pair,
      &kernels::TigerDwPairBind { gp_x: x, gp_p: params_buf, gp_gv: out_gv },
      &pair_conv_params(args),
    );
  }

  /// Fused IMS `gate` + `val` depthwise conv reading packed F16x2 `x_h` and packing `(gate, val)`
  /// as F16x2 `u32` pairs into `out_gv`.
  pub(crate) fn tiger_dw_conv_norm_pair_h(
    &mut self,
    x_h: &Buffer,
    params_buf: &Buffer,
    out_gv: &Buffer,
    args: TigerConvDims,
  ) {
    let t = tiger(self.gpu);
    self.run_portable(
      kernels::TigerDwConvNormPairHKernel,
      &t.dw_pair_h_abi,
      &t.dw_conv_norm_pair_h,
      &kernels::TigerDwPairHBind { gph_x: x_h, gph_p: params_buf, gph_gv: out_gv },
      &pair_conv_params(args),
    );
  }

  /// Fused `InjectionMultiSum` reading packed F16x2 `local_h` and `g_gv`, writing packed F16x2
  /// `out_h` (or F32 `out_h` when `out_f32` is true for the final `last[0]` level before
  /// `proj_out`).
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn tiger_dw_conv_norm_ims_h(
    &mut self,
    local_h: &Buffer,
    dw_w: &Buffer,
    (nw, nb): (&Buffer, &Buffer),
    g_gv: &Buffer,
    out: &Buffer,
    args: TigerImsArgs,
    out_f32: bool,
  ) {
    let params = kernels::TigerDwImsParams {
      loc_len: args.local_len as u32,
      glo_len: args.global_len as u32,
      c: args.c as u32,
      kernel: args.kernel as u32,
      other_len: args.other as u32,
      eps: 1e-8,
    };
    let t = tiger(self.gpu);
    if out_f32 {
      self.run_portable(
        kernels::TigerDwConvNormImsF32Kernel,
        &t.dw_ims_f32_abi,
        &t.dw_conv_norm_ims_f32,
        &kernels::TigerDwImsF32Bind {
          dw_x: local_h,
          dw_w,
          imh_nw: nw,
          imh_nb: nb,
          imh_gv: g_gv,
          imh_out: out,
        },
        &params,
      );
    } else {
      self.run_portable(
        kernels::TigerDwConvNormImsHKernel,
        &t.dw_ims_h_abi,
        &t.dw_conv_norm_ims_h,
        &kernels::TigerDwImsHBind {
          dw_x: local_h,
          dw_w,
          imh_nw: nw,
          imh_nb: nb,
          imh_gv: g_gv,
          imh_out: out,
        },
        &params,
      );
    }
  }

  /// Sums 5 packed F16x2 `adaptive_avg_pool1d` pyramid levels into F32 `out` `[other, dst_len, c]`.
  pub(crate) fn tiger_avg_pool5_h(
    &mut self,
    levels: [&Buffer; 5],
    lens: [usize; 5],
    out: &Buffer,
    other: usize,
    c: usize,
    dst_len: usize,
  ) {
    let t = tiger(self.gpu);
    self.run_portable(
      kernels::TigerAvgPool5HKernel,
      &t.avg_pool5_h_abi,
      &t.avg_pool5_h,
      &kernels::TigerAvgPool5HBind {
        aph_s0: levels[0],
        aph_s1: levels[1],
        aph_s2: levels[2],
        aph_s3: levels[3],
        aph_s4: levels[4],
        aph_out: out,
      },
      &kernels::TigerAvgPool5HParams {
        other_len: other as u32,
        c: c as u32,
        dst_len: dst_len as u32,
        len0: lens[0] as u32,
        len1: lens[1] as u32,
        len2: lens[2] as u32,
        len3: lens[3] as u32,
        len4: lens[4] as u32,
      },
    );
  }

  /// Accumulates one packed F16x2 `adaptive_avg_pool1d` level into F32 `out`.
  pub(crate) fn tiger_avg_pool_add_h(
    &mut self,
    src_h: &Buffer,
    out: &Buffer,
    args: TigerAvgPoolArgs,
  ) {
    let t = tiger(self.gpu);
    self.run_portable(
      kernels::TigerAvgPoolAddHKernel,
      &t.avg_pool_add_h_abi,
      &t.avg_pool_add_h,
      &kernels::TigerAvgPoolAddHBind { apa_src: src_h, apa_out: out },
      &kernels::TigerAvgPoolAddHParams {
        other_len: args.other as u32,
        c: args.c as u32,
        dst_len: args.dst_len as u32,
        src_len: args.src_len as u32,
        overwrite: args.overwrite as u32,
      },
    );
  }

  /// Optional `concat_block` fused with `[d0, d1, d_k] -> [d1, d0, d_k]` transpose.
  pub(crate) fn tiger_concat_transpose(
    &mut self,
    mixture: &Buffer,
    x: &Buffer,
    concat: Option<(&Buffer, &Buffer, f32)>,
    dst: &Buffer,
    dims: TigerTransposeDims,
  ) {
    let (w, b, do_concat, prelu_alpha) = match concat {
      Some((w, b, p)) => (w, b, 1u32, p),
      None => (&self.gpu.spare, &self.gpu.spare, 0u32, 0.0),
    };
    let t = tiger(self.gpu);
    self.run_portable(
      kernels::TigerConcatTransposeKernel,
      &t.concat_transpose_abi,
      &t.concat_transpose,
      &kernels::TigerConcatTransposeBind {
        ct_mix: mixture,
        ct_x: x,
        ct_w: w,
        ct_b: b,
        ct_dst: dst,
      },
      &kernels::TigerConcatTransposeParams {
        d0: dims.d0 as u32,
        d1: dims.d1 as u32,
        d: dims.d as u32,
        d_k: dims.d_k as u32,
        prelu_alpha,
        do_concat,
        mix_stride: dims.d as u32,
      },
    );
  }

  /// Residual add and stride pack from `src` (`d_n`) + `res` (`d_k`) -> `dst` (`d_k`).
  pub(crate) fn tiger_add_pack_res(
    &mut self,
    src: &Buffer,
    res: &Buffer,
    dst: &Buffer,
    dims: TigerPackDims,
  ) {
    let t = tiger(self.gpu);
    self.run_portable(
      kernels::TigerAddPackResKernel,
      &t.add_pack_res_abi,
      &t.add_pack_res,
      &kernels::TigerAddPackResBind { ap_src: src, ap_res: res, ap_dst: dst },
      &kernels::TigerAddPackResParams {
        rows: dims.rows as u32,
        d: dims.d as u32,
        d_n: dims.d_n as u32,
        d_k: dims.d_k as u32,
      },
    );
  }

  /// Fused Q/K/V `PReLU` + `LayerNorm4D(eps=1e-5)` straight into padded `q_pack`, `k_pack`, `v_t`.
  pub(crate) fn tiger_qkv_post(
    &mut self,
    qkv_all: &Buffer,
    head_params: &Buffer,
    q_pack: &Buffer,
    k_pack: &Buffer,
    v_t: &Buffer,
    args: TigerQkvPostArgs,
  ) {
    let bind = kernels::TigerQkvPostBind {
      qp_in: qkv_all,
      qp_hp: head_params,
      qp_q: q_pack,
      qp_k: k_pack,
      qp_vt: v_t,
    };
    let params = kernels::TigerQkvPostParams {
      seq_len: args.seq_len as u32,
      other_len: args.other_len as u32,
      hc: args.hc as u32,
      vh: args.vh as u32,
      qkv_all_n: args.qkv_all_n as u32,
      qk_dim_p: args.qk_dim_p as u32,
      seq_len_k: args.seq_len_k as u32,
      head_idx: args.head_idx as u32,
    };
    let t = tiger(self.gpu);
    if 2 * args.hc + args.vh <= 48 && args.hc <= 16 && args.vh <= 48 {
      self.run_portable(
        kernels::TigerQkvPostTiledKernel,
        &t.qkv_post_abi,
        &t.qkv_post_tiled,
        &bind,
        &params,
      );
    } else {
      self.run_portable(kernels::TigerQkvPostKernel, &t.qkv_post_abi, &t.qkv_post, &bind, &params);
    }
  }

  /// Row softmax over `scores [seq_len, scores_ld]`, zeroing `[seq_len..seq_len_k)`.
  pub(crate) fn tiger_softmax_rows(
    &mut self,
    scores: &Buffer,
    seq_len: usize,
    scores_ld: usize,
    seq_len_k: usize,
    scale: f32,
  ) {
    let t = tiger(self.gpu);
    self.run_portable(
      kernels::TigerSoftmaxRowsKernel,
      &t.softmax_rows_abi,
      &t.softmax_rows,
      &kernels::TigerSoftmaxRowsBind { sm_s: scores },
      &kernels::TigerSoftmaxRowsParams {
        seq_len: seq_len as u32,
        scores_ld: scores_ld as u32,
        seq_len_k: seq_len_k as u32,
        scale,
      },
    );
  }

  /// Scatters head context `ctx [seq_len, v_dim_n]` into `concat [other_len, seq_len, d_k]`.
  pub(crate) fn tiger_scatter_ctx(
    &mut self,
    ctx: &Buffer,
    concat: &Buffer,
    args: TigerScatterCtxArgs,
  ) {
    let head_flag = kernels::TigerScatterFlag::new(args.head_idx * args.vh, args.is_last as usize)
      .expect("tiger scatter_ctx head_flag out of range");
    let t = tiger(self.gpu);
    self.run_portable(
      kernels::TigerScatterCtxKernel,
      &t.scatter_ctx_abi,
      &t.scatter_ctx,
      &kernels::TigerScatterCtxBind { sc_ctx: ctx, sc_out: concat },
      &kernels::TigerScatterCtxParams {
        seq_len: args.seq_len as u32,
        other_len: args.other_len as u32,
        vh: args.vh as u32,
        v_dim_n: args.v_dim_n as u32,
        d_k: args.d_k as u32,
        head_flag,
        d: args.d as u32,
      },
    );
  }

  /// Fused `out_proj` `PReLU` + `LayerNorm4D(eps=1e-5)` + residual add into `dst`.
  pub(crate) fn tiger_out_proj_post(
    &mut self,
    src: &Buffer,
    nw: &Buffer,
    nb: &Buffer,
    dst: &Buffer,
    dims: TigerPackDims,
    prelu: f32,
  ) {
    let t = tiger(self.gpu);
    self.run_portable(
      kernels::TigerOutProjPostKernel,
      &t.out_proj_post_abi,
      &t.out_proj_post,
      &kernels::TigerOutProjPostBind { ln_src: src, ln_nw: nw, ln_nb: nb, ln_dst: dst },
      &kernels::TigerOutProjPostParams {
        rows: dims.rows as u32,
        d: dims.d as u32,
        d_n: dims.d_n as u32,
        d_k: dims.d_k as u32,
        prelu_alpha: prelu,
      },
    );
  }

  /// `LayerNorm4D(src, eps=1e-5) + res` written transposed `[d0, d1, d_k] -> [d1, d0, d_k]`.
  pub(crate) fn tiger_ln_add_res_transpose(
    &mut self,
    src: &Buffer,
    res: &Buffer,
    nw: &Buffer,
    nb: &Buffer,
    dst: &Buffer,
    dims: TigerTransposeDims,
  ) {
    let t = tiger(self.gpu);
    self.run_portable(
      kernels::TigerLnAddResTransposeKernel,
      &t.ln_add_res_transpose_abi,
      &t.ln_add_res_transpose,
      &kernels::TigerLnAddResTransposeBind {
        ln_src: src,
        ln_res: res,
        ln_nw: nw,
        ln_nb: nb,
        ln_dst: dst,
      },
      &kernels::TigerLnAddResTransposeParams {
        d0: dims.d0 as u32,
        d1: dims.d1 as u32,
        d: dims.d as u32,
        d_k: dims.d_k as u32,
      },
    );
  }

  /// In-place `dst += LayerNorm4D(src, eps=1e-5)` (intermediate separator iterations).
  pub(crate) fn tiger_ln_add_res_inplace(
    &mut self,
    src: &Buffer,
    nw: &Buffer,
    nb: &Buffer,
    dst: &Buffer,
    dims: TigerLnResDims,
  ) {
    let t = tiger(self.gpu);
    self.run_portable(
      kernels::TigerLnAddResInplaceKernel,
      &t.ln_add_res_inplace_abi,
      &t.ln_add_res_inplace,
      &kernels::TigerLnAddResInplaceBind { ln_src: src, ln_nw: nw, ln_nb: nb, ln_dst: dst },
      &kernels::TigerLnResParams { rows: dims.rows as u32, d: dims.d as u32, d_k: dims.d_k as u32 },
    );
  }

  /// Final-iteration `dst = res + LayerNorm4D(src, eps=1e-5)` written unpadded `[rows, d]`.
  pub(crate) fn tiger_ln_add_res_pack(
    &mut self,
    src: &Buffer,
    res: &Buffer,
    nw: &Buffer,
    nb: &Buffer,
    dst: &Buffer,
    dims: TigerLnResDims,
  ) {
    let t = tiger(self.gpu);
    self.run_portable(
      kernels::TigerLnAddResPackKernel,
      &t.ln_add_res_pack_abi,
      &t.ln_add_res_pack,
      &kernels::TigerLnAddResPackBind {
        ln_src: src,
        ln_res: res,
        ln_nw: nw,
        ln_nb: nb,
        ln_dst: dst,
      },
      &kernels::TigerLnResParams { rows: dims.rows as u32, d: dims.d as u32, d_k: dims.d_k as u32 },
    );
  }
}
