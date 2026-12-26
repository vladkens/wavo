// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Declarative GPU kernel interfaces, fragments, and tier chains built on [`super::kernel`].

use super::KernelId;
use super::kernel::{Abi, Candidate, Caps, Facts, Frag, Op, Slots, interface, kernels, packed};

mod attention;
mod cohere;
mod decode;
mod gemm;
mod gemma3;
mod gemma4;
#[cfg(test)]
mod ops_test;
mod qwen35;
mod qwen3_batch;
mod tiger;
mod zap;
pub(super) use attention::{
  ATTENTION_FAST, AttentionFast, AttentionFastBind, FLASH_COOP8, FLASH_F16, FLASH_F16_W32,
  FLASH_F16_W64, FLASH_PORTABLE, FLASH_SG, FlashCoop8, FlashCoop8Bind, FlashF16, FlashF16Bind,
  FlashParams, FlashVec4, FlashVec4Bind, RELATIVE_F16, RELATIVE_PORTABLE, RelativeF16,
  RelativeF16Bind, RelativeVec4, RelativeVec4Bind, Scores, ScoresBind, ScoresParams, Values,
  ValuesBind, ValuesParams, probe_flash_params,
};
#[cfg(test)]
pub(super) use attention::{
  ATTENTION_FAST_LDS, FLASH_COOP8_LDS, FLASH_F16_LDS, FLASH_LDS, FLASH_SG_LDS, PV_ACC_FK_32,
  PV_ACC_FK_F32, PV_ACC_RQ, PV_ACC_RR2, RELATIVE_16K_LDS, RELATIVE_F16_LDS, RELATIVE_LDS,
};
use attention::{COOP8_F32_ALIASES, ONLINE_SOFTMAX_FX};
#[cfg(not(test))]
use attention::{PV_ACC_FK_32, PV_ACC_FK_F32, PV_ACC_RQ, PV_ACC_RR2};
use cohere::COHERE_NORM_ROTATE_PAIR;
pub(super) use cohere::{
  Cohere, CohereHeadNorm, CohereHeadNormBind, CohereHeadNormParams, CohereQkvNormPack,
  CohereQkvNormPackBind, CohereQkvNormPackParams, CohereSwigluRows, CohereSwigluRowsBind,
  CohereSwigluRowsParams,
};
pub(super) use decode::{
  Decode, DecodeAttend, DecodeAttendBind, DecodeAttendParams, DecodeCombine, DecodeCombineBind,
  DecodePack, DecodePackBind, DecodePackParams,
};
pub(super) use gemm::{
  BatchCap, Cast, CastBind, CastParams, CompactReset, Embed, EmbedBind, F16Rows, FastRowM8,
  FastRowM16, FastW64Axis, Gemm, GemmBind, GemmCompactParams, GemmF16Exact, GemmF16F16,
  GemmF16F16Bind, GemmF16F32, GemmF16F32Bind, GemmF16Ovf, GemmF16OvfBind, GemmF16Q8, GemmF16Q8Bind,
  GemmKernels, GemmParams, GemmTile, GemvKernels, fast_gemm_constants, fast_gemm_def,
  gemm_simd_source, gemm_tensor_source,
};
use gemm::{
  COOP8_F16_ALIASES, COOP16_F16_ALIASES, F16_GEMM_HELPERS, F16_Q8_HELPERS, FAST_STAGE_F16,
  FAST_STAGE_PACKED, GEMM_BIND_A, GEMM_BIND_BIAS, GEMM_BIND_W, GEMM_DOT_K, GEMM_DOT8,
  GEMM_F16_16K_EXACT_TILE, GEMM_F16_16K_TILE, GEMM_F16_TILE, GEMM_LOAD_W8, GEMM_RED256,
  GEMM_W_WORDS, GEMM_WTYPE, GEMV_B8_LDS, GEMV_B8_Q_RED, STAGING_F16, STAGING_F32, WEIGHTS,
};
#[cfg(not(test))]
use gemm::{GEMM_EPILOGUE, GEMM_GROUP_SUM, GEMM_GROUP_SUM_SG, GEMM_SUM64, GEMM_SUM64_SG};
#[cfg(test)]
pub(super) use gemm::{
  GEMM_EPILOGUE, GEMM_GROUP_SUM, GEMM_GROUP_SUM_SG, GEMM_SUM64, GEMM_SUM64_SG,
};
pub(super) use gemma3::{
  G3Attend, G3AttendBind, G3AttendParams, G3Combine, G3CombineBind, G3Geglu, G3GegluBind,
  G3GegluParams, G3KvPack, G3KvPackBind, G3KvPackParams, G3RmsAdd, G3RmsAddBind, G3RmsAddParams,
  G3Scale, G3ScaleBind, G3ScaleParams, Gemma3,
};
use gemma4::G4_ATTEND_ROW;
pub(super) use gemma4::{
  G4Attend, G4AttendBind, G4AttendParams, G4AttendPos, G4AttendPosBind, G4GeluMul, G4GeluMulBind,
  G4GeluMulParams, G4HeadNormRows, G4HeadNormRowsBind, G4HeadNormRowsParams, G4Pack, G4PackBind,
  G4PackParams, G4PackRows, G4PackRowsBind, G4Ple, G4PleBind, G4PleParams, G4RmsAddScale,
  G4RmsAddScaleBind, G4RmsAddScaleParams, Gemma4,
};
#[cfg(test)]
pub(super) use ops_test::{
  AddInplaceBind, AddInplaceKernel, ArgmaxRowsBind, ArgmaxRowsKernel, ArgmaxRowsParams,
  CausalConv2dBind, CausalConv2dKernel, CausalConv2dParams, CausalConvGluP1Bind,
  CausalConvGluP1Kernel, CausalConvGluP2Bind, CausalConvGluP2Kernel, CausalConvGluParams,
  Fddt4Bind, Fddt4Kernel, FddtBind, FddtKernel, FddtParams, OpsTest, RelAttnStreamBind,
  RelAttnStreamKernel, RelAttnStreamParams, RelAttnStreamSg, RelAttnStreamSgBind,
  RelAttnStreamSgKernel, ScaleRowsBind, ScaleRowsKernel, ShiftKvCacheBind, ShiftKvCacheKernel,
  ShiftKvCacheParams,
};
use qwen3_batch::{
  Q3B_HEADS_TPW, Q3B_KV_DOT_K_PAIR, Q3B_KV_V_ACC_PAIR, Q3B_MAX32, Q3B_MAX32_SG, Q3B_NORM_ROPE,
  Q3B_Q8_PACK, Q3B_REDUCE256_PAIR, Q3B_REDUCE256_PAIR_SG, Q3B_ROPE_SPEC, Q3B_SCORES,
};
pub(super) use qwen3_batch::{
  Q3bAttend, Q3bAttendBind, Q3bAttendParams, Q3bAttendQ8, Q3bAttendQ8Bind, Q3bCombine,
  Q3bCombineBind, Q3bHeadsTpw, Q3bPackQ8, Q3bPackQ8Bind, Q3bPackQ8Params, Q3bQkv, Q3bQkvBind,
  Q3bQkvParams, Q3bQkvQ8, Q3bQkvQ8Bind, Q3bRopeSpec, Qwen3Batch,
};
use qwen35::{
  Q35_ATTEND_IMPL, Q35_ATTN_PREP_IMPL, Q35_BA_LAYOUT, Q35_COMBINE_GATED_ROW, Q35_GDN_STEP,
  Q35_HEAD_COUNTS, Q35_HEAD_LANE, Q35_HEAD_ROPE, Q35_ROWS_RESET,
};
pub(super) use qwen35::{
  Q35ArgmaxBMerge, Q35ArgmaxBMergeBind, Q35ArgmaxBMergeParams, Q35ArgmaxBPart, Q35ArgmaxBPartBind,
  Q35ArgmaxBPartParams, Q35Attend, Q35AttendB, Q35AttendBBind, Q35AttendBParams, Q35AttendBind,
  Q35AttendParams, Q35AttnPrep, Q35AttnPrepB, Q35AttnPrepBBind, Q35AttnPrepBParams,
  Q35AttnPrepBind, Q35AttnPrepParams, Q35BaLayout, Q35Combine, Q35CombineB, Q35CombineBBind,
  Q35CombineBind, Q35Conv, Q35ConvB, Q35ConvBBind, Q35ConvBParams, Q35ConvBind, Q35ConvParams,
  Q35CopyU32, Q35CopyU32Bind, Q35CopyU32Params, Q35GdnPrep, Q35GdnPrepBind, Q35GdnPrepParams,
  Q35GdnRecur, Q35GdnRecurB, Q35GdnRecurBBind, Q35GdnRecurBParams, Q35GdnRecurBind,
  Q35GdnRecurParams, Q35HeadCounts, Q35HeadLane, Q35HeadRope, Q35IncPos, Q35IncPosBind,
  Q35IncPosParams, Q35NormGated, Q35NormGatedBind, Q35NormGatedParams, Q35RowsReset, Qwen35,
};
use tiger::{
  TIGER_AVG_POOL, TIGER_COMMON, TIGER_DW_CONV_FLAGS, TIGER_DW_H_CONV, TIGER_IMS_STORE_F32,
  TIGER_IMS_STORE_H, TIGER_LN_STATS, TIGER_MOMENTS, TIGER_MOMENTS_PAIR, TIGER_QKV_COMMON,
  TIGER_SCATTER_FLAG, tiger_grid_2d,
};
pub(super) use tiger::{
  Tiger, TigerAddPackRes, TigerAddPackResBind, TigerAddPackResParams, TigerAvgPool5H,
  TigerAvgPool5HBind, TigerAvgPool5HParams, TigerAvgPoolAddH, TigerAvgPoolAddHBind,
  TigerAvgPoolAddHParams, TigerConcatTranspose, TigerConcatTransposeBind,
  TigerConcatTransposeParams, TigerDwConv, TigerDwConvBind, TigerDwConvFlags, TigerDwConvH,
  TigerDwConvHBind, TigerDwConvParams, TigerDwImsF32, TigerDwImsF32Bind, TigerDwImsH,
  TigerDwImsHBind, TigerDwImsParams, TigerDwPair, TigerDwPairBind, TigerDwPairH, TigerDwPairHBind,
  TigerDwPairParams, TigerGlobLn, TigerGlobLnBind, TigerGlobLnParams, TigerGlobLnToH,
  TigerGlobLnToHBind, TigerLnAddResInplace, TigerLnAddResInplaceBind, TigerLnAddResPack,
  TigerLnAddResPackBind, TigerLnAddResTranspose, TigerLnAddResTransposeBind,
  TigerLnAddResTransposeParams, TigerLnResParams, TigerOutProjPost, TigerOutProjPostBind,
  TigerOutProjPostParams, TigerQkvPost, TigerQkvPostBind, TigerQkvPostParams, TigerScatterCtx,
  TigerScatterCtxBind, TigerScatterCtxParams, TigerScatterFlag, TigerSoftmaxRows,
  TigerSoftmaxRowsBind, TigerSoftmaxRowsParams,
};
pub(super) use zap::{
  IM2COL2D_FLAGS, Im2col2dFlags, Zap, ZapColMean, ZapColMeanBind, ZapColMeanParams, ZapConv,
  ZapConvBind, ZapConvParams, ZapDw2d, ZapDw2dBind, ZapDw2dParams, ZapGate, ZapGateBind,
  ZapGateParams, ZapIm2col2d, ZapIm2col2dBind, ZapIm2col2dParams, ZapMixNorm, ZapMixNormBind,
  ZapMixNormParams, ZapRmsNorm, ZapRmsNormBind, ZapRmsNormParams, ZapRmsNormRow, ZapRmsNormRowBind,
  ZapRopePairs, ZapRopePairsBind, ZapRopePairsParams, ZapScale2, ZapScale2Bind, ZapScale2Params,
  ZapZero, ZapZeroBind, ZapZeroParams,
};

const STORE_FP_SRC: &str = "\
fn store_fp(lx: u32, ly: u32, e0: vec4<f32>, e1: vec4<f32>) {
  fp[4u * lx * 16u + ly] = vec2(e0.x, e1.x);
  fp[(4u * lx + 1u) * 16u + ly] = vec2(e0.y, e1.y);
  fp[(4u * lx + 2u) * 16u + ly] = vec2(e0.z, e1.z);
  fp[(4u * lx + 3u) * 16u + ly] = vec2(e0.w, e1.w);
}";

const PV_OUT_STRUCT_SRC: &str = "\
struct PvOut {
  a0: vec4<f32>,
  b0: vec4<f32>,
  a1: vec4<f32>,
  b1: vec4<f32>,
}";

pub(super) static HALF: Frag = Frag { src: include_str!("../wgsl/half.wgsl"), uses: &[] };
pub(super) static HALF_PACK4: Frag =
  Frag { src: include_str!("../wgsl/half_pack4.wgsl"), uses: &[] };
pub(super) static LANE_REDUCE8: Frag =
  Frag { src: include_str!("../wgsl/lane_reduce8.wgsl"), uses: &[] };
pub(super) static FLASH_SG_TILE: Frag =
  Frag { src: include_str!("../wgsl/flash_sg_tile.wgsl"), uses: &[&HALF_PACK4] };
pub(super) static STORE_FP: Frag = Frag { src: STORE_FP_SRC, uses: &[] };
pub(super) static PV_OUT: Frag = Frag { src: PV_OUT_STRUCT_SRC, uses: &[] };
pub(super) static PV_ACC: Frag =
  Frag { src: include_str!("pv_acc.wgsl"), uses: &[&PV_OUT, &HALF_PACK4, &FLASH_SG_TILE] };
pub(super) static REDUCE256: Frag = Frag { src: include_str!("reduce256.wgsl"), uses: &[] };
pub(super) static REDUCE256_SG: Frag = Frag { src: include_str!("reduce256_sg.wgsl"), uses: &[] };
pub(super) static RED128: Frag = Frag { src: "var<workgroup> red: array<f32, 128>;", uses: &[] };
pub(super) static MAX64: Frag = Frag { src: include_str!("max64.wgsl"), uses: &[&GEMM_RED256] };
pub(super) static MAX64_SG: Frag =
  Frag { src: include_str!("max64_sg.wgsl"), uses: &[&GEMM_RED256] };
pub(super) static REDUCE128: Frag = Frag { src: include_str!("reduce128.wgsl"), uses: &[&RED128] };
pub(super) static REDUCE128_SG: Frag =
  Frag { src: include_str!("reduce128_sg.wgsl"), uses: &[&RED128] };
pub(super) static ATTEND_KEYS_CONST: Frag = Frag { src: "const KEYS: u32 = 256u;", uses: &[] };
pub(super) static KV_DOT_K: Frag = Frag { src: include_str!("kv_dot_k.wgsl"), uses: &[] };
pub(super) static KV_DOT_K_T: Frag = Frag { src: include_str!("kv_dot_k_t.wgsl"), uses: &[] };
pub(super) static KV_V_ACC: Frag = Frag { src: include_str!("kv_v_acc.wgsl"), uses: &[] };
pub(super) static LANE_PHYS: Frag = Frag { src: include_str!("lane_phys.wgsl"), uses: &[] };
pub(super) static ROW1024: Frag = Frag { src: "var<workgroup> row: array<f32, 1024>;", uses: &[] };
pub(super) static ACTIVATIONS: Frag =
  Frag { src: include_str!("../wgsl/activations.wgsl"), uses: &[] };
pub(super) static ROPE: Frag = Frag { src: include_str!("../wgsl/rope.wgsl"), uses: &[] };
pub(super) static ARGMAX: Frag = Frag { src: include_str!("../wgsl/argmax.wgsl"), uses: &[] };
pub(super) static ARGMAX_SCAN: Frag =
  Frag { src: include_str!("../wgsl/argmax_scan.wgsl"), uses: &[&ARGMAX] };
pub(super) static NORMALIZED: Frag =
  Frag { src: include_str!("../wgsl/norm_helper.wgsl"), uses: &[] };
pub(super) static CONV_GLU_ACC: Frag =
  Frag { src: include_str!("../wgsl/conv_glu_helper.wgsl"), uses: &[] };
pub(super) static HALF_DIM: Frag =
  Frag { src: "fn half(n: u32) -> u32 { return (n - 1u) / 2u + 1u; }", uses: &[] };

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

interface! {
  /// LayerNorm (`eps` in `scale`) over `[t][ch]`, optionally writing NEOX-rotated `norm_yr`.
  pub(super) LayerNorm,
  LayerNormParams { t: u32, ch: u32, head_dim: u32, scale: f32 },
  LayerNormBind {
    norm_x: read f32,
    norm_g: read f32,
    norm_b: read f32,
    norm_y: read_write f32,
    rope: read f32,
    norm_yr: read_write f32,
  },
}

interface! {
  /// 1D conv `im2col` over `[t][ch]` padded to a multiple of 32 columns.
  pub(super) Im2col,
  Im2colParams { t: u32, ch: u32, kernel: u32, stride: u32, pad: u32 },
  Im2colBind { col_x: read f32, col_y: read_write f32 },
}

interface! {
  /// Conformer conv module: GLU, depthwise conv + bias, LayerNorm or affine, SiLU.
  pub(super) ConvGlu,
  ConvGluParams { t: u32, ch: u32, kernel: u32, layer_norm: u32 },
  ConvGluBind {
    conv_h: read f32,
    conv_w: read f32,
    conv_b: read f32,
    conv_g: read f32,
    conv_beta: read f32,
    conv_y: read_write f32,
  },
}

interface! {
  /// Rotary embedding in place over `[rows][ch]` (`heads` = rotated heads, typically `2 * q_heads`).
  pub(super) Rotary,
  RotaryParams { rows: u32, ch: u32, head_dim: u32, rot: u32, neox: u32, heads: u32, pos: u32 },
  RotaryBind { rp_table: read f32, rp_x: read_write f32 },
}

interface! {
  /// Single-group GroupNorm in place over `[t][ch]`.
  pub(super) GroupNorm,
  GroupNormParams { t: u32, ch: u32, eps: f32 },
  GroupNormBind { gn_x: read_write f32, gn_w: read f32, gn_b: read f32 },
}

interface! {
  /// In-place SwiGLU over `[x | gate]` of width `2 * ch`.
  pub(super) Swiglu,
  SwigluParams { ch: u32 },
  SwigluBind { sw_h: read_write f32 },
}

interface! {
  /// In-place ReLU over `n` elements.
  pub(super) Relu,
  ReluParams { n: u32 },
  ReluBind { rl_x: read_write f32 },
}

interface! {
  /// Single-pass and stage-1 parallel argmax over `am_x[offset..offset + t]`.
  pub(super) Argmax,
  ArgmaxParams { t: u32, out_idx: u32, offset: u32 },
  ArgmaxBind { am_x: read f32, am_out: read_write u32 },
}

interface! {
  /// Stage-2 merge of 64 `(max_value_bits, lowest_index)` argmax pairs.
  pub(super) ArgmaxMerge,
  ArgmaxMergeParams { out_idx: u32 },
  ArgmaxMergeBind { amm_part: read u32, am_out: read_write u32 },
}

interface! {
  /// Writes submission completion mark `call` into `mk_marks[slot]` after `mk_after`.
  pub(super) Mark,
  MarkParams { slot: u32, call: u32 },
  MarkBind { mk_after: read f32, mk_marks: read_write u32 },
}

interface! {
  /// Strided 2D column copy from `cc_src` into `cc_dst`.
  pub(super) CopyCols,
  CopyColsParams { rows: u32, cols: u32, src_stride: u32, dst_stride: u32, dst_off: u32 },
  CopyColsBind { cc_src: read f32, cc_dst: read_write f32 },
}

interface! {
  /// Depthwise 3×3 stride-2 padding-1 conv + bias over a `[t][f][ch]` chunk buffer.
  pub(super) Depthwise,
  DepthwiseParams { t: u32, f: u32, ch: u32, t0: u32, rows: u32 },
  DepthwiseBind { x: read f32, w: read f32, b: read f32, y: read_write f32 },
}

interface! {
  /// Fused first 3×3 stride-2 conv (+ ReLU/SiLU) and depthwise 3×3 stride-2 conv + bias.
  pub(super) FirstDepthwise,
  FirstDepthwiseParams { t: u32, f: u32, ch: u32, t0: u32, rows: u32, silu: u32 },
  FirstDepthwiseBind {
    x: read f32,
    w: read f32,
    b: read f32,
    y: read_write f32,
    w0: read f32,
    b0: read f32,
  },
}

interface! {
  /// Transposes `[t][f][ch]` to `[t][ch * f]` starting at output row `t0`.
  pub(super) Flatten,
  FlattenParams { t: u32, f: u32, ch: u32, t0: u32 },
  FlattenBind { fl_x: read f32, fl_y: read_write f32 },
}

kernels! {
  @emit PROD_ALL;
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
  /// Portable row-wise LayerNorm with optional fused NEOX rotary output.
  LayerNormKernel = "layer_norm": LayerNorm {
    body: "layer_norm.wgsl",
    uses: [ROW1024, REDUCE256, NORMALIZED, ROPE],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.t, 1, 1],
  }
  /// Subgroup-reduction row-wise LayerNorm with optional fused NEOX rotary output.
  LayerNormSgKernel = "layer_norm_sg": LayerNorm {
    body: "layer_norm.wgsl",
    uses: [ROW1024, REDUCE256_SG, NORMALIZED, ROPE],
    needs: Caps::SUBGROUP,
    wg: 256,
    axis: (),
    grid: |p| [p.t, 1, 1],
  }
  /// Fast 4-row-per-workgroup subgroup LayerNorm (`layer_norm_fast.wgsl`).
  LayerNormFastKernel = "layer_norm_fast": LayerNorm {
    body: "layer_norm_fast.wgsl",
    uses: [NORMALIZED, ROPE],
    needs: Caps::SUBGROUP,
    wg: 128,
    axis: (),
    grid: |p| [p.t.div_ceil(4), 1, 1],
  }
  /// Portable 1D conv `im2col` padded to 32-column multiples.
  Im2colKernel = "im2col": Im2col {
    body: "im2col.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| {
      let rows = (p.t + 2 * p.pad - p.kernel) / p.stride + 1;
      let width = (p.ch * p.kernel).next_multiple_of(32);
      [width.div_ceil(256), rows, 1]
    },
  }
  /// Portable Conformer conv module (GLU + depthwise + LayerNorm/affine + SiLU).
  ConvGluKernel = "conv_glu": ConvGlu {
    body: "conv_glu.wgsl",
    uses: [ROW1024, REDUCE256, ACTIVATIONS, CONV_GLU_ACC],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.t, 1, 1],
  }
  /// Subgroup-reduction Conformer conv module (used for LayerNorm mode).
  ConvGluSgKernel = "conv_glu_sg": ConvGlu {
    body: "conv_glu.wgsl",
    uses: [ROW1024, REDUCE256_SG, ACTIVATIONS, CONV_GLU_ACC],
    needs: Caps::SUBGROUP,
    wg: 256,
    axis: (),
    grid: |p| [p.t, 1, 1],
  }
  /// Fast 4-frame-per-workgroup subgroup Conformer conv module (`conv_glu_fast.wgsl`).
  ConvGluFastKernel = "conv_glu_fast": ConvGlu {
    body: "conv_glu_fast.wgsl",
    uses: [ACTIVATIONS, CONV_GLU_ACC],
    needs: Caps::SUBGROUP,
    wg: 128,
    axis: (),
    grid: |p| [p.t.div_ceil(4), 1, 1],
  }
  /// Portable in-place GPT-J / GPT-NeoX rotary embedding.
  RotaryKernel = "rotary": Rotary {
    body: "rotary.wgsl",
    uses: [ROPE],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [(p.heads * (p.rot / 2)).div_ceil(256), p.rows, 1],
  }
  /// Portable single-group GroupNorm.
  GroupNormKernel = "group_norm": GroupNorm {
    body: "group_norm.wgsl",
    uses: [REDUCE256],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Portable in-place SwiGLU.
  SwigluKernel = "swiglu": Swiglu {
    body: "swiglu.wgsl",
    uses: [ACTIVATIONS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.ch.div_ceil(256), 1, 1],
  }
  /// Portable in-place ReLU.
  ReluKernel = "relu": Relu {
    body: "relu.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.n.div_ceil(256), 1, 1],
  }
  /// Portable single-pass argmax with lowest-index tie-breaking.
  ArgmaxKernel = "argmax": Argmax {
    body: "argmax.wgsl",
    uses: [REDUCE256],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Portable stage-1 parallel argmax (64 workgroups).
  ArgmaxPartKernel = "argmax_part": Argmax {
    body: "argmax_part.wgsl",
    uses: [ARGMAX, ARGMAX_SCAN],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |_| [64, 1, 1],
  }
  /// Portable stage-2 argmax merge over 64 partial pairs.
  ArgmaxMergeKernel = "argmax_merge": ArgmaxMerge {
    body: "argmax_merge.wgsl",
    uses: [ARGMAX],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Portable submission completion marker.
  MarkKernel = "mark": Mark {
    body: "mark.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 1,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Portable strided 2D column copy.
  CopyColsKernel = "copy_cols": CopyCols {
    body: "copy_cols.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.cols.div_ceil(256), p.rows, 1],
  }
  /// Portable depthwise 3×3 stride-2 padding-1 conv + bias.
  DepthwiseKernel = "depthwise": Depthwise {
    body: "depthwise.wgsl",
    uses: [HALF_DIM],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.f.saturating_sub(1) / 2 + 1, p.rows, 1],
  }
  /// Portable fused first 3×3 stride-2 conv (+ ReLU/SiLU) and depthwise 3×3 conv + bias.
  FirstDepthwiseKernel = "first_depthwise": FirstDepthwise {
    body: "first_depthwise.wgsl",
    uses: [HALF_DIM, ACTIVATIONS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| {
      let f1 = p.f.saturating_sub(1) / 2 + 1;
      [f1.saturating_sub(1) / 2 + 1, p.rows, 1]
    },
  }
  /// Portable `[t][f][ch]` to `[t][ch * f]` transpose.
  FlattenKernel = "flatten": Flatten {
    body: "flatten.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.t, 1, 1],
  }
  /// Portable attention scores (`scale * q·k`, optional relative-position term).
  ScoresKernel = "scores": Scores {
    body: "scores.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.t.div_ceil(16), p.t.div_ceil(16), p.ch / p.head_dim],
  }
  /// Portable attention value multiply (`s·v`).
  ValuesKernel = "values": Values {
    body: "values.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.t.div_ceil(16), p.ch / p.head_dim, 1],
  }
  /// Portable fused flash attention (`head_dim <= 64`, multiple of 4).
  FlashPortableKernel = "flash_portable": FlashVec4 {
    body: "flash_portable.wgsl",
    uses: [ONLINE_SOFTMAX_FX, STORE_FP, PV_ACC_FK_F32],
    needs: Caps::PORTABLE,
    wg: 128,
    axis: (),
    grid: |p| [p.t.div_ceil(32), p.ch / p.head_dim, 1],
  }
  /// Portable fused relative attention (`head_dim <= 128`, multiple of 4).
  RelativePortableKernel = "relative_portable": RelativeVec4 {
    body: "relative_portable.wgsl",
    uses: [ONLINE_SOFTMAX_FX, STORE_FP, PV_ACC_RQ],
    needs: Caps::PORTABLE,
    wg: 128,
    axis: (),
    grid: |p| [p.t.div_ceil(32), p.ch / p.head_dim, 1],
  }
  /// Compact f16 relative attention for `< 24 KiB` workgroup storage (2 KiB LDS).
  Relative16kKernel = "relative_16k": RelativeVec4 {
    body: "relative_16k.wgsl",
    uses: [],
    needs: Caps::F16,
    wg: 128,
    axis: (),
    grid: |p| [p.t.div_ceil(16), p.ch / p.head_dim, 1],
  }
  /// Subgroup f16-packed flash attention (`head_dim <= 64`, multiple of 4).
  FlashSgKernel = "flash_sg": FlashVec4 {
    body: "flash_sg.wgsl",
    uses: [HALF_PACK4, LANE_REDUCE8, FLASH_SG_TILE, STORE_FP, PV_ACC_FK_32],
    needs: Caps::SUBGROUP,
    wg: 128,
    axis: (),
    grid: |p| [p.t.div_ceil(32), p.ch / p.head_dim, 1],
  }
  /// Subgroup f16-packed relative attention (`head_dim <= 128`, multiple of 4).
  RelativeF16Kernel = "relative_f16": RelativeF16 {
    body: "relative_f16.wgsl",
    uses: [HALF_PACK4, LANE_REDUCE8, STORE_FP, PV_ACC_RR2],
    needs: Caps::SUBGROUP,
    wg: 128,
    axis: (),
    grid: |p| [p.t.div_ceil(32), p.ch / p.head_dim, 1],
  }
  /// 8×8 F32 cooperative-matrix flash attention (Apple GPUs).
  FlashCoop8Kernel = "flash_coop8": FlashCoop8 {
    body: "flash_coop8.wgsl",
    uses: [COOP8_F32_ALIASES],
    needs: Caps::SUBGROUP.or(Caps::COOP),
    wg: 128,
    axis: (),
    grid: |p| [p.t.div_ceil(64), p.ch / p.head_dim, p.head_dim.div_ceil(64)],
  }
  /// 16×16 F16 cooperative-matrix flash attention (Wave32).
  FlashF16W32Kernel = "flash_f16_w32": FlashF16 {
    body: "flash_f16.wgsl",
    uses: [],
    needs: Caps::F16.or(Caps::SUBGROUP).or(Caps::COOP),
    wg: 128,
    axis: (),
    grid: |p| [p.t.div_ceil(64), p.ch / p.head_dim, p.head_dim.div_ceil(64)],
  }
  /// 16×16 F16 cooperative-matrix flash attention (Wave64).
  FlashF16W64Kernel = "flash_f16_w64": FlashF16 {
    body: "flash_f16.wgsl",
    uses: [],
    needs: Caps::F16.or(Caps::SUBGROUP).or(Caps::COOP),
    wg: 256,
    axis: (),
    grid: |p| [p.t.div_ceil(64), p.ch / p.head_dim, p.head_dim.div_ceil(64)],
  }
  /// 8×8 F32 cooperative-matrix relative attention (Apple GPUs).
  AttentionFastKernel = "attention_fast": AttentionFast {
    body: "attention_fast.wgsl",
    uses: [COOP8_F32_ALIASES],
    needs: Caps::SUBGROUP.or(Caps::COOP),
    wg: 32,
    axis: (),
    grid: |p| [p.t.div_ceil(16), p.ch / p.head_dim, 1],
  }
  /// Portable F16-staged tiled GEMM (`gemm_tile.wgsl` + `staging_f16.wgsl`).
  GemmKernel = "gemm": Gemm {
    body: "gemm_tile.wgsl",
    uses: [GEMM_BIND_BIAS, GEMM_EPILOGUE, GEMM_W_WORDS, HALF, STAGING_F16],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (super::GemmWeight, GemmTile),
    grid: |p| [p.n.div_ceil(128), p.m.div_ceil(64), 1],
  }
  /// Portable F32-staged tiled GEMM (`gemm_tile.wgsl` + `staging_f32.wgsl`, no `pack2x16float`).
  GemmWideKernel = "gemm_wide": Gemm {
    body: "gemm_tile.wgsl",
    uses: [GEMM_BIND_BIAS, GEMM_EPILOGUE, GEMM_W_WORDS, HALF, STAGING_F32],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (super::GemmWeight, GemmTile),
    grid: |p| [p.n.div_ceil(128), p.m.div_ceil(64), 1],
  }
  /// Portable 64×64 CPU-adapter GEMM (`gemm_cpu.wgsl`).
  GemmCpuKernel = "gemm64": Gemm {
    body: "gemm_cpu.wgsl",
    uses: [GEMM_BIND_A, GEMM_BIND_BIAS, GEMM_EPILOGUE, GEMM_W_WORDS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: super::GemmWeight,
    grid: |p| [p.n.div_ceil(64), p.m.div_ceil(64), 1],
  }
  /// Portable single-row GEMV (`gemv.wgsl`).
  GemvKernel = "gemv": Gemm {
    body: "gemv.wgsl",
    uses: [GEMM_BIND_BIAS, GEMM_DOT8, GEMM_EPILOGUE, GEMM_GROUP_SUM],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: super::GemmWeight,
    grid: |p| [p.n / 8, 1, 1],
  }
  /// Subgroup single-row GEMV (`gemv.wgsl`).
  GemvSgKernel = "gemv_sg": Gemm {
    body: "gemv.wgsl",
    uses: [GEMM_BIND_BIAS, GEMM_DOT8, GEMM_EPILOGUE, GEMM_GROUP_SUM_SG],
    needs: Caps::SUBGROUP,
    wg: 256,
    axis: super::GemmWeight,
    grid: |p| [p.n / 8, 1, 1],
  }
  /// Portable 64-thread small-N GEMV (`gemv_wide.wgsl`).
  GemvWideKernel = "gemv_wide": Gemm {
    body: "gemv_wide.wgsl",
    uses: [GEMM_BIND_BIAS, GEMM_DOT8, GEMM_EPILOGUE, GEMM_SUM64],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: super::GemmWeight,
    grid: |p| [p.n, 1, 1],
  }
  /// Subgroup 64-thread small-N GEMV (`gemv_wide.wgsl`).
  GemvWideSgKernel = "gemv_wide_sg": Gemm {
    body: "gemv_wide.wgsl",
    uses: [GEMM_BIND_BIAS, GEMM_DOT8, GEMM_EPILOGUE, GEMM_SUM64_SG],
    needs: Caps::SUBGROUP,
    wg: 64,
    axis: super::GemmWeight,
    grid: |p| [p.n, 1, 1],
  }
  /// Portable K-quant GEMV (`gemv_k.wgsl`).
  GemvKKernel = "gemv_k": Gemm {
    body: "gemv_k.wgsl",
    uses: [
      GEMM_WTYPE,
      GEMM_BIND_BIAS,
      GEMM_BIND_W,
      WEIGHTS,
      GEMM_DOT_K,
      GEMM_EPILOGUE,
      GEMM_GROUP_SUM,
    ],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: super::GemmWeight,
    grid: |p| [p.n / 32, 1, 1],
  }
  /// Subgroup K-quant GEMV (`gemv_k.wgsl`).
  GemvKSgKernel = "gemv_k_sg": Gemm {
    body: "gemv_k.wgsl",
    uses: [
      GEMM_WTYPE,
      GEMM_BIND_BIAS,
      GEMM_BIND_W,
      WEIGHTS,
      GEMM_DOT_K,
      GEMM_EPILOGUE,
      GEMM_GROUP_SUM_SG,
    ],
    needs: Caps::SUBGROUP,
    wg: 256,
    axis: super::GemmWeight,
    grid: |p| [p.n / 32, 1, 1],
  }
  /// Portable fused RMSNorm + 64-thread GEMV (`gemv_wide_rms.wgsl`).
  GemvWideRmsKernel = "gemv_wide_rms": Gemm {
    body: "gemv_wide_rms.wgsl",
    uses: [GEMM_DOT8, GEMM_SUM64],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: super::GemmWeight,
    grid: |p| [p.n, 1, 1],
  }
  /// Subgroup fused RMSNorm + 64-thread GEMV (`gemv_wide_rms.wgsl`).
  GemvWideRmsSgKernel = "gemv_wide_rms_sg": Gemm {
    body: "gemv_wide_rms.wgsl",
    uses: [GEMM_DOT8, GEMM_SUM64_SG],
    needs: Caps::SUBGROUP,
    wg: 64,
    axis: super::GemmWeight,
    grid: |p| [p.n, 1, 1],
  }
  /// Portable fused RMSNorm + interleaved SwiGLU GEMV (`gemv_wide_rms_swiglu.wgsl`).
  GemvWideRmsSwiGluKernel = "gemv_wide_rms_swiglu": Gemm {
    body: "gemv_wide_rms_swiglu.wgsl",
    uses: [GEMM_DOT8, GEMM_SUM64],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: super::GemmWeight,
    grid: |p| [p.n / 2, 1, 1],
  }
  /// Subgroup fused RMSNorm + interleaved SwiGLU GEMV (`gemv_wide_rms_swiglu.wgsl`).
  GemvWideRmsSwiGluSgKernel = "gemv_wide_rms_swiglu_sg": Gemm {
    body: "gemv_wide_rms_swiglu.wgsl",
    uses: [GEMM_DOT8, GEMM_SUM64_SG],
    needs: Caps::SUBGROUP,
    wg: 64,
    axis: super::GemmWeight,
    grid: |p| [p.n / 2, 1, 1],
  }
  /// Portable 8-row batched GEMV (`gemv_b8.wgsl`).
  GemvB8Kernel = "gemv_b8": Gemm {
    body: "gemv_b8.wgsl",
    uses: [GEMM_BIND_BIAS, GEMM_LOAD_W8, GEMM_EPILOGUE, GEMM_GROUP_SUM, GEMV_B8_LDS],
    needs: Caps::PORTABLE,
    wg: 128,
    axis: (super::GemmWeight, BatchCap),
    grid: |p| {
      let wgs = p.n.div_ceil(8);
      [wgs.min(65535), wgs.div_ceil(65535), 1]
    },
  }
  /// Subgroup 8-row batched GEMV (`gemv_b8.wgsl`).
  GemvB8SgKernel = "gemv_b8_sg": Gemm {
    body: "gemv_b8.wgsl",
    uses: [GEMM_BIND_BIAS, GEMM_LOAD_W8, GEMM_EPILOGUE, GEMM_GROUP_SUM_SG, GEMV_B8_LDS],
    needs: Caps::SUBGROUP,
    wg: 128,
    axis: (super::GemmWeight, BatchCap),
    grid: |p| {
      let wgs = p.n.div_ceil(8);
      [wgs.min(65535), wgs.div_ceil(65535), 1]
    },
  }
  /// Portable 8-row batched RMSNorm+GEMV (`gemv_b8_rms.wgsl`).
  GemvB8RmsKernel = "gemv_b8_rms": Gemm {
    body: "gemv_b8_rms.wgsl",
    uses: [GEMM_LOAD_W8, GEMM_GROUP_SUM, GEMV_B8_LDS, GEMV_B8_Q_RED],
    needs: Caps::PORTABLE,
    wg: 128,
    axis: (super::GemmWeight, BatchCap),
    grid: |p| {
      let wgs = p.n.div_ceil(8);
      [wgs.min(65535), wgs.div_ceil(65535), 1]
    },
  }
  /// Subgroup 8-row batched RMSNorm+GEMV (`gemv_b8_rms.wgsl`).
  GemvB8RmsSgKernel = "gemv_b8_rms_sg": Gemm {
    body: "gemv_b8_rms.wgsl",
    uses: [GEMM_LOAD_W8, GEMM_GROUP_SUM_SG, GEMV_B8_LDS, GEMV_B8_Q_RED],
    needs: Caps::SUBGROUP,
    wg: 128,
    axis: (super::GemmWeight, BatchCap),
    grid: |p| {
      let wgs = p.n.div_ceil(8);
      [wgs.min(65535), wgs.div_ceil(65535), 1]
    },
  }
  /// Portable 8-row batched RMSNorm+SwiGLU GEMV (`gemv_b8_rms_swiglu.wgsl`).
  GemvB8RmsSwiGluKernel = "gemv_b8_rms_swiglu": Gemm {
    body: "gemv_b8_rms_swiglu.wgsl",
    uses: [GEMM_LOAD_W8, GEMM_GROUP_SUM, GEMV_B8_LDS, GEMV_B8_Q_RED],
    needs: Caps::PORTABLE,
    wg: 128,
    axis: (super::GemmWeight, BatchCap),
    grid: |p| {
      let wgs = p.n.div_ceil(4);
      [wgs.min(65535), wgs.div_ceil(65535), 1]
    },
  }
  /// Subgroup 8-row batched RMSNorm+SwiGLU GEMV (`gemv_b8_rms_swiglu.wgsl`).
  GemvB8RmsSwiGluSgKernel = "gemv_b8_rms_swiglu_sg": Gemm {
    body: "gemv_b8_rms_swiglu.wgsl",
    uses: [GEMM_LOAD_W8, GEMM_GROUP_SUM_SG, GEMV_B8_LDS, GEMV_B8_Q_RED],
    needs: Caps::SUBGROUP,
    wg: 128,
    axis: (super::GemmWeight, BatchCap),
    grid: |p| {
      let wgs = p.n.div_ceil(4);
      [wgs.min(65535), wgs.div_ceil(65535), 1]
    },
  }
  /// Portable embedding row lookup (`embed.wgsl`).
  EmbedKernel = "embed": Embed {
    body: "embed.wgsl",
    uses: [GEMM_WTYPE, GEMM_BIND_A, GEMM_BIND_BIAS, GEMM_BIND_W, WEIGHTS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: super::GemmWeight,
    grid: |p| [p.k.div_ceil(256), 1, 1],
  }
  /// F16-staged Q8_0 GEMM for non-cooperative `shader-f16` GPUs (`gemm_f16_q8.wgsl`).
  GemmF16Q8Kernel = "gemm_f16_q8": GemmF16Q8 {
    body: "gemm_f16_q8.wgsl",
    uses: [F16_Q8_HELPERS, GEMM_F16_TILE, HALF],
    needs: Caps::F16,
    wg: 256,
    axis: F16Rows,
    grid: |p| [p.n.div_ceil(64), p.m.div_ceil(64), 1],
  }
  /// F16-staged F16 GEMM for non-cooperative `shader-f16` GPUs (`gemm_f16_f16.wgsl`).
  GemmF16F16Kernel = "gemm_f16_f16": GemmF16F16 {
    body: "gemm_f16_f16.wgsl",
    uses: [F16_GEMM_HELPERS, GEMM_F16_TILE, HALF],
    needs: Caps::F16,
    wg: 256,
    axis: F16Rows,
    grid: |p| [p.n.div_ceil(64), p.m.div_ceil(64), 1],
  }
  /// F16-staged F32 GEMM for non-cooperative `shader-f16` GPUs (`gemm_f16_f32.wgsl`).
  GemmF16F32Kernel = "gemm_f16_f32": GemmF16F32 {
    body: "gemm_f16_f32.wgsl",
    uses: [F16_GEMM_HELPERS, GEMM_F16_TILE, HALF],
    needs: Caps::F16,
    wg: 256,
    axis: F16Rows,
    grid: |p| [p.n.div_ceil(64), p.m.div_ceil(64), 1],
  }
  /// Compact 16 KiB LDS F16-staged Q8_0 GEMM (`gemm_f16_16k_q8.wgsl`).
  GemmF16CompactQ8Kernel = "gemm_f16_16k_q8": GemmF16Ovf {
    body: "gemm_f16_16k_q8.wgsl",
    uses: [F16_GEMM_HELPERS, GEMM_F16_16K_TILE],
    needs: Caps::F16,
    wg: 128,
    axis: (),
    grid: |p| [p.n.div_ceil(64), p.m.div_ceil(64), 1],
  }
  /// Compact 16 KiB LDS F16-staged F16 GEMM (`gemm_f16_16k_f16.wgsl`).
  GemmF16CompactF16Kernel = "gemm_f16_16k_f16": GemmF16Ovf {
    body: "gemm_f16_16k_f16.wgsl",
    uses: [F16_GEMM_HELPERS, GEMM_F16_16K_TILE, HALF_PACK4],
    needs: Caps::F16,
    wg: 128,
    axis: (),
    grid: |p| [p.n.div_ceil(64), p.m.div_ceil(64), 1],
  }
  /// Compact 16 KiB LDS F16-staged F32 GEMM (`gemm_f16_16k_f32.wgsl`).
  GemmF16CompactF32Kernel = "gemm_f16_16k_f32": GemmF16Ovf {
    body: "gemm_f16_16k_f32.wgsl",
    uses: [F16_GEMM_HELPERS, GEMM_F16_16K_TILE],
    needs: Caps::F16,
    wg: 128,
    axis: (),
    grid: |p| [p.n.div_ceil(64), p.m.div_ceil(64), 1],
  }
  /// Indirect exact F32 fallback for compact Q8_0 GEMM (`gemm_f16_16k_exact_q8.wgsl`).
  GemmF16ExactQ8Kernel = "gemm_f16_16k_exact_q8": GemmF16Exact {
    body: "gemm_f16_16k_exact_q8.wgsl",
    uses: [F16_Q8_HELPERS, GEMM_F16_16K_EXACT_TILE, HALF],
    needs: Caps::PORTABLE,
    wg: 128,
    axis: (),
    grid: |p| [p.n.div_ceil(64), p.m.div_ceil(64), 1],
  }
  /// Indirect exact F32 fallback for compact F16 GEMM (`gemm_f16_16k_exact_f16.wgsl`).
  GemmF16ExactF16Kernel = "gemm_f16_16k_exact_f16": GemmF16Exact {
    body: "gemm_f16_16k_exact_f16.wgsl",
    uses: [F16_GEMM_HELPERS, GEMM_F16_16K_EXACT_TILE, HALF, HALF_PACK4],
    needs: Caps::PORTABLE,
    wg: 128,
    axis: (),
    grid: |p| [p.n.div_ceil(64), p.m.div_ceil(64), 1],
  }
  /// Indirect exact F32 fallback for compact F32 GEMM (`gemm_f16_16k_exact_f32.wgsl`).
  GemmF16ExactF32Kernel = "gemm_f16_16k_exact_f32": GemmF16Exact {
    body: "gemm_f16_16k_exact_f32.wgsl",
    uses: [F16_GEMM_HELPERS, GEMM_F16_16K_EXACT_TILE, HALF],
    needs: Caps::PORTABLE,
    wg: 128,
    axis: (),
    grid: |p| [p.n.div_ceil(64), p.m.div_ceil(64), 1],
  }
  /// Resets compact overflow indirect dispatch args (`compact_reset.wgsl`).
  CompactResetKernel = "compact_reset": CompactReset {
    body: "compact_reset.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 1,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Cooperative 8×8 packed-weight GEMM (`gemm_fast.wgsl`).
  GemmFastM8PackedKernel = "gemm_fast_m8_packed": Gemm {
    body: "gemm_fast.wgsl",
    uses: [
      COOP8_F16_ALIASES,
      GEMM_WTYPE,
      GEMM_BIND_BIAS,
      GEMM_BIND_W,
      GEMM_EPILOGUE,
      WEIGHTS,
      FAST_STAGE_PACKED,
    ],
    needs: Caps::F16.or(Caps::SUBGROUP).or(Caps::COOP),
    wg: 128,
    axis: (super::GemmWeight, FastRowM8),
    grid: |p| [p.n.div_ceil(64), p.m.div_ceil(32), 1],
  }
  /// Cooperative 8×8 native F16-weight GEMM (`gemm_fast.wgsl`).
  GemmFastM8F16Kernel = "gemm_fast_m8_f16": Gemm {
    body: "gemm_fast.wgsl",
    uses: [
      COOP8_F16_ALIASES,
      GEMM_WTYPE,
      GEMM_BIND_BIAS,
      GEMM_BIND_W,
      GEMM_EPILOGUE,
      WEIGHTS,
      FAST_STAGE_F16,
    ],
    needs: Caps::F16.or(Caps::SUBGROUP).or(Caps::COOP),
    wg: 128,
    axis: (super::GemmWeight, FastRowM8),
    grid: |p| [p.n.div_ceil(64), p.m.div_ceil(32), 1],
  }
  /// Cooperative 16×16 Wave32 packed-weight GEMM (`gemm_fast.wgsl`).
  GemmFastM16W32PackedKernel = "gemm_fast_m16_w32_packed": Gemm {
    body: "gemm_fast.wgsl",
    uses: [
      COOP16_F16_ALIASES,
      GEMM_WTYPE,
      GEMM_BIND_BIAS,
      GEMM_BIND_W,
      GEMM_EPILOGUE,
      WEIGHTS,
      FAST_STAGE_PACKED,
    ],
    needs: Caps::F16.or(Caps::SUBGROUP).or(Caps::COOP),
    wg: 128,
    axis: (super::GemmWeight, FastRowM16),
    grid: |p| [p.n.div_ceil(128), p.m.div_ceil(64), 1],
  }
  /// Cooperative 16×16 Wave32 native F16-weight GEMM (`gemm_fast.wgsl`).
  GemmFastM16W32F16Kernel = "gemm_fast_m16_w32_f16": Gemm {
    body: "gemm_fast.wgsl",
    uses: [
      COOP16_F16_ALIASES,
      GEMM_WTYPE,
      GEMM_BIND_BIAS,
      GEMM_BIND_W,
      GEMM_EPILOGUE,
      WEIGHTS,
      FAST_STAGE_F16,
    ],
    needs: Caps::F16.or(Caps::SUBGROUP).or(Caps::COOP),
    wg: 128,
    axis: (super::GemmWeight, FastRowM16),
    grid: |p| [p.n.div_ceil(128), p.m.div_ceil(64), 1],
  }
  /// Cooperative 16×16 Wave64 packed-weight GEMM (`gemm_fast.wgsl`).
  GemmFastM16W64PackedKernel = "gemm_fast_m16_w64_packed": Gemm {
    body: "gemm_fast.wgsl",
    uses: [
      COOP16_F16_ALIASES,
      GEMM_WTYPE,
      GEMM_BIND_BIAS,
      GEMM_BIND_W,
      GEMM_EPILOGUE,
      WEIGHTS,
      FAST_STAGE_PACKED,
    ],
    needs: Caps::F16.or(Caps::SUBGROUP).or(Caps::COOP),
    wg: 256,
    axis: (super::GemmWeight, FastW64Axis),
    grid: |p| [p.n.div_ceil(128), p.m.div_ceil(64), 1],
  }
  /// Cooperative 16×16 Wave64 native F16-weight GEMM (`gemm_fast.wgsl`).
  GemmFastM16W64F16Kernel = "gemm_fast_m16_w64_f16": Gemm {
    body: "gemm_fast.wgsl",
    uses: [
      COOP16_F16_ALIASES,
      GEMM_WTYPE,
      GEMM_BIND_BIAS,
      GEMM_BIND_W,
      GEMM_EPILOGUE,
      WEIGHTS,
      FAST_STAGE_F16,
    ],
    needs: Caps::F16.or(Caps::SUBGROUP).or(Caps::COOP),
    wg: 256,
    axis: (super::GemmWeight, FastW64Axis),
    grid: |p| [p.n.div_ceil(128), p.m.div_ceil(64), 1],
  }
  /// Portable Cohere per-head RMS norm with optional NeoX RoPE (`cohere_head_norm.wgsl`).
  CohereHeadNormKernel = "cohere_head_norm": CohereHeadNorm {
    body: "cohere_head_norm.wgsl",
    uses: [GEMM_SUM64, ROPE, COHERE_NORM_ROTATE_PAIR],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Subgroup Cohere per-head RMS norm with optional NeoX RoPE (`cohere_head_norm.wgsl`).
  CohereHeadNormSgKernel = "cohere_head_norm_sg": CohereHeadNorm {
    body: "cohere_head_norm.wgsl",
    uses: [GEMM_SUM64_SG, ROPE, COHERE_NORM_ROTATE_PAIR],
    needs: Caps::SUBGROUP,
    wg: 64,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Portable fused q/k norm, NeoX RoPE, and F16 KV pack (`cohere_qkv_norm_pack.wgsl`).
  CohereQkvNormPackKernel = "cohere_qkv_norm_pack": CohereQkvNormPack {
    body: "cohere_qkv_norm_pack.wgsl",
    uses: [HALF, GEMM_SUM64, ROPE, COHERE_NORM_ROTATE_PAIR],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |p| [p.heads + 2 * p.kv_heads, 1, 1],
  }
  /// Subgroup fused q/k norm, NeoX RoPE, and F16 KV pack (`cohere_qkv_norm_pack.wgsl`).
  CohereQkvNormPackSgKernel = "cohere_qkv_norm_pack_sg": CohereQkvNormPack {
    body: "cohere_qkv_norm_pack.wgsl",
    uses: [HALF, GEMM_SUM64_SG, ROPE, COHERE_NORM_ROTATE_PAIR],
    needs: Caps::SUBGROUP,
    wg: 64,
    axis: (),
    grid: |p| [p.heads + 2 * p.kv_heads, 1, 1],
  }
  /// Portable row-wise SwiGLU (`cohere_swiglu_rows.wgsl`).
  CohereSwigluRowsKernel = "cohere_swiglu_rows": CohereSwigluRows {
    body: "cohere_swiglu_rows.wgsl",
    uses: [ACTIVATIONS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.ch.div_ceil(256), 1, 1],
  }
  /// Portable Gemma 3 GeGLU (`gemma3_geglu.wgsl`).
  G3GegluKernel = "g3_geglu": G3Geglu {
    body: "gemma3_geglu.wgsl",
    uses: [ACTIVATIONS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.ch.div_ceil(256), 1, 1],
  }
  /// Portable Gemma 3 slice scale (`gemma3_scale.wgsl`).
  G3ScaleKernel = "g3_scale": G3Scale {
    body: "gemma3_scale.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.n.div_ceil(256).min(65535), 1, 1],
  }
  /// Portable Gemma 3 F16 KV cache packer (`gemma3_kv_pack.wgsl`).
  G3KvPackKernel = "g3_kv_pack": G3KvPack {
    body: "gemma3_kv_pack.wgsl",
    uses: [HALF],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |p| [p.kv_heads, 1, 1],
  }
  /// Portable Gemma 3 sliding-window GQA attention (`gemma3_attend.wgsl`).
  G3AttendKernel = "g3_attend": G3Attend {
    body: "gemma3_attend.wgsl",
    uses: [ATTEND_KEYS_CONST, REDUCE256, KV_DOT_K, KV_V_ACC],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.keys.div_ceil(256), 1, 1],
  }
  /// Portable Gemma 3 split-attention combine (`gemma3_combine.wgsl`).
  G3CombineKernel = "g3_combine": G3Combine {
    body: "gemma3_combine.wgsl",
    uses: [ATTEND_KEYS_CONST, REDUCE256],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Portable Gemma 3 in-place RMSNorm residual add (`gemma3_rms_add.wgsl`).
  G3RmsAddKernel = "g3_rms_add": G3RmsAdd {
    body: "gemma3_rms_add.wgsl",
    uses: [REDUCE256],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Portable Gemma 4 GeGLU / PLE gate (`g4_gelu_mul.wgsl`).
  G4GeluMulKernel = "g4_gelu_mul": G4GeluMul {
    body: "g4_gelu_mul.wgsl",
    uses: [ACTIVATIONS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.cols.div_ceil(256), 1, 1],
  }
  /// Portable Gemma 4 per-layer input mix (`g4_ple.wgsl`).
  G4PleKernel = "g4_ple": G4Ple {
    body: "g4_ple.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| {
      let groups = p.n.div_ceil(256);
      [groups.min(65535), groups.div_ceil(65535), 1]
    },
  }
  /// Portable Gemma 4 post-norm residual add with scale (`g4_rms_add_scale.wgsl`).
  G4RmsAddScaleKernel = "g4_rms_add_scale": G4RmsAddScale {
    body: "g4_rms_add_scale.wgsl",
    uses: [GEMM_SUM64],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Subgroup Gemma 4 post-norm residual add with scale (`g4_rms_add_scale.wgsl`).
  G4RmsAddScaleSgKernel = "g4_rms_add_scale_sg": G4RmsAddScale {
    body: "g4_rms_add_scale.wgsl",
    uses: [GEMM_SUM64_SG],
    needs: Caps::SUBGROUP,
    wg: 64,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Portable Gemma 4 F16 KV row packer (`g4_pack.wgsl`).
  G4PackKernel = "g4_pack": G4Pack {
    body: "g4_pack.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.pairs.div_ceil(256), 1, 1],
  }
  /// Portable Gemma 4 batched F16 KV row packer (`g4_pack_rows.wgsl`).
  G4PackRowsKernel = "g4_pack_rows": G4PackRows {
    body: "g4_pack_rows.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.pairs.div_ceil(256), 1, 1],
  }
  /// Portable Gemma 4 per-head RMS norm + NeoX RoPE (`g4_head_norm_rows.wgsl`).
  G4HeadNormRowsKernel = "g4_head_norm_rows": G4HeadNormRows {
    body: "g4_head_norm_rows.wgsl",
    uses: [GEMM_SUM64, ROPE],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Subgroup Gemma 4 per-head RMS norm + NeoX RoPE (`g4_head_norm_rows.wgsl`).
  G4HeadNormRowsSgKernel = "g4_head_norm_rows_sg": G4HeadNormRows {
    body: "g4_head_norm_rows.wgsl",
    uses: [GEMM_SUM64_SG, ROPE],
    needs: Caps::SUBGROUP,
    wg: 64,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Portable Gemma 4 causal attention (`g4_attend_rows.wgsl`).
  G4AttendRowsKernel = "g4_attend_rows": G4Attend {
    body: "g4_attend_rows.wgsl",
    uses: [GEMM_SUM64, MAX64, G4_ATTEND_ROW],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |p| [p.heads, 1, 1],
  }
  /// Subgroup Gemma 4 causal attention (`g4_attend_rows.wgsl`).
  G4AttendRowsSgKernel = "g4_attend_rows_sg": G4Attend {
    body: "g4_attend_rows.wgsl",
    uses: [GEMM_SUM64_SG, MAX64_SG, G4_ATTEND_ROW],
    needs: Caps::SUBGROUP,
    wg: 64,
    axis: (),
    grid: |p| [p.heads, 1, 1],
  }
  /// Portable Gemma 4 batched causal attention (`g4_attend_rows_pos.wgsl`).
  G4AttendRowsPosKernel = "g4_attend_rows_pos": G4AttendPos {
    body: "g4_attend_rows_pos.wgsl",
    uses: [GEMM_SUM64, MAX64, G4_ATTEND_ROW],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |p| [p.heads, 1, 1],
  }
  /// Subgroup Gemma 4 batched causal attention (`g4_attend_rows_pos.wgsl`).
  G4AttendRowsPosSgKernel = "g4_attend_rows_pos_sg": G4AttendPos {
    body: "g4_attend_rows_pos.wgsl",
    uses: [GEMM_SUM64_SG, MAX64_SG, G4_ATTEND_ROW],
    needs: Caps::SUBGROUP,
    wg: 64,
    axis: (),
    grid: |p| [p.heads, 1, 1],
  }
  /// Portable Zapformer 3×3 2D im2col (`zap_im2col2d.wgsl`).
  ZapIm2col2dKernel = "zap_im2col2d": ZapIm2col2d {
    body: "zap_im2col2d.wgsl",
    uses: [IM2COL2D_FLAGS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [(p.fo * p.width).div_ceil(256), 1, 1],
  }
  /// Portable Zapformer causal depthwise 3×3 ConvNeXt conv (`zap_dw2d.wgsl`).
  ZapDw2dKernel = "zap_dw2d": ZapDw2d {
    body: "zap_dw2d.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [(p.f * p.ch).div_ceil(256), p.t, 1],
  }
  /// Portable Zapformer row RMS norm (`zap_rms_norm.wgsl`).
  ZapRmsNormKernel = "zap_rms_norm": ZapRmsNorm {
    body: "zap_rms_norm.wgsl",
    uses: [REDUCE256],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Subgroup Zapformer row RMS norm (`zap_rms_norm.wgsl`).
  ZapRmsNormSgKernel = "zap_rms_norm_sg": ZapRmsNorm {
    body: "zap_rms_norm.wgsl",
    uses: [REDUCE256_SG],
    needs: Caps::SUBGROUP,
    wg: 256,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Portable Zapformer single-wave vec4 RMS norm (`zap_rms_norm_row.wgsl`).
  ZapRmsNormRowKernel = "zap_rms_norm_row": ZapRmsNormRow {
    body: "zap_rms_norm_row.wgsl",
    uses: [GEMM_SUM64],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Subgroup Zapformer single-wave vec4 RMS norm (`zap_rms_norm_row.wgsl`).
  ZapRmsNormRowSgKernel = "zap_rms_norm_row_sg": ZapRmsNormRow {
    body: "zap_rms_norm_row.wgsl",
    uses: [GEMM_SUM64_SG],
    needs: Caps::SUBGROUP,
    wg: 64,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Portable Zapformer layer-end mix norm (`zap_mix_norm.wgsl`).
  ZapMixNormKernel = "zap_mix_norm": ZapMixNorm {
    body: "zap_mix_norm.wgsl",
    uses: [REDUCE256],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Subgroup Zapformer layer-end mix norm (`zap_mix_norm.wgsl`).
  ZapMixNormSgKernel = "zap_mix_norm_sg": ZapMixNorm {
    body: "zap_mix_norm.wgsl",
    uses: [REDUCE256_SG],
    needs: Caps::SUBGROUP,
    wg: 256,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Portable Zapformer strided sigmoid gate (`zap_gate.wgsl`).
  ZapGateKernel = "zap_gate": ZapGate {
    body: "zap_gate.wgsl",
    uses: [ACTIVATIONS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.cols.div_ceil(256), 1, 1],
  }
  /// Portable Zapformer conv-module weighted column mean (`zap_col_mean.wgsl`).
  ZapColMeanKernel = "zap_col_mean": ZapColMean {
    body: "zap_col_mean.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.cols.div_ceil(64), 1, 1],
  }
  /// Portable Zapformer depthwise conv module (`zap_conv.wgsl`).
  ZapConvKernel = "zap_conv": ZapConv {
    body: "zap_conv.wgsl",
    uses: [ACTIVATIONS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.ch.div_ceil(256), p.t, 1],
  }
  /// Portable Zapformer split stack input scaling (`zap_scale2.wgsl`).
  ZapScale2Kernel = "zap_scale2": ZapScale2 {
    body: "zap_scale2.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| {
      let groups = p.n.div_ceil(256);
      [groups.min(65535), groups.div_ceil(65535), 1]
    },
  }
  /// Portable Zapformer range zero fill (`zap_zero.wgsl`).
  ZapZeroKernel = "zap_zero": ZapZero {
    body: "zap_zero.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.n.div_ceil(256).max(1), 1, 1],
  }
  /// Portable Zapformer interleaved rotary embedding (`zap_rope_pairs.wgsl`).
  ZapRopePairsKernel = "zap_rope_pairs": ZapRopePairs {
    body: "zap_rope_pairs.wgsl",
    uses: [ROPE],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [(p.heads * p.hd / 2).div_ceil(256), 1, 1],
  }
  /// Portable decoder causal GQA attention (`decode_attend.wgsl`).
  DecodeAttendKernel = "decode_attend": DecodeAttend {
    body: "decode_attend.wgsl",
    uses: [ATTEND_KEYS_CONST, HALF, REDUCE256, KV_DOT_K_T, KV_V_ACC],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.n.div_ceil(256), 1, 1],
  }
  /// Subgroup decoder causal GQA attention (`decode_attend.wgsl`).
  DecodeAttendSgKernel = "decode_attend_sg": DecodeAttend {
    body: "decode_attend.wgsl",
    uses: [ATTEND_KEYS_CONST, HALF, REDUCE256_SG, KV_DOT_K_T, KV_V_ACC],
    needs: Caps::SUBGROUP,
    wg: 256,
    axis: (),
    grid: |p| [p.n.div_ceil(256), 1, 1],
  }
  /// Portable decoder split-attention combine (`decode_combine.wgsl`).
  DecodeCombineKernel = "decode_combine": DecodeCombine {
    body: "decode_combine.wgsl",
    uses: [ATTEND_KEYS_CONST, RED128, REDUCE128],
    needs: Caps::PORTABLE,
    wg: 128,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Subgroup decoder split-attention combine (`decode_combine.wgsl`).
  DecodeCombineSgKernel = "decode_combine_sg": DecodeCombine {
    body: "decode_combine.wgsl",
    uses: [ATTEND_KEYS_CONST, RED128, REDUCE128_SG],
    needs: Caps::SUBGROUP,
    wg: 128,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Portable decoder transposed F16 K/V cache packer (`decode_pack.wgsl`).
  DecodePackKernel = "decode_pack": DecodePack {
    body: "decode_pack.wgsl",
    uses: [HALF],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| {
      if p.rows == 1 {
        [p.dim.div_ceil(256), 1, 1]
      } else {
        [p.rows.div_ceil(16), p.dim.div_ceil(16), 1]
      }
    },
  }
  /// Portable Qwen3.5 causal depthwise conv1d + SiLU (`q35_conv_silu.wgsl`).
  Q35ConvSiluKernel = "q35_conv_silu": Q35Conv {
    body: "q35_conv_silu.wgsl",
    uses: [ACTIVATIONS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.conv_dim.div_ceil(256), 1, 1],
  }
  /// Portable Qwen3.5 GDN Q/K L2 norm + decay/beta prep (`q35_gdn_prep.wgsl`).
  Q35GdnPrepKernel = "q35_gdn_prep": Q35GdnPrep {
    body: "q35_gdn_prep.wgsl",
    uses: [GEMM_SUM64, ACTIVATIONS],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |p| [2 * p.num_k_heads + 1, 1, 1],
  }
  /// Subgroup Qwen3.5 GDN Q/K L2 norm + decay/beta prep (`q35_gdn_prep.wgsl`).
  Q35GdnPrepSgKernel = "q35_gdn_prep_sg": Q35GdnPrep {
    body: "q35_gdn_prep.wgsl",
    uses: [GEMM_SUM64_SG, ACTIVATIONS],
    needs: Caps::SUBGROUP,
    wg: 64,
    axis: (),
    grid: |p| [2 * p.num_k_heads + 1, 1, 1],
  }
  /// Portable Qwen3.5 Gated DeltaNet recurrence (`q35_gdn_recur.wgsl`).
  Q35GdnRecurKernel = "q35_gdn_recur": Q35GdnRecur {
    body: "q35_gdn_recur.wgsl",
    uses: [Q35_ROWS_RESET, Q35_HEAD_LANE, Q35_BA_LAYOUT, GEMM_GROUP_SUM, Q35_GDN_STEP],
    needs: Caps::PORTABLE,
    wg: 32,
    axis: (),
    grid: |p| [p.hd, p.head_lane.num_v_heads(), 1],
  }
  /// Subgroup Qwen3.5 Gated DeltaNet recurrence (`q35_gdn_recur.wgsl`).
  Q35GdnRecurSgKernel = "q35_gdn_recur_sg": Q35GdnRecur {
    body: "q35_gdn_recur.wgsl",
    uses: [Q35_ROWS_RESET, Q35_HEAD_LANE, Q35_BA_LAYOUT, GEMM_GROUP_SUM_SG, Q35_GDN_STEP],
    needs: Caps::SUBGROUP,
    wg: 32,
    axis: (),
    grid: |p| [p.hd, p.head_lane.num_v_heads(), 1],
  }
  /// Portable Qwen3.5 per-head gated RMSNorm (`q35_norm_gated.wgsl`).
  Q35NormGatedKernel = "q35_norm_gated": Q35NormGated {
    body: "q35_norm_gated.wgsl",
    uses: [GEMM_SUM64, ACTIVATIONS],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |p| [p.num_v_heads, 1, 1],
  }
  /// Subgroup Qwen3.5 per-head gated RMSNorm (`q35_norm_gated.wgsl`).
  Q35NormGatedSgKernel = "q35_norm_gated_sg": Q35NormGated {
    body: "q35_norm_gated.wgsl",
    uses: [GEMM_SUM64_SG, ACTIVATIONS],
    needs: Caps::SUBGROUP,
    wg: 64,
    axis: (),
    grid: |p| [p.num_v_heads, 1, 1],
  }
  /// Portable Qwen3.5 full-attention prep (`q35_attn_prep.wgsl`).
  Q35AttnPrepKernel = "q35_attn_prep": Q35AttnPrep {
    body: "q35_attn_prep.wgsl",
    uses: [Q35_HEAD_COUNTS, Q35_HEAD_ROPE, GEMM_SUM64, Q35_ATTN_PREP_IMPL],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |p| [p.counts.heads() + 2 * p.counts.kv_heads(), 1, 1],
  }
  /// Subgroup Qwen3.5 full-attention prep (`q35_attn_prep.wgsl`).
  Q35AttnPrepSgKernel = "q35_attn_prep_sg": Q35AttnPrep {
    body: "q35_attn_prep.wgsl",
    uses: [Q35_HEAD_COUNTS, Q35_HEAD_ROPE, GEMM_SUM64_SG, Q35_ATTN_PREP_IMPL],
    needs: Caps::SUBGROUP,
    wg: 64,
    axis: (),
    grid: |p| [p.counts.heads() + 2 * p.counts.kv_heads(), 1, 1],
  }
  /// Portable Qwen3.5 gated GQA attention (`q35_attend_gated.wgsl`).
  Q35AttendGatedKernel = "q35_attend_gated": Q35Attend {
    body: "q35_attend_gated.wgsl",
    uses: [REDUCE256, Q35_ATTEND_IMPL],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.keys.div_ceil(256), 1, 1],
  }
  /// Subgroup Qwen3.5 gated GQA attention (`q35_attend_gated.wgsl`).
  Q35AttendGatedSgKernel = "q35_attend_gated_sg": Q35Attend {
    body: "q35_attend_gated.wgsl",
    uses: [REDUCE256_SG, Q35_ATTEND_IMPL],
    needs: Caps::SUBGROUP,
    wg: 256,
    axis: (),
    grid: |p| [p.keys.div_ceil(256), 1, 1],
  }
  /// Portable Qwen3.5 gated split-attention combine (`q35_combine_gated.wgsl`).
  Q35CombineGatedKernel = "q35_combine_gated": Q35Combine {
    body: "q35_combine_gated.wgsl",
    uses: [REDUCE256, Q35_COMBINE_GATED_ROW],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Subgroup Qwen3.5 gated split-attention combine (`q35_combine_gated.wgsl`).
  Q35CombineGatedSgKernel = "q35_combine_gated_sg": Q35Combine {
    body: "q35_combine_gated.wgsl",
    uses: [REDUCE256_SG, Q35_COMBINE_GATED_ROW],
    needs: Caps::SUBGROUP,
    wg: 256,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Portable Qwen3.5 `u32` range copy (`q35_copy_u32.wgsl`).
  Q35CopyU32Kernel = "q35_copy_u32": Q35CopyU32 {
    body: "q35_copy_u32.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| {
      let groups = p.count.div_ceil(256);
      [groups.min(65535), groups.div_ceil(65535), 1]
    },
  }
  /// Portable batched Qwen3.5 causal depthwise conv1d + SiLU (`q35_conv_silu_b.wgsl`).
  Q35ConvSiluBKernel = "q35_conv_silu_b": Q35ConvB {
    body: "q35_conv_silu_b.wgsl",
    uses: [LANE_PHYS, ACTIVATIONS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.conv_dim.div_ceil(256), 1, 1],
  }
  /// Portable batched Qwen3.5 Gated DeltaNet recurrence (`q35_gdn_recur_b.wgsl`).
  Q35GdnRecurBKernel = "q35_gdn_recur_b": Q35GdnRecurB {
    body: "q35_gdn_recur_b.wgsl",
    uses: [LANE_PHYS, Q35_BA_LAYOUT, GEMM_GROUP_SUM, Q35_GDN_STEP],
    needs: Caps::PORTABLE,
    wg: 32,
    axis: (),
    grid: |p| [p.hd, p.num_v_heads, 1],
  }
  /// Subgroup batched Qwen3.5 Gated DeltaNet recurrence (`q35_gdn_recur_b.wgsl`).
  Q35GdnRecurBSgKernel = "q35_gdn_recur_b_sg": Q35GdnRecurB {
    body: "q35_gdn_recur_b.wgsl",
    uses: [LANE_PHYS, Q35_BA_LAYOUT, GEMM_GROUP_SUM_SG, Q35_GDN_STEP],
    needs: Caps::SUBGROUP,
    wg: 32,
    axis: (),
    grid: |p| [p.hd, p.num_v_heads, 1],
  }
  /// Portable batched Qwen3.5 full-attention prep (`q35_attn_prep_b.wgsl`).
  Q35AttnPrepBKernel = "q35_attn_prep_b": Q35AttnPrepB {
    body: "q35_attn_prep_b.wgsl",
    uses: [LANE_PHYS, Q35_HEAD_COUNTS, Q35_HEAD_ROPE, GEMM_SUM64, Q35_ATTN_PREP_IMPL],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |p| [p.counts.heads() + 2 * p.counts.kv_heads(), 1, 1],
  }
  /// Subgroup batched Qwen3.5 full-attention prep (`q35_attn_prep_b.wgsl`).
  Q35AttnPrepBSgKernel = "q35_attn_prep_b_sg": Q35AttnPrepB {
    body: "q35_attn_prep_b.wgsl",
    uses: [LANE_PHYS, Q35_HEAD_COUNTS, Q35_HEAD_ROPE, GEMM_SUM64_SG, Q35_ATTN_PREP_IMPL],
    needs: Caps::SUBGROUP,
    wg: 64,
    axis: (),
    grid: |p| [p.counts.heads() + 2 * p.counts.kv_heads(), 1, 1],
  }
  /// Portable batched Qwen3.5 gated GQA attention (`q35_attend_gated_b.wgsl`).
  Q35AttendGatedBKernel = "q35_attend_gated_b": Q35AttendB {
    body: "q35_attend_gated_b.wgsl",
    uses: [LANE_PHYS, REDUCE256, Q35_ATTEND_IMPL],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.max_n.div_ceil(256), 1, 1],
  }
  /// Subgroup batched Qwen3.5 gated GQA attention (`q35_attend_gated_b.wgsl`).
  Q35AttendGatedBSgKernel = "q35_attend_gated_b_sg": Q35AttendB {
    body: "q35_attend_gated_b.wgsl",
    uses: [LANE_PHYS, REDUCE256_SG, Q35_ATTEND_IMPL],
    needs: Caps::SUBGROUP,
    wg: 256,
    axis: (),
    grid: |p| [p.max_n.div_ceil(256), 1, 1],
  }
  /// Portable batched Qwen3.5 gated split-attention combine (`q35_combine_gated_b.wgsl`).
  Q35CombineGatedBKernel = "q35_combine_gated_b": Q35CombineB {
    body: "q35_combine_gated_b.wgsl",
    uses: [REDUCE256, Q35_COMBINE_GATED_ROW],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Subgroup batched Qwen3.5 gated split-attention combine (`q35_combine_gated_b.wgsl`).
  Q35CombineGatedBSgKernel = "q35_combine_gated_b_sg": Q35CombineB {
    body: "q35_combine_gated_b.wgsl",
    uses: [REDUCE256_SG, Q35_COMBINE_GATED_ROW],
    needs: Caps::SUBGROUP,
    wg: 256,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Portable stage-1 batched Qwen3.5 argmax (`q35_argmax_b_part.wgsl`).
  Q35ArgmaxBPartKernel = "q35_argmax_b_part": Q35ArgmaxBPart {
    body: "q35_argmax_b_part.wgsl",
    uses: [ARGMAX],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.parts, 1, 1],
  }
  /// Portable stage-2 batched Qwen3.5 argmax merge (`q35_argmax_b_merge.wgsl`).
  Q35ArgmaxBMergeKernel = "q35_argmax_b_merge": Q35ArgmaxBMerge {
    body: "q35_argmax_b_merge.wgsl",
    uses: [ARGMAX],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Portable Qwen3.5 per-lane position increment (`q35_inc_pos.wgsl`).
  Q35IncPosKernel = "q35_inc_pos": Q35IncPos {
    body: "q35_inc_pos.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 32,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Portable batched Qwen3/MOSS Q/K norm, RoPE, and F16 KV pack (`q3b_qkv_norm_pack.wgsl`).
  Q3bQkvNormPackKernel = "q3b_qkv_norm_pack": Q3bQkv {
    body: "q3b_qkv_norm_pack.wgsl",
    uses: [LANE_PHYS, Q3B_ROPE_SPEC, HALF, GEMM_SUM64, Q3B_NORM_ROPE],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |p| [p.heads + 2 * p.kv_heads, 1, 1],
  }
  /// Subgroup batched Qwen3/MOSS Q/K norm, RoPE, and F16 KV pack (`q3b_qkv_norm_pack.wgsl`).
  Q3bQkvNormPackSgKernel = "q3b_qkv_norm_pack_sg": Q3bQkv {
    body: "q3b_qkv_norm_pack.wgsl",
    uses: [LANE_PHYS, Q3B_ROPE_SPEC, HALF, GEMM_SUM64_SG, Q3B_NORM_ROPE],
    needs: Caps::SUBGROUP,
    wg: 64,
    axis: (),
    grid: |p| [p.heads + 2 * p.kv_heads, 1, 1],
  }
  /// Portable batched Qwen3/MOSS Q/K norm, RoPE, and Q8_0 KV pack (`q3b_qkv_norm_pack_q8.wgsl`).
  Q3bQkvNormPackQ8Kernel = "q3b_qkv_norm_pack_q8": Q3bQkvQ8 {
    body: "q3b_qkv_norm_pack_q8.wgsl",
    uses: [LANE_PHYS, Q3B_ROPE_SPEC, GEMM_SUM64, Q3B_MAX32, Q3B_NORM_ROPE, Q3B_Q8_PACK],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |p| [p.heads + 2 * p.kv_heads, 1, 1],
  }
  /// Subgroup batched Qwen3/MOSS Q/K norm, RoPE, and Q8_0 KV pack (`q3b_qkv_norm_pack_q8.wgsl`).
  Q3bQkvNormPackQ8SgKernel = "q3b_qkv_norm_pack_q8_sg": Q3bQkvQ8 {
    body: "q3b_qkv_norm_pack_q8.wgsl",
    uses: [LANE_PHYS, Q3B_ROPE_SPEC, GEMM_SUM64_SG, Q3B_MAX32_SG, Q3B_NORM_ROPE, Q3B_Q8_PACK],
    needs: Caps::SUBGROUP,
    wg: 64,
    axis: (),
    grid: |p| [p.heads + 2 * p.kv_heads, 1, 1],
  }
  /// Portable batched Qwen3/MOSS F16 GQA-paired attention (`q3b_attend.wgsl`).
  Q3bAttendKernel = "q3b_attend": Q3bAttend {
    body: "q3b_attend.wgsl",
    uses: [
      LANE_PHYS,
      Q3B_HEADS_TPW,
      ATTEND_KEYS_CONST,
      HALF,
      Q3B_SCORES,
      Q3B_REDUCE256_PAIR,
      KV_DOT_K_T,
      Q3B_KV_DOT_K_PAIR,
      KV_V_ACC,
      Q3B_KV_V_ACC_PAIR,
    ],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.max_n.div_ceil(p.heads_tpw.tpw().max(1) * 256), 1, 1],
  }
  /// Subgroup batched Qwen3/MOSS F16 GQA-paired attention (`q3b_attend.wgsl`).
  Q3bAttendSgKernel = "q3b_attend_sg": Q3bAttend {
    body: "q3b_attend.wgsl",
    uses: [
      LANE_PHYS,
      Q3B_HEADS_TPW,
      ATTEND_KEYS_CONST,
      HALF,
      Q3B_SCORES,
      Q3B_REDUCE256_PAIR_SG,
      KV_DOT_K_T,
      Q3B_KV_DOT_K_PAIR,
      KV_V_ACC,
      Q3B_KV_V_ACC_PAIR,
    ],
    needs: Caps::SUBGROUP,
    wg: 256,
    axis: (),
    grid: |p| [p.max_n.div_ceil(p.heads_tpw.tpw().max(1) * 256), 1, 1],
  }
  /// Portable batched Qwen3/MOSS Q8_0 GQA-paired attention (`q3b_attend_q8.wgsl`).
  Q3bAttendQ8Kernel = "q3b_attend_q8": Q3bAttendQ8 {
    body: "q3b_attend_q8.wgsl",
    uses: [LANE_PHYS, Q3B_HEADS_TPW, ATTEND_KEYS_CONST, HALF, Q3B_SCORES, Q3B_REDUCE256_PAIR],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.max_n.div_ceil(p.heads_tpw.tpw().max(1) * 256), 1, 1],
  }
  /// Subgroup batched Qwen3/MOSS Q8_0 GQA-paired attention (`q3b_attend_q8.wgsl`).
  Q3bAttendQ8SgKernel = "q3b_attend_q8_sg": Q3bAttendQ8 {
    body: "q3b_attend_q8.wgsl",
    uses: [LANE_PHYS, Q3B_HEADS_TPW, ATTEND_KEYS_CONST, HALF, Q3B_SCORES, Q3B_REDUCE256_PAIR_SG],
    needs: Caps::SUBGROUP,
    wg: 256,
    axis: (),
    grid: |p| [p.max_n.div_ceil(p.heads_tpw.tpw().max(1) * 256), 1, 1],
  }
  /// Portable batched Qwen3/MOSS split-attention combine (`q3b_combine.wgsl`).
  Q3bCombineKernel = "q3b_combine": Q3bCombine {
    body: "q3b_combine.wgsl",
    uses: [Q3B_HEADS_TPW, ATTEND_KEYS_CONST, RED128, REDUCE128],
    needs: Caps::PORTABLE,
    wg: 128,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Subgroup batched Qwen3/MOSS split-attention combine (`q3b_combine.wgsl`).
  Q3bCombineSgKernel = "q3b_combine_sg": Q3bCombine {
    body: "q3b_combine.wgsl",
    uses: [Q3B_HEADS_TPW, ATTEND_KEYS_CONST, RED128, REDUCE128_SG],
    needs: Caps::SUBGROUP,
    wg: 128,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Portable Qwen3/MOSS Q8_0 KV row packer (`q3b_pack_q8_at.wgsl`).
  Q3bPackQ8AtKernel = "q3b_pack_q8_at": Q3bPackQ8 {
    body: "q3b_pack_q8_at.wgsl",
    uses: [GEMM_RED256, Q3B_MAX32, Q3B_Q8_PACK],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |p| [p.rows, 2 * p.kv_heads * (p.hd / 32).div_ceil(2), 1],
  }
  /// Subgroup Qwen3/MOSS Q8_0 KV row packer (`q3b_pack_q8_at.wgsl`).
  Q3bPackQ8AtSgKernel = "q3b_pack_q8_at_sg": Q3bPackQ8 {
    body: "q3b_pack_q8_at.wgsl",
    uses: [GEMM_RED256, Q3B_MAX32_SG, Q3B_Q8_PACK],
    needs: Caps::SUBGROUP,
    wg: 64,
    axis: (),
    grid: |p| [p.rows, 2 * p.kv_heads * (p.hd / 32).div_ceil(2), 1],
  }
  /// Portable Tiger per-sequence `GlobLN` + optional `PReLU` (`tiger_glob_ln.wgsl`).
  TigerGlobLnKernel = "tiger_glob_ln": TigerGlobLn {
    body: "tiger_glob_ln.wgsl",
    uses: [TIGER_MOMENTS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| tiger_grid_2d(p.other_len),
  }
  /// Portable Tiger F32 -> packed F16x2 `GlobLN` + optional `PReLU` (`tiger_glob_ln_to_h.wgsl`).
  TigerGlobLnToHKernel = "tiger_glob_ln_to_h": TigerGlobLnToH {
    body: "tiger_glob_ln_to_h.wgsl",
    uses: [TIGER_MOMENTS],
    needs: Caps::PORTABLE,
    wg: 128,
    axis: (),
    grid: |p| tiger_grid_2d(p.other_len),
  }
  /// Portable Tiger 5-level packed F16x2 adaptive average pool (`tiger_avg_pool5_h.wgsl`).
  TigerAvgPool5HKernel = "tiger_avg_pool5_h": TigerAvgPool5H {
    body: "tiger_avg_pool5_h.wgsl",
    uses: [TIGER_AVG_POOL],
    needs: Caps::PORTABLE,
    wg: 128,
    axis: (),
    grid: |p| [(p.c / 2).div_ceil(128), p.dst_len, p.other_len],
  }
  /// Portable Tiger single-level packed F16x2 adaptive average pool add (`tiger_avg_pool_add_h.wgsl`).
  TigerAvgPoolAddHKernel = "tiger_avg_pool_add_h": TigerAvgPoolAddH {
    body: "tiger_avg_pool_add_h.wgsl",
    uses: [TIGER_AVG_POOL],
    needs: Caps::PORTABLE,
    wg: 128,
    axis: (),
    grid: |p| [(p.c / 2).div_ceil(128), p.dst_len, p.other_len],
  }
  /// Portable Tiger fused `concat_block` + transpose (`tiger_concat_transpose.wgsl`).
  TigerConcatTransposeKernel = "tiger_concat_transpose": TigerConcatTranspose {
    body: "tiger_concat_transpose.wgsl",
    uses: [TIGER_COMMON],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.d1.div_ceil(4), p.d0, 1],
  }
  /// Portable Tiger residual add + stride pack (`tiger_add_pack_res.wgsl`).
  TigerAddPackResKernel = "tiger_add_pack_res": TigerAddPackRes {
    body: "tiger_add_pack_res.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| tiger_grid_2d(p.rows.div_ceil(4)),
  }
  /// Portable Tiger tiled Q/K/V `PReLU` + `LayerNorm4D` (`tiger_qkv_post_tiled.wgsl`).
  TigerQkvPostTiledKernel = "tiger_qkv_post_tiled": TigerQkvPost {
    body: "tiger_qkv_post_tiled.wgsl",
    uses: [TIGER_COMMON, TIGER_QKV_COMMON],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.seq_len.div_ceil(32), p.other_len, 1],
  }
  /// Portable Tiger generic Q/K/V `PReLU` + `LayerNorm4D` (`tiger_qkv_post.wgsl`).
  TigerQkvPostKernel = "tiger_qkv_post": TigerQkvPost {
    body: "tiger_qkv_post.wgsl",
    uses: [TIGER_COMMON, TIGER_QKV_COMMON],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |p| tiger_grid_2d((p.other_len * p.seq_len).div_ceil(64)),
  }
  /// Portable Tiger row softmax (`tiger_softmax_rows.wgsl`).
  TigerSoftmaxRowsKernel = "tiger_softmax_rows": TigerSoftmaxRows {
    body: "tiger_softmax_rows.wgsl",
    uses: [REDUCE256],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.seq_len, 1, 1],
  }
  /// Portable Tiger attention context scatter (`tiger_scatter_ctx.wgsl`).
  TigerScatterCtxKernel = "tiger_scatter_ctx": TigerScatterCtx {
    body: "tiger_scatter_ctx.wgsl",
    uses: [TIGER_SCATTER_FLAG],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.seq_len.div_ceil(4), p.other_len, 1],
  }
  /// Portable Tiger F32 depthwise Conv1d + optional `GlobLN` (`tiger_dw_conv_norm.wgsl`).
  TigerDwConvNormKernel = "tiger_dw_conv_norm": TigerDwConv {
    body: "tiger_dw_conv_norm.wgsl",
    uses: [TIGER_DW_CONV_FLAGS, TIGER_MOMENTS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| tiger_grid_2d(p.other_len),
  }
  /// Portable Tiger packed F16x2 depthwise Conv1d + `GlobLN` (`tiger_dw_conv_norm_h.wgsl`).
  TigerDwConvNormHKernel = "tiger_dw_conv_norm_h": TigerDwConvH {
    body: "tiger_dw_conv_norm_h.wgsl",
    uses: [TIGER_DW_CONV_FLAGS, TIGER_MOMENTS, TIGER_DW_H_CONV],
    needs: Caps::PORTABLE,
    wg: 128,
    axis: (),
    grid: |p| tiger_grid_2d(p.other_len),
  }
  /// Portable Tiger F32 fused IMS gate+val depthwise conv (`tiger_dw_conv_norm_pair.wgsl`).
  TigerDwConvNormPairKernel = "tiger_dw_conv_norm_pair": TigerDwPair {
    body: "tiger_dw_conv_norm_pair.wgsl",
    uses: [TIGER_MOMENTS_PAIR],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| tiger_grid_2d(p.other_len),
  }
  /// Portable Tiger packed F16x2 fused IMS gate+val depthwise conv (`tiger_dw_conv_norm_pair_h.wgsl`).
  TigerDwConvNormPairHKernel = "tiger_dw_conv_norm_pair_h": TigerDwPairH {
    body: "tiger_dw_conv_norm_pair_h.wgsl",
    uses: [TIGER_MOMENTS_PAIR],
    needs: Caps::PORTABLE,
    wg: 128,
    axis: (),
    grid: |p| tiger_grid_2d(p.other_len),
  }
  /// Portable Tiger fused `InjectionMultiSum` writing packed F16x2 (`tiger_dw_conv_norm_ims_h.wgsl`).
  TigerDwConvNormImsHKernel = "tiger_dw_conv_norm_ims_h": TigerDwImsH {
    body: "tiger_dw_conv_norm_ims_h.wgsl",
    uses: [TIGER_MOMENTS, TIGER_DW_H_CONV, TIGER_IMS_STORE_H],
    needs: Caps::PORTABLE,
    wg: 128,
    axis: (),
    grid: |p| tiger_grid_2d(p.other_len),
  }
  /// Portable Tiger fused `InjectionMultiSum` writing F32 (`tiger_dw_conv_norm_ims_h.wgsl`).
  TigerDwConvNormImsF32Kernel = "tiger_dw_conv_norm_ims_h_f32": TigerDwImsF32 {
    body: "tiger_dw_conv_norm_ims_h.wgsl",
    uses: [TIGER_MOMENTS, TIGER_DW_H_CONV, TIGER_IMS_STORE_F32],
    needs: Caps::PORTABLE,
    wg: 128,
    axis: (),
    grid: |p| tiger_grid_2d(p.other_len),
  }
  /// Portable Tiger `out_proj` `PReLU` + `LayerNorm4D` + residual (`tiger_out_proj_post.wgsl`).
  TigerOutProjPostKernel = "tiger_out_proj_post": TigerOutProjPost {
    body: "tiger_out_proj_post.wgsl",
    uses: [TIGER_LN_STATS],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |p| tiger_grid_2d(p.rows),
  }
  /// Portable Tiger `LayerNorm4D` + residual + transpose (`tiger_ln_add_res_transpose.wgsl`).
  TigerLnAddResTransposeKernel = "tiger_ln_add_res_transpose": TigerLnAddResTranspose {
    body: "tiger_ln_add_res_transpose.wgsl",
    uses: [TIGER_LN_STATS],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |p| [p.d1, p.d0, 1],
  }
  /// Portable Tiger in-place `LayerNorm4D` + residual (`tiger_ln_add_res_inplace.wgsl`).
  TigerLnAddResInplaceKernel = "tiger_ln_add_res_inplace": TigerLnAddResInplace {
    body: "tiger_ln_add_res_inplace.wgsl",
    uses: [TIGER_LN_STATS],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |p| tiger_grid_2d(p.rows),
  }
  /// Portable Tiger packed `LayerNorm4D` + residual (`tiger_ln_add_res_pack.wgsl`).
  TigerLnAddResPackKernel = "tiger_ln_add_res_pack": TigerLnAddResPack {
    body: "tiger_ln_add_res_pack.wgsl",
    uses: [TIGER_LN_STATS],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |p| tiger_grid_2d(p.rows),
  }
}

#[cfg(test)]
const ALL_COUNT: usize = PROD_ALL.len() + ops_test::ALL.len();

#[cfg(test)]
const ALL_BUF: [&crate::gpu::kernel::Def; ALL_COUNT] = {
  let mut out = [PROD_ALL[0]; ALL_COUNT];
  let mut i = 0;
  while i < PROD_ALL.len() {
    out[i] = PROD_ALL[i];
    i += 1;
  }
  let mut j = 0;
  while j < ops_test::ALL.len() {
    out[i + j] = ops_test::ALL[j];
    j += 1;
  }
  out
};

/// Every declared kernel (production and `#[cfg(test)]`), so shader validation cannot skip one.
#[cfg(test)]
pub(super) const ALL: &[&crate::gpu::kernel::Def] = &ALL_BUF;

/// Shared explicit layouts and lazy pipeline caches for `ops` and `spatial` kernels.
pub(super) struct OpsKernels {
  pub(super) layer_norm_abi: Abi<LayerNorm>,
  pub(super) layer_norm: Slots<LayerNormKernel>,
  pub(super) layer_norm_sg: Slots<LayerNormSgKernel>,
  pub(super) im2col_abi: Abi<Im2col>,
  pub(super) im2col: Slots<Im2colKernel>,
  pub(super) conv_glu_abi: Abi<ConvGlu>,
  pub(super) conv_glu: Slots<ConvGluKernel>,
  pub(super) conv_glu_sg: Slots<ConvGluSgKernel>,
  pub(super) rotary_abi: Abi<Rotary>,
  pub(super) rotary: Slots<RotaryKernel>,
  pub(super) group_norm_abi: Abi<GroupNorm>,
  pub(super) group_norm: Slots<GroupNormKernel>,
  pub(super) swiglu_abi: Abi<Swiglu>,
  pub(super) swiglu: Slots<SwigluKernel>,
  pub(super) relu_abi: Abi<Relu>,
  pub(super) relu: Slots<ReluKernel>,
  pub(super) argmax_abi: Abi<Argmax>,
  pub(super) argmax: Slots<ArgmaxKernel>,
  pub(super) argmax_part: Slots<ArgmaxPartKernel>,
  pub(super) argmax_merge_abi: Abi<ArgmaxMerge>,
  pub(super) argmax_merge: Slots<ArgmaxMergeKernel>,
  pub(super) mark_abi: Abi<Mark>,
  pub(super) mark: Slots<MarkKernel>,
  pub(super) copy_cols_abi: Abi<CopyCols>,
  pub(super) copy_cols: Slots<CopyColsKernel>,
  pub(super) depthwise_abi: Abi<Depthwise>,
  pub(super) depthwise: Slots<DepthwiseKernel>,
  pub(super) first_depthwise_abi: Abi<FirstDepthwise>,
  pub(super) first_depthwise: Slots<FirstDepthwiseKernel>,
  pub(super) flatten_abi: Abi<Flatten>,
  pub(super) flatten: Slots<FlattenKernel>,
}

impl OpsKernels {
  /// Allocates explicit layouts without compiling shaders; every pipeline compiles lazily on first
  /// use (or when probed at load for subgroup variants).
  pub(super) fn new(device: &wgpu::Device) -> Self {
    Self {
      layer_norm_abi: Abi::new(device),
      layer_norm: Slots::new(),
      layer_norm_sg: Slots::new(),
      im2col_abi: Abi::new(device),
      im2col: Slots::new(),
      conv_glu_abi: Abi::new(device),
      conv_glu: Slots::new(),
      conv_glu_sg: Slots::new(),
      rotary_abi: Abi::new(device),
      rotary: Slots::new(),
      group_norm_abi: Abi::new(device),
      group_norm: Slots::new(),
      swiglu_abi: Abi::new(device),
      swiglu: Slots::new(),
      relu_abi: Abi::new(device),
      relu: Slots::new(),
      argmax_abi: Abi::new(device),
      argmax: Slots::new(),
      argmax_part: Slots::new(),
      argmax_merge_abi: Abi::new(device),
      argmax_merge: Slots::new(),
      mark_abi: Abi::new(device),
      mark: Slots::new(),
      copy_cols_abi: Abi::new(device),
      copy_cols: Slots::new(),
      depthwise_abi: Abi::new(device),
      depthwise: Slots::new(),
      first_depthwise_abi: Abi::new(device),
      first_depthwise: Slots::new(),
      flatten_abi: Abi::new(device),
      flatten: Slots::new(),
    }
  }
}

fn flash_causal_fits(f: &Facts) -> std::result::Result<(), &'static str> {
  let min_sg = f.effective_min_subgroup();
  if min_sg < 8 || !min_sg.is_multiple_of(8) {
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
