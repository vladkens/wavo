// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::super::{ATTEND_KEYS, Buffer, Gpu, Q35_ARGMAX_PARTS, attend_len, kernels, shader};
use super::Pass;

fn qwen35(gpu: &Gpu) -> &kernels::Qwen35 {
  gpu.kernels.qwen35.get_or_init(|| {
    kernels::Qwen35::new(&gpu.device, gpu.reduction(32) == shader::Reduction::Subgroup)
  })
}

/// Parameters for [`Pass::q35_conv_silu`], [`Pass::q35_conv_silu_at`], and
/// [`Pass::q35_conv_silu_b`].
#[derive(Clone, Copy)]
pub(crate) struct Q35ConvArgs {
  /// Row count (or batch lane count for [`Pass::q35_conv_silu_b`]).
  pub rows: usize,
  pub conv_dim: usize,
  pub conv_k: usize,
  pub in_stride: usize,
}

/// Slice offset and reset flag for [`Pass::q35_conv_silu_at`].
#[derive(Clone, Copy)]
pub(crate) struct Q35ConvAt {
  pub start_row: usize,
  pub state_off: usize,
  pub reset: bool,
}

/// Parameters for [`Pass::q35_gdn_recur_at`] and [`Pass::q35_gdn_recur_b`].
#[derive(Clone, Copy)]
pub(crate) struct Q35GdnArgs {
  /// Row count (or batch lane count for [`Pass::q35_gdn_recur_b`]).
  pub rows: usize,
  /// `[conv_dim, num_k_heads, head_dim, num_v_heads, ba_stride, ba_off]`.
  pub dims: [usize; 6],
}

/// Slice offset and reset flag for [`Pass::q35_gdn_recur_at`].
#[derive(Clone, Copy)]
pub(crate) struct Q35GdnAt {
  pub start_row: usize,
  pub lane: usize,
  pub reset: bool,
}

/// Parameters for [`Pass::q35_attn_prep`], [`Pass::q35_attn_prep_at`], and
/// [`Pass::q35_attn_prep_b`].
#[derive(Clone, Copy)]
pub(crate) struct Q35AttnPrepArgs {
  /// Row count (or batch lane count for [`Pass::q35_attn_prep_b`]).
  pub rows: usize,
  /// `[heads, kv_heads, head_dim, rope_dim, cols, stride]`.
  pub dims: [usize; 6],
  pub eps: f32,
}

/// Position and batch slice for [`Pass::q35_attn_prep_at`].
#[derive(Clone, Copy)]
pub(crate) struct Q35AttnPrepAt {
  pub pos: usize,
  pub start_row: usize,
  pub lane: usize,
}

/// Parameters for [`Pass::q35_attend_gated`], [`Pass::q35_attend_gated_at`], and
/// [`Pass::q35_attend_gated_b`].
#[derive(Clone, Copy)]
pub(crate) struct Q35AttendArgs {
  /// `[n, cols, stride]` (or `[max_n, cols, stride]` for [`Pass::q35_attend_gated_b`]).
  pub cache: [usize; 3],
  /// `[heads, head_dim, group]`.
  pub heads: [usize; 3],
  /// Row count (or batch lane count for [`Pass::q35_attend_gated_b`]).
  pub rows: usize,
}

/// Packed row range start and KV cache lane for [`Pass::q35_attend_gated_at`].
#[derive(Clone, Copy)]
pub(crate) struct Q35LaneSlice {
  pub start_row: usize,
  pub lane: usize,
}

/// Active-lane bitmasks for batched Qwen3.5 recurrent kernels.
#[derive(Clone, Copy)]
pub(crate) struct Q35LaneMask {
  pub active_mask: u32,
  pub lane_map: u32,
}

/// Per-lane position buffer and active-lane bitmasks for batched Qwen3.5 attention kernels.
#[derive(Clone, Copy)]
pub(crate) struct Q35BatchLanes<'a> {
  pub pos_buf: &'a Buffer,
  pub active_mask: u32,
  pub lane_map: u32,
}

/// Parameters for [`Pass::q35_argmax_b`].
#[derive(Clone, Copy)]
pub(crate) struct Q35ArgmaxArgs {
  pub batch: usize,
  pub n: usize,
  pub stride: usize,
  pub out_off: usize,
  pub active_mask: u32,
}

impl Pass<'_> {
  /// Causal depthwise conv1d + SiLU over the first `args.conv_dim` channels of `input`
  /// (`[rows][in_stride]`), updating `state` (`[conv_dim][conv_k - 1]`) and writing `out`
  /// (`[rows][conv_dim]`).
  pub(crate) fn q35_conv_silu(
    &mut self,
    input: &Buffer,
    weight: &Buffer,
    state: &Buffer,
    out: &Buffer,
    args: Q35ConvArgs,
  ) {
    self.q35_conv_silu_at(
      input,
      weight,
      state,
      out,
      args,
      Q35ConvAt { start_row: 0, state_off: 0, reset: false },
    );
  }

  /// Like [`q35_conv_silu`](Self::q35_conv_silu) starting at packed row `at.start_row` and flat
  /// `state[at.state_off..]`, optionally resetting the initial state to zeros in registers.
  pub(crate) fn q35_conv_silu_at(
    &mut self,
    input: &Buffer,
    weight: &Buffer,
    state: &Buffer,
    out: &Buffer,
    args: Q35ConvArgs,
    at: Q35ConvAt,
  ) {
    let q = qwen35(self.gpu);
    self.run_portable(
      kernels::Q35ConvSiluKernel,
      &q.conv_abi,
      &q.conv_silu,
      &kernels::Q35ConvBind { cs_in: input, cs_w: weight, cs_state: state, cs_out: out },
      &kernels::Q35ConvParams {
        rows: args.rows as u32,
        conv_dim: args.conv_dim as u32,
        conv_k: args.conv_k as u32,
        in_stride: args.in_stride as u32,
        start_row: at.start_row as u32,
        state_off: at.state_off as u32,
        reset: at.reset as u32,
      },
    );
  }

  /// L2-normalizes Q and K heads in `qkv` and computes `g` and `beta` in place in `ba` at column
  /// offset `0`.
  #[cfg(test)]
  pub(crate) fn q35_gdn_prep(
    &mut self,
    qkv: &Buffer,
    ba: &Buffer,
    dt_a: &Buffer,
    rows: usize,
    [conv_dim, num_k_heads, head_k_dim, num_v_heads, ba_stride]: [usize; 5],
    eps: f32,
  ) {
    self.q35_gdn_prep_at(
      qkv,
      ba,
      dt_a,
      rows,
      [conv_dim, num_k_heads, head_k_dim, num_v_heads, ba_stride, 0],
      eps,
    );
  }

  /// Like [`q35_gdn_prep`](Self::q35_gdn_prep) reading/writing `alpha` and `beta` at column
  /// offset `ba_off` inside `ba` (for example stacked at the tail of `qkvz`).
  pub(crate) fn q35_gdn_prep_at(
    &mut self,
    qkv: &Buffer,
    ba: &Buffer,
    dt_a: &Buffer,
    rows: usize,
    [conv_dim, num_k_heads, head_k_dim, num_v_heads, ba_stride, ba_off]: [usize; 6],
    eps: f32,
  ) {
    let q = qwen35(self.gpu);
    self.run_sg_or_portable(
      &q.gdn_prep_abi,
      q.sg.then_some(&q.gdn_prep_sg),
      &q.gdn_prep,
      &kernels::Q35GdnPrepBind { gp_qkv: qkv, gp_ba: ba, gp_dt_a: dt_a },
      &kernels::Q35GdnPrepParams {
        conv_dim: conv_dim as u32,
        num_k_heads: num_k_heads as u32,
        head_k_dim: head_k_dim as u32,
        num_v_heads: num_v_heads as u32,
        ba_stride: ba_stride as u32,
        eps,
        ba_off: ba_off as u32,
      },
      [2 * num_k_heads + 1, rows, 1],
    );
  }

  /// Gated DeltaNet recurrence over `rows` tokens, updating `state` (`[H_v][S_v][S_k]`) and
  /// writing `out` (`[rows][H_v * S_v]`).
  #[cfg(test)]
  pub(crate) fn q35_gdn_recur(
    &mut self,
    qkv: &Buffer,
    ba: &Buffer,
    state: &Buffer,
    out: &Buffer,
    rows: usize,
    [conv_dim, num_k_heads, head_dim, num_v_heads, ba_stride]: [usize; 5],
  ) {
    self.q35_gdn_recur_at(
      qkv,
      ba,
      state,
      out,
      Q35GdnArgs { rows, dims: [conv_dim, num_k_heads, head_dim, num_v_heads, ba_stride, 0] },
      Q35GdnAt { start_row: 0, lane: 0, reset: false },
    );
  }

  /// Like [`q35_gdn_recur`](Self::q35_gdn_recur) over packed rows
  /// `at.start_row..at.start_row + args.rows` into flat batch `state` slot `at.lane`, reading
  /// `g`/`beta` at `ba_off` and optionally resetting initial state to zeros.
  pub(crate) fn q35_gdn_recur_at(
    &mut self,
    qkv: &Buffer,
    ba: &Buffer,
    state: &Buffer,
    out: &Buffer,
    args: Q35GdnArgs,
    at: Q35GdnAt,
  ) {
    let [conv_dim, num_k_heads, head_dim, num_v_heads, ba_stride, ba_off] = args.dims;
    let rows_reset = kernels::Q35RowsReset::new(args.rows, usize::from(at.reset))
      .expect("q35_gdn_recur rows_reset overflow");
    let head_lane =
      kernels::Q35HeadLane::new(num_v_heads, at.lane).expect("q35_gdn_recur head_lane overflow");
    let ba_layout =
      kernels::Q35BaLayout::new(ba_stride, ba_off).expect("q35_gdn_recur ba_layout overflow");
    let q = qwen35(self.gpu);
    self.run_sg_or_portable(
      &q.gdn_recur_abi,
      q.sg.then_some(&q.gdn_recur_sg),
      &q.gdn_recur,
      &kernels::Q35GdnRecurBind { gr_qkv: qkv, gr_ba: ba, gr_state: state, gr_out: out },
      &kernels::Q35GdnRecurParams {
        rows_reset,
        conv_dim: conv_dim as u32,
        num_k_heads: num_k_heads as u32,
        hd: head_dim as u32,
        head_lane,
        ba: ba_layout,
        scale: 1.0 / (head_dim as f32).sqrt(),
        start_row: at.start_row as u32,
      },
      [head_dim, num_v_heads, 1],
    );
  }

  /// Per-head gated RMSNorm in place on `x` (`[rows][num_v_heads * head_v_dim]`) using `z` from
  /// `qkvz` at offset `conv_dim` and `weight` (`[head_v_dim]`).
  pub(crate) fn q35_norm_gated(
    &mut self,
    x: &Buffer,
    qkvz: &Buffer,
    weight: &Buffer,
    rows: usize,
    [num_v_heads, head_v_dim, qkvz_stride, conv_dim]: [usize; 4],
    eps: f32,
  ) {
    let q = qwen35(self.gpu);
    self.run_sg_or_portable(
      &q.norm_gated_abi,
      q.sg.then_some(&q.norm_gated_sg),
      &q.norm_gated,
      &kernels::Q35NormGatedBind { ng_x: x, ng_z: qkvz, ng_w: weight },
      &kernels::Q35NormGatedParams {
        num_v_heads: num_v_heads as u32,
        hd: head_v_dim as u32,
        qkvz_stride: qkvz_stride as u32,
        conv_dim: conv_dim as u32,
        eps,
      },
      [num_v_heads, rows, 1],
    );
  }

  /// Full-attention Q/K RMSNorm + partial NeoX RoPE + F16 KV cache pack over `args.rows` rows.
  pub(crate) fn q35_attn_prep(
    &mut self,
    qkv: &Buffer,
    head_norms: &Buffer,
    rope: &Buffer,
    cache: &Buffer,
    pos: usize,
    args: Q35AttnPrepArgs,
  ) {
    self.q35_attn_prep_at(
      qkv,
      head_norms,
      rope,
      cache,
      Q35AttnPrepAt { pos, start_row: 0, lane: 0 },
      args,
    );
  }

  /// Like [`q35_attn_prep`](Self::q35_attn_prep) over packed rows
  /// `at.start_row..at.start_row + args.rows` writing into flat batch KV `cache` slot `at.lane`.
  pub(crate) fn q35_attn_prep_at(
    &mut self,
    qkv: &Buffer,
    head_norms: &Buffer,
    rope: &Buffer,
    cache: &Buffer,
    at: Q35AttnPrepAt,
    args: Q35AttnPrepArgs,
  ) {
    let [heads, kv_heads, hd, rope_dim, cols, stride] = args.dims;
    let counts =
      kernels::Q35HeadCounts::new(heads, kv_heads).expect("q35_attn_prep head counts overflow");
    let dims = kernels::Q35HeadRope::new(hd, rope_dim).expect("q35_attn_prep head/rope overflow");
    let q = qwen35(self.gpu);
    self.run_sg_or_portable(
      &q.attn_prep_abi,
      q.sg.then_some(&q.attn_prep_sg),
      &q.attn_prep,
      &kernels::Q35AttnPrepBind { ap_qkv: qkv, ap_w: head_norms, ap_rope: rope, ap_kv: cache },
      &kernels::Q35AttnPrepParams {
        counts,
        start_row: at.start_row as u32,
        dims,
        lane: at.lane as u32,
        eps: args.eps,
        cols: cols as u32,
        pos: at.pos as u32,
        stride: stride as u32,
      },
      [heads + 2 * kv_heads, args.rows, 1],
    );
  }

  /// Causal GQA attention for `hd <= 256` with fused `* sigmoid(gate)` into `o`.
  pub(crate) fn q35_attend_gated(
    &mut self,
    q: &Buffer,
    kv: &Buffer,
    (part, len): (&Buffer, usize),
    o: &Buffer,
    args: Q35AttendArgs,
  ) {
    self.q35_attend_gated_at(q, kv, (part, len), o, args, Q35LaneSlice { start_row: 0, lane: 0 });
  }

  /// Like [`q35_attend_gated`](Self::q35_attend_gated) over packed rows
  /// `at.start_row..at.start_row + args.rows` reading flat batch KV `kv` slot `at.lane`.
  pub(crate) fn q35_attend_gated_at(
    &mut self,
    q_buf: &Buffer,
    kv: &Buffer,
    (part, len): (&Buffer, usize),
    o: &Buffer,
    args: Q35AttendArgs,
    at: Q35LaneSlice,
  ) {
    let [n, cols, stride] = args.cache;
    let [heads, hd, group] = args.heads;
    let rows = args.rows;
    let scale = 1.0 / (hd as f32).sqrt();
    let per = (len / attend_len(n, heads, hd)).max(1);
    let q = qwen35(self.gpu);
    for first in (0..rows).step_by(per) {
      let r = per.min(rows - first);
      let keys = n + first + r - rows;
      let params = kernels::Q35AttendParams {
        keys: keys as u32,
        hd: hd as u32,
        scale,
        cols: cols as u32,
        group: group as u32,
        start_row: (at.start_row + first) as u32,
        stride: stride as u32,
        lane: at.lane as u32,
      };
      self.run_sg_or_portable(
        &q.attend_abi,
        q.sg.then_some(&q.attend_gated_sg),
        &q.attend_gated,
        &kernels::Q35AttendBind { at_q: q_buf, at_kv: kv, at_part: part, at_o: o },
        &params,
        [keys.div_ceil(ATTEND_KEYS), heads, r],
      );
      if keys > ATTEND_KEYS {
        self.run_sg_or_portable(
          &q.combine_abi,
          q.sg.then_some(&q.combine_gated_sg),
          &q.combine_gated,
          &kernels::Q35CombineBind { cb_part: part, cb_q: q_buf, cb_o: o },
          &params,
          [heads, r, 1],
        );
      }
    }
  }

  /// Copies `count` 32-bit elements from `src[src_off..]` to `dst[dst_off..]`.
  pub(crate) fn q35_copy_u32(
    &mut self,
    src: &Buffer,
    src_off: usize,
    dst: &Buffer,
    dst_off: usize,
    count: usize,
  ) {
    if count == 0 {
      return;
    }
    let q = qwen35(self.gpu);
    self.run_portable(
      kernels::Q35CopyU32Kernel,
      &q.copy_u32_abi,
      &q.copy_u32,
      &kernels::Q35CopyU32Bind { cp_src: src, cp_dst: dst },
      &kernels::Q35CopyU32Params {
        count: count as u32,
        src_off: src_off as u32,
        dst_off: dst_off as u32,
      },
    );
  }

  /// Batched single-row causal depthwise conv1d + SiLU over `args.rows` lanes, mapping compact
  /// row `lane` to the `lane`-th set bit of `mask.lane_map`.
  pub(crate) fn q35_conv_silu_b(
    &mut self,
    input: &Buffer,
    weight: &Buffer,
    state: &Buffer,
    out: &Buffer,
    args: Q35ConvArgs,
    mask: Q35LaneMask,
  ) {
    let q = qwen35(self.gpu);
    self.run_portable_grid(
      kernels::Q35ConvSiluBKernel,
      &q.conv_b_abi,
      &q.conv_silu_b,
      &kernels::Q35ConvBBind { cs_in: input, cs_w: weight, cs_state: state, cs_out: out },
      &kernels::Q35ConvBParams {
        conv_dim: args.conv_dim as u32,
        conv_k: args.conv_k as u32,
        in_stride: args.in_stride as u32,
        active_mask: mask.active_mask,
        lane_map: mask.lane_map,
      },
      [args.conv_dim.div_ceil(256), args.rows, 1],
    );
  }

  /// Batched single-row Gated DeltaNet recurrence over `args.rows` lanes, reading `g`/`beta` at
  /// `ba_off`, mapping compact row `lane` to the `lane`-th set bit of `mask.lane_map`.
  pub(crate) fn q35_gdn_recur_b(
    &mut self,
    qkv: &Buffer,
    ba: &Buffer,
    state: &Buffer,
    out: &Buffer,
    args: Q35GdnArgs,
    mask: Q35LaneMask,
  ) {
    let [conv_dim, num_k_heads, head_dim, num_v_heads, ba_stride, ba_off] = args.dims;
    let ba_layout =
      kernels::Q35BaLayout::new(ba_stride, ba_off).expect("q35_gdn_recur_b ba_layout overflow");
    let q = qwen35(self.gpu);
    self.run_sg_or_portable(
      &q.gdn_recur_b_abi,
      q.sg.then_some(&q.gdn_recur_b_sg),
      &q.gdn_recur_b,
      &kernels::Q35GdnRecurBBind { gr_qkv: qkv, gr_ba: ba, gr_state: state, gr_out: out },
      &kernels::Q35GdnRecurBParams {
        conv_dim: conv_dim as u32,
        num_k_heads: num_k_heads as u32,
        hd: head_dim as u32,
        num_v_heads: num_v_heads as u32,
        ba: ba_layout,
        scale: 1.0 / (head_dim as f32).sqrt(),
        active_mask: mask.active_mask,
        lane_map: mask.lane_map,
      },
      [head_dim, num_v_heads, args.rows],
    );
  }

  /// Batched single-row full-attention Q/K RMSNorm + partial NeoX RoPE + F16 KV pack, mapping
  /// compact row `lane` to the `lane`-th set bit of `lanes.lane_map`.
  pub(crate) fn q35_attn_prep_b(
    &mut self,
    qkv: &Buffer,
    head_norms: &Buffer,
    rope: &Buffer,
    cache: &Buffer,
    lanes: Q35BatchLanes<'_>,
    args: Q35AttnPrepArgs,
  ) {
    let [heads, kv_heads, hd, rope_dim, cols, stride] = args.dims;
    let counts =
      kernels::Q35HeadCounts::new(heads, kv_heads).expect("q35_attn_prep_b head counts overflow");
    let dims = kernels::Q35HeadRope::new(hd, rope_dim).expect("q35_attn_prep_b head/rope overflow");
    let q = qwen35(self.gpu);
    self.run_sg_or_portable(
      &q.attn_prep_b_abi,
      q.sg.then_some(&q.attn_prep_b_sg),
      &q.attn_prep_b,
      &kernels::Q35AttnPrepBBind {
        ap_qkv: qkv,
        ap_w: head_norms,
        ap_rope: rope,
        ap_kv: cache,
        ab_pos: lanes.pos_buf,
      },
      &kernels::Q35AttnPrepBParams {
        counts,
        lane_map: lanes.lane_map,
        dims,
        eps: args.eps,
        cols: cols as u32,
        stride: stride as u32,
        active_mask: lanes.active_mask,
      },
      [heads + 2 * kv_heads, args.rows, 1],
    );
  }

  /// Batched causal GQA attention for `hd <= 256` with fused `* sigmoid(gate)` into `o`, mapping
  /// compact row `lane` to the `lane`-th set bit of `lanes.lane_map`.
  pub(crate) fn q35_attend_gated_b(
    &mut self,
    q_buf: &Buffer,
    kv: &Buffer,
    part: &Buffer,
    o: &Buffer,
    lanes: Q35BatchLanes<'_>,
    args: Q35AttendArgs,
  ) {
    let [max_n, cols, stride] = args.cache;
    let [heads, hd, group] = args.heads;
    let params = kernels::Q35AttendBParams {
      max_n: max_n as u32,
      hd: hd as u32,
      scale: 1.0 / (hd as f32).sqrt(),
      cols: cols as u32,
      group: group as u32,
      stride: stride as u32,
      active_mask: lanes.active_mask,
      lane_map: lanes.lane_map,
    };
    let q = qwen35(self.gpu);
    self.run_sg_or_portable(
      &q.attend_b_abi,
      q.sg.then_some(&q.attend_gated_b_sg),
      &q.attend_gated_b,
      &kernels::Q35AttendBBind {
        at_q: q_buf,
        at_kv: kv,
        at_part: part,
        at_o: o,
        ab_pos: lanes.pos_buf,
      },
      &params,
      [max_n.div_ceil(ATTEND_KEYS), heads, args.rows],
    );
    if max_n > ATTEND_KEYS {
      assert!(max_n <= ATTEND_KEYS * 256, "q35 combine_gated_b supports at most 256 parts");
      self.run_sg_or_portable(
        &q.combine_b_abi,
        q.sg.then_some(&q.combine_gated_b_sg),
        &q.combine_gated_b,
        &kernels::Q35CombineBBind { cb_part: part, cb_q: q_buf, cb_o: o },
        &params,
        [heads, args.rows, 1],
      );
    }
  }

  /// Per-lane argmax over `x[lane * args.stride .. lane * args.stride + args.n]` into
  /// `out[args.out_off + lane]`.
  pub(crate) fn q35_argmax_b(
    &mut self,
    x: &Buffer,
    scratch: &Buffer,
    out: &Buffer,
    args: Q35ArgmaxArgs,
  ) {
    let parts = Q35_ARGMAX_PARTS;
    let q = qwen35(self.gpu);
    self.run_portable_grid(
      kernels::Q35ArgmaxBPartKernel,
      &q.argmax_b_part_abi,
      &q.argmax_b_part,
      &kernels::Q35ArgmaxBPartBind { ambp_x: x, ambp_out: scratch },
      &kernels::Q35ArgmaxBPartParams {
        n: args.n as u32,
        stride: args.stride as u32,
        active_mask: args.active_mask,
        parts: parts as u32,
      },
      [parts, args.batch, 1],
    );
    self.run_portable_grid(
      kernels::Q35ArgmaxBMergeKernel,
      &q.argmax_b_merge_abi,
      &q.argmax_b_merge,
      &kernels::Q35ArgmaxBMergeBind { ambm_in: scratch, ambm_out: out },
      &kernels::Q35ArgmaxBMergeParams {
        out_off: args.out_off as u32,
        active_mask: args.active_mask,
        parts: parts as u32,
      },
      [args.batch, 1, 1],
    );
  }

  /// Increments `pos_buf[lane]` by 1 for every active lane (`active_mask` bit `lane`).
  pub(crate) fn q35_inc_pos(&mut self, pos_buf: &Buffer, batch: usize, active_mask: u32) {
    let q = qwen35(self.gpu);
    self.run_portable(
      kernels::Q35IncPosKernel,
      &q.inc_pos_abi,
      &q.inc_pos,
      &kernels::Q35IncPosBind { ip_pos: pos_buf },
      &kernels::Q35IncPosParams { batch: batch as u32, active_mask },
    );
  }
}
