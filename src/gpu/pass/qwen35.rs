// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::super::{
  ATTEND_KEYS, Buffer, Gpu, Pipeline, Q35_ARGMAX_PARTS, attend_len, module, pipeline, shader,
};
use super::Pass;

/// `qwen35.wgsl`.
pub(in crate::gpu) struct Qwen35 {
  pub(super) conv_silu: Pipeline,
  pub(super) gdn_prep: Pipeline,
  pub(super) gdn_recur: Pipeline,
  pub(super) norm_gated: Pipeline,
  pub(super) attn_prep: Pipeline,
  pub(super) attend_gated: Pipeline,
  pub(super) combine_gated: Pipeline,
  pub(super) copy_u32: Pipeline,
  pub(super) conv_silu_b: Pipeline,
  pub(super) gdn_recur_b: Pipeline,
  pub(super) attn_prep_b: Pipeline,
  pub(super) attend_gated_b: Pipeline,
  pub(super) combine_gated_b: Pipeline,
  pub(super) argmax_b_part: Pipeline,
  pub(super) argmax_b_merge: Pipeline,
  pub(super) inc_pos: Pipeline,
}

impl Qwen35 {
  pub(super) fn compile(gpu: &Gpu) -> Self {
    let m = module(&gpu.device, &shader::qwen35_source(gpu.reduction(32)));
    let k = |entry: &str| pipeline(&gpu.device, &m, entry, &[]);
    Qwen35 {
      conv_silu: k("conv_silu"),
      gdn_prep: k("gdn_prep"),
      gdn_recur: k("gdn_recur"),
      norm_gated: k("norm_gated"),
      attn_prep: k("attn_prep"),
      attend_gated: k("attend_gated"),
      combine_gated: k("combine_gated"),
      copy_u32: k("copy_u32"),
      conv_silu_b: k("conv_silu_b"),
      gdn_recur_b: k("gdn_recur_b"),
      attn_prep_b: k("attn_prep_b"),
      attend_gated_b: k("attend_gated_b"),
      combine_gated_b: k("combine_gated_b"),
      argmax_b_part: k("argmax_b_part"),
      argmax_b_merge: k("argmax_b_merge"),
      inc_pos: k("inc_pos"),
    }
  }

  fn get(gpu: &Gpu) -> &Self {
    gpu.kernels.qwen35.get_or_init(|| Self::compile(gpu))
  }
}

impl<'a> Pass<'a> {
  /// Causal depthwise conv1d + SiLU over the first `conv_dim` channels of `input`
  /// (`[rows][in_stride]`), updating `state` (`[conv_dim][conv_k - 1]`) and writing `out`
  /// (`[rows][conv_dim]`).
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q35_conv_silu(
    &mut self,
    input: &Buffer,
    weight: &Buffer,
    state: &Buffer,
    out: &Buffer,
    rows: usize,
    conv_dim: usize,
    conv_k: usize,
    in_stride: usize,
  ) {
    self
      .q35_conv_silu_at(input, weight, state, out, rows, conv_dim, conv_k, in_stride, 0, 0, false);
  }

  /// Like [`q35_conv_silu`](Self::q35_conv_silu) starting at packed row `start_row` and flat
  /// `state[state_off..]`, optionally resetting the initial state to zeros in registers.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q35_conv_silu_at(
    &mut self,
    input: &Buffer,
    weight: &Buffer,
    state: &Buffer,
    out: &Buffer,
    rows: usize,
    conv_dim: usize,
    conv_k: usize,
    in_stride: usize,
    start_row: usize,
    state_off: usize,
    reset: bool,
  ) {
    let params = [
      rows as u32,
      conv_dim as u32,
      conv_k as u32,
      in_stride as u32,
      start_row as u32,
      state_off as u32,
      reset as u32,
      0,
    ];
    self.run(
      &Qwen35::get(self.gpu).conv_silu,
      &[input, weight, state, out],
      &params,
      [conv_dim.div_ceil(256), 1, 1],
    );
  }

  /// L2-normalizes Q and K heads in `qkv` and computes `g` and `beta` in place in `ba` at column
  /// offset `0`.
  #[cfg(test)]
  #[allow(clippy::too_many_arguments)]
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
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q35_gdn_prep_at(
    &mut self,
    qkv: &Buffer,
    ba: &Buffer,
    dt_a: &Buffer,
    rows: usize,
    [conv_dim, num_k_heads, head_k_dim, num_v_heads, ba_stride, ba_off]: [usize; 6],
    eps: f32,
  ) {
    let params = [
      conv_dim as u32,
      num_k_heads as u32,
      head_k_dim as u32,
      num_v_heads as u32,
      ba_stride as u32,
      eps.to_bits(),
      ba_off as u32,
      0,
    ];
    self.run(
      &Qwen35::get(self.gpu).gdn_prep,
      &[qkv, ba, dt_a],
      &params,
      [2 * num_k_heads + 1, rows, 1],
    );
  }

  /// Gated DeltaNet recurrence over `rows` tokens, updating `state` (`[H_v][S_v][S_k]`) and
  /// writing `out` (`[rows][H_v * S_v]`).
  #[cfg(test)]
  #[allow(clippy::too_many_arguments)]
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
      rows,
      [conv_dim, num_k_heads, head_dim, num_v_heads, ba_stride, 0],
      0,
      0,
      false,
    );
  }

  /// Like [`q35_gdn_recur`](Self::q35_gdn_recur) over packed rows `start_row..start_row + rows`
  /// into flat batch `state` slot `lane`, reading `g`/`beta` at `ba_off` and optionally resetting
  /// initial state to zeros.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q35_gdn_recur_at(
    &mut self,
    qkv: &Buffer,
    ba: &Buffer,
    state: &Buffer,
    out: &Buffer,
    rows: usize,
    [conv_dim, num_k_heads, head_dim, num_v_heads, ba_stride, ba_off]: [usize; 6],
    start_row: usize,
    lane: usize,
    reset: bool,
  ) {
    let scale = (1.0 / (head_dim as f32).sqrt()).to_bits();
    let params = [
      (rows as u32 & 0x7fffffff) | if reset { 1 << 31 } else { 0 },
      conv_dim as u32,
      num_k_heads as u32,
      head_dim as u32,
      (num_v_heads as u32) | ((lane as u32) << 16),
      (ba_stride as u32) | ((ba_off as u32) << 16),
      scale,
      start_row as u32,
    ];
    self.run(
      &Qwen35::get(self.gpu).gdn_recur,
      &[qkv, ba, state, out],
      &params,
      [head_dim, num_v_heads, 1],
    );
  }

  /// Per-head gated RMSNorm in place on `x` (`[rows][num_v_heads * head_v_dim]`) using `z` from
  /// `qkvz` at offset `conv_dim` and `weight` (`[head_v_dim]`).
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q35_norm_gated(
    &mut self,
    x: &Buffer,
    qkvz: &Buffer,
    weight: &Buffer,
    rows: usize,
    [num_v_heads, head_v_dim, qkvz_stride, conv_dim]: [usize; 4],
    eps: f32,
  ) {
    let params = [
      num_v_heads as u32,
      head_v_dim as u32,
      qkvz_stride as u32,
      conv_dim as u32,
      eps.to_bits(),
      0,
      0,
      0,
    ];
    self.run(
      &Qwen35::get(self.gpu).norm_gated,
      &[x, qkvz, weight],
      &params,
      [num_v_heads, rows, 1],
    );
  }

  /// Full-attention Q/K RMSNorm + partial NeoX RoPE + F16 KV cache pack over `rows` rows.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q35_attn_prep(
    &mut self,
    qkv: &Buffer,
    head_norms: &Buffer,
    rope: &Buffer,
    cache: &Buffer,
    rows: usize,
    [heads, kv_heads, hd, rope_dim, cols, pos, stride]: [usize; 7],
    eps: f32,
  ) {
    self.q35_attn_prep_at(
      qkv,
      head_norms,
      rope,
      cache,
      rows,
      [heads, kv_heads, hd, rope_dim, cols, pos, stride],
      eps,
      0,
      0,
    );
  }

  /// Like [`q35_attn_prep`](Self::q35_attn_prep) over packed rows `start_row..start_row + rows`
  /// writing into flat batch KV `cache` slot `lane`.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q35_attn_prep_at(
    &mut self,
    qkv: &Buffer,
    head_norms: &Buffer,
    rope: &Buffer,
    cache: &Buffer,
    rows: usize,
    [heads, kv_heads, hd, rope_dim, cols, pos, stride]: [usize; 7],
    eps: f32,
    start_row: usize,
    lane: usize,
  ) {
    let params = [
      (heads as u32) | ((kv_heads as u32) << 16),
      start_row as u32,
      (hd as u32) | ((rope_dim as u32) << 16),
      lane as u32,
      eps.to_bits(),
      cols as u32,
      pos as u32,
      stride as u32,
    ];
    self.run(
      &Qwen35::get(self.gpu).attn_prep,
      &[qkv, head_norms, rope, cache],
      &params,
      [heads + 2 * kv_heads, rows, 1],
    );
  }

  /// Causal GQA attention for `hd <= 256` with fused `* sigmoid(gate)` into `o`.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q35_attend_gated(
    &mut self,
    q: &Buffer,
    kv: &Buffer,
    (part, len): (&Buffer, usize),
    o: &Buffer,
    [n, cols]: [usize; 2],
    [rows, stride]: [usize; 2],
    [heads, hd, group]: [usize; 3],
  ) {
    self.q35_attend_gated_at(
      q,
      kv,
      (part, len),
      o,
      [n, cols],
      [rows, stride],
      [heads, hd, group],
      0,
      0,
    );
  }

  /// Like [`q35_attend_gated`](Self::q35_attend_gated) over packed rows `start_row..start_row + rows`
  /// reading flat batch KV `kv` slot `lane`.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q35_attend_gated_at(
    &mut self,
    q: &Buffer,
    kv: &Buffer,
    (part, len): (&Buffer, usize),
    o: &Buffer,
    [n, cols]: [usize; 2],
    [rows, stride]: [usize; 2],
    [heads, hd, group]: [usize; 3],
    start_row: usize,
    lane: usize,
  ) {
    let scale = (1.0 / (hd as f32).sqrt()).to_bits();
    let per = (len / attend_len(n, heads, hd)).max(1);
    for first in (0..rows).step_by(per) {
      let r = per.min(rows - first);
      let keys = n + first + r - rows;
      let params = [
        keys as u32,
        hd as u32,
        scale,
        cols as u32,
        group as u32,
        (start_row + first) as u32,
        stride as u32,
        lane as u32,
      ];
      let k = Qwen35::get(self.gpu);
      self.run(&k.attend_gated, &[q, kv, part, o], &params, [keys.div_ceil(ATTEND_KEYS), heads, r]);
      if keys > ATTEND_KEYS {
        self.run(&k.combine_gated, &[part, q, o], &params, [heads, r, 1]);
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
    let params = [count as u32, src_off as u32, dst_off as u32, 0, 0, 0, 0, 0];
    let groups = count.div_ceil(256);
    self.run(
      &Qwen35::get(self.gpu).copy_u32,
      &[src, dst],
      &params,
      [groups.min(65535), groups.div_ceil(65535), 1],
    );
  }

  /// Batched single-row causal depthwise conv1d + SiLU over `batch` lanes, with optional 4-bit
  /// packed `lane_map`.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q35_conv_silu_b(
    &mut self,
    input: &Buffer,
    weight: &Buffer,
    state: &Buffer,
    out: &Buffer,
    batch: usize,
    conv_dim: usize,
    conv_k: usize,
    in_stride: usize,
    active_mask: u32,
    lane_map: Option<u32>,
  ) {
    let a = (conv_dim as u32 & 0x7fffffff) | if lane_map.is_some() { 1 << 31 } else { 0 };
    let params = [a, conv_k as u32, in_stride as u32, active_mask, lane_map.unwrap_or(0), 0, 0, 0];
    self.run(
      &Qwen35::get(self.gpu).conv_silu_b,
      &[input, weight, state, out],
      &params,
      [conv_dim.div_ceil(256), batch, 1],
    );
  }

  /// Batched single-row Gated DeltaNet recurrence over `batch` lanes, reading `g`/`beta` at
  /// `ba_off` with optional 4-bit packed `lane_map`.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q35_gdn_recur_b(
    &mut self,
    qkv: &Buffer,
    ba: &Buffer,
    state: &Buffer,
    out: &Buffer,
    batch: usize,
    [conv_dim, num_k_heads, head_dim, num_v_heads, ba_stride, ba_off]: [usize; 6],
    active_mask: u32,
    lane_map: Option<u32>,
  ) {
    let scale = (1.0 / (head_dim as f32).sqrt()).to_bits();
    let a = (conv_dim as u32 & 0x7fffffff) | if lane_map.is_some() { 1 << 31 } else { 0 };
    let params = [
      a,
      num_k_heads as u32,
      head_dim as u32,
      num_v_heads as u32,
      (ba_stride as u32) | ((ba_off as u32) << 16),
      scale,
      active_mask,
      lane_map.unwrap_or(0),
    ];
    self.run(
      &Qwen35::get(self.gpu).gdn_recur_b,
      &[qkv, ba, state, out],
      &params,
      [head_dim, num_v_heads, batch],
    );
  }

  /// Batched single-row full-attention Q/K RMSNorm + partial NeoX RoPE + F16 KV pack, with
  /// optional 4-bit packed `lane_map`.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q35_attn_prep_b(
    &mut self,
    qkv: &Buffer,
    head_norms: &Buffer,
    rope: &Buffer,
    cache: &Buffer,
    pos_buf: &Buffer,
    batch: usize,
    [heads, kv_heads, hd, rope_dim, cols, stride]: [usize; 6],
    eps: f32,
    active_mask: u32,
    lane_map: Option<u32>,
  ) {
    let params = [
      (heads as u32) | ((kv_heads as u32) << 16),
      lane_map.unwrap_or(0),
      (hd as u32) | ((rope_dim as u32) << 16),
      lane_map.is_some() as u32,
      eps.to_bits(),
      cols as u32,
      stride as u32,
      active_mask,
    ];
    self.run(
      &Qwen35::get(self.gpu).attn_prep_b,
      &[qkv, head_norms, rope, cache, pos_buf],
      &params,
      [heads + 2 * kv_heads, batch, 1],
    );
  }

  /// Batched causal GQA attention for `hd <= 256` with fused `* sigmoid(gate)` into `o`, with
  /// optional 4-bit packed `lane_map`.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q35_attend_gated_b(
    &mut self,
    q: &Buffer,
    kv: &Buffer,
    part: &Buffer,
    o: &Buffer,
    pos_buf: &Buffer,
    batch: usize,
    [max_n, cols, stride]: [usize; 3],
    [heads, hd, group]: [usize; 3],
    active_mask: u32,
    lane_map: Option<u32>,
  ) {
    let scale = (1.0 / (hd as f32).sqrt()).to_bits();
    let a = (max_n as u32 & 0x7fffffff) | if lane_map.is_some() { 1 << 31 } else { 0 };
    let params = [
      a,
      hd as u32,
      scale,
      cols as u32,
      group as u32,
      stride as u32,
      active_mask,
      lane_map.unwrap_or(0),
    ];
    let k = Qwen35::get(self.gpu);
    self.run(
      &k.attend_gated_b,
      &[q, kv, part, o, pos_buf],
      &params,
      [max_n.div_ceil(ATTEND_KEYS), heads, batch],
    );
    if max_n > ATTEND_KEYS {
      assert!(max_n <= ATTEND_KEYS * 256, "q35 combine_gated_b supports at most 256 parts");
      self.run(&k.combine_gated_b, &[part, q, o], &params, [heads, batch, 1]);
    }
  }

  /// Per-lane argmax over `x[lane * stride .. lane * stride + n]` into `out[out_off + lane]`.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q35_argmax_b(
    &mut self,
    x: &Buffer,
    scratch: &Buffer,
    out: &Buffer,
    batch: usize,
    n: usize,
    stride: usize,
    out_off: usize,
    active_mask: u32,
  ) {
    let parts = Q35_ARGMAX_PARTS;
    let k = Qwen35::get(self.gpu);
    let p_part = [n as u32, stride as u32, active_mask, parts as u32, 0, 0, 0, 0];
    self.run(&k.argmax_b_part, &[x, scratch], &p_part, [parts, batch, 1]);
    let p_merge = [out_off as u32, active_mask, parts as u32, 0, 0, 0, 0, 0];
    self.run(&k.argmax_b_merge, &[scratch, out], &p_merge, [batch, 1, 1]);
  }

  /// Increments `pos_buf[lane]` by 1 for every active lane (`active_mask` bit `lane`).
  pub(crate) fn q35_inc_pos(&mut self, pos_buf: &Buffer, batch: usize, active_mask: u32) {
    let params = [batch as u32, active_mask, 0, 0, 0, 0, 0, 0];
    self.run(&Qwen35::get(self.gpu).inc_pos, &[pos_buf], &params, [1, 1, 1]);
  }
}
