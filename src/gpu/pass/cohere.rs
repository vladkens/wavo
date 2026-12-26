// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::super::{Buffer, Gpu, kernels, shader};
use super::{HeadNormMode, Pass};

fn cohere(gpu: &Gpu) -> &kernels::Cohere {
  gpu.kernels.cohere.get_or_init(|| {
    kernels::Cohere::new(&gpu.device, gpu.reduction(0) == shader::Reduction::Subgroup)
  })
}

struct HeadNormArgs<'a> {
  dims: [usize; 4],
  split: usize,
  mode: HeadNormMode,
  rope: Option<(&'a Buffer, usize)>,
}

/// Shared shape and normalization options for [`Pass::qk_norm_order`] and [`Pass::qk_norm_lane`].
#[derive(Clone, Copy)]
pub(crate) struct QkNormArgs {
  /// `[stride, heads, kv_heads, head_dim]`.
  pub dims: [usize; 4],
  pub eps: f32,
  pub rope_first: bool,
}

/// Shape and normalization options for [`Pass::qkv_norm_pack_order`].
#[derive(Clone, Copy)]
pub(crate) struct QkvNormPackArgs {
  /// `[heads, kv_heads, head_dim]`.
  pub dims: [usize; 3],
  pub eps: f32,
  /// `[cols, pos]` in the KV cache.
  pub pos_cols: [usize; 2],
}

impl Pass<'_> {
  /// The RMS norm of each attention head in place, `x · w / √(mean(x²) + eps)` over its `hd`
  /// values with `w` from `w[offset..]`: `heads` heads from float `first` of each of `rows` rows
  /// `stride` floats apart. With `rope` (a table and the first row's position) the pairs (i, i +
  /// hd/2) then rotate as GPT-NeoX does, the table holding per position hd/2 cosines, then as
  /// many sines.
  pub fn head_norm(
    &mut self,
    x: &Buffer,
    (w, offset): (&Buffer, usize),
    rows: usize,
    [stride, first, heads, hd]: [usize; 4],
    eps: f32,
    rope: Option<(&Buffer, usize)>,
  ) {
    self.head_norms_mode(
      x,
      (w, offset),
      rows,
      HeadNormArgs {
        dims: [stride, first, heads, hd],
        split: usize::MAX,
        mode: HeadNormMode::from_rope_order(eps, false, rope.is_some()),
        rope,
      },
    );
  }

  /// `head_norm` of q's `heads` heads from float 0 of each row with `w[..hd]`, and of k's
  /// `kv_heads` right after them with `w[hd..]`, in one dispatch.
  pub fn qk_norm(
    &mut self,
    x: &Buffer,
    w: &Buffer,
    rows: usize,
    dims: [usize; 4],
    eps: f32,
    rope: Option<(&Buffer, usize)>,
  ) {
    self.qk_norm_order(x, w, rows, rope, QkNormArgs { dims, eps, rope_first: false });
  }

  /// Like [`qk_norm`](Self::qk_norm), applying RoPE before the learned norm weights when
  /// `args.rope_first` is true.
  pub fn qk_norm_order(
    &mut self,
    x: &Buffer,
    w: &Buffer,
    rows: usize,
    rope: Option<(&Buffer, usize)>,
    args: QkNormArgs,
  ) {
    let [stride, heads, kv_heads, hd] = args.dims;
    self.head_norms_mode(
      x,
      (w, 0),
      rows,
      HeadNormArgs {
        dims: [stride, 0, heads + kv_heads, hd],
        split: heads,
        mode: HeadNormMode::from_rope_order(args.eps, args.rope_first, rope.is_some()),
        rope,
      },
    );
  }

  /// Rotary embedding in place over `heads` heads of `hd` from float `first` of each of `rows`
  /// rows `stride` floats apart, at the positions `pos..`, for a model whose heads have no learned
  /// norm. The pairs (i, i + hd / 2) rotate by the table's per-position hd / 2 cosines, then as
  /// many sines.
  pub fn rope_heads(
    &mut self,
    x: &Buffer,
    rows: usize,
    dims: [usize; 4],
    (table, pos): (&Buffer, usize),
  ) {
    self.head_norms_mode(
      x,
      (table, 0),
      rows,
      HeadNormArgs {
        dims,
        split: usize::MAX,
        mode: HeadNormMode::RopeOnly,
        rope: Some((table, pos)),
      },
    );
  }

  /// [`qk_norm_order`](Self::qk_norm_order) of one row `row` of a batch's `x`, whose rows are
  /// `args.dims[0]` floats apart, at the position `rope.1`.
  #[cfg(test)]
  pub fn qk_norm_lane(
    &mut self,
    x: &Buffer,
    w: &Buffer,
    row: usize,
    rope: (&Buffer, usize),
    args: QkNormArgs,
  ) {
    let [stride, heads, kv_heads, hd] = args.dims;
    self.head_norms_mode(
      x,
      (w, 0),
      1,
      HeadNormArgs {
        dims: [stride, row * stride, heads + kv_heads, hd],
        split: heads,
        mode: HeadNormMode::from_rope_order(args.eps, args.rope_first, true),
        rope: Some(rope),
      },
    );
  }

  fn head_norms_mode(
    &mut self,
    x: &Buffer,
    (w, offset): (&Buffer, usize),
    rows: usize,
    args: HeadNormArgs<'_>,
  ) {
    let [stride, first, heads, hd] = args.dims;
    let (table, pos) = args.rope.unwrap_or((w, 0));
    let c = cohere(self.gpu);
    self.run_sg_or_portable(
      &c.head_norm_abi,
      c.sg.then_some(&c.head_norm_sg),
      &c.head_norm,
      &kernels::CohereHeadNormBind { hn_x: x, hn_w: w, hn_t: table },
      &kernels::CohereHeadNormParams {
        stride: stride as u32,
        first: first as u32,
        hd: hd as u32,
        eps: f32::from_bits(args.mode.eps_bits()),
        w_off: offset as u32,
        pos: pos as u32,
        mode: args.mode.cohere_opcode(),
        split: args.split.min(u32::MAX as usize) as u32,
      },
      [heads, rows, 1],
    );
  }

  /// Norm and RoPE-pack q, k, and v into the F16 KV cache, applying RoPE before learned norm
  /// weights when `rope_first` is true.
  pub fn qkv_norm_pack_order(
    &mut self,
    qkv: &Buffer,
    w: &Buffer,
    table: &Buffer,
    cache: &Buffer,
    args: QkvNormPackArgs,
    rope_first: bool,
  ) {
    let [heads, kv_heads, hd] = args.dims;
    let [cols, pos] = args.pos_cols;
    let c = cohere(self.gpu);
    self.run_sg_or_portable(
      &c.qkv_norm_pack_abi,
      c.sg.then_some(&c.qkv_norm_pack_sg),
      &c.qkv_norm_pack,
      &kernels::CohereQkvNormPackBind { hn_x: qkv, hn_w: w, hn_t: table, qp_kv: cache },
      &kernels::CohereQkvNormPackParams {
        heads: heads as u32,
        kv_heads: kv_heads as u32,
        hd: hd as u32,
        eps: args.eps,
        cols: cols as u32,
        pos: pos as u32,
        rope_first: rope_first as u32,
        skip_norm: 0,
      },
      [heads + 2 * kv_heads, 1, 1],
    );
  }

  /// [`qkv_norm_pack_order`](Self::qkv_norm_pack_order) for a model whose heads have no learned
  /// norm: rotates q in place and k into the cache, and packs k and v into the F16 cache, at
  /// `pos`.
  pub fn qkv_rope_pack_order(
    &mut self,
    qkv: &Buffer,
    table: &Buffer,
    cache: &Buffer,
    [heads, kv_heads, hd]: [usize; 3],
    [cols, pos]: [usize; 2],
  ) {
    let c = cohere(self.gpu);
    self.run_sg_or_portable(
      &c.qkv_norm_pack_abi,
      c.sg.then_some(&c.qkv_norm_pack_sg),
      &c.qkv_norm_pack,
      &kernels::CohereQkvNormPackBind { hn_x: qkv, hn_w: table, hn_t: table, qp_kv: cache },
      &kernels::CohereQkvNormPackParams {
        heads: heads as u32,
        kv_heads: kv_heads as u32,
        hd: hd as u32,
        eps: 0.0,
        cols: cols as u32,
        pos: pos as u32,
        rope_first: 0,
        skip_norm: 1,
      },
      [heads + 2 * kv_heads, 1, 1],
    );
  }

  /// SwiGLU over `rows` rows of `h` `[x | gate]` 2·`ch` wide: `y` `[rows][ch]` = SiLU(gate) · x.
  pub fn swiglu_rows(&mut self, h: &Buffer, y: &Buffer, rows: usize, ch: usize) {
    self.swiglu_rows_layout(h, y, rows, ch, false);
  }

  /// Like [`swiglu_rows`](Self::swiglu_rows), with `interleaved = true` for `[x0, gate0, ...]` rows.
  pub fn swiglu_rows_layout(
    &mut self,
    h: &Buffer,
    y: &Buffer,
    rows: usize,
    ch: usize,
    interleaved: bool,
  ) {
    let c = cohere(self.gpu);
    self.run_portable_grid(
      kernels::CohereSwigluRowsKernel,
      &c.swiglu_rows_abi,
      &c.swiglu_rows,
      &kernels::CohereSwigluRowsBind { sw_h: h, sw_y: y },
      &kernels::CohereSwigluRowsParams { ch: ch as u32, interleaved: interleaved as u32 },
      [ch.div_ceil(256), rows, 1],
    );
  }
}
