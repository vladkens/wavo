// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::super::{Buffer, Gpu, Pipeline, module, pipeline, shader};
use super::{HeadNormMode, Pass};

/// `cohere.wgsl`.
pub(in crate::gpu) struct Cohere {
  pub(super) head_norm: Pipeline,
  pub(super) qkv_norm_pack: Pipeline,
  pub(super) swiglu_rows: Pipeline,
}

impl Cohere {
  pub(super) fn compile(gpu: &Gpu) -> Self {
    let m = module(&gpu.device, &shader::cohere_source(gpu.reduction(0)));
    let k = |entry: &str| pipeline(&gpu.device, &m, entry, &[]);
    Cohere {
      head_norm: k("head_norm"),
      qkv_norm_pack: k("qkv_norm_pack"),
      swiglu_rows: k("swiglu_rows"),
    }
  }

  fn get(gpu: &Gpu) -> &Self {
    gpu.kernels.cohere.get_or_init(|| Self::compile(gpu))
  }
}

impl<'a> Pass<'a> {
  /// The RMS norm of each attention head in place, `x · w / √(mean(x²) + eps)` over its `hd`
  /// values with `w` from `w[offset..]`: `heads` heads from float `first` of each of `rows` rows
  /// `stride` floats apart. With `rope` (a table and the first row's position) the pairs (i, i +
  /// hd/2) then rotate as GPT-NeoX does, the table holding per position hd/2 cosines, then as
  /// many sines.
  #[allow(clippy::too_many_arguments)]
  pub fn head_norm(
    &mut self,
    x: &Buffer,
    (w, offset): (&Buffer, usize),
    rows: usize,
    [stride, first, heads, hd]: [usize; 4],
    eps: f32,
    rope: Option<(&Buffer, usize)>,
  ) {
    self.head_norms(x, (w, offset), rows, [stride, first, heads, hd], usize::MAX, eps, rope);
  }

  /// `head_norm` of q's `heads` heads from float 0 of each row with `w[..hd]`, and of k's
  /// `kv_heads` right after them with `w[hd..]`, in one dispatch.
  #[allow(clippy::too_many_arguments)]
  pub fn qk_norm(
    &mut self,
    x: &Buffer,
    w: &Buffer,
    rows: usize,
    dims: [usize; 4],
    eps: f32,
    rope: Option<(&Buffer, usize)>,
  ) {
    self.qk_norm_order(x, w, rows, dims, eps, rope, false);
  }

  /// Like [`qk_norm`](Self::qk_norm), applying RoPE before the learned norm weights when
  /// `rope_first` is true.
  #[allow(clippy::too_many_arguments)]
  pub fn qk_norm_order(
    &mut self,
    x: &Buffer,
    w: &Buffer,
    rows: usize,
    [stride, heads, kv_heads, hd]: [usize; 4],
    eps: f32,
    rope: Option<(&Buffer, usize)>,
    rope_first: bool,
  ) {
    self.head_norms_mode(
      x,
      (w, 0),
      rows,
      [stride, 0, heads + kv_heads, hd],
      heads,
      HeadNormMode::from_rope_order(eps, rope_first, rope.is_some()),
      rope,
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
      dims,
      usize::MAX,
      HeadNormMode::RopeOnly,
      Some((table, pos)),
    );
  }

  /// [`qk_norm_order`](Self::qk_norm_order) of one row `row` of a batch's `x`, whose rows are
  /// `stride` floats apart, at the position `rope.1`.
  #[cfg(test)]
  #[allow(clippy::too_many_arguments)]
  pub fn qk_norm_lane(
    &mut self,
    x: &Buffer,
    w: &Buffer,
    row: usize,
    [stride, heads, kv_heads, hd]: [usize; 4],
    eps: f32,
    rope: (&Buffer, usize),
    rope_first: bool,
  ) {
    self.head_norms_mode(
      x,
      (w, 0),
      1,
      [stride, row * stride, heads + kv_heads, hd],
      heads,
      HeadNormMode::from_rope_order(eps, rope_first, true),
      Some(rope),
    );
  }

  /// `head_norm` with the norm at `offset + hd` from head `split` on.
  #[allow(clippy::too_many_arguments)]
  fn head_norms(
    &mut self,
    x: &Buffer,
    (w, offset): (&Buffer, usize),
    rows: usize,
    dims: [usize; 4],
    split: usize,
    eps: f32,
    rope: Option<(&Buffer, usize)>,
  ) {
    self.head_norms_mode(
      x,
      (w, offset),
      rows,
      dims,
      split,
      HeadNormMode::from_rope_order(eps, false, rope.is_some()),
      rope,
    );
  }

  #[allow(clippy::too_many_arguments)]
  fn head_norms_mode(
    &mut self,
    x: &Buffer,
    (w, offset): (&Buffer, usize),
    rows: usize,
    [stride, first, heads, hd]: [usize; 4],
    split: usize,
    mode: HeadNormMode,
    rope: Option<(&Buffer, usize)>,
  ) {
    let (table, pos) = rope.unwrap_or((w, 0));
    let params = [
      stride as u32,
      first as u32,
      hd as u32,
      mode.eps_bits(),
      offset as u32,
      pos as u32,
      mode.cohere_opcode(),
      split.min(u32::MAX as usize) as u32,
    ];
    self.run(&Cohere::get(self.gpu).head_norm, &[x, w, table], &params, [heads, rows, 1]);
  }

  /// Like [`qkv_norm_pack_order`](Self::qkv_norm_pack_order), with norm before RoPE.
  #[allow(dead_code, clippy::too_many_arguments)]
  pub fn qkv_norm_pack(
    &mut self,
    qkv: &Buffer,
    w: &Buffer,
    table: &Buffer,
    cache: &Buffer,
    dims: [usize; 3],
    eps: f32,
    pos_cols: [usize; 2],
  ) {
    self.qkv_norm_pack_order(qkv, w, table, cache, dims, eps, pos_cols, false);
  }

  /// Like [`qkv_norm_pack`](Self::qkv_norm_pack), applying RoPE before learned norm weights when
  /// `rope_first` is true.
  #[allow(clippy::too_many_arguments)]
  pub fn qkv_norm_pack_order(
    &mut self,
    qkv: &Buffer,
    w: &Buffer,
    table: &Buffer,
    cache: &Buffer,
    [heads, kv_heads, hd]: [usize; 3],
    eps: f32,
    [cols, pos]: [usize; 2],
    rope_first: bool,
  ) {
    let params = [heads, kv_heads, hd, eps.to_bits() as usize, cols, pos, usize::from(rope_first)]
      .map(|v| v as u32);
    self.run(
      &Cohere::get(self.gpu).qkv_norm_pack,
      &[qkv, w, table, cache],
      &params,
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
    let params = [heads, kv_heads, hd, 0, cols, pos, 0, 1].map(|v| v as u32);
    self.run(
      &Cohere::get(self.gpu).qkv_norm_pack,
      &[qkv, table, table, cache],
      &params,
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
    let k = &Cohere::get(self.gpu).swiglu_rows;
    self.run(k, &[h, y], &[ch as u32, interleaved as u32], [ch.div_ceil(256), rows, 1]);
  }
}
