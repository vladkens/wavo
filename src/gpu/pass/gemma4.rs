// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::super::{Buffer, Channels, G4_MAX_HEAD, Gpu, kernels, shader};
use super::Pass;

fn gemma4(gpu: &Gpu) -> &kernels::Gemma4 {
  gpu.kernels.gemma4.get_or_init(|| {
    kernels::Gemma4::new(&gpu.device, gpu.reduction(0) == shader::Reduction::Subgroup)
  })
}

/// Parameters for [`Pass::g4_rms_add_scale`].
#[derive(Clone, Copy)]
pub(crate) struct G4RmsAddArgs {
  pub rows: usize,
  pub cols: usize,
  pub eps: f32,
  pub scale: f32,
}

/// Parameters for [`Pass::g4_head_norm_rows`].
#[derive(Clone, Copy)]
pub(crate) struct G4HeadNormArgs {
  pub rows: usize,
  /// `[stride, first, heads, head_dim]`.
  pub dims: [usize; 4],
  pub eps: f32,
}

/// Shape and window parameters for [`Pass::g4_attend`], [`Pass::g4_attend_from`], and
/// [`Pass::g4_attend_pos`].
#[derive(Clone, Copy)]
pub(crate) struct G4AttendArgs {
  /// `[heads, kv_heads, head_dim]`.
  pub dims: [usize; 3],
  /// Cache width in positions (or lane cache stride for [`Pass::g4_attend_pos`]).
  pub cols: usize,
  /// Sliding window width in keys (`0` attends to all keys).
  pub window: usize,
  pub rows: usize,
}

impl Pass<'_> {
  /// `o[r][i] = gelu(a[r][i]) · b[r · stride + off + i]` for `rows` rows of `n` columns.
  pub(crate) fn g4_gelu_mul(
    &mut self,
    a: &Buffer,
    b: &Buffer,
    o: &Buffer,
    (rows, n): (usize, usize),
    (stride, off): (usize, usize),
  ) {
    let g = gemma4(self.gpu);
    self.run_portable_grid(
      kernels::G4GeluMulKernel,
      &g.gelu_mul_abi,
      &g.gelu_mul,
      &kernels::G4GeluMulBind { g4_a: a, g4_b: b, g4_o: o },
      &kernels::G4GeluMulParams { cols: n as u32, b_stride: stride as u32, b_off: off as u32 },
      [n.div_ceil(256), rows, 1],
    );
  }

  /// `o = (ctx + tok · tok_scale) · scale` over `n` floats.
  pub(crate) fn g4_ple(
    &mut self,
    ctx: &Buffer,
    tok: &Buffer,
    o: &Buffer,
    n: usize,
    (tok_scale, scale): (f32, f32),
  ) {
    let g = gemma4(self.gpu);
    self.run_portable(
      kernels::G4PleKernel,
      &g.ple_abi,
      &g.ple,
      &kernels::G4PleBind { g4_ctx: ctx, g4_tok: tok, g4_o: o },
      &kernels::G4PleParams { n: n as u32, tok_scale, scale },
    );
  }

  /// `dst = (x + args.scale · rms_norm(out, n))` over `args.rows` rows of `args.cols` floats, the
  /// residual add after a post-norm with an optional output scale.
  pub(crate) fn g4_rms_add_scale(
    &mut self,
    out: &Buffer,
    n: &Channels,
    x: &Buffer,
    dst: &Buffer,
    args: G4RmsAddArgs,
  ) {
    let g = gemma4(self.gpu);
    self.run_sg_or_portable(
      &g.rms_add_scale_abi,
      g.sg.then_some(&g.rms_add_scale_sg),
      &g.rms_add_scale,
      &kernels::G4RmsAddScaleBind { g4_out: out, g4_w: &n.w, g4_x: x, g4_dst: dst },
      &kernels::G4RmsAddScaleParams { cols: args.cols as u32, scale: args.scale, eps: args.eps },
      [args.rows, 1, 1],
    );
  }

  /// Packs `rows` f32 rows of `src` (`len` floats each) as F16 pairs into `dst` from row `at`:
  /// the packed K/V cache, two halves per word.
  pub(crate) fn g4_pack(&mut self, src: &Buffer, dst: &Buffer, len: usize, rows: usize, at: usize) {
    let pairs = len / 2;
    let g = gemma4(self.gpu);
    self.run_portable_grid(
      kernels::G4PackKernel,
      &g.pack_abi,
      &g.pack,
      &kernels::G4PackBind { g4_src: src, g4_dst: dst },
      &kernels::G4PackParams { pairs: pairs as u32, src_stride: len as u32, dst_row: at as u32 },
      [pairs.div_ceil(256), rows, 1],
    );
  }

  /// Like [`g4_pack`](Self::g4_pack), one row per lane at its own position `pos[row]`, each lane's
  /// cache `stride` rows apart: `dst[(row · stride + pos[row]) · pairs + i]`.
  pub(crate) fn g4_pack_rows(
    &mut self,
    src: &Buffer,
    dst: &Buffer,
    pos: &Buffer,
    len: usize,
    rows: usize,
    stride: usize,
  ) {
    let pairs = len / 2;
    let g = gemma4(self.gpu);
    self.run_portable_grid(
      kernels::G4PackRowsKernel,
      &g.pack_rows_abi,
      &g.pack_rows,
      &kernels::G4PackRowsBind { g4_src: src, g4_dst: dst, g4_pos: pos },
      &kernels::G4PackParams {
        pairs: pairs as u32,
        src_stride: len as u32,
        dst_row: stride as u32,
      },
      [pairs.div_ceil(256), rows, 1],
    );
  }

  /// The RMS norm of each head of `args.rows` rows followed by NeoX RoPE, at each row's own
  /// position `pos[row]`: `x[row][head][..hd]`, `heads` heads from float `first`, `hd` wide, norm
  /// weights `w[offset..]`.
  pub(crate) fn g4_head_norm_rows(
    &mut self,
    x: &Buffer,
    w: &Buffer,
    table: &Buffer,
    pos: &Buffer,
    args: G4HeadNormArgs,
  ) {
    let [stride, first, heads, hd] = args.dims;
    let g = gemma4(self.gpu);
    self.run_sg_or_portable(
      &g.head_norm_rows_abi,
      g.sg.then_some(&g.head_norm_rows_sg),
      &g.head_norm_rows,
      &kernels::G4HeadNormRowsBind { g4_x: x, g4_w: w, g4_table: table, g4_pos: pos },
      &kernels::G4HeadNormRowsParams {
        stride: stride as u32,
        first: first as u32,
        hd: hd as u32,
        eps: args.eps,
        w_off: 0,
      },
      [heads, args.rows, 1],
    );
  }

  /// Causal attention of `args.rows` query rows over the F16-packed caches `k` and `v` of
  /// `args.cols` positions, `args.window` keys at most (0: all), one workgroup per (head, row);
  /// row `r` sits at position `pos + r`.
  #[cfg(test)]
  pub(crate) fn g4_attend(
    &mut self,
    q: &Buffer,
    k: &Buffer,
    v: &Buffer,
    o: &Buffer,
    pos: usize,
    args: G4AttendArgs,
  ) {
    self.g4_attend_from(q, k, v, o, [pos, 0], args);
  }

  /// [`g4_attend`](Self::g4_attend) reading the cache from row `base` on (a batch lane's slice).
  pub(crate) fn g4_attend_from(
    &mut self,
    q: &Buffer,
    k: &Buffer,
    v: &Buffer,
    o: &Buffer,
    [pos, base]: [usize; 2],
    args: G4AttendArgs,
  ) {
    let [heads, kv_heads, hd] = args.dims;
    assert!(hd <= G4_MAX_HEAD, "g4_attend_rows supports head_dim <= {G4_MAX_HEAD}, got {hd}");
    let g = gemma4(self.gpu);
    self.run_sg_or_portable(
      &g.attend_abi,
      g.sg.then_some(&g.attend_sg),
      &g.attend,
      &kernels::G4AttendBind { g4_q: q, g4_k: k, g4_v: v, g4_o: o },
      &kernels::G4AttendParams {
        head_dim: hd as u32,
        heads: heads as u32,
        kv_heads: kv_heads as u32,
        pos: pos as u32,
        window: args.window as u32,
        base: base as u32,
      },
      [heads, args.rows, 1],
    );
  }

  /// [`g4_attend`](Self::g4_attend) of a batched decode step: row `r` is lane `r`, at position
  /// `pos[r]`, its cache `args.cols` rows into the shared buffer.
  pub(crate) fn g4_attend_pos(
    &mut self,
    q: &Buffer,
    k: &Buffer,
    v: &Buffer,
    o: &Buffer,
    pos: &Buffer,
    args: G4AttendArgs,
  ) {
    let [heads, kv_heads, hd] = args.dims;
    assert!(hd <= G4_MAX_HEAD, "g4_attend_rows supports head_dim <= {G4_MAX_HEAD}, got {hd}");
    let g = gemma4(self.gpu);
    self.run_sg_or_portable(
      &g.attend_pos_abi,
      g.sg.then_some(&g.attend_pos_sg),
      &g.attend_pos,
      &kernels::G4AttendPosBind { g4_q: q, g4_k: k, g4_v: v, g4_o: o, g4_pos: pos },
      &kernels::G4AttendParams {
        head_dim: hd as u32,
        heads: heads as u32,
        kv_heads: kv_heads as u32,
        pos: 0,
        window: args.window as u32,
        base: args.cols as u32,
      },
      [heads, args.rows, 1],
    );
  }
}
