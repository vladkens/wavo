// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::super::{Buffer, Channels, Gpu, kernels, shader};
use super::Pass;

fn zap(gpu: &Gpu) -> &kernels::Zap {
  gpu
    .kernels
    .zap
    .get_or_init(|| kernels::Zap::new(&gpu.device, gpu.reduction(0) == shader::Reduction::Subgroup))
}

/// Parameters for [`Pass::im2col2d`].
#[derive(Clone, Copy)]
pub(crate) struct Im2col2dArgs {
  /// `[t, f, ch, cs]`: input shape and pixel stride.
  pub shape: [usize; 4],
  pub stride: usize,
  /// `[pt, pb, pf]`: zero frames before and after, and bands on each side.
  pub pads: [usize; 3],
  /// `[first, n]`: image slice within `x`.
  pub images: [usize; 2],
  pub transposed: bool,
}

/// Parameters for [`Pass::rms_norm`].
#[derive(Clone, Copy)]
pub(crate) struct RmsNormArgs {
  pub rows: usize,
  pub cols: usize,
  pub eps: f32,
}

/// Parameters for [`Pass::mix_norm`].
#[derive(Clone, Copy)]
pub(crate) struct MixNormArgs {
  pub alpha: f32,
  pub rows: usize,
  pub cols: usize,
}

/// Parameters for [`Pass::zap_conv`].
#[derive(Clone, Copy)]
pub(crate) struct ZapConvArgs {
  pub t: usize,
  pub ch: usize,
  pub kernel: usize,
  pub act: u32,
}

impl Pass<'_> {
  /// Columns of a 3×3 conv with `args.stride` over `x` `[t][f][ch]` (pixels `cs` floats apart: a
  /// GEMM's output width), `pt` zero frames before and `pb` after, `pf` bands on both sides: rows
  /// `[t'][f']` of `ch · 9` (column c·9 + 3a + b, a over t and b over f; c·9 + 3b + a with
  /// `args.transposed`, a PyTorch weight over `[f][t]` images), padded with zeros to a multiple of
  /// 32 as `Gpu::conv` pads W. `args.images` `[first, n]`: `x` holds images one after another and
  /// the n from image `first` on are each padded on their own, their rows one after another.
  /// Returns `[t', f']`.
  pub fn im2col2d(&mut self, x: &Buffer, col: &Buffer, args: Im2col2dArgs) -> [usize; 2] {
    let [t, f, ch, cs] = args.shape;
    let [pt, pb, pf] = args.pads;
    let [first, n] = args.images;
    let to = (t + pt + pb - 3) / args.stride + 1;
    let fo = (f + 2 * pf - 3) / args.stride + 1;
    let width = (ch * 9).next_multiple_of(32);
    let pad_flags = kernels::Im2col2dFlags::new(pt, pf, args.transposed as usize, first)
      .expect("im2col2d pad/flag fields out of range");
    let z = zap(self.gpu);
    self.run_portable_grid(
      kernels::ZapIm2col2dKernel,
      &z.im2col2d_abi,
      &z.im2col2d,
      &kernels::ZapIm2col2dBind { ic_x: x, ic_col: col },
      &kernels::ZapIm2col2dParams {
        t: t as u32,
        f: f as u32,
        ch: ch as u32,
        stride: args.stride as u32,
        pad_flags,
        cs: cs as u32,
        fo: fo as u32,
        width: width as u32,
      },
      [(fo * width).div_ceil(256), to, n],
    );
    [to, fo]
  }

  /// The causal depthwise 3×3 conv of GigaAM's ConvNeXt block (2 frames before, 1 band each
  /// side) + bias over `x` `[t][f][ch]` into `y`; `dw` holds the taps `[ch][3][3]`.
  pub fn dw2d(&mut self, x: &Buffer, dw: &Channels, y: &Buffer, [t, f, ch]: [usize; 3]) {
    let z = zap(self.gpu);
    self.run_portable(
      kernels::ZapDw2dKernel,
      &z.dw2d_abi,
      &z.dw2d,
      &kernels::ZapDw2dBind { dw_x: x, dw_w: &dw.w, dw_b: &dw.b, dw_y: y },
      &kernels::ZapDw2dParams { t: t as u32, f: f as u32, ch: ch as u32 },
    );
  }

  /// RMS norm over `args.rows` rows of `args.cols`: `x · n.w / √(mean(x²) + args.eps)` into `y`,
  /// and the rows copied to `copy`.
  pub fn rms_norm(
    &mut self,
    x: &Buffer,
    n: &Channels,
    y: &Buffer,
    copy: Option<&Buffer>,
    args: RmsNormArgs,
  ) {
    let z = zap(self.gpu);
    let params = kernels::ZapRmsNormParams {
      cols: args.cols as u32,
      eps: args.eps,
      copy: copy.is_some() as u32,
    };
    if copy.is_none() && args.cols.is_multiple_of(4) && args.cols <= 2048 {
      self.run_sg_or_portable(
        &z.rms_norm_row_abi,
        z.sg.then_some(&z.rms_norm_row_sg),
        &z.rms_norm_row,
        &kernels::ZapRmsNormRowBind { rn_x4: x, rn_w4: &n.w, rn_y4: y },
        &params,
        [args.rows, 1, 1],
      );
      return;
    }
    let c = copy.unwrap_or(&self.gpu.spare);
    self.run_sg_or_portable(
      &z.rms_norm_abi,
      z.sg.then_some(&z.rms_norm_sg),
      &z.rms_norm,
      &kernels::ZapRmsNormBind { rn_x: x, rn_w: &n.w, rn_y: y, rn_c: c },
      &params,
      [args.rows, 1, 1],
    );
  }

  /// A Zapformer layer's end in place over its input `x`: `x = RMS(x + ¼(y − x))·n.w + n.b`,
  /// then `bypass += args.alpha · x`.
  pub fn mix_norm(
    &mut self,
    x: &Buffer,
    y: &Buffer,
    n: &Channels,
    bypass: &Buffer,
    args: MixNormArgs,
  ) {
    let z = zap(self.gpu);
    self.run_sg_or_portable(
      &z.mix_norm_abi,
      z.sg.then_some(&z.mix_norm_sg),
      &z.mix_norm,
      &kernels::ZapMixNormBind { mx_x: x, mx_y: y, mx_w: &n.w, mx_b: &n.b, mx_byp: bypass },
      &kernels::ZapMixNormParams { cols: args.cols as u32, alpha: args.alpha },
      [args.rows, 1, 1],
    );
  }

  /// `o[r][c] = x[r][ox + c] · sigmoid(g[r][og + c])` for `rows` rows and `cols` columns, rows of
  /// `x`, `g` and `o` `[sx, sg, so]` floats apart.
  pub fn gate(
    &mut self,
    (x, ox): (&Buffer, usize),
    (g, og): (&Buffer, usize),
    o: &Buffer,
    [sx, sg, so]: [usize; 3],
    rows: usize,
    cols: usize,
  ) {
    let z = zap(self.gpu);
    self.run_portable_grid(
      kernels::ZapGateKernel,
      &z.gate_abi,
      &z.gate,
      &kernels::ZapGateBind { gt_x: x, gt_g: g, gt_o: o },
      &kernels::ZapGateParams {
        cols: cols as u32,
        sx: sx as u32,
        ox: ox as u32,
        sg: sg as u32,
        og: og as u32,
        so: so as u32,
      },
      [cols.div_ceil(256), rows, 1],
    );
  }

  /// `m[c] = w.w[c] · mean(a[..rows][c])`, rows of `a` `stride` floats apart.
  pub fn col_mean(
    &mut self,
    a: &Buffer,
    w: &Channels,
    m: &Buffer,
    rows: usize,
    cols: usize,
    stride: usize,
  ) {
    let z = zap(self.gpu);
    self.run_portable(
      kernels::ZapColMeanKernel,
      &z.col_mean_abi,
      &z.col_mean,
      &kernels::ZapColMeanBind { cm_a: a, cm_w: &w.w, cm_m: m },
      &kernels::ZapColMeanParams { rows: rows as u32, cols: cols as u32, stride: stride as u32 },
    );
  }

  /// GigaAM's Zapformer conv module between its linear layers over `a` `[t][x | gate]` of 2·`ch`:
  /// `act((dw(x) + dw.b + m) · sigmoid(gate))` into `z` `[t][ch]`, the taps `[kernel][ch]`
  /// centred; `act` 0: SiLU, 1: SwishR, 2: SwishL.
  pub fn zap_conv(
    &mut self,
    a: &Buffer,
    dw: &Channels,
    m: &Buffer,
    out: &Buffer,
    args: ZapConvArgs,
  ) {
    let z = zap(self.gpu);
    self.run_portable(
      kernels::ZapConvKernel,
      &z.conv_abi,
      &z.conv,
      &kernels::ZapConvBind { zc_a: a, zc_w: &dw.w, zc_b: &dw.b, zc_m: m, zc_z: out },
      &kernels::ZapConvParams {
        t: args.t as u32,
        ch: args.ch as u32,
        kernel: args.kernel as u32,
        act: args.act,
      },
    );
  }

  /// `x = s1 · h`, then `h = s0 · h`, over `n` floats.
  pub fn scale2(&mut self, h: &Buffer, x: &Buffer, n: usize, s0: f32, s1: f32) {
    let z = zap(self.gpu);
    self.run_portable(
      kernels::ZapScale2Kernel,
      &z.scale2_abi,
      &z.scale2,
      &kernels::ZapScale2Bind { sc_h: h, sc_x: x },
      &kernels::ZapScale2Params { n: n as u32, s0, s1 },
    );
  }

  /// Zeros `x[start..start + n]`.
  pub fn zero(&mut self, x: &Buffer, start: usize, n: usize) {
    let z = zap(self.gpu);
    self.run_portable(
      kernels::ZapZeroKernel,
      &z.zero_abi,
      &z.zero,
      &kernels::ZapZeroBind { zr_x: x },
      &kernels::ZapZeroParams { start: start as u32, n: n as u32 },
    );
  }

  /// Interleaved rotary embedding in place over the first `heads` heads of `hd` of `rows` rows of
  /// `x`, `stride` floats apart: pairs (2i, 2i + 1) rotate by the table's per-position `hd` / 2
  /// cosines, then as many sines.
  pub fn rope_pairs(
    &mut self,
    table: &Buffer,
    x: &Buffer,
    rows: usize,
    stride: usize,
    heads: usize,
    hd: usize,
  ) {
    let z = zap(self.gpu);
    self.run_portable_grid(
      kernels::ZapRopePairsKernel,
      &z.rope_abi,
      &z.rope,
      &kernels::ZapRopePairsBind { ro_t: table, ro_x: x },
      &kernels::ZapRopePairsParams { stride: stride as u32, hd: hd as u32, heads: heads as u32 },
      [(heads * hd / 2).div_ceil(256), rows, 1],
    );
  }
}
