// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::super::{Buffer, Channels, Gpu, Pipeline, module, pipeline, shader};
use super::Pass;

/// `zap.wgsl`.
pub(in crate::gpu) struct Zap {
  pub(super) im2col2d: Pipeline,
  pub(super) dw2d: Pipeline,
  pub(super) rms_norm: Pipeline,
  pub(super) rms_norm_row: Pipeline,
  pub(super) mix_norm: Pipeline,
  pub(super) gate: Pipeline,
  pub(super) col_mean: Pipeline,
  pub(super) conv: Pipeline,
  pub(super) scale2: Pipeline,
  pub(super) zero: Pipeline,
  pub(super) rope: Pipeline,
}

impl Zap {
  pub(super) fn compile(gpu: &Gpu) -> Self {
    let device = &gpu.device;
    let m = module(device, &shader::zap_source(gpu.reduction(0)));
    let k = |entry: &str| pipeline(device, &m, entry, &[]);
    Zap {
      im2col2d: k("im2col2d"),
      dw2d: k("dw2d"),
      rms_norm: k("rms_norm"),
      rms_norm_row: k("rms_norm_row"),
      mix_norm: k("mix_norm"),
      gate: k("gate"),
      col_mean: k("col_mean"),
      conv: k("zap_conv"),
      scale2: k("scale2"),
      zero: k("zero"),
      rope: k("rope_pairs"),
    }
  }

  fn get(gpu: &Gpu) -> &Self {
    gpu.kernels.zap.get_or_init(|| Self::compile(gpu))
  }
}

impl<'a> Pass<'a> {
  /// Columns of a 3×3 conv with `stride` over `x` `[t][f][ch]` (pixels `cs` floats apart: a GEMM's
  /// output width), `pt` zero frames before and `pb` after, `pf` bands on both sides: rows
  /// `[t'][f']` of `ch · 9` (column c·9 + 3a + b, a over t and b over f; c·9 + 3b + a with
  /// `transposed`, a PyTorch weight over `[f][t]` images), padded with zeros to a multiple of 32 as
  /// `Gpu::conv` pads W. `images` `[first, n]`: `x` holds images one after another and the n from
  /// image `first` on are each padded on their own, their rows one after another. Returns `[t',
  /// f']`.
  #[allow(clippy::too_many_arguments)]
  pub fn im2col2d(
    &mut self,
    x: &Buffer,
    col: &Buffer,
    [t, f, ch, cs]: [usize; 4],
    stride: usize,
    [pt, pb, pf]: [usize; 3],
    [first, n]: [usize; 2],
    transposed: bool,
  ) -> [usize; 2] {
    let to = (t + pt + pb - 3) / stride + 1;
    let fo = (f + 2 * pf - 3) / stride + 1;
    let width = (ch * 9).next_multiple_of(32);
    let e = pt | pf << 8 | (transposed as usize) << 15 | first << 16;
    let params = [t, f, ch, stride, e, cs, fo, width].map(|v| v as u32);
    let size = [(fo * width).div_ceil(256), to, n];
    self.run(&Zap::get(self.gpu).im2col2d, &[x, col], &params, size);
    [to, fo]
  }

  /// The causal depthwise 3×3 conv of GigaAM's ConvNeXt block (2 frames before, 1 band each
  /// side) + bias over `x` `[t][f][ch]` into `y`; `dw` holds the taps `[ch][3][3]`.
  pub fn dw2d(&mut self, x: &Buffer, dw: &Channels, y: &Buffer, [t, f, ch]: [usize; 3]) {
    let params = [t, f, ch].map(|v| v as u32);
    self.run(
      &Zap::get(self.gpu).dw2d,
      &[x, &dw.w, &dw.b, y],
      &params,
      [(f * ch).div_ceil(256), t, 1],
    );
  }

  /// RMS norm over `rows` rows of `cols`: `x · n.w / √(mean(x²) + eps)` into `y`, and the rows
  /// copied to `copy`.
  #[allow(clippy::too_many_arguments)]
  pub fn rms_norm(
    &mut self,
    x: &Buffer,
    n: &Channels,
    y: &Buffer,
    copy: Option<&Buffer>,
    rows: usize,
    cols: usize,
    eps: f32,
  ) {
    let params = [cols as u32, eps.to_bits(), copy.is_some() as u32];
    if copy.is_none() && cols.is_multiple_of(4) && cols <= 2048 {
      self.run(&Zap::get(self.gpu).rms_norm_row, &[x, &n.w, y], &params, [rows, 1, 1]);
      return;
    }
    let c = copy.unwrap_or(&self.gpu.spare);
    self.run(&Zap::get(self.gpu).rms_norm, &[x, &n.w, y, c], &params, [rows, 1, 1]);
  }

  /// A Zapformer layer's end in place over its input `x`: `x = RMS(x + ¼(y − x))·n.w + n.b`,
  /// then `bypass += alpha · x`.
  #[allow(clippy::too_many_arguments)]
  pub fn mix_norm(
    &mut self,
    x: &Buffer,
    y: &Buffer,
    n: &Channels,
    bypass: &Buffer,
    alpha: f32,
    rows: usize,
    cols: usize,
  ) {
    let params = [cols as u32, alpha.to_bits()];
    self.run(&Zap::get(self.gpu).mix_norm, &[x, y, &n.w, &n.b, bypass], &params, [rows, 1, 1]);
  }

  /// `o[r][c] = x[r][ox + c] · sigmoid(g[r][og + c])` for `rows` rows and `cols` columns, rows of
  /// `x`, `g` and `o` `[sx, sg, so]` floats apart.
  #[allow(clippy::too_many_arguments)]
  pub fn gate(
    &mut self,
    (x, ox): (&Buffer, usize),
    (g, og): (&Buffer, usize),
    o: &Buffer,
    [sx, sg, so]: [usize; 3],
    rows: usize,
    cols: usize,
  ) {
    let params = [cols, sx, ox, sg, og, so].map(|v| v as u32);
    self.run(&Zap::get(self.gpu).gate, &[x, g, o], &params, [cols.div_ceil(256), rows, 1]);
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
    let params = [rows, cols, stride].map(|v| v as u32);
    self.run(&Zap::get(self.gpu).col_mean, &[a, &w.w, m], &params, [cols.div_ceil(64), 1, 1]);
  }

  /// GigaAM's Zapformer conv module between its linear layers over `a` `[t][x | gate]` of 2·`ch`:
  /// `act((dw(x) + dw.b + m) · sigmoid(gate))` into `z` `[t][ch]`, the taps `[kernel][ch]`
  /// centred; `act` 0: SiLU, 1: SwishR, 2: SwishL.
  #[allow(clippy::too_many_arguments)]
  pub fn zap_conv(
    &mut self,
    a: &Buffer,
    dw: &Channels,
    m: &Buffer,
    z: &Buffer,
    t: usize,
    ch: usize,
    kernel: usize,
    act: u32,
  ) {
    let params = [t as u32, ch as u32, kernel as u32, act];
    self.run(&Zap::get(self.gpu).conv, &[a, &dw.w, &dw.b, m, z], &params, [ch.div_ceil(256), t, 1]);
  }

  /// `x = s1 · h`, then `h = s0 · h`, over `n` floats.
  pub fn scale2(&mut self, h: &Buffer, x: &Buffer, n: usize, s0: f32, s1: f32) {
    let params = [n as u32, s0.to_bits(), s1.to_bits()];
    let groups = n.div_ceil(256);
    let size = [groups.min(65535), groups.div_ceil(65535), 1];
    self.run(&Zap::get(self.gpu).scale2, &[h, x], &params, size);
  }

  /// Zeros `x[start..start + n]`.
  pub fn zero(&mut self, x: &Buffer, start: usize, n: usize) {
    let params = [start as u32, n as u32];
    self.run(&Zap::get(self.gpu).zero, &[x], &params, [n.div_ceil(256).max(1), 1, 1]);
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
    let params = [stride, hd, heads].map(|v| v as u32);
    self.run(
      &Zap::get(self.gpu).rope,
      &[table, x],
      &params,
      [(heads * hd / 2).div_ceil(256), rows, 1],
    );
  }
}
