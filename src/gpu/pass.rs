// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
use std::mem::MaybeUninit;

use wgpu::BindGroup;

use super::pipelines::{BatchCap, GemvOp};
use super::tiers::{MatrixSize, MetalGemm};
use super::{
  ATTEND_KEYS, Buffer, Channels, ConvNorm, DeviceKind, Epilogue, G4_MAX_HEAD, Gpu, Groups, Kernels,
  Linear, Pipeline, Q35_ARGMAX_PARTS, StackedLinear, attend_len, half,
};

/// Borrowed KV cache storage for batched Qwen3/MOSS attention kernels.
#[derive(Clone, Copy)]
pub(crate) enum KvCacheRef<'a> {
  /// Contiguous F16 KV cache.
  F16(&'a Buffer),
  /// Per-32-element Q8_0 KV codes paired with F16 block scales.
  Q8 { data: &'a Buffer, scales: &'a Buffer },
}

/// Head normalization and rotary ordering mode shared by head-norm / QKV-pack kernels.
#[derive(Clone, Copy)]
enum HeadNormMode {
  NormOnly { eps: f32 },
  NormThenRope { eps: f32 },
  RopeThenNorm { eps: f32 },
  RopeOnly,
}

impl HeadNormMode {
  const fn eps_bits(self) -> u32 {
    match self {
      Self::NormOnly { eps } | Self::NormThenRope { eps } | Self::RopeThenNorm { eps } => {
        eps.to_bits()
      }
      Self::RopeOnly => 0,
    }
  }

  /// `cohere.wgsl::head_norm` rotate opcode (`0`: norm, `1`: norm+rope, `2`: rope+norm,
  /// `3`: rope only).
  const fn cohere_opcode(self) -> u32 {
    match self {
      Self::NormOnly { .. } => 0,
      Self::NormThenRope { .. } => 1,
      Self::RopeThenNorm { .. } => 2,
      Self::RopeOnly => 3,
    }
  }

  /// `qwen3_batch.wgsl::qkv_norm_pack_b*` mode flags (bit 31: `rope_first`, bit 30: `no_norm`).
  const fn q3b_flags(self) -> u32 {
    match self {
      Self::NormOnly { .. } | Self::NormThenRope { .. } => 0,
      Self::RopeThenNorm { .. } => 1 << 31,
      Self::RopeOnly => 1 << 30,
    }
  }

  const fn from_rope_order(eps: f32, rope_first: bool, has_rope: bool) -> Self {
    match (has_rope, rope_first) {
      (false, _) => Self::NormOnly { eps },
      (true, false) => Self::NormThenRope { eps },
      (true, true) => Self::RopeThenNorm { eps },
    }
  }

  const fn from_q3b(eps: f32, rope_first: bool, no_norm: bool) -> Self {
    match (no_norm, rope_first) {
      (true, _) => Self::RopeOnly,
      (false, true) => Self::RopeThenNorm { eps },
      (false, false) => Self::NormThenRope { eps },
    }
  }
}

/// Records kernel dispatches into a compute pass.
pub struct Pass<'a> {
  gpu: &'a Gpu,
  encoder: wgpu::CommandEncoder,
  pass: Option<wgpu::ComputePass<'static>>,
  groups: &'a mut Groups,
  next: usize,
  /// The call's number and the submissions marked so far (see `Gpu::marks`).
  call: u32,
  marked: u32,
  /// The last submission `flush` made.
  queued: Option<wgpu::SubmissionIndex>,
}

impl<'a> Pass<'a> {
  pub(super) fn new(gpu: &'a Gpu, groups: &'a mut Groups, call: u32) -> Self {
    let (encoder, pass) = gpu.begin();
    Self { gpu, encoder, pass: Some(pass), groups, next: 0, call, marked: 0, queued: None }
  }

  /// Ends the active compute pass and returns the underlying encoder for readback copies.
  pub(super) fn into_encoder(self) -> wgpu::CommandEncoder {
    drop(self.pass);
    self.encoder
  }

  /// Marks `out` complete, ends the active compute pass, and returns the encoder alongside the
  /// mark count and whether `flush` submitted intermediate work.
  pub(super) fn finish_call(mut self, out: &Buffer) -> (wgpu::CommandEncoder, u32, bool) {
    self.mark(out);
    let marked = self.marked;
    let queued = self.queued.is_some();
    drop(self.pass);
    (self.encoder, marked, queued)
  }

  /// Records an encoder's layers, `layer(pass, item)` for each item, each returning the buffer it
  /// wrote last; discrete GPUs flush every 8 layers (Apple M8 stays one submission), and other
  /// adapters flush every layer to stay well under driver timeouts.
  pub fn layers<'b, T>(&mut self, items: &[T], mut layer: impl FnMut(&mut Self, &T) -> &'b Buffer) {
    self.layers_range(items.len(), |p, i| layer(p, &items[i]));
  }

  /// [`layers`](Self::layers) over indices `0..count`, avoiding temporary index slices.
  pub(crate) fn layers_range<'b>(
    &mut self,
    count: usize,
    mut layer: impl FnMut(&mut Self, usize) -> &'b Buffer,
  ) {
    let every = if self.gpu.info.kind == DeviceKind::DiscreteGpu { 8 } else { 1 };
    let last = count.saturating_sub(1);
    for i in 0..count {
      let out = layer(self, i);
      if (i + 1) % every == 0 || i == last {
        self.flush(out);
      }
    }
  }

  /// Submits the work recorded so far, marked done once `after` is written, and waits for the
  /// submission before it. A driver may cancel a long request (i915 20 s after it was queued,
  /// while a slow GPU runs a minute of Parakeet for longer), so each request is short and at
  /// most two are queued. Errors show in `Gpu::run`'s last poll. With Apple's fast kernels (F = 8
  /// or Metal passthrough GEMM) a call stays one submission: splitting costs ~1% there, and a 20 s
  /// call ran fine.
  fn flush(&mut self, after: &Buffer) {
    if self.gpu.info.kernels == Kernels::Tensor
      || self.gpu.fast.metal_gemm.is_some()
      || self.gpu.fast.gemm.as_ref().is_some_and(|g| g.size == MatrixSize::M8)
    {
      return;
    }
    self.mark(after);
    let (encoder, pass) = self.gpu.begin();
    self.pass = Some(pass);
    let done = std::mem::replace(&mut self.encoder, encoder);
    let index = self.gpu.queue.submit([done.finish()]);
    if let Some(previous) = self.queued.replace(index) {
      let wait = wgpu::PollType::Wait { submission_index: Some(previous), timeout: None };
      let _ = self.gpu.device.poll(wait);
    }
  }

  /// Marks the work recorded since the last mark done, once `after` is written.
  /// Its bind group stays out of `groups`, so callers may reuse a cache across recordings that
  /// share only a prefix of dispatches.
  pub(super) fn mark(&mut self, after: &Buffer) {
    let gpu = self.gpu;
    let group = self.bind_group(&gpu.kernels.mark, &[after, &gpu.marks]);
    Self::dispatch(
      self.pass.as_mut().unwrap(),
      &gpu.kernels.mark,
      &group,
      &[self.marked, self.call],
      [1, 1, 1],
    );
    self.marked += 1;
  }

  /// Copies `(src_row, dst_row, count)` row ranges of `row_elems` floats from `src` to `dst`
  /// between compute passes, preserving queue order without reading back to the CPU.
  pub fn copy_rows(
    &mut self,
    src: &Buffer,
    dst: &Buffer,
    copies: &[(usize, usize, usize)],
    row_elems: usize,
  ) {
    if copies.iter().all(|&(_, _, n)| n == 0) {
      return;
    }
    let stride = (row_elems * 4) as u64;
    self.pass.take();
    for &(from, to, count) in copies {
      if count == 0 {
        continue;
      }
      self.encoder.copy_buffer_to_buffer(
        src,
        from as u64 * stride,
        dst,
        to as u64 * stride,
        count as u64 * stride,
      );
    }
    self.pass = Some(self.encoder.begin_compute_pass(&Default::default()).forget_lifetime());
  }

  /// Dispatches `kernel` with `buffers` bound in order and `params` as immediates.
  pub(super) fn run(
    &mut self,
    kernel: &Pipeline,
    buffers: &[&Buffer],
    params: &[u32],
    size: [usize; 3],
  ) {
    // A group fits only the pipeline and buffers it was made for (the GEMM picks its tile per
    // call, the tensor GEMM's f16 input may grow).
    let cached =
      |(k, b, _): &(Pipeline, Vec<Buffer>, _)| k == kernel && b.iter().eq(buffers.iter().copied());
    if !self.groups.get(self.next).is_some_and(cached) {
      let owned = buffers.iter().map(|&b| b.clone()).collect();
      let group = (kernel.clone(), owned, self.bind_group(kernel, buffers));
      match self.groups.get_mut(self.next) {
        Some(g) => *g = group,
        None => self.groups.push(group),
      }
    }
    Self::dispatch(self.pass.as_mut().unwrap(), kernel, &self.groups[self.next].2, params, size);
    self.next += 1;
  }

  fn bind_group(&self, kernel: &Pipeline, buffers: &[&Buffer]) -> BindGroup {
    let layout = kernel.get_bind_group_layout(0);
    fn entry<'a>(i: usize, b: &'a Buffer) -> wgpu::BindGroupEntry<'a> {
      wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }
    }
    if buffers.len() <= 8 {
      let mut stack = [const { MaybeUninit::uninit() }; 8];
      for (slot, (i, b)) in stack.iter_mut().zip(buffers.iter().enumerate()) {
        slot.write(entry(i, b));
      }
      // SAFETY: `buffers.len() <= 8` and the loop initialized `stack[..buffers.len()]`.
      let entries = unsafe {
        std::slice::from_raw_parts(stack.as_ptr().cast::<wgpu::BindGroupEntry<'_>>(), buffers.len())
      };
      let desc = wgpu::BindGroupDescriptor { label: None, layout: &layout, entries };
      self.gpu.device.create_bind_group(&desc)
    } else {
      let entries: Vec<_> = buffers.iter().enumerate().map(|(i, b)| entry(i, b)).collect();
      let desc = wgpu::BindGroupDescriptor { label: None, layout: &layout, entries: &entries };
      self.gpu.device.create_bind_group(&desc)
    }
  }

  fn dispatch(
    pass: &mut wgpu::ComputePass<'_>,
    kernel: &Pipeline,
    group: &BindGroup,
    params: &[u32],
    [x, y, z]: [usize; 3],
  ) {
    pass.set_pipeline(kernel);
    pass.set_bind_group(0, group, &[]);
    pass.set_immediates(0, bytemuck::cast_slice(params));
    pass.dispatch_workgroups(x as u32, y as u32, z as u32);
  }

  /// `c = epilogue(a·Wᵀ + b)` for `m` rows of `a`.
  pub fn gemm(&mut self, a: &Buffer, l: &Linear, c: &Buffer, m: usize, epilogue: Epilogue) {
    let gpu = self.gpu;
    let [mode, alpha] = epilogue.params();
    let params =
      [m as u32, l.cols as u32, l.k as u32, mode, alpha, l.dual as u32, 0, l.src_k as u32];
    // Quantized types read scales; F32 and F16 bind the bias in their place.
    let weight = l.weight.buffer();
    let scales = l.weight.scales().unwrap_or(&l.bias);
    match &gpu.fast.metal_gemm {
      Some(MetalGemm::Tensor(t)) => {
        // The tensor GEMM reads a as f16 from device memory (k is a multiple of 32 by `linear`).
        let (h, n4) = (gpu.halves(m * l.k), m * l.k / 4);
        self.run(&t.cast, &[a, &h], &[n4 as u32], [n4.div_ceil(256).min(65535), 1, 1]);
        let size = [l.n / 64, m.div_ceil(128), 1];
        let k = t.gemm.get(l.weight.kind());
        return self.run(k, &[&h, &l.bias, c, weight, scales], &params, size);
      }
      Some(MetalGemm::Simd(k)) => {
        let buffers = [a, &l.bias, c, weight, scales];
        return self.run(k.get(l.weight.kind()), &buffers, &params, [m.div_ceil(32), l.n / 64, 1]);
      }
      None => {}
    }
    let buffers = [a, &l.bias, c, weight, scales];
    if let Some((k, grid)) = gpu.fast_gemm(l, m) {
      self.run(k, &buffers, &params, grid);
    } else if !l.fits_f16 {
      let (pipe, bind, grid) = gpu.kernels.dispatch_wide(&gpu.device, l, m, &buffers);
      self.run(pipe, bind, &params, grid);
    } else if let Some((pipe, bind, grid, params_len)) = gpu.kernels.gemm.dispatch(l, m, &buffers) {
      // `gemm_f16.wgsl` reads fewer immediates than `gemm.wgsl`; `dispatch` reports how many.
      self.run(pipe, bind, &params[..params_len], grid);
    } else {
      let (pipe, bind, grid) = gpu.kernels.dispatch_wide(&gpu.device, l, m, &buffers);
      self.run(pipe, bind, &params, grid);
    }
  }

  /// LayerNorm (eps 1e-5) over `rows` rows of `cols` into `y`; with `rope` (a table, `yr`,
  /// head_dim) also the same with rotary embedding into `yr`. The table holds per position
  /// head_dim / 2 cosines followed by as many sines.
  pub fn layer_norm(
    &mut self,
    x: &Buffer,
    n: &Channels,
    y: &Buffer,
    rows: usize,
    cols: usize,
    rope: Option<(&Buffer, &Buffer, usize)>,
  ) {
    self.layer_norm_eps(x, n, y, (rows, cols), rope, 1e-5);
  }

  /// [`layer_norm`](Self::layer_norm) with an explicit epsilon (for example `1e-6`).
  pub fn layer_norm_eps(
    &mut self,
    x: &Buffer,
    n: &Channels,
    y: &Buffer,
    (rows, cols): (usize, usize),
    rope: Option<(&Buffer, &Buffer, usize)>,
    eps: f32,
  ) {
    let gpu = self.gpu;
    let (table, yr, head_dim) = rope.unwrap_or((x, &gpu.spare, 0));
    let params = [rows as u32, cols as u32, head_dim as u32, eps.to_bits()];
    let buffers = [x, &n.w, &n.b, y, table, yr];
    match &gpu.fast.layer_norm {
      Some(k) => self.run(k, &buffers, &params, [rows.div_ceil(4), 1, 1]),
      None => self.run(&gpu.kernels.layer_norm, &buffers, &params, [rows, 1, 1]),
    }
  }

  /// LayerNorm of one row of `cols` from `x` into `y`: the decoder's, with subgroup sums on the
  /// fast tier.
  pub fn layer_norm_row(&mut self, x: &Buffer, n: &Channels, y: &Buffer, cols: usize) {
    match &self.gpu.decoder().layer_norm {
      Some(k) => self.run(
        k,
        &[x, &n.w, &n.b, y, x, &self.gpu.spare],
        &[1, cols as u32, 0, 1e-5f32.to_bits()],
        [1, 1, 1],
      ),
      None => self.layer_norm(x, n, y, 1, cols, None),
    }
  }

  /// `c[offset..]` = `epilogue(a·Wᵀ + b)` for one row `a`, W not rounded to f16.
  pub fn gemv(&mut self, a: &Buffer, l: &Linear, c: &Buffer, epilogue: Epilogue, offset: usize) {
    let [mode, alpha] = epilogue.params();
    let params = [1, l.cols as u32, l.k as u32, mode, alpha, 0, offset as u32, l.src_k as u32];
    let buffers = [a, &l.bias, c, l.weight.buffer(), l.weight.scales().unwrap_or(&l.bias)];
    let dec = self.gpu.decoder();
    if l.cols <= 8192 && l.k >= 512 {
      let k = dec.gemvs.get(&self.gpu.device, GemvOp::Wide, l.weight.kind());
      self.run(k, &buffers, &params, [l.cols, 1, 1]);
    } else {
      let k = dec.gemvs.get(&self.gpu.device, GemvOp::Plain, l.weight.kind());
      self.run(k, &buffers, &params, [l.cols / 8, 1, 1]);
    }
  }

  /// Copies `cols` floats per row from `src` (stride `src_stride`) into `dst` (stride
  /// `dst_stride`, column offset `dst_off`) for `rows` rows.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn copy_cols(
    &mut self,
    src: &Buffer,
    src_stride: usize,
    dst: &Buffer,
    dst_stride: usize,
    dst_off: usize,
    cols: usize,
    rows: usize,
  ) {
    if cols == 0 || rows == 0 {
      return;
    }
    let params =
      [rows as u32, 0, cols as u32, 0, src_stride as u32, dst_stride as u32, dst_off as u32];
    self.run(&self.gpu.kernels.copy_cols, &[src, dst], &params, [cols.div_ceil(256), rows, 1]);
  }

  /// `Pass::gemm` for a [`StackedLinear`], copying parts through `scratch` only when mixed types
  /// split the projection.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn gemm_stacked(
    &mut self,
    a: &Buffer,
    l: &StackedLinear,
    dst: &Buffer,
    dst_stride: usize,
    scratch: &Buffer,
    m: usize,
    epilogue: Epilogue,
  ) {
    match l {
      StackedLinear::Single(linear) => self.gemm(a, linear, dst, m, epilogue),
      StackedLinear::Split { parts, .. } => {
        for part in parts {
          self.gemm(a, &part.linear, scratch, m, epilogue);
          self.copy_cols(scratch, part.linear.width(), dst, dst_stride, part.col_off, part.cols, m);
        }
      }
    }
  }

  /// `Pass::gemv_rms` for a [`StackedLinear`] (writes straight to `dst[col_off..]`, zero scratch).
  pub(crate) fn gemv_rms_stacked(
    &mut self,
    x: &Buffer,
    n: &Channels,
    l: &StackedLinear,
    dst: &Buffer,
    eps: f32,
  ) {
    match l {
      StackedLinear::Single(linear) => self.gemv_rms(x, n, linear, dst, eps, false, 0),
      StackedLinear::Split { parts, .. } => {
        for part in parts {
          self.gemv_rms(x, n, &part.linear, dst, eps, false, part.col_off);
        }
      }
    }
  }

  /// `Pass::gemv_batch` for a [`StackedLinear`], copying parts through `scratch` only when split.
  #[cfg(test)]
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn gemv_batch_stacked(
    &mut self,
    a: &Buffer,
    l: &StackedLinear,
    dst: &Buffer,
    dst_stride: usize,
    scratch: &Buffer,
    m: usize,
    epilogue: Epilogue,
  ) {
    match l {
      StackedLinear::Single(linear) => self.gemv_batch(a, linear, dst, m, epilogue),
      StackedLinear::Split { parts, .. } => {
        for part in parts {
          self.gemv_batch(a, &part.linear, scratch, m, epilogue);
          self.copy_cols(scratch, part.linear.width(), dst, dst_stride, part.col_off, part.cols, m);
        }
      }
    }
  }

  /// `Pass::gemv_batch_rms` for a [`StackedLinear`], copying parts through `scratch` only when
  /// split.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn gemv_batch_rms_stacked(
    &mut self,
    x: &Buffer,
    n: &Channels,
    l: &StackedLinear,
    dst: &Buffer,
    dst_stride: usize,
    scratch: &Buffer,
    m: usize,
    eps: f32,
  ) {
    match l {
      StackedLinear::Single(linear) => self.gemv_batch_rms(x, n, linear, dst, m, eps, false),
      StackedLinear::Split { parts, .. } => {
        for part in parts {
          self.gemv_batch_rms(x, n, &part.linear, scratch, m, eps, false);
          self.copy_cols(scratch, part.linear.width(), dst, dst_stride, part.col_off, part.cols, m);
        }
      }
    }
  }

  /// Dispatches one of the 8-row `gemv_b8*` kernels across `m` rows in chunks of up to 8,
  /// selecting the tightest `M_MAX` specialization (`2`, `4`, or `8`) for each chunk and splitting
  /// wide grids across `wg.y` above 65,535 workgroups.
  #[allow(clippy::too_many_arguments)]
  fn dispatch_gemv_batch(
    &mut self,
    buffers: &[&Buffer; 5],
    l: &Linear,
    m: usize,
    out_n: usize,
    wgs: usize,
    mode: u32,
    alpha: u32,
    op: impl Fn(BatchCap) -> GemvOp,
  ) {
    let dec = self.gpu.decoder();
    let gx = wgs.min(65535);
    let gy = wgs.div_ceil(65535);
    for r0 in (0..m).step_by(8) {
      let take = 8.min(m - r0);
      let k = dec.gemvs.get(&self.gpu.device, op(BatchCap::for_rows(take)), l.weight.kind());
      let params = [
        take as u32,
        out_n as u32,
        l.k as u32,
        mode,
        alpha,
        l.dual as u32,
        r0 as u32,
        l.src_k as u32,
      ];
      self.run(k, buffers, &params, [gx, gy, 1]);
    }
  }

  /// `c[r][..]` = `epilogue(a[r]·Wᵀ + b)` for `m` rows, reading each weight row once per up to 8
  /// rows without the GEMM's 64-row tile padding or f16 activation rounding.
  pub(crate) fn gemv_batch(
    &mut self,
    a: &Buffer,
    l: &Linear,
    c: &Buffer,
    m: usize,
    epilogue: Epilogue,
  ) {
    assert_eq!(l.dual, 0, "gemv_batch does not yet write dual-bias outputs");
    assert_eq!(l.src_k, 0, "gemv_batch does not support padded src_k");
    let [mode, alpha] = epilogue.params();
    let buffers = [a, &l.bias, c, l.weight.buffer(), l.weight.scales().unwrap_or(&l.bias)];
    self.dispatch_gemv_batch(
      &buffers,
      l,
      m,
      l.cols,
      l.cols.div_ceil(8),
      mode,
      alpha,
      GemvOp::Batch,
    );
  }

  /// Single-pass fused `RMSNorm(x, n, eps) · Wᵀ` for `m` rows and a biasless `Linear`. With
  /// `swiglu`, `l` is row-interleaved `[up_0, gate_0, ...]` and writes `SiLU(gate) · up`.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn gemv_batch_rms(
    &mut self,
    x: &Buffer,
    n: &Channels,
    l: &Linear,
    c: &Buffer,
    m: usize,
    eps: f32,
    swiglu: bool,
  ) {
    assert_eq!(l.dual, 0, "gemv_batch_rms does not support dual-bias outputs");
    assert_eq!(l.src_k, 0, "gemv_batch_rms does not support padded src_k");
    let buffers = [x, &n.w, c, l.weight.buffer(), l.weight.scales().unwrap_or(&l.bias)];
    let (out_n, wgs) = if swiglu {
      assert!(l.cols.is_multiple_of(2), "gemv_batch_rms swiglu expects interleaved up/gate rows");
      let pairs = l.cols / 2;
      (pairs, pairs.div_ceil(4))
    } else {
      (l.cols, l.cols.div_ceil(8))
    };
    let op = if swiglu { GemvOp::BatchRmsSwiGlu } else { GemvOp::BatchRms };
    self.dispatch_gemv_batch(&buffers, l, m, out_n, wgs, 0, eps.to_bits(), op);
  }

  /// Fused `RMSNorm(x, n, eps) · Wᵀ` into `c[offset..]` for one row `x` and a biasless `Linear`
  /// (two rows per 64-thread workgroup). With `swiglu`, `l` is row-interleaved `[up_0, gate_0,
  /// ...]` and `c[offset + i] = SiLU(gate_i) · up_i`.
  #[allow(clippy::too_many_arguments)]
  pub fn gemv_rms(
    &mut self,
    x: &Buffer,
    n: &Channels,
    l: &Linear,
    c: &Buffer,
    eps: f32,
    swiglu: bool,
    offset: usize,
  ) {
    let params = [
      1,
      l.cols as u32,
      l.k as u32,
      swiglu as u32,
      eps.to_bits(),
      0,
      offset as u32,
      l.src_k as u32,
    ];
    let buffers = [x, &n.w, c, l.weight.buffer(), l.weight.scales().unwrap_or(&l.bias)];
    let dec = self.gpu.decoder();
    if swiglu {
      let k = dec.gemvs.get(&self.gpu.device, GemvOp::WideRmsSwiGlu, l.weight.kind());
      self.run(k, &buffers, &params, [l.cols / 2, 1, 1]);
    } else {
      let k = dec.gemvs.get(&self.gpu.device, GemvOp::WideRms, l.weight.kind());
      self.run(k, &buffers, &params, [l.cols, 1, 1]);
    }
  }

  /// `c` = row `ids[i]` of the table `l` + `pos[offset..]` + the table's bias, `l.k` values. `ids`
  /// holds token ids as u32 bits, so a step can be recorded before its token is known.
  pub fn embed(
    &mut self,
    l: &Linear,
    pos: &Buffer,
    c: &Buffer,
    (ids, i): (&Buffer, usize),
    offset: usize,
  ) {
    self.embed_rows(l, pos, (c, 0), (ids, i), 1, offset);
  }

  /// `embed` of `rows` tokens `ids[i..]`, each plus the same `pos[offset..]`, into rows `row..` of
  /// `c`.
  pub fn embed_rows(
    &mut self,
    l: &Linear,
    pos: &Buffer,
    (c, row): (&Buffer, usize),
    (ids, i): (&Buffer, usize),
    rows: usize,
    offset: usize,
  ) {
    let params = [i, row * l.k, l.k, 0, 0, 0, offset, l.src_k].map(|v| v as u32);
    let buffers = [pos, &l.bias, c, l.weight.buffer(), l.weight.scales().unwrap_or(&l.bias), ids];
    let k = self.gpu.decoder().gemvs.get(&self.gpu.device, GemvOp::Embed, l.weight.kind());
    self.run(k, &buffers, &params, [l.k.div_ceil(256), rows, 1]);
  }

  /// Attention of one query per head, `q` `[heads · head_dim]`, over keys 0..n of an F16 cache of
  /// `cols` positions (see `pack`) into `o`, through `part` (`attend_len` floats). With `group`
  /// query heads per K/V head (grouped-query attention), the cache holds heads / group heads and
  /// query head h reads head h / group; 1 for one each.
  #[allow(clippy::too_many_arguments)]
  pub fn attend(
    &mut self,
    q: &Buffer,
    kv: &Buffer,
    part: &Buffer,
    o: &Buffer,
    n: usize,
    cols: usize,
    heads: usize,
    hd: usize,
    group: usize,
  ) {
    self.attend_rows(
      q,
      kv,
      (part, attend_len(n, heads, hd)),
      o,
      [n, cols],
      [1, 0],
      heads,
      hd,
      group,
    );
  }

  /// `attend` of `rows` rows of queries, `stride` floats apart, each over the keys up to its own
  /// position: the last over keys 0..n, the one before over 0..n − 1 and so on (causal). `o` gets
  /// `[rows][heads · head_dim]`; n ≥ rows. The rows go in groups whose scratch fits `part`, of
  /// `len` ≥ `attend_len(n, ..)` floats: all at once in `rows · attend_len(n, ..)`.
  #[allow(clippy::too_many_arguments)]
  pub fn attend_rows(
    &mut self,
    q: &Buffer,
    kv: &Buffer,
    (part, len): (&Buffer, usize),
    o: &Buffer,
    [n, cols]: [usize; 2],
    [rows, stride]: [usize; 2],
    heads: usize,
    hd: usize,
    group: usize,
  ) {
    self.attend_rows_at(q, kv, 0, (part, len), o, [n, cols], [rows, stride], heads, hd, group);
  }

  /// Like [`attend_rows`](Self::attend_rows), reading from `kv[kv_off..]` inside a contiguous
  /// multi-lane KV cache.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn attend_rows_at(
    &mut self,
    q: &Buffer,
    kv: &Buffer,
    kv_off: usize,
    (part, len): (&Buffer, usize),
    o: &Buffer,
    [n, cols]: [usize; 2],
    [rows, stride]: [usize; 2],
    heads: usize,
    hd: usize,
    group: usize,
  ) {
    let scale = (1.0 / (hd as f32).sqrt()).to_bits();
    let k = self.gpu.decoder();
    if rows >= 16
      && hd <= 128
      && hd.is_multiple_of(8)
      && let Some(fc) = &k.flash_causal
    {
      let pos = n - rows;
      let params = [
        rows as u32,
        pos as u32,
        cols as u32,
        stride as u32,
        heads as u32,
        hd as u32,
        group as u32,
        scale,
        kv_off as u32,
      ];
      self.run(fc, &[q, kv, o], &params, [rows.div_ceil(32), heads, 1]);
      return;
    }
    let per = (len / attend_len(n, heads, hd)).max(1);
    for first in (0..rows).step_by(per) {
      let r = per.min(rows - first);
      // The group's last row reads the keys up to its own position.
      let keys = n + first + r - rows;
      let [n, c, g, f, s, ko] = [keys, cols, group, first, stride, kv_off].map(|v| v as u32);
      let params = [n, hd as u32, scale, c, g, f, s, ko];
      self.run(&k.attend, &[q, kv, part, o], &params, [keys.div_ceil(ATTEND_KEYS), heads, r]);
      // With one part per head `attend` writes o.
      if keys > ATTEND_KEYS {
        self.run(&k.combine, &[part, o], &params, [heads, r, 1]);
      }
    }
  }

  /// Attention of one query row `row` of `q` (`stride` floats per row) over keys `0..n` of the
  /// F16 cache `kv` of `cols` positions, into row `row` of `o`, through `part`
  /// (`attend_len(n, heads, hd)` floats): [`attend_rows`](Self::attend_rows) for one lane of a
  /// batch, whose query and output row are explicit.
  #[cfg(test)]
  #[allow(clippy::too_many_arguments)]
  pub fn attend_lane(
    &mut self,
    q: &Buffer,
    row: usize,
    kv: &Buffer,
    kv_off: usize,
    part: &Buffer,
    o: &Buffer,
    n: usize,
    cols: usize,
    heads: usize,
    hd: usize,
    group: usize,
    stride: usize,
  ) {
    let scale = (1.0 / (hd as f32).sqrt()).to_bits();
    let k = self.gpu.decoder();
    let params = [
      n as u32,
      hd as u32,
      scale,
      cols as u32,
      group as u32,
      row as u32,
      stride as u32,
      kv_off as u32,
    ];
    self.run(&k.attend, &[q, kv, part, o], &params, [n.div_ceil(ATTEND_KEYS), heads, 1]);
    if n > ATTEND_KEYS {
      self.run(&k.combine, &[part, o], &params, [heads, 1, 1]);
    }
  }

  /// Packs `rows` rows of `x` from float `src` on, `stride` floats apart, each K then V of `d`
  /// floats, into the F16 cache `y` of `cols` positions at positions `col..`. The cache holds K
  /// transposed (pair i of position j at word i·cols + j), then V by position (word d/2·cols +
  /// j·d/2 + i).
  #[allow(clippy::too_many_arguments)]
  pub fn pack(
    &mut self,
    x: &Buffer,
    [src, stride]: [usize; 2],
    y: &Buffer,
    rows: usize,
    d: usize,
    [cols, col]: [usize; 2],
  ) {
    self.pack_at(x, [src, stride], y, 0, rows, d, [cols, col]);
  }

  /// Like [`pack`](Self::pack), writing to `y[kv_off..]` inside a contiguous multi-lane KV cache.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn pack_at(
    &mut self,
    x: &Buffer,
    [src, stride]: [usize; 2],
    y: &Buffer,
    kv_off: usize,
    rows: usize,
    d: usize,
    [cols, col]: [usize; 2],
  ) {
    let params = [rows, d, 0, cols, col, src, stride, kv_off].map(|v| v as u32);
    let size =
      if rows == 1 { [d.div_ceil(256), 1, 1] } else { [rows.div_ceil(16), d.div_ceil(16), 1] };
    self.run(&self.gpu.decoder().pack, &[x, y], &params, size);
  }

  /// Batched Q/K RMSNorm + NeoX RoPE (in place on `qkv`) and KV pack into `kv` (F16 or Q8_0),
  /// using per-lane `pos_buf[lane]` and compact `lane_map`. With `no_norm` (a model without learned
  /// Q/K head norms) the norms are skipped and the rope is interleaved: pairs `(2i, 2i + 1)` rotate
  /// instead of NeoX `(i, i + hd/2)`.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q3b_qkv_norm_pack(
    &mut self,
    qkv: &Buffer,
    w: &Buffer,
    rope: &Buffer,
    kv: KvCacheRef<'_>,
    pos_buf: &Buffer,
    batch: usize,
    [heads, kv_heads, hd, rope_dim]: [usize; 4],
    eps: f32,
    [cols, stride]: [usize; 2],
    rope_first: bool,
    no_norm: bool,
    lane_map: u32,
  ) {
    let mode = HeadNormMode::from_q3b(eps, rope_first, no_norm);
    let rope_param = (rope_dim as u32 & 0x3fffffff) | mode.q3b_flags();
    let params = [
      heads as u32,
      kv_heads as u32,
      hd as u32,
      mode.eps_bits(),
      cols as u32,
      stride as u32,
      lane_map,
      rope_param,
    ];
    let k = self.gpu.qwen3_batch();
    let grid = [heads + 2 * kv_heads, batch, 1];
    match kv {
      KvCacheRef::F16(data) => {
        self.run(&k.qkv_norm_pack_b, &[qkv, w, rope, data, pos_buf], &params, grid);
      }
      KvCacheRef::Q8 { data, scales } => {
        assert!(
          hd.is_multiple_of(32) && hd <= 128,
          "q3b_qkv_norm_pack with Q8_0 requires hd in {{32, 64, 96, 128}}"
        );
        self.run(&k.qkv_norm_pack_b_q8, &[qkv, w, rope, data, pos_buf, scales], &params, grid);
      }
    }
  }

  /// GQA-paired batched attention over contiguous `[lanes][cols][kv]` cache `kv` (F16 or Q8_0)
  /// using per-lane `pos_buf[phys]` and packed 4-bit `lane_map`
  /// (`phys = (lane_map >> 4*compact) & 0xf`).
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q3b_attend(
    &mut self,
    q: &Buffer,
    kv: KvCacheRef<'_>,
    part: &Buffer,
    o: &Buffer,
    pos_buf: &Buffer,
    batch: usize,
    max_n: usize,
    [cols, heads, kv_heads, hd, stride]: [usize; 5],
    lane_map: u32,
  ) {
    if matches!(kv, KvCacheRef::Q8 { .. }) {
      assert!(
        hd.is_multiple_of(32) && hd <= 128,
        "q3b_attend with Q8_0 requires hd in {{32, 64, 96, 128}}"
      );
    }
    let group = heads / kv_heads;
    let scale = (1.0 / (hd as f32).sqrt()).to_bits();
    // When `batch * kv_heads` already fills a 40-CU GPU, run `ceil(max_n / 256)` online-softmax
    // tiles per workgroup up to `8 * ATTEND_KEYS` (2048 keys, covering a full 60 s MOSS window)
    // so `parts == 1` (zero `combine_b` dispatches/barriers); beyond that use 4 tiles/wg.
    let tpw: usize = if max_n > ATTEND_KEYS && batch * kv_heads >= 40 {
      if max_n <= 8 * ATTEND_KEYS { max_n.div_ceil(ATTEND_KEYS) } else { 4 }
    } else {
      1
    };
    let part_keys = tpw * ATTEND_KEYS;
    let params = [
      max_n as u32,
      hd as u32,
      scale,
      cols as u32,
      group as u32,
      stride as u32,
      lane_map,
      (heads as u32) | ((tpw as u32) << 16),
    ];
    let k = self.gpu.qwen3_batch();
    let grid = [max_n.div_ceil(part_keys), kv_heads, batch];
    match kv {
      KvCacheRef::F16(data) => {
        self.run(&k.attend_b, &[q, data, part, o, pos_buf], &params, grid);
      }
      KvCacheRef::Q8 { data, scales } => {
        self.run(&k.attend_b_q8, &[q, data, part, o, pos_buf, scales], &params, grid);
      }
    }
    if max_n > part_keys {
      assert!(max_n <= part_keys * 256, "qwen3 combine_b supports at most 256 parts");
      self.run(&k.combine_b, &[part, o], &params, [heads, batch, 1]);
    }
  }

  /// Quantizes `rows` of F32 K and V from `qkv` into `lane`'s per-32-element Q8_0 KV cache
  /// (`kv` + F16 block `scales`) at positions `pos..pos + rows`.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q3b_pack_q8(
    &mut self,
    qkv: &Buffer,
    [src, stride]: [usize; 2],
    kv: &Buffer,
    scales: &Buffer,
    lane: usize,
    rows: usize,
    [cols, pos]: [usize; 2],
    [kv_heads, hd]: [usize; 2],
  ) {
    assert!(hd.is_multiple_of(32) && hd <= 128, "q3b_pack_q8 requires hd in {{32, 64, 96, 128}}");
    let sc_pairs = (hd / 32).div_ceil(2);
    let params = [
      rows as u32,
      kv_heads as u32,
      hd as u32,
      cols as u32,
      pos as u32,
      src as u32,
      stride as u32,
      lane as u32,
    ];
    self.run(
      &self.gpu.qwen3_batch().pack_q8_at,
      &[qkv, kv, scales],
      &params,
      [rows, 2 * kv_heads * sc_pairs, 1],
    );
  }

  /// Columns for a conv1d with `[kernel, stride, pad]` over `x` `[t][ch]`, rows of `ch · kernel`
  /// padded with zeros to a multiple of 32.
  pub fn im2col(&mut self, x: &Buffer, col: &Buffer, t: usize, ch: usize, conv: [usize; 3]) {
    let [kernel, stride, pad] = conv;
    let rows = (t + 2 * pad - kernel) / stride + 1;
    let params = [t, ch, 0, 0, kernel, 0, stride, pad].map(|v| v as u32);
    let width = (ch * kernel).next_multiple_of(32);
    self.run(&self.gpu.kernels.im2col, &[x, col], &params, [width.div_ceil(256), rows, 1]);
  }

  /// Conformer conv module between the pointwise convs: GLU, depthwise conv (odd `kernel`,
  /// centred) + bias, `norm`, SiLU. `h` is `[t][2·ch]`, `y` is `[t][ch]`.
  #[allow(clippy::too_many_arguments)]
  pub fn conv_glu(
    &mut self,
    h: &Buffer,
    dw: &Channels,
    kernel: usize,
    n: &Channels,
    norm: ConvNorm,
    y: &Buffer,
    t: usize,
    ch: usize,
  ) {
    let gpu = self.gpu;
    let buffers = [h, &dw.w, &dw.b, &n.w, &n.b, y];
    let layer_norm = (norm == ConvNorm::LayerNorm) as u32;
    let params = [t as u32, ch as u32, 0, 0, kernel as u32, layer_norm];
    match &gpu.fast.conv_glu {
      Some(k) => self.run(k, &buffers, &params, [t.div_ceil(4), 1, 1]),
      None => self.run(&gpu.kernels.conv_glu, &buffers, &params, [t, 1, 1]),
    }
  }

  /// Multi-head attention over `qk` `[t][q | k]` and `v` `[t][heads · head_dim]` into `o`, or
  /// without `v` over `qk` `[t][q | k | v]`. With relative positions `pos`, the projected positions
  /// `[pos_rows(t)][heads · head_dim]` (row r is position t + 15 − r), it is over `qk`
  /// `[t][q + u | k | v | q + v]` (no `v`): score (i, j) is then `((q + u)_i·k_j + (q + v)_i·pos[j
  /// − i + t + 15]) / √head_dim`. `s` holds `scores_len` floats. Apple's fast path reads rows of
  /// `qk` and `v` up to `t` rounded up to 64, which must be finite, and with heads of 4·(2k + 1)
  /// dims 4 floats past the last row of `v`.
  #[allow(clippy::too_many_arguments)]
  pub fn attention(
    &mut self,
    qk: &Buffer,
    v: Option<&Buffer>,
    pos: Option<&Buffer>,
    s: &Buffer,
    o: &Buffer,
    t: usize,
    heads: usize,
    head_dim: usize,
  ) {
    let ch = (heads * head_dim) as u32;
    // attention.wgsl's params: stride, v_stride, v_offset and relative after t, ch, head_dim and
    // the scale.
    let (v, [a, b, c, d]) = match (v, pos) {
      (Some(v), _) => (v, [2 * ch, ch, 0, 0]),
      (None, None) => (qk, [3 * ch, 3 * ch, 2 * ch, 0]),
      (None, Some(_)) => (qk, [4 * ch, 4 * ch, 2 * ch, 1]),
    };
    let scale = (1.0 / (head_dim as f32).sqrt()).to_bits();
    let params = [t as u32, ch, head_dim as u32, scale, a, b, c, d];
    let pos = pos.unwrap_or(qk);
    if let Some((tier, k)) = self.gpu.flash(head_dim, d == 1) {
      let buffers: &[&Buffer] = if d == 1 { &[qk, v, pos, o] } else { &[qk, v, o] };
      let blocks = if d == 1 { 1 } else { head_dim.div_ceil(64) };
      let size = [t.div_ceil(tier.queries(d == 1)), heads, blocks];
      return self.run(k, buffers, &params[..7 + d as usize], size);
    }
    let (k, tiles) = (&self.gpu.kernels, t.div_ceil(16));
    if Gpu::portable_flash(head_dim, d == 1) {
      let (k, buffers) = if d == 1 { (&k.relative, [qk, pos, o]) } else { (&k.flash, [qk, v, o]) };
      return self.run(k, &buffers, &params[..7], [t.div_ceil(32), heads, 1]);
    }
    self.run(&k.scores, &[qk, pos, s], &params, [tiles, tiles, heads]);
    self.run(&k.softmax, &[s], &params[..1], [t, heads, 1]);
    self.run(&k.values, &[s, v, o], &params, [tiles, heads, 1]);
  }

  /// Self-attention of `chunks` independent sequences of `t` frames stacked in `qk`
  /// `[chunks*t][3*ch]` into `o` `[chunks*t][ch]`. Requires `gpu.supports_batched_attention`.
  pub fn attention_batched(
    &mut self,
    qk: &Buffer,
    o: &Buffer,
    t: usize,
    chunks: usize,
    heads: usize,
    head_dim: usize,
  ) {
    let ch = (heads * head_dim) as u32;
    let scale = (1.0 / (head_dim as f32).sqrt()).to_bits();
    let params = [t as u32, ch, head_dim as u32, scale, 3 * ch, 3 * ch, 2 * ch];
    let (tier, k) =
      self.gpu.flash(head_dim, false).expect("attention_batched requires Subgroup flash");
    self.run(k, &[qk, qk, o], &params, [t.div_ceil(tier.queries(false)), heads, chunks]);
  }

  /// Depthwise 3×3 conv, stride 2, padding 1, + bias (weight `[9][ch]`) over the image
  /// `[t][f][ch]` into output rows t0..t0 + rows of `y` `[⌈t/2⌉][⌈f/2⌉][ch]`; `x` holds the
  /// image's rows from 2·t0 − 1 on. With `first` the image is ReLU(`first` + bias), or SiLU with
  /// its `true`, a 3×3 stride-2 conv from the one-channel image `x` `[t][f]` to ch channels that
  /// is never stored, and `y` gets `rows` rows of `[⌈f/4⌉][ch]`, the output rows from 2·t0 − 1 on,
  /// those from ⌈t/4⌉ on zero.
  #[allow(clippy::too_many_arguments)]
  pub fn depthwise(
    &mut self,
    x: &Buffer,
    first: Option<(&Channels, bool)>,
    dw: &Channels,
    y: &Buffer,
    image: [usize; 3],
    t0: usize,
    rows: usize,
  ) {
    let k = &self.gpu.kernels;
    let [t, f, ch] = image.map(|v| v as u32);
    match first {
      None => {
        let params = [t, f, ch, t0 as u32];
        self.run(&k.depthwise, &[x, &dw.w, &dw.b, y], &params, [half(image[1]), rows, 1])
      }
      Some((c, silu)) => {
        let params = [t, f, ch, t0 as u32, silu as u32];
        let buffers = [x, &dw.w, &dw.b, y, &c.w, &c.b];
        self.run(&k.first_depthwise, &buffers, &params, [half(half(image[1])), rows, 1]);
      }
    }
  }

  /// Rotary embedding in place over `rows` rows `[q | k | v]` of `heads` heads of `hd`, at
  /// positions `pos..`: in q's and k's heads, for 2i < `rot`, the pairs (2i, 2i + 1) rotate, or
  /// with `neox` the pairs (i, i + `rot` / 2). The table holds per position `rot` / 2 cosines, then
  /// as many sines.
  pub fn rope(
    &mut self,
    table: &Buffer,
    qkv: &Buffer,
    rows: usize,
    pos: usize,
    shape: [usize; 3],
    neox: bool,
  ) {
    let [heads, hd, rot] = shape;
    let params =
      [rows, 3 * heads * hd, hd, 0, rot, neox as usize, 2 * heads, pos].map(|v| v as u32);
    let size = [(heads * rot).div_ceil(256), rows, 1];
    self.run(&self.gpu.kernels.rope, &[table, qkv], &params, size);
  }

  /// GroupNorm with one group, in place over `x` `[t][ch]`: normalized over all its values, then
  /// times `n.w` and plus `n.b` per channel.
  pub fn group_norm(&mut self, x: &Buffer, n: &Channels, t: usize, ch: usize, eps: f32) {
    let params = [t as u32, ch as u32, 0, eps.to_bits()];
    self.run(&self.gpu.kernels.group_norm, &[x, &n.w, &n.b], &params, [1, 1, 1]);
  }

  /// SwiGLU in place over one row `h` `[x | gate]` of 2·`ch`: `h[..ch]` = SiLU(gate) · x.
  pub fn swiglu(&mut self, h: &Buffer, ch: usize) {
    self.run(&self.gpu.kernels.swiglu, &[h], &[0, ch as u32], [ch.div_ceil(256), 1, 1]);
  }

  /// ReLU in place over `x[..n]`.
  pub fn relu(&mut self, x: &Buffer, n: usize) {
    self.run(&self.gpu.kernels.relu, &[x], &[n as u32], [n.div_ceil(256), 1, 1]);
  }

  /// The index of the largest of `x[..n]` (the lowest on a tie), as the bits of `out[i]`.
  pub fn argmax(&mut self, x: &Buffer, (out, i): (&Buffer, usize), n: usize) {
    self.argmax_at(x, 0, (out, i), n);
  }

  /// [`argmax`](Self::argmax) of `x[offset..offset + n]`, a batch's lane of logits.
  pub fn argmax_at(&mut self, x: &Buffer, offset: usize, (out, i): (&Buffer, usize), n: usize) {
    if n > 4096 {
      let part = &self.gpu.argmax_part;
      let params = [n as u32, 0, offset as u32];
      self.run(&self.gpu.kernels.argmax_part, &[x, part], &params, [64, 1, 1]);
      self.run(&self.gpu.kernels.argmax_merge, &[part, out], &[0, i as u32], [1, 1, 1]);
    } else {
      let params = [n as u32, i as u32, offset as u32];
      self.run(&self.gpu.kernels.argmax, &[x, out], &params, [1, 1, 1]);
    }
  }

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
    self.run(&self.gpu.zap().im2col2d, &[x, col], &params, size);
    [to, fo]
  }

  /// The causal depthwise 3×3 conv of GigaAM's ConvNeXt block (2 frames before, 1 band each
  /// side) + bias over `x` `[t][f][ch]` into `y`; `dw` holds the taps `[ch][3][3]`.
  pub fn dw2d(&mut self, x: &Buffer, dw: &Channels, y: &Buffer, [t, f, ch]: [usize; 3]) {
    let params = [t, f, ch].map(|v| v as u32);
    self.run(&self.gpu.zap().dw2d, &[x, &dw.w, &dw.b, y], &params, [(f * ch).div_ceil(256), t, 1]);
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
      self.run(&self.gpu.zap().rms_norm_row, &[x, &n.w, y], &params, [rows, 1, 1]);
      return;
    }
    let c = copy.unwrap_or(&self.gpu.spare);
    self.run(&self.gpu.zap().rms_norm, &[x, &n.w, y, c], &params, [rows, 1, 1]);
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
    self.run(&self.gpu.zap().mix_norm, &[x, y, &n.w, &n.b, bypass], &params, [rows, 1, 1]);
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
    self.run(&self.gpu.zap().gate, &[x, g, o], &params, [cols.div_ceil(256), rows, 1]);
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
    self.run(&self.gpu.zap().col_mean, &[a, &w.w, m], &params, [cols.div_ceil(64), 1, 1]);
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
    self.run(&self.gpu.zap().conv, &[a, &dw.w, &dw.b, m, z], &params, [ch.div_ceil(256), t, 1]);
  }

  /// `x = s1 · h`, then `h = s0 · h`, over `n` floats.
  pub fn scale2(&mut self, h: &Buffer, x: &Buffer, n: usize, s0: f32, s1: f32) {
    let params = [n as u32, s0.to_bits(), s1.to_bits()];
    let groups = n.div_ceil(256);
    let size = [groups.min(65535), groups.div_ceil(65535), 1];
    self.run(&self.gpu.zap().scale2, &[h, x], &params, size);
  }

  /// Zeros `x[start..start + n]`.
  pub fn zero(&mut self, x: &Buffer, start: usize, n: usize) {
    let params = [start as u32, n as u32];
    self.run(&self.gpu.zap().zero, &[x], &params, [n.div_ceil(256).max(1), 1, 1]);
  }

  /// `o[r][i] = gelu(a[r][i]) · b[r · stride + off + i]` for `rows` rows of `n` columns.
  pub(crate) fn g4_gelu_mul(
    &mut self,
    a: &Buffer,
    b: &Buffer,
    o: &Buffer,
    (rows, n): (usize, usize),
    (stride, off): (usize, usize),
  ) {
    let p = [n as u32, stride as u32, off as u32, 0, 0, 0, 0, 0];
    self.run(&self.gpu.gemma4().gelu_mul, &[a, b, o], &p, [n.div_ceil(256), rows, 1]);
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
    let p = [n as u32, tok_scale.to_bits(), scale.to_bits(), 0, 0, 0, 0, 0];
    let groups = n.div_ceil(256);
    let size = [groups.min(65535), groups.div_ceil(65535), 1];
    self.run(&self.gpu.gemma4().ple, &[ctx, tok, o], &p, size);
  }

  /// `dst = (x + scale · rms_norm(out, n))` over `rows` rows of `cols` floats, the residual add
  /// after a post-norm with an optional output scale.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn g4_rms_add_scale(
    &mut self,
    out: &Buffer,
    n: &Channels,
    x: &Buffer,
    dst: &Buffer,
    rows: usize,
    cols: usize,
    eps: f32,
    scale: f32,
  ) {
    let p = [cols as u32, rows as u32, scale.to_bits(), eps.to_bits(), 0, 0, 0, 0];
    self.run(&self.gpu.gemma4().rms_add_scale, &[out, &n.w, x, dst], &p, [rows, 1, 1]);
  }

  /// Packs `rows` f32 rows of `src` (`len` floats each) as F16 pairs into `dst` from row `at`:
  /// the packed K/V cache, two halves per word.
  pub(crate) fn g4_pack(&mut self, src: &Buffer, dst: &Buffer, len: usize, rows: usize, at: usize) {
    let pairs = len / 2;
    let p = [pairs as u32, len as u32, at as u32, 0, 0, 0, 0, 0];
    self.run(&self.gpu.gemma4().pack, &[src, dst], &p, [pairs.div_ceil(256), rows, 1]);
  }

  /// Causal attention of `rows` query rows over the F16-packed caches `k` and `v` of `cols`
  /// positions, `window` keys at most (0: all), one workgroup per (head, row); row `r` sits at
  /// position `pos + r`.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn g4_attend(
    &mut self,
    q: &Buffer,
    k: &Buffer,
    v: &Buffer,
    o: &Buffer,
    [heads, kv_heads, hd]: [usize; 3],
    cols: usize,
    pos: usize,
    window: usize,
    rows: usize,
  ) {
    assert!(hd <= G4_MAX_HEAD, "g4_attend_rows supports head_dim <= {G4_MAX_HEAD}, got {hd}");
    let p =
      [hd as u32, heads as u32, kv_heads as u32, cols as u32, pos as u32, window as u32, 0, 0];
    self.run(&self.gpu.gemma4().attend, &[q, k, v, o], &p, [heads, rows, 1]);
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
    self.run(&self.gpu.zap().rope, &[table, x], &params, [(heads * hd / 2).div_ceil(256), rows, 1]);
  }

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
    self.run(&self.gpu.cohere().head_norm, &[x, w, table], &params, [heads, rows, 1]);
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
      &self.gpu.cohere().qkv_norm_pack,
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
      &self.gpu.cohere().qkv_norm_pack,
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
    let k = &self.gpu.cohere().swiglu_rows;
    self.run(k, &[h, y], &[ch as u32, interleaved as u32], [ch.div_ceil(256), rows, 1]);
  }

  /// `x` `[t][f][ch]` to `y` `[t][ch · f]` from row `row` on, channel-major.
  pub fn flatten(&mut self, x: &Buffer, (y, row): (&Buffer, usize), t: usize, f: usize, ch: usize) {
    let k = &self.gpu.kernels.flatten;
    self.run(k, &[x, y], &[t, f, ch, row].map(|v| v as u32), [t, 1, 1]);
  }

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
      &self.gpu.qwen35().conv_silu,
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
      &self.gpu.qwen35().gdn_prep,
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
      &self.gpu.qwen35().gdn_recur,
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
    self.run(&self.gpu.qwen35().norm_gated, &[x, qkvz, weight], &params, [num_v_heads, rows, 1]);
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
      &self.gpu.qwen35().attn_prep,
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
      let k = self.gpu.qwen35();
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
      &self.gpu.qwen35().copy_u32,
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
      &self.gpu.qwen35().conv_silu_b,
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
      &self.gpu.qwen35().gdn_recur_b,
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
      &self.gpu.qwen35().attn_prep_b,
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
    let k = self.gpu.qwen35();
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
    let k = self.gpu.qwen35();
    let p_part = [n as u32, stride as u32, active_mask, parts as u32, 0, 0, 0, 0];
    self.run(&k.argmax_b_part, &[x, scratch], &p_part, [parts, batch, 1]);
    let p_merge = [out_off as u32, active_mask, parts as u32, 0, 0, 0, 0, 0];
    self.run(&k.argmax_b_merge, &[scratch, out], &p_merge, [batch, 1, 1]);
  }

  /// Increments `pos_buf[lane]` by 1 for every active lane (`active_mask` bit `lane`).
  pub(crate) fn q35_inc_pos(&mut self, pos_buf: &Buffer, batch: usize, active_mask: u32) {
    let params = [batch as u32, active_mask, 0, 0, 0, 0, 0, 0];
    self.run(&self.gpu.qwen35().inc_pos, &[pos_buf], &params, [1, 1, 1]);
  }

  /// GeGLU over `rows` rows of `ch`: `out = gelu(gate) · up`, in place when `out` is `up`.
  pub(crate) fn g3_geglu(
    &mut self,
    up: &Buffer,
    gate: &Buffer,
    out: &Buffer,
    rows: usize,
    ch: usize,
  ) {
    let params = [ch as u32, 0, 0, 0, 0, 0, 0, 0];
    self.run(&self.gpu.gemma3().geglu, &[up, gate, out], &params, [ch.div_ceil(256), rows, 1]);
  }

  /// `x[offset..] += RMSNorm(t, w, eps)` over `rows` rows of `cols`, in place on `x`.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn g3_rms_add(
    &mut self,
    x: &Buffer,
    t: &Buffer,
    w: &Channels,
    rows: usize,
    cols: usize,
    offset: usize,
    eps: f32,
  ) {
    let params = [cols as u32, offset as u32, eps.to_bits(), 0, 0, 0, 0, 0];
    self.run(&self.gpu.gemma3().rms_add, &[x, t, &w.w], &params, [rows, 1, 1]);
  }

  /// `x[offset..offset + n] *= s`.
  pub(crate) fn g3_scale(&mut self, x: &Buffer, offset: usize, n: usize, s: f32) {
    let params = [n as u32, s.to_bits(), offset as u32, 0, 0, 0, 0, 0];
    self.run(&self.gpu.gemma3().scale, &[x], &params, [n.div_ceil(256).min(65535), 1, 1]);
  }

  /// Packs `rows` rows of K and V into the F16 cache at positions `pos..`, K then V by position.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn g3_kv_pack(
    &mut self,
    k: &Buffer,
    v: &Buffer,
    cache: &Buffer,
    rows: usize,
    pos: usize,
    kv_heads: usize,
    hd: usize,
    cols: usize,
  ) {
    let params = [kv_heads as u32, hd as u32, cols as u32, pos as u32, 0, 0, 0, 0];
    self.run(&self.gpu.gemma3().kv_pack, &[k, v, cache], &params, [kv_heads, rows, 1]);
  }

  /// Causal GQA attention of `rows` query rows over the F16 cache, each row over at most the
  /// last `window` keys (every key when 0), through `part` (`attend_len` floats).
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn g3_attend(
    &mut self,
    q: &Buffer,
    kv: &Buffer,
    (part, len): (&Buffer, usize),
    o: &Buffer,
    [n, cols]: [usize; 2],
    [rows, stride]: [usize; 2],
    [heads, hd, group]: [usize; 3],
    window: usize,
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
        first as u32,
        stride as u32,
        window as u32,
      ];
      let k = self.gpu.gemma3();
      self.run(&k.attend, &[q, kv, part, o], &params, [keys.div_ceil(ATTEND_KEYS), heads, r]);
      if keys > ATTEND_KEYS {
        self.run(&k.combine, &[part, o], &params, [heads, r, 1]);
      }
    }
  }

  /// [`g3_attend`](Self::g3_attend) of one row `lane` of a batch's queries: `q` rows `stride`
  /// floats apart, over the cache `kv`, at `n` keys, into row `lane` of `o`.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn g3_attend_lane(
    &mut self,
    q: &Buffer,
    kv: &Buffer,
    part: &Buffer,
    o: &Buffer,
    [n, cols]: [usize; 2],
    [lane, stride]: [usize; 2],
    [heads, hd, group]: [usize; 3],
    window: usize,
  ) {
    let scale = (1.0 / (hd as f32).sqrt()).to_bits();
    let params = [
      n as u32,
      hd as u32,
      scale,
      cols as u32,
      group as u32,
      lane as u32,
      stride as u32,
      window as u32,
    ];
    let k = self.gpu.gemma3();
    self.run(&k.attend, &[q, kv, part, o], &params, [n.div_ceil(ATTEND_KEYS), heads, 1]);
    if n > ATTEND_KEYS {
      self.run(&k.combine, &[part, o], &params, [heads, 1, 1]);
    }
  }
}
