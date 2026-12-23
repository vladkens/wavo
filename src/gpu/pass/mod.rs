// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use std::mem::MaybeUninit;

use wgpu::BindGroup;

use super::pipelines::{BatchCap, GemvOp};
use super::tiers::{MatrixSize, MetalGemm};
use super::{
  ATTEND_KEYS, Buffer, Channels, ConvNorm, DeviceKind, Epilogue, Gpu, GroupKeyRef, Groups, Kernels,
  Linear, Pipeline, SIMD_WEIGHTS, StackedLinear, attend_len, half,
};

mod cohere;
mod gemma3;
mod gemma4;
mod qwen35;
mod qwen3_batch;
mod zap;

pub(super) use cohere::Cohere;
pub(super) use gemma3::Gemma3;
pub(super) use gemma4::Gemma4;
pub(crate) use qwen3_batch::KvCacheRef;
pub(super) use qwen3_batch::Qwen3Batch;
pub(super) use qwen35::Qwen35;
pub(super) use zap::Zap;

/// Packs strictly increasing physical lanes (`0..32`) into a 32-bit active-lane mask decoded by
/// `lane_phys(map, lane)` in WGSL: compact row `i` maps to the `i`-th set bit.
pub(crate) fn pack_lane_mask(active_lanes: &[usize]) -> u32 {
  assert!(active_lanes.len() <= 32, "at most 32 active lanes, got {}", active_lanes.len());
  let mut map = 0u32;
  let mut prev = 0usize;
  for (ci, &phys) in active_lanes.iter().enumerate() {
    assert!(
      phys < 32 && (ci == 0 || prev < phys),
      "active lanes must be increasing and below 32, got {active_lanes:?}"
    );
    map |= 1u32 << phys;
    prev = phys;
  }
  map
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
  /// Address of the last pipeline bound on the active compute pass (reset whenever a new pass
  /// begins). Every pipeline a dispatch uses outlives the pass -- it lives in the `Gpu` or in a
  /// caller scope around the `Pass` -- so comparing addresses skips `set_pipeline` without a
  /// reference-count clone, and two live pipelines never share one.
  last_pipeline: Option<*const Pipeline>,
  /// The call's number and the submissions marked so far (see `Gpu::marks`).
  call: u32,
  marked: u32,
  /// The last submission `flush` made.
  queued: Option<wgpu::SubmissionIndex>,
}

/// What multi-head attention reads besides `qk`.
pub(crate) enum AttentionInput<'a> {
  /// A separate value projection `v` `[t][heads · head_dim]`; `qk` is `[t][q | k]`.
  Split(&'a Buffer),
  /// `qk` `[t][q | k | v]`: its third part is the value.
  Packed,
  /// Relative positions `pos` `[pos_rows(t)][heads · head_dim]`; `qk` is
  /// `[t][q + u | k | v | q + v]`.
  Relative(&'a Buffer),
}

impl<'a> Pass<'a> {
  pub(super) fn new(gpu: &'a Gpu, groups: &'a mut Groups, call: u32) -> Self {
    let (encoder, pass) = gpu.begin();
    Self {
      gpu,
      encoder,
      pass: Some(pass),
      groups,
      last_pipeline: None,
      call,
      marked: 0,
      queued: None,
    }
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
    self.last_pipeline = None;
    let done = std::mem::replace(&mut self.encoder, encoder);
    let index = self.gpu.queue.submit([done.finish()]);
    if let Some(previous) = self.queued.replace(index) {
      let wait = wgpu::PollType::Wait { submission_index: Some(previous), timeout: None };
      let _ = self.gpu.device.poll(wait);
    }
  }

  /// Marks the work recorded since the last mark done, once `after` is written.
  /// Cached in `groups` by `(pipeline, buffers)` like every other dispatch.
  pub(super) fn mark(&mut self, after: &Buffer) {
    let gpu = self.gpu;
    self.run(&gpu.kernels.mark, &[after, &gpu.marks], &[self.marked, self.call], [1, 1, 1]);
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
    self.last_pipeline = None;
  }

  /// Dispatches `kernel` with `buffers` bound in order and `params` as immediates.
  pub(super) fn run(
    &mut self,
    kernel: &Pipeline,
    buffers: &[&Buffer],
    params: &[u32],
    size: [usize; 3],
  ) {
    self.run_with(kernel, None, buffers, params, size);
  }

  /// Like [`Self::run`], keying the cached `BindGroup` on a shared explicit `BindGroupLayout`
  /// so compatible pipelines reuse the same `BindGroup` across transitions.
  pub(super) fn run_shared(
    &mut self,
    kernel: &Pipeline,
    layout: &wgpu::BindGroupLayout,
    buffers: &[&Buffer],
    params: &[u32],
    size: [usize; 3],
  ) {
    self.run_with(kernel, Some(layout), buffers, params, size);
  }

  fn run_with(
    &mut self,
    kernel: &Pipeline,
    shared: Option<&wgpu::BindGroupLayout>,
    buffers: &[&Buffer],
    params: &[u32],
    size: [usize; 3],
  ) {
    let key = match shared {
      Some(l) => GroupKeyRef::Shared(l),
      None => GroupKeyRef::Pipeline(kernel),
    };
    let group = if let Some(bg) = self.groups.get(key, buffers) {
      bg
    } else {
      let bg = match shared {
        Some(l) => self.bind_group_with_layout(l, buffers),
        None => self.bind_group(kernel, buffers),
      };
      self.groups.insert(key.into_owned(), buffers, bg)
    };
    let ptr = std::ptr::from_ref(kernel);
    let set_pipe = self.last_pipeline != Some(ptr);
    if set_pipe {
      self.last_pipeline = Some(ptr);
    }
    Self::dispatch(self.pass.as_mut().unwrap(), kernel, set_pipe, group, params, size);
  }

  fn bind_group(&self, kernel: &Pipeline, buffers: &[&Buffer]) -> BindGroup {
    let layout = kernel.get_bind_group_layout(0);
    self.bind_group_with_layout(&layout, buffers)
  }

  fn bind_group_with_layout(
    &self,
    layout: &wgpu::BindGroupLayout,
    buffers: &[&Buffer],
  ) -> BindGroup {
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
      let desc = wgpu::BindGroupDescriptor { label: None, layout, entries };
      self.gpu.device.create_bind_group(&desc)
    } else {
      let entries: Vec<_> = buffers.iter().enumerate().map(|(i, b)| entry(i, b)).collect();
      let desc = wgpu::BindGroupDescriptor { label: None, layout, entries: &entries };
      self.gpu.device.create_bind_group(&desc)
    }
  }

  fn dispatch(
    pass: &mut wgpu::ComputePass<'_>,
    kernel: &Pipeline,
    set_pipe: bool,
    group: &BindGroup,
    params: &[u32],
    [x, y, z]: [usize; 3],
  ) {
    if set_pipe {
      pass.set_pipeline(kernel);
    }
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
      Some(MetalGemm::Simd(k)) if SIMD_WEIGHTS.contains(&l.weight.kind()) => {
        let buffers = [a, &l.bias, c, weight, scales];
        let size = [m.div_ceil(32), l.n / 64, 1];
        return self.run(k.get(l.weight.kind()), &buffers, &params, size);
      }
      // `gemm_simd.metal` reads only F32, F16 and Q8_0: packed weights take the path below.
      Some(MetalGemm::Simd(_)) | None => {}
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
      self.run_shared(k, dec.gemvs.shared_layout(), &buffers, &params, [l.cols, 1, 1]);
    } else {
      let k = dec.gemvs.get(&self.gpu.device, GemvOp::Plain, l.weight.kind());
      self.run_shared(k, dec.gemvs.shared_layout(), &buffers, &params, [l.cols / 8, 1, 1]);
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
      self.run_shared(k, dec.gemvs.shared_layout(), buffers, &params, [gx, gy, 1]);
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
      self.run_shared(k, dec.gemvs.shared_layout(), &buffers, &params, [l.cols / 2, 1, 1]);
    } else {
      let k = dec.gemvs.get(&self.gpu.device, GemvOp::WideRms, l.weight.kind());
      self.run_shared(k, dec.gemvs.shared_layout(), &buffers, &params, [l.cols, 1, 1]);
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

  /// Multi-head attention over `qk` into `o`, the input saying where the value and positions
  /// come from: [`AttentionInput::Split`] reads `v` `[t][heads · head_dim]` beside `qk`
  /// `[t][q | k]`, [`AttentionInput::Packed`] reads all three from `qk` `[t][q | k | v]`, and
  /// [`AttentionInput::Relative`] reads positions `[pos_rows(t)][heads · head_dim]` (row r is
  /// position t + 15 − r) over `qk` `[t][q + u | k | v | q + v]`: score (i, j) is then
  /// `((q + u)_i·k_j + (q + v)_i·pos[j − i + t + 15]) / √head_dim`. `s` holds `scores_len` floats.
  /// Apple's fast path reads rows of `qk` and `v` up to `t` rounded up to 64, which must be
  /// finite, and with heads of 4·(2k + 1) dims 4 floats past the last row of `v`.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn attention(
    &mut self,
    qk: &Buffer,
    input: AttentionInput<'_>,
    s: &Buffer,
    o: &Buffer,
    t: usize,
    heads: usize,
    head_dim: usize,
  ) {
    let ch = (heads * head_dim) as u32;
    // attention.wgsl's params: stride, v_stride, v_offset and relative after t, ch, head_dim and
    // the scale.
    let (v, pos, [a, b, c, d]) = match input {
      AttentionInput::Split(v) => (v, qk, [2 * ch, ch, 0, 0]),
      AttentionInput::Packed => (qk, qk, [3 * ch, 3 * ch, 2 * ch, 0]),
      AttentionInput::Relative(pos) => (qk, pos, [4 * ch, 4 * ch, 2 * ch, 1]),
    };
    let scale = (1.0 / (head_dim as f32).sqrt()).to_bits();
    let params = [t as u32, ch, head_dim as u32, scale, a, b, c, d];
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

  /// [`AttentionInput`] for a separate value projection `v`.
  pub(crate) fn attention_split(v: &Buffer) -> AttentionInput<'_> {
    AttentionInput::Split(v)
  }

  /// [`AttentionInput`] for a `qk` that packs the value.
  pub(crate) fn attention_packed() -> AttentionInput<'static> {
    AttentionInput::Packed
  }

  /// [`AttentionInput`] for relative positions `pos`.
  pub(crate) fn attention_relative(pos: &Buffer) -> AttentionInput<'_> {
    AttentionInput::Relative(pos)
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

  /// `x` `[t][f][ch]` to `y` `[t][ch · f]` from row `row` on, channel-major.
  pub fn flatten(&mut self, x: &Buffer, (y, row): (&Buffer, usize), t: usize, f: usize, ch: usize) {
    let k = &self.gpu.kernels.flatten;
    self.run(k, &[x, y], &[t, f, ch, row].map(|v| v as u32), [t, 1, 1]);
  }
}
