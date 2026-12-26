// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use std::mem::MaybeUninit;

use wgpu::BindGroup;

use super::kernel::{Abi, ActiveOp, Interface, Kernel, Slots};
use super::tiers::{AttentionTier, FastTier, MetalGemm};
use super::{
  ATTEND_KEYS, Buffer, Channels, ConvNorm, DeviceKind, Epilogue, Gpu, GroupKeyRef, Groups, Kernels,
  Linear, Pipeline, RejectionReason, SIMD_WEIGHTS, StackedLinear, attend_len, kernels,
};

mod cohere;
mod gemma3;
mod gemma4;
mod qwen35;
mod qwen3_batch;
mod tiger;
mod zap;

pub(crate) use cohere::{QkNormArgs, QkvNormPackArgs};
pub(crate) use gemma3::{G3AttendArgs, G3KvPackArgs, G3RmsAddArgs};
pub(crate) use gemma4::{G4AttendArgs, G4HeadNormArgs, G4RmsAddArgs};
pub(crate) use qwen3_batch::{KvCacheRef, Q3bAttendArgs, Q3bPackQ8Args, Q3bQkvArgs};
pub(crate) use qwen35::{
  Q35ArgmaxArgs, Q35AttendArgs, Q35AttnPrepArgs, Q35AttnPrepAt, Q35BatchLanes, Q35ConvArgs,
  Q35ConvAt, Q35GdnArgs, Q35GdnAt, Q35LaneMask, Q35LaneSlice,
};
pub(crate) use tiger::{
  TigerAvgPoolArgs, TigerConvDims, TigerDwConvArgs, TigerGlobLnArgs, TigerImsArgs, TigerLnResDims,
  TigerPackDims, TigerQkvPostArgs, TigerScatterCtxArgs, TigerTransposeDims, tiger_linear_view,
};
pub(crate) use zap::{Im2col2dArgs, MixNormArgs, RmsNormArgs, ZapConvArgs};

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

/// Dispatch specification for a compact kernel that spills overflowing workgroups to an indirect
/// exact fallback pass and resets the indirect args afterward.
pub(super) struct OverflowDispatch<'a> {
  pub(super) main: &'a Pipeline,
  pub(super) main_bgl: &'a wgpu::BindGroupLayout,
  pub(super) exact: &'a Pipeline,
  pub(super) exact_bgl: &'a wgpu::BindGroupLayout,
  pub(super) buffers: [&'a Buffer; 5],
  pub(super) guard: &'a super::tiers::OverflowGuard,
  pub(super) params: &'a kernels::GemmCompactParams,
  pub(super) grid: [usize; 3],
}

struct GemvBatchArgs {
  m: usize,
  out_n: usize,
  wgs: usize,
  mode: u32,
  alpha: f32,
}

/// Row strides, destination column offset, and shape for [`Pass::copy_cols`].
#[derive(Clone, Copy)]
pub(crate) struct CopyColsArgs {
  pub src_stride: usize,
  pub dst_stride: usize,
  pub dst_off: usize,
  pub cols: usize,
  pub rows: usize,
}

/// Destination buffer, split-projection scratch buffer, row stride, and row count shared by
/// [`Pass::gemm_stacked`], `Pass::gemv_batch_stacked`, and [`Pass::gemv_batch_rms_stacked`].
#[derive(Clone, Copy)]
pub(crate) struct StackedOut<'a> {
  pub dst: &'a Buffer,
  pub scratch: &'a Buffer,
  pub stride: usize,
  pub rows: usize,
}

/// RMSNorm epsilon and fused SwiGLU flag shared by [`Pass::gemv_rms`] and
/// [`Pass::gemv_batch_rms`].
#[derive(Clone, Copy)]
pub(crate) struct GemvRmsArgs {
  pub eps: f32,
  pub swiglu: bool,
}

/// Cache and head shape shared by [`Pass::attend`], [`Pass::attend_rows`],
/// [`Pass::attend_rows_at`], and `Pass::attend_lane`.
#[derive(Clone, Copy)]
pub(crate) struct AttendArgs {
  /// `[n, cols]`: active keys and cache capacity in positions.
  pub cache: [usize; 2],
  /// `[heads, head_dim, group]`: query heads, head dimension, and query heads per K/V head.
  pub heads: [usize; 3],
}

/// Source slice, row count, K/V width, and destination cache coordinates for [`Pass::pack`] and
/// [`Pass::pack_at`].
#[derive(Clone, Copy)]
pub(crate) struct PackArgs {
  /// `[src, stride]`: start element and row stride in `x`.
  pub src: [usize; 2],
  pub rows: usize,
  /// K (and V) width in floats.
  pub d: usize,
  /// `[cols, col]`: cache capacity in positions and first position to write.
  pub cache: [usize; 2],
}

/// Kernel width, normalization kind, and `[t, ch]` shape for [`Pass::conv_glu`].
#[derive(Clone, Copy)]
pub(crate) struct ConvGluArgs {
  pub kernel: usize,
  pub norm: ConvNorm,
  pub t: usize,
  pub ch: usize,
}

/// Sequence length and head shape for [`Pass::attention`].
#[derive(Clone, Copy)]
pub(crate) struct AttentionArgs {
  pub t: usize,
  pub heads: usize,
  pub head_dim: usize,
}

/// Input image dimensions and output row slice for [`Pass::depthwise`].
#[derive(Clone, Copy)]
pub(crate) struct DepthwiseArgs {
  /// `[t, f, ch]`.
  pub image: [usize; 3],
  pub t0: usize,
  pub rows: usize,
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
      || self.gpu.fast.tier == Some(FastTier::Matrix8)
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
    let ops = &self.gpu.kernels.ops;
    self.run_portable(
      kernels::MarkKernel,
      &ops.mark_abi,
      &ops.mark,
      &kernels::MarkBind { mk_after: after, mk_marks: &self.gpu.marks },
      &kernels::MarkParams { slot: self.marked, call: self.call },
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
    self.pass = Some(
      self.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default()).forget_lifetime(),
    );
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

  /// Dispatches a typed [`Kernel`] through its shared [`Abi`] layout and lazy [`Slots`].
  pub(super) fn run_typed<K: Kernel>(
    &mut self,
    _: K,
    abi: &Abi<K::Abi>,
    slots: &Slots<K>,
    variant: K::Axis,
    bind: &<K::Abi as Interface>::Bind<'_>,
    params: &<K::Abi as Interface>::Params,
  ) -> std::result::Result<(), RejectionReason> {
    let pipe = slots.get(&self.gpu.device, &abi.layout, variant).map_err(Clone::clone)?;
    let bytes = bytemuck::bytes_of(params);
    let grid = K::grid(params);
    K::Abi::with_buffers(bind, |buffers| {
      self.run_with_bytes(pipe, Some(&abi.bgl), buffers, bytes, grid);
    });
    Ok(())
  }

  /// Dispatches a portable [`Kernel`] whose compilation is expected to succeed on every adapter.
  fn run_portable<K: Kernel<Axis = ()>>(
    &mut self,
    kernel: K,
    abi: &Abi<K::Abi>,
    slots: &Slots<K>,
    bind: &<K::Abi as Interface>::Bind<'_>,
    params: &<K::Abi as Interface>::Params,
  ) {
    self
      .run_typed(kernel, abi, slots, (), bind, params)
      .unwrap_or_else(|e| panic!("portable {} failed: {e}", K::DEF.name));
  }

  /// Dispatches a portable [`Kernel`] with an explicit dispatch grid via its shared [`Abi`].
  fn run_portable_grid<K: Kernel<Axis = ()>>(
    &mut self,
    _: K,
    abi: &Abi<K::Abi>,
    slots: &Slots<K>,
    bind: &<K::Abi as Interface>::Bind<'_>,
    params: &<K::Abi as Interface>::Params,
    grid: [usize; 3],
  ) {
    let pipe = slots
      .get(&self.gpu.device, &abi.layout, ())
      .unwrap_or_else(|e| panic!("portable {} failed: {e}", K::DEF.name));
    self.dispatch_typed_shared::<K::Abi>(pipe, &abi.bgl, bind, params, grid.map(|v| v as u32));
  }

  /// Dispatches a subgroup [`Kernel`] when `sg` is `Some` and it compiles cleanly, otherwise
  /// falls back to the portable sibling sharing the same [`Abi`].
  fn run_sg_or_portable<I, S, P>(
    &mut self,
    abi: &Abi<I>,
    sg: Option<&Slots<S>>,
    portable: &Slots<P>,
    bind: &I::Bind<'_>,
    params: &I::Params,
    grid: [usize; 3],
  ) where
    I: Interface,
    S: Kernel<Abi = I, Axis = ()>,
    P: Kernel<Abi = I, Axis = ()>,
  {
    let pipe =
      sg.and_then(|s| s.get(&self.gpu.device, &abi.layout, ()).ok()).unwrap_or_else(|| {
        portable
          .get(&self.gpu.device, &abi.layout, ())
          .unwrap_or_else(|e| panic!("portable {} failed: {e}", P::DEF.name))
      });
    self.dispatch_typed_shared::<I>(pipe, &abi.bgl, bind, params, grid.map(|v| v as u32));
  }

  /// Dispatches the first compiled candidate in `op` that accepts `params`.
  pub(super) fn run_op<I: Interface>(
    &mut self,
    op: &ActiveOp<I>,
    bind: &I::Bind<'_>,
    params: &I::Params,
  ) -> bool {
    let Some((selected, grid)) = op.pick(params) else { return false };
    let bytes = bytemuck::bytes_of(params);
    I::with_buffers(bind, |buffers| {
      self.run_with_bytes(&selected.pipeline, Some(&op.abi.bgl), buffers, bytes, grid);
    });
    true
  }

  /// Dispatches an already-compiled pipeline with typed `bind`, `params`, and an explicit grid.
  fn dispatch_typed_pipe<I: Interface>(
    &mut self,
    kernel: &Pipeline,
    bind: &I::Bind<'_>,
    params: &I::Params,
    grid: [u32; 3],
  ) {
    let bytes = bytemuck::bytes_of(params);
    I::with_buffers(bind, |buffers| self.run_with_bytes(kernel, None, buffers, bytes, grid));
  }

  /// Dispatches an already-compiled pipeline with a shared explicit bind-group layout.
  pub(super) fn dispatch_typed_shared<I: Interface>(
    &mut self,
    kernel: &Pipeline,
    bgl: &wgpu::BindGroupLayout,
    bind: &I::Bind<'_>,
    params: &I::Params,
    grid: [u32; 3],
  ) {
    let bytes = bytemuck::bytes_of(params);
    I::with_buffers(bind, |buffers| self.run_with_bytes(kernel, Some(bgl), buffers, bytes, grid));
  }

  /// Dispatches a compiled probe pipeline (if present) with typed `bind` and zeroed `params`.
  pub(super) fn run_probe<I: Interface>(&mut self, kernel: Option<&Pipeline>, bind: &I::Bind<'_>) {
    if let Some(k) = kernel {
      let params: I::Params = bytemuck::Zeroable::zeroed();
      self.dispatch_typed_pipe::<I>(k, bind, &params, [1, 1, 1]);
    }
  }

  fn run_with(
    &mut self,
    kernel: &Pipeline,
    shared: Option<&wgpu::BindGroupLayout>,
    buffers: &[&Buffer],
    params: &[u32],
    size: [usize; 3],
  ) {
    self.run_with_bytes(
      kernel,
      shared,
      buffers,
      bytemuck::cast_slice(params),
      size.map(|v| v as u32),
    );
  }

  fn run_with_bytes(
    &mut self,
    kernel: &Pipeline,
    shared: Option<&wgpu::BindGroupLayout>,
    buffers: &[&Buffer],
    params: &[u8],
    size: [u32; 3],
  ) {
    let key = match shared {
      Some(l) => GroupKeyRef::Shared(l),
      None => GroupKeyRef::Pipeline(kernel),
    };
    let group = if let Some(bg) = self.groups.get(key, buffers) {
      bg
    } else {
      let bg = match shared {
        Some(l) => Self::bind_group_with_layout(&self.gpu.device, l, buffers),
        None => Self::bind_group(&self.gpu.device, kernel, buffers),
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

  fn bind_group(device: &wgpu::Device, kernel: &Pipeline, buffers: &[&Buffer]) -> BindGroup {
    let layout = kernel.get_bind_group_layout(0);
    Self::bind_group_with_layout(device, &layout, buffers)
  }

  fn bind_group_with_layout(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffers: &[&Buffer],
  ) -> BindGroup {
    fn entry(i: usize, b: &Buffer) -> wgpu::BindGroupEntry<'_> {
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
      device.create_bind_group(&desc)
    } else {
      let entries: Vec<_> = buffers.iter().enumerate().map(|(i, b)| entry(i, b)).collect();
      let desc = wgpu::BindGroupDescriptor { label: None, layout, entries: &entries };
      device.create_bind_group(&desc)
    }
  }

  fn dispatch(
    pass: &mut wgpu::ComputePass<'_>,
    kernel: &Pipeline,
    set_pipe: bool,
    group: &BindGroup,
    params: &[u8],
    [x, y, z]: [u32; 3],
  ) {
    if set_pipe {
      pass.set_pipeline(kernel);
    }
    pass.set_bind_group(0, group, &[]);
    pass.set_immediates(0, params);
    pass.dispatch_workgroups(x, y, z);
  }

  /// `c = epilogue(a·Wᵀ + b)` for `m` rows of `a`.
  pub fn gemm(&mut self, a: &Buffer, l: &Linear, c: &Buffer, m: usize, epilogue: Epilogue) {
    let gpu = self.gpu;
    let [mode, alpha_bits] = epilogue.params();
    let params = kernels::GemmParams {
      m: m as u32,
      n: l.cols as u32,
      k: l.k as u32,
      mode,
      alpha: f32::from_bits(alpha_bits),
      dual: l.dual as u32,
      offset: 0,
      src_k: l.src_k as u32,
    };
    // Quantized types read scales; F32 and F16 bind the bias in their place.
    let weight = l.weight.buffer();
    let scales = l.weight.scales().unwrap_or(&l.bias);
    let ty = l.weight.kind();
    match &gpu.fast.metal_gemm {
      Some(MetalGemm::Tensor(t)) => {
        // The tensor GEMM reads a as f16 from device memory (k is a multiple of 32 by `linear`).
        let (h, n4) = (gpu.halves(m * l.k), m * l.k / 4);
        self.run(&t.cast, &[a, &h], &[n4 as u32], [n4.div_ceil(256).min(65535), 1, 1]);
        let grid = [(l.n / 64) as u32, m.div_ceil(128) as u32, 1];
        let bind = kernels::GemmBind { a4: &h, norm_w4: &l.bias, c, w2: weight, scales };
        return self.dispatch_typed_pipe::<kernels::Gemm>(t.gemm.get(ty), &bind, &params, grid);
      }
      Some(MetalGemm::Simd(k)) if SIMD_WEIGHTS.contains(&ty) => {
        let bind = kernels::GemmBind { a4: a, norm_w4: &l.bias, c, w2: weight, scales };
        let grid = [m.div_ceil(32) as u32, (l.n / 64) as u32, 1];
        return self.dispatch_typed_pipe::<kernels::Gemm>(k.get(ty), &bind, &params, grid);
      }
      // `gemm_simd.metal` reads only F32, F16 and Q8_0: packed weights take the path below.
      Some(MetalGemm::Simd(_)) | None => {}
    }
    let bind = kernels::GemmBind { a4: a, norm_w4: &l.bias, c, w2: weight, scales };
    if let Some((k, grid)) = gpu.fast_gemm(l, m) {
      return self.dispatch_typed_pipe::<kernels::Gemm>(k, &bind, &params, grid.map(|v| v as u32));
    }
    if l.fits_f16 {
      match &gpu.kernels.gemm {
        super::PortableGemm::F16Compact(g) => {
          if let Some(guard) = &gpu.compact_ovf {
            let grid = [l.n.div_ceil(64), m.div_ceil(64), 1];
            if super::tiers::OverflowGuard::can_track(grid)
              && let Some(pipe) = g.get_or_init(&gpu.device, ty)
              && let Some(ex_pipe) = g.exact.get_or_init(&gpu.device, ty)
            {
              let compact = params.compact();
              return self.run_guarded(OverflowDispatch {
                main: pipe,
                main_bgl: &g.ovf_abi.bgl,
                exact: ex_pipe,
                exact_bgl: &g.exact.abi.bgl,
                buffers: [a, &l.bias, c, weight, scales],
                guard,
                params: &compact,
                grid,
              });
            }
          }
        }
        super::PortableGemm::F16(_) => {
          if let Some((pipe, bgl, grid)) = gpu.kernels.gemm.pick_pipe(&gpu.device, l, m) {
            let compact = params.compact();
            let grid = grid.map(|v| v as u32);
            match ty {
              super::GemmWeight::Q8_0 => {
                let qb = kernels::GemmF16Q8Bind {
                  a4: a,
                  bias: &l.bias,
                  c,
                  w2: weight,
                  scales_u32: scales,
                };
                return self
                  .dispatch_typed_shared::<kernels::GemmF16Q8>(pipe, bgl, &qb, &compact, grid);
              }
              super::GemmWeight::F16 => {
                let fb = kernels::GemmF16F16Bind { a4: a, bias: &l.bias, c, wf16: weight };
                return self
                  .dispatch_typed_shared::<kernels::GemmF16F16>(pipe, bgl, &fb, &compact, grid);
              }
              super::GemmWeight::F32 => {
                let fb = kernels::GemmF16F32Bind { a4: a, bias: &l.bias, c, wf32: weight };
                return self
                  .dispatch_typed_shared::<kernels::GemmF16F32>(pipe, bgl, &fb, &compact, grid);
              }
              _ => unreachable!("F16Gemm only handles Q8_0/F16/F32"),
            }
          }
        }
        super::PortableGemm::F32(_) => {
          if let Some((pipe, bgl, grid)) = gpu.kernels.gemm.pick_pipe(&gpu.device, l, m) {
            return self.dispatch_typed_shared::<kernels::Gemm>(
              pipe,
              bgl,
              &bind,
              &params,
              grid.map(|v| v as u32),
            );
          }
        }
      }
    }
    let (pipe, bgl, grid) = gpu.kernels.dispatch_wide(&gpu.device, l, m);
    self.dispatch_typed_shared::<kernels::Gemm>(pipe, bgl, &bind, &params, grid.map(|v| v as u32));
  }

  /// Dispatches a compact kernel followed by an indirect exact fallback and indirect-args reset.
  pub(super) fn run_guarded(&mut self, d: OverflowDispatch<'_>) {
    let b = d.buffers;
    let main_bind = kernels::GemmF16OvfBind {
      a4: b[0],
      bias: b[1],
      c: b[2],
      w2: b[3],
      scales_u32: b[4],
      ovf_ind: &d.guard.ind,
      ovf_bits: &d.guard.bits,
    };
    self.dispatch_typed_shared::<kernels::GemmF16Ovf>(
      d.main,
      d.main_bgl,
      &main_bind,
      d.params,
      d.grid.map(|v| v as u32),
    );
    let exact_bufs = [b[0], b[1], b[2], b[3], b[4], &d.guard.bits];
    let exact_key = GroupKeyRef::Shared(d.exact_bgl);
    if self.groups.get(exact_key, &exact_bufs).is_none() {
      let bg = Self::bind_group_with_layout(&self.gpu.device, d.exact_bgl, &exact_bufs);
      self.groups.insert(exact_key.into_owned(), &exact_bufs, bg);
    }
    let reset_bufs = [&d.guard.ind];
    let reset_key = GroupKeyRef::Shared(&d.guard.reset_abi.bgl);
    if self.groups.get(reset_key, &reset_bufs).is_none() {
      let bg = Self::bind_group_with_layout(&self.gpu.device, &d.guard.reset_abi.bgl, &reset_bufs);
      self.groups.insert(reset_key.into_owned(), &reset_bufs, bg);
    }
    self.last_pipeline = Some(std::ptr::from_ref(&d.guard.reset));
    let bg = self.groups.get(exact_key, &exact_bufs).unwrap();
    let rbg = self.groups.get(reset_key, &reset_bufs).unwrap();
    let pass = self.pass.as_mut().unwrap();
    pass.set_pipeline(d.exact);
    pass.set_bind_group(0, bg, &[]);
    pass.set_immediates(0, bytemuck::bytes_of(d.params));
    pass.dispatch_workgroups_indirect(&d.guard.ind, 0);
    pass.set_pipeline(&d.guard.reset);
    pass.set_bind_group(0, rbg, &[]);
    pass.dispatch_workgroups(1, 1, 1);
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
    let bind = kernels::LayerNormBind {
      norm_x: x,
      norm_g: &n.w,
      norm_b: &n.b,
      norm_y: y,
      rope: table,
      norm_yr: yr,
    };
    let params = kernels::LayerNormParams {
      t: rows as u32,
      ch: cols as u32,
      head_dim: head_dim as u32,
      scale: eps,
    };
    if let Some(k) = &gpu.fast.layer_norm {
      let grid = kernels::LayerNormFastKernel::grid(&params);
      return self.dispatch_typed_pipe::<kernels::LayerNorm>(k, &bind, &params, grid);
    }
    let ops = &gpu.kernels.ops;
    if gpu.fast.layer_norm_sg {
      self
        .run_typed(
          kernels::LayerNormSgKernel,
          &ops.layer_norm_abi,
          &ops.layer_norm_sg,
          (),
          &bind,
          &params,
        )
        .unwrap_or_else(|e| panic!("layer_norm_sg failed: {e}"));
    } else {
      self.run_portable(
        kernels::LayerNormKernel,
        &ops.layer_norm_abi,
        &ops.layer_norm,
        &bind,
        &params,
      );
    }
  }

  /// LayerNorm of one row of `cols` from `x` into `y`: the decoder's, with subgroup sums on the
  /// fast tier.
  pub fn layer_norm_row(&mut self, x: &Buffer, n: &Channels, y: &Buffer, cols: usize) {
    if self.gpu.decoder().layer_norm_sg {
      let ops = &self.gpu.kernels.ops;
      let bind = kernels::LayerNormBind {
        norm_x: x,
        norm_g: &n.w,
        norm_b: &n.b,
        norm_y: y,
        rope: x,
        norm_yr: &self.gpu.spare,
      };
      let params = kernels::LayerNormParams { t: 1, ch: cols as u32, head_dim: 0, scale: 1e-5 };
      self
        .run_typed(
          kernels::LayerNormSgKernel,
          &ops.layer_norm_abi,
          &ops.layer_norm_sg,
          (),
          &bind,
          &params,
        )
        .unwrap_or_else(|e| panic!("layer_norm_sg failed: {e}"));
    } else {
      self.layer_norm(x, n, y, 1, cols, None);
    }
  }

  /// `c[offset..]` = `epilogue(a·Wᵀ + b)` for one row `a`, W not rounded to f16.
  pub fn gemv(&mut self, a: &Buffer, l: &Linear, c: &Buffer, epilogue: Epilogue, offset: usize) {
    let [mode, alpha_bits] = epilogue.params();
    let params = kernels::GemmParams {
      m: 1,
      n: l.cols as u32,
      k: l.k as u32,
      mode,
      alpha: f32::from_bits(alpha_bits),
      dual: 0,
      offset: offset as u32,
      src_k: l.src_k as u32,
    };
    let bind = kernels::GemmBind {
      a4: a,
      norm_w4: &l.bias,
      c,
      w2: l.weight.buffer(),
      scales: l.weight.scales().unwrap_or(&l.bias),
    };
    let dec = self.gpu.decoder();
    let kind = l.weight.kind();
    let (k, grid) =
      if kind.is_kquant() && l.k.is_multiple_of(256) && l.cols.is_multiple_of(32) && l.src_k == 0 {
        (dec.gemvs.kquant(&self.gpu.device, kind), [l.cols as u32 / 32, 1, 1])
      } else if l.cols <= 8192 && l.k >= 512 {
        (dec.gemvs.wide(&self.gpu.device, kind), [l.cols as u32, 1, 1])
      } else {
        (dec.gemvs.plain(&self.gpu.device, kind), [l.cols as u32 / 8, 1, 1])
      };
    self.dispatch_typed_shared::<kernels::Gemm>(k, &dec.gemvs.abi.bgl, &bind, &params, grid);
  }

  /// Copies `args.cols` floats per row from `src` (stride `args.src_stride`) into `dst` (stride
  /// `args.dst_stride`, column offset `args.dst_off`) for `args.rows` rows.
  pub(crate) fn copy_cols(&mut self, src: &Buffer, dst: &Buffer, args: CopyColsArgs) {
    let CopyColsArgs { src_stride, dst_stride, dst_off, cols, rows } = args;
    if cols == 0 || rows == 0 {
      return;
    }
    let ops = &self.gpu.kernels.ops;
    self.run_portable(
      kernels::CopyColsKernel,
      &ops.copy_cols_abi,
      &ops.copy_cols,
      &kernels::CopyColsBind { cc_src: src, cc_dst: dst },
      &kernels::CopyColsParams {
        rows: rows as u32,
        cols: cols as u32,
        src_stride: src_stride as u32,
        dst_stride: dst_stride as u32,
        dst_off: dst_off as u32,
      },
    );
  }

  /// `Pass::gemm` for a [`StackedLinear`], copying parts through `out.scratch` only when mixed
  /// types split the projection.
  pub(crate) fn gemm_stacked(
    &mut self,
    a: &Buffer,
    l: &StackedLinear,
    out: StackedOut<'_>,
    epilogue: Epilogue,
  ) {
    match l {
      StackedLinear::Single(linear) => self.gemm(a, linear, out.dst, out.rows, epilogue),
      StackedLinear::Split { parts, .. } => {
        for part in parts {
          self.gemm(a, &part.linear, out.scratch, out.rows, epilogue);
          self.copy_cols(
            out.scratch,
            out.dst,
            CopyColsArgs {
              src_stride: part.linear.width(),
              dst_stride: out.stride,
              dst_off: part.col_off,
              cols: part.cols,
              rows: out.rows,
            },
          );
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
    let args = GemvRmsArgs { eps, swiglu: false };
    match l {
      StackedLinear::Single(linear) => self.gemv_rms(x, n, linear, dst, 0, args),
      StackedLinear::Split { parts, .. } => {
        for part in parts {
          self.gemv_rms(x, n, &part.linear, dst, part.col_off, args);
        }
      }
    }
  }

  /// `Pass::gemv_batch` for a [`StackedLinear`], copying parts through `out.scratch` only when
  /// split.
  #[cfg(test)]
  pub(crate) fn gemv_batch_stacked(
    &mut self,
    a: &Buffer,
    l: &StackedLinear,
    out: StackedOut<'_>,
    epilogue: Epilogue,
  ) {
    match l {
      StackedLinear::Single(linear) => self.gemv_batch(a, linear, out.dst, out.rows, epilogue),
      StackedLinear::Split { parts, .. } => {
        for part in parts {
          self.gemv_batch(a, &part.linear, out.scratch, out.rows, epilogue);
          self.copy_cols(
            out.scratch,
            out.dst,
            CopyColsArgs {
              src_stride: part.linear.width(),
              dst_stride: out.stride,
              dst_off: part.col_off,
              cols: part.cols,
              rows: out.rows,
            },
          );
        }
      }
    }
  }

  /// `Pass::gemv_batch_rms` for a [`StackedLinear`], copying parts through `out.scratch` only when
  /// split.
  pub(crate) fn gemv_batch_rms_stacked(
    &mut self,
    x: &Buffer,
    n: &Channels,
    l: &StackedLinear,
    out: StackedOut<'_>,
    eps: f32,
  ) {
    let args = GemvRmsArgs { eps, swiglu: false };
    match l {
      StackedLinear::Single(linear) => self.gemv_batch_rms(x, n, linear, out.dst, out.rows, args),
      StackedLinear::Split { parts, .. } => {
        for part in parts {
          self.gemv_batch_rms(x, n, &part.linear, out.scratch, out.rows, args);
          self.copy_cols(
            out.scratch,
            out.dst,
            CopyColsArgs {
              src_stride: part.linear.width(),
              dst_stride: out.stride,
              dst_off: part.col_off,
              cols: part.cols,
              rows: out.rows,
            },
          );
        }
      }
    }
  }

  /// Dispatches one of the 8-row `gemv_b8*` kernels across `m` rows in chunks of up to 8,
  /// selecting the tightest `M_MAX` specialization (`2`, `4`, or `8`) for each chunk and splitting
  /// wide grids across `wg.y` above 65,535 workgroups.
  fn dispatch_gemv_batch<'b>(
    &mut self,
    bind: &kernels::GemmBind<'_>,
    l: &Linear,
    args: GemvBatchArgs,
    pick: impl Fn(
      &'b kernels::GemvKernels,
      &wgpu::Device,
      super::GemmWeight,
      kernels::BatchCap,
    ) -> &'b Pipeline,
  ) where
    'a: 'b,
  {
    let dec = self.gpu.decoder();
    let gx = args.wgs.min(65535) as u32;
    let gy = args.wgs.div_ceil(65535) as u32;
    for r0 in (0..args.m).step_by(8) {
      let take = 8.min(args.m - r0);
      let k =
        pick(&dec.gemvs, &self.gpu.device, l.weight.kind(), kernels::BatchCap::for_rows(take));
      let params = kernels::GemmParams {
        m: take as u32,
        n: args.out_n as u32,
        k: l.k as u32,
        mode: args.mode,
        alpha: args.alpha,
        dual: l.dual as u32,
        offset: r0 as u32,
        src_k: l.src_k as u32,
      };
      self.dispatch_typed_shared::<kernels::Gemm>(
        k,
        &dec.gemvs.abi.bgl,
        bind,
        &params,
        [gx, gy, 1],
      );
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
    let [mode, alpha_bits] = epilogue.params();
    let bind = kernels::GemmBind {
      a4: a,
      norm_w4: &l.bias,
      c,
      w2: l.weight.buffer(),
      scales: l.weight.scales().unwrap_or(&l.bias),
    };
    let args = GemvBatchArgs {
      m,
      out_n: l.cols,
      wgs: l.cols.div_ceil(8),
      mode,
      alpha: f32::from_bits(alpha_bits),
    };
    self.dispatch_gemv_batch(&bind, l, args, kernels::GemvKernels::b8);
  }

  /// Single-pass fused `RMSNorm(x, n, args.eps) · Wᵀ` for `m` rows and a biasless `Linear`. With
  /// `args.swiglu`, `l` is row-interleaved `[up_0, gate_0, ...]` and writes `SiLU(gate) · up`.
  pub(crate) fn gemv_batch_rms(
    &mut self,
    x: &Buffer,
    n: &Channels,
    l: &Linear,
    c: &Buffer,
    m: usize,
    args: GemvRmsArgs,
  ) {
    let GemvRmsArgs { eps, swiglu } = args;
    assert_eq!(l.dual, 0, "gemv_batch_rms does not support dual-bias outputs");
    assert_eq!(l.src_k, 0, "gemv_batch_rms does not support padded src_k");
    let bind = kernels::GemmBind {
      a4: x,
      norm_w4: &n.w,
      c,
      w2: l.weight.buffer(),
      scales: l.weight.scales().unwrap_or(&l.bias),
    };
    let (out_n, wgs) = if swiglu {
      assert!(l.cols.is_multiple_of(2), "gemv_batch_rms swiglu expects interleaved up/gate rows");
      let pairs = l.cols / 2;
      (pairs, pairs.div_ceil(4))
    } else {
      (l.cols, l.cols.div_ceil(8))
    };
    let args = GemvBatchArgs { m, out_n, wgs, mode: 0, alpha: eps };
    if swiglu {
      self.dispatch_gemv_batch(&bind, l, args, kernels::GemvKernels::b8_rms_swiglu);
    } else {
      self.dispatch_gemv_batch(&bind, l, args, kernels::GemvKernels::b8_rms);
    }
  }

  /// Fused `RMSNorm(x, n, args.eps) · Wᵀ` into `c[offset..]` for one row `x` and a biasless
  /// `Linear` (two rows per 64-thread workgroup). With `args.swiglu`, `l` is row-interleaved
  /// `[up_0, gate_0, ...]` and `c[offset + i] = SiLU(gate_i) · up_i`.
  pub fn gemv_rms(
    &mut self,
    x: &Buffer,
    n: &Channels,
    l: &Linear,
    c: &Buffer,
    offset: usize,
    args: GemvRmsArgs,
  ) {
    let GemvRmsArgs { eps, swiglu } = args;
    let params = kernels::GemmParams {
      m: 1,
      n: l.cols as u32,
      k: l.k as u32,
      mode: swiglu as u32,
      alpha: eps,
      dual: 0,
      offset: offset as u32,
      src_k: l.src_k as u32,
    };
    let bind = kernels::GemmBind {
      a4: x,
      norm_w4: &n.w,
      c,
      w2: l.weight.buffer(),
      scales: l.weight.scales().unwrap_or(&l.bias),
    };
    let dec = self.gpu.decoder();
    let (k, grid) = if swiglu {
      (dec.gemvs.wide_rms_swiglu(&self.gpu.device, l.weight.kind()), [l.cols as u32 / 2, 1, 1])
    } else {
      (dec.gemvs.wide_rms(&self.gpu.device, l.weight.kind()), [l.cols as u32, 1, 1])
    };
    self.dispatch_typed_shared::<kernels::Gemm>(k, &dec.gemvs.abi.bgl, &bind, &params, grid);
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
    let params = kernels::GemmParams {
      m: i as u32,
      n: (row * l.k) as u32,
      k: l.k as u32,
      mode: 0,
      alpha: 0.0,
      dual: 0,
      offset: offset as u32,
      src_k: l.src_k as u32,
    };
    let bind = kernels::EmbedBind {
      a4: pos,
      norm_w4: &l.bias,
      c,
      w2: l.weight.buffer(),
      scales: l.weight.scales().unwrap_or(&l.bias),
      ids,
    };
    let dec = self.gpu.decoder();
    let k = dec.gemvs.embed(&self.gpu.device, l.weight.kind());
    self.dispatch_typed_shared::<kernels::Embed>(
      k,
      &dec.gemvs.embed_abi.bgl,
      &bind,
      &params,
      [l.k.div_ceil(256) as u32, rows as u32, 1],
    );
  }

  /// Attention of one query per head, `q` `[heads · head_dim]`, over keys 0..n of an F16 cache of
  /// `cols` positions (see `pack`) into `o`, through `part` (`attend_len` floats). With `group`
  /// query heads per K/V head (grouped-query attention), the cache holds heads / group heads and
  /// query head h reads head h / group; 1 for one each.
  pub fn attend(&mut self, q: &Buffer, kv: &Buffer, part: &Buffer, o: &Buffer, args: AttendArgs) {
    let [n, _] = args.cache;
    let [heads, hd, _] = args.heads;
    self.attend_rows(q, kv, (part, attend_len(n, heads, hd)), o, [1, 0], args);
  }

  /// `attend` of `rows` rows of queries, `stride` floats apart, each over the keys up to its own
  /// position: the last over keys 0..n, the one before over 0..n − 1 and so on (causal). `o` gets
  /// `[rows][heads · head_dim]`; n ≥ rows. The rows go in groups whose scratch fits `part`, of
  /// `len` ≥ `attend_len(n, ..)` floats: all at once in `rows · attend_len(n, ..)`.
  pub fn attend_rows(
    &mut self,
    q: &Buffer,
    kv: &Buffer,
    (part, len): (&Buffer, usize),
    o: &Buffer,
    rows: [usize; 2],
    args: AttendArgs,
  ) {
    self.attend_rows_at(q, (kv, 0), (part, len), o, rows, args);
  }

  /// Like [`attend_rows`](Self::attend_rows), reading from `kv[kv_off..]` inside a contiguous
  /// multi-lane KV cache.
  pub(crate) fn attend_rows_at(
    &mut self,
    q: &Buffer,
    (kv, kv_off): (&Buffer, usize),
    (part, len): (&Buffer, usize),
    o: &Buffer,
    [rows, stride]: [usize; 2],
    args: AttendArgs,
  ) {
    let [n, cols] = args.cache;
    let [heads, hd, group] = args.heads;
    let scale_f32 = 1.0 / (hd as f32).sqrt();
    let k = self.gpu.decoder();
    if rows >= 16
      && let Some(shape) = kernels::Shape::new(heads, group, hd)
      && let Some(fc) = &k.flash_causal
      && self.run_op(
        fc,
        &kernels::FlashCausalBind { q, kv, o },
        &kernels::FlashCausalParams {
          rows: rows as u32,
          pos: (n - rows) as u32,
          cols: cols as u32,
          stride: stride as u32,
          shape,
          scale: scale_f32,
          kv_off: kv_off as u32,
        },
      )
    {
      return;
    }
    let dec = &k.decode;
    let per = (len / attend_len(n, heads, hd)).max(1);
    for first in (0..rows).step_by(per) {
      let r = per.min(rows - first);
      // The group's last row reads the keys up to its own position.
      let keys = n + first + r - rows;
      let params = kernels::DecodeAttendParams {
        n: keys as u32,
        dim: hd as u32,
        scale: scale_f32,
        cols: cols as u32,
        group: group as u32,
        src: first as u32,
        stride: stride as u32,
        kv_off: kv_off as u32,
      };
      self.run_sg_or_portable(
        &dec.attend_abi,
        dec.sg.then_some(&dec.attend_sg),
        &dec.attend,
        &kernels::DecodeAttendBind { at_q: q, at_kv: kv, at_part: part, at_o: o },
        &params,
        [keys.div_ceil(ATTEND_KEYS), heads, r],
      );
      // With one part per head `attend` writes o.
      if keys > ATTEND_KEYS {
        self.run_sg_or_portable(
          &dec.combine_abi,
          dec.sg.then_some(&dec.combine_sg),
          &dec.combine,
          &kernels::DecodeCombineBind { cb_part: part, cb_o: o },
          &params,
          [heads, r, 1],
        );
      }
    }
  }

  /// Attention of one query row `row` of `q` (`stride` floats per row) over keys `0..n` of the
  /// F16 cache `kv[kv_off..]` of `cols` positions, into row `row` of `o`, through `part`
  /// (`attend_len(n, heads, hd)` floats): [`attend_rows`](Self::attend_rows) for one lane of a
  /// batch, whose query and output row are explicit.
  #[cfg(test)]
  pub fn attend_lane(
    &mut self,
    (q, row): (&Buffer, usize),
    (kv, kv_off): (&Buffer, usize),
    part: &Buffer,
    o: &Buffer,
    stride: usize,
    args: AttendArgs,
  ) {
    let [n, cols] = args.cache;
    let [heads, hd, group] = args.heads;
    let dec = &self.gpu.decoder().decode;
    let params = kernels::DecodeAttendParams {
      n: n as u32,
      dim: hd as u32,
      scale: 1.0 / (hd as f32).sqrt(),
      cols: cols as u32,
      group: group as u32,
      src: row as u32,
      stride: stride as u32,
      kv_off: kv_off as u32,
    };
    self.run_sg_or_portable(
      &dec.attend_abi,
      dec.sg.then_some(&dec.attend_sg),
      &dec.attend,
      &kernels::DecodeAttendBind { at_q: q, at_kv: kv, at_part: part, at_o: o },
      &params,
      [n.div_ceil(ATTEND_KEYS), heads, 1],
    );
    if n > ATTEND_KEYS {
      self.run_sg_or_portable(
        &dec.combine_abi,
        dec.sg.then_some(&dec.combine_sg),
        &dec.combine,
        &kernels::DecodeCombineBind { cb_part: part, cb_o: o },
        &params,
        [heads, 1, 1],
      );
    }
  }

  /// Packs `args.rows` rows of `x` from float `args.src[0]` on, `args.src[1]` floats apart, each K
  /// then V of `args.d` floats, into the F16 cache `y` of `args.cache[0]` positions at positions
  /// `args.cache[1]..`. The cache holds K transposed (pair i of position j at word i·cols + j),
  /// then V by position (word d/2·cols + j·d/2 + i).
  pub fn pack(&mut self, x: &Buffer, y: &Buffer, args: PackArgs) {
    self.pack_at(x, (y, 0), args);
  }

  /// Like [`pack`](Self::pack), writing to `y[kv_off..]` inside a contiguous multi-lane KV cache.
  pub(crate) fn pack_at(&mut self, x: &Buffer, (y, kv_off): (&Buffer, usize), args: PackArgs) {
    let PackArgs { src: [src, stride], rows, d, cache: [cols, col] } = args;
    let dec = &self.gpu.decoder().decode;
    self.run_portable(
      kernels::DecodePackKernel,
      &dec.pack_abi,
      &dec.pack,
      &kernels::DecodePackBind { pk_x: x, pk_y: y },
      &kernels::DecodePackParams {
        rows: rows as u32,
        dim: d as u32,
        cols: cols as u32,
        col: col as u32,
        src: src as u32,
        stride: stride as u32,
        kv_off: kv_off as u32,
      },
    );
  }

  /// Columns for a conv1d with `[kernel, stride, pad]` over `x` `[t][ch]`, rows of `ch · kernel`
  /// padded with zeros to a multiple of 32.
  pub fn im2col(&mut self, x: &Buffer, col: &Buffer, t: usize, ch: usize, conv: [usize; 3]) {
    let [kernel, stride, pad] = conv;
    let ops = &self.gpu.kernels.ops;
    self.run_portable(
      kernels::Im2colKernel,
      &ops.im2col_abi,
      &ops.im2col,
      &kernels::Im2colBind { col_x: x, col_y: col },
      &kernels::Im2colParams {
        t: t as u32,
        ch: ch as u32,
        kernel: kernel as u32,
        stride: stride as u32,
        pad: pad as u32,
      },
    );
  }

  /// Conformer conv module between the pointwise convs: GLU, depthwise conv (odd `args.kernel`,
  /// centred) + bias, `args.norm`, SiLU. `h` is `[t][2·ch]`, `y` is `[t][ch]`.
  pub fn conv_glu(
    &mut self,
    h: &Buffer,
    dw: &Channels,
    n: &Channels,
    y: &Buffer,
    args: ConvGluArgs,
  ) {
    let ConvGluArgs { kernel, norm, t, ch } = args;
    let gpu = self.gpu;
    let layer_norm = (norm == ConvNorm::LayerNorm) as u32;
    let bind = kernels::ConvGluBind {
      conv_h: h,
      conv_w: &dw.w,
      conv_b: &dw.b,
      conv_g: &n.w,
      conv_beta: &n.b,
      conv_y: y,
    };
    let params =
      kernels::ConvGluParams { t: t as u32, ch: ch as u32, kernel: kernel as u32, layer_norm };
    if let Some(k) = &gpu.fast.conv_glu {
      let grid = kernels::ConvGluFastKernel::grid(&params);
      return self.dispatch_typed_pipe::<kernels::ConvGlu>(k, &bind, &params, grid);
    }
    let ops = &gpu.kernels.ops;
    if norm == ConvNorm::LayerNorm && gpu.fast.conv_glu_ln_sg {
      self
        .run_typed(
          kernels::ConvGluSgKernel,
          &ops.conv_glu_abi,
          &ops.conv_glu_sg,
          (),
          &bind,
          &params,
        )
        .unwrap_or_else(|e| panic!("conv_glu_sg failed: {e}"));
    } else {
      self.run_portable(kernels::ConvGluKernel, &ops.conv_glu_abi, &ops.conv_glu, &bind, &params);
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
  pub(crate) fn attention(
    &mut self,
    qk: &Buffer,
    input: AttentionInput<'_>,
    s: &Buffer,
    o: &Buffer,
    args: AttentionArgs,
  ) {
    let AttentionArgs { t, heads, head_dim } = args;
    let ch = (heads * head_dim) as u32;
    // attention.wgsl's params: stride, v_stride, v_offset and relative after t, ch, head_dim and
    // the scale.
    let (v, pos, [stride, v_stride, v_offset, relative]) = match input {
      AttentionInput::Split(v) => (v, qk, [2 * ch, ch, 0, 0]),
      AttentionInput::Packed => (qk, qk, [3 * ch, 3 * ch, 2 * ch, 0]),
      AttentionInput::Relative(pos) => (qk, pos, [4 * ch, 4 * ch, 2 * ch, 1]),
    };
    let is_rel = relative == 1;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let flash_params = kernels::FlashParams {
      t: t as u32,
      ch,
      head_dim: head_dim as u32,
      scale,
      stride,
      v_stride,
      v_offset,
    };
    if let Some((tier, pipe)) = self.gpu.flash(head_dim, is_rel) {
      let blocks = if is_rel { 1 } else { head_dim.div_ceil(64) };
      let grid = [t.div_ceil(tier.queries(is_rel)) as u32, heads as u32, blocks as u32];
      return match input {
        AttentionInput::Relative(pos) => match tier {
          AttentionTier::Matrix8 => self.dispatch_typed_pipe::<kernels::AttentionFast>(
            pipe,
            &kernels::AttentionFastBind { att_qk: qk, att_v: v, att_pos: pos, att_o: o },
            &flash_params,
            grid,
          ),
          AttentionTier::Matrix16 | AttentionTier::Subgroup => self
            .dispatch_typed_pipe::<kernels::RelativeF16>(
              pipe,
              &kernels::RelativeF16Bind { rl_qk: qk, rl_v: v, rl_pos: pos, rl_o: o },
              &flash_params,
              grid,
            ),
        },
        AttentionInput::Split(_) | AttentionInput::Packed => match tier {
          AttentionTier::Matrix8 => self.dispatch_typed_pipe::<kernels::FlashCoop8>(
            pipe,
            &kernels::FlashCoop8Bind { qk, v, o },
            &flash_params,
            grid,
          ),
          AttentionTier::Matrix16 => self.dispatch_typed_pipe::<kernels::FlashF16>(
            pipe,
            &kernels::FlashF16Bind { qk, v, o },
            &flash_params,
            grid,
          ),
          AttentionTier::Subgroup => self.dispatch_typed_pipe::<kernels::FlashVec4>(
            pipe,
            &kernels::FlashVec4Bind { fl_qk: qk, fl_v: v, fl_o: o },
            &flash_params,
            grid,
          ),
        },
      };
    }
    let k = &self.gpu.kernels;
    if is_rel {
      if let Some(op) = &k.relative
        && self.run_op(
          op,
          &kernels::RelativeVec4Bind { rl_qk: qk, rl_pos: pos, rl_o: o },
          &flash_params,
        )
      {
        return;
      }
    } else if let Some(op) = &k.flash
      && self.run_op(op, &kernels::FlashVec4Bind { fl_qk: qk, fl_v: v, fl_o: o }, &flash_params)
    {
      return;
    }
    self.run_portable(
      kernels::ScoresKernel,
      &k.scores_abi,
      &k.scores,
      &kernels::ScoresBind { sc_qk: qk, sc_pos: pos, sc_s: s },
      &kernels::ScoresParams {
        t: t as u32,
        ch,
        head_dim: head_dim as u32,
        scale,
        stride,
        relative,
      },
    );
    self.run_portable(
      kernels::SoftmaxKernel,
      &k.softmax_abi,
      &k.softmax,
      &kernels::SoftmaxBind { s },
      &kernels::SoftmaxParams { t: t as u32, heads: heads as u32 },
    );
    self.run_portable(
      kernels::ValuesKernel,
      &k.values_abi,
      &k.values,
      &kernels::ValuesBind { va_s: s, va_v: v, va_o: o },
      &kernels::ValuesParams { t: t as u32, ch, head_dim: head_dim as u32, v_stride, v_offset },
    );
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
    let params = kernels::FlashParams {
      t: t as u32,
      ch,
      head_dim: head_dim as u32,
      scale: 1.0 / (head_dim as f32).sqrt(),
      stride: 3 * ch,
      v_stride: 3 * ch,
      v_offset: 2 * ch,
    };
    let (tier, pipe) =
      self.gpu.flash(head_dim, false).expect("attention_batched requires Subgroup flash");
    self.dispatch_typed_pipe::<kernels::FlashVec4>(
      pipe,
      &kernels::FlashVec4Bind { fl_qk: qk, fl_v: qk, fl_o: o },
      &params,
      [t.div_ceil(tier.queries(false)) as u32, heads as u32, chunks as u32],
    );
  }

  /// Depthwise 3×3 conv, stride 2, padding 1, + bias (weight `[9][ch]`) over the image
  /// `[t][f][ch]` into output rows t0..t0 + rows of `y` `[⌈t/2⌉][⌈f/2⌉][ch]`; `x` holds the
  /// image's rows from 2·t0 − 1 on. With `first` the image is ReLU(`first` + bias), or SiLU with
  /// its `true`, a 3×3 stride-2 conv from the one-channel image `x` `[t][f]` to ch channels that
  /// is never stored, and `y` gets `rows` rows of `[⌈f/4⌉][ch]`, the output rows from 2·t0 − 1 on,
  /// those from ⌈t/4⌉ on zero.
  pub fn depthwise(
    &mut self,
    x: &Buffer,
    first: Option<(&Channels, bool)>,
    dw: &Channels,
    y: &Buffer,
    args: DepthwiseArgs,
  ) {
    let DepthwiseArgs { image, t0, rows } = args;
    let ops = &self.gpu.kernels.ops;
    let [t, f, ch] = image.map(|v| v as u32);
    match first {
      None => self.run_portable(
        kernels::DepthwiseKernel,
        &ops.depthwise_abi,
        &ops.depthwise,
        &kernels::DepthwiseBind { x, w: &dw.w, b: &dw.b, y },
        &kernels::DepthwiseParams { t, f, ch, t0: t0 as u32, rows: rows as u32 },
      ),
      Some((c, silu)) => self.run_portable(
        kernels::FirstDepthwiseKernel,
        &ops.first_depthwise_abi,
        &ops.first_depthwise,
        &kernels::FirstDepthwiseBind { x, w: &dw.w, b: &dw.b, y, w0: &c.w, b0: &c.b },
        &kernels::FirstDepthwiseParams {
          t,
          f,
          ch,
          t0: t0 as u32,
          rows: rows as u32,
          silu: silu as u32,
        },
      ),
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
    let ops = &self.gpu.kernels.ops;
    self.run_portable(
      kernels::RotaryKernel,
      &ops.rotary_abi,
      &ops.rotary,
      &kernels::RotaryBind { rp_table: table, rp_x: qkv },
      &kernels::RotaryParams {
        rows: rows as u32,
        ch: (3 * heads * hd) as u32,
        head_dim: hd as u32,
        rot: rot as u32,
        neox: neox as u32,
        heads: (2 * heads) as u32,
        pos: pos as u32,
      },
    );
  }

  /// GroupNorm with one group, in place over `x` `[t][ch]`: normalized over all its values, then
  /// times `n.w` and plus `n.b` per channel.
  pub fn group_norm(&mut self, x: &Buffer, n: &Channels, t: usize, ch: usize, eps: f32) {
    let ops = &self.gpu.kernels.ops;
    self.run_portable(
      kernels::GroupNormKernel,
      &ops.group_norm_abi,
      &ops.group_norm,
      &kernels::GroupNormBind { gn_x: x, gn_w: &n.w, gn_b: &n.b },
      &kernels::GroupNormParams { t: t as u32, ch: ch as u32, eps },
    );
  }

  /// SwiGLU in place over one row `h` `[x | gate]` of 2·`ch`: `h[..ch]` = SiLU(gate) · x.
  pub fn swiglu(&mut self, h: &Buffer, ch: usize) {
    let ops = &self.gpu.kernels.ops;
    self.run_portable(
      kernels::SwigluKernel,
      &ops.swiglu_abi,
      &ops.swiglu,
      &kernels::SwigluBind { sw_h: h },
      &kernels::SwigluParams { ch: ch as u32 },
    );
  }

  /// ReLU in place over `x[..n]`.
  pub fn relu(&mut self, x: &Buffer, n: usize) {
    let ops = &self.gpu.kernels.ops;
    self.run_portable(
      kernels::ReluKernel,
      &ops.relu_abi,
      &ops.relu,
      &kernels::ReluBind { rl_x: x },
      &kernels::ReluParams { n: n as u32 },
    );
  }

  /// The index of the largest of `x[..n]` (the lowest on a tie), as the bits of `out[i]`.
  pub fn argmax(&mut self, x: &Buffer, (out, i): (&Buffer, usize), n: usize) {
    self.argmax_at(x, 0, (out, i), n);
  }

  /// [`argmax`](Self::argmax) of `x[offset..offset + n]`, a batch's lane of logits.
  pub fn argmax_at(&mut self, x: &Buffer, offset: usize, (out, i): (&Buffer, usize), n: usize) {
    let ops = &self.gpu.kernels.ops;
    if n > 4096 {
      let part = &self.gpu.argmax_part;
      self.run_portable(
        kernels::ArgmaxPartKernel,
        &ops.argmax_abi,
        &ops.argmax_part,
        &kernels::ArgmaxBind { am_x: x, am_out: part },
        &kernels::ArgmaxParams { t: n as u32, out_idx: 0, offset: offset as u32 },
      );
      self.run_portable(
        kernels::ArgmaxMergeKernel,
        &ops.argmax_merge_abi,
        &ops.argmax_merge,
        &kernels::ArgmaxMergeBind { amm_part: part, am_out: out },
        &kernels::ArgmaxMergeParams { out_idx: i as u32 },
      );
    } else {
      self.run_portable(
        kernels::ArgmaxKernel,
        &ops.argmax_abi,
        &ops.argmax,
        &kernels::ArgmaxBind { am_x: x, am_out: out },
        &kernels::ArgmaxParams { t: n as u32, out_idx: i as u32, offset: offset as u32 },
      );
    }
  }

  /// `x` `[t][f][ch]` to `y` `[t][ch · f]` from row `row` on, channel-major.
  pub fn flatten(&mut self, x: &Buffer, (y, row): (&Buffer, usize), t: usize, f: usize, ch: usize) {
    let ops = &self.gpu.kernels.ops;
    self.run_portable(
      kernels::FlattenKernel,
      &ops.flatten_abi,
      &ops.flatten,
      &kernels::FlattenBind { fl_x: x, fl_y: y },
      &kernels::FlattenParams { t: t as u32, f: f as u32, ch: ch as u32, t0: row as u32 },
    );
  }

  /// Batched row-wise argmax over `x[row * stride .. row * stride + n]` for `rows` rows, writing
  /// each row's lowest-index maximum as `u32` bits into `out[row]`, in a single dispatch.
  #[cfg(test)]
  pub(crate) fn argmax_rows(
    &mut self,
    x: &Buffer,
    stride: usize,
    out: &Buffer,
    rows: usize,
    n: usize,
  ) {
    if rows == 0 || n == 0 {
      return;
    }
    let t = self.gpu.kernels.ops_test(&self.gpu.device);
    self.run_portable_grid(
      kernels::ArgmaxRowsKernel,
      &t.argmax_rows_abi,
      &t.argmax_rows,
      &kernels::ArgmaxRowsBind { am_x: x, am_out: out },
      &kernels::ArgmaxRowsParams { t: n as u32, stride: stride as u32 },
      [rows, 1, 1],
    );
  }

  /// Diagonal FDDT in place over `x` `[t][ch]`, using `w` `[4][ch]`, `b` `[4][ch]`, and
  /// `mask` `[4][t]` (`[silence, target, non-target, overlap]`).
  #[cfg(test)]
  pub(crate) fn fddt(
    &mut self,
    x: &Buffer,
    w: &Buffer,
    b: &Buffer,
    mask: &Buffer,
    t: usize,
    ch: usize,
  ) {
    if t == 0 || ch == 0 {
      return;
    }
    let ops_test = self.gpu.kernels.ops_test(&self.gpu.device);
    let params = kernels::FddtParams { t: t as u32, ch: ch as u32 };
    if ch.is_multiple_of(4) {
      self.run_portable(
        kernels::Fddt4Kernel,
        &ops_test.fddt4_abi,
        &ops_test.fddt4,
        &kernels::Fddt4Bind { fddt_x4: x, fddt_w4: w, fddt_b4: b, fddt_m: mask },
        &params,
      );
    } else {
      self.run_portable(
        kernels::FddtKernel,
        &ops_test.fddt_abi,
        &ops_test.fddt,
        &kernels::FddtBind { fddt_x: x, fddt_w: w, fddt_b: b, fddt_m: mask },
        &params,
      );
    }
  }

  /// Elementwise `dst[i] += src[i]` over `[t][ch]` rows.
  #[cfg(test)]
  pub(crate) fn add_inplace(&mut self, dst: &Buffer, src: &Buffer, t: usize, ch: usize) {
    if t == 0 || ch == 0 {
      return;
    }
    let ops_test = self.gpu.kernels.ops_test(&self.gpu.device);
    self.run_portable(
      kernels::AddInplaceKernel,
      &ops_test.add_inplace_abi,
      &ops_test.add_inplace,
      &kernels::AddInplaceBind { add_dst: dst, add_src: src },
      &kernels::FddtParams { t: t as u32, ch: ch as u32 },
    );
  }

  /// Causal 3×3 stride-2 Conv2D (left pad 2, right pad 1) over `[in_t][in_f][ch]` (or
  /// `[in_t][in_f]` when `is_conv0`), writing `[out_t][out_f][ch]`.
  #[cfg(test)]
  pub(crate) fn causal_conv2d(
    &mut self,
    x: &Buffer,
    dw: &Channels,
    y: &Buffer,
    [in_t, in_f, ch]: [usize; 3],
    is_conv0: bool,
    relu: bool,
  ) {
    let (out_t, out_f) = (in_t / 2 + 1, in_f / 2 + 1);
    if out_t == 0 || out_f == 0 || ch == 0 {
      return;
    }
    let ops_test = self.gpu.kernels.ops_test(&self.gpu.device);
    self.run_portable(
      kernels::CausalConv2dKernel,
      &ops_test.causal_conv2d_abi,
      &ops_test.causal_conv2d,
      &kernels::CausalConv2dBind { cc2_x: x, cc2_w: &dw.w, cc2_b: &dw.b, cc2_y: y },
      &kernels::CausalConv2dParams {
        t: in_t as u32,
        ch: ch as u32,
        head_dim: in_f as u32,
        kernel: is_conv0 as u32,
        layer_norm: relu as u32,
        stride: out_t as u32,
        pad: out_f as u32,
      },
    );
  }

  /// Scales each row of `x` `[t][ch]` by `mask[t]` into `y`.
  #[cfg(test)]
  pub(crate) fn scale_rows(&mut self, x: &Buffer, mask: &Buffer, y: &Buffer, t: usize, ch: usize) {
    if t == 0 || ch == 0 {
      return;
    }
    let ops_test = self.gpu.kernels.ops_test(&self.gpu.device);
    self.run_portable(
      kernels::ScaleRowsKernel,
      &ops_test.scale_rows_abi,
      &ops_test.scale_rows,
      &kernels::ScaleRowsBind { sr_x: x, sr_m: mask, sr_y: y },
      &kernels::FddtParams { t: t as u32, ch: ch as u32 },
    );
  }

  /// Streaming causal Conformer conv module (GLU -> causal depthwise 1D conv with prior cache ->
  /// LayerNorm -> SiLU), writing the trailing `kernel - 1` GLU frames into `cache_out`.
  #[cfg(test)]
  pub(crate) fn causal_conv_glu(
    &mut self,
    h: &Buffer,
    [cache_in, cache_out]: [&Buffer; 2],
    dw: &Buffer,
    norm: &Channels,
    y: &Buffer,
    [t, ch, kernel]: [usize; 3],
  ) {
    if t == 0 || ch == 0 {
      return;
    }
    let params = kernels::CausalConvGluParams {
      t: t as u32,
      ch: ch as u32,
      scale: 1e-5,
      kernel: kernel as u32,
    };
    let ops_test = self.gpu.kernels.ops_test(&self.gpu.device);
    self.run_portable(
      kernels::CausalConvGluP1Kernel,
      &ops_test.causal_conv_glu_p1_abi,
      &ops_test.causal_conv_glu_p1,
      &kernels::CausalConvGluP1Bind {
        ccg_h: h,
        ccg_cache: cache_in,
        ccg_w: dw,
        ccg_y_p1: y,
        ccg_cache_out_p1: cache_out,
      },
      &params,
    );
    self.run_portable(
      kernels::CausalConvGluP2Kernel,
      &ops_test.causal_conv_glu_p2_abi,
      &ops_test.causal_conv_glu_p2,
      &kernels::CausalConvGluP2Bind { ccg_y_p2: y, ccg_g_p2: &norm.w, ccg_beta_p2: &norm.b },
      &params,
    );
  }

  /// Streaming Transformer-XL relative-position attention over `[cache | new]` keys/values.
  #[cfg(test)]
  pub(crate) fn rel_attn_stream(
    &mut self,
    qkv: &Buffer,
    k_cache: &Buffer,
    v_cache: &Buffer,
    pos: &Buffer,
    out: &Buffer,
    [t_q, t_cache, valid_cache, heads, head_dim]: [usize; 5],
  ) {
    if t_q == 0 || heads == 0 || head_dim == 0 {
      return;
    }
    let ch = heads * head_dim;
    let params = kernels::RelAttnStreamParams {
      t: t_q as u32,
      ch: ch as u32,
      head_dim: head_dim as u32,
      scale: (head_dim as f32).sqrt().recip(),
      stride: t_cache as u32,
      pad: valid_cache as u32,
    };
    if head_dim == 128
      && let Some(k) = &self.gpu.fast.rel_attn_stream
    {
      let bind = kernels::RelAttnStreamSgBind {
        ra_qkv: qkv,
        ra_kc: k_cache,
        ra_vc: v_cache,
        ra_pos: pos,
        ra_o: out,
      };
      let grid = kernels::RelAttnStreamSgKernel::grid(&params);
      self.dispatch_typed_pipe::<kernels::RelAttnStreamSg>(k, &bind, &params, grid);
      return;
    }
    let ops_test = self.gpu.kernels.ops_test(&self.gpu.device);
    self.run_portable(
      kernels::RelAttnStreamKernel,
      &ops_test.rel_attn_stream_abi,
      &ops_test.rel_attn_stream,
      &kernels::RelAttnStreamBind {
        ra_qkv: qkv,
        ra_kc: k_cache,
        ra_vc: v_cache,
        ra_pos: pos,
        ra_o: out,
      },
      &params,
    );
  }

  /// Shifts `k_cache`/`v_cache` `[t_cache][ch]` left by `min(t_q, t_cache)` and appends K/V from
  /// `qkv` `[t_q][4*ch]` into distinct output buffers `k_out`/`v_out`.
  #[cfg(test)]
  pub(crate) fn shift_kv_cache(
    &mut self,
    qkv: &Buffer,
    k_cache: &Buffer,
    v_cache: &Buffer,
    k_out: &Buffer,
    v_out: &Buffer,
    [t_q, t_cache, ch]: [usize; 3],
  ) {
    if t_cache == 0 || ch == 0 {
      return;
    }
    let ops_test = self.gpu.kernels.ops_test(&self.gpu.device);
    self.run_portable(
      kernels::ShiftKvCacheKernel,
      &ops_test.shift_kv_cache_abi,
      &ops_test.shift_kv_cache,
      &kernels::ShiftKvCacheBind {
        sk_qkv: qkv,
        sk_kc: k_cache,
        sk_vc: v_cache,
        sk_ko: k_out,
        sk_vo: v_out,
      },
      &kernels::ShiftKvCacheParams { t: t_q as u32, ch: ch as u32, stride: t_cache as u32 },
    );
  }
}
