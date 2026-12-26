// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! wgpu device, weight upload, and a recorder that encodes kernel dispatches into compute passes.
//! Each kernel has a portable version; a fast one (subgroups, cooperative matrices) replaces it
//! when the device supports it and a probe dispatch of that pipeline succeeds.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, mpsc};

mod cache;
mod device;
mod formats;
mod kernel;
#[cfg(test)]
pub(crate) mod kernel_tests;
mod kernels;
pub(crate) use device::Vram;
use device::{AdapterFacts, Forced, KernelPlan, Metal8Gemm, choose_kernels, detect_vram_bytes};
pub use device::{debug_kernels, debug_tiers};
use formats::{PackedWeight, WeightClass};
#[cfg(test)]
pub(crate) use kernel_tests as shader_checks;
use wgpu::BindGroup;
pub use wgpu::Buffer;

use crate::error::{Error, Result, bail};
use crate::gguf::{Tensor, Type};

/// One pipeline slot per [`GemmWeight`], in `WTYPE` order (see `formats::GemmWeight::ALL`).
const WEIGHT_TYPES: usize = GemmWeight::ALL.len();

type Pipeline = wgpu::ComputePipeline;

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hash, Hasher};

/// Passes the precomputed `FxHasher` `u64` straight into `HashMap` without `RandomState`
/// (`SipHasher13`) re-hashing it on every dispatch.
#[derive(Default)]
struct IdentityHasher(u64);

impl Hasher for IdentityHasher {
  #[inline]
  fn finish(&self) -> u64 {
    self.0
  }

  #[inline]
  fn write(&mut self, bytes: &[u8]) {
    let mut h = FxHasher(self.0);
    h.write(bytes);
    self.0 = h.finish();
  }

  #[inline]
  fn write_u64(&mut self, i: u64) {
    self.0 = i;
  }
}

/// Minimal non-cryptographic hasher for internal `BindGroup` lookups (avoids `SipHasher13`
/// overhead on every dispatch; collisions are still resolved by full key + buffer comparison).
#[derive(Default)]
struct FxHasher(u64);

impl FxHasher {
  const K: u64 = 0x517c_c1b7_2722_0a95;

  #[inline]
  fn word(&mut self, w: u64) {
    self.0 = (self.0.rotate_left(5) ^ w).wrapping_mul(Self::K);
  }
}

impl Hasher for FxHasher {
  #[inline]
  fn finish(&self) -> u64 {
    self.0
  }

  #[inline]
  fn write(&mut self, mut bytes: &[u8]) {
    while bytes.len() >= 8 {
      let (head, rest) = bytes.split_at(8);
      self.word(u64::from_ne_bytes(head.try_into().expect("8 bytes")));
      bytes = rest;
    }
    if bytes.len() >= 4 {
      let (head, rest) = bytes.split_at(4);
      self.word(u32::from_ne_bytes(head.try_into().expect("4 bytes")) as u64);
      bytes = rest;
    }
    if bytes.len() >= 2 {
      let (head, rest) = bytes.split_at(2);
      self.word(u16::from_ne_bytes(head.try_into().expect("2 bytes")) as u64);
      bytes = rest;
    }
    if let Some(&b) = bytes.first() {
      self.word(b as u64);
    }
  }

  #[inline]
  fn write_u8(&mut self, i: u8) {
    self.word(i as u64);
  }

  #[inline]
  fn write_u64(&mut self, i: u64) {
    self.word(i);
  }

  #[inline]
  fn write_usize(&mut self, i: usize) {
    self.word(i as u64);
  }
}

/// Buffers of one cached bind group, the common case of at most `INLINE_BUFFERS` inline and the
/// rest spilled, so a cache hit allocates nothing and follows one pointer.
const INLINE_BUFFERS: usize = 8;

struct GroupBuffers {
  inline: [Option<Buffer>; INLINE_BUFFERS],
  spill: Vec<Buffer>,
}

impl GroupBuffers {
  fn new(buffers: &[&Buffer]) -> Self {
    let mut inline = [const { None }; INLINE_BUFFERS];
    let mut spill = Vec::new();
    for (i, &b) in buffers.iter().enumerate() {
      match inline.get_mut(i) {
        Some(slot) => *slot = Some(b.clone()),
        None => spill.push(b.clone()),
      }
    }
    Self { inline, spill }
  }

  fn iter(&self) -> impl Iterator<Item = &Buffer> {
    self.inline.iter().flatten().chain(&self.spill)
  }
}

/// One cached bind group and the shared layout it was made for.
struct GroupEntry {
  layout: wgpu::BindGroupLayout,
  buffers: GroupBuffers,
  bind_group: BindGroup,
}

impl GroupEntry {
  fn matches(&self, layout: &wgpu::BindGroupLayout, buffers: &[&Buffer]) -> bool {
    &self.layout == layout && self.buffers.iter().eq(buffers.iter().copied())
  }
}

/// A hash bucket: its first entry inline, later ones (a hash collision) in `more`.
struct GroupBucket {
  head: GroupEntry,
  more: Vec<GroupEntry>,
}

/// Cached `BindGroup`s keyed by `(shared_bind_group_layout, buffer handles)` with a
/// zero-allocation hash lookup on cache hits. Reused across `AHEAD` steps, `M8/M4/M2` transitions,
/// waves, and `Pass::mark`.
#[derive(Default)]
pub struct Groups {
  map: HashMap<u64, GroupBucket, BuildHasherDefault<IdentityHasher>>,
  entries: usize,
}

impl Groups {
  pub fn new() -> Self {
    Self::default()
  }

  pub fn clear(&mut self) {
    self.map.clear();
    self.entries = 0;
  }

  #[inline]
  fn hash_key(layout: &wgpu::BindGroupLayout, buffers: &[&Buffer]) -> u64 {
    let mut h = FxHasher::default();
    layout.hash(&mut h);
    h.write_usize(buffers.len());
    for b in buffers {
      b.hash(&mut h);
    }
    h.finish()
  }

  fn get(&self, layout: &wgpu::BindGroupLayout, buffers: &[&Buffer]) -> Option<&BindGroup> {
    let hash = Self::hash_key(layout, buffers);
    let bucket = self.map.get(&hash)?;
    if bucket.head.matches(layout, buffers) {
      return Some(&bucket.head.bind_group);
    }
    bucket.more.iter().find(|e| e.matches(layout, buffers)).map(|e| &e.bind_group)
  }

  fn insert(
    &mut self,
    layout: wgpu::BindGroupLayout,
    buffers: &[&Buffer],
    bg: BindGroup,
  ) -> &BindGroup {
    use std::collections::hash_map::Entry;
    if self.entries >= 2048 {
      self.clear();
    }
    let hash = Self::hash_key(&layout, buffers);
    self.entries += 1;
    let entry = GroupEntry { layout, buffers: GroupBuffers::new(buffers), bind_group: bg };
    match self.map.entry(hash) {
      Entry::Occupied(slot) => slot.into_mut().more.push(entry),
      Entry::Vacant(slot) => {
        slot.insert(GroupBucket { head: entry, more: Vec::new() });
      }
    }
    let bucket = self.map.get(&hash).expect("just inserted");
    bucket.more.last().map_or(&bucket.head.bind_group, |e| &e.bind_group)
  }
}

/// Submissions a call may make (slots in `Gpu::marks`).
const MARKS: u64 = 512;

/// The GPU a [`Model`](crate::Model) runs on, and the graphics API it reaches it through, as the
/// driver reports them when the model loads; or the Neural Engine. See
/// [`Model::device`](crate::Model::device).
///
/// `Display` gives a line for logs and settings screens, such as
/// `NVIDIA GeForce RTX 4060 Laptop GPU (Vulkan, discrete)` or `Apple M2 Neural Engine (Core ML)`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct Device {
  /// The adapter's name, such as `Apple M2` or `NVIDIA GeForce RTX 4060 Laptop GPU`. The driver
  /// chooses it: no format is promised, and it may change with a driver update.
  pub name: String,
  /// The graphics API the model runs through.
  pub api: Api,
  /// Whether the adapter is a discrete, integrated or software GPU.
  pub kind: DeviceKind,
  /// The driver's name and version as the driver reports them, such as `NVIDIA 591.44` on Vulkan
  /// or `32.0.15.9144` on DX12. No format is promised; empty when the driver reports neither, as
  /// on Metal.
  pub driver: String,
  /// The kernels wavo runs on the adapter: from [`devices`](crate::devices), those its features
  /// allow; from [`Model::device`](crate::Model::device), the GEMM's after its probe at load,
  /// which falls back to [`Kernels::Portable`] when the driver computes it wrong (other fast
  /// kernels fall back one by one).
  pub kernels: Kernels,
  /// Fast kernel tiers or pipelines rejected at load (compile or probe failures). Empty from
  /// [`devices`](crate::devices), which creates no device and compiles no shaders, and empty when
  /// every attempted kernel passed.
  pub rejected: Vec<KernelRejection>,
}

/// An IEEE 754 `f32` value captured from a GPU probe dispatch.
///
/// Equality and hashing compare the raw bit pattern ([`Self::to_bits`]), preserving `NaN`, `-0.0`,
/// and non-finite driver output without violating [`Eq`] or [`Hash`].
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct ProbeFloat(u32);

impl ProbeFloat {
  /// Wraps `value` using its IEEE 754 bit representation.
  pub const fn new(value: f32) -> Self {
    Self(value.to_bits())
  }

  /// Returns the wrapped `f32` value.
  pub const fn get(self) -> f32 {
    f32::from_bits(self.0)
  }

  /// Returns the raw IEEE 754 bit pattern.
  pub const fn to_bits(self) -> u32 {
    self.0
  }
}

impl From<f32> for ProbeFloat {
  fn from(value: f32) -> Self {
    Self::new(value)
  }
}

impl From<ProbeFloat> for f32 {
  fn from(value: ProbeFloat) -> Self {
    value.get()
  }
}

impl std::fmt::Debug for ProbeFloat {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    std::fmt::Debug::fmt(&self.get(), f)
  }
}

impl std::fmt::Display for ProbeFloat {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    std::fmt::Display::fmt(&self.get(), f)
  }
}

/// Subgroup layout `[subgroup_size, num_subgroups]` reported by a GPU probe dispatch.
///
/// Fields are stored as [`ProbeFloat`] so unexpected `NaN`, non-integer, or `-0.0` probe outputs
/// are preserved while keeping [`Device`] total for [`Eq`] and [`Hash`].
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct SubgroupLayout {
  /// Lanes per subgroup reported by the probe.
  pub size: ProbeFloat,
  /// Subgroups per workgroup reported by the probe.
  pub count: ProbeFloat,
}

impl SubgroupLayout {
  /// Creates a layout from `size` (lanes per subgroup) and `count` (subgroups per workgroup).
  pub const fn new(size: f32, count: f32) -> Self {
    Self { size: ProbeFloat::new(size), count: ProbeFloat::new(count) }
  }
}

impl From<[f32; 2]> for SubgroupLayout {
  fn from([size, count]: [f32; 2]) -> Self {
    Self::new(size, count)
  }
}

impl std::fmt::Debug for SubgroupLayout {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("SubgroupLayout")
      .field("size", &self.size.get())
      .field("count", &self.count.get())
      .finish()
  }
}

impl std::fmt::Display for SubgroupLayout {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    write!(f, "[{:?}, {:?}]", self.size.get(), self.count.get())
  }
}

/// Identifier for a GPU kernel, fast tier, or probe group tracked in [`Device::rejected`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum KernelId {
  /// Non-cooperative `gemm_f16.wgsl` kernel.
  GemmF16,
  /// Compact 16 KiB `gemm_f16_16k.wgsl` kernel with exact overflow fallback.
  GemmF16Compact,
  /// Compact 16 KiB `relative_16k.wgsl` attention kernel.
  Relative16k,
  /// Subgroup / packed-f16 `relative_f16.wgsl` attention kernel.
  RelativeF16,
  /// Non-cooperative subgroup `flash_sg.wgsl` attention kernel.
  FlashSg,
  /// 8×8 cooperative-matrix fast kernel bundle.
  FastMatrix8,
  /// 16×16 cooperative-matrix fast kernel bundle.
  FastMatrix16,
  /// Cooperative-matrix `gemm_fast.wgsl` kernel.
  GemmFast,
  /// Metal 4 tensor API `gemm_tensor.metal` kernel.
  GemmTensor,
  /// Metal simdgroup `gemm_simd.metal` kernel.
  GemmSimd,
  /// Cooperative-matrix `layer_norm` fast kernel.
  LayerNormFast,
  /// Cooperative-matrix `conv_glu` fast kernel.
  ConvGluFast,
  /// Cooperative-matrix `flash` attention fast kernel.
  FlashFast,
  /// Cooperative-matrix relative attention fast kernel.
  RelativeFast,
  /// Subgroup-reduction `ops` shader module.
  OpsSg,
  /// Subgroup-reduction `layer_norm` kernel.
  LayerNormSg,
  /// Subgroup-reduction LayerNorm-mode `conv_glu` kernel.
  ConvGluLnSg,
  /// Lazy subgroup `flash_causal` decoder attention kernel.
  FlashCausal,
  /// Lazy subgroup `layer_norm` decoder kernel.
  DecoderLayerNormSg,
  /// Combined non-cooperative probe submission.
  NonCoopProbe,
  /// Combined cooperative fast-kernel probe submission.
  FastProbe,
}

impl std::fmt::Display for KernelId {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    let name = match self {
      Self::GemmF16 => "gemm_f16",
      Self::GemmF16Compact => "gemm_f16_compact",
      Self::Relative16k => "relative_16k",
      Self::RelativeF16 => "relative_f16",
      Self::FlashSg => "flash_sg",
      Self::FastMatrix8 => "fast(matrix8)",
      Self::FastMatrix16 => "fast(matrix16)",
      Self::GemmFast => "gemm_fast",
      Self::GemmTensor => "gemm_tensor",
      Self::GemmSimd => "gemm_simd",
      Self::LayerNormFast => "layer_norm_fast",
      Self::ConvGluFast => "conv_glu_fast",
      Self::FlashFast => "flash_fast",
      Self::RelativeFast => "relative_fast",
      Self::OpsSg => "ops_sg",
      Self::LayerNormSg => "layer_norm_sg",
      Self::ConvGluLnSg => "conv_glu_ln_sg",
      Self::FlashCausal => "flash_causal",
      Self::DecoderLayerNormSg => "decoder.layer_norm_sg",
      Self::NonCoopProbe => "non_coop probe",
      Self::FastProbe => "fast probe",
    };
    f.write_str(name)
  }
}

/// Why a GPU kernel, fast tier, or probe was rejected at load or first use.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum RejectionReason {
  /// Shader or pipeline compilation failed with the driver or validator message.
  Compile(String),
  /// A subgroup-layout probe reported an unexpected `[subgroup_size, num_subgroups]` pair.
  ///
  /// `expected` is `Some` when the kernel requires one exact layout and `None` when any
  /// row-aligned layout with at least 8 lanes is accepted.
  ProbeLayout {
    /// Layout returned by the probe dispatch.
    got: SubgroupLayout,
    /// Required layout, or `None` for row-aligned subgroup checks.
    expected: Option<SubgroupLayout>,
  },
  /// A two-element numeric probe returned unexpected output values (for example `gemm_f16`'s
  /// binary16 overflow check expecting `[65536.0, 2.0]`).
  ProbeValues {
    /// Values returned by the probe dispatch.
    got: [ProbeFloat; 2],
    /// Values required by the probe.
    expected: [ProbeFloat; 2],
  },
  /// A matrix-product probe produced output different from the expected result.
  ProbeOutputMismatch,
  /// Probe upload, submission, poll, map, or readback failed.
  DeviceError(String),
}

impl std::fmt::Display for RejectionReason {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    match self {
      Self::Compile(err) | Self::DeviceError(err) => f.write_str(err),
      Self::ProbeLayout { got, expected: Some(expected) } => {
        write!(f, "probe: got {got}, expected {expected}")
      }
      Self::ProbeLayout { got, expected: None } => {
        write!(f, "probe: subgroup layout {got}")
      }
      Self::ProbeValues { got, expected } => {
        write!(
          f,
          "probe: got [{:?}, {:?}], expected [{:?}, {:?}]",
          got[0], got[1], expected[0], expected[1]
        )
      }
      Self::ProbeOutputMismatch => f.write_str("probe output mismatch"),
    }
  }
}

/// A kernel, fast tier, or probe rejected during device initialization or lazy compilation.
///
/// `Display` formats as `<kernel>: <reason>`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct KernelRejection {
  /// The rejected kernel, tier, or probe group.
  pub kernel: KernelId,
  /// Why it was rejected.
  pub reason: RejectionReason,
}

impl KernelRejection {
  /// Creates a rejection record for `kernel` and `reason`.
  pub const fn new(kernel: KernelId, reason: RejectionReason) -> Self {
    Self { kernel, reason }
  }
}

impl std::fmt::Display for KernelRejection {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    write!(f, "{}: {}", self.kernel, self.reason)
  }
}

/// The graphics API a [`Device`] is reached through.
///
/// wavo picks it as [`Model::device`](crate::Model::device) describes; wgpu's `WGPU_BACKEND`
/// environment variable (`vulkan`, `metal` or `dx12`) overrides the choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Api {
  /// Apple's Metal, on macOS.
  Metal,
  /// Vulkan, on Linux and Windows.
  Vulkan,
  /// Direct3D 12, on Windows without a Vulkan driver.
  Dx12,
  /// Apple's Core ML, which runs a model on the Neural Engine.
  CoreMl,
  /// None: wavo's own kernels on the CPU ([`Backend::Cpu`](crate::Backend::Cpu)).
  Cpu,
}

/// The kind of adapter a [`Device`] is, as the driver reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DeviceKind {
  /// A GPU with its own memory, such as a desktop or laptop graphics card.
  DiscreteGpu,
  /// A GPU that shares the system's memory, such as Apple Silicon's or an Intel iGPU.
  IntegratedGpu,
  /// A GPU emulated on the CPU, such as WARP on Windows or llvmpipe on Linux: it works, but much
  /// slower than a real GPU.
  SoftwareGpu,
  /// A virtual GPU (in a virtual machine) or one the driver doesn't classify.
  OtherGpu,
  /// The Neural Engine of an Apple Silicon Mac, reached through Core ML: see
  /// [`Backend::NeuralEngine`](crate::Backend::NeuralEngine).
  NeuralEngine,
  /// The CPU: see [`Backend::Cpu`](crate::Backend::Cpu).
  Cpu,
}

/// The kernels wavo runs on a [`Device`], chosen at load from the adapter's features: a fast tier
/// replaces portable kernels on the hardware it targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Kernels {
  /// Portable WGSL, which runs on any adapter.
  Portable,
  /// Subgroup kernels on 8×8 cooperative matrices of F32 and F16: Apple GPUs.
  Matrix8,
  /// The GEMM and flash attention on 16×16 F16 cooperative matrices: NVIDIA and RADV Wave64 GPUs.
  Matrix16,
  /// [`Matrix8`](Self::Matrix8) with the GEMM on the Metal 4 tensor API: Apple M5 / A19 and newer.
  Tensor,
  /// No wavo kernels: on the [`NeuralEngine`](DeviceKind::NeuralEngine), the encoder is a Core ML
  /// program (F16 with 8-bit weights) that the system compiles.
  CoreMl,
  /// wavo's kernels on the [`Cpu`](DeviceKind::Cpu): AVX2 and FMA on x86_64, NEON on ARM.
  Cpu,
}

/// The GPU adapters for [`crate::devices`], the one `adapter()` picks first, at least up to
/// index `upto` (see `adapters`).
pub fn devices(upto: usize) -> Result<Vec<Device>> {
  Ok(adapters(upto)?.iter().map(|a| Device::new(&a.get_info(), kernels(a))).collect())
}

/// The adapters in the order of [`devices`], at least up to index `upto`: the one `adapter()`
/// picks, the others of its instance (Vulkan and Metal, or DX12 only), then DX12's when `upto`
/// is past them. Enumerating on the picked adapter's instance saves a second Vulkan instance,
/// and DX12's only starts when needed: each takes tens of milliseconds on Windows.
fn adapters(upto: usize) -> Result<Vec<wgpu::Adapter>> {
  let (instance, first) = picked()?;
  let info = first.get_info();
  let mut all = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()));
  // One of them: two identical GPUs may report the same info.
  if let Some(i) = all.iter().position(|a| a.get_info() == info) {
    all.remove(i);
  }

  all.insert(0, first);
  if upto >= all.len() && info.backend != wgpu::Backend::Dx12 {
    let dx12 = self::instance(wgpu::Backends::DX12);
    all.extend(pollster::block_on(dx12.enumerate_adapters(wgpu::Backends::DX12)));
  }

  Ok(all)
}

/// The adapter at `index` of [`devices`], else the one `adapter()` picks.
fn adapter_at(index: Option<usize>) -> Result<wgpu::Adapter> {
  let i = match index {
    None | Some(0) => return adapter(),
    Some(i) => i,
  };
  let mut all = adapters(i)?;
  if i >= all.len() {
    let n = all.len();
    return Err(Error::Gpu(format!("no GPU at index {i}: wavo::devices() lists {n}")));
  }

  Ok(all.swap_remove(i))
}

/// The kernels `adapter`'s features allow, before their probes.
fn kernels(adapter: &wgpu::Adapter) -> Kernels {
  choose_kernels(&AdapterFacts::from(adapter)).kernels()
}

impl Device {
  /// The warning for a GPU emulated on the CPU, the one wavo's CLI prints; `None` for a real GPU.
  pub fn warning(&self) -> Option<String> {
    let fix =
      if cfg!(windows) { "install the GPU's driver" } else { "install the GPU's Vulkan driver" };
    let msg = "is a software GPU, emulated on the CPU: expect 10-50x slower transcription";
    (self.kind == DeviceKind::SoftwareGpu).then(|| format!("{} {msg}; {fix}", self.name))
  }

  /// The device of an adapter from `adapter()` or `devices()`.
  fn new(info: &wgpu::AdapterInfo, kernels: Kernels) -> Self {
    let api = match info.backend {
      wgpu::Backend::Metal => Api::Metal,
      wgpu::Backend::Vulkan => Api::Vulkan,
      wgpu::Backend::Dx12 => Api::Dx12,
      backend => unreachable!("adapter() doesn't request {backend:?}"),
    };
    let kind = match info.device_type {
      wgpu::DeviceType::DiscreteGpu => DeviceKind::DiscreteGpu,
      wgpu::DeviceType::IntegratedGpu => DeviceKind::IntegratedGpu,
      wgpu::DeviceType::Cpu => DeviceKind::SoftwareGpu,
      wgpu::DeviceType::VirtualGpu | wgpu::DeviceType::Other => DeviceKind::OtherGpu,
    };
    let driver = [info.driver.trim(), info.driver_info.trim()];
    let driver = driver.into_iter().filter(|s| !s.is_empty()).collect::<Vec<_>>().join(" ");
    Self { name: info.name.clone(), api, kind, driver, kernels, rejected: Vec::new() }
  }
}

impl std::fmt::Display for Device {
  fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
    let api = match self.api {
      Api::Metal => "Metal",
      Api::Vulkan => "Vulkan",
      Api::Dx12 => "DX12",
      Api::CoreMl => "Core ML",
      Api::Cpu => return write!(f, "{} ({})", self.name, self.driver),
    };
    let kind = match self.kind {
      DeviceKind::DiscreteGpu => "discrete",
      DeviceKind::IntegratedGpu => "integrated",
      DeviceKind::SoftwareGpu => "software",
      DeviceKind::OtherGpu => "other",
      DeviceKind::NeuralEngine | DeviceKind::Cpu => return write!(f, "{} ({api})", self.name),
    };
    write!(f, "{} ({api}, {kind})", self.name)
  }
}

/// A lazily built value behind a mutex, rebuilt in place when it no longer fits its use.
pub(crate) struct ArenaSlot<T>(Mutex<Option<T>>);

impl<T> ArenaSlot<T> {
  pub(crate) const fn new() -> Self {
    Self(Mutex::new(None))
  }

  /// Locks the slot and returns its value if `keep` accepts it. Otherwise drops the old value
  /// before `build` runs, so its GPU buffers are freed before the new ones are allocated, and
  /// recovers a poisoned lock since a half-built value is no worse than none.
  pub(crate) fn get_or_rebuild(
    &self,
    keep: impl FnOnce(&T) -> bool,
    build: impl FnOnce() -> T,
  ) -> MutexGuard<'_, Option<T>> {
    let mut slot = self.0.lock().unwrap_or_else(PoisonError::into_inner);
    if slot.as_ref().is_some_and(keep) {
      return slot;
    }
    drop(slot.take());
    *slot = Some(build());
    slot
  }
}

pub struct Gpu {
  /// What `Model::device` reports.
  info: Device,
  device: wgpu::Device,
  queue: wgpu::Queue,
  /// Usage of weight buffers. On unified memory they are also `MAP_WRITE`, so filling their
  /// mapping writes the buffer itself: no staging copy. Else `COPY_DST`, for those copies.
  weights: wgpu::BufferUsages,
  /// Shared `Abi<Gemm>` used across portable F32 GEMM, `gemm_wide`, `FastGemm`, Metal GEMMs, and
  /// `GemvKernels`.
  gemm_abi: kernel::Abi<kernels::Gemm>,
  kernels: Portable,
  fast: Fast,
  /// Bound for a writable output a dispatch doesn't use, so no writable binding aliases another.
  spare: Buffer,
  /// Partial (value_bits, index) pairs for two-stage `Pass::argmax`.
  argmax_part: Buffer,
  /// Overflow indirect-args, workgroup bitmask, and reset kernel for compact `gemm_f16_16k.wgsl`.
  compact_ovf: Option<OverflowGuard>,
  /// One slot per submission of a call, set to the call's number when its work is done. A driver
  /// may cancel a long submission and report success (i915 does after 20 s), which would read
  /// back the previous call's output; a slot without the number makes the call an error instead.
  marks: Buffer,
  marks_read: Buffer,
  /// The last call's number.
  calls: AtomicU32,
  /// Bytes of weights staged since the last submission (see `Gpu::filled`).
  pending: AtomicU64,
  /// Held from a call's first submission to its readback: calls share `marks`.
  busy: Mutex<()>,
  /// The first device-lost or uncaptured wgpu error, reported by the next call.
  failure: Arc<Mutex<Option<String>>>,
  /// Fast kernel compile errors from lazily initialized pipelines (such as `Gpu::decoder`).
  lazy_rejected: Mutex<Vec<KernelRejection>>,
  /// The tensor GEMM's input as f16, grown to the largest so far (bind groups keep older ones).
  halves: ArenaSlot<Buffer>,
  /// Fallback `[heads][t][t]` scratch buffer allocated only if lazy flash attention fails after
  /// [`Self::scores_len`] returned `1`.
  scores_fallback: ArenaSlot<Buffer>,
  /// Adapter's `[subgroup_min_size, subgroup_max_size]`.
  subgroups: [u32; 2],
  /// Subgroup width proven by a probe dispatch (fixes `wgpu-hal` Metal's hardcoded min size 4).
  probed_wave: Option<u32>,
  /// Test-only `Backend::Noop` probe-accept mode so CI dispatches fast/F16/compact paths through
  /// `Pass` and `wgpu-core` validation without a physical GPU.
  #[cfg(test)]
  accept_noop_probes: bool,
  /// Dedicated VRAM reported by the OS for this adapter, when available (Linux DRM sysfs).
  vram_bytes: Vram,
  /// Opt-in Vulkan driver pipeline cache (saved atomically on drop when `WAVO_PIPELINE_CACHE` is
  /// enabled).
  pipeline_cache: Option<cache::PipelineCacheHandle>,
  /// Linear uploads, when a test asked for them before this device was created.
  #[cfg(all(test, feature = "hub"))]
  packed: Option<Arc<Mutex<Vec<WeightBytes>>>>,
}

/// One linear upload. `weight` and `scales` are the resident buffer sizes, including rows padded
/// to a multiple of 64.
#[cfg(all(test, feature = "hub"))]
pub(crate) struct WeightBytes {
  /// Rows stored, before that pad.
  pub rows: usize,
  /// Rows allocated.
  pub n: usize,
  /// Weights in a row.
  pub k: usize,
  /// GEMM index: 0 F32, 1 F16, 2 Q8_0, 3 Q5_0, 4 Q4_0, 5 Q4_1, 6 Q5_1, 7 Q4_K, 8 Q6_K, 9 Q5_K.
  pub ty: usize,
  /// Bytes of the weight buffer.
  pub weight: u64,
  /// Bytes of the scale buffer, 0 when the type has none.
  pub scales: u64,
}

#[cfg(all(test, feature = "hub"))]
thread_local! {
  static PACK_NEXT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The next device records each linear upload into [`Gpu::weight_bytes`].
#[cfg(all(test, feature = "hub"))]
pub(crate) fn record_weights() -> WeightGuard {
  PACK_NEXT.with(|c| c.set(true));
  WeightGuard
}

/// Clears [`record_weights`] if the device was never created.
#[cfg(all(test, feature = "hub"))]
pub(crate) struct WeightGuard;

#[cfg(all(test, feature = "hub"))]
impl Drop for WeightGuard {
  fn drop(&mut self) {
    PACK_NEXT.with(|c| c.set(false));
  }
}

#[cfg(all(test, feature = "hub"))]
fn armed_weights() -> Option<Arc<Mutex<Vec<WeightBytes>>>> {
  PACK_NEXT.with(|c| c.take().then(|| Arc::new(Mutex::new(Vec::new()))))
}

mod tiers;
use tiers::{
  ByWeight, CompileResult, Decoder, Fast, FastAttention, FastGemm, FastPipelines, FastRelative,
  FastTier, GemmPair, GemmWeight, LazyConvGlu, MatrixSize, MetalGemm, OverflowGuard, Portable,
  PortableGemm, PortableTile, ProbeSpec, TensorGemm, compile_fast, keep_or_reject, try_compile,
};

/// Uploaded weights of a [`Linear`] layer, pairing packed data with its required block scales.
enum LinearWeight {
  F32(Buffer),
  F16(Buffer),
  Q8_0 {
    data: Buffer,
    scales: Buffer,
  },
  /// A packed quantized type: its packed format, weight data and block scales.
  Quant {
    kind: PackedWeight,
    data: Buffer,
    scales: Buffer,
  },
}

impl LinearWeight {
  const fn kind(&self) -> GemmWeight {
    match self {
      Self::F32(_) => GemmWeight::F32,
      Self::F16(_) => GemmWeight::F16,
      Self::Q8_0 { .. } => GemmWeight::Q8_0,
      Self::Quant { kind, .. } => kind.gemm_weight(),
    }
  }

  const fn buffer(&self) -> &Buffer {
    match self {
      Self::F32(b) | Self::F16(b) | Self::Q8_0 { data: b, .. } | Self::Quant { data: b, .. } => b,
    }
  }

  const fn scales(&self) -> Option<&Buffer> {
    match self {
      Self::Q8_0 { scales, .. } | Self::Quant { scales, .. } => Some(scales),
      Self::F32(_) | Self::F16(_) => None,
    }
  }
}

/// A linear layer `y = x·Wᵀ + b` with `W` row-major `[n][k]`, kept in its GGUF type. Q8_0 is
/// int8 data (4 per u32) plus one f16 scale per 32 weights. Q5_0 and Q5_1 are 5-bit codes in
/// weight order, 24 bytes per 32. Q4_0 and Q4_1 are nibbles in weight order, 16 bytes per 32.
/// Q4_K is interleaved 8-weight nibble words (`byte b` = weights `b` low, `b + 4` high; 128 bytes
/// per 256), plus a 20-byte scale record (f16 scale, f16 minimum, eight decoded scales and eight
/// minimums). Q6_K is planar unsigned 6-bit codes (`code + 32`: 128 bytes of interleaved nibbles,
/// 64 bytes of high 2-bit crumbs, 192 bytes per 256), plus an f16 superblock scale and sixteen i8
/// scales (20 bytes). Q5_K is planar 5-bit codes 0..31 (128 bytes of interleaved nibbles, 32 bytes
/// of high bits, 160 bytes per 256), plus the 20-byte scale record.
/// The file's 5-bit codes are expanded at upload.
/// Q8_0, Q5_0 and Q4_0 share one f16 scale per block. Q4_1 and Q5_1 store an f16 minimum beside it.
pub struct Linear {
  /// Rows of `W`, padded to a multiple of 64 for the tile reads.
  n: usize,
  /// Output columns: the rows of `W` when a multiple of 32, else `n`.
  cols: usize,
  /// GEMM inner size: the stored row rounded up to a multiple of 32.
  k: usize,
  /// Stored Q4 or Q5 row width when it is shorter than `k`. 0 when the stored row is already
  /// `k` wide.
  src_k: usize,
  /// Outputs written a second time after the `cols` others, with their own bias.
  dual: usize,
  /// Whether every weight in `W` is guaranteed finite within binary16 range (`|w| <= 65504`).
  fits_f16: bool,
  weight: LinearWeight,
  bias: Buffer,
}

impl Linear {
  /// Output columns: the rows of `W` (padded to a multiple of 64 unless a multiple of 32), and
  /// the dual outputs.
  pub fn width(&self) -> usize {
    self.cols + self.dual
  }
}

/// One contiguous same-type slice of a split [`StackedLinear`] projection.
pub(crate) struct LinearSlice {
  linear: Linear,
  col_off: usize,
  cols: usize,
}

/// One or more consecutive same-type [`Linear`] projections stacked into a single output width.
/// Single-type models store [`Self::Single`] (zero extra dispatch or scratch); mixed-type
/// `Q4_K_M` models store [`Self::Split`], keeping each tensor in its original GGUF quantization
/// without re-quantizing or inflating.
pub(crate) enum StackedLinear {
  Single(Linear),
  Split { parts: Vec<LinearSlice>, total: usize, scratch_width: usize },
}

impl StackedLinear {
  /// Output width of the stacked projection.
  pub(crate) fn width(&self) -> usize {
    match self {
      Self::Single(l) => l.width(),
      Self::Split { total, .. } => *total,
    }
  }

  /// Required scratch width per row when split (`0` when single).
  pub(crate) fn scratch_width(&self) -> usize {
    match self {
      Self::Single(_) => 0,
      Self::Split { scratch_width, .. } => *scratch_width,
    }
  }
}

/// Per-channel weights and biases: a LayerNorm's gain and bias, a per-channel affine `x·w + b`, or
/// a depthwise conv's taps and bias.
pub struct Channels {
  w: Buffer,
  b: Buffer,
}

/// The norm after the Conformer conv module's depthwise conv.
#[derive(Clone, Copy, PartialEq)]
pub enum ConvNorm {
  LayerNorm,
  /// `x·g + b`: BatchNorm folded at load.
  Affine,
}

#[derive(Clone, Copy)]
pub enum Epilogue {
  Bias,
  Silu,
  Relu,
  /// `c += alpha · (a·Wᵀ + b)`
  Residual(f32),
  Gelu,
  /// `c += GELU(a·Wᵀ + b)`
  GeluResidual,
  Tanh,
  /// GigaAM Zapformer's SwishR: `silu(0.6832·v − 0.3160) − 0.01290·v + 0.1332`.
  SwishR,
  /// GigaAM Zapformer's SwishL (its ConvNeXt block): `silu(0.6395·v − 2.0870) − 0.02101·v +
  /// 0.2303`.
  SwishL,
}

impl Epilogue {
  /// Shared MSL epilogue mode constant names and integer values.
  pub(in crate::gpu) const MSL_MODES: [(&'static str, u32); 9] = [
    ("EPI_BIAS", 0),
    ("EPI_SILU", 1),
    ("EPI_RELU", 2),
    ("EPI_RESIDUAL", 3),
    ("EPI_GELU", 4),
    ("EPI_GELU_RESIDUAL", 5),
    ("EPI_TANH", 6),
    ("EPI_SWISH_R", 7),
    ("EPI_SWISH_L", 8),
  ];

  /// The kernels' mode and alpha.
  fn params(self) -> [u32; 2] {
    let mode = |i: usize| Self::MSL_MODES[i].1;
    match self {
      Epilogue::Bias => [mode(0), 0],
      Epilogue::Silu => [mode(1), 0],
      Epilogue::Relu => [mode(2), 0],
      Epilogue::Residual(alpha) => [mode(3), alpha.to_bits()],
      Epilogue::Gelu => [mode(4), 0],
      Epilogue::GeluResidual => [mode(5), 0],
      Epilogue::Tanh => [mode(6), 0],
      Epilogue::SwishR => [mode(7), 0],
      Epilogue::SwishL => [mode(8), 0],
    }
  }
}

impl Gpu {
  /// The device on the adapter at `index` of [`devices`] (by default the one `adapter()` picks),
  /// with the fast kernels that pass their probes, or only the portable ones.
  pub fn new(fast: bool, index: Option<usize>) -> Result<Self> {
    let value = std::env::var_os("WAVO_KERNELS").filter(|_| fast);
    let forced = Forced::parse(value.as_ref().map(|v| v.to_string_lossy()).as_deref())?;
    let adapter = adapter_at(index)?;
    let adapter_info = adapter.get_info();
    let facts = AdapterFacts::from_adapter(&adapter, &adapter_info);
    let plan = KernelPlan::resolve(fast, forced, &facts, &adapter_info.name)?;
    let max_lds = (forced == Some(Forced::Compact)).then_some(16384);
    let gpu = Self::from_plan_inner(&adapter, &adapter_info, &facts, plan, max_lds, false)?;
    if let Some(forced) = forced.filter(|f| !f.kept(&gpu.fast)) {
      return Err(Error::Gpu(format!("WAVO_KERNELS: {forced:?} failed a probe")));
    }
    Ok(gpu)
  }

  #[cfg(test)]
  fn from_plan(
    adapter: &wgpu::Adapter,
    adapter_info: &wgpu::AdapterInfo,
    facts: &AdapterFacts,
    plan: KernelPlan,
  ) -> Result<Self> {
    Self::from_plan_inner(adapter, adapter_info, facts, plan, None, false)
  }

  #[cfg(test)]
  fn from_plan_noop_accepted(
    adapter: &wgpu::Adapter,
    adapter_info: &wgpu::AdapterInfo,
    facts: &AdapterFacts,
    plan: KernelPlan,
    max_lds_cap: Option<u32>,
  ) -> Result<Self> {
    assert_eq!(adapter.get_info().backend, wgpu::Backend::Noop);
    Self::from_plan_inner(adapter, adapter_info, facts, plan, max_lds_cap, true)
  }

  fn from_plan_inner(
    adapter: &wgpu::Adapter,
    adapter_info: &wgpu::AdapterInfo,
    facts: &AdapterFacts,
    plan: KernelPlan,
    max_lds_cap: Option<u32>,
    accept_noop_probes: bool,
  ) -> Result<Self> {
    if accept_noop_probes {
      assert_eq!(adapter.get_info().backend, wgpu::Backend::Noop);
    }
    let info = Device::new(adapter_info, Kernels::Portable);
    let mappable = facts.mappable();
    let cache_dir = cache::resolve_cache_dir(std::env::var_os("WAVO_PIPELINE_CACHE").as_deref());
    let mut features = plan.required_features();
    if mappable {
      features |= wgpu::Features::MAPPABLE_PRIMARY_BUFFERS;
    }
    if cache_dir.is_some() && adapter.features().contains(wgpu::Features::PIPELINE_CACHE) {
      features |= wgpu::Features::PIPELINE_CACHE;
    }
    let supported = adapter.limits();
    let max_lds = max_lds_cap.map_or(supported.max_compute_workgroup_storage_size, |cap| {
      supported.max_compute_workgroup_storage_size.min(cap)
    });
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
      required_features: features,
      required_limits: wgpu::Limits {
        max_immediate_size: 32,
        max_buffer_size: supported.max_buffer_size,
        max_storage_buffer_binding_size: supported.max_storage_buffer_binding_size,
        max_compute_workgroup_storage_size: max_lds,
        // Compute-only: don't fail on mobile drivers (e.g. PowerVR) reporting < 16.
        max_inter_stage_shader_variables: 16.min(supported.max_inter_stage_shader_variables),
        ..Default::default()
      },
      // SAFETY: cooperative matrices are only used by the bundled kernels, after a probe.
      experimental_features: if plan.fast_tier().is_some() {
        unsafe { wgpu::ExperimentalFeatures::enabled() }
      } else {
        wgpu::ExperimentalFeatures::disabled()
      },
      // Vulkan suballocates from smaller blocks (8–64 MiB, not 128–256): ~200 MiB less for
      // GigaAM on an Intel iGPU at the same speed. Metal ignores it.
      memory_hints: wgpu::MemoryHints::MemoryUsage,
      ..Default::default()
    }))?;
    let failure = Arc::new(Mutex::new(None));
    let f = failure.clone();
    device.on_uncaptured_error(Arc::new(move |e| fail(&f, e.to_string())));
    let f = failure.clone();
    device.set_device_lost_callback(move |_, message| fail(&f, format!("device lost: {message}")));
    let pipeline_cache = cache_dir.as_deref().and_then(|dir| {
      let src_hash = cache::fnv1a_64(
        format!("{}:{}", env!("CARGO_PKG_VERSION"), cache::SCHEMA_VERSION).as_bytes(),
      );
      cache::PipelineCacheHandle::open(&device, adapter_info, src_hash, Some(dir))
    });
    let pipe_cache = pipeline_cache.as_ref().map(cache::PipelineCacheHandle::get);
    let gemm_abi = kernel::Abi::<kernels::Gemm>::new(&device);
    let (kernels, mut rejected) =
      Portable::new(&device, &gemm_abi, plan.portable_gemm_mode(), pipe_cache)?;
    let op_facts = kernel::Facts::from_device(adapter_info.backend, &device, facts.subgroups, None);

    // The fast kernels compile on a second thread meanwhile.
    let (compiled, mut fast_rejected) = std::thread::scope(|s| {
      s.spawn(|| {
        let mut rejected = Vec::new();
        let compiled = match plan {
          KernelPlan::Portable(_) | KernelPlan::NonCoop { subgroup_attention: false, .. } => {
            CompiledFast::None
          }
          KernelPlan::NonCoop { subgroup_attention: true, .. } => {
            let mut fl_sk = Vec::new();
            let flash = kernels::FLASH_SG
              .choose_cached(&device, &op_facts, pipe_cache, &mut fl_sk)
              .map(FastAttention::Subgroup);
            if flash.is_none() {
              for (_, r) in fl_sk {
                if let Some(kr) = r.kernel_rejection() {
                  rejected.push(kr);
                }
              }
            }
            CompiledFast::Subgroup { flash }
          }
          KernelPlan::Matrix8(gemm) => {
            let fast = keep_or_reject(
              compile_fast(&device, FastTier::Matrix8, &op_facts, &kernels.ops, pipe_cache),
              KernelId::FastMatrix8,
              &mut rejected,
            )
            .map(Box::new);
            let metal_gemm = match gemm {
              Metal8Gemm::Coop => None,
              Metal8Gemm::Tensor => keep_or_reject(
                compile_tensor(&device, &gemm_abi, pipe_cache).map(MetalGemm::Tensor),
                KernelId::GemmTensor,
                &mut rejected,
              ),
              Metal8Gemm::Simd => keep_or_reject(
                compile_simd(&device, &gemm_abi, pipe_cache).map(MetalGemm::Simd),
                KernelId::GemmSimd,
                &mut rejected,
              ),
            };
            CompiledFast::Coop { tier: FastTier::Matrix8, fast, metal_gemm }
          }
          KernelPlan::Matrix16(m16) => CompiledFast::Coop {
            tier: FastTier::Matrix16(m16),
            fast: keep_or_reject(
              compile_fast(&device, FastTier::Matrix16(m16), &op_facts, &kernels.ops, pipe_cache),
              KernelId::FastMatrix16,
              &mut rejected,
            )
            .map(Box::new),
            metal_gemm: None,
          },
        };
        (compiled, rejected)
      })
      .join()
      .unwrap()
    });
    rejected.append(&mut fast_rejected);
    let weights = wgpu::BufferUsages::STORAGE
      | if mappable { wgpu::BufferUsages::MAP_WRITE } else { wgpu::BufferUsages::COPY_DST };
    let buffer = |size, usage| {
      device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage,
        mapped_at_creation: false,
      })
    };
    let spare = buffer(4, wgpu::BufferUsages::STORAGE);
    let marks = buffer(MARKS * 4, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let marks_read = buffer(MARKS * 4, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    let argmax_part = buffer(64 * 2 * 4, wgpu::BufferUsages::STORAGE);
    let compact_ovf = kernels.gemm.is_compact().then(|| OverflowGuard::new(&device, pipe_cache));
    let vram_bytes = detect_vram_bytes(&adapter.get_info());
    let mut gpu = Self {
      info,
      device,
      queue,
      weights,
      gemm_abi,
      kernels,
      fast: Fast::default(),
      spare,
      argmax_part,
      compact_ovf,
      marks,
      marks_read,
      calls: AtomicU32::new(0),
      pending: AtomicU64::new(0),
      busy: Mutex::new(()),
      failure,
      lazy_rejected: Mutex::new(Vec::new()),
      halves: ArenaSlot::new(),
      scores_fallback: ArenaSlot::new(),
      subgroups: facts.subgroups,
      probed_wave: None,
      #[cfg(test)]
      accept_noop_probes,
      vram_bytes,
      pipeline_cache,
      #[cfg(all(test, feature = "hub"))]
      packed: armed_weights(),
    };
    match compiled {
      CompiledFast::None => gpu.probe_non_coop_fast(None, false, &mut rejected),
      CompiledFast::Subgroup { flash } => gpu.probe_non_coop_fast(flash, true, &mut rejected),
      CompiledFast::Coop { tier, fast, metal_gemm } => {
        if let Some(fast) = fast {
          gpu.fast = gpu.probe_into(tier, *fast, &mut rejected);
          if gpu.fast.tier.is_some() {
            gpu.probed_wave = Some(u32::from(tier.wave()));
          }
        }
        gpu.fast.metal_gemm = metal_gemm;
        if gpu.fast.metal_gemm.is_some()
          && let Err(reason) = gpu.probe_msl()
        {
          let kernel =
            if gpu.fast.has_tensor() { KernelId::GemmTensor } else { KernelId::GemmSimd };
          rejected.push(KernelRejection::new(kernel, reason));
          gpu.fast.metal_gemm = None;
        }
        if gpu.fast.has_tensor() {
          gpu.fast.gemm = None;
        }
      }
    }
    if matches!(plan, KernelPlan::NonCoop { subgroup_attention: true, .. })
      && gpu.probed_wave.unwrap_or(facts.subgroups[0]) >= 32
      && gpu.fast.attention.is_some()
    {
      match gpu.kernels.ops.layer_norm_sg.get(
        &gpu.device,
        &gpu.kernels.ops.layer_norm_abi.layout,
        (),
      ) {
        Ok(_) => gpu.fast.layer_norm_sg = true,
        Err(reason) => rejected.push(KernelRejection::new(KernelId::LayerNormSg, reason.clone())),
      }
      match gpu.kernels.ops.conv_glu_sg.get(&gpu.device, &gpu.kernels.ops.conv_glu_abi.layout, ()) {
        Ok(_) => gpu.fast.conv_glu_ln_sg = true,
        Err(reason) => rejected.push(KernelRejection::new(KernelId::ConvGluLnSg, reason.clone())),
      }
    }
    #[cfg(test)]
    if matches!(
      plan,
      KernelPlan::Matrix8(_)
        | KernelPlan::Matrix16(_)
        | KernelPlan::NonCoop { subgroup_attention: true, .. }
    ) && facts.features.contains(wgpu::Features::SUBGROUP)
      && gpu.probed_wave.unwrap_or(facts.subgroups[0]) >= 32
    {
      gpu.fast.rel_attn_stream = gpu.probe_rel_attn_stream();
    }

    gpu.info.rejected = rejected;
    // The tensor GEMM runs even when the 8×8 one failed its probe.
    gpu.info.kernels = match gpu.fast.tier.map(FastTier::matrix_size) {
      _ if gpu.fast.has_tensor() => Kernels::Tensor,
      Some(MatrixSize::M8) => Kernels::Matrix8,
      Some(MatrixSize::M16) => Kernels::Matrix16,
      None => Kernels::Portable,
    };
    Ok(gpu)
  }

  /// The adapter this runs on.
  pub fn info(&self) -> &Device {
    &self.info
  }

  /// Dedicated VRAM in bytes when reported by the OS for this adapter.
  pub(crate) fn vram_bytes(&self) -> Vram {
    self.vram_bytes
  }

  /// Largest storage buffer binding this device allows, in bytes.
  pub(crate) fn max_storage_binding_bytes(&self) -> u64 {
    self.device.limits().max_storage_buffer_binding_size
  }

  /// Submits `encoder`, maps `read`, waits for completion, and returns its contents as `[f32; 2]`
  /// pairs, or a [`RejectionReason::DeviceError`] on a device, poll, map, or readback error.
  fn submit_read(
    &self,
    encoder: wgpu::CommandEncoder,
    read: &Buffer,
  ) -> CompileResult<Vec<[f32; 2]>> {
    self.queue.submit([encoder.finish()]);
    let (tx, rx) = mpsc::channel();
    read.slice(..).map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    let _unmap = MappedGuard(read);
    if let Err(e) = self.device.poll(wgpu::PollType::wait_indefinitely()) {
      return Err(RejectionReason::DeviceError(format!("device poll failed: {e}")));
    }
    if let Err(e) = rx.recv().unwrap() {
      return Err(RejectionReason::DeviceError(format!("readback map failed: {e}")));
    }
    if let Some(err) = self.failure.lock().unwrap_or_else(PoisonError::into_inner).take() {
      return Err(RejectionReason::DeviceError(err));
    }
    let range = read
      .slice(..)
      .get_mapped_range()
      .map_err(|e| RejectionReason::DeviceError(format!("mapped range failed: {e}")))?;
    Ok(bytemuck::cast_slice::<u8, [f32; 2]>(&range).to_vec())
  }

  /// Dispatches each present probe in one submission with zeroed params and reads back a
  /// [`SubgroupLayout`] per entry. Returns [`RejectionReason::DeviceError`] on a device or
  /// readback error.
  fn run_probes_raw(&self, probes: &[ProbeSpec<'_>]) -> CompileResult<Vec<SubgroupLayout>> {
    let read = self.readback(2 * probes.len());
    let mut groups = Groups::new();
    let mut p = Pass::new(self, &mut groups, 0);
    let outs: Vec<Buffer> = probes
      .iter()
      .map(|spec| {
        let mut buffers: Vec<Buffer> = (0..spec.bindings).map(|_| self.buffer(16)).collect();
        if let Some((k, bgl)) = spec.target {
          let bufs: Vec<_> = buffers.iter().collect();
          let zeros = [0u32; 8];
          p.run_with_bytes(k, bgl, &bufs, bytemuck::cast_slice(&zeros[..spec.params]), [1, 1, 1]);
        }
        buffers.swap_remove(spec.output)
      })
      .collect();
    let mut encoder = p.into_encoder();
    for (i, out) in outs.iter().enumerate() {
      encoder.copy_buffer_to_buffer(out, 0, &read, 8 * i as u64, 8);
    }
    Ok(self.submit_read(encoder, &read)?.into_iter().map(SubgroupLayout::from).collect())
  }

  /// Whether a 128-thread subgroup attention probe reported a row-aligned layout of >= 8 lanes.
  fn subgroup_aligned(got: SubgroupLayout) -> bool {
    const VALID_LAYOUTS: [SubgroupLayout; 5] = [
      SubgroupLayout::new(8.0, 16.0),
      SubgroupLayout::new(16.0, 8.0),
      SubgroupLayout::new(32.0, 4.0),
      SubgroupLayout::new(64.0, 2.0),
      SubgroupLayout::new(128.0, 1.0),
    ];
    VALID_LAYOUTS.contains(&got)
  }

  /// Keeps `gemm_f16_*.wgsl` and `flash_sg.wgsl` on a non-cooperative adapter in one submission:
  /// the `flash_sg` probe checks for a row-aligned >= 8-lane subgroup layout, and the `gemm_f16`
  /// probe checks that binary16 activation overflow (`>= 65520`) yields `±inf` and triggers the
  /// exact fallback (`65520 → 65536`, and `inf * 0 + 1 * 2 = 2`). `relative_f16.wgsl` compiles and
  /// probes lazily on first relative attention dispatch.
  fn probe_non_coop(
    &self,
    flash: Option<FastAttention>,
    rejected: &mut Vec<KernelRejection>,
  ) -> (bool, Option<FastAttention>, Option<u32>) {
    let (f16_pipe, f16_exact) = match &self.kernels.gemm {
      PortableGemm::F16Compact(g) => (g.probe_pipe(&self.device), Some(&g.exact)),
      PortableGemm::F16(g) => (g.probe_pipe(&self.device), None),
      PortableGemm::F32(_) => (None, None),
    };
    let read = self.readback(4);
    let mut groups = Groups::new();
    let mut p = Pass::new(self, &mut groups, 0);
    let fl_bufs = [self.buffer(16), self.buffer(16), self.buffer(16)];
    if let Some(fl) = flash.as_ref() {
      let (pipe, bgl) = fl.probe_target();
      p.run_probe::<kernels::FlashVec4>(
        pipe,
        bgl,
        &kernels::FlashVec4Bind { fl_qk: &fl_bufs[0], fl_v: &fl_bufs[1], fl_o: &fl_bufs[2] },
      );
    }
    let fl_out = &fl_bufs[2];
    let f16_out = if let Some(pipe) = f16_pipe {
      // 1 × 64 × 32 probe: a = [65520, 1, 0..], W col 0 = [1, 0..], W col 1 = [0, 2, 0..].
      let mut a_data = [0.0f32; 32];
      a_data[0] = 65520.0;
      a_data[1] = 1.0;
      let mut w_data = vec![0.0f32; 64 * 16];
      // F16 pairs packed into f32 bits: 1.0 = 0x3c00, 2.0 = 0x4000.
      w_data[0] = f32::from_bits(0x3c00);
      w_data[16] = f32::from_bits(0x4000 << 16);
      let (Ok(a), Ok(w)) = (self.upload(&a_data), self.upload(&w_data)) else {
        rejected.push(KernelRejection::new(
          KernelId::NonCoopProbe,
          RejectionReason::DeviceError("upload failed".into()),
        ));
        return (false, None, None);
      };
      let bias = self.buffer(64);
      let c = self.buffer(64);
      let probe_params =
        kernels::GemmCompactParams { m: 1, n: 64, k: 32, mode: 0, alpha: 0.0, dual: 0 };
      if let (PortableGemm::F16Compact(g), Some(ex), Some(guard)) =
        (&self.kernels.gemm, f16_exact, &self.compact_ovf)
        && let Some(ex_pipe) = ex.probe_pipe(&self.device)
      {
        p.run_guarded(pass::OverflowDispatch {
          main: pipe,
          main_bgl: &g.ovf_abi.bgl,
          exact: ex_pipe,
          exact_bgl: &ex.abi.bgl,
          buffers: [&a, &bias, &c, &w, &bias],
          guard,
          params: &probe_params,
          grid: [1, 1, 1],
        });
      } else if let PortableGemm::F16(g) = &self.kernels.gemm {
        let bind = kernels::GemmF16F16Bind { a4: &a, bias: &bias, c: &c, wf16: &w };
        p.dispatch_typed_shared::<kernels::GemmF16F16>(
          pipe,
          &g.f16_abi.bgl,
          &bind,
          &probe_params,
          [1, 1, 1],
        );
      }
      Some(c)
    } else {
      None
    };
    let mut encoder = p.into_encoder();
    encoder.copy_buffer_to_buffer(fl_out, 0, &read, 0, 8);
    if let Some(c) = &f16_out {
      encoder.copy_buffer_to_buffer(c, 0, &read, 8, 8);
    }
    let got = match self.submit_read(encoder, &read) {
      Ok(got) => got,
      Err(reason) => {
        rejected.push(KernelRejection::new(KernelId::NonCoopProbe, reason));
        return (false, None, None);
      }
    };
    #[cfg(test)]
    if self.accept_noop_probes {
      let wave = flash.is_some().then_some(32);
      return (f16_pipe.is_some(), flash, wave);
    }
    let [fl, f16] = *got.as_slice() else {
      rejected.push(KernelRejection::new(
        KernelId::NonCoopProbe,
        RejectionReason::DeviceError(format!("unexpected readback length {}", got.len())),
      ));
      return (false, None, None);
    };
    let f16_expected = [65536.0, 2.0];
    let f16_ok = f16_pipe.is_some() && f16 == f16_expected;
    if f16_pipe.is_some() && !f16_ok {
      let kernel = if f16_exact.is_some() { KernelId::GemmF16Compact } else { KernelId::GemmF16 };
      rejected.push(KernelRejection::new(
        kernel,
        RejectionReason::ProbeValues {
          got: f16.map(ProbeFloat::new),
          expected: f16_expected.map(ProbeFloat::new),
        },
      ));
    }
    let fl_layout = SubgroupLayout::from(fl);
    let fl_ok = flash.is_some() && Self::subgroup_aligned(fl_layout);
    if flash.is_some() && !fl_ok {
      rejected.push(KernelRejection::new(
        KernelId::FlashSg,
        RejectionReason::ProbeLayout { got: fl_layout, expected: None },
      ));
    }
    let probed_wave = fl_ok.then_some(fl_layout.size.get() as u32);
    (f16_ok, flash.filter(|_| fl_ok), probed_wave)
  }

  /// Keeps the non-cooperative F16 GEMM (falling back to the F32 one when it fails its probe)
  /// and `flash_sg` when they pass theirs; enables lazy `relative_f16` when planned.
  fn probe_non_coop_fast(
    &mut self,
    flash: Option<FastAttention>,
    enable_relative: bool,
    rejected: &mut Vec<KernelRejection>,
  ) {
    let has_f16 = self.kernels.gemm.is_f16();
    if has_f16 || flash.is_some() {
      let (f16_ok, fl, probed_wave) = self.probe_non_coop(flash, rejected);
      if has_f16 && !f16_ok {
        self.kernels.gemm = Portable::compile_f32_gemm(&self.gemm_abi, PortableTile::Rows64);
      }
      self.fast.attention = fl;
      self.probed_wave = probed_wave;
    }
    if enable_relative {
      self.fast.relative = Some(FastRelative::new_subgroup());
    }
  }

  /// Whether the Metal GEMM in use (tensor or simdgroup) computes a small product right, over
  /// tiles of rows the last of them partial: c[r][j] = j % 32 + r % 32, with a[r][x] = x + r % 32
  /// and W[j][x] = 1 where x = j % 32, else 0.
  fn probe_msl(&self) -> CompileResult<()> {
    let (m, k, n) = (130, 32, 64);
    let a: Vec<f32> = (0..m * k).map(|i| (i % k + i / k % 32) as f32).collect();
    // W as F16 pairs: 1.0 is 0x3c00.
    let one = |j: usize, x: usize| if x == j % 32 { 0x3c00 } else { 0 };
    let w: Vec<f32> = (0..n * k / 2)
      .map(|i| (i / 16, i % 16 * 2))
      .map(|(j, x)| f32::from_bits(one(j, x) | one(j, x + 1) << 16))
      .collect();
    let (Ok(a), Ok(weight), Ok(bias)) = (self.upload(&a), self.upload(&w), self.upload(&[0.0; 64]))
    else {
      return Err(RejectionReason::DeviceError("probe upload failed".into()));
    };
    let l = Linear {
      n,
      cols: n,
      k,
      src_k: 0,
      dual: 0,
      fits_f16: true,
      weight: LinearWeight::F16(weight),
      bias,
    };
    let (c, read) = (self.buffer(m * n), self.readback(m * n));
    let got = self
      .run(&mut Groups::new(), &c, &read, m * n, |p| p.gemm(&a, &l, &c, m, Epilogue::Bias))
      .map_err(|e| RejectionReason::DeviceError(format!("probe run failed: {e}")))?;
    let want = (0..m * n).map(|i| (i % n % 32 + i / n % 32) as f32);
    if got.into_iter().eq(want) { Ok(()) } else { Err(RejectionReason::ProbeOutputMismatch) }
  }

  /// A buffer of at least `len` f16s for the tensor GEMM's input.
  fn halves(&self, len: usize) -> Buffer {
    let halves =
      self.halves.get_or_rebuild(|h| h.size() >= 2 * len as u64, || self.buffer(len.div_ceil(2)));
    halves.clone().unwrap()
  }

  fn scores_fallback(&self, len: usize) -> Buffer {
    let bytes = (len as u64).checked_mul(4).expect("attention scores size overflow");
    let buf = self.scores_fallback.get_or_rebuild(|b| b.size() >= bytes, || self.buffer(len));
    buf.clone().unwrap()
  }

  #[cfg(test)]
  fn scores_fallback_bytes(&self) -> u64 {
    self
      .scores_fallback
      .0
      .lock()
      .unwrap_or_else(PoisonError::into_inner)
      .as_ref()
      .map_or(0, Buffer::size)
  }

  /// Keeps each fast kernel whose probe reports its subgroup layout. With all params zero a
  /// kernel sees an empty problem and writes its layout, `subgroups` of `tier.wave()` lanes, to
  /// its output. The probes run in one submission; a device error turns them all off.
  #[cfg(test)]
  fn probe(&self, tier: FastTier, compiled: FastPipelines) -> Fast {
    self.probe_into(tier, compiled, &mut Vec::new())
  }

  fn probe_into(
    &self,
    tier: FastTier,
    compiled: FastPipelines,
    rejected: &mut Vec<KernelRejection>,
  ) -> Fast {
    let wave = f32::from(tier.wave());
    let FastPipelines { layer_norm, attention } = compiled;
    let ops = &self.kernels.ops;
    let flash_target = attention.as_ref().map(FastAttention::probe_target);
    let flash_spec = match tier {
      FastTier::Matrix8 => ProbeSpec::of_interface::<kernels::FlashCoop8>(flash_target),
      FastTier::Matrix16(_) => ProbeSpec::of_interface::<kernels::FlashF16>(flash_target),
    };
    let specs = [
      ProbeSpec::of_interface_out::<kernels::LayerNorm>(
        layer_norm.as_ref().map(|p| (p, &ops.layer_norm_abi.bgl)),
        3,
      ),
      flash_spec,
    ];
    let got = match self.run_probes_raw(&specs) {
      Ok(got) => got,
      Err(reason) => {
        rejected.push(KernelRejection::new(KernelId::FastProbe, reason));
        return Fast::default();
      }
    };
    #[cfg(test)]
    if self.accept_noop_probes {
      let attn_ok = attention.is_some();
      let (conv_glu, relative) = match tier {
        FastTier::Matrix8 => {
          (attn_ok.then(LazyConvGlu::new), attn_ok.then(FastRelative::new_matrix8))
        }
        FastTier::Matrix16(_) => (None, attn_ok.then(FastRelative::new_matrix16)),
      };
      return Fast {
        tier: attn_ok.then_some(tier),
        gemm: attn_ok.then(|| FastGemm::new(tier)),
        layer_norm,
        conv_glu,
        attention,
        relative,
        metal_gemm: None,
        rel_attn_stream: None,
        layer_norm_sg: false,
        conv_glu_ln_sg: false,
      };
    }
    let &[ln, attn] = got.as_slice() else {
      rejected.push(KernelRejection::new(
        KernelId::FastProbe,
        RejectionReason::DeviceError(format!("unexpected readback length {}", got.len())),
      ));
      return Fast::default();
    };
    let mut check = |present: bool, got: SubgroupLayout, kernel: KernelId, subgroups: f32| {
      let expected = SubgroupLayout::new(wave, subgroups);
      let passed = got == expected;
      if present && !passed {
        rejected.push(KernelRejection::new(
          kernel,
          RejectionReason::ProbeLayout { got, expected: Some(expected) },
        ));
      }
      passed
    };
    let ln_ok = check(layer_norm.is_some(), ln, KernelId::LayerNormFast, 4.0);
    let attn_ok = check(attention.is_some(), attn, KernelId::FlashFast, 4.0);
    let (conv_glu, relative) = match tier {
      FastTier::Matrix8 => {
        (attn_ok.then(LazyConvGlu::new), attn_ok.then(FastRelative::new_matrix8))
      }
      FastTier::Matrix16(_) => (None, attn_ok.then(FastRelative::new_matrix16)),
    };
    Fast {
      tier: attn_ok.then_some(tier),
      gemm: attn_ok.then(|| FastGemm::new(tier)),
      layer_norm: layer_norm.filter(|_| ln_ok),
      conv_glu,
      attention: attention.filter(|_| attn_ok),
      relative,
      metal_gemm: None,
      #[cfg(test)]
      rel_attn_stream: None,
      layer_norm_sg: false,
      conv_glu_ln_sg: false,
    }
  }

  /// Probes one lazy fast GEMM `(short, tall)` pair for `[tier.wave(), 4.0]`.
  fn probe_gemm_pair(
    &self,
    tier: FastTier,
    pair: GemmPair,
    rejected: &mut Vec<KernelRejection>,
  ) -> Option<GemmPair> {
    let expected = SubgroupLayout::new(f32::from(tier.wave()), 4.0);
    let specs = [
      ProbeSpec::of_interface::<kernels::Gemm>(Some((&pair.short, &self.gemm_abi.bgl))),
      ProbeSpec::of_interface::<kernels::Gemm>(Some((&pair.tall, &self.gemm_abi.bgl))),
    ];
    let got = match self.run_probes_raw(&specs) {
      Ok(got) => got,
      Err(reason) => {
        rejected.push(KernelRejection::new(KernelId::GemmFast, reason));
        return None;
      }
    };
    #[cfg(test)]
    if self.accept_noop_probes {
      return Some(pair);
    }
    if got.len() != 2 {
      rejected.push(KernelRejection::new(
        KernelId::GemmFast,
        RejectionReason::DeviceError(format!("unexpected readback length {}", got.len())),
      ));
      return None;
    }
    if let Some(&bad) = got.iter().find(|&&g| g != expected) {
      rejected.push(KernelRejection::new(
        KernelId::GemmFast,
        RejectionReason::ProbeLayout { got: bad, expected: Some(expected) },
      ));
      return None;
    }
    Some(pair)
  }

  fn op_facts(&self) -> kernel::Facts {
    let backend = match self.info.api {
      Api::Metal => wgpu::Backend::Metal,
      Api::Vulkan => wgpu::Backend::Vulkan,
      Api::Dx12 => wgpu::Backend::Dx12,
      Api::CoreMl | Api::Cpu => wgpu::Backend::Noop,
    };
    kernel::Facts::from_device(backend, &self.device, self.subgroups, self.probed_wave)
  }

  fn pipeline_cache_ref(&self) -> Option<&wgpu::PipelineCache> {
    self.pipeline_cache.as_ref().map(cache::PipelineCacheHandle::get)
  }

  fn gemm_handled_by_metal(&self, ty: GemmWeight) -> bool {
    match &self.fast.metal_gemm {
      Some(MetalGemm::Tensor(_)) => true,
      Some(MetalGemm::Simd(_)) => SIMD_WEIGHTS.contains(&ty),
      None => false,
    }
  }

  fn mark_fast_gemm_used(&self, ty: GemmWeight) {
    if let Some(g) = &self.fast.gemm
      && !self.gemm_handled_by_metal(ty)
    {
      g.mark_used(ty);
    }
  }

  /// Compiles all recorded `FastGemm` `(weight, short/tall)` pairs in parallel and probes every
  /// unprobed pair in one batched submission, recording any rejections in deterministic
  /// [`GemmWeight`] order. Safe to call repeatedly; no-op when no unprobed weights remain.
  pub fn prepare_gemms(&self) {
    let Some(g) = &self.fast.gemm else { return };
    let mask = g.used_weights();
    let pending: Vec<GemmWeight> = GemmWeight::ALL
      .into_iter()
      .filter(|&ty| {
        (mask & (1u16 << (ty as u8))) != 0
          && !self.gemm_handled_by_metal(ty)
          && !g.is_initialized(ty)
      })
      .collect();
    if pending.is_empty() {
      return;
    }
    let need_f16 = pending.contains(&GemmWeight::F16);
    let need_packed = pending.iter().any(|&ty| ty != GemmWeight::F16);
    let (f16_mod, packed_mod) = std::thread::scope(|s| {
      let f16 = need_f16.then(|| {
        s.spawn(|| {
          let mut err = None;
          let m = g.module_for(&self.device, GemmWeight::F16, |k, r| {
            err = Some(KernelRejection::new(k, r));
          });
          (m, err)
        })
      });
      let packed = need_packed.then(|| {
        let rep = pending.iter().copied().find(|&ty| ty != GemmWeight::F16).unwrap();
        let mut err = None;
        let m = g.module_for(&self.device, rep, |k, r| {
          err = Some(KernelRejection::new(k, r));
        });
        (m, err)
      });
      (f16.map(|h| h.join().unwrap()), packed)
    });
    let cache = self.pipeline_cache_ref();
    let compiled: Vec<(GemmWeight, Option<GemmPair>, Option<KernelRejection>)> =
      std::thread::scope(|s| {
        let handles: Vec<_> = pending
          .iter()
          .copied()
          .map(|ty| {
            let (shader, mod_err) = match ty {
              GemmWeight::F16 => (
                f16_mod.as_ref().and_then(|(m, _)| *m),
                f16_mod.as_ref().and_then(|(_, e)| e.as_ref()),
              ),
              _ => (
                packed_mod.as_ref().and_then(|(m, _)| *m),
                packed_mod.as_ref().and_then(|(_, e)| e.as_ref()),
              ),
            };
            s.spawn(move || {
              let Some(shader) = shader else {
                return (ty, None, mod_err.cloned());
              };
              match g.compile_pair(&self.device, &self.gemm_abi.layout, shader, ty, cache) {
                Ok(pair) => (ty, Some(pair), None),
                Err(reason) => (ty, None, Some(KernelRejection::new(KernelId::GemmFast, reason))),
              }
            })
          })
          .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
      });
    let mut to_probe: Vec<(GemmWeight, GemmPair)> = Vec::new();
    for (ty, pair, err) in compiled {
      match pair {
        Some(p) => to_probe.push((ty, p)),
        None => {
          if g.set_pair(ty, None)
            && let Some(rej) = err
          {
            self.record_lazy_rejected(rej);
          }
        }
      }
    }
    if to_probe.is_empty() {
      return;
    }
    let specs: Vec<ProbeSpec<'_>> = to_probe
      .iter()
      .flat_map(|(_, pair)| {
        [
          ProbeSpec::of_interface::<kernels::Gemm>(Some((&pair.short, &self.gemm_abi.bgl))),
          ProbeSpec::of_interface::<kernels::Gemm>(Some((&pair.tall, &self.gemm_abi.bgl))),
        ]
      })
      .collect();
    let expected = SubgroupLayout::new(f32::from(g.tier.wave()), 4.0);
    let probe_res = self.run_probes_raw(&specs);
    match probe_res {
      Err(reason) => {
        for (ty, _) in to_probe {
          if g.set_pair(ty, None) {
            self.record_lazy_rejected(KernelRejection::new(KernelId::GemmFast, reason.clone()));
          }
        }
      }
      Ok(got) => {
        #[cfg(test)]
        if self.accept_noop_probes {
          for (ty, pair) in to_probe {
            g.set_pair(ty, Some(pair));
          }
          return;
        }
        if got.len() != to_probe.len() * 2 {
          let reason =
            RejectionReason::DeviceError(format!("unexpected readback length {}", got.len()));
          for (ty, _) in to_probe {
            if g.set_pair(ty, None) {
              self.record_lazy_rejected(KernelRejection::new(KernelId::GemmFast, reason.clone()));
            }
          }
          return;
        }
        for (i, (ty, pair)) in to_probe.into_iter().enumerate() {
          let pair_got = &got[2 * i..2 * i + 2];
          if let Some(&bad) = pair_got.iter().find(|&&v| v != expected) {
            if g.set_pair(ty, None) {
              self.record_lazy_rejected(KernelRejection::new(
                KernelId::GemmFast,
                RejectionReason::ProbeLayout { got: bad, expected: Some(expected) },
              ));
            }
          } else {
            g.set_pair(ty, Some(pair));
          }
        }
      }
    }
  }

  /// Compiles and probes the fast GEMM pair (`short`, `tall`) for `ty` once on demand.
  fn ensure_fast_gemm(&self, ty: GemmWeight) -> Option<&GemmPair> {
    let g = self.fast.gemm.as_ref()?;
    if self.gemm_handled_by_metal(ty) {
      return None;
    }
    g.get_or_init(ty, || {
      let shader = g.module_for(&self.device, ty, |kernel, reason| {
        self.record_lazy_rejected(KernelRejection::new(kernel, reason));
      })?;
      let pair = self.keep_lazy(
        KernelId::GemmFast,
        g.compile_pair(&self.device, &self.gemm_abi.layout, shader, ty, self.pipeline_cache_ref()),
      )?;
      let mut rejected = Vec::new();
      let probed = self.probe_gemm_pair(g.tier, pair, &mut rejected);
      for entry in rejected {
        self.record_lazy_rejected(entry);
      }
      probed
    })
  }

  fn record_lazy_rejected(&self, entry: KernelRejection) {
    self.lazy_rejected.lock().unwrap_or_else(PoisonError::into_inner).push(entry);
  }

  fn keep_lazy<T>(&self, kernel: KernelId, result: CompileResult<T>) -> Option<T> {
    keep_or_reject(
      result,
      kernel,
      &mut self.lazy_rejected.lock().unwrap_or_else(PoisonError::into_inner),
    )
  }

  #[cfg(test)]
  pub(super) fn rejected(&self) -> Vec<KernelRejection> {
    let mut all = self.info.rejected.clone();
    all.extend(self.lazy_rejected.lock().unwrap_or_else(PoisonError::into_inner).iter().cloned());
    all
  }

  /// Typed tier-selection report combining declarative `Op<I>` evaluation with live runtime
  /// compilation / probe state and any load/lazy rejections recorded on this `Gpu`.
  #[cfg(test)]
  fn tier_report(&self) -> Vec<kernel::TierEntry> {
    let facts = self.op_facts();
    let mut out = Vec::new();
    device::evaluate_all_ops(&facts, &mut out);
    for entry in &mut out {
      if entry.outcome != kernel::TierOutcome::Eligible {
        continue;
      }
      let next = match entry.op {
        "flash" => {
          self.kernels.flash.is_compiled(entry.kernel).then_some(kernel::TierOutcome::Compiled)
        }
        "relative" => self
          .kernels
          .relative
          .as_ref()
          .is_some_and(|op| op.is_compiled(entry.kernel))
          .then_some(kernel::TierOutcome::Compiled),
        "flash_sg" | "flash_coop8" | "flash_f16" => self
          .fast
          .attention
          .as_ref()
          .is_some_and(|att| att.has_compiled(entry.kernel))
          .then_some(kernel::TierOutcome::Selected),
        "relative_f16" | "attention_fast" => {
          self.fast.relative.as_ref().and_then(|rel| rel.runtime_state(entry.kernel))
        }
        "flash_causal" => self
          .kernels
          .decoder
          .get()
          .and_then(|d| d.flash_causal.as_ref())
          .is_some_and(|op| op.has_compiled(entry.kernel))
          .then_some(kernel::TierOutcome::Compiled),
        _ => None,
      };
      if let Some(outcome) = next {
        entry.outcome = outcome;
      }
    }
    for r in self.rejected() {
      let kernel = match r.kernel {
        KernelId::GemmF16 => "gemm_f16",
        KernelId::GemmF16Compact => "gemm_f16_compact",
        KernelId::Relative16k => "relative_16k",
        KernelId::RelativeF16 => "relative_f16",
        KernelId::FlashSg => "flash_sg",
        KernelId::FastMatrix8 => "fast(matrix8)",
        KernelId::FastMatrix16 => "fast(matrix16)",
        KernelId::GemmFast => "gemm_fast",
        KernelId::GemmTensor => "gemm_tensor",
        KernelId::GemmSimd => "gemm_simd",
        KernelId::LayerNormFast => "layer_norm_fast",
        KernelId::ConvGluFast => "conv_glu_fast",
        KernelId::FlashFast => "flash_fast",
        KernelId::RelativeFast => "relative_fast",
        KernelId::OpsSg => "ops_sg",
        KernelId::LayerNormSg => "layer_norm_sg",
        KernelId::ConvGluLnSg => "conv_glu_ln_sg",
        KernelId::FlashCausal => "flash_causal",
        KernelId::DecoderLayerNormSg => "decoder.layer_norm_sg",
        KernelId::NonCoopProbe => "non_coop probe",
        KernelId::FastProbe => "fast probe",
      };
      out.push(kernel::TierEntry {
        op: "load",
        kernel,
        outcome: kernel::TierOutcome::Compile(r.reason.to_string()),
      });
    }
    out
  }

  #[cfg(test)]
  fn probe_rel_attn_stream(&self) -> Option<(kernel::Abi<kernels::RelAttnStreamSg>, Pipeline)> {
    let abi = kernel::Abi::<kernels::RelAttnStreamSg>::new(&self.device);
    let pipe = kernel::compile_def_cached(
      &self.device,
      &abi.layout,
      <kernels::RelAttnStreamSgKernel as kernel::Kernel>::DEF,
      &std::sync::OnceLock::new(),
      0,
      None,
    )
    .ok()?;
    let spec = ProbeSpec::of_interface::<kernels::RelAttnStreamSg>(Some((&pipe, &abi.bgl)));
    let got = self.run_probes_raw(&[spec]).ok()?;
    if self.accept_noop_probes {
      return Some((abi, pipe));
    }
    let [res] = *got.as_slice() else {
      return None;
    };
    const VALID: [SubgroupLayout; 2] =
      [SubgroupLayout::new(32.0, 2.0), SubgroupLayout::new(64.0, 1.0)];
    VALID.contains(&res).then_some((abi, pipe))
  }

  /// An uninitialized storage buffer of `len` f32s.
  pub fn buffer(&self, len: usize) -> Buffer {
    self.device.create_buffer(&wgpu::BufferDescriptor {
      label: None,
      size: (len.max(1) * 4) as u64,
      usage: wgpu::BufferUsages::STORAGE
        | wgpu::BufferUsages::COPY_SRC
        | wgpu::BufferUsages::COPY_DST,
      mapped_at_creation: false,
    })
  }

  /// A buffer the CPU reads results back from.
  pub fn readback(&self, len: usize) -> Buffer {
    self.device.create_buffer(&wgpu::BufferDescriptor {
      label: None,
      size: (len.max(1) * 4) as u64,
      usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
      mapped_at_creation: false,
    })
  }

  /// A weight buffer of `size` bytes whose first `len` the caller writes through `Fill::slice`,
  /// then hands to `filled`; the rest stays zero.
  fn fill(&self, size: usize, len: usize) -> Result<Fill> {
    let staged = !self.weights.contains(wgpu::BufferUsages::MAP_WRITE);
    let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
      label: None,
      size: size.max(4).next_multiple_of(4) as u64,
      usage: self.weights,
      mapped_at_creation: !staged,
    });
    if !staged {
      let view = View::Mapped(buffer.get_mapped_range_mut(..)?);
      return Ok(Fill { buffer, view });
    }
    // A copy is 4-byte aligned: the bytes past `len` up to that are zeros.
    let aligned = len.max(1).next_multiple_of(4);
    let size = wgpu::BufferSize::new(aligned as u64).unwrap();
    let mut view = (self.queue.write_buffer_with(&buffer, 0, size))
      .ok_or_else(|| Error::Gpu(format!("staging {aligned} bytes for a weight buffer failed")))?;
    view.slice(len..).copy_from_slice(&[0; 3][..aligned - len]);
    Ok(Fill { buffer, view: View::Staged(view) })
  }

  /// The buffer of a `fill` once written. Without unified memory wgpu copies the staging buffer
  /// into it with the next submission, so every 16 MB of them are submitted right away: the
  /// copies run while the rest of the model loads, and at most the last 16 MB in the first call.
  fn filled(&self, f: Fill) -> Buffer {
    let Fill { buffer, view } = f;
    match view {
      View::Mapped(view) => {
        drop(view);
        buffer.unmap();
      }
      View::Staged(view) => {
        let len = view.len() as u64;
        drop(view);
        if self.pending.fetch_add(len, Ordering::Relaxed) + len >= 16 << 20 {
          self.pending.store(0, Ordering::Relaxed);
          self.queue.submit([]);
        }
      }
    }
    buffer
  }

  pub fn upload(&self, data: &[f32]) -> Result<Buffer> {
    let bytes: &[u8] = bytemuck::cast_slice(data);
    let mut f = self.fill(bytes.len(), bytes.len())?;
    f.slice(0..bytes.len()).copy_from_slice(bytes);
    Ok(self.filled(f))
  }

  pub fn write(&self, buffer: &Buffer, data: &[f32]) {
    self.queue.write_buffer(buffer, 0, bytemuck::cast_slice(data));
  }

  /// Writes `data` into `buffer` starting at `offset` `f32` elements (byte offset `offset * 4`,
  /// always 4-byte aligned for wgpu), leaving the rest of the buffer untouched.
  ///
  /// Expects `offset * 4 + size_of_val(data) <= buffer.size()`.
  pub fn write_at(&self, buffer: &Buffer, offset: usize, data: &[f32]) {
    let byte_offset = (offset as u64)
      .checked_mul(std::mem::size_of::<f32>() as u64)
      .expect("write_at offset overflow");
    let bytes: &[u8] = bytemuck::cast_slice(data);
    debug_assert!(
      byte_offset.checked_add(bytes.len() as u64).is_some_and(|end| end <= buffer.size()),
      "write_at out of bounds: byte_offset={byte_offset} + {} > {}",
      bytes.len(),
      buffer.size()
    );
    self.queue.write_buffer(buffer, byte_offset, bytes);
  }

  /// Uploads weights `[.., n_i]` of one type and inner size, stacked along n, with the bias of
  /// the stacked rows, or zeros when `bias` is empty. The GEMM computes 64 outputs at a time, so
  /// the rows are padded with zeros to a multiple of 64. Outputs past the rows are not written
  /// when the rows are a multiple of 32 (d 288), else they are `epilogue(0)` up to the padding. A
  /// bias with `dual` more values has the first `dual` outputs written again after the others
  /// with those biases (one q with two position biases).
  pub fn linear(&self, weights: &[Tensor], bias: &[f32]) -> Result<Linear> {
    self.upload_linear(weights, bias, false)
  }

  /// Like [`linear`](Self::linear), zero-padding `k` up to a multiple of 32 for models whose
  /// inner dimension is not 32-aligned.
  pub(crate) fn linear_padded(&self, weights: &[Tensor], bias: &[f32]) -> Result<Linear> {
    self.upload_linear(weights, bias, true)
  }

  /// Uploads biasless `[k, rows_i]` weights, grouping consecutive tensors of the same GGUF type
  /// so mixed-type `Q4_K_M` projections stay packed in their original types.
  pub(crate) fn linear_grouped(&self, weights: &[Tensor]) -> Result<StackedLinear> {
    if weights.is_empty() {
      bail!("linear_grouped needs at least one tensor");
    }
    let k = weights[0].len() / weights[0].dims.last().unwrap();
    let mut parts = Vec::new();
    let mut col = 0usize;
    let mut i = 0usize;
    while i < weights.len() {
      let ty = weights[i].ty;
      let mut j = i + 1;
      while j < weights.len() && weights[j].ty == ty {
        j += 1;
      }
      let run = &weights[i..j];
      let run_rows: usize = run.iter().map(|t| *t.dims.last().unwrap()).sum();
      if run.iter().any(|t| t.len() / t.dims.last().unwrap() != k) {
        bail!("stacked weights differ in shape");
      }
      let linear = self.upload_linear(run, &[], false)?;
      parts.push(LinearSlice { linear, col_off: col, cols: run_rows });
      col += run_rows;
      i = j;
    }
    if parts.len() == 1 {
      return Ok(StackedLinear::Single(parts.pop().unwrap().linear));
    }
    let scratch_width = parts.iter().map(|p| p.linear.width()).max().unwrap_or(0);
    Ok(StackedLinear::Split { parts, total: col, scratch_width })
  }

  /// Uploads two biasless `[k, rows]` weights row-interleaved as `[a_0, b_0, a_1, b_1, ...]` so a
  /// fused SwiGLU matvec reads each paired `up`/`gate` row contiguously.
  pub fn linear_interleaved(&self, a: &Tensor, b: &Tensor) -> Result<Linear> {
    let k = a.len() / a.dims.last().unwrap();
    let half_rows = *a.dims.last().unwrap();
    let k_b = b.len() / b.dims.last().unwrap();
    if a.ty != b.ty || k != k_b || *b.dims.last().unwrap() != half_rows {
      bail!("interleaved weights differ in type or shape");
    }
    if !k.is_multiple_of(32) {
      bail!("linear layer {k}→{}: needs k % 32 == 0", 2 * half_rows);
    }
    let rows = 2 * half_rows;
    let n = rows.next_multiple_of(64);
    let cols = if rows.is_multiple_of(32) { rows } else { n };
    let mut fits_f16 = true;
    let weight = match formats::classify(a.ty) {
      WeightClass::BF16 => bail!("interleaved weights: BF16 is not supported"),
      WeightClass::F32 | WeightClass::F16 => {
        let width = if a.ty == Type::F32 { 4 } else { 2 };
        let row_bytes = k * width;
        let chunk = row_bytes * (262_144 / row_bytes).max(1);
        let mut f = self.fill(n * row_bytes, rows * row_bytes)?;
        for (side, w) in [(0, a), (1, b)] {
          w.read(chunk, |off, piece| {
            if a.ty == Type::F32 {
              let max_bits = piece
                .as_chunks::<4>()
                .0
                .iter()
                .fold(0u32, |m, &x| m.max(u32::from_le_bytes(x) & 0x7fff_ffff));
              fits_f16 &= max_bits <= F32_MAX_F16_BITS;
            }
            let base_row = off / row_bytes;
            for (j, row_data) in piece.chunks_exact(row_bytes).enumerate() {
              let dst = (2 * (base_row + j) + side) * row_bytes;
              f.slice(dst..dst + row_bytes).copy_from_slice(row_data);
            }
          })?;
        }
        let buf = self.filled(f);
        if a.ty == Type::F32 { LinearWeight::F32(buf) } else { LinearWeight::F16(buf) }
      }
      WeightClass::Q8_0 => {
        let bpr = k / 32;
        let row_bytes = bpr * 34;
        let chunk = row_bytes * (262_144 / row_bytes).max(1);
        let (mut dv, mut sv) = (self.fill(n * k, rows * k)?, self.fill(n * k / 16, rows * k / 16)?);
        for (side, w) in [(0, a), (1, b)] {
          w.read(chunk, |off, piece| {
            let base_row = off / row_bytes;
            for (j, row_data) in piece.chunks_exact(row_bytes).enumerate() {
              let dst_block = (2 * (base_row + j) + side) * bpr;
              let blocks = row_data.as_chunks::<34>().0;
              let d = dv.slice(dst_block * 32..(dst_block + bpr) * 32).into_chunks::<32>().0;
              d.write_iter(blocks.iter().map(|q| <[u8; 32]>::try_from(&q[2..]).unwrap()));
              let s = sv.slice(dst_block * 2..(dst_block + bpr) * 2).into_chunks::<2>().0;
              let mut max_scale = 0u16;
              s.write_iter(blocks.iter().map(|q| {
                let factor = [q[0], q[1]];
                max_scale = max_scale.max(q8_scale_abs(factor));
                factor
              }));
              fits_f16 &= max_scale <= Q8_MAX_F16_SCALE;
            }
          })?;
        }
        LinearWeight::Q8_0 { data: self.filled(dv), scales: self.filled(sv) }
      }
      WeightClass::Packed(spec) => {
        let (elems, in_b, d_b, s_b, kind) =
          (spec.elems, spec.file_bytes, spec.data_bytes, spec.scale_bytes, spec.gemm);
        if !k.is_multiple_of(elems) {
          bail!("linear layer {k}→{rows}: {:?} needs a multiple of {elems} weights", spec.ty);
        }
        let bpr = k / elems;
        let row_bytes = bpr * in_b;
        let chunk = row_bytes * (262_144 / row_bytes).max(1);
        let (mut dv, mut sv) = (
          self.fill(n * bpr * d_b, rows * bpr * d_b)?,
          self.fill(n * bpr * s_b, rows * bpr * s_b)?,
        );
        let (mut data, mut scale) =
          ([0u8; formats::MAX_DATA_BYTES], [0u8; formats::MAX_SCALE_BYTES]);
        for (side, w) in [(0, a), (1, b)] {
          w.read(chunk, |off, piece| {
            let base_row = off / row_bytes;
            for (j, row_data) in piece.chunks_exact(row_bytes).enumerate() {
              let dst_block = (2 * (base_row + j) + side) * bpr;
              let mut d_dst = dv.slice(dst_block * d_b..(dst_block + bpr) * d_b);
              let mut s_dst = sv.slice(dst_block * s_b..(dst_block + bpr) * s_b);
              for (bi, blk) in row_data.chunks_exact(in_b).enumerate() {
                let mut d_out = d_dst.slice(bi * d_b..(bi + 1) * d_b);
                let mut s_out = s_dst.slice(bi * s_b..(bi + 1) * s_b);
                fits_f16 &= (spec.pack)(blk, &mut data[..d_b], &mut scale[..s_b]);
                d_out.copy_from_slice(&data[..d_b]);
                s_out.copy_from_slice(&scale[..s_b]);
              }
            }
          })?;
        }
        LinearWeight::Quant { kind, data: self.filled(dv), scales: self.filled(sv) }
      }
    };
    self.mark_fast_gemm_used(weight.kind());
    Ok(Linear {
      n,
      cols,
      k,
      src_k: 0,
      dual: 0,
      fits_f16,
      weight,
      bias: self.upload(&vec![0.0; n])?,
    })
  }

  /// A conv1d weight `[kernel, ch, out]` as a linear layer over the columns of `Pass::im2col`,
  /// whose rows are padded with zeros to a multiple of 32, the GEMM's k step. F32, F16, and Q8_0
  /// rows gain those zero columns in F32 (an 80-mel conv: 240 → 256), which is exact as the GEMM
  /// rounds W to f16 either way. Q4 and Q5 stay packed: the GEMM reads the file's blocks and
  /// treats the extra columns as zero. A Q4 or Q5 row whose flat length is not a whole number of
  /// blocks is rejected.
  pub fn conv(&self, weight: Tensor, bias: &[f32]) -> Result<Linear> {
    self.upload_linear(&[weight], bias, true)
  }

  fn upload_linear(&self, weights: &[Tensor], bias: &[f32], pad: bool) -> Result<Linear> {
    let w0 = &weights[0];
    let k = w0.len() / w0.dims.last().unwrap();
    let rows = weights.iter().map(|w| w.dims.last().unwrap()).sum::<usize>();
    if weights.iter().any(|w| w.ty != w0.ty || w.len() / w.dims.last().unwrap() != k) {
      bail!("stacked weights differ in type or shape");
    }
    if !pad && !k.is_multiple_of(32) {
      bail!("linear layer {k}→{rows}: needs k % 32 == 0");
    }
    // Buffers start zeroed, so the padding rows are only left unwritten.
    let n = rows.next_multiple_of(64);
    let cols = if rows.is_multiple_of(32) { rows } else { n };
    let kp = k.next_multiple_of(32);
    // Q4 and Q5 conv rows stay in file order. `src_k` is that width; the GEMM's `k` stays `kp`.
    let class = formats::classify(w0.ty);
    let packed = matches!(class, WeightClass::Packed(spec) if spec.elems == 32);
    // The file is streamed in pieces of 8192 Q8_0 blocks straight into the mapped buffers.
    const PIECE: usize = 34 << 13;
    let src_k = if kp != k && packed { k } else { 0 };
    if src_k != 0 && !(rows * k).is_multiple_of(32) {
      bail!("quantized conv {k}×{rows} is not a whole number of blocks");
    }
    // One spare block so a scalar lane can read the 4-wide word that holds the last codes.
    let tail = usize::from(src_k != 0);
    let mut fits_f16 = true;
    let weight = match class {
      _ if kp != k && src_k == 0 => {
        let mut padded = vec![0f32; rows * kp];
        let w = weights.iter().map(super::gguf::Tensor::to_f32).collect::<Result<Vec<_>>>()?;
        for (row, w) in padded.chunks_mut(kp).zip(w.iter().flat_map(|w| w.chunks(k))) {
          fits_f16 &= w.iter().all(|&x| f32_fits_f16(x));
          row[..k].copy_from_slice(w);
        }
        let mut f = self.fill(n * kp * 4, rows * kp * 4)?;
        f.slice(0..rows * kp * 4).copy_from_slice(bytemuck::cast_slice(&padded));
        LinearWeight::F32(self.filled(f))
      }
      WeightClass::F32 | WeightClass::F16 => {
        let width = if w0.ty == Type::F32 { 4 } else { 2 };
        let mut f = self.fill(n * k * width, rows * k * width)?;
        let mut at = 0;
        for w in weights {
          w.read(PIECE, |i, piece| {
            if w0.ty == Type::F32 {
              let max_bits = piece
                .as_chunks::<4>()
                .0
                .iter()
                .fold(0u32, |m, &b| m.max(u32::from_le_bytes(b) & 0x7fff_ffff));
              fits_f16 &= max_bits <= F32_MAX_F16_BITS;
            }
            f.slice(at + i..at + i + piece.len()).copy_from_slice(piece);
          })?;
          at += w.len() * width;
        }
        let buf = self.filled(f);
        if w0.ty == Type::F32 { LinearWeight::F32(buf) } else { LinearWeight::F16(buf) }
      }
      WeightClass::Q8_0 => {
        let (mut dv, mut sv) = (self.fill(n * k, rows * k)?, self.fill(n * k / 16, rows * k / 16)?);
        let mut block = 0;
        for w in weights {
          w.read(PIECE, |i, piece| {
            // Each block's scale and data go straight into the mappings.
            let blocks = piece.as_chunks::<34>().0;
            let (a, b) = (block + i / 34, block + i / 34 + blocks.len());
            let d = dv.slice(a * 32..b * 32).into_chunks::<32>().0;
            d.write_iter(blocks.iter().map(|q| <[u8; 32]>::try_from(&q[2..]).unwrap()));
            let s = sv.slice(a * 2..b * 2).into_chunks::<2>().0;
            let mut max_scale = 0u16;
            s.write_iter(blocks.iter().map(|q| {
              let factor = [q[0], q[1]];
              max_scale = max_scale.max(q8_scale_abs(factor));
              factor
            }));
            fits_f16 &= max_scale <= Q8_MAX_F16_SCALE;
          })?;
          block += w.len() / 32;
        }
        LinearWeight::Q8_0 { data: self.filled(dv), scales: self.filled(sv) }
      }
      WeightClass::Packed(spec) => {
        let (elems, in_b, d_b, s_b) =
          (spec.elems, spec.file_bytes, spec.data_bytes, spec.scale_bytes);
        if elems == 256 && weights.iter().any(|w| !w.len().is_multiple_of(elems)) {
          bail!("linear layer {k}→{rows}: {:?} needs a multiple of {elems} weights", spec.ty);
        }
        // One file block unpacks to one data block and one scale/metadata block.
        let blocks = |rows: usize| rows * k / elems;
        let (mut dv, mut sv) = (
          self.fill(blocks(n) * d_b + tail * d_b, blocks(rows) * d_b)?,
          self.fill(blocks(n) * s_b + tail * s_b, blocks(rows) * s_b)?,
        );
        let (mut data, mut scale) =
          ([0u8; formats::MAX_DATA_BYTES], [0u8; formats::MAX_SCALE_BYTES]);
        let mut block = 0;
        for w in weights {
          w.read(in_b << 13, |i, piece| {
            let first = block + i / in_b;
            for (bi, blk) in piece.chunks_exact(in_b).enumerate() {
              let dst = first + bi;
              let mut d_out = dv.slice(dst * d_b..(dst + 1) * d_b);
              let mut s_out = sv.slice(dst * s_b..(dst + 1) * s_b);
              fits_f16 &= (spec.pack)(blk, &mut data[..d_b], &mut scale[..s_b]);
              d_out.copy_from_slice(&data[..d_b]);
              s_out.copy_from_slice(&scale[..s_b]);
            }
          })?;
          block += w.len() / elems;
        }
        LinearWeight::Quant { kind: spec.gemm, data: self.filled(dv), scales: self.filled(sv) }
      }
      WeightClass::BF16 => {
        // Stored as the high 16 bits of f32: widen to F32 once at load.
        let mut f = self.fill(n * k * 4, rows * k * 4)?;
        let mut at = 0;
        for w in weights {
          let v = w.to_f32()?;
          fits_f16 &= v.iter().all(|&x| f32_fits_f16(x));
          let bytes: &[u8] = bytemuck::cast_slice(&v);
          f.slice(at * 4..(at + v.len()) * 4).copy_from_slice(bytes);
          at += v.len();
        }
        LinearWeight::F32(self.filled(f))
      }
    };
    let dual = bias.len().saturating_sub(rows);
    if !bias.is_empty() && bias.len() < rows || dual > rows {
      bail!("linear layer {k}→{rows}: bias has {} values", bias.len());
    }
    let (own, second) = bias.split_at(bias.len() - dual);
    let mut padded = vec![0.0; n.max(cols + dual)];
    padded[..own.len()].copy_from_slice(own);
    padded[cols..cols + dual].copy_from_slice(second);
    let bias = self.upload(&padded)?;
    #[cfg(all(test, feature = "hub"))]
    self.note_weights(rows, n, k, weight.kind() as usize, weight.buffer(), weight.scales());
    self.mark_fast_gemm_used(weight.kind());
    Ok(Linear { n, cols, k: kp, src_k, dual, fits_f16, weight, bias })
  }

  #[cfg(all(test, feature = "hub"))]
  fn note_weights(
    &self,
    rows: usize,
    n: usize,
    k: usize,
    ty: usize,
    weight: &Buffer,
    scales: Option<&Buffer>,
  ) {
    let Some(slot) = &self.packed else { return };
    slot.lock().unwrap_or_else(PoisonError::into_inner).push(WeightBytes {
      rows,
      n,
      k,
      ty,
      weight: weight.size(),
      scales: scales.map_or(0, Buffer::size),
    });
  }

  /// The linear uploads recorded for this device, then forgotten.
  #[cfg(all(test, feature = "hub"))]
  pub(crate) fn weight_bytes(&self) -> Vec<WeightBytes> {
    let Some(slot) = &self.packed else { return Vec::new() };
    std::mem::take(&mut slot.lock().unwrap_or_else(PoisonError::into_inner))
  }

  pub fn channels(&self, w: &[f32], b: &[f32]) -> Result<Channels> {
    Ok(Channels { w: self.upload(w)?, b: self.upload(b)? })
  }

  fn decoder(&self) -> &Decoder {
    self.kernels.decoder.get_or_init(|| {
      let device = &self.device;
      let sg = self.use_subgroup(32);
      let flash_causal = (self.fast.attention.is_some() || self.fast.relative.is_some())
        .then(|| {
          let facts = self.op_facts();
          let mut skipped = Vec::new();
          let op = kernels::FLASH_CAUSAL.choose(device, &facts, &mut skipped);
          for (_, reason) in skipped {
            if let Some(rejection) = reason.kernel_rejection() {
              self.record_lazy_rejected(rejection);
            }
          }
          op
        })
        .flatten();
      let layer_norm_sg = self.fast.layer_norm_sg
        || (sg
          && match self.kernels.ops.layer_norm_sg.get(
            device,
            &self.kernels.ops.layer_norm_abi.layout,
            (),
          ) {
            Ok(_) => true,
            Err(reason) => {
              self.record_lazy_rejected(KernelRejection::new(
                KernelId::DecoderLayerNormSg,
                reason.clone(),
              ));
              false
            }
          });
      Decoder {
        layer_norm_sg,
        gemvs: kernels::GemvKernels::new(device, self.gemm_abi.clone(), sg),
        decode: kernels::Decode::new(device, sg),
        flash_causal,
      }
    })
  }

  /// Number of weight-specialized decoder pipelines compiled so far (out of 140 possible).
  #[cfg(test)]
  pub(crate) fn decoder_pipeline_count(&self) -> usize {
    self.kernels.decoder.get().map_or(0, |d| d.gemvs.compiled_count())
  }

  /// Number of fast GEMM pipelines currently kept (2 per initialized weight type).
  #[cfg(test)]
  pub(crate) fn fast_gemm_pipeline_count(&self) -> usize {
    self.fast.gemm.as_ref().map_or(0, FastGemm::compiled_count)
  }

  fn use_subgroup(&self, min_wave: u32) -> bool {
    let min_sg = self.probed_wave.unwrap_or(self.subgroups[0]);
    self.device.features().contains(wgpu::Features::SUBGROUP) && min_sg >= min_wave
  }

  /// Fast GEMM pipeline and dispatch grid for `m` rows of `l`, or `None` for the portable GEMM.
  fn fast_gemm(&self, l: &Linear, m: usize) -> Option<(&Pipeline, [usize; 3])> {
    if !l.fits_f16 {
      return None;
    }
    let g = self.fast.gemm.as_ref()?;
    let short = 4 * usize::from(g.tier.matrix_size().dim());
    let (cols, m8, m4) = (l.n.div_ceil(2 * short), m.div_ceil(2 * short), m.div_ceil(short));
    let (min_wgs, row_wgs, row_num, row_den) = match (g.tier.matrix_size(), self.info.kind) {
      (MatrixSize::M16, DeviceKind::IntegratedGpu) => (8, 16, 4, 3),
      // Tiles 128 wide (F = 16) in fewer than 16 workgroups ran slower than the portable 64×64
      // ones on an RTX 4060: GigaAM's 768-wide layers at 113 rows, 12 workgroups, by 1.5×.
      (MatrixSize::M16, _) => (16, 64, 20, 11),
      (MatrixSize::M8, _) => (0, 64, 20, 11),
    };
    if cols * m4 < min_wgs {
      return None;
    }
    let pair = self.ensure_fast_gemm(l.weight.kind())?;
    // 8F-row tiles unless they leave few workgroups or pad more rows than 4F-row ones.
    let (k, row_tiles) = if m8 * cols >= row_wgs && m8 * row_num <= m4 * row_den {
      (&pair.tall, m8)
    } else {
      (&pair.short, m4)
    };
    Some((k, [cols, row_tiles, 1]))
  }

  /// Whether `Pass::attend_rows_at` runs the tiled subgroup `flash_causal` kernel for the given
  /// attention geometry (skipping the `part` scratch buffer when `rows >= 16`).
  pub(crate) fn flash_causal_supports(&self, heads: usize, group: usize, hd: usize) -> bool {
    flash_causal_shape_ok(heads, group, hd) && self.decoder().flash_causal.is_some()
  }

  /// Whether `attention_batched` can run multiple chunks in one dispatch for `head_dim`.
  pub fn supports_batched_attention(&self, head_dim: usize) -> bool {
    self.fast.attention.as_ref().is_some_and(|a| a.is_subgroup() && a.supports(head_dim))
  }

  fn has_fast_attention(&self, facts: &kernel::Facts, head_dim: usize, relative: bool) -> bool {
    if relative {
      self.fast.relative.as_ref().is_some_and(|r| r.supports(facts, head_dim))
    } else {
      self.fast.attention.as_ref().is_some_and(|a| a.supports(head_dim))
    }
  }

  /// Floats of attention scratch for `t` frames: the portable path without flash attention keeps
  /// all scores. Checks candidate capability/limit rules without compiling any shader.
  pub fn scores_len(&self, t: usize, heads: usize, head_dim: usize, relative: bool) -> usize {
    let facts = self.op_facts();
    if self.has_fast_attention(&facts, head_dim, relative)
      || self.kernels.portable_flash_supports(&facts, head_dim, relative)
    {
      1
    } else {
      heads * t * t
    }
  }

  fn begin(&self) -> (wgpu::CommandEncoder, wgpu::ComputePass<'static>) {
    let mut encoder =
      self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let pass =
      encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default()).forget_lifetime();
    (encoder, pass)
  }

  /// Records the dispatches of `record` (one submission, or more with `Pass::layers`), runs them,
  /// and reads back `len` f32s of `out` through the `read` buffer. `groups` caches bind groups by
  /// dispatch index, so a caller must record the same dispatch sequence over the same buffers each
  /// time, and clear it when buffers change.
  pub fn run(
    &self,
    groups: &mut Groups,
    out: &Buffer,
    read: &Buffer,
    len: usize,
    record: impl FnOnce(&mut Pass),
  ) -> Result<Vec<f32>> {
    let busy = self.busy();
    let (r, _) = self.record_call(groups, out, read, len, record);
    self.complete(busy, r, || ())
  }

  /// `run` in two halves, so the CPU can record the next call while the GPU runs this one: records
  /// a call, which must not use `Pass::layers`, for `finish`.
  pub fn record(
    &self,
    groups: &mut Groups,
    out: &Buffer,
    read: &Buffer,
    len: usize,
    record: impl FnOnce(&mut Pass),
  ) -> Recorded {
    let (r, queued) = self.record_call(groups, out, read, len, record);
    assert!(!queued, "Gpu::record of a call with Pass::layers");
    r
  }

  /// Submits a call from `record`, runs `meanwhile` while the GPU works, then waits for it and
  /// returns its output, read through the buffer `record` copied into.
  pub fn finish(&self, r: Recorded, meanwhile: impl FnOnce()) -> Result<Vec<f32>> {
    self.complete(self.busy(), r, meanwhile)
  }

  fn busy(&self) -> MutexGuard<'_, ()> {
    self.busy.lock().unwrap_or_else(PoisonError::into_inner)
  }

  fn record_call(
    &self,
    groups: &mut Groups,
    out: &Buffer,
    read: &Buffer,
    len: usize,
    record: impl FnOnce(&mut Pass),
  ) -> (Recorded, bool) {
    let call = self.calls.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
    let mut p = Pass::new(self, groups, call);
    record(&mut p);
    let (mut encoder, marked, queued) = p.finish_call(out);
    assert!(marked as u64 <= MARKS, "submission exceeded {MARKS} completion marks");
    let (size, marks) = ((len * 4) as u64, marked as u64 * 4);
    encoder.copy_buffer_to_buffer(out, 0, read, 0, size);
    encoder.copy_buffer_to_buffer(&self.marks, 0, &self.marks_read, 0, marks);
    let read = read.clone();
    (Recorded { commands: encoder.finish(), call, size, marks, read }, queued)
  }

  fn complete(
    &self,
    _busy: MutexGuard<'_, ()>,
    r: Recorded,
    meanwhile: impl FnOnce(),
  ) -> Result<Vec<f32>> {
    let Recorded { commands, call, size, marks, read } = r;
    self.queue.submit([commands]);
    meanwhile();

    let slices = [read.slice(..size), self.marks_read.slice(..marks)];
    let (tx, rx) = mpsc::channel();
    for slice in &slices {
      let tx = tx.clone();
      slice.map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    }
    // The buffers are mapped or being mapped from here: every exit path, be it a failed poll, a
    // map error, a failed `get_mapped_range` or a panic, must unmap them or `marks_read` stays
    // mapped and wedges every later call on this `Gpu`.
    let _unmap_read = MappedGuard(&read);
    let _unmap_marks = MappedGuard(&self.marks_read);
    self.device.poll(wgpu::PollType::wait_indefinitely())?;
    for _ in &slices {
      rx.recv().unwrap()?;
    }
    let data = bytemuck::cast_slice(&slices[0].get_mapped_range()?).to_vec();
    let done =
      bytemuck::cast_slice::<_, u32>(&slices[1].get_mapped_range()?).iter().all(|&m| m == call);
    if let Some(failure) = self.failure.lock().unwrap_or_else(PoisonError::into_inner).take() {
      return Err(Error::Gpu(failure));
    }
    if !done {
      return Err(Error::Gpu("the driver did not finish the work (cancelled as too long?)".into()));
    }
    Ok(data)
  }
}

/// Unmaps a buffer when dropped, for every exit path out of a readback.
struct MappedGuard<'a>(&'a wgpu::Buffer);

impl Drop for MappedGuard<'_> {
  fn drop(&mut self) {
    self.0.unmap();
  }
}

/// A call recorded by `Gpu::record`, to run with `Gpu::finish`.
pub struct Recorded {
  commands: wgpu::CommandBuffer,
  call: u32,
  /// Bytes to read back: the output and the marks.
  size: u64,
  marks: u64,
  /// The buffer the output was copied into, and is read back from.
  read: Buffer,
}

/// A weight buffer being written (see `Gpu::fill`).
struct Fill {
  buffer: Buffer,
  view: View,
}

/// The buffer's own mapping on unified memory, else a staging buffer for wgpu to copy from. That
/// one isn't zeroed before it is written, unlike the staging buffer of one mapped at creation.
enum View {
  Mapped(wgpu::BufferViewMut),
  Staged(wgpu::QueueWriteBufferView),
}

impl Fill {
  fn slice(&mut self, range: std::ops::Range<usize>) -> wgpu::WriteOnly<'_, [u8]> {
    match &mut self.view {
      View::Mapped(v) => v.slice(range),
      View::Staged(v) => v.slice(range),
    }
  }
}

/// Bit pattern of `65504.0f32` (binary16's largest finite value); unsigned magnitude comparison
/// also rejects `±Inf` and `NaN`.
const F32_MAX_F16_BITS: u32 = 0x477f_e000;

/// Magnitude bit pattern of `511.75f16` (`65504 / 128`), the largest Q8_0 block scale whose
/// dequantized weights (`q * scale`, `q` in `-128..=127`) are guaranteed to fit binary16.
const Q8_MAX_F16_SCALE: u16 = 0x5fff;

/// Whether `x` is finite and within binary16's exact finite range (`|x| <= 65504`).
#[inline]
pub(super) const fn f32_fits_f16(x: f32) -> bool {
  (x.to_bits() & 0x7fff_ffff) <= F32_MAX_F16_BITS
}

/// Unsigned magnitude bits of a little-endian binary16 Q8_0 block scale.
#[inline]
const fn q8_scale_abs(scale_le: [u8; 2]) -> u16 {
  u16::from_le_bytes(scale_le) & 0x7fff
}

fn fail(failure: &Mutex<Option<String>>, message: String) {
  failure.lock().unwrap_or_else(PoisonError::into_inner).get_or_insert(message);
}

/// Keys per workgroup of `Pass::attend`.
const ATTEND_KEYS: usize = 256;

/// The widest head `Pass::g4_attend` supports (Gemma 4 uses 256 and 512).
pub(crate) const G4_MAX_HEAD: usize = 512;

pub(crate) const Q35_ARGMAX_PARTS: usize = 32;

/// Floats of `Pass::attend`'s scratch for up to `n` keys.
pub fn attend_len(n: usize, heads: usize, head_dim: usize) -> usize {
  n.div_ceil(ATTEND_KEYS) * heads * (head_dim + 2)
}

/// Rows of projected positions for relative attention over `t` frames: positions t + 15 down to
/// 1 − t. The first 16 are only read by the fast kernel's partial tiles, as are 64 more rows past
/// the end, which a buffer must have (finite) too.
pub fn pos_rows(t: usize) -> usize {
  2 * t + 15
}

/// Output length of a stride-2 conv with kernel 3 and padding 1 (or kernel 5 and padding 2).
pub const fn half(n: usize) -> usize {
  (n - 1) / 2 + 1
}

/// A Vulkan or Metal adapter, else DX12 (Windows without a Vulkan driver), which has no fast tier.
/// `WGPU_BACKEND` (e.g. `dx12`) and wgpu's other `WGPU_*` variables override the choice, within
/// these three: `Api` names no other.
fn adapter() -> Result<wgpu::Adapter> {
  Ok(picked()?.1)
}

/// `adapter()`'s adapter and the instance it came from.
fn picked() -> Result<(wgpu::Instance, wgpu::Adapter)> {
  let request = |backends| {
    let instance = instance(backends);
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
      power_preference: wgpu::PowerPreference::HighPerformance,
      ..Default::default()
    }))?;
    Ok::<_, wgpu::RequestAdapterError>((instance, adapter))
  };
  let primary = request(wgpu::Backends::VULKAN | wgpu::Backends::METAL);
  Ok(primary.or_else(|e| request(wgpu::Backends::DX12).map_err(|_| e))?)
}

/// An instance of `backends`, within those wgpu's `WGPU_*` variables allow.
fn instance(backends: wgpu::Backends) -> wgpu::Instance {
  let mut desc = wgpu::InstanceDescriptor::new_without_display_handle().with_env();
  desc.backends &= backends;
  wgpu::Instance::new(desc)
}

/// Fast-path pipelines compiled for a [`KernelPlan`], before their probes.
enum CompiledFast {
  None,
  Subgroup { flash: Option<FastAttention> },
  Coop { tier: FastTier, fast: Option<Box<FastPipelines>>, metal_gemm: Option<MetalGemm> },
}

struct MslCompiled {
  cast: Option<(kernel::Abi<kernels::Cast>, Pipeline)>,
  gemm: ByWeight<Pipeline>,
}

/// Compiles `gemm_tensor.metal` from source; returns the error text if it fails.
fn compile_tensor(
  device: &wgpu::Device,
  gemm_abi: &kernel::Abi<kernels::Gemm>,
  cache: Option<&wgpu::PipelineCache>,
) -> CompileResult<TensorGemm> {
  // One instantiation per weight type, generated from the registry.
  let source = kernels::gemm_tensor_source(&GemmWeight::ALL);
  let MslCompiled { cast, gemm } =
    compile_msl(device, gemm_abi, cache, &source, true, &GemmWeight::ALL)?;
  let (cast_abi, cast) =
    cast.ok_or_else(|| RejectionReason::Compile("missing cast pipeline".to_owned()))?;
  Ok(TensorGemm { cast_abi, cast, gemm })
}

/// Weight types `gemm_simd.metal` instantiates: its F32, F16 and Q8_0 kernels. Other weight
/// formats fall back to the portable GEMM.
const SIMD_WEIGHTS: [GemmWeight; 3] = [GemmWeight::F32, GemmWeight::F16, GemmWeight::Q8_0];

/// Compiles `gemm_simd.metal`'s three weight kernels; returns the error text if it fails.
fn compile_simd(
  device: &wgpu::Device,
  gemm_abi: &kernel::Abi<kernels::Gemm>,
  cache: Option<&wgpu::PipelineCache>,
) -> CompileResult<ByWeight<Pipeline>> {
  let source = kernels::gemm_simd_source(&SIMD_WEIGHTS);
  compile_msl(device, gemm_abi, cache, &source, false, &SIMD_WEIGHTS).map(|c| c.gemm)
}

/// Compiles `source`'s GEMMs for `weights` (and `cast`, if `cast`) against the shared
/// `Abi<Gemm>` (and `Abi<Cast>`); returns the error text if it fails.
fn compile_msl(
  device: &wgpu::Device,
  gemm_abi: &kernel::Abi<kernels::Gemm>,
  cache: Option<&wgpu::PipelineCache>,
  source: &str,
  cast: bool,
  weights: &[GemmWeight],
) -> CompileResult<MslCompiled> {
  try_compile(device, || {
    let entry_points: Vec<_> = cast
      .then_some("cast")
      .into_iter()
      .chain(weights.iter().map(|w| w.tensor_entry()))
      .map(|n| wgpu::PassthroughShaderEntryPoint {
        name: n.into(),
        workgroup_size: (if n == "cast" { 256 } else { 128 }, 1, 1),
      })
      .collect();
    let desc = wgpu::ShaderModuleDescriptorPassthrough {
      entry_points: entry_points.into(),
      msl: Some(source.into()),
      ..Default::default()
    };
    // SAFETY: the kernels index only inside the buffers `Pass::gemm` sizes for them, which sit in
    // the Metal slots their layouts below give them.
    let module = unsafe { device.create_shader_module_passthrough(desc) };
    let pipeline = |entry: &str, layout: &wgpu::PipelineLayout| {
      device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: Some(layout),
        module: &module,
        entry_point: Some(entry),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache,
      })
    };
    let cast = cast.then(|| {
      let cast_abi = kernel::Abi::<kernels::Cast>::new(device);
      let p = pipeline("cast", &cast_abi.layout);
      (cast_abi, p)
    });
    // Weight types the source doesn't export keep the first exported kernel (made once, only if
    // needed): `Pass::gemm` dispatches only the exported ones and falls back for the rest.
    let mut spare: Option<Pipeline> = None;
    let gemm = ByWeight::new(|w| {
      if weights.contains(&w) {
        return pipeline(w.tensor_entry(), &gemm_abi.layout);
      }
      let first = weights.first().copied().unwrap_or(GemmWeight::Q8_0);
      spare.get_or_insert_with(|| pipeline(first.tensor_entry(), &gemm_abi.layout)).clone()
    });
    MslCompiled { cast, gemm }
  })
}

fn module_labeled(device: &wgpu::Device, label: Option<&str>, source: &str) -> wgpu::ShaderModule {
  let desc =
    wgpu::ShaderModuleDescriptor { label, source: wgpu::ShaderSource::Wgsl(source.into()) };
  // SAFETY: the bundled kernels only index inside the buffers their callers size for them.
  unsafe { device.create_shader_module_trusted(desc, wgpu::ShaderRuntimeChecks::unchecked()) }
}

#[cfg(test)]
fn module(device: &wgpu::Device, source: &str) -> wgpu::ShaderModule {
  module_labeled(device, None, source)
}

/// An explicit bind-group layout and matching pipeline layout for storage buffers at bindings
/// `0..bindings.len()`, writable where a binding's `bool` is false, with `immediates` bytes of
/// push constants.
///
/// A binding's `min_binding_size` lets `wgpu-core` validate a buffer once, at bind-group creation,
/// instead of tracking a late-bound size on every bind and dispatch; `None` accepts any size.
///
/// Pipelines that share one layout also share `wgpu-core`'s binder, so their bind groups stay
/// valid across transitions.
pub(super) fn shared_pipeline_layout(
  device: &wgpu::Device,
  label: &str,
  bindings: &[(bool, Option<u64>)],
  immediates: u32,
) -> (wgpu::BindGroupLayout, wgpu::PipelineLayout) {
  let entries: Vec<_> = bindings
    .iter()
    .enumerate()
    .map(|(binding, &(read_only, min_binding_size))| wgpu::BindGroupLayoutEntry {
      binding: binding as u32,
      visibility: wgpu::ShaderStages::COMPUTE,
      ty: wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only },
        has_dynamic_offset: false,
        min_binding_size: min_binding_size.and_then(wgpu::BufferSize::new),
      },
      count: None,
    })
    .collect();
  let group = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
    label: Some(label),
    entries: &entries,
  });
  let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
    label: Some(label),
    bind_group_layouts: &[Some(&group)],
    immediate_size: immediates,
  });
  (group, layout)
}

#[cfg(test)]
fn pipeline(
  device: &wgpu::Device,
  module: &wgpu::ShaderModule,
  entry: &str,
  constants: &[(&str, f64)],
) -> Pipeline {
  pipeline_with_layout(device, module, entry, entry, constants, None, None)
}

fn pipeline_with_layout(
  device: &wgpu::Device,
  module: &wgpu::ShaderModule,
  label: &str,
  entry: &str,
  constants: &[(&str, f64)],
  layout: Option<&wgpu::PipelineLayout>,
  cache: Option<&wgpu::PipelineCache>,
) -> Pipeline {
  device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
    label: Some(label),
    layout,
    module,
    entry_point: Some(entry),
    compilation_options: wgpu::PipelineCompilationOptions {
      constants,
      zero_initialize_workgroup_memory: false,
    },
    cache,
  })
}

mod pass;
pub use pass::Pass;
pub(crate) use pass::{
  AttendArgs, AttentionArgs, ConvGluArgs, CopyColsArgs, DepthwiseArgs, G3AttendArgs, G3KvPackArgs,
  G3RmsAddArgs, G4AttendArgs, G4HeadNormArgs, G4RmsAddArgs, GemvRmsArgs, Im2col2dArgs, KvCacheRef,
  MixNormArgs, PackArgs, Q3bAttendArgs, Q3bPackQ8Args, Q3bQkvArgs, Q35ArgmaxArgs, Q35AttendArgs,
  Q35AttnPrepArgs, Q35AttnPrepAt, Q35BatchLanes, Q35ConvArgs, Q35ConvAt, Q35GdnArgs, Q35GdnAt,
  Q35LaneMask, Q35LaneSlice, QkNormArgs, QkvNormPackArgs, RmsNormArgs, StackedOut,
  TigerAvgPoolArgs, TigerConvDims, TigerDwConvArgs, TigerGlobLnArgs, TigerImsArgs, TigerLnResDims,
  TigerPackDims, TigerQkvPostArgs, TigerScatterCtxArgs, TigerTransposeDims, ZapConvArgs,
  tiger_linear_view,
};

#[cfg(test)]
mod arena_slot_tests {
  use std::cell::RefCell;
  use std::rc::Rc;

  use super::ArenaSlot;

  /// Logs its name when dropped, to observe the order of drops and builds.
  struct Tracked(&'static str, Rc<RefCell<Vec<&'static str>>>);

  impl Drop for Tracked {
    fn drop(&mut self) {
      self.1.borrow_mut().push(self.0);
    }
  }

  #[test]
  fn arena_slot_drops_the_old_value_before_rebuilding() {
    let log = Rc::new(RefCell::new(Vec::new()));
    let slot = ArenaSlot::new();
    drop(slot.get_or_rebuild(|_| false, || Tracked("first", log.clone())));

    let kept = slot.get_or_rebuild(|_| true, || unreachable!("a kept value is not rebuilt"));
    assert!(matches!(kept.as_ref(), Some(Tracked("first", _))));
    drop(kept);

    let rebuilt = slot.get_or_rebuild(
      |_| false,
      || {
        log.borrow_mut().push("build");
        Tracked("second", log.clone())
      },
    );
    assert_eq!(*log.borrow(), ["first", "build"]);
    drop(rebuilt);
    drop(slot);
    assert_eq!(*log.borrow(), ["first", "build", "second"]);
  }
}

#[cfg(test)]
mod metal_simd_tests {
  use super::{GemmWeight, SIMD_WEIGHTS};

  /// Every entry point `gemm_simd.metal` exports has a pipeline, and no others: compile picks
  /// exactly [`SIMD_WEIGHTS`].
  #[test]
  fn simd_weights_match_the_metal_exports() {
    let source = super::kernels::gemm_simd_source(&SIMD_WEIGHTS);
    let exports: Vec<&str> = source
      .split("host_name(\"")
      .skip(1)
      .map(|rest| &rest[..rest.find('"').expect("host_name closes its quote")])
      .collect();
    assert_eq!(exports, SIMD_WEIGHTS.map(GemmWeight::tensor_entry));
  }
}

pub(super) const fn flash_causal_shape_ok(heads: usize, group: usize, hd: usize) -> bool {
  hd <= 128 && hd.is_multiple_of(8) && heads <= 0xffff && group <= 0xff
}

#[cfg(test)]
mod tests;
