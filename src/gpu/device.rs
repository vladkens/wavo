// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::Kernels;
use super::tiers::{Fast, FastTier, Matrix16, PortableGemmMode, PortableTile, RowTiling};
use crate::error::{Error, Result};

/// Features the cooperative-matrix tiers need: subgroups, their barriers, F16, and the matrices.
pub(super) const COOP: wgpu::Features = wgpu::Features::SUBGROUP
  .union(wgpu::Features::SUBGROUP_BARRIER)
  .union(wgpu::Features::SHADER_F16)
  .union(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX);

/// PCI hardware vendor reported by `wgpu::AdapterInfo::vendor`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Vendor {
  Amd,
  Nvidia,
  Intel,
  Llvmpipe,
  Other(u32),
}

impl From<u32> for Vendor {
  fn from(id: u32) -> Self {
    match id {
      0x1002 => Self::Amd,
      0x10de => Self::Nvidia,
      0x8086 => Self::Intel,
      0x10005 => Self::Llvmpipe,
      other => Self::Other(other),
    }
  }
}

impl Vendor {
  const fn id(self) -> u32 {
    match self {
      Self::Amd => 0x1002,
      Self::Nvidia => 0x10de,
      Self::Intel => 0x8086,
      Self::Llvmpipe => 0x10005,
      Self::Other(id) => id,
    }
  }
}

/// GPU driver implementation parsed from `wgpu::AdapterInfo` (separate from `wgpu::Backend` and
/// `Vendor`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Driver {
  Metal,
  Dx12,
  Radv,
  Nvidia,
  Nvk,
  AmdProprietary,
  Amd,
  Intel,
  Llvmpipe,
  MoltenVk,
  Other,
}

impl Driver {
  /// Maps Vulkan's `VkPhysicalDeviceDriverPropertiesKHR::driverName` (`wgpu::AdapterInfo::driver`)
  /// to a known driver.
  fn from_vulkan_name(name: &str) -> Option<Self> {
    match name {
      "radv" => Some(Self::Radv),
      "NVIDIA" => Some(Self::Nvidia),
      "NVK" => Some(Self::Nvk),
      "AMD proprietary driver" => Some(Self::AmdProprietary),
      "AMD open-source driver" => Some(Self::Amd),
      "Intel open-source Mesa driver" | "Intel Corporation" => Some(Self::Intel),
      "llvmpipe" => Some(Self::Llvmpipe),
      "MoltenVK" => Some(Self::MoltenVk),
      _ => None,
    }
  }
}

impl From<&wgpu::AdapterInfo> for Driver {
  fn from(info: &wgpu::AdapterInfo) -> Self {
    match info.backend {
      wgpu::Backend::Metal => Self::Metal,
      wgpu::Backend::Dx12 => Self::Dx12,
      wgpu::Backend::Vulkan => {
        Self::from_vulkan_name(&info.driver).unwrap_or_else(|| match Vendor::from(info.vendor) {
          Vendor::Llvmpipe => Self::Llvmpipe,
          Vendor::Nvidia => Self::Nvidia,
          Vendor::Amd => Self::AmdProprietary,
          Vendor::Intel => Self::Intel,
          Vendor::Other(_) => Self::Other,
        })
      }
      _ => Self::Other,
    }
  }
}

/// GPU silicon whose fast-kernel tuning differs from its driver's default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Silicon {
  /// Apple M5 / A19 and newer, with Metal 4 neural accelerators.
  AppleM5OrNewer,
  /// AMD Phoenix (Radeon 760M/780M, PCI device `0x15bf`), where paired GEMM row tiles win.
  AmdPhoenix,
  Generic,
}

impl From<&wgpu::AdapterInfo> for Silicon {
  fn from(info: &wgpu::AdapterInfo) -> Self {
    const AMD_PHOENIX: u32 = 0x15bf;
    match (Vendor::from(info.vendor), info.device) {
      (Vendor::Amd, AMD_PHOENIX) => Self::AmdPhoenix,
      _ if tensor_chip(&info.name) => Self::AppleM5OrNewer,
      _ => Self::Generic,
    }
  }
}

/// What kernel tier selection depends on, from an adapter's info and features.
pub(super) struct AdapterFacts {
  pub(super) backend: wgpu::Backend,
  pub(super) driver: Driver,
  pub(super) vendor: Vendor,
  pub(super) silicon: Silicon,
  pub(super) device_type: wgpu::DeviceType,
  pub(super) features: wgpu::Features,
  pub(super) subgroups: [u32; 2],
  pub(super) matrices: Vec<wgpu::CooperativeMatrixProperties>,
}

impl From<&wgpu::Adapter> for AdapterFacts {
  fn from(adapter: &wgpu::Adapter) -> Self {
    Self::from_adapter(adapter, &adapter.get_info())
  }
}

impl AdapterFacts {
  pub(super) fn from_adapter(adapter: &wgpu::Adapter, info: &wgpu::AdapterInfo) -> Self {
    Self {
      backend: info.backend,
      driver: Driver::from(info),
      vendor: Vendor::from(info.vendor),
      silicon: Silicon::from(info),
      device_type: info.device_type,
      features: adapter.features(),
      subgroups: [info.subgroup_min_size, info.subgroup_max_size],
      matrices: adapter.cooperative_matrix_properties(),
    }
  }

  /// Whether a non-cooperative adapter can run `relative_f16.wgsl` and `flash_sg.wgsl`.
  fn supports_subgroup_attention(&self) -> bool {
    self.device_type != wgpu::DeviceType::Cpu
      && self.backend != wgpu::Backend::Dx12
      && self.features.contains(wgpu::Features::SUBGROUP)
      && self.subgroups[0] >= 8
  }

  pub(super) fn mappable(&self) -> bool {
    self.device_type == wgpu::DeviceType::IntegratedGpu
      && self.features.contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS)
  }
}

/// Which GEMM runs on an 8×8 cooperative-matrix adapter (Apple GPUs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Metal8Gemm {
  /// Cooperative 8×8 WGSL GEMM (`gemm_fast.wgsl`).
  Coop,
  /// `gemm_simd.metal` via `PASSTHROUGH_SHADERS`.
  Simd,
  /// `gemm_tensor.metal` (Metal 4 neural accelerators) via `PASSTHROUGH_SHADERS`.
  Tensor,
}

/// Mutually exclusive kernel execution plan chosen for an adapter before device creation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum KernelPlan {
  /// Portable F32 GEMM only (CPU adapter, `fast == false`, or `WAVO_KERNELS=portable*`).
  Portable(PortableTile),
  /// Non-cooperative GPU: optional `gemm_f16.wgsl` and/or subgroup f16 attention.
  NonCoop { f16_gemm: bool, subgroup_attention: bool },
  /// 8×8 cooperative matrices (Apple), with the selected GEMM implementation.
  Matrix8(Metal8Gemm),
  /// 16×16 cooperative matrices (NVIDIA / RADV Wave64), with 128×32 portable fallback GEMM.
  Matrix16(Matrix16),
}

impl KernelPlan {
  /// Validates `forced` (if any) and resolves the execution plan in one pass over
  /// [`choose_kernels`]. 128-wide tiles crashed WARP on an ARM64 VM, which no error can report,
  /// so a CPU adapter takes only the 64-wide one.
  pub(super) fn resolve(
    fast: bool,
    forced: Option<Forced>,
    facts: &AdapterFacts,
    name: &str,
  ) -> Result<Self> {
    if let Some(Forced::Portable(tile)) = forced {
      if matches!(tile, PortableTile::Rows64 | PortableTile::Rows32)
        && facts.device_type == wgpu::DeviceType::Cpu
      {
        return Err(Error::Gpu(format!(
          "WAVO_KERNELS: {:?} can't run on {name}",
          Forced::Portable(tile)
        )));
      }
      return Ok(Self::Portable(tile));
    }
    if !fast {
      return match forced {
        Some(forced) => Err(Error::Gpu(format!("WAVO_KERNELS: {forced:?} can't run on {name}"))),
        None if facts.device_type == wgpu::DeviceType::Cpu => Ok(Self::Portable(PortableTile::Cpu)),
        None => Ok(Self::Portable(PortableTile::Rows64)),
      };
    }
    let choice = choose_kernels(facts);
    let metal8 = || {
      if facts.features.contains(wgpu::Features::PASSTHROUGH_SHADERS) {
        Metal8Gemm::Simd
      } else {
        Metal8Gemm::Coop
      }
    };
    match (forced, choice) {
      (None | Some(Forced::Tensor), KernelChoice::Tensor) => Ok(Self::Matrix8(Metal8Gemm::Tensor)),
      (Some(Forced::Matrix8), KernelChoice::Tensor | KernelChoice::Matrix8(_))
      | (None, KernelChoice::Matrix8(_)) => Ok(Self::Matrix8(metal8())),
      (None, KernelChoice::Matrix16(m16)) => Ok(Self::Matrix16(m16)),
      (None, KernelChoice::Portable(PortableReason::Cpu)) => Ok(Self::Portable(PortableTile::Cpu)),
      (None, KernelChoice::Portable(_)) => Ok(Self::NonCoop {
        f16_gemm: facts.features.contains(wgpu::Features::SHADER_F16),
        subgroup_attention: facts.supports_subgroup_attention(),
      }),
      (Some(Forced::NonCoop | Forced::Compact), _)
        if facts.device_type != wgpu::DeviceType::Cpu =>
      {
        Ok(Self::NonCoop {
          f16_gemm: facts.features.contains(wgpu::Features::SHADER_F16),
          subgroup_attention: facts.supports_subgroup_attention(),
        })
      }
      (Some(forced), _) => Err(Error::Gpu(format!("WAVO_KERNELS: {forced:?} can't run on {name}"))),
    }
  }

  pub(super) const fn fast_tier(self) -> Option<FastTier> {
    match self {
      Self::Matrix8(_) => Some(FastTier::Matrix8),
      Self::Matrix16(m16) => Some(FastTier::Matrix16(m16)),
      Self::Portable(_) | Self::NonCoop { .. } => None,
    }
  }

  pub(super) const fn portable_gemm_mode(self) -> PortableGemmMode {
    match self {
      Self::Portable(tile) => PortableGemmMode::F32(tile),
      Self::NonCoop { f16_gemm: true, .. } => PortableGemmMode::F16,
      Self::NonCoop { f16_gemm: false, .. } | Self::Matrix8(_) => {
        PortableGemmMode::F32(PortableTile::Rows64)
      }
      Self::Matrix16(_) => PortableGemmMode::F32(PortableTile::Rows32),
    }
  }

  pub(super) fn required_features(self) -> wgpu::Features {
    let mut features = wgpu::Features::IMMEDIATES;
    match self {
      Self::Portable(_) => {}
      Self::NonCoop { f16_gemm, subgroup_attention } => {
        if f16_gemm {
          features |= wgpu::Features::SHADER_F16;
        }
        if subgroup_attention {
          features |= wgpu::Features::SUBGROUP;
        }
      }
      Self::Matrix8(Metal8Gemm::Coop) | Self::Matrix16(_) => {
        features |= COOP;
      }
      Self::Matrix8(Metal8Gemm::Simd | Metal8Gemm::Tensor) => {
        features |= COOP | wgpu::Features::PASSTHROUGH_SHADERS;
      }
    }
    features
  }
}

/// Why an adapter stays on the portable kernels instead of a cooperative-matrix tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PortableReason {
  Cpu,
  MissingFeatures(wgpu::Features),
  SubgroupWidth,
  Matrix8NeedsWave32,
  RadvNeedsWave64,
  NvidiaNeedsWave32,
  UnsupportedMatrix16Driver(Vendor),
  NoMatrixShapes,
}

impl PortableReason {
  pub(super) fn describe(self) -> String {
    use wgpu::Features;
    match self {
      Self::Cpu => "portable, CPU tiles".into(),
      Self::MissingFeatures(missing) => {
        let names = [
          (Features::SUBGROUP, "subgroups"),
          (Features::SUBGROUP_BARRIER, "subgroup barriers"),
          (Features::SHADER_F16, "shader-f16"),
          (Features::EXPERIMENTAL_COOPERATIVE_MATRIX, "cooperative matrices"),
        ];
        let list: Vec<_> =
          names.into_iter().filter(|(flag, _)| missing.contains(*flag)).map(|(_, s)| s).collect();
        format!("portable: no {}", list.join(", "))
      }
      Self::SubgroupWidth => "portable: the fast kernels need 32- or 64-lane subgroups".into(),
      Self::Matrix8NeedsWave32 => "portable: the 8x8 fast kernels need 32-lane subgroups".into(),
      Self::RadvNeedsWave64 => "portable: RADV 16x16 matrices need 64-lane subgroups".into(),
      Self::NvidiaNeedsWave32 => "portable: NVIDIA 16x16 matrices need 32-lane subgroups".into(),
      Self::UnsupportedMatrix16Driver(vendor) => {
        format!(
          "portable: 16x16 matrices run on NVIDIA and RADV only so far, vendor 0x{:04x}",
          vendor.id()
        )
      }
      Self::NoMatrixShapes => "portable: no 8x8 or 16x16 matrices into f32".into(),
    }
  }
}

/// Pure outcome of kernel tier selection for an adapter, before probes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum KernelChoice {
  Tensor,
  Matrix8(TensorSkip),
  Matrix16(Matrix16),
  Portable(PortableReason),
}

/// Why an 8×8 adapter does not also run the Metal 4 tensor GEMM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TensorSkip {
  NoPassthroughShaders,
  ChipTooOld,
}

impl KernelChoice {
  pub(super) const fn kernels(self) -> Kernels {
    match self {
      Self::Tensor => Kernels::Tensor,
      Self::Matrix8(_) => Kernels::Matrix8,
      Self::Matrix16(_) => Kernels::Matrix16,
      Self::Portable(_) => Kernels::Portable,
    }
  }

  pub(super) fn describe(self) -> String {
    match self {
      Self::Tensor => "8x8 matrices, Metal 4 tensor GEMM".into(),
      Self::Matrix8(TensorSkip::NoPassthroughShaders) => {
        "8x8 matrices: no passthrough shaders for the tensor GEMM".into()
      }
      Self::Matrix8(TensorSkip::ChipTooOld) => {
        "8x8 matrices: the tensor GEMM is for Apple M5 / A19 and newer".into()
      }
      Self::Matrix16(_) => "16x16 matrices".into(),
      Self::Portable(reason) => reason.describe(),
    }
  }
}

/// Chooses the kernel tier for `f`, recording why a faster tier is not selected.
///
/// `Matrix8` uses 8×8 matrices of F32 and of F16 into F32 on 32-lane subgroups (Apple GPUs; all
/// fast kernels), upgraded to `Tensor` on Apple M5 / A19 and newer with passthrough shaders.
/// `Matrix16` uses 16×16 F16 into F32 on RADV Wave64 or NVIDIA Wave32 (the GEMM and flash
/// attention). AMD's Windows driver (25.10, Radeon 610M) reports the same 16×16 shape but crashes
/// the process while compiling any shader that uses it, which no probe can catch; other drivers
/// stay gated.
pub(super) fn choose_kernels(f: &AdapterFacts) -> KernelChoice {
  use wgpu::CooperativeScalarType::{F16, F32};
  use wgpu::Features;
  if f.device_type == wgpu::DeviceType::Cpu {
    return KernelChoice::Portable(PortableReason::Cpu);
  }
  let missing = COOP.difference(f.features);
  if !missing.is_empty() {
    return KernelChoice::Portable(PortableReason::MissingFeatures(missing));
  }
  let [min, max] = f.subgroups;
  let has_wave32 = (min..=max).contains(&32);
  let has_wave64 = (min..=max).contains(&64);
  if !has_wave32 && !has_wave64 {
    return KernelChoice::Portable(PortableReason::SubgroupWidth);
  }
  let has = |n, ab| {
    let shape = (n, n, n, ab, F32);
    f.matrices.iter().any(|p| (p.m_size, p.n_size, p.k_size, p.ab_type, p.cr_type) == shape)
  };
  if has(8, F32) && has(8, F16) {
    if !has_wave32 {
      return KernelChoice::Portable(PortableReason::Matrix8NeedsWave32);
    }
    return match (f.features.contains(Features::PASSTHROUGH_SHADERS), f.silicon) {
      (true, Silicon::AppleM5OrNewer) => KernelChoice::Tensor,
      (false, _) => KernelChoice::Matrix8(TensorSkip::NoPassthroughShaders),
      (true, Silicon::AmdPhoenix | Silicon::Generic) => {
        KernelChoice::Matrix8(TensorSkip::ChipTooOld)
      }
    };
  }
  if has(16, F16) {
    return match (f.backend, f.driver) {
      (wgpu::Backend::Vulkan, Driver::Radv) if has_wave64 => {
        let tiling = match f.silicon {
          Silicon::AmdPhoenix => RowTiling::Paired,
          Silicon::AppleM5OrNewer | Silicon::Generic => RowTiling::Single,
        };
        KernelChoice::Matrix16(Matrix16::Wave64(tiling))
      }
      (wgpu::Backend::Vulkan, Driver::Radv) => {
        KernelChoice::Portable(PortableReason::RadvNeedsWave64)
      }
      (wgpu::Backend::Vulkan, Driver::Nvidia) if has_wave32 => {
        KernelChoice::Matrix16(Matrix16::Wave32)
      }
      (wgpu::Backend::Vulkan, Driver::Nvidia) => {
        KernelChoice::Portable(PortableReason::NvidiaNeedsWave32)
      }
      _ => KernelChoice::Portable(PortableReason::UnsupportedMatrix16Driver(f.vendor)),
    };
  }
  KernelChoice::Portable(PortableReason::NoMatrixShapes)
}

/// The kernel tier `wavo debug` prints for `adapter`, and why it is not a faster tier.
pub fn debug_kernels(adapter: &wgpu::Adapter) -> String {
  choose_kernels(&AdapterFacts::from(adapter)).describe()
}

/// Evaluates every declarative [`super::kernel::Op`] candidate against `facts` without creating a
/// device or compiling any shaders.
pub(super) fn evaluate_all_ops(
  facts: &super::kernel::Facts,
  out: &mut Vec<super::kernel::TierEntry>,
) {
  super::kernels::FLASH_PORTABLE.evaluate("flash", facts, out);
  super::kernels::RELATIVE_PORTABLE.evaluate("relative", facts, out);
  super::kernels::FLASH_SG.evaluate("flash_sg", facts, out);
  super::kernels::RELATIVE_F16.evaluate("relative_f16", facts, out);
  super::kernels::FLASH_COOP8.evaluate("flash_coop8", facts, out);
  super::kernels::FLASH_F16.evaluate("flash_f16", facts, out);
  super::kernels::ATTENTION_FAST.evaluate("attention_fast", facts, out);
  super::kernels::FLASH_CAUSAL.evaluate("flash_causal", facts, out);
}

/// Evaluates every declarative [`super::kernel::Op`] candidate against `adapter`'s capabilities
/// and limits without creating a device or compiling any shaders.
pub fn debug_tiers(adapter: &wgpu::Adapter) -> Vec<String> {
  let info = adapter.get_info();
  let limits = adapter.limits();
  let facts = super::kernel::Facts {
    backend: info.backend,
    caps: super::kernel::Caps::from_features(adapter.features()),
    min_subgroup: info.subgroup_min_size,
    max_subgroup: info.subgroup_max_size,
    max_lds: limits.max_compute_workgroup_storage_size,
    probed_wave: None,
  };
  let mut out = Vec::new();
  evaluate_all_ops(&facts, &mut out);
  out.into_iter().map(|e| e.to_string()).collect()
}

/// Whether an adapter name's first `M<n>` or `A<n>` word ("Apple M5 Pro") is M5 / A19 or newer.
pub(super) fn tensor_chip(name: &str) -> bool {
  let chip = name.split_whitespace().find_map(|w| {
    let (family, n) = w.split_at_checked(1)?;
    Some((family, n.parse::<u32>().ok()?)).filter(|(f, _)| *f == "M" || *f == "A")
  });
  matches!(chip, Some(("M", 5..) | ("A", 19..)))
}

/// The tier `WAVO_KERNELS` forces, a test switch for running the fixtures on each tier a machine
/// can execute. Getting less than the tier is an error: a green run would test the wrong one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Forced {
  /// Only the portable kernels, with this GEMM tile (`PortableGemm::F32`).
  Portable(PortableTile),
  /// Non-cooperative GPU path (disables cooperative matrices even if supported).
  NonCoop,
  /// Compact 16 KiB workgroup-storage limit on the non-cooperative GPU path.
  Compact,
  /// The 8×8 kernels without the tensor GEMM.
  Matrix8,
  /// The 8×8 kernels with the tensor GEMM.
  Tensor,
}

impl Forced {
  /// The tier `value` names; `None` when unset or empty.
  pub(super) fn parse(value: Option<&str>) -> Result<Option<Self>> {
    Ok(Some(match value.unwrap_or_default() {
      "" => return Ok(None),
      "portable" => Self::Portable(PortableTile::Rows64),
      "portable-32" => Self::Portable(PortableTile::Rows32),
      "portable-cpu" => Self::Portable(PortableTile::Cpu),
      "non-coop" => Self::NonCoop,
      "compact" => Self::Compact,
      "matrix8" => Self::Matrix8,
      "tensor" => Self::Tensor,
      value => {
        let want = "portable, portable-32, portable-cpu, non-coop, compact, matrix8 or tensor";
        return Err(Error::Gpu(format!("WAVO_KERNELS: unknown value {value:?}, want {want}")));
      }
    }))
  }

  /// Whether the probes left all of the tier in `fast`.
  pub(super) fn kept(self, fast: &Fast) -> bool {
    match self {
      Self::Portable(_) => true,
      Self::NonCoop | Self::Compact => fast.tier.is_none(),
      Self::Matrix8 | Self::Tensor => {
        fast.tier.is_some()
          && fast.layer_norm.is_some()
          && fast.conv_glu.is_some()
          && fast.attention.is_some()
          && fast.relative.is_some()
          && fast.has_tensor() == (self == Self::Tensor)
          && (self == Self::Tensor || fast.gemm.is_some())
      }
    }
  }
}

/// Usable GPU memory estimate from the OS, preserving whether every matching adapter reported it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Vram {
  /// Exact reading (unique card, or the smallest total when every matching card is readable).
  Known(u64),
  /// At least one matching card had unreadable VRAM; the value is the smallest readable total, so
  /// consumers must not budget above their unknown-VRAM fallback.
  #[cfg_attr(not(any(target_os = "linux", test)), allow(dead_code))]
  AtMost(u64),
  #[default]
  Unknown,
}

/// Reads the GPU's usable memory for `info`: dedicated VRAM from Linux DRM sysfs when PCI vendor
/// and device IDs match (taking the smallest reported total when multiple cards share those IDs,
/// and marking it [`Vram::AtMost`] if any matching card is unreadable), or a conservative share of
/// physical memory on a unified-memory Mac or a Windows integrated GPU. Returns [`Vram::Unknown`]
/// for a discrete Mac or Windows GPU, and on other platforms or drivers.
pub(super) fn detect_vram_bytes(info: &wgpu::AdapterInfo) -> Vram {
  #[cfg(target_os = "linux")]
  {
    if info.device_type != wgpu::DeviceType::DiscreteGpu || info.vendor == 0 || info.device == 0 {
      return Vram::Unknown;
    }
    min_vram_from_drm_dir(std::path::Path::new("/sys/class/drm"), info.vendor, info.device)
  }
  #[cfg(target_os = "macos")]
  {
    // Apple Silicon and Intel iGPUs share the machine's memory with the CPU, so the GPU's
    // working set is a share of it. A discrete Mac's VRAM is only known to Metal, which this
    // crate does not bind, so it keeps the conservative budget.
    if info.device_type != wgpu::DeviceType::IntegratedGpu {
      return Vram::Unknown;
    }
    physical_memory().map_or(Vram::Unknown, |bytes| Vram::Known(unified_working_set(bytes)))
  }
  #[cfg(windows)]
  {
    // An iGPU's memory is system memory too, and DXGI shares at most half of it with the GPU
    // by default. A discrete card's VRAM is only known to DXGI, which this crate does not bind,
    // so it keeps the conservative budget.
    if info.device_type != wgpu::DeviceType::IntegratedGpu {
      return Vram::Unknown;
    }
    physical_memory().map_or(Vram::Unknown, |bytes| Vram::Known(shared_working_set(bytes)))
  }
  #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
  {
    let _ = info;
    Vram::Unknown
  }
}

/// Reads dedicated VRAM for `(vendor, device)` from a DRM sysfs directory. Because
/// `wgpu::AdapterInfo` carries no PCI bus address, multiple matching cards take the smallest
/// readable total: [`Vram::Known`] when every match is readable, [`Vram::AtMost`] when at least
/// one match is unreadable, and [`Vram::Unknown`] when no readable match exists.
#[cfg(any(target_os = "linux", test))]
fn min_vram_from_drm_dir(dir: &std::path::Path, vendor: u32, device: u32) -> Vram {
  let Ok(entries) = std::fs::read_dir(dir) else {
    return Vram::Unknown;
  };
  let mut min_readable: Option<u64> = None;
  let mut any_unreadable = false;
  for entry in entries.flatten() {
    let name = entry.file_name();
    let name = name.to_string_lossy();
    if !name.starts_with("card") || name.contains('-') {
      continue;
    }
    let dev = entry.path().join("device");
    let parse_hex = |file: &str| -> Option<u32> {
      let s = std::fs::read_to_string(dev.join(file)).ok()?;
      u32::from_str_radix(s.trim().strip_prefix("0x")?, 16).ok()
    };
    if parse_hex("vendor") != Some(vendor) || parse_hex("device") != Some(device) {
      continue;
    }
    let parsed = std::fs::read_to_string(dev.join("mem_info_vram_total"))
      .ok()
      .and_then(|total| total.trim().parse::<u64>().ok())
      .filter(|&b| b > 0);
    match parsed {
      Some(bytes) => {
        min_readable = Some(min_readable.map_or(bytes, |prev| prev.min(bytes)));
      }
      None => any_unreadable = true,
    }
  }
  match (min_readable, any_unreadable) {
    (Some(bytes), false) => Vram::Known(bytes),
    (Some(bytes), true) => Vram::AtMost(bytes),
    (None, _) => Vram::Unknown,
  }
}

/// `num/den` of `total`, rounded down. `den` must be positive and `num` must not exceed `den`, so
/// the result fits `u64`.
#[cfg(any(target_os = "macos", windows, test))]
fn share(total: u64, num: u64, den: u64) -> u64 {
  debug_assert!(den > 0 && num <= den);
  ((total as u128 * num as u128) / den as u128) as u64
}

/// The GPU's working set on a unified-memory Mac: three quarters of physical memory, leaving the
/// rest to the OS and CPU that share it (so macOS does not swap).
#[cfg(any(target_os = "macos", test))]
fn unified_working_set(physical: u64) -> u64 {
  share(physical, 3, 4)
}

/// The GPU's working set on a Windows integrated GPU: half of physical memory, DXGI's default
/// shared-memory ceiling unless the driver asks for more.
#[cfg(any(windows, test))]
fn shared_working_set(physical: u64) -> u64 {
  share(physical, 1, 2)
}

/// The machine's physical memory in bytes.
#[cfg(target_os = "macos")]
fn physical_memory() -> Option<u64> {
  use objc2_foundation::NSProcessInfo;

  let bytes = NSProcessInfo::processInfo().physicalMemory();
  (bytes > 0).then_some(bytes)
}

/// The machine's physical memory in bytes.
#[cfg(windows)]
fn physical_memory() -> Option<u64> {
  /// Win32's `MEMORYSTATUSEX`.
  #[repr(C)]
  #[derive(Default)]
  struct MemoryStatusEx {
    length: u32,
    memory_load: u32,
    total_physical: u64,
    available_physical: u64,
    total_page_file: u64,
    available_page_file: u64,
    total_virtual: u64,
    available_virtual: u64,
    available_extended_virtual: u64,
  }

  const _: () = assert!(std::mem::size_of::<MemoryStatusEx>() == 64);

  #[link(name = "kernel32")]
  unsafe extern "system" {
    fn GlobalMemoryStatusEx(status: *mut MemoryStatusEx) -> i32;
  }

  let mut status =
    MemoryStatusEx { length: std::mem::size_of::<MemoryStatusEx>() as u32, ..Default::default() };
  // SAFETY: `status` is a valid `MEMORYSTATUSEX` whose `length` is its size, as the API expects.
  let ok = unsafe { GlobalMemoryStatusEx(&mut status) } != 0;
  (ok && status.total_physical > 0).then_some(status.total_physical)
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn share_rounds_down_and_keeps_large_values() {
    assert_eq!(share(16 << 30, 3, 4), 12 << 30);
    assert_eq!(share(8 << 30, 1, 2), 4 << 30);
    assert_eq!(share(7, 3, 4), 5);
    assert_eq!(share(0, 3, 4), 0);
    assert_eq!(share(u64::MAX, 3, 4), u64::MAX - u64::MAX.div_ceil(4));
  }

  #[test]
  fn unified_working_set_leaves_a_quarter_for_the_system() {
    assert_eq!(unified_working_set(16 << 30), 12 << 30);
    assert_eq!(unified_working_set(8 << 30), 6 << 30);
  }

  #[test]
  fn shared_working_set_is_half() {
    assert_eq!(shared_working_set(16 << 30), 8 << 30);
    assert_eq!(shared_working_set(8 << 30), 4 << 30);
  }

  #[test]
  fn drm_lookup_takes_min_and_marks_unreadable_matches() {
    let root = std::env::temp_dir().join(format!("wavo-drm-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let write_card = |name: &str, vendor: &str, device: &str, vram: Option<&str>| {
      let dev = root.join(name).join("device");
      std::fs::create_dir_all(&dev).unwrap();
      std::fs::write(dev.join("vendor"), vendor).unwrap();
      std::fs::write(dev.join("device"), device).unwrap();
      if let Some(v) = vram {
        std::fs::write(dev.join("mem_info_vram_total"), v).unwrap();
      }
    };
    assert_eq!(min_vram_from_drm_dir(&root, 0x1002, 0x731f), Vram::Unknown);

    write_card("card0", "0x1002\n", "0x731f\n", Some("17179869184\n"));
    assert_eq!(min_vram_from_drm_dir(&root, 0x1002, 0x731f), Vram::Known(16 << 30));

    // A smaller matching card clamps to its total instead of falling back to a larger default.
    write_card("card1", "0x1002\n", "0x731f\n", Some("4294967296\n"));
    assert_eq!(min_vram_from_drm_dir(&root, 0x1002, 0x731f), Vram::Known(4 << 30));

    // An unreadable matching card keeps the smallest readable bound as `AtMost`.
    write_card("card2", "0x1002\n", "0x731f\n", None);
    let _ = std::fs::remove_file(root.join("card2/device/mem_info_vram_total"));
    assert_eq!(min_vram_from_drm_dir(&root, 0x1002, 0x731f), Vram::AtMost(4 << 30));

    // Only a 16 GiB card plus an unreadable card still stays `AtMost(16 GiB)` (capped to fallback).
    let _ = std::fs::remove_dir_all(root.join("card1"));
    assert_eq!(min_vram_from_drm_dir(&root, 0x1002, 0x731f), Vram::AtMost(16 << 30));

    let _ = std::fs::remove_dir_all(&root);
  }
}
