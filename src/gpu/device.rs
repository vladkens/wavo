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
  #[cfg(test)]
  pub(super) const fn fast_tier(self) -> Option<FastTier> {
    match self {
      Self::Tensor | Self::Matrix8(_) => Some(FastTier::Matrix8),
      Self::Matrix16(m16) => Some(FastTier::Matrix16(m16)),
      Self::Portable(_) => None,
    }
  }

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

/// Whether an adapter name's first `M<n>` or `A<n>` word ("Apple M5 Pro") is M5 / A19 or newer.
pub(super) fn tensor_chip(name: &str) -> bool {
  let chip = name.split_whitespace().find_map(|w| {
    let (family, n) = w.split_at_checked(1)?;
    Some((family, n.parse::<u32>().ok()?)).filter(|(f, _)| *f == "M" || *f == "A")
  });
  matches!(chip, Some(("M", 5..)) | Some(("A", 19..)))
}

/// The tier `WAVO_KERNELS` forces, a test switch for running the fixtures on each tier a machine
/// can execute. Getting less than the tier is an error: a green run would test the wrong one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Forced {
  /// Only the portable kernels, with this GEMM tile (`PortableGemm::F32`).
  Portable(PortableTile),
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
      "matrix8" => Self::Matrix8,
      "tensor" => Self::Tensor,
      value => {
        let want = "portable, portable-32, portable-cpu, matrix8 or tensor";
        return Err(Error::Gpu(format!("WAVO_KERNELS: unknown value {value:?}, want {want}")));
      }
    }))
  }

  /// Whether the probes left all of the tier in `fast`.
  pub(super) fn kept(self, fast: &Fast) -> bool {
    match self {
      Self::Portable(_) => true,
      Self::Matrix8 | Self::Tensor => {
        fast.gemm.is_some()
          && fast.layer_norm.is_some()
          && fast.conv_glu.is_some()
          && fast.attention.is_some()
          && fast.relative.is_some()
          && fast.has_tensor() == (self == Self::Tensor)
      }
    }
  }
}

/// Reads total dedicated VRAM for `info` from Linux DRM sysfs when a card's PCI vendor and
/// device IDs match (for example AMD GPUs exposing `mem_info_vram_total`). Returns `None` on
/// other platforms or drivers so callers fall back to a conservative budget.
pub(super) fn detect_vram_bytes(info: &wgpu::AdapterInfo) -> Option<u64> {
  #[cfg(target_os = "linux")]
  {
    if info.device_type != wgpu::DeviceType::DiscreteGpu || info.vendor == 0 || info.device == 0 {
      return None;
    }
    let entries = std::fs::read_dir("/sys/class/drm").ok()?;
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
      if parse_hex("vendor") == Some(info.vendor) && parse_hex("device") == Some(info.device) {
        let total = std::fs::read_to_string(dev.join("mem_info_vram_total")).ok()?;
        if let Ok(bytes) = total.trim().parse::<u64>()
          && bytes > 0
        {
          return Some(bytes);
        }
      }
    }
    None
  }
  #[cfg(not(target_os = "linux"))]
  {
    let _ = info;
    None
  }
}
