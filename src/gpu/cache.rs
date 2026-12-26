// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Opt-in, best-effort persistence for Vulkan [`wgpu::PipelineCache`] blobs.
//!
//! `wgpu 30.0.2` supports `Features::PIPELINE_CACHE` only on Vulkan; on other backends (or when
//! the adapter lacks the feature or `WAVO_PIPELINE_CACHE` is unset/`0`) everything degrades to
//! `None` without panicking or writing to disk.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

/// Bump whenever `wavo`'s pipeline cache filename schema or validation policy changes.
pub(super) const SCHEMA_VERSION: u32 = 1;

/// Upper bound on cached blob size loaded from disk (256 MiB) to ignore corrupt huge files.
const MAX_CACHE_BYTES: u64 = 256 << 20;

/// Deterministic 64-bit FNV-1a hash used for cache keys (zero extra dependencies).
pub(super) const fn fnv1a_64(bytes: &[u8]) -> u64 {
  let mut h = 0xcbf2_9ce4_8422_2325u64;
  let mut i = 0;
  while i < bytes.len() {
    h ^= bytes[i] as u64;
    h = h.wrapping_mul(0x0100_0000_01b3);
    i += 1;
  }
  h
}

/// Mixes `source_hash`, `wavo` version, [`SCHEMA_VERSION`], and adapter backend/vendor/device/
/// driver strings into a filesystem-safe cache filename stem.
///
/// Returns `None` on non-Vulkan backends because `wgpu 30.0.2` only persists Vulkan caches.
pub(super) fn cache_key(info: &wgpu::AdapterInfo, source_hash: u64) -> Option<String> {
  if info.backend != wgpu::Backend::Vulkan {
    return None;
  }
  let mut h = 0xcbf2_9ce4_8422_2325u64;
  let mut feed = |bytes: &[u8]| {
    for &b in bytes {
      h ^= u64::from(b);
      h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h ^= 0xff;
    h = h.wrapping_mul(0x0100_0000_01b3);
  };
  feed(env!("CARGO_PKG_VERSION").as_bytes());
  feed(&SCHEMA_VERSION.to_le_bytes());
  feed(info.driver.trim().as_bytes());
  feed(info.driver_info.trim().as_bytes());
  feed(&source_hash.to_le_bytes());
  Some(format!("vulkan-{:04x}-{:04x}-v{SCHEMA_VERSION}-{h:016x}.bin", info.vendor, info.device))
}

/// Resolves the pipeline cache directory from `WAVO_PIPELINE_CACHE`.
///
/// - Unset, empty, `"0"`, or `"false"`: disabled (`None`).
/// - `"1"` or `"true"`: `<platform cache>/wavo/pipelines`.
/// - Any other value: treated as an explicit directory path.
pub(super) fn resolve_cache_dir(env_val: Option<&OsStr>) -> Option<PathBuf> {
  let val = env_val?;
  if val.is_empty() {
    return None;
  }
  if let Some(s) = val.to_str() {
    match s.trim() {
      "" | "0" | "false" => return None,
      "1" | "true" => return platform_cache_dir(),
      path => return Some(PathBuf::from(path)),
    }
  }
  Some(PathBuf::from(val))
}

fn platform_cache_dir() -> Option<PathBuf> {
  #[cfg(target_os = "macos")]
  {
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Library/Caches/wavo/pipelines"))
  }
  #[cfg(windows)]
  {
    std::env::var_os("LOCALAPPDATA")
      .or_else(|| std::env::var_os("APPDATA"))
      .map(|d| PathBuf::from(d).join("wavo").join("pipelines"))
  }
  #[cfg(not(any(target_os = "macos", windows)))]
  {
    std::env::var_os("XDG_CACHE_HOME")
      .filter(|v| !v.is_empty())
      .map(PathBuf::from)
      .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
      .map(|d| d.join("wavo/pipelines"))
  }
}

/// Reads cached pipeline bytes if the file exists, is non-empty, and fits [`MAX_CACHE_BYTES`].
pub(super) fn load_bytes(path: &Path) -> Option<Vec<u8>> {
  let meta = std::fs::metadata(path).ok()?;
  if !meta.is_file() || meta.len() == 0 || meta.len() > MAX_CACHE_BYTES {
    return None;
  }
  let bytes = std::fs::read(path).ok()?;
  (!bytes.is_empty()).then_some(bytes)
}

/// Writes `data` to `path` via a sibling temporary file and atomic rename.
pub(super) fn save_bytes_atomic(path: &Path, data: &[u8]) -> std::io::Result<()> {
  let parent = path.parent().ok_or_else(|| {
    std::io::Error::new(std::io::ErrorKind::InvalidInput, "pipeline cache path has no parent")
  })?;
  std::fs::create_dir_all(parent)?;
  let tmp = path.with_extension(format!("tmp-{}", std::process::id()));
  if let Err(e) = std::fs::write(&tmp, data) {
    let _ = std::fs::remove_file(&tmp);
    return Err(e);
  }
  if let Err(e) = std::fs::rename(&tmp, path) {
    let _ = std::fs::remove_file(&tmp);
    return Err(e);
  }
  Ok(())
}

/// Active driver-level pipeline cache and optional backing file path.
pub(super) struct PipelineCacheHandle {
  cache: wgpu::PipelineCache,
  path: Option<PathBuf>,
}

impl PipelineCacheHandle {
  /// Opens a [`wgpu::PipelineCache`] when `device` has `Features::PIPELINE_CACHE` enabled.
  ///
  /// When `dir` and [`cache_key`] both yield a path, existing bytes are loaded as a hint with
  /// `fallback: true`, so corrupt or stale files degrade cleanly to an empty cache.
  pub(super) fn open(
    device: &wgpu::Device,
    info: &wgpu::AdapterInfo,
    source_hash: u64,
    dir: Option<&Path>,
  ) -> Option<Self> {
    if !device.features().contains(wgpu::Features::PIPELINE_CACHE) {
      return None;
    }
    let path = dir.zip(cache_key(info, source_hash)).map(|(d, k)| d.join(k));
    let data = path.as_deref().and_then(load_bytes);
    // SAFETY: `fallback: true` allows wgpu-core to discard corrupt, stale, or mismatched blobs
    // and initialize an empty cache instead of failing.
    let cache = unsafe {
      device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
        label: Some("wavo"),
        data: data.as_deref(),
        fallback: true,
      })
    };
    Some(Self { cache, path })
  }

  pub(super) fn get(&self) -> &wgpu::PipelineCache {
    &self.cache
  }

  /// Persists the driver's cache blob atomically when backed by a file path and non-empty.
  pub(super) fn save(&self) -> std::io::Result<bool> {
    let Some(path) = self.path.as_deref() else {
      return Ok(false);
    };
    let Some(data) = self.cache.get_data().filter(|d| !d.is_empty()) else {
      return Ok(false);
    };
    save_bytes_atomic(path, &data)?;
    Ok(true)
  }
}

impl Drop for PipelineCacheHandle {
  fn drop(&mut self) {
    let _ = self.save();
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn vulkan_info(vendor: u32, device: u32, driver: &str, driver_info: &str) -> wgpu::AdapterInfo {
    wgpu::AdapterInfo {
      vendor,
      device,
      driver: driver.into(),
      driver_info: driver_info.into(),
      ..wgpu::AdapterInfo::new(wgpu::DeviceType::IntegratedGpu, wgpu::Backend::Vulkan)
    }
  }

  #[test]
  fn cache_key_varies_by_adapter_driver_and_source_hash() {
    let base = vulkan_info(0x1002, 0x15bf, "radv", "Mesa 25.0");
    let k1 = cache_key(&base, 0x1234).expect("vulkan key");
    assert_eq!(k1, cache_key(&base, 0x1234).unwrap());
    assert!(k1.starts_with("vulkan-1002-15bf-v1-"));
    assert!(k1.ends_with(".bin"));
    assert_ne!(k1, cache_key(&base, 0x5678).unwrap());
    assert_ne!(k1, cache_key(&vulkan_info(0x1002, 0x15bf, "radv", "Mesa 25.1"), 0x1234).unwrap());
    assert_ne!(k1, cache_key(&vulkan_info(0x10de, 0x28e0, "NVIDIA", "560"), 0x1234).unwrap());

    let metal = wgpu::AdapterInfo::new(wgpu::DeviceType::IntegratedGpu, wgpu::Backend::Metal);
    assert!(cache_key(&metal, 0x1234).is_none());
  }

  #[test]
  fn resolve_cache_dir_is_opt_in() {
    assert!(resolve_cache_dir(None).is_none());
    assert!(resolve_cache_dir(Some(OsStr::new(""))).is_none());
    assert!(resolve_cache_dir(Some(OsStr::new("0"))).is_none());
    assert!(resolve_cache_dir(Some(OsStr::new("false"))).is_none());
    assert_eq!(
      resolve_cache_dir(Some(OsStr::new("/tmp/custom-wavo-cache"))),
      Some(PathBuf::from("/tmp/custom-wavo-cache"))
    );
    assert!(
      resolve_cache_dir(Some(OsStr::new("1")))
        .is_none_or(|p| p.ends_with("wavo/pipelines") || p.ends_with("wavo\\pipelines"))
    );
  }

  #[test]
  fn load_and_save_atomic_roundtrip_and_corrupt_fallback() {
    let dir = std::env::temp_dir().join(format!("wavo-pipe-cache-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let path = dir.join("nested/cache.bin");

    assert!(load_bytes(&path).is_none());
    save_bytes_atomic(&path, b"").expect("write empty");
    assert!(load_bytes(&path).is_none(), "empty cache file is ignored");

    save_bytes_atomic(&path, b"blob-v1").expect("write v1");
    assert_eq!(load_bytes(&path).as_deref(), Some(b"blob-v1".as_slice()));

    save_bytes_atomic(&path, b"blob-v2").expect("overwrite v2");
    assert_eq!(load_bytes(&path).as_deref(), Some(b"blob-v2".as_slice()));
    assert!(!path.with_extension(format!("tmp-{}", std::process::id())).exists());

    let _ = std::fs::remove_dir_all(&dir);
  }

  #[test]
  fn open_returns_none_without_pipeline_cache_feature() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
      backends: wgpu::Backends::NOOP,
      backend_options: wgpu::BackendOptions {
        noop: wgpu::NoopBackendOptions {
          enable: true,
          features: Some(wgpu::Features::IMMEDIATES),
          ..Default::default()
        },
        ..Default::default()
      },
      ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter =
      pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        .expect("noop adapter");
    let (device, _queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
      required_features: wgpu::Features::IMMEDIATES,
      ..Default::default()
    }))
    .expect("noop device");
    let info = vulkan_info(0x1002, 0x15bf, "radv", "Mesa 25.0");
    assert!(PipelineCacheHandle::open(&device, &info, 1, None).is_none());
  }
}
