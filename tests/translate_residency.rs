// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Residency of a speech model and a translation model loaded together: the VRAM and
//! host memory both hold on an AMD GPU, and the latency of the cold and warm translations of the
//! pair.
//!
//! It is `#[ignore]`d: it needs `moss-transcribe` and `index-translate-2b` in the Hugging Face
//! cache (`make models MODELS="moss-transcribe index-translate-2b"`) and a Vulkan GPU. Run it with
//! `cargo test --release --test translate_residency -- --ignored --nocapture`.
#![cfg(feature = "hub")]

use std::time::Instant;

/// The residency bound of both models together, in bytes.
const VRAM_LIMIT: u64 = 8 * 1024 * 1024 * 1024;

/// Warm repetitions of the five cases after the cold first call.
const ROUNDS: usize = 4;

/// Five representative cases, `(source, text, target)`: Russian, Spanish and Japanese into
/// English, English into Russian and Spanish.
const CASES: &[(&str, &str, &str)] = &[
  ("ru", "В Москве сегодня сильный снегопад, поэтому рейсы задерживаются.", "en"),
  ("es", "El equipo abrirá una oficina nueva en Ciudad de México el próximo mes.", "en"),
  ("ja", "新しい駅ができたので、来月から通勤時間が短くなります。", "en"),
  ("en", "Please send the signed contract before the end of the week.", "ru"),
  ("en", "The meeting has moved to Thursday at ten in the morning.", "es"),
];

/// `bytes` in GiB.
fn gib(bytes: u64) -> f64 {
  bytes as f64 / (1024.0 * 1024.0 * 1024.0)
}

/// A reading for the log: GiB, or `n/a` when the system gave none.
fn show(bytes: Option<u64>) -> String {
  bytes.map_or_else(|| "n/a".to_string(), |b| format!("{:.2} GiB", gib(b)))
}

/// `after - before`, `None` when either reading is missing.
fn delta(before: Option<u64>, after: Option<u64>) -> Option<u64> {
  let (before, after) = (before?, after?);
  Some(after.saturating_sub(before))
}

/// The used VRAM of the selected AMD GPU in bytes, from
/// `/sys/class/drm/card*/device/mem_info_vram_used` of a card whose `vendor` is `0x1002`.
/// Selects the discrete AMD card (largest `mem_info_vram_total`, falling back to the first
/// `0x1002` card with `mem_info_vram_used`). Prints the selected card name and total VRAM once.
/// `None` on a machine without it, such as a Mac or an NVIDIA GPU.
fn amd_vram_used_bytes() -> Option<u64> {
  use std::sync::OnceLock;
  static SELECTED: OnceLock<Option<(String, Option<u64>)>> = OnceLock::new();
  let selected = SELECTED.get_or_init(|| {
    let cards = std::fs::read_dir("/sys/class/drm").ok()?;
    let mut candidates: Vec<(String, std::path::PathBuf, Option<u64>, Option<u64>)> = Vec::new();
    for card in cards.flatten() {
      let name = card.file_name().to_string_lossy().into_owned();
      // `card0`, not its connectors (`card0-DP-1`) or a render node (`renderD128`).
      if !name.starts_with("card") || name.contains('-') {
        continue;
      }
      let device = card.path().join("device");
      let vendor = std::fs::read_to_string(device.join("vendor")).unwrap_or_default();
      if vendor.trim() != "0x1002" {
        continue;
      }
      let read_u64 = |file: &str| {
        std::fs::read_to_string(device.join(file)).ok().and_then(|s| s.trim().parse::<u64>().ok())
      };
      let total = read_u64("mem_info_vram_total");
      let used = read_u64("mem_info_vram_used");
      candidates.push((name, device, total, used));
    }
    // Prefer largest total VRAM (discrete), then first card with a used reading.
    candidates.sort_by_key(|a| std::cmp::Reverse(a.2));
    let picked = candidates
      .iter()
      .find(|c| c.2.is_some())
      .or_else(|| candidates.iter().find(|c| c.3.is_some()))
      .or(candidates.first())?;
    let total = picked.2;
    let name = picked.0.clone();
    println!(
      "selected AMD GPU: {name} (total VRAM {})",
      total.map_or_else(
        || "n/a".to_string(),
        |b| format!("{:.2} GiB", b as f64 / (1024.0 * 1024.0 * 1024.0))
      )
    );
    Some((name, total))
  });

  let (name, _) = selected.as_ref()?;
  let device = std::path::Path::new("/sys/class/drm").join(name).join("device");
  std::fs::read_to_string(device.join("mem_info_vram_used"))
    .ok()
    .and_then(|used| used.trim().parse::<u64>().ok())
}

/// A `Vm*` field of `/proc/self/status` in bytes: the file lists them as `VmRSS:\t  123456 kB`.
/// `VmRSS` is the resident set now, `VmHWM` its peak since the process started.
fn status_vm_bytes(status: &str, key: &str) -> Option<u64> {
  status.lines().find_map(|line| {
    let (name, rest) = line.split_once(':')?;
    if name != key {
      return None;
    }
    rest.split_whitespace().next()?.parse::<u64>().ok().map(|kb| kb * 1024)
  })
}

/// One field of this process's `/proc/self/status`, in bytes; `None` off Linux.
fn self_status_bytes(key: &str) -> Option<u64> {
  status_vm_bytes(&std::fs::read_to_string("/proc/self/status").ok()?, key)
}

/// The `p`th percentile of `values` (`p` in 0..=100) by nearest rank.
fn percentile(values: &[f64], p: f64) -> f64 {
  assert!(!values.is_empty(), "no values");
  let mut sorted = values.to_vec();
  sorted.sort_by(f64::total_cmp);
  let rank = (p / 100.0 * sorted.len() as f64).ceil() as usize;
  sorted[rank.clamp(1, sorted.len()) - 1]
}

#[test]
fn parses_vm_fields_of_status() {
  let status = [
    "Name:\twavo",
    "VmPeak:\t 2097152 kB",
    "VmHWM:\t  524288 kB",
    "VmRSS:\t  262144 kB",
    "RssAnon:\t  131072 kB",
  ]
  .join("\n");
  assert_eq!(status_vm_bytes(&status, "VmRSS"), Some(256 * 1024 * 1024));
  assert_eq!(status_vm_bytes(&status, "VmHWM"), Some(512 * 1024 * 1024));
  assert_eq!(status_vm_bytes(&status, "VmPeak"), Some(2 * 1024 * 1024 * 1024));
  assert_eq!(status_vm_bytes(&status, "RssAnon"), Some(128 * 1024 * 1024));
  // A missing key, a key that only starts the same, and a value that is not a number.
  assert_eq!(status_vm_bytes(&status, "VmSwap"), None);
  assert_eq!(status_vm_bytes(&status, "VmR"), None);
  assert_eq!(status_vm_bytes("VmRSS: not a number kB", "VmRSS"), None);
  assert_eq!(status_vm_bytes("", "VmRSS"), None);
}

#[test]
#[ignore = "requires moss-transcribe and index-translate-2b in HF cache and a Vulkan GPU"]
fn moss_and_index_translate_residency() {
  let hub = wavo::hub::Hub::new();
  let speech_path = hub.find("moss-transcribe").unwrap_or_else(|| {
    panic!("moss-transcribe is not in {}: run `make models`", hub.root().display())
  });
  let translate_path = hub.find("index-translate-2b").unwrap_or_else(|| {
    panic!("index-translate-2b is not in {}: run `make models`", hub.root().display())
  });

  let vram0 = amd_vram_used_bytes();
  let rss0 = self_status_bytes("VmRSS");
  println!("baseline: VRAM {} | RSS {}", show(vram0), show(rss0));

  let start = Instant::now();
  let model = wavo::Model::load(speech_path).unwrap();
  let model_ms = start.elapsed().as_secs_f64() * 1000.0;
  let vram1 = amd_vram_used_bytes();
  println!(
    "moss-transcribe on {}: load {model_ms:.1} ms, VRAM delta {} | RSS {}",
    model.device().name,
    show(delta(vram0, vram1)),
    show(self_status_bytes("VmRSS")),
  );

  let start = Instant::now();
  let translator = wavo::Translator::load(translate_path).unwrap();
  let translate_ms = start.elapsed().as_secs_f64() * 1000.0;
  let vram2 = amd_vram_used_bytes();
  println!(
    "index-translate-2b on {}: load {translate_ms:.1} ms, combined VRAM delta {} | RSS {}",
    translator.device().name,
    show(delta(vram0, vram2)),
    show(self_status_bytes("VmRSS")),
  );

  // The cold first call, then every case again for warm latency. VRAM is sampled after each call,
  // as the sysfs number is the whole GPU's, and its peak over the run is the residency.
  let mut times = Vec::new();
  let mut vram_peak = vram2;
  for _ in 0..=ROUNDS {
    for &(source, text, target) in CASES {
      let options = wavo::TranslateOptions::new(target).source(source);
      let start = Instant::now();
      let out = translator.translate_with(text, &options).unwrap();
      let ms = start.elapsed().as_secs_f64() * 1000.0;
      assert!(!out.trim().is_empty(), "{source}->{target}: empty translation");
      if times.is_empty() {
        println!("cold first call ({source}->{target}): {ms:.1} ms -> {out}");
      }
      times.push(ms);
      vram_peak = vram_peak.max(amd_vram_used_bytes());
    }
  }

  let (first, warm) = times.split_first().expect("CASES is not empty");
  let p50 = percentile(warm, 50.0);
  let p95 = percentile(warm, 95.0);
  let rss_peak = self_status_bytes("VmHWM");
  println!(
    "translations: first {first:.1} ms | warm p50 {p50:.1} ms, p95 {p95:.1} ms over {} calls",
    warm.len()
  );
  println!(
    "peak: VRAM delta {} | RSS {} (delta {})",
    show(delta(vram0, vram_peak)),
    show(rss_peak),
    show(delta(rss0, rss_peak)),
  );

  match (vram0, vram_peak) {
    (Some(base), Some(peak)) => {
      let used = peak.saturating_sub(base);
      println!("combined peak VRAM: {:.2} GiB of the 8 GiB bound", gib(used));
      assert!(
        used < VRAM_LIMIT,
        "both models peak at {:.2} GiB of VRAM, past the 8 GiB bound",
        gib(used)
      );
    }
    _ => println!("combined peak VRAM: n/a (no AMD VRAM sysfs), 8 GiB bound unchecked"),
  }
}
