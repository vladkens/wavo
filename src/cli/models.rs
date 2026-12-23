// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! MODEL arguments: a name from `wavo::hub::MODELS` or a path to a `.gguf`.

use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock, PoisonError};

use wavo::hub::ModelInfo;

pub const DEFAULT: &str = "parakeet-ultra";
pub const DEFAULT_TRANSLATOR: &str = "index-translate-2b";

/// The model's line in the help: its languages, then what sets it apart.
pub fn about(m: &ModelInfo) -> String {
  if m.diarization() {
    return "who speaks when, up to 8 speakers".into();
  }

  if m.vad() {
    return "speech or not, for --vad".into();
  }

  if m.translation() {
    return "text translation (wavo translate, --translate-to)".into();
  }

  let lower = if m.punctuated { "" } else { ", lowercase without punctuation" };
  let ctc = if m.full_name.ends_with("-ctc") { ", CTC head" } else { "" };
  format!("{}{lower}{ctc}", m.languages)
}

/// What a custom model is, for `wavo pull`: its family and base model or variant, languages,
/// and what it does beyond text.
pub fn custom(m: &ModelInfo) -> String {
  let like = match m.base() {
    Some(base) => format!("like {}", base.name),
    None => format!("({})", m.variant()),
  };
  let lower = if m.punctuated { "" } else { ", lowercase without punctuation" };
  let has =
    [(m.word_times(), "word times"), (m.hotwords(), "hotwords"), (m.speakers(), "speakers")];
  let ane = [(m.neural_engine(), "Neural Engine")];
  let has: Vec<&str> = has.iter().chain(&ane).filter(|x| x.0).map(|x| x.1).collect();
  let has = if has.is_empty() { String::new() } else { format!("; {}", has.join(", ")) };
  format!("{} {like}: {}{lower}{has}", m.family, m.languages)
}

/// The model file's `general.architecture` (`whisper`, `gigaam`, …).
pub fn architecture(path: &Path) -> Option<String> {
  meta(path, "general.architecture")
}

/// Whether the model file is a speaker diarization model: `parakeet.arch` is `diarization`.
pub fn diarization(path: &Path) -> bool {
  meta(path, "parakeet.arch").as_deref() == Some("diarization")
}

/// Whether the model file is a voice activity detector: `stt.gigaam.head_kind` is `vad`.
pub fn detector(path: &Path) -> bool {
  meta(path, "stt.gigaam.head_kind").as_deref() == Some("vad")
}

/// Whether the model file emits speaker-attributed utterances directly (MOSS).
pub fn speakers(path: &Path) -> bool {
  architecture(path).as_deref() == Some("moss_transcribe_diarize")
}

/// Whether the model file is a text translation GGUF (`qwen35`, `hunyuan-dense`, `qwen3`,
/// `gemma3` or `gemma4`).
pub fn translation(path: &Path) -> bool {
  matches!(
    architecture(path).as_deref(),
    Some("qwen35" | "hunyuan-dense" | "qwen3" | "gemma3" | "gemma4")
  )
}

/// The metadata read so far: per file and key, its string value.
type Cached = Mutex<HashMap<(PathBuf, String), String>>;

/// The string `key` of a GGUF's metadata, read once per file and key: one `wavo run` asks about
/// the same model several times.
fn meta(path: &Path, key: &str) -> Option<String> {
  static CACHE: OnceLock<Cached> = OnceLock::new();
  let cache = CACHE.get_or_init(Default::default);
  let mut cache = cache.lock().unwrap_or_else(PoisonError::into_inner);
  let slot = (path.to_owned(), key.to_owned());
  if let Some(value) = cache.get(&slot) {
    return Some(value.clone());
  }
  let value = read_meta(path, key)?;
  cache.insert(slot, value.clone());
  Some(value)
}

/// The string `key` of a GGUF v3's metadata: the key-value pairs are read in order, skipping other
/// values, until the key turns up. A file from anywhere: keys and the value are read up to 64 KiB,
/// other values skipped without reading them into memory, arrays of arrays refused.
fn read_meta(path: &Path, key: &str) -> Option<String> {
  let mut f = std::io::BufReader::new(std::fs::File::open(path).ok()?);
  let mut magic = [0; 4];
  f.read_exact(&mut magic).ok()?;
  (magic == *b"GGUF").then_some(())?;
  let (version, _tensors, kvs) = (int::<4>(&mut f)?, int::<8>(&mut f)?, int::<8>(&mut f)?);
  (version == 3).then_some(())?;
  for _ in 0..kvs {
    let name = string(&mut f)?;
    let ty = int::<4>(&mut f)?;
    if name == key.as_bytes() && ty == 8 {
      return String::from_utf8(string(&mut f)?).ok();
    }
    skip(&mut f, ty, true)?;
  }
  None
}

/// Whether the model times its tokens: not Whisper or MOSS, which time segments, nor Moonshine,
/// Cohere Transcribe and Qwen3-ASR, which time pieces.
pub fn timed(path: &Path) -> bool {
  !matches!(
    architecture(path).as_deref(),
    Some(
      "whisper"
        | "moonshine"
        | "cohere_v2"
        | "qwen3_asr"
        | "moss_transcribe_diarize"
        | "canary_qwen"
    )
  )
}

/// A little-endian unsigned integer of `N` bytes.
fn int<const N: usize>(f: &mut impl Read) -> Option<u64> {
  let mut b = [0; 8];
  f.read_exact(&mut b[..N]).ok()?;
  Some(u64::from_le_bytes(b))
}

/// A string of up to 64 KiB.
fn string(f: &mut impl Read) -> Option<Vec<u8>> {
  let n = int::<8>(f)?.try_into().ok().filter(|&n: &usize| n <= 64 << 10)?;
  let mut s = vec![0; n];
  f.read_exact(&mut s).ok()?;
  Some(s)
}

/// Skips `n` bytes without reading them into memory.
fn skip_bytes(f: &mut impl Read, n: u64) -> Option<()> {
  (std::io::copy(&mut f.by_ref().take(n), &mut std::io::sink()).ok()? == n).then_some(())
}

/// Skips one GGUF value of type `ty`: scalars 0–7 and 10–12, a string 8, an array 9 (at the `top`
/// only), an array of scalars in one read rather than item by item.
fn skip(f: &mut impl Read, ty: u64, top: bool) -> Option<()> {
  let size = match ty {
    0 | 1 | 7 => 1,
    2 | 3 => 2,
    4..=6 => 4,
    10..=12 => 8,
    8 => {
      let n = int::<8>(f)?;
      return skip_bytes(f, n);
    }
    9 if top => {
      let (item, n) = (int::<4>(f)?, int::<8>(f)?);
      let size = match item {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        8 => return (0..n).try_for_each(|_| skip(f, 8, false)),
        _ => return None,
      };
      return skip_bytes(f, n.checked_mul(size)?);
    }
    _ => return None,
  };
  let mut b = [0; 8];
  f.read_exact(&mut b[..size]).ok()
}

/// A size as `0.27 GB`, or `2.91 MB` under 10 MB.
pub fn gb(bytes: u64) -> String {
  match bytes {
    ..10_000_000 => format!("{:.2} MB", bytes as f64 / 1e6),
    _ => format!("{:.2} GB", bytes as f64 / 1e9),
  }
}

#[cfg(test)]
mod tests {
  use wavo::hub;

  use super::*;

  #[test]
  fn architecture_from_the_header() {
    // A path per case: the header of a file is read once.
    let path = |name: &str| {
      std::env::temp_dir().join(format!("wavo-arch-{}-{name}.gguf", std::process::id()))
    };
    let mut gguf = b"GGUF\x03\0\0\0".to_vec();
    gguf.extend(0u64.to_le_bytes()); // tensors
    gguf.extend(2u64.to_le_bytes()); // keys
    // A description that mentions the key comes first and must not match.
    gguf.extend(19u64.to_le_bytes());
    gguf.extend(b"general.description");
    gguf.extend(8u32.to_le_bytes());
    gguf.extend(27u64.to_le_bytes());
    gguf.extend(b"has a general.architecture!");
    gguf.extend(20u64.to_le_bytes());
    gguf.extend(b"general.architecture");
    gguf.extend(8u32.to_le_bytes());
    gguf.extend(7u64.to_le_bytes());
    gguf.extend(b"whisper");
    let full = path("full");
    std::fs::write(&full, &gguf).unwrap();
    assert_eq!(architecture(&full).as_deref(), Some("whisper"));
    std::fs::remove_file(full).unwrap();
    let short = path("short");
    std::fs::write(&short, b"GGUF").unwrap();
    assert_eq!(architecture(&short), None);
    // A crafted length: neither an allocation of it nor a panic.
    let mut crafted = gguf[..24].to_vec();
    crafted.extend(u64::MAX.to_le_bytes());
    let crafted_path = path("crafted");
    std::fs::write(&crafted_path, &crafted).unwrap();
    assert_eq!(architecture(&crafted_path), None);
    let mut nested = gguf[..24].to_vec();
    nested.extend(1u64.to_le_bytes());
    nested.push(b'a');
    nested.extend(9u32.to_le_bytes());
    nested.extend(9u32.to_le_bytes());
    nested.extend(u64::MAX.to_le_bytes());
    let nested_path = path("nested");
    std::fs::write(&nested_path, &nested).unwrap();
    assert_eq!(architecture(&nested_path), None);
    std::fs::remove_file(short).unwrap();
    std::fs::remove_file(crafted_path).unwrap();
    std::fs::remove_file(nested_path).unwrap();
  }

  /// A GGUF holding only `general.architecture = arch`, at a path unique to it.
  fn architecture_file(arch: &str) -> std::path::PathBuf {
    let mut gguf = b"GGUF\x03\0\0\0".to_vec();
    gguf.extend(0u64.to_le_bytes()); // tensors
    gguf.extend(1u64.to_le_bytes()); // keys
    gguf.extend((b"general.architecture".len() as u64).to_le_bytes());
    gguf.extend(b"general.architecture");
    gguf.extend(8u32.to_le_bytes());
    gguf.extend((arch.len() as u64).to_le_bytes());
    gguf.extend(arch.as_bytes());
    let path = std::env::temp_dir().join(format!("wavo-arch-{}-{arch}.gguf", std::process::id()));
    std::fs::write(&path, &gguf).unwrap();
    path
  }

  #[test]
  fn translation_routes_gemma4_like_the_other_translators() {
    let archs = ["gemma4", "gemma3", "qwen3", "qwen35", "hunyuan-dense", "gigaam"];
    for arch in archs {
      let path = architecture_file(arch);
      assert_eq!(translation(&path), arch != "gigaam", "{arch}");
      std::fs::remove_file(path).unwrap();
    }
    assert!(!translation(Path::new("/nonexistent.gguf")));
  }

  #[test]
  fn names_and_help() {
    assert_eq!(hub::lookup(DEFAULT).unwrap().full_name, "parakeet-ultra");
    let about = |name| about(hub::lookup(name).unwrap());
    assert_eq!(about("gigaam-v3"), "Russian");
    assert_eq!(about("gigaam-v3-e2e-ctc"), "Russian, CTC head");
    assert_eq!(about("gigaam-v3-ctc"), "Russian, lowercase without punctuation, CTC head");
    assert_eq!(about("whisper-turbo"), "100 languages");
    assert_eq!(about("nemotron-diarization"), "who speaks when, up to 8 speakers");
    assert_eq!(about("gigaam-vad"), "speech or not, for --vad");
    assert_eq!(gb(255_076_352), "0.26 GB");
    assert_eq!(gb(2_914_848), "2.91 MB");
  }
}
