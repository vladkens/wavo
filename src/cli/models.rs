// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! MODEL arguments: a name from `wavo::hub::MODELS` or a path to a `.gguf`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock, PoisonError};

use wavo::hub::ModelInfo;
use wavo::{ModelHeader, model_header};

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

  if m.speaker_embedding() {
    return "clusters matching speakers across scenes".into();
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
  header(path).architecture
}

/// Whether the model file is a speaker diarization model: `parakeet.arch` is `diarization`.
pub fn diarization(path: &Path) -> bool {
  header(path).diarization
}

/// Whether the model file is a voice activity detector: `stt.gigaam.head_kind` is `vad`.
pub fn detector(path: &Path) -> bool {
  header(path).detector
}

/// Whether the model file is a speaker-embedding model: `general.architecture` is `redimnet`.
pub fn speaker_embedding(path: &Path) -> bool {
  architecture(path).as_deref() == Some("redimnet")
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

/// The headers read so far: per file.
type Cached = Mutex<HashMap<PathBuf, ModelHeader>>;

/// The header of the model file at `path`, read once per file: one `wavo run` asks about the same
/// model several times.
fn header(path: &Path) -> ModelHeader {
  static CACHE: OnceLock<Cached> = OnceLock::new();
  let cache = CACHE.get_or_init(Default::default);
  let mut cache = cache.lock().unwrap_or_else(PoisonError::into_inner);
  if let Some(header) = cache.get(path) {
    return header.clone();
  }
  let header = model_header(path);
  cache.insert(path.to_owned(), header.clone());
  header
}

/// How a model times its output.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Timing {
  /// Each token has its own time.
  Word,
  /// Only segments have times.
  Segment,
  /// Neither: pieces of audio, no times.
  None,
}

impl Timing {
  /// The timing of `arch`: Whisper and MOSS time segments; Moonshine, Cohere Transcribe,
  /// Qwen3-ASR and Canary-Qwen time none; the rest, and an unknown file, time words.
  pub fn of(arch: Option<&str>) -> Self {
    match arch {
      Some("whisper" | "moss_transcribe_diarize") => Self::Segment,
      Some("moonshine" | "cohere_v2" | "qwen3_asr" | "canary_qwen") => Self::None,
      _ => Self::Word,
    }
  }

  /// The timing of a catalog `ModelInfo::family` name.
  pub fn of_family(family: &str) -> Self {
    match family {
      "Whisper" | "MOSS" => Self::Segment,
      "Moonshine" | "Cohere" | "Qwen3-ASR" | "Canary-Qwen" => Self::None,
      _ => Self::Word,
    }
  }
}

/// Whether the model times its tokens: not Whisper or MOSS, which time segments, nor Moonshine,
/// Cohere Transcribe, Qwen3-ASR and Canary-Qwen, which time none.
pub fn timed(path: &Path) -> bool {
  Timing::of(architecture(path).as_deref()) == Timing::Word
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
    assert_eq!(about("redimnet2-plus"), "clusters matching speakers across scenes");
    assert_eq!(gb(255_076_352), "0.26 GB");
    assert_eq!(gb(2_914_848), "2.91 MB");
  }
}
