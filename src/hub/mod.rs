// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Download and manage the supported models in the Hugging Face cache (the `hub` feature).
//!
//! [`MODELS`] lists the models wavo knows by name: Q8_0 GGUF files in the Hugging Face repositories
//! `<owner>/<full name>-gguf`, transcribe.cpp's own under `handy-computer` and a few more
//! conversions under `vladkens`, and the F16 file of the voice activity detector. A [`Hub`] finds,
//! downloads and removes them in a cache folder laid out as the
//! [Hub local cache spec](https://huggingface.co/docs/hub/local-cache) says, so `wavo`, the `hf`
//! CLI, Python's `huggingface_hub` and your app all find what any of them downloaded.
//!
//! Each model is pinned to the commit of its repository that this version of wavo was tested
//! with, and a [`Hub`] downloads and finds that revision's file only: a newer upload to the
//! repository, or another program updating the cache to one, changes nothing for wavo.
//!
//! # Custom models
//!
//! Any other GGUF of a family wavo runs, such as a fine-tune on Hugging Face, is a custom model.
//! [`Hub::inspect`] takes a link to its repository or file and says, from the Hub's file list and
//! each file's header alone, what the file is ([`ModelInfo::family`], [`ModelInfo::base`],
//! languages, punctuation, [word times](ModelInfo::word_times), [hotwords](ModelInfo::hotwords),
//! the [Neural Engine](ModelInfo::neural_engine)) or why [`Model::load`](crate::Model::load)
//! would refuse it. [`Hub::pull_model`] then downloads the file at the commit inspected, into the
//! same cache as the built-in models.
//!
//! A custom model's name is `<owner>/<repo>/<file>`, the file's path on the Hub, such as
//! `alesha-pro/GigaAM-Dev-GGUF/GigaAM-Dev-Q8_0.gguf`; `<owner>/<repo>` stands for it while the
//! cache has no other model of that repository, and its links work as names too. The cache is
//! the record, without a list of wavo's own: [`Hub::downloaded`] finds the custom models in it
//! after a restart, and [`Hub::lookup`], [`Hub::find`], [`Hub::pull`] and [`Hub::remove`] take
//! their names, as they take the built-in ones'. A GGUF in the cache that isn't a model wavo runs,
//! such as an LLM another program downloaded, is none: each file's header is checked as
//! `inspect` checks it, once per process.
//!
//! # Network
//!
//! Only [`Hub::inspect`], [`Hub::pull`] and [`Hub::pull_model`] use the network: `inspect` to
//! read a link, `pull` a link not in the cache and a model to download. A pull blocks until the
//! file is complete, so run it on a thread of your own (the library starts none):
//! [`std::thread::spawn`], or tokio's `spawn_blocking`.
//!
//! [`ModelInfo::wer`] and [`ModelInfo::speed`] give what wavo measured of a model, to sort models
//! for a language, and [`best_for`] the most accurate one.
//!
//! ```no_run
//! use std::ops::ControlFlow;
//! use wavo::hub::{self, Hub};
//!
//! # fn main() -> wavo::Result<()> {
//! for m in hub::MODELS {
//!   println!("{:<18} {:>5} MB  {}", m.name, m.size / 1_000_000, m.languages);
//! }
//! let hub = Hub::new();
//! let path = match hub.find("gigaam-v3") {
//!   Some(path) => path,
//!   None => hub.pull("gigaam-v3", |_| ControlFlow::Continue(()))?,
//! };
//! let model = wavo::Model::load(path)?;
//! # Ok(())
//! # }
//! ```

mod cache;
mod custom;
mod link;
mod remote;
mod scores;
mod sha256;

use std::fmt;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::time::Duration;

use self::cache::Pin;
use self::custom::Custom;
use crate::{Error, PrepareStep, Result};

/// How many more times [`Hub::pull`] tries again after failing on the network, after 1, 2 and
/// 4 s, or on the Hub's rate limit (HTTP 429), after the wait the Hub asks for.
pub const RETRIES: u32 = 3;

/// A model wavo can download: one entry of [`MODELS`], or a [custom model](Hub::inspect) from a
/// link, which [`custom`](Self::custom) tells apart.
///
/// A custom model's fields come from its repository and its file's header: `name` and
/// `full_name` are `<owner>/<repo>/<file>`, `owner` and `maker` the repository's owner, `card`
/// the repository's page, `langs` the GGUF's `general.languages`, and `languages` its base
/// model's when they are the same, else the codes (`ru, en`) or their count. It is `&'static` as
/// the built-in ones are: made once per distinct file and process, and never freed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct ModelInfo {
  /// Short name, such as `parakeet-v3`.
  pub name: &'static str,
  /// The Hugging Face account that publishes its GGUF: `handy-computer` (transcribe.cpp) for most
  /// models, `vladkens` for conversions transcribe.cpp doesn't publish.
  pub owner: &'static str,
  /// The name it is published under, such as `parakeet-tdt-0.6b-v3`; the same as `name` for most
  /// models. Every function that takes a name accepts this one too.
  pub full_name: &'static str,
  /// Size of the GGUF file in bytes.
  pub size: u64,
  /// The languages it transcribes, for people: `English`, `Russian`, `25 European languages`, …;
  /// `any language` for the [diarization](Self::diarization) model and the [voice activity
  /// detector](Self::vad).
  pub languages: &'static str,
  /// The languages it is meant for, for programs: `["he"]` for the Hebrew fine-tunes, `["zh",
  /// "en"]` for Breeze-ASR-25, every language for the multilingual models, none for the
  /// [diarization](Self::diarization) model and the [voice activity detector](Self::vad), which
  /// hear any. The codes are short BCP-47, ISO 639-1 where one exists (`en`, `ru`), else ISO
  /// 639-3 (`haw`, `yue`); Whisper's keep its own `jw` for Javanese (ISO `jv`).
  ///
  /// A fine-tune takes more codes in [`Options::language`](crate::Options::language) than it is
  /// meant for: those of its base model, which its GGUF lists in `general.languages` and the
  /// loaded model's [`Model::languages`](crate::Model::languages) returns. `whisper-turbo-he`
  /// takes Whisper's 100. Check a code against that list, not this one.
  ///
  /// # Examples
  ///
  /// The models that transcribe Russian, and those made for Hebrew alone:
  ///
  /// ```
  /// use wavo::hub::{MODELS, ModelInfo};
  ///
  /// let names = |f: fn(&&ModelInfo) -> bool| MODELS.iter().filter(f).map(|m| m.name).collect();
  /// let ru: Vec<&str> = names(|m| m.langs.contains(&"ru"));
  /// assert!(ru.contains(&"gigaam-v3") && ru.contains(&"parakeet-v3"));
  /// assert!(!ru.contains(&"parakeet-v2"));
  ///
  /// let he: Vec<&str> = names(|m| m.langs == ["he"]);
  /// assert_eq!(he, ["parakeet-he", "whisper-turbo-he"]);
  /// ```
  pub langs: &'static [&'static str],
  /// Whether the text comes cased and punctuated; `false` is lowercase without punctuation, and
  /// for the [diarization](Self::diarization) model and the [voice activity detector](Self::vad),
  /// which write no text.
  pub punctuated: bool,
  /// The model family, as the crate docs name it: `Parakeet`, `GigaAM` (the voice activity
  /// detector too), `Whisper`, `Moonshine` or `Cohere` (Cohere Transcribe), or `Sortformer` for
  /// the speaker diarization model.
  pub family: &'static str,
  /// Who made the model, such as `NVIDIA` or `ivrit.ai`; for a fine-tune, who tuned it.
  pub maker: &'static str,
  /// The URL of the original model's card, such as
  /// `https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3`: its license, languages and benchmarks.
  pub card: &'static str,
  /// The commit of the repository whose file wavo downloads and finds: the one its tests passed
  /// on, so that a new upload to the repository changes nothing until the pin moves.
  commit: &'static str,
  /// The SHA-256 of the file at `commit`, its LFS oid, which names its blob in the cache: the same
  /// content in another revision's snapshot counts as the pinned file, offline. Empty for a
  /// custom model whose blob the cache doesn't name (no symlinks).
  sha256: &'static str,
  /// What a custom model has beyond the fields; `None` in [`MODELS`].
  custom: Option<&'static Custom>,
}

impl ModelInfo {
  /// The Hugging Face repository `<owner>/<full name>-gguf`, such as
  /// `handy-computer/parakeet-tdt-0.6b-v3-gguf`; `-GGUF` for `mudler` (parakeet.cpp's author),
  /// `mudler/Nemotron-3-Diarization-GGUF`. Downloads need the name's exact case.
  ///
  /// A custom model's repository is the one its link named.
  pub fn repo(&self) -> String {
    if let Some(c) = self.custom {
      return c.repo.into();
    }
    if self.family == "MOSS" {
      return format!("{}/{}.cpp-gguf", self.owner, self.full_name);
    }
    if self.family == "Translation" {
      return format!("{}/{}-GGUF", self.owner, self.full_name);
    }
    if self.family == "ReDimNet" {
      return format!("{}/{}", self.owner, self.full_name);
    }
    let suffix = if self.owner == MU { "GGUF" } else { "gguf" };
    format!("{}/{}-{suffix}", self.owner, self.full_name)
  }

  /// The file name in [`repo`](Self::repo), such as `parakeet-tdt-0.6b-v3-Q8_0.gguf`; lowercase
  /// for `mudler`, `nemotron-3-diarization-q8_0.gguf`; F16 for the [voice activity
  /// detector](Self::vad), `gigaam-vad-F16.gguf`; F32 for [`speaker_embedding`](Self::speaker_embedding),
  /// `redimnet2-plus-F32.gguf`.
  ///
  /// A custom model's file is its path in its repository, such as `GigaAM-Dev-Q8_0.gguf`.
  pub fn file(&self) -> String {
    if let Some(c) = self.custom {
      return c.file.into();
    }
    if self.family == "Translation" {
      let sep = if self.name == "index-translate-2b" { '.' } else { '-' };
      return format!("{}{sep}Q8_0.gguf", self.full_name);
    }
    if self.family == "ReDimNet" {
      return format!("{}-F32.gguf", self.full_name);
    }
    let quant = if self.vad() { "F16" } else { "Q8_0" };
    let file = format!("{}-{quant}.gguf", self.full_name);
    if self.owner == MU { file.to_lowercase() } else { file }
  }

  /// Whether it is a text translation model, for [`Translator::load`](crate::Translator::load)
  /// rather than [`Model::load`](crate::Model::load): `index-translate-2b`, `hy-mt3-1.8b` and
  /// `qwen3-4b-translate`.
  ///
  /// ```
  /// let translators: Vec<&str> =
  ///   wavo::hub::MODELS.iter().filter(|m| m.translation()).map(|m| m.name).collect();
  /// assert!(translators.contains(&"index-translate-2b"));
  /// ```
  pub fn translation(&self) -> bool {
    self.family == "Translation"
  }

  /// Whether it is a speaker diarization model, for [`Diarizer::load`](crate::Diarizer::load)
  /// rather than [`Model::load`](crate::Model::load): `nemotron-diarization`.
  ///
  /// ```
  /// let speech_to_text = wavo::hub::MODELS.iter().filter(|m| !m.diarization());
  /// assert!(speech_to_text.clone().any(|m| m.name == "parakeet-v3"));
  /// assert!(speech_to_text.clone().all(|m| m.name != "nemotron-diarization"));
  /// ```
  pub fn diarization(&self) -> bool {
    self.family == "Sortformer"
  }

  /// Whether it is a voice activity detector, for [`Vad::load`](crate::Vad::load) rather than
  /// [`Model::load`](crate::Model::load): `gigaam-vad`.
  ///
  /// ```
  /// let vad = wavo::hub::MODELS.iter().filter(|m| m.vad());
  /// assert_eq!(vad.map(|m| m.name).collect::<Vec<_>>(), ["gigaam-vad"]);
  /// ```
  pub fn vad(&self) -> bool {
    self.name == "gigaam-vad"
  }

  /// Whether it is a speaker-embedding model, for [`SpeakerEmbedder::load`](crate::SpeakerEmbedder::load)
  /// rather than [`Model::load`](crate::Model::load): `redimnet2-plus`.
  ///
  /// ```
  /// let emb = wavo::hub::MODELS.iter().filter(|m| m.speaker_embedding());
  /// assert_eq!(emb.map(|m| m.name).collect::<Vec<_>>(), ["redimnet2-plus"]);
  /// ```
  pub fn speaker_embedding(&self) -> bool {
    self.family == "ReDimNet"
  }

  /// Whether the model runs on the Neural Engine: Parakeet, GigaAM and Cohere Transcribe 2 nano,
  /// but not GigaAM's voice activity detector nor Cohere Transcribe 2's 2B (its program is too big
  /// for an M2's Neural Engine).
  pub fn neural_engine(&self) -> bool {
    if let Some(c) = self.custom {
      return c.neural_engine;
    }
    !self.vad()
      && !self.translation()
      && !self.speaker_embedding()
      && self.name != "cohere-v2"
      && crate::program(&self.arch()).is_some()
  }

  /// Whether it is a custom model, from a link ([`Hub::inspect`]), rather than one of [`MODELS`].
  pub fn custom(&self) -> bool {
    self.custom.is_some()
  }

  /// What the model is, by transcribe.cpp's name of the model its GGUF was converted from (the
  /// GGUF's `stt.variant`), such as `gigaam-v4-e2e-rnnt` for a fine-tune of GigaAM v4; a built-in
  /// model's own full name.
  ///
  /// ```
  /// assert_eq!(wavo::hub::lookup("gigaam-v4")?.variant(), "gigaam-v4-e2e-rnnt");
  /// # Ok::<(), wavo::Error>(())
  /// ```
  pub fn variant(&self) -> &'static str {
    self.custom.map_or(self.full_name, |c| c.variant)
  }

  /// The model of [`MODELS`] a custom one is a version of, a fine-tune or another quantization:
  /// the one whose full name is its [`variant`](Self::variant). `None` for the built-in models,
  /// and for a custom one of a variant wavo doesn't list.
  pub fn base(&self) -> Option<&'static ModelInfo> {
    self.custom.and_then(|c| c.base)
  }

  /// Whether [`Options::hotwords`](crate::Options::hotwords) steer it: Parakeet, GigaAM's RNN-T
  /// models, Qwen3-ASR and MOSS.
  ///
  /// ```
  /// use wavo::hub::lookup;
  ///
  /// assert!(lookup("gigaam-v3")?.hotwords());
  /// assert!(!lookup("gigaam-v3-ctc")?.hotwords() && !lookup("whisper-turbo")?.hotwords());
  /// # Ok::<(), wavo::Error>(())
  /// ```
  pub fn hotwords(&self) -> bool {
    if let Some(c) = self.custom {
      return c.hotwords;
    }
    match self.family {
      "Parakeet" | "Qwen3-ASR" | "MOSS" => true,
      "GigaAM" => self.full_name.ends_with("rnnt"),
      _ => false,
    }
  }

  /// Whether the model emits speaker-attributed utterances directly without a separate
  /// [`Diarizer`](crate::Diarizer): true for MOSS.
  ///
  /// ```
  /// use wavo::hub::lookup;
  ///
  /// assert!(lookup("moss-transcribe")?.speakers());
  /// assert!(!lookup("parakeet-v3")?.speakers());
  /// # Ok::<(), wavo::Error>(())
  /// ```
  pub fn speakers(&self) -> bool {
    if let Some(c) = self.custom {
      return c.speakers;
    }
    self.family == "MOSS"
  }

  /// Whether each word of its transcripts has its own time
  /// ([`Transcript::words`](crate::Transcript::words), `--diarize`): Parakeet and GigaAM. Whisper
  /// times its segments, Cohere Transcribe its pieces of up to 35 s, and Moonshine and Qwen3-ASR
  /// nothing.
  pub fn word_times(&self) -> bool {
    if let Some(c) = self.custom {
      return c.word_times;
    }
    matches!(self.family, "Parakeet" | "GigaAM") && !self.vad()
  }

  /// The `general.architecture` of its GGUF: the family's name lowercased, Cohere Transcribe 2's
  /// `cohere_v2`.
  fn arch(&self) -> String {
    match self.family {
      "Cohere" => "cohere_v2".into(),
      "Qwen3-ASR" => "qwen3_asr".into(),
      "Canary-Qwen" => "canary_qwen".into(),
      "MOSS" => "moss_transcribe_diarize".into(),
      family => family.to_lowercase(),
    }
  }

  /// Word error rate in % on the FLEURS test set of a language, lower is better: wrong words per
  /// 100, or characters per 100 for languages written without spaces, such as `zh` and `ja`. Case
  /// and punctuation don't count, and 100 is the most: a model making up more words than were said
  /// gets 100 too. `language` is a code as in [`langs`](Self::langs).
  ///
  /// `None` when this model wasn't measured on that language, which says nothing of how it does.
  ///
  /// # Examples
  ///
  /// The measured models for Russian, the most accurate first:
  ///
  /// ```
  /// use wavo::hub::{self, MODELS};
  ///
  /// let mut ru: Vec<_> = MODELS.iter().filter_map(|m| Some((m.wer("ru")?, m))).collect();
  /// ru.sort_by(|a, b| a.0.total_cmp(&b.0));
  /// assert_eq!(Some(ru[0].1), hub::best_for("ru"));
  ///
  /// assert_eq!(MODELS[0].wer("no such code"), None);
  /// ```
  pub fn wer(&self, language: &str) -> Option<f32> {
    let langs = scores::WER.iter().find(|x| x.0 == self.name)?.1;
    langs.iter().find(|x| x.0 == language).map(|x| x.1)
  }

  /// How many times faster than `whisper-turbo`, which is `1.0`: seconds of audio over seconds of
  /// work, divided by `whisper-turbo`'s on the same clips of the same machine, or through a model
  /// of about the same speed run next to it on another machine. A ratio, so it doesn't depend much
  /// on the machine, and machines may differ between models; only the order of models and the rough
  /// size mean anything. Measured on a GPU, the model loaded and warm, on clips of some seconds.
  ///
  /// `None` when this model wasn't measured.
  ///
  /// # Examples
  ///
  /// ```
  /// use wavo::hub::lookup;
  ///
  /// assert_eq!(lookup("whisper-turbo")?.speed(), Some(1.0));
  /// assert!(lookup("gigaam-v3")?.speed().is_some_and(|x| x > 1.0));
  /// # Ok::<(), wavo::Error>(())
  /// ```
  pub fn speed(&self) -> Option<f32> {
    scores::SPEED.iter().find(|x| x.0 == self.name).map(|x| x.1)
  }

  /// The file a [`Hub`] downloads and finds: [`file`](Self::file) at the pinned commit.
  fn pin(&self) -> Pin {
    let (commit, sha256) = (self.commit.into(), self.sha256.into());
    Pin { repo: self.repo(), file: self.file(), commit, sha256, size: self.size }
  }
}

/// transcribe.cpp's account, which publishes most models.
const HC: &str = "handy-computer";
/// wavo's author's account, for conversions transcribe.cpp doesn't publish.
const VK: &str = "vladkens";
/// parakeet.cpp's author's account, for the diarization model.
const MU: &str = "mudler";
/// IndexTeam's account, for Index-Translate-2B.
const IT: &str = "IndexTeam";
/// Tencent's account, for Hy-MT3-1.8B.
const TC: &str = "tencent";
/// Unsloth's account, for Qwen3-4B-Instruct-2507.
const US: &str = "unsloth";
/// Soothsayer-CK's account, for the ReDimNet2+ speaker-embedding GGUF.
const SC: &str = "Soothsayer-CK";

static EN: &[&str] = &["en"];
static HE: &[&str] = &["he"];
static RU: &[&str] = &["ru"];
static UK_EN: &[&str] = &["uk", "en"];
static RU_EN: &[&str] = &["ru", "en"];
/// GigaAM Multilingual's, in its model card's order.
static GIGAAM_ML: &[&str] = &["ru", "en", "kk", "ky", "uz"];
/// GigaAM Multilingual-v2's, in its config's order.
static GIGAAM_ML2: &[&str] = &[
  "ru", "en", "kk", "ky", "uz", "be", "fr", "es", "ba", "ka", "hy", "ro", "tk", "az", "tg", "de",
  "it", "nl", "pl", "pt", "tt",
];
static ZH_EN: &[&str] = &["zh", "en"];
/// transcribe.cpp's `V3_LANGUAGES`, in the model card's order.
static PARAKEET_V3: &[&str] = &[
  "bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de", "el", "hu", "it", "lv", "lt", "mt",
  "pl", "pt", "ro", "ru", "sk", "sl", "es", "sv", "uk",
];
/// Whisper's language tokens sorted as strings, hence `haw` (`<|haw|>`) before `ha`.
static WHISPER: &[&str] = &[
  "af", "am", "ar", "as", "az", "ba", "be", "bg", "bn", "bo", "br", "bs", "ca", "cs", "cy", "da",
  "de", "el", "en", "es", "et", "eu", "fa", "fi", "fo", "fr", "gl", "gu", "haw", "ha", "he", "hi",
  "hr", "ht", "hu", "hy", "id", "is", "it", "ja", "jw", "ka", "kk", "km", "kn", "ko", "la", "lb",
  "ln", "lo", "lt", "lv", "mg", "mi", "mk", "ml", "mn", "mr", "ms", "mt", "my", "ne", "nl", "nn",
  "no", "oc", "pa", "pl", "ps", "pt", "ro", "ru", "sa", "sd", "si", "sk", "sl", "sn", "so", "sq",
  "sr", "su", "sv", "sw", "ta", "te", "tg", "th", "tk", "tl", "tr", "tt", "uk", "ur", "uz", "vi",
  "yi", "yo", "zh",
];
/// Cohere Transcribe 2's, in its config's order.
static COHERE: &[&str] =
  &["en", "fr", "de", "it", "es", "pt", "el", "nl", "pl", "zh", "ja", "ko", "vi", "ar"];
static QWEN3_ASR: &[&str] = &[
  "zh", "en", "yue", "ar", "de", "fr", "es", "pt", "id", "it", "ko", "ru", "th", "vi", "ja", "tr",
  "hi", "ms", "nl", "sv", "da", "fi", "pl", "cs", "fil", "fa", "el", "ro", "hu", "mk",
];
static MOSS: &[&str] = &crate::moss::LANGUAGES;
/// [`WHISPER`] and Cantonese, which large-v3 added.
static WHISPER_V3: &[&str] = &[
  "af", "am", "ar", "as", "az", "ba", "be", "bg", "bn", "bo", "br", "bs", "ca", "cs", "cy", "da",
  "de", "el", "en", "es", "et", "eu", "fa", "fi", "fo", "fr", "gl", "gu", "haw", "ha", "he", "hi",
  "hr", "ht", "hu", "hy", "id", "is", "it", "ja", "jw", "ka", "kk", "km", "kn", "ko", "la", "lb",
  "ln", "lo", "lt", "lv", "mg", "mi", "mk", "ml", "mn", "mr", "ms", "mt", "my", "ne", "nl", "nn",
  "no", "oc", "pa", "pl", "ps", "pt", "ro", "ru", "sa", "sd", "si", "sk", "sl", "sn", "so", "sq",
  "sr", "su", "sv", "sw", "ta", "te", "tg", "th", "tk", "tl", "tr", "tt", "uk", "ur", "uz", "vi",
  "yi", "yo", "yue", "zh",
];

/// Every model wavo can download by name, as in the crate's [model table](crate#models), each
/// pinned to a commit of its repository.
#[rustfmt::skip]
pub static MODELS: &[ModelInfo] = &[
  ModelInfo { name: "parakeet-v3", owner: HC, full_name: "parakeet-tdt-0.6b-v3", size: 739_508_576, languages: "25 European languages", langs: PARAKEET_V3, punctuated: true, family: "Parakeet", maker: "NVIDIA", card: "https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3", commit: "d8d8c32cb2017c57e5307767343e97870f8a7f53", sha256: "5859f77944efcd8eafa23a6350731960b2b55b2203df51f319665c807d802cc7", custom: None },
  ModelInfo { name: "parakeet-v2", owner: HC, full_name: "parakeet-tdt-0.6b-v2", size: 729_574_912, languages: "English", langs: EN, punctuated: true, family: "Parakeet", maker: "NVIDIA", card: "https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2", commit: "58239cf6d0ecb0af921e7936c1e5e0a8dba91dbb", sha256: "f0d0e99cebb6d3b83f1f7069b82b5d3c2e39a54545b0da039cb4bafd9c4e5caa", custom: None },
  ModelInfo { name: "parakeet-ultra", owner: HC, full_name: "parakeet-ultra", size: 740_363_168, languages: "25 European languages", langs: PARAKEET_V3, punctuated: true, family: "Parakeet", maker: "Moondream", card: "https://huggingface.co/moondream/parakeet-ultra", commit: "a1539be1b849ea7463b88343e5277b373d0c4ea9", sha256: "007a59761e9258779f189df396b50d12b83bb5b79e66df4b955c230d2f2a0a59", custom: None },
  ModelInfo { name: "parakeet-he", owner: VK, full_name: "parakeet-tdt-0.6b-v3-he", size: 740_915_360, languages: "Hebrew", langs: HE, punctuated: true, family: "Parakeet", maker: "Yakov Kolani", card: "https://huggingface.co/thewh1teagle/parakeet-tdt-0.6b-v3-he", commit: "f8392f9c582f7e8276270f0c21625cd412653fcd", sha256: "25fec5678d09a64676eb360d52908a6c78a8b8a5b80fc9c3396db408585cd1ea", custom: None },
  ModelInfo { name: "parakeet-uk", owner: VK, full_name: "parakeet-tdt-0.6b-v3-uk", size: 739_508_512, languages: "Ukrainian and English", langs: UK_EN, punctuated: true, family: "Parakeet", maker: "Yurii Ihnatov", card: "https://huggingface.co/ihnatov-yuri/parakeet-tdt-0.6b-v3-uk", commit: "df469cd0d1944c4368bef64a37c7f0393d00b42c", sha256: "7645a16ed64f5ceb12e6b4a3cd82558dbbc7e1d505842d08a534ecfdfa471d2d", custom: None },
  ModelInfo { name: "gigaam-v3", owner: HC, full_name: "gigaam-v3-e2e-rnnt", size: 273_724_832, languages: "Russian", langs: RU, punctuated: true, family: "GigaAM", maker: "Sber", card: "https://huggingface.co/ai-sage/GigaAM-v3", commit: "3efd5b39882ceadca5570a8fb9fa1a2c801d6d6d", sha256: "78d63b47723b7f8d78c6113a6ef983b5a86e2a86f6c273e1f5cb6967b1c4467a", custom: None },
  ModelInfo { name: "gigaam-v3-e2e-ctc", owner: HC, full_name: "gigaam-v3-e2e-ctc", size: 272_151_136, languages: "Russian", langs: RU, punctuated: true, family: "GigaAM", maker: "Sber", card: "https://huggingface.co/ai-sage/GigaAM-v3", commit: "59717de63d50dd9dd93b3249da6ad3f2f1c4ad6b", sha256: "9ccce4750dc813a493d96ca15ee251712bedec15ac9a02fa3d2bd732f08ae5eb", custom: None },
  ModelInfo { name: "gigaam-v3-rnnt", owner: HC, full_name: "gigaam-v3-rnnt", size: 273_022_880, languages: "Russian", langs: RU, punctuated: false, family: "GigaAM", maker: "Sber", card: "https://huggingface.co/ai-sage/GigaAM-v3", commit: "93cba3cdf21d66ca7a746718c849419c2946d6bb", sha256: "130d54450be2922144b265d90d453b781fc2b5adaee52a16954b00f3686201f7", custom: None },
  ModelInfo { name: "gigaam-v3-ctc", owner: HC, full_name: "gigaam-v3-ctc", size: 271_803_328, languages: "Russian", langs: RU, punctuated: false, family: "GigaAM", maker: "Sber", card: "https://huggingface.co/ai-sage/GigaAM-v3", commit: "53ac479633748119e11b049cf28bc801f0440f10", sha256: "71e5c82890e9e243a6bd7575f129f5d1bd2c3ca3ae79aab75cfb1a6934c6a62b", custom: None },
  ModelInfo { name: "gigaam-v4", owner: VK, full_name: "gigaam-v4-e2e-rnnt", size: 255_076_352, languages: "Russian and English", langs: RU_EN, punctuated: true, family: "GigaAM", maker: "Sber", card: "https://huggingface.co/ai-sage/GigaAM-v4", commit: "d139db8fea0461923be7d06b832dcbdcd8288b06", sha256: "debd6179b9948beba5c60c0944285e577f732610dd50dee1233884e4b46e3e29", custom: None },
  ModelInfo { name: "gigaam-multilingual", owner: VK, full_name: "gigaam-multilingual-large-ctc", size: 711_746_112, languages: "Russian, English, Kazakh, Kyrgyz and Uzbek", langs: GIGAAM_ML, punctuated: false, family: "GigaAM", maker: "Sber", card: "https://huggingface.co/ai-sage/GigaAM-Multilingual", commit: "39b8d193ff3109455867211425fc8db89914fb84", sha256: "db9dc408b9afaafbecc062d2b00a33038db86e212098ce1b3732c6e453e2d4c9", custom: None },
  ModelInfo { name: "gigaam-multilingual-v2", owner: VK, full_name: "gigaam-multilingual-v2-e2e-rnnt", size: 827_536_736, languages: "21 languages", langs: GIGAAM_ML2, punctuated: true, family: "GigaAM", maker: "Sber", card: "https://huggingface.co/ai-sage/GigaAM-Multilingual-v2", commit: "8d82d3f6c4126a3d07ee32da5f3ce5db24aa84c0", sha256: "86505d49f98d8e556be4280e1562cd8a39252e713543dbae85ccbe1a97abee07", custom: None },
  ModelInfo { name: "whisper-turbo", owner: HC, full_name: "whisper-large-v3-turbo", size: 886_381_728, languages: "100 languages", langs: WHISPER_V3, punctuated: true, family: "Whisper", maker: "OpenAI", card: "https://huggingface.co/openai/whisper-large-v3-turbo", commit: "18ada752005f5fddef499256f9a458d0b37a203a", sha256: "257aa7ec9121c22c167d5e2c49e3e76b4ba0e6e27ebc13074eba0a80f8190220", custom: None },
  ModelInfo { name: "whisper-turbo-he", owner: VK, full_name: "ivrit-whisper-large-v3-turbo", size: 886_381_920, languages: "Hebrew", langs: HE, punctuated: true, family: "Whisper", maker: "ivrit.ai", card: "https://huggingface.co/ivrit-ai/whisper-large-v3-turbo", commit: "5d15b8bc0cf961639ac3d3647157514a24eb0084", sha256: "da1f765ce2cfc495459fb3cc5deb2aaa2fa741eec79bff259b3da0481c4533ac", custom: None },
  ModelInfo { name: "whisper-tiny", owner: HC, full_name: "whisper-tiny", size: 45_981_088, languages: "99 languages", langs: WHISPER, punctuated: true, family: "Whisper", maker: "OpenAI", card: "https://huggingface.co/openai/whisper-tiny", commit: "1bd61cda36bbd22c88fc5a33842498a6e1d30f45", sha256: "325b9c7997cd1eff81ef709d55766565e71be696130cc3a3d444713798706834", custom: None },
  ModelInfo { name: "whisper-base", owner: HC, full_name: "whisper-base", size: 84_962_880, languages: "99 languages", langs: WHISPER, punctuated: true, family: "Whisper", maker: "OpenAI", card: "https://huggingface.co/openai/whisper-base", commit: "42fcd2077de47c36d779309e0e91b76ec620f56d", sha256: "81c069428bc8a24551a8169cf31cf09bcfd9d4cf50389ae281323c9aa9648c81", custom: None },
  ModelInfo { name: "whisper-small", owner: HC, full_name: "whisper-small", size: 269_751_136, languages: "99 languages", langs: WHISPER, punctuated: true, family: "Whisper", maker: "OpenAI", card: "https://huggingface.co/openai/whisper-small", commit: "4afdc7942ecf1997f359deae48a63506b062eac4", sha256: "9b9c8811bbcc82a7766f0fb0925614bdacb0923b2cc630daeac17108b655b860", custom: None },
  ModelInfo { name: "whisper-medium", owner: HC, full_name: "whisper-medium", size: 831_538_144, languages: "99 languages", langs: WHISPER, punctuated: true, family: "Whisper", maker: "OpenAI", card: "https://huggingface.co/openai/whisper-medium", commit: "60cfb00405a9a5bb85ee347ef93b68df7a311dc5", sha256: "09e6a65e7de377aa5b10bae24608bc6f8ca2ed04b3993ef10d4a02bcd9a82adf", custom: None },
  ModelInfo { name: "whisper-large-v3", owner: HC, full_name: "whisper-large-v3", size: 1_668_741_440, languages: "100 languages", langs: WHISPER_V3, punctuated: true, family: "Whisper", maker: "OpenAI", card: "https://huggingface.co/openai/whisper-large-v3", commit: "274ad1d1cf680b7ee53cc70f78461394cd3a344b", sha256: "2fa1a5f179f8a511a53e2108db270aa4af3ce08cd976af4180e2854666bb4ba3", custom: None },
  ModelInfo { name: "whisper-tiny.en", owner: HC, full_name: "whisper-tiny.en", size: 45_904_544, languages: "English", langs: EN, punctuated: true, family: "Whisper", maker: "OpenAI", card: "https://huggingface.co/openai/whisper-tiny.en", commit: "9dd46e00ef0577e354e658c07b3ac5580e9cd211", sha256: "e8c9b73c06344307d8b346e07fbe93dd88d894627854bcff31523f1ce44394fa", custom: None },
  ModelInfo { name: "whisper-base.en", owner: HC, full_name: "whisper-base.en", size: 84_886_208, languages: "English", langs: EN, punctuated: true, family: "Whisper", maker: "OpenAI", card: "https://huggingface.co/openai/whisper-base.en", commit: "0dd374130837de419035c77d76440aad61ca135c", sha256: "3b46ca40bccbf7609c68d88a36d96077a04ca7c87f2060ede06f129fac3e7652", custom: None },
  ModelInfo { name: "whisper-small.en", owner: HC, full_name: "whisper-small.en", size: 269_674_144, languages: "English", langs: EN, punctuated: true, family: "Whisper", maker: "OpenAI", card: "https://huggingface.co/openai/whisper-small.en", commit: "ab86448a84fcc15a96a9a2216d93a8dac8427da3", sha256: "9614e6b7fda2d26018e4f268aece8ca25a83296ea0b534169a585b740bfd71ef", custom: None },
  ModelInfo { name: "whisper-medium.en", owner: HC, full_name: "whisper-medium.en", size: 831_460_928, languages: "English", langs: EN, punctuated: true, family: "Whisper", maker: "OpenAI", card: "https://huggingface.co/openai/whisper-medium.en", commit: "e6370f41cfa6d73e2a89969f4f5055f8c7e4dbb6", sha256: "03d7257fef498750ce272631bc6a34de322fc2b438aab5c268ff49dfd1b64c49", custom: None },
  ModelInfo { name: "whisper-large", owner: HC, full_name: "whisper-large", size: 1_667_964_192, languages: "99 languages", langs: WHISPER, punctuated: true, family: "Whisper", maker: "OpenAI", card: "https://huggingface.co/openai/whisper-large", commit: "3fd31d8c72ee5fd06ecc6b4a74f85a951c106173", sha256: "0b9c63f73c68327d6ba2386e40c4a4dc46a9e7114a78c93a464b48b72c001547", custom: None },
  ModelInfo { name: "whisper-large-v2", owner: HC, full_name: "whisper-large-v2", size: 1_667_964_224, languages: "99 languages", langs: WHISPER, punctuated: true, family: "Whisper", maker: "OpenAI", card: "https://huggingface.co/openai/whisper-large-v2", commit: "86dd8fbcd7324624f86d826e7fc241f4922ee987", sha256: "704603cff0f82ddd7f7f51045e12e5c8f85a37a9edec72ab10fd8ede32220702", custom: None },
  ModelInfo { name: "breeze-asr-25", owner: HC, full_name: "Breeze-ASR-25", size: 1_667_964_224, languages: "Taiwanese Mandarin and English", langs: ZH_EN, punctuated: true, family: "Whisper", maker: "MediaTek Research", card: "https://huggingface.co/MediaTek-Research/Breeze-ASR-25", commit: "c827f209c3fcb4956f49f9935ae04a0d88b7fae9", sha256: "1650c163cd1623d13b585368ffd87d7e669c5ff23014511e0fa91bb4ce994756", custom: None },
  ModelInfo { name: "moonshine-tiny", owner: HC, full_name: "moonshine-tiny", size: 35_466_912, languages: "English", langs: EN, punctuated: true, family: "Moonshine", maker: "Useful Sensors", card: "https://huggingface.co/UsefulSensors/moonshine-tiny", commit: "c71a93b8f1cb2b7f7336f31bb54bc96960c16f41", sha256: "2fd348d7b38f97d309cc3ec6848f3f57f537b80244950f07d2637e463f95a3a1", custom: None },
  ModelInfo { name: "moonshine-base", owner: HC, full_name: "moonshine-base", size: 77_476_480, languages: "English", langs: EN, punctuated: true, family: "Moonshine", maker: "Useful Sensors", card: "https://huggingface.co/UsefulSensors/moonshine-base", commit: "124f8cf8d3c1c56ad0f6ebc44aaafc0622e62d97", sha256: "7f0027dfd857d310b63a85ef57cadf183da712cc374f85a648f8bc18aaa2efc8", custom: None },
  ModelInfo { name: "cohere-v2-nano", owner: HC, full_name: "cohere-transcribe-2.0-nano", size: 527_797_280, languages: "14 languages", langs: COHERE, punctuated: true, family: "Cohere", maker: "Cohere", card: "https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano", commit: "e964315c3683c5c767418452ccce0819f455ac11", sha256: "2afb16bce03e75f2c25aefc3dbc0eaba8734a98a6ddb3bba50147d6b6fcbcd89", custom: None },
  ModelInfo { name: "cohere-v2", owner: HC, full_name: "cohere-transcribe-2.0", size: 2_352_361_856, languages: "14 languages", langs: COHERE, punctuated: true, family: "Cohere", maker: "Cohere", card: "https://huggingface.co/CohereLabs/cohere-transcribe-2.0", commit: "c5ee570b152bafdede71a08da15a10526d889209", sha256: "5541edf296d1c2eac72aa299d653ad750dc1161c8986e1a3df560c3f1507d9ca", custom: None },
  ModelInfo { name: "qwen3-asr-0.6b", owner: HC, full_name: "Qwen3-ASR-0.6B", size: 850_423_456, languages: "30 languages", langs: QWEN3_ASR, punctuated: true, family: "Qwen3-ASR", maker: "Alibaba", card: "https://huggingface.co/Qwen/Qwen3-ASR-0.6B", commit: "7e7c69a577fa2725dfedbe34b5e999336e30a19b", sha256: "f081b2d5e23bd669d92cc331d722a8a0681943b8e6f34b48996fd5c319b5acd8", custom: None },
  ModelInfo { name: "qwen3-asr-1.7b", owner: HC, full_name: "Qwen3-ASR-1.7B", size: 2_185_030_624, languages: "30 languages", langs: QWEN3_ASR, punctuated: true, family: "Qwen3-ASR", maker: "Alibaba", card: "https://huggingface.co/Qwen/Qwen3-ASR-1.7B", commit: "0e0a596e3959c3f3f2ab7d443a5b6f0f4a4bba6f", sha256: "9a0d81792dfea2d5f278b8a63deb3ea6e02139ce42c2301f32ea19c4f77526b7", custom: None },
  ModelInfo { name: "moss-transcribe", owner: MU, full_name: "moss-transcribe", size: 986_881_024, languages: "32 languages", langs: MOSS, punctuated: true, family: "MOSS", maker: "OpenMOSS", card: "https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize", commit: "54e4bbd17da3f84adf1c1bcf7791b9b9266f741e", sha256: "ed6c35d0d527c5d03171c3eb448e2150a42c76a51e3e73aa821e351c3da8307c", custom: None },
  ModelInfo { name: "index-translate-2b", owner: IT, full_name: "Index-Translate-2B", size: 2_076_674_560, languages: "multilingual text translation", langs: &[], punctuated: true, family: "Translation", maker: "IndexTeam", card: "https://huggingface.co/IndexTeam/Index-Translate-2B", commit: "3a0eca6ce931d88d00614d427ab3ed8ff0743902", sha256: "a09d287f41d297206947a2e51acc29dd03c8b22356111fdb1e289c0c97c173f3", custom: None },
  ModelInfo { name: "hy-mt3-1.8b", owner: TC, full_name: "Hy-MT3-1.8B", size: 1_908_528_448, languages: "multilingual text translation", langs: &[], punctuated: true, family: "Translation", maker: "Tencent", card: "https://huggingface.co/tencent/Hy-MT3-1.8B", commit: "02969629feae5b30a9c084179517a5de188f8862", sha256: "03e246991a57d31fe01ac203331e032eabd327ffd0098e570411b811f6119af8", custom: None },
  ModelInfo { name: "qwen3-4b-translate", owner: US, full_name: "Qwen3-4B-Instruct-2507", size: 4_280_405_600, languages: "multilingual text translation", langs: &[], punctuated: true, family: "Translation", maker: "Qwen", card: "https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF", commit: "a06e946bb6b655725eafa393f4a9745d460374c9", sha256: "391c1e410fd9f4cf2de2b510273b56a84c19ce18f4fa3bfb3774031dac4ef068", custom: None },
  ModelInfo { name: "gigaam-vad", owner: VK, full_name: "gigaam-vad", size: 2_914_848, languages: "any language", langs: &[], punctuated: false, family: "GigaAM", maker: "Sber", card: "https://huggingface.co/ai-sage/GigaAM-v4", commit: "769dae2a30fed42d2a4c396536b3f9b591964da9", sha256: "4560f2cd7289f2edcd62f9b0dfa93ffff9f71c17e4f87f37f81744e4472a5e00", custom: None },
  ModelInfo { name: "nemotron-diarization", owner: MU, full_name: "Nemotron-3-Diarization", size: 108_674_112, languages: "any language", langs: &[], punctuated: false, family: "Sortformer", maker: "NVIDIA", card: "https://huggingface.co/nvidia/Nemotron-3-Diarization", commit: "4ff894d7390caf5833f7d5520494847a7b377797", sha256: "5fc242eae535d7b4ab59fd019b6fff2731b9772508b235cec89f44b1b1cc66d9", custom: None },
  ModelInfo { name: "redimnet2-plus", owner: SC, full_name: "redimnet2-plus", size: 54_320_416, languages: "any language", langs: &[], punctuated: false, family: "ReDimNet", maker: "lab260", card: "https://huggingface.co/lab260/redimnet2-plus", commit: "387b035792d573e32a44a0666f059bdf888d6b0c", sha256: "15dcb02da6290b17fdaad51551cd4dfe843ac2659637960d232cf034bbc75331", custom: None },
];

/// The model a short or full name stands for.
///
/// # Errors
///
/// [`Error::UnknownModel`] for any other name, with the closest known name when it looks like a
/// typo.
///
/// # Examples
///
/// ```
/// let m = wavo::hub::lookup("parakeet-tdt-0.6b-v3")?;
/// assert_eq!(m.name, "parakeet-v3");
/// assert_eq!(m.repo(), "handy-computer/parakeet-tdt-0.6b-v3-gguf");
///
/// let e = wavo::hub::lookup("parakeet3").unwrap_err();
/// assert!(matches!(e, wavo::Error::UnknownModel { suggestion: Some("parakeet-v3"), .. }));
/// # Ok::<(), wavo::Error>(())
/// ```
pub fn lookup(name: &str) -> Result<&'static ModelInfo> {
  if let Some(m) = MODELS.iter().find(|m| m.name == name || m.full_name == name) {
    return Ok(m);
  }
  let closest = (MODELS.iter().flat_map(|m| [m.name, m.full_name]))
    .map(|n| (distance(name, n), n))
    .min()
    .filter(|&(d, n)| d <= (n.len() / 3).max(2));
  Err(Error::UnknownModel { name: name.into(), suggestion: closest.map(|(_, n)| n) })
}

/// The measured model with the lowest [`wer`](ModelInfo::wer) for a language, the first of
/// [`MODELS`] on a tie. `language` is a code as in [`ModelInfo::langs`].
///
/// `None` when no model was measured on that language. A model that wasn't measured doesn't take
/// part, even if it takes the language.
///
/// # Examples
///
/// ```
/// let m = wavo::hub::best_for("ru").unwrap();
/// assert!(m.langs.contains(&"ru"));
/// assert_eq!(wavo::hub::best_for("no such code"), None);
/// ```
pub fn best_for(language: &str) -> Option<&'static ModelInfo> {
  let measured = MODELS
    .iter()
    .filter(|m| !m.diarization() && !m.vad() && !m.translation())
    .filter_map(|m| Some((m, m.wer(language)?)));
  measured.min_by(|a, b| a.1.total_cmp(&b.1)).map(|(m, _)| m)
}

/// The end of [`Error::UnknownModel`]'s first sentence.
pub(crate) fn hint(suggestion: Option<&str>) -> String {
  suggestion.map_or(".".into(), |n| format!(", did you mean {n}?"))
}

pub(crate) fn names() -> String {
  MODELS.iter().map(|m| m.name).collect::<Vec<_>>().join(", ")
}

/// Levenshtein distance.
fn distance(a: &str, b: &str) -> usize {
  let b: Vec<char> = b.chars().collect();
  let mut row: Vec<usize> = (0..=b.len()).collect();
  for (i, ca) in a.chars().enumerate() {
    let mut diag = row[0];
    row[0] = i + 1;
    for (j, &cb) in b.iter().enumerate() {
      let next = (diag + (ca != cb) as usize).min(row[j] + 1).min(row[j + 1] + 1);
      diag = row[j + 1];
      row[j + 1] = next;
    }
  }
  row[b.len()]
}

/// How far [`Hub::pull`] got, passed to its callback.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct Progress<'a> {
  /// Bytes of the file on disk, including a part an earlier pull left to resume.
  pub done: u64,
  /// Size of the file in bytes.
  pub total: u64,
  /// The error a try failed with, on the one call before [`Hub::pull`] waits and retries. With
  /// [`preparing`](Self::preparing), the error preparing failed with, on one last call: the file
  /// stays and runs on the GPU, and the next pull prepares again. `None` on every other call.
  pub retrying: Option<&'a Error>,
  /// While [`Hub::pull`] waits to retry, the time left, on calls about every second, so that
  /// [`ControlFlow::Break`] cancels the wait; `None` on every other call.
  pub waiting: Option<Duration>,
  /// The step of [preparing](crate::Model::prepare) the downloaded model for the Neural Engine,
  /// once per step after the download (`done` equals `total` then), and the failed one again when
  /// preparing fails; `None` while downloading.
  pub preparing: Option<PrepareStep>,
}

/// A Hugging Face cache folder that holds models.
///
/// It shares the cache with `hf` and Python's `huggingface_hub`: a model either of them downloaded
/// is found here, and the other way round. A model's file is at
/// `<root>/models--<owner>--<full name>-gguf/snapshots/<commit>/<full name>-Q8_0.gguf`, a
/// symlink into the repository's `blobs/`, where `<commit>` is the commit the model is pinned to;
/// a custom model's at `<root>/models--<owner>--<repo>/snapshots/<commit>/<file>`.
/// Several processes can pull and remove at once: they take turns through lock files in
/// `<root>/.locks/`.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Hub {
  root: PathBuf,
  /// The environment variable that set `root`, if any.
  from: Option<&'static str>,
  /// Whether `pull` prepares models for the Neural Engine.
  prepare: bool,
}

impl Default for Hub {
  fn default() -> Self {
    Self::new()
  }
}

impl Hub {
  /// The cache that `hf` and Python's `huggingface_hub` use: `$HF_HUB_CACHE`, else the legacy
  /// `$HUGGINGFACE_HUB_CACHE`, else `$HF_HOME/hub`, else `$XDG_CACHE_HOME/huggingface/hub`, else
  /// `~/.cache/huggingface/hub` (the home folder from `$HOME`, else `$USERPROFILE`). Empty
  /// variables count as unset.
  pub fn new() -> Self {
    Self::from_env(|k| std::env::var_os(k).filter(|v| !v.is_empty()))
  }

  /// A cache in a folder of your own, such as your app's data folder. It is created on the first
  /// pull.
  pub fn at(root: impl Into<PathBuf>) -> Self {
    Self { root: root.into(), from: None, prepare: true }
  }

  /// Whether [`pull`](Self::pull) also [prepares](crate::Model::prepare) the models that run on
  /// the Neural Engine ([`neural_engine`](ModelInfo::neural_engine)) for it after the download (the
  /// default) or only downloads. Preparing compiles in the calling process, with a peak of about
  /// the model's size and Core ML state that stays, and warms the Neural Engine for this program
  /// only: an app that loads models in another process (a helper, the same executable started
  /// again) downloads with `prepare(false)` and calls `Model::prepare` there.
  ///
  /// ```no_run
  /// use std::ops::ControlFlow;
  ///
  /// let hub = wavo::hub::Hub::new().prepare(false);
  /// let path = hub.pull("parakeet-v3", |_| ControlFlow::Continue(()))?;
  /// // Later, in the process that transcribes:
  /// wavo::Model::prepare(&path, |_| ControlFlow::Continue(()))?;
  /// # Ok::<(), wavo::Error>(())
  /// ```
  pub fn prepare(mut self, prepare: bool) -> Self {
    self.prepare = prepare;
    self
  }

  /// The cache folder.
  pub fn root(&self) -> &Path {
    &self.root
  }

  /// The downloaded file of a model by any name [`lookup`](Self::lookup) takes: the file of the
  /// commit the model is pinned to, in that commit's snapshot or, with the same content, in
  /// another one. A file of another revision, such as a newer one `hf download` fetched, doesn't
  /// count for a model of [`MODELS`]; a custom model is the newest revision of its file in the
  /// cache. Never uses the network.
  ///
  /// `None` when the model isn't downloaded, or `name` names no model.
  pub fn find(&self, name: &str) -> Option<PathBuf> {
    self.find_file(&self.lookup(name).ok()?.pin())
  }

  /// The model a name or link stands for: one of [`MODELS`] by short or full name, else a
  /// [custom model](Self::inspect) in this cache by `<owner>/<repo>/<file>` or its link, or by
  /// `<owner>/<repo>` or its link while the cache has one model of that repository. A link of the
  /// default branch (`main`) gives the newest revision in the cache, one of a commit that
  /// commit's; a link of another branch, a tag or a short commit gives none, as only the Hub knows
  /// its commit: [`pull`](Self::pull) asks it. A link to a built-in model's repository is that
  /// model. Never uses the network: a custom model's header is read from the cache, once per
  /// process.
  ///
  /// Unlike [`lookup`](fn@lookup), which knows [`MODELS`] only, it finds the custom models an app
  /// stored by name.
  ///
  /// # Errors
  ///
  /// - [`Error::UnknownModel`]: neither a name of [`MODELS`] nor a link.
  /// - [`Error::Io`] of kind [`NotFound`](std::io::ErrorKind::NotFound): a custom model that isn't
  ///   in the cache (`<name> is not in <root>`), or a link of a revision only the Hub resolves:
  ///   [`pull`](Self::pull) it.
  /// - [`Error::Model`]: the cache has the file, and it is not a model wavo runs.
  /// - [`Error::Hub`]: `<owner>/<repo>`, and the cache has several models of it.
  ///
  /// # Examples
  ///
  /// ```
  /// use std::io::ErrorKind;
  /// use wavo::{Error, hub::Hub};
  ///
  /// let hub = Hub::at("/no/such/cache");
  /// assert_eq!(hub.lookup("gigaam-v4-e2e-rnnt")?.name, "gigaam-v4");
  /// let custom = hub.lookup("alesha-pro/GigaAM-Dev-GGUF/GigaAM-Dev-Q8_0.gguf").unwrap_err();
  /// assert!(matches!(custom, Error::Io(e) if e.kind() == ErrorKind::NotFound));
  /// # Ok::<(), wavo::Error>(())
  /// ```
  pub fn lookup(&self, name: &str) -> Result<&'static ModelInfo> {
    let err = match lookup(name) {
      Ok(m) => return Ok(m),
      Err(e) => e,
    };
    let Some(l) = link::parse(name) else { return Err(err) };
    match custom::built_in(&l) {
      Some(m) => Ok(m),
      None => self.cached_model(&l, name),
    }
  }

  /// The GGUF files a Hugging Face link points at, each with the model wavo makes of it or why it
  /// doesn't run it, read before anything is downloaded: what [`pull`](Self::pull) and
  /// [`pull_model`](Self::pull_model) would get. For an app's "add a model" dialog.
  ///
  /// `link` is `https://huggingface.co/<owner>/<repo>` (also `hf.co/...`, with or without the
  /// scheme), with `/tree/<rev>` for a branch, tag or commit, or `/blob/<rev>/<file>` or
  /// `/resolve/<rev>/<file>` for one `.gguf` file; or `<owner>/<repo>` and
  /// `<owner>/<repo>/<file>`, of the default branch. A name of [`MODELS`], or a link to a built-in
  /// model's repository, gives that model without the network.
  ///
  /// Otherwise it uses the network: one request to the Hub's API pins the revision to its commit
  /// and lists the repository's `.gguf` files with their sizes and SHA-256; then, per file, the
  /// HEAD request [`pull`](Self::pull) sends and Range requests for its header, as many bytes as
  /// its metadata and tensor list take (256 KiB to a few MiB, at most 64 MiB). The header gets
  /// every check of [`Model::load`](crate::Model::load) but those of the tensors' bytes: its
  /// metadata, and each tensor's name, shape and type. A file of another architecture, such as an
  /// LLM, fails as soon as its first bytes arrive. `$HF_TOKEN` goes with the Hub's requests, as
  /// with `pull`. Nothing is retried.
  ///
  /// A model it returns is the file at that commit, which [`pull_model`](Self::pull_model)
  /// downloads, whatever is uploaded meanwhile. Its name, `<owner>/<repo>/<file>`, then finds it
  /// in the cache.
  ///
  /// # Errors
  ///
  /// - [`Error::UnknownModel`]: neither a name of [`MODELS`] nor a link.
  /// - [`Error::Hub`]: the Hub refused the repository (no such one, or a private or gated one
  ///   without a token with access, as the message says), it has no such revision or file, or no
  ///   `.gguf` file.
  /// - [`Error::Http`]: the Hub could not be reached within 15 s, answered with another error
  ///   status (429: rate limited), or a header read broke off.
  ///
  /// A file wavo doesn't run is no error: its [`Found::model`] says why.
  ///
  /// # Examples
  ///
  /// ```no_run
  /// use std::ops::ControlFlow;
  ///
  /// let hub = wavo::hub::Hub::new();
  /// for found in hub.inspect("https://huggingface.co/alesha-pro/GigaAM-Dev-GGUF")? {
  ///   match found.model {
  ///     Ok(m) => {
  ///       println!("{}: {} {}, {}", found.file, m.family, m.variant(), m.languages);
  ///       hub.pull_model(m, |_| ControlFlow::Continue(()))?;
  ///     }
  ///     Err(e) => println!("{}: {e}", found.file),
  ///   }
  /// }
  /// # Ok::<(), wavo::Error>(())
  /// ```
  pub fn inspect(&self, link: &str) -> Result<Vec<Found>> {
    let built_in = |m: &'static ModelInfo| {
      let (repo, commit, file, size) = (m.repo(), m.commit.into(), m.file(), m.size);
      Ok(vec![Found { repo, commit, file, size, model: Ok(m) }])
    };
    if let Ok(m) = lookup(link) {
      return built_in(m);
    }
    let Some(l) = link::parse(link) else { return Err(lookup(link).unwrap_err()) };
    if let Some(m) = custom::built_in(&l) {
      return built_in(m);
    }

    let remote = remote::Remote::new();
    let (repo, commit, mut files) = remote.files(&l.repo, l.rev.as_deref())?;
    let at = l.rev.as_deref().unwrap_or("its default branch");
    if let Some(file) = &l.file {
      files.retain(|f| f.file == *file);
      if files.is_empty() {
        return Err(Error::Hub(format!("{repo} has no {file} at {at}")));
      }
    }
    if files.is_empty() {
      return Err(Error::Hub(format!("{repo} has no .gguf file at {at}")));
    }

    let mut found = Vec::new();
    for f in files {
      let model = match f.sha256 {
        None => Err(Error::Hub(format!("{}: not in Git LFS, so without a SHA-256", f.file))),
        Some(sha256) => {
          let (repo, file, commit) = (repo.clone(), f.file.clone(), commit.clone());
          let pin = Pin { repo, file, commit, sha256, size: f.size };
          match remote.header(&pin).and_then(crate::check) {
            Ok(facts) => Ok(custom::model(&pin, facts)),
            Err(e @ (Error::Http { .. } | Error::Io(_))) => return Err(e),
            Err(e) => Err(e),
          }
        }
      };
      let (repo, commit, file, size) = (repo.clone(), commit.clone(), f.file, f.size);
      found.push(Found { repo, commit, file, size, model });
    }
    Ok(found)
  }

  /// The model file a name or path stands for, such as a command line's MODEL argument. Never
  /// uses the network.
  ///
  /// An argument that ends in `.gguf` or has a path separator (`/` or `\`, on every system) is
  /// a path, returned as is when the file exists; else, when it is a link or
  /// `<owner>/<repo>[/<file>]`, the [custom model](Self::lookup) it names. Any other argument is
  /// a model's short or full name, never a file in the current folder: `parakeet-v3` is the
  /// downloaded file of that model even beside a file named `parakeet-v3`; pass `./parakeet-v3`
  /// for the file.
  ///
  /// # Errors
  ///
  /// - [`Error::Io`] of kind [`NotFound`](std::io::ErrorKind::NotFound): a path that is not a file
  ///   (`<path>: no such file`, with `, nor a model in <root>` when it could name a custom model),
  ///   or a model that isn't downloaded (`<name> is not in <root>`); [`pull`](Self::pull) it then.
  /// - [`Error::UnknownModel`]: a name that is not in [`MODELS`], with the closest name when it
  ///   looks like a typo.
  /// - [`Error::Model`], [`Error::Hub`]: as [`lookup`](Self::lookup) says.
  ///
  /// # Examples
  ///
  /// ```
  /// use std::io::ErrorKind;
  /// use wavo::{Error, hub::Hub};
  ///
  /// let hub = Hub::at("/no/such/cache");
  /// let missing = hub.resolve("gigaam-v3").unwrap_err();
  /// assert!(matches!(&missing, Error::Io(e) if e.kind() == ErrorKind::NotFound));
  /// assert!(matches!(hub.resolve("gigam-v3"), Err(Error::UnknownModel { .. })));
  /// assert!(matches!(hub.resolve("models/my.gguf"), Err(Error::Io(_))));
  /// ```
  pub fn resolve(&self, name_or_path: &str) -> Result<PathBuf> {
    let arg = name_or_path;
    if arg.ends_with(".gguf") || arg.contains(['/', '\\']) {
      let path = Path::new(arg);
      if path.is_file() {
        return Ok(path.into());
      }
      let Some(l) = link::parse(arg) else {
        return Err(not_found(format!("{arg}: no such file")));
      };
      let m = match self.lookup(arg) {
        // Its revision is why, not a mistyped path.
        Err(Error::Io(e)) if custom::moving(&l).is_some() => return Err(Error::Io(e)),
        Err(Error::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => {
          return Err(not_found(format!("{arg}: no such file, nor a model in {self}")));
        }
        m => m?,
      };
      return self
        .find_file(&m.pin())
        .ok_or_else(|| not_found(format!("{} is not in {self}", m.name)));
    }

    let m = lookup(arg)?;
    self.find(m.name).ok_or_else(|| not_found(format!("{} is not in {self}", m.name)))
  }

  /// The models downloaded to this cache, with their files: those of [`MODELS`] in its order,
  /// then the custom ones by name. A GGUF that isn't a model wavo runs, such as an LLM another
  /// program downloaded, isn't one, nor is a file of another revision of a built-in model. Never
  /// uses the network; a custom model's header is read once per process.
  ///
  /// ```
  /// assert!(wavo::hub::Hub::at("/no/such/cache").downloaded().is_empty());
  /// ```
  pub fn downloaded(&self) -> Vec<(&'static ModelInfo, PathBuf)> {
    let built_in = MODELS.iter().filter_map(|m| self.find(m.name).map(|path| (m, path)));
    built_in.chain(self.customs()).collect()
  }

  /// Downloads a model by any name [`lookup`](Self::lookup) takes or a link
  /// [`inspect`](Self::inspect) takes, unless the cache has its file already, and returns the
  /// path of its file. A link not in the cache is inspected first, and must give one model wavo
  /// runs: name the file of a repository with several. Then as [`pull_model`](Self::pull_model).
  ///
  /// # Errors
  ///
  /// Those of [`lookup`](Self::lookup), [`inspect`](Self::inspect) and
  /// [`pull_model`](Self::pull_model); [`Error::Hub`] for a link of no model wavo runs, or of
  /// several, which the message names.
  ///
  /// # Examples
  ///
  /// Print the percentage, and give up after 1 GB:
  ///
  /// ```no_run
  /// use std::ops::ControlFlow;
  ///
  /// let path = wavo::hub::Hub::new().pull("whisper-large-v3", |p| {
  ///   eprint!("\r{:3}%", p.done * 100 / p.total);
  ///   if p.done < 1_000_000_000 { ControlFlow::Continue(()) } else { ControlFlow::Break(()) }
  /// })?;
  /// # Ok::<(), wavo::Error>(())
  /// ```
  ///
  /// On a thread, with a cancel button: see
  /// [the crate docs](crate#download-on-a-thread-with-progress-and-cancel).
  pub fn pull(
    &self,
    name: &str,
    progress: impl FnMut(Progress<'_>) -> ControlFlow<()>,
  ) -> Result<PathBuf> {
    let m = match self.lookup(name) {
      Err(Error::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => self.only(name)?,
      m => m?,
    };
    self.pull_model(m, progress)
  }

  /// The one model wavo runs that a link gives, from the Hub.
  fn only(&self, link: &str) -> Result<&'static ModelInfo> {
    let mut found = self.inspect(link)?;
    let runs: Vec<&'static ModelInfo> =
      found.iter().filter_map(|f| f.model.as_ref().ok().copied()).collect();
    match runs[..] {
      [m] => Ok(m),
      [] if found.len() == 1 => found.remove(0).model,
      [] => {
        let why = found.iter().map(|f| format!("{}: {}", f.file, f.model.as_ref().unwrap_err()));
        Err(Error::Hub(format!(
          "{link} has no model wavo runs: {}",
          why.collect::<Vec<_>>().join("; ")
        )))
      }
      [m, ..] => {
        let n = runs.len();
        Err(Error::Hub(format!("{link} has {n} models: name one, such as {}", m.name)))
      }
    }
  }

  /// Downloads a model, one of [`MODELS`] or a custom one from [`inspect`](Self::inspect) or
  /// [`lookup`](Self::lookup), unless the cache has its file already, and returns the path of its
  /// file.
  ///
  /// The file is that of the commit the model is pinned to, never a newer upload: it goes into
  /// `snapshots/<commit>/`, and `refs/main` stays as it is, as with `huggingface_hub` downloading
  /// a commit. When the cache has the file, in that snapshot or with the same content in another
  /// one, nothing is downloaded and the network isn't used.
  ///
  /// It blocks until the file is complete: run it on a thread of your own. One HEAD request of
  /// `resolve/<commit>/<file>` checks that the Hub serves the pinned file, which then downloads
  /// into `blobs/<sha256>.incomplete`, resuming a part an earlier pull left there, and moves into
  /// place once complete and its SHA-256 is the pinned one. The HEAD carries `$HF_TOKEN` when it
  /// is set: the Hub's rate limit for an account is higher than for an IP. A try that fails on
  /// the network or with a 5xx, or a download that breaks off or receives nothing for 30 s, goes
  /// again up to [`RETRIES`] more times, and so does one the Hub rate-limits (HTTP 429), once the
  /// wait it asks for has passed: up to 5 minutes, its window. There is no limit on the time a
  /// whole download takes.
  ///
  /// Then, for Parakeet, GigaAM and Cohere Transcribe on a Mac with a Neural Engine, it
  /// [prepares](crate::Model::prepare) the file for it, which takes the longest the first time.
  /// Elsewhere, for the other families and with [`prepare(false)`](Self::prepare), this step is
  /// skipped. When preparing fails, `pull` still returns the path: the file runs on the GPU,
  /// `progress` gets the error ([`Progress::retrying`]), and the next pull prepares again.
  ///
  /// `progress` is called when the download starts, after every chunk it receives (often: throttle
  /// your own UI updates), before every retry and about every second while it waits for one
  /// ([`Progress::waiting`]), and as each step of preparing starts
  /// ([`Progress::preparing`]). Return [`ControlFlow::Break`] to cancel: a partial file stays for
  /// the next pull to resume. While preparing, `Break` cancels before the next step starts; a
  /// step that has started (the system's compile in `Load` takes the longest) runs to its end.
  ///
  /// # Errors
  ///
  /// - [`Error::Http`]: the Hub could not be reached within 15 s or answered with an error status,
  ///   or the download broke off or stalled more times than it retries.
  /// - [`Error::Hub`]: the Hub's answer lacks the expected headers or names another file than the
  ///   pinned one, or the file came out at the wrong size or SHA-256 (the part is deleted then).
  /// - [`Error::Cancelled`]: `progress` returned [`ControlFlow::Break`].
  /// - [`Error::Io`]: writing to the cache failed, for example on a full disk.
  pub fn pull_model(
    &self,
    model: &ModelInfo,
    mut progress: impl FnMut(Progress<'_>) -> ControlFlow<()>,
  ) -> Result<PathBuf> {
    // The repository lock, held from the download through preparing, as `remove` takes it: the
    // file stays while it is read.
    let (path, _repo) = self.pull_file(&model.pin(), &mut progress)?;
    if !self.prepare {
      return Ok(path);
    }

    let (size, mut last) = (std::fs::metadata(&path)?.len(), PrepareStep::Build);
    let prepared = crate::Model::prepare(&path, |step| {
      last = step;
      let (retrying, waiting) = (None, None);
      progress(Progress { done: size, total: size, retrying, waiting, preparing: Some(step) })
    });
    match prepared {
      Err(Error::Cancelled) => Err(Error::Cancelled),
      Err(e) => {
        let (retrying, waiting, preparing) = (Some(&e), None, Some(last));
        let _ = progress(Progress { done: size, total: size, retrying, waiting, preparing });
        Ok(path)
      }
      Ok(_) => Ok(path),
    }
  }

  /// Deletes a model by any name [`lookup`](Self::lookup) takes from the cache, along with what
  /// [`Model::prepare`](crate::Model::prepare) made for it, and returns the bytes freed; `None`
  /// when it wasn't downloaded. Other files in the model's repository folder stay; every revision
  /// of a custom model's file goes, whichever revision its link names.
  ///
  /// Newer `hf` versions keep a file's bytes in a store shared across repositories,
  /// `<root>/blobs/`. As with `hf cache rm`, such a file is deleted only once no other repository
  /// links to it, and counts as 0 bytes freed while one still does.
  ///
  /// It waits while another process pulls the same model.
  ///
  /// # Errors
  ///
  /// - [`Error::UnknownModel`], [`Error::Model`], [`Error::Hub`]: as [`lookup`](Self::lookup) says.
  /// - [`Error::Io`]: deleting failed.
  pub fn remove(&self, name: &str) -> Result<Option<u64>> {
    // Every revision of a custom model's file goes, so a link's revision, which only the Hub may
    // pin, picks none.
    let name = match link::parse(name) {
      Some(l) if l.rev.is_some() => [Some(l.repo), l.file].into_iter().flatten().collect(),
      _ => vec![name.to_string()],
    }
    .join("/");
    let m = match self.lookup(&name) {
      Err(Error::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
      m => m?,
    };
    self.remove_file(&m.repo(), &m.file())
  }
}

/// A GGUF file [`Hub::inspect`] found, with the model wavo makes of it.
#[derive(Debug)]
#[non_exhaustive]
pub struct Found {
  /// The repository, `<owner>/<repo>`, as the Hub spells it.
  pub repo: String,
  /// The commit the link's revision is at: the file's revision that a pull downloads.
  pub commit: String,
  /// The file's path in the repository, such as `GigaAM-Dev-Q8_0.gguf`.
  pub file: String,
  /// The file's size in bytes.
  pub size: u64,
  /// The model, for [`Hub::pull_model`]; or why wavo doesn't run the file: [`Error::Model`] with
  /// what [`Model::load`](crate::Model::load) would fail with (another architecture, a missing
  /// tensor or metadata key, a tensor of a type wavo doesn't read), or [`Error::Hub`] for a file
  /// outside Git LFS, whose download can't be checked.
  pub model: Result<&'static ModelInfo>,
}

/// An [`Error::Io`] of kind `NotFound`.
pub(super) fn not_found(what: String) -> Error {
  Error::Io(std::io::Error::new(std::io::ErrorKind::NotFound, what))
}

/// The root, with the environment variable that set it: `/data/hub (set by HF_HOME)`.
impl fmt::Display for Hub {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(f, "{}", self.root.display())?;
    self.from.map_or(Ok(()), |v| write!(f, " (set by {v})"))
  }
}

#[cfg(test)]
mod tests {
  use std::fs;

  use super::*;

  fn name(arg: &str) -> &'static str {
    lookup(arg).unwrap().name
  }

  fn error(arg: &str) -> String {
    lookup(arg).unwrap_err().to_string()
  }

  #[test]
  fn short_and_full_names() {
    assert_eq!(name("parakeet-v3"), "parakeet-v3");
    assert_eq!(name("parakeet-tdt-0.6b-v3"), "parakeet-v3");
    assert_eq!(name("gigaam-v3"), "gigaam-v3");
    assert_eq!(name("gigaam-v3-e2e-rnnt"), "gigaam-v3");
    assert_eq!(name("gigaam-v3-ctc"), "gigaam-v3-ctc");
    let m = lookup("gigaam-v3").unwrap();
    assert_eq!(m.repo(), "handy-computer/gigaam-v3-e2e-rnnt-gguf");
    assert_eq!(m.file(), "gigaam-v3-e2e-rnnt-Q8_0.gguf");
    assert_eq!(name("whisper-large-v3-turbo"), "whisper-turbo");
    let m = lookup("whisper-turbo").unwrap();
    assert_eq!(m.repo(), "handy-computer/whisper-large-v3-turbo-gguf");
    assert_eq!(m.file(), "whisper-large-v3-turbo-Q8_0.gguf");
    assert_eq!(name("Breeze-ASR-25"), "breeze-asr-25");
    let m = lookup("breeze-asr-25").unwrap();
    assert_eq!(m.repo(), "handy-computer/Breeze-ASR-25-gguf");
    assert_eq!(m.file(), "Breeze-ASR-25-Q8_0.gguf");
    assert_eq!(name("ivrit-whisper-large-v3-turbo"), "whisper-turbo-he");
    let m = lookup("whisper-turbo-he").unwrap();
    assert_eq!(m.repo(), "vladkens/ivrit-whisper-large-v3-turbo-gguf");
    assert_eq!(m.file(), "ivrit-whisper-large-v3-turbo-Q8_0.gguf");
    let m = lookup("parakeet-he").unwrap();
    assert_eq!(m.repo(), "vladkens/parakeet-tdt-0.6b-v3-he-gguf");
    assert_eq!(m.file(), "parakeet-tdt-0.6b-v3-he-Q8_0.gguf");
    assert_eq!(name("gigaam-multilingual-large-ctc"), "gigaam-multilingual");
    assert_eq!(name("parakeet-tdt-0.6b-v3-uk"), "parakeet-uk");
    let m = lookup("nemotron-diarization").unwrap();
    assert_eq!(m.repo(), "mudler/Nemotron-3-Diarization-GGUF");
    assert_eq!(m.file(), "nemotron-3-diarization-q8_0.gguf");
    let m = lookup("redimnet2-plus").unwrap();
    assert_eq!(m.repo(), "Soothsayer-CK/redimnet2-plus");
    assert_eq!(m.file(), "redimnet2-plus-F32.gguf");
    assert!(m.speaker_embedding());
    let m = lookup("moss-transcribe").unwrap();
    assert_eq!(m.repo(), "mudler/moss-transcribe.cpp-gguf");
    assert_eq!(m.file(), "moss-transcribe-q8_0.gguf");
    assert!(m.speakers() && m.hotwords() && !m.word_times());
    let m = lookup("gigaam-vad").unwrap();
    assert_eq!(m.repo(), "vladkens/gigaam-vad-gguf");
    assert_eq!(m.file(), "gigaam-vad-F16.gguf");
    let m = lookup("index-translate-2b").unwrap();
    assert_eq!(m.repo(), "IndexTeam/Index-Translate-2B-GGUF");
    assert_eq!(m.file(), "Index-Translate-2B.Q8_0.gguf");
    assert!(m.translation() && !m.neural_engine());
    let m = lookup("hy-mt3-1.8b").unwrap();
    assert_eq!(m.repo(), "tencent/Hy-MT3-1.8B-GGUF");
    assert_eq!(m.file(), "Hy-MT3-1.8B-Q8_0.gguf");
    assert!(m.translation() && !m.neural_engine());
    let m = lookup("qwen3-4b-translate").unwrap();
    assert_eq!(m.repo(), "unsloth/Qwen3-4B-Instruct-2507-GGUF");
    assert_eq!(m.file(), "Qwen3-4B-Instruct-2507-Q8_0.gguf");
    assert!(m.translation() && !m.neural_engine());
  }

  #[test]
  fn names_are_unambiguous() {
    for (i, a) in MODELS.iter().enumerate() {
      for b in &MODELS[i + 1..] {
        for n in [b.name, b.full_name] {
          assert!(a.name != n && a.full_name != n, "{} and {} share {n}", a.full_name, b.full_name);
        }
      }
    }
  }

  /// `tests/models.rs` checks the codes against the GGUFs; this, that they agree with `languages`.
  #[test]
  fn langs() {
    for m in MODELS {
      let codes = m.langs;
      assert_eq!(
        codes.is_empty(),
        m.diarization() || m.vad() || m.translation() || m.speaker_embedding(),
        "{}",
        m.name
      );
      for c in codes {
        let ok = (2..=3).contains(&c.len()) && c.bytes().all(|b| b.is_ascii_lowercase());
        assert!(ok, "{}: {c:?}", m.name);
      }
      let mut unique = codes.to_vec();
      unique.sort();
      unique.dedup();
      assert_eq!(unique.len(), codes.len(), "{}: a code twice", m.name);
      if let Ok(n) = m.languages.split(' ').next().unwrap().parse::<usize>() {
        assert_eq!(codes.len(), n, "{}: {}", m.name, m.languages);
      }
    }
  }

  #[test]
  fn catalog_fields() {
    for m in MODELS {
      let families = [
        "Parakeet",
        "GigaAM",
        "Whisper",
        "Moonshine",
        "Cohere",
        "Qwen3-ASR",
        "MOSS",
        "Sortformer",
        "Translation",
        "ReDimNet",
      ];
      assert!(families.contains(&m.family), "{}", m.name);
      assert!(!m.maker.is_empty() && !m.languages.is_empty(), "{}", m.name);
      let repo: Vec<&str> =
        m.card.strip_prefix("https://huggingface.co/").unwrap_or("").split('/').collect();
      assert!(repo.len() == 2 && !repo.contains(&""), "{}: {}", m.name, m.card);
      // The pin names folders in the cache: lowercase hex only, as the Hub writes them.
      assert!(cache::hex(m.commit, &[40]) && cache::hex(m.sha256, &[64]), "{}", m.name);
    }

    // `neural_engine` looks a program up by `arch`: a renamed family fails here.
    for (arch, _) in crate::NEURAL_ENGINE {
      assert!(MODELS.iter().any(|m| m.arch() == *arch), "{arch}");
    }

    assert!(lookup("gigaam-v3").unwrap().neural_engine());
    assert!(lookup("gigaam-v4").unwrap().neural_engine());
    assert!(lookup("cohere-v2-nano").unwrap().neural_engine());
    assert!(lookup("moss-transcribe").unwrap().neural_engine());
    assert!(!lookup("cohere-v2").unwrap().neural_engine());
    assert!(!lookup("moonshine-tiny").unwrap().neural_engine());
    assert!(!lookup("gigaam-vad").unwrap().neural_engine());
  }

  #[test]
  fn measured() {
    let m = lookup("gigaam-v3").unwrap();
    assert!(m.wer("ru").is_some_and(|x| x > 0.0 && x < 100.0));
    assert!(m.speed().is_some_and(|x| x > 1.0));
    assert_eq!(lookup("whisper-turbo").unwrap().speed(), Some(1.0));
    assert_eq!(m.wer("en"), None);
    assert_eq!(ModelInfo { name: "unmeasured", ..*m }.speed(), None);

    assert_eq!(best_for("no such code"), None);
    assert!(best_for("ru").is_some());
    for &(lang, _) in scores::WER.iter().flat_map(|x| x.1) {
      let best = best_for(lang).unwrap().wer(lang).unwrap();
      assert!(MODELS.iter().filter_map(|m| m.wer(lang)).all(|x| best <= x), "{lang}");
    }
  }

  /// `wer` and `speed` compare with `ModelInfo::name`, so a full name here would never match.
  #[test]
  fn score_tables_match() {
    let model = |name| MODELS.iter().find(|m| m.name == name);
    for &(name, langs) in scores::WER {
      for &(lang, _) in langs {
        assert!(model(name).is_some_and(|m| m.langs.contains(&lang)), "{name}: {lang}");
      }
    }

    for &(name, _) in scores::SPEED {
      assert!(model(name).is_some(), "{name}");
    }
  }

  #[test]
  fn resolve() {
    let hub = Hub::at("/nowhere");
    let error = |arg| hub.resolve(arg).unwrap_err().to_string();
    assert_eq!(error("gigaam-v3-e2e-rnnt"), "gigaam-v3 is not in /nowhere");
    assert_eq!(error("dir/m.gguf"), "dir/m.gguf: no such file");
    assert_eq!(error("m.gguf"), "m.gguf: no such file");
    assert_eq!(error(r"C:\models\x.GGUF"), r"C:\models\x.GGUF: no such file");
    assert!(error("gigam-v3").contains("did you mean gigaam-v3?"));
    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    assert_eq!(hub.resolve(file.to_str().unwrap()).unwrap(), file);
    // A bare name is a model's even when a file of that name is in the current folder.
    assert!(Path::new("Cargo.toml").is_file());
    assert!(matches!(hub.resolve("Cargo.toml"), Err(Error::UnknownModel { .. })));
    assert!(hub.downloaded().is_empty());
  }

  #[test]
  fn unknown_names() {
    assert!(error("parakeet3").contains("did you mean parakeet-v3?"));
    assert!(error("gigam-v3").contains("did you mean gigaam-v3?"));
    assert!(error("parakeet-tdt-06b-v3").contains("did you mean parakeet-tdt-0.6b-v3?"));
    let e = error("whisper");
    assert!(e.starts_with("unknown model \"whisper\". Known models: parakeet-v3, "), "{e}");
    assert_eq!(distance("kitten", "sitting"), 3);
    assert_eq!(distance("", "abc"), 3);
    let hub = Hub::at("/nowhere");
    assert_eq!(hub.find("whisper"), None);
    assert!(matches!(hub.remove("whisper"), Err(Error::UnknownModel { .. })));
  }

  /// Every other list of the models names exactly `MODELS`: the model table of the crate docs (in
  /// order) and the tests in `tests/models.rs`.
  #[test]
  fn model_lists_match() {
    let read = |path: &str| fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join(path));
    let row = |m: &ModelInfo| {
      let output =
        match (m.diarization(), m.vad(), m.translation(), m.speaker_embedding(), m.punctuated) {
          (true, ..) => "speaker turns",
          (_, true, ..) => "speech segments",
          (_, _, true, ..) => "text translation",
          (_, _, _, true, _) => "speaker embeddings",
          (.., true) => "cased, punctuated",
          _ => "lowercase, no punctuation",
        };
      let size = match m.size {
        ..10_000_000 => format!("{:.2} MB", m.size as f64 / 1e6),
        _ => format!("{:.2} GB", m.size as f64 / 1e9),
      };
      format!("{size} | {} | {output} |", m.languages)
    };

    let docs: Vec<&str> =
      (include_str!("../lib.rs").lines()).filter_map(|l| l.strip_prefix("//! | `")).collect();
    let expected: Vec<String> =
      MODELS.iter().map(|m| format!("{}` | `{}` | {}", m.name, m.full_name, row(m))).collect();
    assert_eq!(docs, expected, "model table in src/lib.rs");

    // The published crate lacks the file: this check runs in the repository only.
    let tests = match read("tests/models.rs") {
      Ok(tests) => tests,
      Err(e) if e.kind() == std::io::ErrorKind::NotFound => return,
      Err(e) => panic!("tests/models.rs: {e}"),
    };

    let mut full: Vec<&str> = MODELS
      .iter()
      .filter(|m| !m.translation() && !m.speaker_embedding())
      .map(|m| m.full_name)
      .collect();
    full.sort();
    let mut tested: Vec<&str> = (tests.lines())
      .filter_map(|l| l.trim_start().strip_prefix("check(\"")?.split('"').next())
      .collect();
    tested.sort();
    assert_eq!(tested, full, "tests in tests/models.rs");
  }
}
