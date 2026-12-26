// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// The hub links resolve to the module with the `hub` feature and to docs.rs without it; with the
// feature they name what rustdoc would find anyway, hence the allow.
#![allow(rustdoc::redundant_explicit_links)]
#![cfg_attr(
  feature = "hub",
  doc = "[hub-mod]: crate::hub\n[hub-models]: crate::hub::MODELS\n[hub-hub]: crate::hub::Hub\n[hub-pull]: crate::hub::Hub::pull\n[hub-inspect]: crate::hub::Hub::inspect"
)]
#![cfg_attr(
  not(feature = "hub"),
  doc = "[hub-mod]: https://docs.rs/wavo/latest/wavo/hub/\n[hub-models]: https://docs.rs/wavo/latest/wavo/hub/static.MODELS.html\n[hub-hub]: https://docs.rs/wavo/latest/wavo/hub/struct.Hub.html\n[hub-pull]: https://docs.rs/wavo/latest/wavo/hub/struct.Hub.html#method.pull\n[hub-inspect]: https://docs.rs/wavo/latest/wavo/hub/struct.Hub.html#method.inspect"
)]
//! Speech-to-text on the GPU or a Mac's Neural Engine, in pure Rust.
//!
//! wavo runs the open ASR models that [transcribe.cpp] publishes as GGUF files on Hugging Face:
//! NVIDIA's Parakeet, Sber's GigaAM, OpenAI's Whisper, Useful Sensors' Moonshine, Cohere
//! Transcribe and Alibaba's Qwen3-ASR, with the same text and timestamps as transcribe.cpp, and
//! NVIDIA's Nemotron 3 Diarization, which tells who speaks when ([below](#speakers)). The encoder
//! runs on the GPU through wgpu (Metal on Apple Silicon, Vulkan on Linux and Windows, DX12 on
//! Windows without a Vulkan driver) with wavo's own kernels, on the CPU with its own SIMD kernels,
//! or for Parakeet, GigaAM and Cohere Transcribe 2 nano on the Neural Engine of an Apple Silicon
//! Mac through Core ML ([below](#neural-engine)); the audio frontend runs on the CPU, and so does
//! the decoder except Whisper's, Moonshine's, Cohere Transcribe's and Qwen3-ASR's on the GPU. It
//! builds with a plain `cargo build`: no C++ toolchain, Python or ONNX Runtime.
//!
//! [transcribe.cpp]: https://github.com/handy-computer/transcribe.cpp
//!
//! # Features
//!
//! - `cli` (default): the `wavo` command-line tool. Leave it out when you use wavo as a library:
//!   `cargo add wavo --no-default-features`.
//! - `hub`: the [`hub`][hub-mod] module, which downloads and manages models in the Hugging Face
//!   cache. It adds an HTTP client (`ureq` with rustls, whose `ring` compiles some C); without it
//!   the library is pure Rust and never uses the network.
//!
//! # Models
//!
//! [`Model::load`] takes the Q8_0 GGUF file of one of these models, [`Vad::load`] that of
//! `gigaam-vad`, a voice activity detector ([Long audio](#long-audio)). With the `hub` feature,
//! [`hub::MODELS`][hub-models] lists them, and [`hub::Hub`][hub-hub] downloads them by short or
//! full name.
//!
//! | Name | Full name | Size | Languages | Output |
//! |---|---|---|---|---|
//! | `parakeet-v3` | `parakeet-tdt-0.6b-v3` | 0.74 GB | 25 European languages | cased, punctuated |
//! | `parakeet-v2` | `parakeet-tdt-0.6b-v2` | 0.73 GB | English | cased, punctuated |
//! | `parakeet-ultra` | `parakeet-ultra` | 0.74 GB | 25 European languages | cased, punctuated |
//! | `parakeet-he` | `parakeet-tdt-0.6b-v3-he` | 0.74 GB | Hebrew | cased, punctuated |
//! | `parakeet-uk` | `parakeet-tdt-0.6b-v3-uk` | 0.74 GB | Ukrainian and English | cased, punctuated |
//! | `gigaam-v3` | `gigaam-v3-e2e-rnnt` | 0.27 GB | Russian | cased, punctuated |
//! | `gigaam-v3-e2e-ctc` | `gigaam-v3-e2e-ctc` | 0.27 GB | Russian | cased, punctuated |
//! | `gigaam-v3-rnnt` | `gigaam-v3-rnnt` | 0.27 GB | Russian | lowercase, no punctuation |
//! | `gigaam-v3-ctc` | `gigaam-v3-ctc` | 0.27 GB | Russian | lowercase, no punctuation |
//! | `gigaam-v4` | `gigaam-v4-e2e-rnnt` | 0.26 GB | Russian and English | cased, punctuated |
//! | `gigaam-multilingual` | `gigaam-multilingual-large-ctc` | 0.71 GB | Russian, English, Kazakh, Kyrgyz and Uzbek | lowercase, no punctuation |
//! | `gigaam-multilingual-v2` | `gigaam-multilingual-v2-e2e-rnnt` | 0.83 GB | 21 languages | cased, punctuated |
//! | `whisper-turbo` | `whisper-large-v3-turbo` | 0.89 GB | 100 languages | cased, punctuated |
//! | `whisper-turbo-he` | `ivrit-whisper-large-v3-turbo` | 0.89 GB | Hebrew | cased, punctuated |
//! | `whisper-tiny` | `whisper-tiny` | 0.05 GB | 99 languages | cased, punctuated |
//! | `whisper-base` | `whisper-base` | 0.08 GB | 99 languages | cased, punctuated |
//! | `whisper-small` | `whisper-small` | 0.27 GB | 99 languages | cased, punctuated |
//! | `whisper-medium` | `whisper-medium` | 0.83 GB | 99 languages | cased, punctuated |
//! | `whisper-large-v3` | `whisper-large-v3` | 1.67 GB | 100 languages | cased, punctuated |
//! | `whisper-tiny.en` | `whisper-tiny.en` | 0.05 GB | English | cased, punctuated |
//! | `whisper-base.en` | `whisper-base.en` | 0.08 GB | English | cased, punctuated |
//! | `whisper-small.en` | `whisper-small.en` | 0.27 GB | English | cased, punctuated |
//! | `whisper-medium.en` | `whisper-medium.en` | 0.83 GB | English | cased, punctuated |
//! | `whisper-large` | `whisper-large` | 1.67 GB | 99 languages | cased, punctuated |
//! | `whisper-large-v2` | `whisper-large-v2` | 1.67 GB | 99 languages | cased, punctuated |
//! | `breeze-asr-25` | `Breeze-ASR-25` | 1.67 GB | Taiwanese Mandarin and English | cased, punctuated |
//! | `moonshine-tiny` | `moonshine-tiny` | 0.04 GB | English | cased, punctuated |
//! | `moonshine-base` | `moonshine-base` | 0.08 GB | English | cased, punctuated |
//! | `cohere-v2-nano` | `cohere-transcribe-2.0-nano` | 0.53 GB | 14 languages | cased, punctuated |
//! | `cohere-v2` | `cohere-transcribe-2.0` | 2.35 GB | 14 languages | cased, punctuated |
//! | `qwen3-asr-0.6b` | `Qwen3-ASR-0.6B` | 0.85 GB | 30 languages | cased, punctuated |
//! | `qwen3-asr-1.7b` | `Qwen3-ASR-1.7B` | 2.19 GB | 30 languages | cased, punctuated |
//! | `moss-transcribe` | `moss-transcribe` | 0.99 GB | 32 languages | cased, punctuated |
//! | `canary-1b-v2` | `canary-1b-v2` | 1.14 GB | 25 European languages | cased, punctuated |
//! | `index-translate-2b` | `Index-Translate-2B` | 2.08 GB | multilingual text translation | text translation |
//! | `hy-mt3-1.8b` | `Hy-MT3-1.8B` | 1.91 GB | multilingual text translation | text translation |
//! | `qwen3-4b-translate` | `Qwen3-4B-Instruct-2507` | 4.28 GB | multilingual text translation | text translation |
//! | `gigaam-vad` | `gigaam-vad` | 2.91 MB | any language | speech segments |
//! | `nemotron-diarization` | `Nemotron-3-Diarization` | 0.11 GB | any language | speaker turns |
//! | `redimnet2-plus` | `redimnet2-plus` | 0.05 GB | any language | speaker embeddings |
//!
//! A model `<full name>` lives in the Hugging Face repository `<owner>/<full name>-gguf` as
//! `<full name>-Q8_0.gguf`. The owner is `handy-computer`, transcribe.cpp's account, except for the
//! Hebrew models, the Ukrainian Parakeet and GigaAM Multilingual: transcribe.cpp doesn't publish
//! them, so their conversions are under `vladkens`; and for the diarization model, published by
//! parakeet.cpp's author as `mudler/Nemotron-3-Diarization-GGUF` with a lowercase file name. The
//! voice activity detector is F16, `vladkens/gigaam-vad-gguf`'s `gigaam-vad-F16.gguf`.
//!
//! `Model::load` takes any other GGUF of these families as well, such as a fine-tune or another
//! quantization (F32, F16 or Q8_0 tensors), when its metadata and tensors are those the family's
//! loader reads. With the `hub` feature, [`Hub::inspect`][hub-inspect] tells from a Hugging Face
//! link whether a file is one, reading its header alone, and `Hub` downloads and manages it as a
//! custom model, beside the built-in ones.
//!
//! # Transcribe
//!
//! [`Model::transcribe`] takes 16 kHz mono samples as `f32` in [-1, 1], and returns the text and
//! its tokens with start times in milliseconds:
//!
//! ```no_run
//! # fn main() -> wavo::Result<()> {
//! let model = wavo::Model::load("parakeet-tdt-0.6b-v3-Q8_0.gguf")?;
//! let pcm = vec![0.0f32; 16_000]; // one second of silence: 16 kHz mono in [-1, 1]
//! let transcript = model.transcribe(&pcm)?;
//!
//! println!("{}", transcript.text);
//!
//! for token in &transcript.tokens {
//!   println!("{:>6} ms  {}", token.start_ms, token.piece);
//! }
//! # Ok(())
//! # }
//! ```
//!
//! [`Transcript::words`] cuts the text into words with their start and end times, as fine as the
//! model's token times.
//!
//! [`Model::transcribe_with`] takes [`Options`] as well: the language of the speech, for Whisper,
//! Cohere Transcribe and Qwen3-ASR to transcribe instead of detecting one, hotwords, names and
//! jargon for Parakeet and GigaAM's RNN-T models to write as they are spelled, and for Cohere
//! Transcribe a clean transcript, without fillers and false starts. Both run the audio through the
//! model as it is, in one pass: for recordings longer than the model's window, see [Long
//! audio](#long-audio).
//!
//! Load a model once and call `transcribe` as often as needed; loading takes about 0.1–0.2 s on
//! an Apple M2. [`Model::device`] names the GPU and API it runs on, for a log line or a settings
//! screen, [`devices`] lists the GPUs before any model is loaded, and [`Backend::GpuAt`] loads on
//! one of them.
//!
//! # Long audio
//!
//! Models are trained on pieces of up to [`Model::max_audio_ms`]: 25 s for GigaAM, 30 s for
//! Whisper and Moonshine, 35 s for Cohere Transcribe. Past that, `transcribe` loses accuracy, and
//! GigaAM and Moonshine return [`Error::AudioTooLong`] past 1.5 times it; Whisper runs its own
//! 30 s windows, Cohere Transcribe cuts its own 35 s pieces at their quietest 100 ms, Parakeet
//! takes any length in one pass and Qwen3-ASR up to 83 minutes; on the Neural Engine, `transcribe`
//! splits audio past its fixed 15 s window at pauses itself. [`Model::transcribe_long`] takes audio
//! of any length: it cuts it at its quietest moments with [`split`] into pieces of up to the
//! model's window (60 s for Parakeet and Qwen3-ASR, or [`Options::window_ms`]), transcribes each,
//! and joins the transcripts with token times from the start of the audio. After each piece it
//! passes a [`Piece`] to a callback, which can show progress or the text so far, and cancel the
//! rest by returning [`ControlFlow::Break`]:
//!
//! ```no_run
//! # fn main() -> wavo::Result<()> {
//! use std::ops::ControlFlow;
//!
//! let model = wavo::Model::load("gigaam-v3-e2e-rnnt-Q8_0.gguf")?;
//! let pcm = vec![0.0f32; 16_000 * 600]; // ten minutes
//! let transcript = model.transcribe_long(&pcm, &wavo::Options::default(), |piece| {
//!   eprintln!("{}/{}: {}", piece.index + 1, piece.count, piece.transcript.text);
//!   ControlFlow::Continue(())
//! })?;
//! # Ok(())
//! # }
//! ```
//!
//! In meetings and other recordings with long pauses or noise between the speech, models drop or
//! make up words around the pauses. [`Vad::load`] takes the GGUF of `gigaam-vad`, GigaAM's voice
//! activity detector; with it in [`Options::vad`], `transcribe_long` transcribes only the speech
//! it finds ([`Vad::speech`]), as GigaAM cuts long audio. Short audio for dictation needs none:
//! `transcribe` and `transcribe_with` don't use it.
//!
//! # Speakers
//!
//! [`Diarizer::load`] takes the GGUF of `nemotron-diarization`, NVIDIA's Nemotron 3 Diarization, a
//! speaker diarization model: [`Diarizer::diarize`] tells who speaks when in audio of any length,
//! as [`Turn`]s of up to 8 speakers numbered in the order they first talk, on the GPU or the CPU.
//! [`Transcript::utterances`] then gives each word of a transcript of the same audio its speaker:
//!
//! ```no_run
//! # fn main() -> wavo::Result<()> {
//! let model = wavo::Model::load("parakeet-tdt-0.6b-v3-Q8_0.gguf")?;
//! let diarizer = wavo::Diarizer::load("nemotron-3-diarization-q8_0.gguf")?;
//! let pcm = vec![0.0f32; 16_000 * 60]; // a minute
//! let turns = diarizer.diarize(&pcm)?;
//! let transcript = model.transcribe_long(&pcm, &wavo::Options::default(), |_| {
//!   std::ops::ControlFlow::Continue(())
//! })?;
//! for u in transcript.utterances(&turns) {
//!   println!("{:>6} ms  Speaker {}: {}", u.start_ms, u.speaker.map_or(0, |s| s + 1), u.text);
//! }
//! # Ok(())
//! # }
//! ```
//!
//! # Download a model
//!
//! With `cargo add wavo --no-default-features --features hub`, [`hub::Hub`][hub-hub] finds a model
//! in the Hugging Face cache that `hf` and `huggingface_hub` share, and downloads it when missing:
//!
//! ```no_run
//! # #[cfg(feature = "hub")]
//! # fn main() -> wavo::Result<()> {
//! use std::ops::ControlFlow;
//!
//! let hub = wavo::hub::Hub::new(); // or Hub::at(dir) for a folder of your app's own
//! let path = match hub.find("gigaam-v3") {
//!   Some(path) => path, // no network
//!   None => hub.pull("gigaam-v3", |_| ControlFlow::Continue(()))?,
//! };
//!
//! let model = wavo::Model::load(path)?;
//! # Ok(())
//! # }
//! # #[cfg(not(feature = "hub"))]
//! # fn main() {}
//! ```
//!
//! # Download on a thread, with progress and cancel
//!
//! [`Hub::pull`][hub-pull] blocks until the file is complete, and the library starts no
//! threads of its own: run it on a thread, with [`std::thread::spawn`] as here, or with tokio's
//! `spawn_blocking`. Its callback sees the bytes done and the total, and returns
//! [`ControlFlow::Break`](std::ops::ControlFlow::Break) to cancel; the partial file stays in the
//! cache, and the next pull resumes it.
//!
//! ```no_run
//! # #[cfg(feature = "hub")]
//! # fn main() {
//! use std::ops::ControlFlow;
//! use std::sync::Arc;
//! use std::sync::atomic::{AtomicBool, Ordering};
//!
//! let cancel = Arc::new(AtomicBool::new(false));
//! let stop = Arc::clone(&cancel);
//! let download = std::thread::spawn(move || {
//!   wavo::hub::Hub::new().pull("parakeet-ultra", |p| {
//!     if let Some(e) = p.retrying {
//!       eprintln!("\nretrying after: {e}");
//!     }
//!     eprint!("\r{} / {} MB", p.done / 1_000_000, p.total / 1_000_000);
//!     if stop.load(Ordering::Relaxed) { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }
//!   })
//! });
//! // A cancel button elsewhere runs: cancel.store(true, Ordering::Relaxed);
//! match download.join().unwrap() {
//!   Ok(path) => println!("\ndownloaded {}", path.display()),
//!   Err(wavo::Error::Cancelled) => println!("\ncancelled; the next pull resumes"),
//!   Err(e) => eprintln!("\ndownload failed: {e}"),
//! }
//! # }
//! # #[cfg(not(feature = "hub"))]
//! # fn main() {}
//! ```
//!
//! # Neural Engine
//!
//! On an Apple Silicon Mac with macOS 15 or later, the encoders of Parakeet, GigaAM and Cohere
//! Transcribe 2 nano also run on the Neural Engine (Cohere's decoder on the GPU): on an M1 a call
//! over 11 s of audio takes 52–70 ms there against 170–250 ms on the GPU. Cohere Transcribe 2 nano
//! loads there in about twice the GPU's time (0.1 s on an M2) and transcribes an hour 1.3× faster
//! with 40% less energy. The model needs preparing once, which writes its encoder as a Core ML
//! program and has the system compile it (15–30 s, and as much disk as the GGUF):
//! [`Hub::pull`][hub-pull] does it after the download, and [`Model::prepare`] does it for a file
//! you manage. The system keeps its Neural Engine compile per program, so each program prepares for
//! itself: in a program that prepared before, `prepare` returns at once; in another one, such as
//! yours after `wavo pull`, it reuses the compiled model and loads it once for 10–30 s. A new build
//! of the program or of macOS counts as a new program, and when the system drops its cache on its
//! own, for example to free disk space, the next load takes that long once. [`Model::load`] then
//! runs the model on the Neural Engine, and on the GPU in a program that hasn't prepared it;
//! [`Model::load_with`] picks a [`Backend`], and [`Model::device`] tells which one runs.
//!
//! ```no_run
//! # fn main() -> wavo::Result<()> {
//! use std::ops::ControlFlow;
//!
//! let path = "parakeet-tdt-0.6b-v3-Q8_0.gguf";
//! wavo::Model::prepare(path, |step| {
//!   eprintln!("preparing for the Neural Engine: {step:?}");
//!   ControlFlow::Continue(())
//! })?; // `false` without a Neural Engine: the model runs on the GPU
//! let model = wavo::Model::load(path)?;
//! println!("on {}, pieces of up to {:?} ms", model.device(), model.max_audio_ms());
//! # Ok(())
//! # }
//! ```
//!
//! The Neural Engine runs a fixed 15 s window in F16 with 8-bit weights: shorter audio is padded,
//! longer audio split at pauses. Its text is close to the GPU's, not equal, and the same on every
//! run: where a model is torn between two words (a name, an ending, how a number is written), F16
//! tips it either way, to the right word as often as to the wrong one. On FLEURS clips of up to
//! 15 s it makes as many errors as the GPU, also with case and punctuation counted (Parakeet v3
//! 5.09 wrong words per 100 on both over 9 languages, GigaAM v3 4.14 against 4.11 in Russian,
//! Cohere Transcribe 2 nano 5.35 against 5.33 over 14 languages), though up to 6% of the clips
//! differ in a word. Past 15 s its pieces cost up to one wrong word per 100 more than the GPU's
//! longer windows (Parakeet v3 6.68 against 5.62 in English, GigaAM v3 6.06 against 5.81 in
//! Russian), up to two for Cohere Transcribe 2 nano, whose own pieces are 35 s (10.45 against 8.27
//! in Vietnamese). A few tokens start one or two encoder frames apart. The GPU stays
//! the exact path.
//!
//! # Left to the caller
//!
//! - **Decoding and resampling.** `transcribe` takes 16 kHz mono `f32` only. Decode other formats,
//!   downmix to mono and resample yourself; the `wavo` CLI uses `symphonia` and `rubato`.
//! - **Streaming, and voice activity detection outside long audio.** `transcribe` takes whole
//!   recordings or the pieces your own VAD cuts; only `transcribe_long` cuts by a [`Vad`] ([Long
//!   audio](#long-audio)).
#![cfg_attr(docsrs, feature(doc_cfg))]
#![warn(missing_docs)]

mod ane;
mod canary;
mod canary_qwen;
mod cohere;
mod conformer;
mod cpu;
mod dbs_tiger;
mod error;
mod fft;
mod gguf;
mod gigaam;
mod gpu;
mod hotwords;
#[cfg(feature = "hub")]
#[cfg_attr(docsrs, doc(cfg(feature = "hub")))]
pub mod hub;
mod lanes;
mod meta;
mod moonshine;
mod moss;
mod parakeet;
#[cfg(all(test, feature = "hub"))]
mod q4_fixture;
#[cfg(all(test, feature = "hub"))]
mod q5_fixture;
mod qwen3;
mod redimnet;
mod sentencepiece;
#[cfg(test)]
mod shader_checks;
mod sortformer;
mod speakers;
mod split;
mod text;
mod transformer;
mod translate;
mod vad;
mod voice_match;
mod whisper;
mod words;

use std::borrow::Cow;
use std::ops::{ControlFlow, Range};
use std::path::Path;
use std::sync::Arc;

use ane::{ComputeTarget, Target};
use error::bail;
pub use error::{Error, Result};
#[doc(hidden)]
pub use gguf::{ModelHeader, model_header};
pub use gpu::{
  Api, Device, DeviceKind, KernelId, KernelRejection, Kernels, ProbeFloat, RejectionReason,
  SubgroupLayout,
};
#[doc(hidden)]
pub use meta::{
  Arch, FamilyMeta, LanguageHint, ModelRole, Timing, by_arch as arch_meta, by_family as family_meta,
};
#[doc(hidden)]
pub use redimnet::SpanReservoir;
/// Embedding dimension emitted by [`SpeakerEmbedder`], for `wavo serve` request validation.
/// Not part of wavo's public API.
#[doc(hidden)]
pub const _SPEAKER_EMB_DIM: usize = redimnet::EMB_DIM;
pub use redimnet::{SpeakerEmbedder, SpeakerMember, SpeakerProfile};
pub use speakers::{AcousticEvent, Turn, Utterance};
pub use split::split;
pub use translate::{TranslateOptions, Translator};
pub use vad::Vad;
pub use voice_match::{
  AbstainReason, AssociationStatus, CharacterEntry, EmbeddingPin, EnrollAction, EnrollReason,
  KnownVoice, MatchOptions, MatchOutcome, ProfileMatch, ProposedAssociation, ValidatedDictionary,
  VoiceAssociation, VoiceDictionary, match_profiles, propose_character_associations,
};
pub use words::Word;

/// Every GPU adapter wavo can run a model on, through Vulkan, Metal or DX12, starting with the
/// one [`Model::load`] picks on the GPU (see [`Model::device`] for how), and last the Mac's
/// Neural Engine when it has one that Core ML can use (Apple Silicon, macOS 15 or later, not in a
/// virtual machine): Parakeet, GigaAM and Cohere Transcribe 2 nano run there once
/// [prepared](Model::prepare). The adapters'
/// [`kernels`](Device::kernels) are those their features allow. [`Backend::GpuAt`] loads a model
/// on the adapter at an index of this list.
///
/// On Windows each GPU appears twice, through Vulkan and through DX12, when it has drivers for
/// both.
///
/// Only the adapters' info and features are read: no device is created and no kernel compiles, so
/// it takes milliseconds and works without a model, for example to warn about a
/// [`SoftwareGpu`](DeviceKind::SoftwareGpu) before downloading one.
///
/// # Errors
///
/// [`Error::Adapter`]: no adapter, so `Model::load` would fail too.
///
/// # Examples
///
/// ```no_run
/// for device in wavo::devices()? {
///   println!("{device}: {:?}", device.kernels); // Apple M2 (Metal, integrated): Matrix8
/// }
/// # Ok::<(), wavo::Error>(())
/// ```
pub fn devices() -> Result<Vec<Device>> {
  let ane = ane::available().then(|| ane::device().clone());
  Ok(gpu::devices(usize::MAX)?.into_iter().chain(ane).collect())
}

/// The first GPUs of [`devices`]: those of the API wavo tries first (Vulkan or Metal, else
/// DX12), without starting DX12 after them, which takes tens of milliseconds on Windows. For the
/// CLI's `--device`; not part of the API.
#[doc(hidden)]
pub fn first_gpus() -> Result<Vec<Device>> {
  gpu::devices(0)
}

/// Holds a lock on the file at `path`, created when missing, until the file is dropped: the hub's
/// locks and the Neural Engine cache's.
fn hold(path: &Path) -> Result<std::fs::File> {
  let lock = std::fs::File::options().create(true).truncate(false).write(true).open(path)?;
  lock.lock()?;
  Ok(lock)
}

/// The code path of the CPU matrix products (`NEON`, `AVX2+FMA` or `portable`), for `wavo debug`;
/// not part of the API.
#[doc(hidden)]
pub fn cpu_path() -> &'static str {
  cpu::path()
}

/// The kernel tier `wavo debug` prints for `adapter`, and why it is not a faster tier; not part of
/// the API.
#[doc(hidden)]
#[must_use]
pub fn debug_kernels(adapter: &wgpu::Adapter) -> String {
  gpu::debug_kernels(adapter)
}

/// Device-free per-op kernel tier evaluation lines for `wavo debug`; not part of the API.
#[doc(hidden)]
#[must_use]
pub fn debug_tiers(adapter: &wgpu::Adapter) -> Vec<String> {
  gpu::debug_tiers(adapter)
}

/// Mark CLI transcription work as user initiated for macOS scheduling.
///
/// On Apple Silicon, QoS influences performance-core placement, but macOS controls core placement
/// and does not guarantee a specific core. This is intended for the CLI's `run`, `serve`, and
/// `bench` commands and is a no-op on other operating systems.
#[doc(hidden)]
pub fn cli_user_initiated_qos() {
  cpu::cli_user_initiated_qos();
}

/// A speech-to-text model loaded on the GPU or the Neural Engine.
///
/// Load it once with [`Model::load`], then call [`Model::transcribe`] for each recording. It is
/// `Send` and `Sync`: share it between threads, and concurrent calls take turns.
pub struct Model {
  family: Family,
  /// The GGUF's `general.languages`.
  languages: Vec<String>,
}

enum Family {
  Gigaam(Box<gigaam::Gigaam>),
  Parakeet(Box<parakeet::Parakeet>),
  Whisper(Box<whisper::Whisper>),
  Moonshine(Box<moonshine::Moonshine>),
  Cohere(Box<cohere::Cohere>),
  Qwen3(Box<qwen3::Qwen3>),
  Moss(Box<moss::Moss>),
  Canary(Box<canary::Canary>),
  CanaryQwen(Box<canary_qwen::CanaryQwen>),
}

impl Family {
  fn arch(&self) -> Arch {
    match self {
      Self::Gigaam(_) => Arch::Gigaam,
      Self::Parakeet(_) => Arch::Parakeet,
      Self::Whisper(_) => Arch::Whisper,
      Self::Moonshine(_) => Arch::Moonshine,
      Self::Cohere(_) => Arch::Cohere,
      Self::Qwen3(_) => Arch::Qwen3,
      Self::Moss(_) => Arch::Moss,
      Self::Canary(_) => Arch::Canary,
      Self::CanaryQwen(_) => Arch::CanaryQwen,
    }
  }
}

/// A piece of the audio that [`Model::transcribe_long`] has transcribed, passed to its callback.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct Piece<'a> {
  /// Its position among the pieces, from 0.
  pub index: usize,
  /// How many pieces the audio is cut into, the same for each piece: 1 when it fits in one.
  pub count: usize,
  /// Where the piece starts, in milliseconds from the start of the audio: with
  /// [`Options::vad`], where its first segment starts (its audio is its segments, joined).
  pub start_ms: u32,
  /// The piece's transcript, with token `start_ms` from the start of the whole audio: it is
  /// joined to the previous pieces' as it is, but for the space a character vocabulary's first
  /// token then gets (see [`Token::piece`]).
  pub transcript: &'a Transcript,
}

/// The text of a recording and the tokens it is made of.
#[derive(Debug, Clone, Default, PartialEq)]
#[non_exhaustive]
pub struct Transcript {
  /// The whole text; empty when nothing was recognized.
  pub text: String,
  /// The tokens in order: the model's vocabulary pieces the text is made of, with start times.
  pub tokens: Vec<Token>,
  /// The language the model wrote the text in, as one of its [`languages`](Model::languages):
  /// for multilingual Whisper the one it was told or detected on its first 30 s window, for a
  /// model of one language that one, for Cohere Transcribe the one it was told, for Qwen3-ASR the
  /// one it was told or names itself. `None` for models that tell their languages apart without
  /// saying which (Parakeet v3 and ultra, Cohere Transcribe untold), and for Qwen3-ASR without
  /// speech. From [`Model::transcribe_long`], the language of most
  /// of the audio among the pieces with text; each [`Piece`] has its own.
  pub language: Option<String>,
  /// Speaker-attributed utterances emitted directly by models that diarize jointly with
  /// transcription (such as MOSS). Empty for models that only transcribe; use
  /// [`Diarizer::diarize`] and [`Transcript::utterances`] for those.
  pub utterances: Vec<Utterance>,
  /// Non-speech acoustic events separated from spoken text by models that annotate them
  /// (such as MOSS). Empty for models that don't emit event tags.
  pub events: Vec<AcousticEvent>,
}

/// A spoken language [`Model::detect_language`] hears, with its probability.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Language {
  /// One of the model's [`languages`](Model::languages): ISO 639-1 such as `en`, `ru` or `zh`,
  /// and a few longer codes such as `haw` and `yue`.
  pub code: String,
  /// Probability in [0, 1]; over the languages returned they sum to 1.
  pub probability: f32,
}

/// Options for [`Model::transcribe_with`] and [`Model::transcribe_long`]. Start from
/// `Options::default()`, which [`Model::transcribe`] uses, and set the fields to change.
#[derive(Debug, Clone, Default, PartialEq)]
#[non_exhaustive]
pub struct Options {
  /// The language of the speech, as one of the codes the model lists (its GGUF's
  /// `general.languages`, which can hold more than the languages `hub::ModelInfo::langs` says
  /// the model is meant for): `en`, `he`, `zh`. `None`, the default, leaves it to the model.
  ///
  /// A multilingual Whisper model then transcribes in this language instead of detecting one
  /// from the first 30 s, and Cohere Transcribe and Qwen3-ASR instead of telling it from the
  /// audio: on short or accented speech detection can pick a close language, such as Arabic for
  /// Hebrew or Russian for Ukrainian. Told a language other than the speech's, Whisper writes that
  /// language anyway, often as a rough translation. A model of one language (GigaAM, Parakeet v2,
  /// Moonshine, Whisper `.en`) takes its own code and runs as without it.
  /// Parakeet v3 has no way to be told a language, so any code fails with it, as does a code the
  /// model doesn't list: see [`Error::Language`]. [`Model::languages`] lists the codes and
  /// [`Model::takes_language`] says whether the model takes one at all.
  pub language: Option<String>,
  /// The longest piece, in milliseconds, [`Model::transcribe_long`] cuts the audio into with
  /// [`split`]. `None`, the default, takes the model's [`max_audio_ms`](Model::max_audio_ms), or
  /// 60 000 for Parakeet and Qwen3-ASR, which have none. Below 5000 counts as 5000; `u32::MAX`
  /// runs the whole audio in one piece, as `transcribe_with` does. On the Neural Engine the pieces
  /// never pass its 15 s window. GigaAM and Moonshine fail on pieces past 1.5 times their window:
  /// see [`Error::AudioTooLong`]. `transcribe_with` ignores it.
  pub window_ms: Option<u32>,
  /// Names and jargon to write as spelled, such as `QuirkQuid`. Parakeet and GigaAM's RNN-T models
  /// favor a term's further pieces once they begin it, so no word is added to silence; Qwen3-ASR
  /// reads the terms, joined by spaces, as its system message; the others ignore the list.
  /// Parakeet and GigaAM skip unspellable terms, and 100 terms cost them ~0.3ms a call on an Apple
  /// M5.
  ///
  /// ```no_run
  /// let model = wavo::Model::load("parakeet-tdt-0.6b-v3-Q8_0.gguf")?;
  /// # let pcm = vec![0.0f32; 16_000];
  /// let mut options = wavo::Options::default();
  /// options.hotwords = vec!["QuirkQuid".into(), "P3-Quattro".into()];
  /// let transcript = model.transcribe_with(&pcm, &options)?;
  /// # Ok::<(), wavo::Error>(())
  /// ```
  pub hotwords: Vec<String>,
  /// A clean transcript, without fillers (`um`, `uh`), repetitions and false starts: Cohere
  /// Transcribe writes one when told to. `false`, the default, keeps every word as spoken; the
  /// other families ignore it and always do.
  pub clean: bool,
  /// A voice activity detector for [`Model::transcribe_long`] to cut the audio by instead of
  /// [`split`]: it transcribes only the speech [`Vad::speech`] finds, in segments of up to the
  /// piece's length ([`window_ms`](Self::window_ms) or the model's default). GigaAM gets one
  /// segment per piece; the other families get consecutive segments joined without the silence
  /// between them into pieces of up to that length. Token times stay those of the whole audio.
  /// Audio without speech gives no pieces: an empty transcript, its language only a model of
  /// one's, and `on_piece` is never called. `None`, the default, cuts by energy;
  /// `transcribe_with` ignores it.
  ///
  /// It costs about a second per hour of audio on an Apple M2's GPU, and on meetings and other
  /// audio with long pauses it keeps Parakeet and GigaAM from dropping the speech that follows a
  /// pause.
  ///
  /// ```no_run
  /// use std::ops::ControlFlow;
  /// use std::sync::Arc;
  ///
  /// let model = wavo::Model::load("parakeet-tdt-0.6b-v3-Q8_0.gguf")?;
  /// let mut options = wavo::Options::default();
  /// options.vad = Some(Arc::new(wavo::Vad::load("gigaam-vad-F16.gguf")?));
  /// # let pcm = vec![0.0f32; 16_000];
  /// let transcript = model.transcribe_long(&pcm, &options, |_| ControlFlow::Continue(()))?;
  /// # Ok::<(), wavo::Error>(())
  /// ```
  pub vad: Option<Arc<Vad>>,
}

/// One token of a [`Transcript`].
#[derive(Debug, Clone, Default, PartialEq)]
#[non_exhaustive]
pub struct Token {
  /// Id in the model's vocabulary.
  pub id: u32,
  /// Vocabulary piece: a SentencePiece piece (`▁` marks a word start), a character, or for byte
  /// tokens (Whisper's, and SentencePiece's `<0xHH>` fallback) the text the token completes (its
  /// bytes may end inside a character, leaving the piece empty). With a character vocabulary
  /// (GigaAM `ctc` and `rnnt`), where audio transcribed in pieces ([`Model::transcribe_long`], and
  /// [`Model::transcribe`] on the Neural Engine past its window) has their texts joined, the space
  /// between them starts the piece of the next one's first token, unless that token is a space.
  pub piece: String,
  /// Start time in milliseconds from the start of the audio: the encoder frame where the token
  /// was emitted times the frame length (40 ms for GigaAM, 80 ms for Parakeet); for Whisper the
  /// start of its segment, for Cohere Transcribe that of its piece of up to 35 s; 0 for Moonshine
  /// and Qwen3-ASR, which have no timestamps.
  pub start_ms: u32,
}

/// The longest piece [`Model::transcribe_long`] cuts by default for a model without a window, in
/// ms: Parakeet, whose time per second of audio grows past a minute (its attention is quadratic).
const WINDOW_MS: u32 = 60_000;

/// A long-audio transcription fed as samples arrive, for `wavo serve`: [`Stream::push`] takes
/// 16 kHz mono PCM in [-1, 1] of any length and runs the pieces it completes, keeping only a
/// rolling window of audio in memory, and [`Stream::finish`] transcribes what is left. It is the
/// streaming form of [`Model::transcribe_long`] without a VAD: same pieces, same text, same
/// token times. Create it with `Model::_stream`.
///
/// This is not part of wavo's public API: it may change in any release.
#[doc(hidden)]
#[non_exhaustive]
pub struct Stream {
  inner: StreamInner,
  /// Samples pushed so far.
  total: usize,
}

enum StreamInner {
  Moss(moss::long::Stream),
  Pieces(PieceStream),
  /// A VAD was given: the audio is kept and `transcribe_long` runs at the end.
  Buffered {
    options: Options,
    pcm: Vec<f32>,
  },
}

/// Accumulates transcribed pieces into one [`Transcript`], picking the language heard over the
/// most audio (ties keep the first piece with text).
struct Joiner {
  chars: bool,
  out: Transcript,
  heard: Vec<(String, usize)>,
  pieces: usize,
}

impl Joiner {
  fn new(chars: bool) -> Self {
    Self { chars, out: Transcript::default(), heard: Vec::new(), pieces: 0 }
  }

  fn push(&mut self, t: Transcript, len: usize) {
    if self.pieces == 0 {
      self.out.language.clone_from(&t.language);
    }
    self.pieces += 1;
    if let (Some(code), false) = (&t.language, t.text.is_empty()) {
      match self.heard.iter_mut().find(|h| &h.0 == code) {
        Some(h) => h.1 += len,
        None => self.heard.push((code.clone(), len)),
      }
    }
    split::append(&mut self.out, t, self.chars);
  }

  fn finish(mut self, single_language: Option<&str>) -> Transcript {
    if let Some((code, _)) =
      self.heard.into_iter().reduce(|best, h| if h.1 > best.1 { h } else { best })
    {
      self.out.language = Some(code);
    } else if self.pieces == 0
      && let Some(only) = single_language
    {
      self.out.language = Some(only.to_owned());
    }
    self.out
  }
}

/// The rolling stream of every family but MOSS: pieces cut by [`split`], transcribed one by one.
struct PieceStream {
  options: Options,
  boost: Option<hotwords::Boost>,
  window: u32,
  buf: Vec<f32>,
  /// The whole-audio sample where `buf` starts.
  offset: usize,
  joiner: Joiner,
  starts: Vec<usize>,
  tokens: usize,
}

impl Stream {
  /// Transcribes the pieces `samples` complete; `samples` are appended to the audio so far.
  ///
  /// # Errors
  ///
  /// As [`Model::transcribe_long`].
  pub fn push(&mut self, model: &Model, samples: &[f32]) -> Result<()> {
    match (&mut self.inner, &model.family) {
      (StreamInner::Moss(s), Family::Moss(m)) => {
        self.total += samples.len();
        s.push(m, samples)
      }
      (StreamInner::Moss(_), _) => {
        Err(Error::Model("stream used with a different model family".into()))
      }
      (StreamInner::Pieces(p), _) => {
        self.total += samples.len();
        p.push(model, samples)
      }
      (StreamInner::Buffered { pcm, .. }, _) => {
        self.total += samples.len();
        pcm.extend_from_slice(samples);
        Ok(())
      }
    }
  }

  /// As [`Self::push`], taking ownership of `samples` so the first staging buffer moves into the
  /// stream without allocating a second copy.
  pub fn push_owned(&mut self, model: &Model, samples: Vec<f32>) -> Result<()> {
    let added = samples.len();
    match (&mut self.inner, &model.family) {
      (StreamInner::Moss(s), Family::Moss(m)) => {
        self.total += added;
        s.push_owned(m, samples)
      }
      (StreamInner::Moss(_), _) => {
        Err(Error::Model("stream used with a different model family".into()))
      }
      (StreamInner::Pieces(p), _) => {
        self.total += added;
        p.push_owned(model, samples)
      }
      (StreamInner::Buffered { pcm, .. }, _) => {
        self.total += added;
        if pcm.is_empty() {
          *pcm = samples;
        } else {
          pcm.extend_from_slice(&samples);
        }
        Ok(())
      }
    }
  }

  /// The samples pushed so far, cut or not.
  pub fn total_samples(&self) -> usize {
    self.total
  }

  /// Like [`Self::finish`], also returning any captured [`SpanReservoir`] from streaming MOSS.
  /// Not part of wavo's public API.
  #[doc(hidden)]
  pub fn _finish_with_reservoir(
    self,
    model: &Model,
  ) -> Result<(Transcript, Vec<usize>, Option<SpanReservoir>)> {
    match (self.inner, &model.family) {
      (StreamInner::Moss(s), Family::Moss(m)) => s.finish_with_reservoir(m),
      (StreamInner::Moss(_), _) => {
        Err(Error::Model("stream used with a different model family".into()))
      }
      (StreamInner::Pieces(p), _) => {
        let (t, starts) = p.finish(model)?;
        Ok((t, starts, None))
      }
      (StreamInner::Buffered { options, pcm }, _) => {
        let (mut starts, mut tokens) = (Vec::new(), 0);
        let transcript = model.transcribe_long(&pcm, &options, |piece| {
          starts.push(tokens);
          tokens += piece.transcript.tokens.len();
          ControlFlow::Continue(())
        })?;
        Ok((transcript, starts, None))
      }
    }
  }

  /// Transcribes what is left and returns the transcript with the first token index of each
  /// piece, as [`Model::transcribe_long`]'s pieces in order.
  ///
  /// # Errors
  ///
  /// As [`Model::transcribe_long`].
  pub fn finish(self, model: &Model) -> Result<(Transcript, Vec<usize>)> {
    match (self.inner, &model.family) {
      (StreamInner::Moss(s), Family::Moss(m)) => s.finish(m),
      (StreamInner::Moss(_), _) => {
        Err(Error::Model("stream used with a different model family".into()))
      }
      (StreamInner::Pieces(p), _) => p.finish(model),
      (StreamInner::Buffered { options, pcm }, _) => {
        let (mut starts, mut tokens) = (Vec::new(), 0);
        let transcript = model.transcribe_long(&pcm, &options, |piece| {
          starts.push(tokens);
          tokens += piece.transcript.tokens.len();
          ControlFlow::Continue(())
        })?;
        Ok((transcript, starts))
      }
    }
  }
}

impl PieceStream {
  fn push(&mut self, model: &Model, samples: &[f32]) -> Result<()> {
    self.buf.extend_from_slice(samples);
    self.drain_ready(model)
  }

  fn push_owned(&mut self, model: &Model, samples: Vec<f32>) -> Result<()> {
    if self.buf.is_empty() {
      self.buf = samples;
    } else {
      self.buf.extend_from_slice(&samples);
    }
    self.drain_ready(model)
  }

  /// Cuts only once `buf` holds `max_samples + MIN_TAIL` so `split::next_cut` is never clamped by
  /// an upload chunk boundary.
  fn drain_ready(&mut self, model: &Model) -> Result<()> {
    let need = split::max_samples(self.window).saturating_add(split::MIN_TAIL);
    while self.buf.len() >= need {
      let Some(cut) = split::cut_one(&self.buf, self.window) else { break };
      self.piece(model, cut)?;
    }
    Ok(())
  }

  /// Transcribes and appends the first `cut` samples of the buffer.
  fn piece(&mut self, model: &Model, cut: usize) -> Result<()> {
    let range = self.offset..self.offset + cut;
    let ranges = std::slice::from_ref(&range);
    let mut t = model.transcribe_one(&self.buf[..cut], &self.options, self.boost.as_ref())?;
    shift_transcript(&mut t, ranges);

    self.starts.push(self.tokens);
    self.tokens += t.tokens.len();
    self.joiner.push(t, cut);
    self.buf.drain(..cut);
    self.offset += cut;
    Ok(())
  }

  fn finish(mut self, model: &Model) -> Result<(Transcript, Vec<usize>)> {
    while let Some(cut) = split::cut_one(&self.buf, self.window) {
      self.piece(model, cut)?;
    }
    let cut = self.buf.len();
    self.piece(model, cut)?;
    Ok((self.joiner.finish(None), self.starts))
  }
}

/// The 30 s windows [`Model::detect_language`] hears at most, spread over the audio.
const DETECT_WINDOWS: usize = 5;

/// Where a model's encoder runs, chosen when it loads ([`Model::load_with`]). The audio frontend
/// and the decoder run on the CPU either way (the decoders of Whisper, Moonshine, Cohere
/// Transcribe and Qwen3-ASR with the encoder).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Backend {
  /// The faster one for the model's family on this machine: the Neural Engine for Parakeet,
  /// GigaAM and Cohere Transcribe 2 nano once [prepared](Model::prepare) in this program (see
  /// [Neural Engine](crate#neural-engine)), else the GPU; the [CPU](Self::Cpu) when the GPU wavo
  /// would pick is a software one, such as llvmpipe, or there is none.
  /// [`Model::load`] uses it.
  #[default]
  Auto,
  /// The GPU through wgpu, on every platform: the same text, tokens and timestamps as
  /// transcribe.cpp. wavo picks the adapter as [`Model::device`] describes.
  Gpu,
  /// The GPU adapter at this index of [`devices`], such as an integrated GPU on a laptop where
  /// [`Gpu`](Self::Gpu) picks the discrete one. `GpuAt(0)` is the adapter `Gpu` picks. An index
  /// past the GPUs, or the Neural Engine's (the last entry of `devices` on a Mac that has one),
  /// fails the load with [`Error::Gpu`].
  ///
  /// The index can change between runs, with a driver update, an external GPU or
  /// `WGPU_BACKEND`: to remember a choice, store the device's [`name`](Device::name) and
  /// [`api`](Device::api), and look its index up in `devices` when the program starts.
  ///
  /// ```no_run
  /// use wavo::{Backend, DeviceKind, Model};
  ///
  /// // The first integrated GPU, else the default one.
  /// let devices = wavo::devices()?;
  /// let integrated = devices.iter().position(|d| d.kind == DeviceKind::IntegratedGpu);
  /// let on = integrated.map_or(Backend::Gpu, Backend::GpuAt);
  /// let model = Model::load_with("gigaam-v3-e2e-rnnt-Q8_0.gguf", on)?;
  /// # Ok::<(), wavo::Error>(())
  /// ```
  GpuAt(usize),
  /// Apple's Neural Engine through Core ML, on Apple Silicon with macOS 15 or later, for Parakeet,
  /// GigaAM and Cohere Transcribe 2 nano once [prepared](Model::prepare). It runs in F16 with 8-bit
  /// weights in a fixed 15 s window: now and then a word, a comma or a capital letter differs from
  /// the GPU's, and some tokens start one or two encoder frames apart (see [Neural
  /// Engine](crate#neural-engine)).
  NeuralEngine,
  /// The CPU, with wavo's own kernels (AVX2 and FMA on x86_64, NEON on ARM) on as many threads
  /// as the process may use, for every family: for servers and machines without a GPU driver, where
  /// it is many times faster than a software GPU such as llvmpipe. The same text as on the GPU.
  Cpu,
}

/// The families with a Neural Engine program, and the function that writes it. [`Backend::Auto`]
/// takes the Neural Engine for them: on an M1 and M2 it runs Parakeet's and GigaAM's encoders 2–5×
/// faster than the GPU (Whisper's and Moonshine's slower), and an hour through Cohere Transcribe 2
/// nano 1.3× faster with 40% less energy, though nano loads slower (see [Neural
/// Engine](crate#neural-engine)).
const NEURAL_ENGINE: &[(Arch, ane::Build)] = &[
  (Arch::Parakeet, parakeet::ane::build),
  (Arch::Gigaam, gigaam::ane::build),
  (Arch::Cohere, cohere::ane::build),
  (Arch::Moss, moss::ane::build),
];

/// Whether the GPU wavo picks first is a hardware one.
fn hardware_gpu() -> bool {
  gpu::devices(0).is_ok_and(|d| d.first().is_some_and(|d| d.kind != DeviceKind::SoftwareGpu))
}

/// The Neural Engine program of a speech architecture, if it has one.
fn program(arch: Arch) -> Option<ane::Build> {
  NEURAL_ENGINE.iter().find(|(a, _)| *a == arch).map(|&(_, build)| build)
}

/// The Neural Engine program of a GGUF's model, if it has one: none for the diarization model,
/// whose GGUF names its architecture `parakeet` too, nor for the voice activity detector
/// (`gigaam`), nor for Cohere Transcribe 2's 2B ([`cohere::neural_engine`]), nor for MOSS variants
/// that exceed the Neural Engine's encoder budget ([`moss::ane::neural_engine`]).
fn program_of(g: &gguf::Gguf) -> Result<Option<ane::Build>> {
  let Some(arch) = Arch::from_name(g.get::<&str>("general.architecture")?) else {
    return Ok(None);
  };
  let cohere = arch != Arch::Cohere || cohere::neural_engine(g);
  let moss = arch != Arch::Moss || moss::ane::neural_engine(g);
  Ok(program(arch).filter(|_| !diarization(g) && !detector(g) && cohere && moss))
}

/// What [`Model::prepare`] is doing, passed to its callback when each step starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum PrepareStep {
  /// Writing the encoder as a Core ML program from the GGUF file: seconds, and as much free disk
  /// as the model file, freed at the end.
  Build,
  /// Core ML compiling the program: seconds.
  Compile,
  /// Loading it once, which makes the system compile it for the Neural Engine: the longest step
  /// (see [Neural Engine](crate#neural-engine)).
  Load,
}

impl Model {
  /// Loads a model from its GGUF file on the faster backend for its family ([`Backend::Auto`]).
  ///
  /// The file is one of the Q8_0 GGUFs transcribe.cpp publishes (see the
  /// [model table](crate#models)); the family comes from its `general.architecture`. Parakeet,
  /// GigaAM and Cohere Transcribe 2 nano load on the Neural Engine (in about 0.1 s) when this
  /// program has [prepared](Model::prepare) the file on a Mac that has one, and on the GPU
  /// otherwise.
  ///
  /// # Errors
  ///
  /// - [`Error::Io`]: the file can't be read.
  /// - [`Error::Model`]: not a GGUF, an architecture other than `gigaam`, `parakeet`, `whisper`,
  ///   `moonshine`, `cohere_v2` and `qwen3_asr` (a diarization model is for [`Diarizer::load`], a
  ///   voice activity detector for [`Vad::load`]), a missing or mismatched tensor or metadata key,
  ///   a tensor of a type other than F32, F16 and Q8_0, or a header that is corrupt or runs past
  ///   the file: every count, length and offset in it is checked against the file's size.
  /// - [`Error::Adapter`], [`Error::Device`]: no GPU, or not one the model can run on.
  ///
  /// # Examples
  ///
  /// ```no_run
  /// let model = wavo::Model::load("gigaam-v3-e2e-rnnt-Q8_0.gguf")?;
  /// # Ok::<(), wavo::Error>(())
  /// ```
  pub fn load(path: impl AsRef<Path>) -> Result<Self> {
    Self::load_with(path, Backend::Auto)
  }

  /// Loads a model on the given backend; see [`Model::load`].
  ///
  /// # Errors
  ///
  /// Those of [`Model::load`]; [`Error::NeuralEngine`] for [`Backend::NeuralEngine`] when this
  /// machine has no Neural Engine, the family has no Neural Engine program, the file isn't
  /// [prepared](Model::prepare), or Core ML fails to load it; [`Error::Gpu`] for
  /// [`Backend::GpuAt`] with an index past the GPUs [`devices`] lists.
  ///
  /// # Examples
  ///
  /// The GPU, whatever is prepared:
  ///
  /// ```no_run
  /// use wavo::{Backend, DeviceKind, Model};
  ///
  /// let model = Model::load_with("parakeet-tdt-0.6b-v3-Q8_0.gguf", Backend::Gpu)?;
  /// assert_ne!(model.device().kind, DeviceKind::NeuralEngine);
  /// # Ok::<(), wavo::Error>(())
  /// ```
  pub fn load_with(path: impl AsRef<Path>, backend: Backend) -> Result<Self> {
    let path = path.as_ref();
    let g = gguf::Gguf::open(path)?;
    speech_to_text(&g)?;
    let target = match backend {
      Backend::Gpu => Target::Gpu(None),
      Backend::GpuAt(i) => Target::Gpu(Some(i)),
      Backend::NeuralEngine => Target::Ane(neural_engine(path, &g)?),
      Backend::Cpu => Target::Cpu,
      // A file that isn't prepared in this program, or that Core ML fails to load, runs on the
      // GPU: a first load in this program would compile for the Neural Engine for 10–30 s.
      Backend::Auto => match (program_of(&g)?.is_some() && ane::available())
        .then(|| ane::prepared(path))
        .flatten()
        .and_then(|compiled| ane::load_compiled(&compiled).ok())
      {
        Some(model) => Target::Ane(model),
        None if !hardware_gpu() => Target::Cpu,
        None => Target::Gpu(None),
      },
    };
    Self::from_gguf(&g, target)
  }

  /// The model of a GGUF `speech_to_text` passed, its encoder on `target`.
  fn from_gguf(g: &gguf::Gguf, target: Target) -> Result<Self> {
    let arch = speech_to_text(g)?;
    let mut languages: Vec<String> =
      g.optional_array::<&str>("general.languages")?.into_iter().map(str::to_string).collect();
    if languages.is_empty() && arch == Arch::Moss {
      languages = moss::LANGUAGES.iter().map(|&c| c.to_string()).collect();
    }
    let family = match arch {
      Arch::Gigaam => Family::Gigaam(Box::new(gigaam::Gigaam::load(g, target)?)),
      Arch::Parakeet => Family::Parakeet(Box::new(parakeet::Parakeet::load(g, target)?)),
      Arch::Whisper => Family::Whisper(Box::new(whisper::Whisper::load(g, target)?)),
      Arch::Moonshine => Family::Moonshine(Box::new(moonshine::Moonshine::load(g, target)?)),
      Arch::Cohere => Family::Cohere(Box::new(cohere::Cohere::load(g, target)?)),
      Arch::Moss => Family::Moss(Box::new(moss::Moss::load(g, target)?)),
      Arch::Canary => Family::Canary(Box::new(canary::Canary::load(g, target)?)),
      Arch::CanaryQwen => Family::CanaryQwen(Box::new(canary_qwen::CanaryQwen::load(g, target)?)),
      Arch::Qwen3 => Family::Qwen3(Box::new(qwen3::Qwen3::load(g, target)?)),
    };
    Ok(Self { family, languages })
  }

  /// Transcribes 16 kHz mono PCM samples in [-1, 1], passed to the model as they are, in one pass.
  ///
  /// For audio longer than [`max_audio_ms`](Self::max_audio_ms), use
  /// [`transcribe_long`](Self::transcribe_long) (see [Long audio](crate#long-audio)): GigaAM and
  /// Moonshine on the GPU run it in one pass, which loses text past the window and fails past 1.5
  /// times it. Whisper, Cohere Transcribe and Parakeet take any length, Qwen3-ASR up to its
  /// context, and on the Neural Engine audio past its 15 s window is split at pauses here, as
  /// `transcribe_long` would. Audio too short for one encoder frame gives an empty transcript.
  ///
  /// # Errors
  ///
  /// - [`Error::AudioTooLong`]: GigaAM or Moonshine on the GPU, and the audio is longer than 1.5
  ///   times [`max_audio_ms`](Self::max_audio_ms) (37.5 s for GigaAM, 45 s for Moonshine);
  ///   Qwen3-ASR, and the audio leaves less than 256 tokens of its 65 536-token context to the text
  ///   (past 83 minutes).
  /// - The GPU failed: [`Error::Gpu`], [`Error::Poll`], [`Error::Readback`] or [`Error::Map`]; or
  ///   Core ML did: [`Error::NeuralEngine`].
  ///
  /// # Examples
  ///
  /// ```no_run
  /// # let model = wavo::Model::load("gigaam-v3-e2e-rnnt-Q8_0.gguf")?;
  /// # let pcm = vec![0.0f32; 16_000];
  /// let transcript = model.transcribe(&pcm)?;
  /// let words = transcript.text.split(' ').count();
  /// # Ok::<(), wavo::Error>(())
  /// ```
  pub fn transcribe(&self, pcm: &[f32]) -> Result<Transcript> {
    self.transcribe_with(pcm, &Options::default())
  }

  /// [`transcribe`](Self::transcribe) with [`Options`]; [`Options::window_ms`] doesn't apply.
  ///
  /// # Errors
  ///
  /// As [`transcribe`](Self::transcribe), and [`Error::Language`] when [`Options::language`] is
  /// set and the model can't take it.
  ///
  /// # Examples
  ///
  /// ```no_run
  /// let model = wavo::Model::load("whisper-large-v3-turbo-Q8_0.gguf")?;
  /// # let pcm = vec![0.0f32; 16_000];
  /// let mut options = wavo::Options::default();
  /// options.language = Some("he".into()); // Hebrew, not detected
  /// let transcript = model.transcribe_with(&pcm, &options)?;
  /// # Ok::<(), wavo::Error>(())
  /// ```
  pub fn transcribe_with(&self, pcm: &[f32], options: &Options) -> Result<Transcript> {
    self.transcribe_one(pcm, options, self.boost(&options.hotwords).as_ref())
  }

  /// The decoder's bias toward `hotwords`; `None` when there are none to apply.
  fn boost(&self, hotwords: &[String]) -> Option<hotwords::Boost> {
    if hotwords.is_empty() {
      return None;
    }

    match &self.family {
      Family::Gigaam(m) => m.boost(hotwords),
      Family::Parakeet(m) => m.boost(hotwords),
      Family::Whisper(_)
      | Family::Moonshine(_)
      | Family::Cohere(_)
      | Family::Qwen3(_)
      | Family::Moss(_)
      | Family::Canary(_)
      | Family::CanaryQwen(_) => None,
    }
  }

  /// `transcribe_with` with the bias of its hotwords.
  fn transcribe_one(
    &self,
    pcm: &[f32],
    options: &Options,
    boost: Option<&hotwords::Boost>,
  ) -> Result<Transcript> {
    let language = match &options.language {
      Some(code) => language(code, &self.languages, self.language_tokens())?,
      None => None,
    };

    if self.ane_window_clamped() && pcm.len() > ane::WINDOW {
      let pieces = split(pcm, (ane::WINDOW / 16) as u32).into_iter().map(|r| vec![r]).collect();
      return self.pieces(pcm, pieces, options, boost, |_| ControlFlow::Continue(()));
    }

    // One pass over the whole audio: a little past the window still matches the reference (the
    // 34-35 s fixtures), from ~45 s the tail is dropped or made up, and much longer audio
    // overruns the GPU's 65 535 workgroups per dispatch.
    if let (Family::Gigaam(_) | Family::Moonshine(_), Some(window)) =
      (&self.family, self.max_audio_ms())
      && pcm.len() > window as usize * 3 / 2 * 16
    {
      let ms = (pcm.len() as u64).div_ceil(16);
      return Err(Error::AudioTooLong { ms, max_ms: window * 3 / 2 });
    }

    let mut transcript = match &self.family {
      Family::Gigaam(m) => m.transcribe(pcm, boost)?,
      Family::Parakeet(m) => m.transcribe(pcm, boost)?,
      Family::Whisper(m) => {
        let (mut t, i) = m.transcribe(pcm, language)?;
        t.language = i.map(|i| self.languages[i].clone());
        t
      }
      Family::Moonshine(m) => m.transcribe(pcm)?,
      Family::Cohere(m) => {
        m.transcribe(pcm, language.map(|i| self.languages[i].as_str()), options.clean)?
      }
      Family::Qwen3(m) => {
        m.transcribe(pcm, language.map(|i| self.languages[i].as_str()), &options.hotwords)?
      }
      Family::Moss(m) => {
        m.transcribe(pcm, language.map(|i| self.languages[i].as_str()), &options.hotwords)?
      }
      Family::Canary(m) => m.transcribe(pcm, language.map(|i| self.languages[i].as_str()))?,
      Family::CanaryQwen(m) => m.transcribe(pcm)?,
    };

    if let (None, [only]) = (&transcript.language, &self.languages[..]) {
      transcript.language = Some(only.clone());
    }

    Ok(transcript)
  }

  /// The spoken language of 16 kHz mono PCM samples in [-1, 1], as a multilingual Whisper model
  /// hears it: every language the model knows with its probability, most likely first. A model
  /// of one language returns that one at 1.0, and Parakeet v3 and ultra and Cohere Transcribe,
  /// which tell their languages apart without saying which, nothing, as does Qwen3-ASR, whose
  /// transcript names the one it hears.
  ///
  /// Up to 30 s of audio is one window, ranked as [`transcribe`](Self::transcribe) ranks its
  /// first: on the same samples, it picks the first language here. Longer audio is heard in up
  /// to 5 windows of 30 s spread over it, from the start to the end, and their probabilities
  /// averaged over the windows with speech (a no-speech probability under 0.6; all of them when
  /// none has). Each window costs about as much as transcribing a second of audio. Short clips,
  /// of a few seconds, are the least reliable, small models more so: whisper-tiny takes 3 s of
  /// Ukrainian for Russian now and then.
  ///
  /// # Errors
  ///
  /// The GPU failed: [`Error::Gpu`], [`Error::Poll`], [`Error::Readback`] or [`Error::Map`].
  ///
  /// # Examples
  ///
  /// ```no_run
  /// # let pcm = vec![0.0f32; 16_000];
  /// let model = wavo::Model::load("whisper-tiny-Q8_0.gguf")?;
  /// let ranked = model.detect_language(&pcm)?;
  /// if let Some(top) = ranked.first() {
  ///   println!("{} ({:.0}%)", top.code, top.probability * 100.0);
  /// }
  /// # Ok::<(), wavo::Error>(())
  /// ```
  pub fn detect_language(&self, pcm: &[f32]) -> Result<Vec<Language>> {
    let m = match (&self.family, &self.languages[..]) {
      (Family::Whisper(m), _) if m.multilingual() => m,
      (_, [only]) => return Ok(vec![Language { code: only.clone(), probability: 1.0 }]),
      _ => return Ok(Vec::new()),
    };

    let (window, len) = (whisper::SAMPLES, pcm.len());
    let n = len.div_ceil(window).clamp(1, DETECT_WINDOWS);
    let mut windows = Vec::with_capacity(n);
    for i in 0..n {
      let start = if n == 1 { 0 } else { i * (len - window) / (n - 1) };
      let (logits, no_speech) = m.detect(&pcm[start..(start + window).min(len)])?;
      windows.push((softmax(&logits), no_speech < whisper::NO_SPEECH));
    }

    if windows.iter().any(|w| w.1) {
      windows.retain(|w| w.1);
    }

    let mut ranked: Vec<Language> = (self.languages.iter().enumerate())
      .map(|(i, code)| {
        let sum: f32 = windows.iter().map(|w| w.0[i]).sum();
        Language { code: code.clone(), probability: sum / windows.len() as f32 }
      })
      .collect();
    // Stable: equal ones keep the model's order, the first of the highest first, as transcribe
    // picks.
    ranked.sort_by(|a, b| b.probability.total_cmp(&a.probability));
    Ok(ranked)
  }

  /// The longest audio, in milliseconds, the model takes in one piece: 15 000 on the Neural
  /// Engine for Parakeet, GigaAM and Cohere (their fixed window); else the length it was trained
  /// on, 25 000 for GigaAM, 30 000 for Whisper and Moonshine, 35 000 for Cohere Transcribe,
  /// 120 000 for MOSS (which encodes 30 s chunks on GPU, CPU and ANE).
  /// [`transcribe_long`](Self::transcribe_long) splits long audio into pieces of up to this length:
  /// Whisper and Cohere Transcribe run longer audio in pieces of it, the Neural Engine splits it at
  /// pauses, GigaAM and Moonshine on the GPU lose text past it and [`transcribe`](Self::transcribe)
  /// rejects 1.5 times it. `None` for Parakeet on the GPU and Qwen3-ASR, which have no such window.
  pub fn max_audio_ms(&self) -> Option<u32> {
    if self.ane_window_clamped() {
      return Some((ane::WINDOW / 16) as u32);
    }

    match &self.family {
      // No GGUF key holds GigaAM's window; transcribe.cpp hardcodes the same 25 s.
      Family::Gigaam(_) => Some(25_000),
      // Its window; `transcribe` still takes any length in 30 s windows, as transcribe.cpp does.
      Family::Whisper(_) => Some(30_000),
      // transcribe.cpp advises 48.5 s; 30 s keeps fast speech under the 194-token cap.
      Family::Moonshine(_) => Some(30_000),
      // Its pieces of long audio; `transcribe` takes any length in such pieces.
      Family::Cohere(_) => Some(35_000),
      // Bounded overlapping windows keep KV-cache VRAM within 8 GiB while stitching speakers.
      Family::Moss(_) => Some(moss::WINDOW_MS),
      // Canary-1B-v2 is trained on up to 40 s before chunking.
      Family::Canary(_) => Some(40_000),
      Family::CanaryQwen(m) => Some(m.max_audio_ms()),
      Family::Parakeet(_) | Family::Qwen3(_) => None,
    }
  }

  /// Transcribes 16 kHz mono PCM samples in [-1, 1] of any length: cut at pauses by [`split`]
  /// into pieces of up to [`Options::window_ms`] (by default the model's
  /// [`max_audio_ms`](Self::max_audio_ms), 60 s for Parakeet and Qwen3-ASR, or 60 s when MOSS
  /// splits audio longer than `max_audio_ms()` on the GPU), or into the speech
  /// that [`Options::vad`] finds, each transcribed by [`transcribe_with`](Self::transcribe_with) on
  /// its own. The texts are joined with a space (an empty one is skipped), but where Chinese or
  /// Japanese text goes on, and the tokens follow each other with `start_ms` from the start of
  /// `pcm`. Without a VAD, audio that fits in one piece
  /// gives the same transcript as `transcribe_with`.
  ///
  /// Each piece's first token starts a word. With a character vocabulary it has no `▁` or space
  /// of its own (GigaAM `ctc` and `rnnt` spell words letter by letter with a space token between
  /// them, and none falls between two pieces), so where the texts are joined, the space between
  /// them starts the [`piece`](Token::piece) of the next piece's first token, unless that token
  /// is a space.
  ///
  /// The pieces run one after another on the calling thread. After each, `on_piece` gets it as a
  /// [`Piece`]: its index, the number of pieces, its start and its transcript, for progress or to
  /// show the text so far. Return [`ControlFlow::Break`] to stop before the next piece; the
  /// transcript so far is dropped.
  ///
  /// # Errors
  ///
  /// As [`transcribe_with`](Self::transcribe_with), from the first piece that fails, or as
  /// [`Vad::speech`]: also [`Error::AudioTooLong`] when [`Options::window_ms`] is past 1.5 times
  /// the window of GigaAM or Moonshine, and [`Error::Cancelled`] when `on_piece` returned
  /// [`ControlFlow::Break`], also after the last piece.
  ///
  /// # Examples
  ///
  /// ```no_run
  /// use std::ops::ControlFlow;
  ///
  /// let model = wavo::Model::load("gigaam-v3-e2e-rnnt-Q8_0.gguf")?;
  /// let pcm = vec![0.0f32; 16_000 * 3600]; // an hour
  /// let mut options = wavo::Options::default();
  /// options.window_ms = Some(15_000); // shorter pieces
  /// let transcript = model.transcribe_long(&pcm, &options, |piece| {
  ///   eprint!("\r{}/{} pieces", piece.index + 1, piece.count);
  ///   ControlFlow::Continue(())
  /// })?;
  /// # Ok::<(), wavo::Error>(())
  /// ```
  pub fn transcribe_long(
    &self,
    pcm: &[f32],
    options: &Options,
    on_piece: impl FnMut(Piece<'_>) -> ControlFlow<()>,
  ) -> Result<Transcript> {
    let mut window = options.window_ms.or(self.max_audio_ms()).unwrap_or(WINDOW_MS);
    if self.ane_window_clamped() {
      // Within its window, so that no piece is split again out of `on_piece`'s sight.
      window = window.min((ane::WINDOW / 16) as u32);
    }

    if let Family::Moss(m) = &self.family {
      if options.window_ms.is_none()
        && options.vad.is_none()
        && m.gpu_batched()
        && pcm.len() > window as usize * 16
      {
        window = moss::GPU_LONG_WINDOW_MS;
      }
      let lang = match &options.language {
        Some(code) => language(code, &self.languages, self.language_tokens())?
          .map(|i| self.languages[i].as_str()),
        None => None,
      };
      return match &options.vad {
        None => m.transcribe_long(pcm, window, lang, &options.hotwords, on_piece),
        Some(vad) => {
          let speech = vad.speech(pcm, window)?;
          let max = (window as usize).saturating_mul(16).min(25 * 16_000);
          let pieces = vad::pack_bounded(speech, max, 1_500 * 16);
          m.transcribe_pieces(pcm, &pieces, lang, &options.hotwords, on_piece)
        }
      };
    }

    let pieces = match &options.vad {
      None => split(pcm, window).into_iter().map(|r| vec![r]).collect(),
      Some(vad) => {
        let speech = vad.speech(pcm, window)?;
        match &self.family {
          // On meetings GigaAM loses words in longer pieces.
          Family::Gigaam(_) => speech.into_iter().map(|r| vec![r]).collect(),
          _ => {
            let max = (window as usize).saturating_mul(16).min(25 * 16_000);
            vad::pack_bounded(speech, max, 1_500 * 16)
          }
        }
      }
    };
    self.pieces(pcm, pieces, options, self.boost(&options.hotwords).as_ref(), on_piece)
  }

  /// [`Stream`] for `wavo serve`: [`Model::transcribe_long`]'s pieces run as 16 kHz mono PCM is
  /// pushed, without keeping the whole audio. Not part of wavo's public API.
  #[doc(hidden)]
  pub fn _stream(&self, options: &Options) -> Result<Stream> {
    self._stream_with_reservoir(options, false)
  }

  /// Like [`Self::_stream`], enabling bounded per-speaker clean-span capture on MOSS so callers
  /// can run speaker clustering and voice profiles after streaming without buffering full PCM.
  /// Not part of wavo's public API.
  #[doc(hidden)]
  pub fn _stream_with_reservoir(&self, options: &Options, capture_spans: bool) -> Result<Stream> {
    if options.vad.is_some() {
      let inner = StreamInner::Buffered { options: options.clone(), pcm: Vec::new() };
      return Ok(Stream { inner, total: 0 });
    }

    let mut window = options.window_ms.or(self.max_audio_ms()).unwrap_or(WINDOW_MS);
    if self.ane_window_clamped() {
      window = window.min((ane::WINDOW / 16) as u32);
    }

    if let Family::Moss(m) = &self.family {
      let lang = match &options.language {
        Some(code) => language(code, &self.languages, self.language_tokens())?
          .map(|i| self.languages[i].as_str()),
        None => None,
      };
      let auto = options.window_ms.is_none() && m.gpu_batched();
      let s =
        moss::long::Stream::with_reservoir(m, window, lang, &options.hotwords, auto, capture_spans);
      return Ok(Stream { inner: StreamInner::Moss(s), total: 0 });
    }

    let p = PieceStream {
      options: options.clone(),
      boost: self.boost(&options.hotwords),
      window,
      buf: Vec::new(),
      offset: 0,
      joiner: Joiner::new(matches!(&self.family, Family::Gigaam(m) if m.chars())),
      starts: Vec::new(),
      tokens: 0,
    };
    Ok(Stream { inner: StreamInner::Pieces(p), total: 0 })
  }

  /// Each piece, the audio of its ranges of `pcm` joined, through `transcribe_with` and
  /// `on_piece`, and the transcripts joined; `boost` starts over at each piece.
  fn pieces(
    &self,
    pcm: &[f32],
    pieces: Vec<Vec<Range<usize>>>,
    options: &Options,
    boost: Option<&hotwords::Boost>,
    mut on_piece: impl FnMut(Piece<'_>) -> ControlFlow<()>,
  ) -> Result<Transcript> {
    let count = pieces.len();
    let mut joiner = Joiner::new(matches!(&self.family, Family::Gigaam(m) if m.chars()));
    for (index, ranges) in pieces.into_iter().enumerate() {
      // Cuts fall on multiples of 160 samples, a VAD's on 320 but at the end: whole ms.
      let start_ms = (ranges[0].start / 16) as u32;
      let len = ranges.iter().map(Range::len).sum();
      let audio = match &ranges[..] {
        [r] => Cow::Borrowed(&pcm[r.clone()]),
        _ => Cow::Owned(ranges.iter().flat_map(|r| &pcm[r.clone()]).copied().collect()),
      };
      let mut transcript = self.transcribe_one(&audio, options, boost)?;
      shift_transcript(&mut transcript, &ranges);
      if on_piece(Piece { index, count, start_ms, transcript: &transcript }).is_break() {
        return Err(Error::Cancelled);
      }
      joiner.push(transcript, len);
    }

    // No speech: the language of a model of one, as `transcribe_with` names it.
    let only = match &self.languages[..] {
      [only] => Some(only.as_str()),
      _ => None,
    };
    Ok(joiner.finish(only))
  }

  /// The languages the model transcribes: the codes its GGUF lists in `general.languages`, such
  /// as `en` or `he`, in its order: about 100 for multilingual Whisper, one for a model of one
  /// language. Empty only for a GGUF without the key.
  ///
  /// [`Options::language`] takes one of them when [`takes_language`](Self::takes_language) is
  /// true; any other code, or any code when it is false, fails with [`Error::Language`].
  ///
  /// # Examples
  ///
  /// ```no_run
  /// let model = wavo::Model::load("whisper-large-v3-turbo-Q8_0.gguf")?;
  /// assert!(model.languages().iter().any(|code| code == "he"));
  /// # Ok::<(), wavo::Error>(())
  /// ```
  pub fn languages(&self) -> &[String] {
    &self.languages
  }

  /// Whether [`Options::language`] may be set, to one of [`languages`](Self::languages): true for
  /// multilingual Whisper, Cohere Transcribe and Qwen3-ASR models, which then transcribe in that
  /// language, and for models of one language, which take their own code and run as without it.
  /// False for models that detect among several languages themselves and can't be told one
  /// (Parakeet v3 and ultra): every code fails there with [`Error::Language`], so leave the option
  /// `None`.
  ///
  /// # Examples
  ///
  /// ```no_run
  /// let model = wavo::Model::load("parakeet-tdt-0.6b-v3-Q8_0.gguf")?;
  /// let mut options = wavo::Options::default();
  /// if model.takes_language() {
  ///   options.language = Some("de".into());
  /// }
  /// # Ok::<(), wavo::Error>(())
  /// ```
  pub fn takes_language(&self) -> bool {
    self.language_tokens() || self.languages.len() == 1
  }

  /// Whether the model emits speaker-attributed [`Transcript::utterances`] directly without a
  /// separate [`Diarizer`]: true for MOSS, false for the other families.
  ///
  /// ```no_run
  /// let model = wavo::Model::load("moss-transcribe-q8_0.gguf")?;
  /// assert!(model.has_speakers());
  /// # Ok::<(), wavo::Error>(())
  /// ```
  pub fn has_speakers(&self) -> bool {
    self.family.arch().meta().speakers
  }

  /// Transcribes a short language-detection probe window, piggybacking on an open lane of an
  /// active batched MOSS GPU wave when one is running. For `wavo serve`; not part of the API.
  #[doc(hidden)]
  pub fn probe_language_window(&self, pcm: &[f32]) -> Result<Transcript> {
    match &self.family {
      Family::Moss(m) => m.probe_batched(pcm),
      _ => self.transcribe(pcm),
    }
  }

  /// Whether [`Self::_transcribe_batch`] runs multiple single-window clips together on the GPU.
  /// For `wavo serve`; not part of the API.
  #[doc(hidden)]
  pub fn _supports_batch(&self) -> bool {
    matches!(&self.family, Family::Moss(m) if m.gpu_batched())
  }

  /// Transcribes several single-window 16 kHz mono clips with shared `options` in one GPU batch
  /// where supported (currently MOSS on GPU without ANE), else sequentially. Returns one result
  /// per input clip in the same order so silent clips and per-clip errors stay isolated.
  /// For `wavo serve`; not part of the API.
  #[doc(hidden)]
  pub fn _transcribe_batch(
    &self,
    clips: &[&[f32]],
    options: &Options,
  ) -> Result<Vec<Result<Transcript>>> {
    if clips.is_empty() {
      return Ok(Vec::new());
    }
    match &self.family {
      Family::Moss(m) => {
        let lang = match &options.language {
          Some(code) => language(code, &self.languages, self.language_tokens())?
            .map(|i| self.languages[i].as_str()),
          None => None,
        };
        let mut out = m.transcribe_batch(clips, lang, &options.hotwords);
        if let [only] = &self.languages[..] {
          for t in out.iter_mut().flatten() {
            if t.language.is_none() {
              t.language = Some(only.clone());
            }
          }
        }
        Ok(out)
      }
      _ => Ok(clips.iter().map(|pcm| self.transcribe_with(pcm, options)).collect()),
    }
  }

  /// Whether the model has a token or prompt hint per language to be told one with.
  fn language_tokens(&self) -> bool {
    match (self.family.arch().meta().language_hint, &self.family) {
      (LanguageHint::Always, _) => true,
      (LanguageHint::Multilingual, Family::Whisper(m)) => m.multilingual(),
      (LanguageHint::Multilingual | LanguageHint::None, _) => false,
    }
  }

  fn on_ane(&self) -> bool {
    self.device().kind == DeviceKind::NeuralEngine
  }

  /// True for families whose Neural Engine program uses the fixed 15 s [`ane::WINDOW`]. MOSS
  /// chunks internally into 30 s encoder chunks inside its own window.
  fn ane_window_clamped(&self) -> bool {
    self.on_ane() && !matches!(self.family, Family::Moss(_))
  }

  /// Where the model's encoder runs, as chosen at load: a GPU and the API it reaches it through,
  /// or the Neural Engine ([`DeviceKind::NeuralEngine`], through [`Api::CoreMl`]).
  ///
  /// On the GPU, [`Model::load`] looks for an adapter through Vulkan and Metal first (Metal on
  /// macOS, Vulkan on Linux and Windows), and through DX12 only when neither has one (Windows
  /// without a Vulkan driver). It prefers the high-performance adapter, usually the discrete one
  /// on a laptop with two GPUs, though the driver decides. wgpu's `WGPU_BACKEND` environment
  /// variable (`vulkan`, `metal` or `dx12`) overrides the API. The adapter may be a
  /// [`SoftwareGpu`](DeviceKind::SoftwareGpu), such as WARP or llvmpipe, when no hardware driver
  /// is installed.
  ///
  /// [`Backend::GpuAt`] picks another adapter of [`devices`] instead. One model runs on one
  /// device for its lifetime; to use several GPUs, load a model on each.
  ///
  /// # Examples
  ///
  /// ```no_run
  /// let model = wavo::Model::load("gigaam-v3-e2e-rnnt-Q8_0.gguf")?;
  /// println!("running on {}", model.device()); // running on Apple M2 (Metal, integrated)
  /// if model.device().kind == wavo::DeviceKind::SoftwareGpu {
  ///   eprintln!("no GPU driver found: transcription will be slow");
  /// }
  /// # Ok::<(), wavo::Error>(())
  /// ```
  pub fn device(&self) -> &Device {
    match &self.family {
      Family::Gigaam(m) => m.device(),
      Family::Parakeet(m) => m.device(),
      Family::Whisper(m) => m.device(),
      Family::Moonshine(m) => m.device(),
      Family::Cohere(m) => m.device(),
      Family::Qwen3(m) => m.device(),
      Family::Moss(m) => m.device(),
      Family::Canary(m) => m.device(),
      Family::CanaryQwen(m) => m.device(),
    }
  }

  /// Prepares a model file for the Neural Engine, so that [`Model::load`] runs it there: writes
  /// its encoder as a Core ML program, has Core ML compile it, and loads it once. Returns `true`
  /// when the file is prepared, `false` when there is nothing to do: a model that runs on the GPU
  /// only (Whisper, Moonshine, Cohere Transcribe 2's 2B, Qwen3-ASR), the diarization model, or a
  /// machine without a Neural Engine (not macOS, macOS before 15, an Intel Mac, a virtual machine).
  ///
  /// It blocks for 15–40 s the first time, mostly while the system compiles the program for the
  /// Neural Engine: run it on a thread of your own, as `Hub::pull` (the `hub` feature), which calls
  /// it after each download, does. Prepare in the program that loads the model (see
  /// [Neural Engine](crate#neural-engine)): once it has prepared there, `prepare` returns at once.
  ///
  /// The compiled model takes about as much disk as the GGUF, in `~/Library/Caches/wavo/`, named
  /// by the file's name and a hash of its content and modification time. One is kept per file
  /// name: `prepare` deletes the compiled models of other files under the same name (an older
  /// revision of the model, or a different file of that name, which then replace each other's).
  /// The first load or prepare of a process also deletes, in the background, those of files
  /// deleted or replaced since, such as by `hf cache rm`. [`Model::unprepare`] deletes the file's
  /// own. `progress` is called as each step starts; return
  /// [`ControlFlow::Break`] to cancel before the next.
  ///
  /// # Errors
  ///
  /// - [`Error::Io`]: the file can't be read, or the cache folder can't be written.
  /// - [`Error::Model`]: not a GGUF wavo supports.
  /// - [`Error::NeuralEngine`]: Core ML failed to compile or load the program.
  /// - [`Error::Cancelled`]: `progress` returned [`ControlFlow::Break`].
  ///
  /// # Examples
  ///
  /// ```no_run
  /// use std::ops::ControlFlow;
  ///
  /// let path = "parakeet-tdt-0.6b-v3-Q8_0.gguf";
  /// if wavo::Model::prepare(path, |step| {
  ///   eprintln!("{step:?}");
  ///   ControlFlow::Continue(())
  /// })? {
  ///   let model = wavo::Model::load(path)?;
  ///   assert_eq!(model.device().kind, wavo::DeviceKind::NeuralEngine);
  /// }
  /// # Ok::<(), wavo::Error>(())
  /// ```
  pub fn prepare(
    path: impl AsRef<Path>,
    progress: impl FnMut(PrepareStep) -> ControlFlow<()>,
  ) -> Result<bool> {
    let path = path.as_ref();
    let g = gguf::Gguf::open(path)?;
    let Some(build) = program_of(&g)? else {
      return Ok(false);
    };
    ane::prepare(path, &g, build, progress)
  }

  /// Whether a model file is [prepared](Model::prepare) for the Neural Engine in this program:
  /// `Some(true)` when [`Model::load`] runs it there, `Some(false)` when `prepare` would make it
  /// so, `None` when the family or this machine has no Neural Engine path (or the file can't be
  /// read). Another program's prepare doesn't count (see [Neural Engine](crate#neural-engine)).
  pub fn prepared(path: impl AsRef<Path>) -> Option<bool> {
    let path = path.as_ref();
    if !ane::available() {
      return None;
    }

    let g = gguf::Gguf::open(path).ok()?;
    program_of(&g).ok()??;
    Some(ane::prepared(path).is_some())
  }

  /// Deletes what [`Model::prepare`] made for a model file, and returns the bytes freed (0 when
  /// it wasn't prepared). The file itself stays.
  ///
  /// # Errors
  ///
  /// [`Error::Io`]: the file can't be read, or deleting failed.
  pub fn unprepare(path: impl AsRef<Path>) -> Result<u64> {
    ane::unprepare(path.as_ref())
  }
}

/// Time `ms` in audio made of `ranges` of the whole, from the start of the whole: a time past
/// the audio counts in the last range. Start times map a seam to the following range; end times
/// use [`shift_ms_end`].
fn shift_ms(ms: u32, ranges: &[Range<usize>]) -> u32 {
  let mut at = ms as usize * 16;
  for (i, r) in ranges.iter().enumerate() {
    if at < r.len() || i + 1 == ranges.len() {
      return ((r.start + at) / 16) as u32;
    }
    at -= r.len();
  }
  ms
}

/// End time `ms` in audio made of `ranges` of the whole, left-biased at seams so an endpoint at
/// the end of one range stays at that range's end instead of jumping across removed silence.
fn shift_ms_end(ms: u32, ranges: &[Range<usize>]) -> u32 {
  let mut at = ms as usize * 16;
  for (i, r) in ranges.iter().enumerate() {
    if at <= r.len() || i + 1 == ranges.len() {
      return ((r.start + at) / 16) as u32;
    }
    at -= r.len();
  }
  ms
}

/// Maps `[start_ms, end_ms]` from joined `ranges` back to the whole audio, keeping zero-duration
/// annotations ordered at seams and positive-duration ends left-biased.
pub(crate) fn shift_span(start_ms: u32, end_ms: u32, ranges: &[Range<usize>]) -> (u32, u32) {
  let start = shift_ms(start_ms, ranges);
  let end = if end_ms <= start_ms { start } else { shift_ms_end(end_ms, ranges).max(start) };
  (start, end)
}

/// Shifts a piece's token, utterance, and event times from joined `ranges` back to the whole audio.
fn shift_transcript(t: &mut Transcript, ranges: &[Range<usize>]) {
  shift(&mut t.tokens, ranges);
  shift_utterances(&mut t.utterances, ranges);
  shift_events(&mut t.events, ranges);
}

/// Token times in audio made of `ranges` of the whole, from the start of the whole.
fn shift(tokens: &mut [Token], ranges: &[Range<usize>]) {
  for t in tokens {
    t.start_ms = shift_ms(t.start_ms, ranges);
  }
}

/// Utterance times in audio made of `ranges` of the whole, from the start of the whole.
fn shift_utterances(utterances: &mut [Utterance], ranges: &[Range<usize>]) {
  for u in utterances {
    (u.start_ms, u.end_ms) = shift_span(u.start_ms, u.end_ms, ranges);
  }
}

/// Acoustic event times in audio made of `ranges` of the whole, from the start of the whole.
fn shift_events(events: &mut [AcousticEvent], ranges: &[Range<usize>]) {
  for e in events {
    (e.start_ms, e.end_ms) = shift_span(e.start_ms, e.end_ms, ranges);
  }
}

/// Softmax of logits, in F64 for the sum.
fn softmax(logits: &[f32]) -> Vec<f32> {
  let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
  let exp: Vec<f64> = logits.iter().map(|&l| ((l - max) as f64).exp()).collect();
  let sum: f64 = exp.iter().sum();
  exp.into_iter().map(|e| (e / sum) as f32).collect()
}

/// A speaker diarization model loaded on the GPU: who speaks when (see [Speakers](crate#speakers)).
///
/// Load it once with [`Diarizer::load`] or [`Diarizer::load_with`], then call [`Diarizer::diarize`]
/// for each recording. It is `Send` and `Sync`: share it between threads, and concurrent calls take
/// turns.
pub struct Diarizer(Box<sortformer::Sortformer>);

impl Diarizer {
  /// Loads a diarization model from its GGUF file: `nemotron-diarization`'s
  /// `nemotron-3-diarization-q8_0.gguf` (see the [model table](crate#models)). It
  /// runs on the GPU, or on the CPU when the GPU is a software one or there is none, as
  /// [`Model::load`] picks them; [`load_with`](Self::load_with) picks the backend.
  ///
  /// # Errors
  ///
  /// - [`Error::Io`]: the file can't be read.
  /// - [`Error::Model`]: not a GGUF, not parakeet.cpp's diarization model (a speech-to-text model
  ///   is for [`Model::load`]), or a missing or mismatched tensor or metadata key.
  ///
  /// # Examples
  ///
  /// ```no_run
  /// let diarizer = wavo::Diarizer::load("nemotron-3-diarization-q8_0.gguf")?;
  /// # Ok::<(), wavo::Error>(())
  /// ```
  pub fn load(path: impl AsRef<Path>) -> Result<Self> {
    Self::load_with(path, Backend::Auto)
  }

  /// Loads the model on `backend`: [`Gpu`](Backend::Gpu) the GPU [`Model::device`] describes,
  /// [`GpuAt`](Backend::GpuAt) an adapter of [`devices`], [`Cpu`](Backend::Cpu) the CPU, an order
  /// of magnitude slower than a GPU, and [`Auto`](Backend::Auto) as [`load`](Self::load).
  ///
  /// # Errors
  ///
  /// As [`load`](Self::load); [`Error::Model`] for [`Backend::NeuralEngine`], which doesn't run
  /// this model; [`Error::Adapter`], [`Error::Device`] for no GPU, or not one the model can run
  /// on; and [`Error::Gpu`] for a `GpuAt` index past the GPUs.
  ///
  /// # Examples
  ///
  /// ```no_run
  /// let on = wavo::Backend::GpuAt(1);
  /// let diarizer = wavo::Diarizer::load_with("nemotron-3-diarization-q8_0.gguf", on)?;
  /// # Ok::<(), wavo::Error>(())
  /// ```
  pub fn load_with(path: impl AsRef<Path>, backend: Backend) -> Result<Self> {
    let g = gguf::Gguf::open(path.as_ref())?;
    if !diarization(&g) {
      bail!("not a speaker diarization model: Model::load takes speech-to-text models");
    }

    let target = ComputeTarget::resolve(backend, "the diarization model runs")?;
    Ok(Self(Box::new(sortformer::Sortformer::load(&g, target.into())?)))
  }

  /// Who speaks when in 16 kHz mono PCM samples in [-1, 1], of any length: the [`Turn`]s of each
  /// speaker, sorted by start, then speaker. Speakers are numbered from 0 in the order they first
  /// talk; past the model's 8, voices share numbers. A voice with less than 5 s of speech, or 2% of
  /// the audio's speech when that is less, is no speaker: its speech goes to the other speaker the
  /// model finds most likely there, else to the speaker of the nearest turn. Turns start and end on
  /// 10 ms frames, and those of two speakers overlap where both talk. Silence, noise and audio of
  /// less than 10 ms give none.
  ///
  /// The model runs over the audio in chunks of 27 s with a cache of each speaker's voice, so its
  /// time grows linearly with the audio and its memory beyond `pcm` stays that of one chunk.
  ///
  /// # Errors
  ///
  /// The GPU failed: [`Error::Gpu`], [`Error::Poll`], [`Error::Readback`] or [`Error::Map`].
  ///
  /// # Examples
  ///
  /// ```no_run
  /// # let diarizer = wavo::Diarizer::load("nemotron-3-diarization-q8_0.gguf")?;
  /// # let pcm = vec![0.0f32; 16_000];
  /// for turn in diarizer.diarize(&pcm)? {
  ///   println!("{:>6}–{:>6} ms  Speaker {}", turn.start_ms, turn.end_ms, turn.speaker + 1);
  /// }
  /// # Ok::<(), wavo::Error>(())
  /// ```
  pub fn diarize(&self, pcm: &[f32]) -> Result<Vec<Turn>> {
    self.0.diarize(pcm)
  }

  /// The GPU or the CPU the model runs on, as [`Model::device`] reports it.
  pub fn device(&self) -> &Device {
    self.0.device()
  }
}

/// A soundtrack separation model (`DBS-TIGER-DnR`) that splits mono audio into
/// `[music, sfx, speech]` stems at its native sample rate (44.1 kHz).
///
/// Load it once with [`Separator::load`] or [`Separator::load_with`], then call
/// [`Separator::separate`] or [`Separator::separate_speech`] for each clip. Resampling to or from
/// 16 kHz for [`Model::transcribe`] is left to the caller. It is `Send` and `Sync`: share it
/// between threads, and concurrent calls take turns.
#[non_exhaustive]
pub struct Separator(Box<dbs_tiger::DbsTiger>);

impl Separator {
  /// Loads a `dbs_tiger` GGUF file on the GPU, or on the CPU when the GPU is a software one or
  /// there is none, as [`Model::load`] picks them; [`load_with`](Self::load_with) picks the
  /// backend.
  ///
  /// # Errors
  ///
  /// - [`Error::Io`]: the file can't be read.
  /// - [`Error::Model`]: not a GGUF, not a `dbs_tiger` model, or a missing or mismatched tensor or
  ///   metadata key.
  /// - [`Error::Adapter`], [`Error::Device`]: no GPU, or not one the separator can run on.
  ///
  /// # Examples
  ///
  /// ```no_run
  /// let sep = wavo::Separator::load("dbs-tiger-dnr-F16.gguf")?;
  /// let pcm = vec![0.0f32; sep.sample_rate()]; // 1 s at 44.1 kHz mono
  /// let [music, sfx, speech] = sep.separate(&pcm);
  /// # Ok::<(), wavo::Error>(())
  /// ```
  pub fn load(path: impl AsRef<Path>) -> Result<Self> {
    Self::load_with(path, Backend::Auto)
  }

  /// Loads the separator on `backend`: [`Gpu`](Backend::Gpu) the GPU [`Model::device`]
  /// describes, [`GpuAt`](Backend::GpuAt) an adapter of [`devices`], [`Cpu`](Backend::Cpu) the
  /// CPU, and [`Auto`](Backend::Auto) as [`load`](Self::load).
  ///
  /// # Errors
  ///
  /// As [`load`](Self::load); [`Error::Model`] for [`Backend::NeuralEngine`], which doesn't run
  /// this model; [`Error::Adapter`], [`Error::Device`] for no GPU, or not one the separator can
  /// run on; and [`Error::Gpu`] for a `GpuAt` index past the GPUs.
  ///
  /// # Examples
  ///
  /// ```no_run
  /// let sep = wavo::Separator::load_with("dbs-tiger-dnr-F16.gguf", wavo::Backend::Cpu)?;
  /// assert_eq!(sep.sample_rate(), 44_100);
  /// # Ok::<(), wavo::Error>(())
  /// ```
  pub fn load_with(path: impl AsRef<Path>, backend: Backend) -> Result<Self> {
    let g = gguf::Gguf::open(path.as_ref())?;
    g.check("general.architecture", &[meta::SEPARATION_ARCH])?;
    let target = ComputeTarget::resolve(backend, "the soundtrack separator runs")?;
    let inner = match target {
      ComputeTarget::Cpu => dbs_tiger::DbsTiger::from_gguf(&g)?,
      ComputeTarget::Gpu(index) => dbs_tiger::DbsTiger::from_gguf_gpu(&g, true, index)?,
    };
    Ok(Self(Box::new(inner)))
  }

  /// The sample rate in Hz expected by [`separate`](Self::separate) and returned in each stem
  /// (44 100 Hz for `DBS-TIGER-DnR`).
  pub fn sample_rate(&self) -> usize {
    self.0.config.sample_rate
  }

  /// Separates mono PCM samples at [`sample_rate`](Self::sample_rate) Hz in [-1, 1] into
  /// `[music, sfx, speech]`, each matching `pcm_44k.len()`. Empty input returns three empty
  /// vectors.
  ///
  /// Audio longer than the model's chunk window (6 s by default) is processed with uniform
  /// rectangular overlap-add.
  pub fn separate(&self, pcm_44k: &[f32]) -> [Vec<f32>; 3] {
    self.0.separate(pcm_44k)
  }

  /// Separates mono PCM samples at [`sample_rate`](Self::sample_rate) Hz in [-1, 1] and returns
  /// only the `speech` stem (`separate(pcm_44k)[2]`), matching `pcm_44k.len()`. Empty input
  /// returns an empty vector, and silence returns zeros.
  ///
  /// Audio longer than the model's chunk window (6 s by default) is processed with uniform
  /// rectangular overlap-add. Unlike [`separate`](Self::separate), this allocates only one stem
  /// buffer and runs only one inverse STFT per chunk. On CPU execution this is infallible; on GPU
  /// execution it panics if the GPU separator fails.
  ///
  /// # Examples
  ///
  /// ```no_run
  /// let sep = wavo::Separator::load("dbs-tiger-dnr-F16.gguf")?;
  /// let pcm = vec![0.0f32; sep.sample_rate()]; // 1 s at 44.1 kHz mono
  /// let speech = sep.separate_speech(&pcm);
  /// assert_eq!(speech.len(), pcm.len());
  /// # Ok::<(), wavo::Error>(())
  /// ```
  pub fn separate_speech(&self, pcm_44k: &[f32]) -> Vec<f32> {
    self.0.separate_speech(pcm_44k)
  }

  /// The GPU or the CPU the separator runs on, as [`Model::device`] reports it.
  pub fn device(&self) -> &Device {
    self.0.device()
  }
}

/// The architecture of `g`; an error naming the loader of a diarization model or a voice activity
/// detector, or the architectures wavo runs.
fn speech_to_text(g: &gguf::Gguf) -> Result<Arch> {
  let arch = g.get::<&str>("general.architecture")?;
  if diarization(g) {
    bail!("a speaker diarization model: load it with wavo::Diarizer::load");
  }

  if detector(g) {
    bail!("a voice activity detector: load it with wavo::Vad::load");
  }

  Arch::parse(arch)
}

/// Fails unless `arch` is one of the architectures wavo runs.
#[cfg(feature = "hub")]
pub(crate) fn supported(arch: &str) -> Result<()> {
  Arch::parse(arch).map(|_| ())
}

/// What a model's GGUF says about it, for [`hub`]'s models from a link.
#[cfg(feature = "hub")]
pub(crate) struct Facts {
  /// `general.architecture`, one of `ARCHS`.
  pub arch: String,
  /// `stt.variant`, transcribe.cpp's name of the model it was converted from, such as
  /// `gigaam-v4-e2e-rnnt` (Parakeet's lack the family: `tdt-0.6b-v3`).
  pub variant: Option<String>,
  /// `general.name`.
  pub title: Option<String>,
  pub languages: Vec<String>,
  /// Whether its vocabulary writes capitals and punctuation.
  pub punctuated: bool,
  /// Whether [`Options::hotwords`] steers it.
  pub hotwords: bool,
  /// Whether its tokens carry their own times, which [`Transcript::words`] gives each word.
  pub word_times: bool,
  /// Whether it has a Neural Engine program ([`Model::prepare`]).
  pub neural_engine: bool,
  /// Whether it emits speaker-attributed utterances directly ([`Model::has_speakers`]).
  pub speakers: bool,
}

/// `Model::load`'s checks of every metadata key and tensor shape on `g`'s header alone, its
/// tensors read as zeros on the CPU; the facts of a model that passes them.
#[cfg(feature = "hub")]
pub(crate) fn check(g: gguf::Gguf) -> Result<Facts> {
  let g = g.without_data();
  let model = Model::from_gguf(&g, Target::Cpu)?;
  let string = |key| Ok::<_, Error>(g.optional::<&str>(key)?.map(str::to_string));
  let mut tokens = g.optional_array::<&str>("tokenizer.ggml.tokens")?;
  if tokens.is_empty() {
    tokens = g.optional_array::<&str>("tokenizer.tokens")?;
  }
  let marks = |c: char| c.is_uppercase() || ".,?!。，？！".contains(c);
  Ok(Facts {
    arch: speech_to_text(&g)?.name().into(),
    variant: string("stt.variant")?,
    title: string("general.name")?,
    punctuated: tokens.iter().any(|t| t.chars().any(marks)),
    hotwords: match &model.family {
      Family::Gigaam(m) => m.rnnt(),
      Family::Parakeet(_) | Family::Qwen3(_) | Family::Moss(_) => true,
      Family::Whisper(_)
      | Family::Moonshine(_)
      | Family::Cohere(_)
      | Family::Canary(_)
      | Family::CanaryQwen(_) => false,
    },
    word_times: model.family.arch().meta().timing == Timing::Word,
    neural_engine: program_of(&g)?.is_some(),
    speakers: model.has_speakers(),
    languages: model.languages,
  })
}

/// Whether `g` is parakeet.cpp's GGUF of a diarization model, `parakeet.arch` `diarization`.
fn diarization(g: &gguf::Gguf) -> bool {
  g.get::<&str>("parakeet.arch").is_ok_and(|a| a == "diarization")
}

/// Whether `g` is a voice activity detector: GigaAM's, `stt.gigaam.head_kind` `vad`.
fn detector(g: &gguf::Gguf) -> bool {
  g.get::<&str>("stt.gigaam.head_kind").is_ok_and(|k| k == "vad")
}

fn neural_engine(path: &Path, g: &gguf::Gguf) -> Result<ane::Model> {
  if program_of(g)?.is_none() {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    return Err(Error::NeuralEngine(format!("{name} has no Neural Engine program")));
  }

  ane::load(path)
}

/// The index in `languages` of `code`, the language to force on a model with a token per
/// language (`tokens`: multilingual Whisper); `None` for a model of that language alone.
fn language(code: &str, languages: &[String], tokens: bool) -> Result<Option<usize>> {
  let fail = |reason: String| Err(Error::Language(format!("language {code:?}: {reason}")));
  let Some(i) = languages.iter().position(|l| l == code) else {
    return fail(match languages.len() {
      0 => "the model lists no languages".into(),
      _ => format!("not one of the model's languages: {}", languages.join(", ")),
    });
  };
  match (tokens, languages.len()) {
    (true, _) => Ok(Some(i)),
    (false, 1) => Ok(None),
    (false, n) => fail(format!(
      "the model detects its {n} languages itself and can't be told one; multilingual Whisper \
       models can"
    )),
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn language_codes() {
    let list = |codes: &[&str]| codes.iter().map(|c| c.to_string()).collect::<Vec<_>>();
    let whisper = list(&["en", "zh", "de", "he"]);
    assert_eq!(language("he", &whisper, true).unwrap(), Some(3));
    assert_eq!(language("en", &whisper, true).unwrap(), Some(0));
    let err = language("xx", &whisper, true).unwrap_err().to_string();
    assert_eq!(err, r#"language "xx": not one of the model's languages: en, zh, de, he"#);
    // Codes are case-sensitive, as in the GGUF.
    assert!(language("HE", &whisper, true).is_err());
    // A model of one language takes its own code and nothing else.
    assert_eq!(language("ru", &list(&["ru"]), false).unwrap(), None);
    assert!(language("en", &list(&["ru"]), false).is_err());
    // Parakeet v3: no language token, so not even a listed code.
    let err = language("de", &list(&["en", "de", "uk"]), false).unwrap_err().to_string();
    assert!(err.contains("detects its 3 languages itself"), "{err}");
    assert!(matches!(language("de", &[], false), Err(Error::Language(_))));
  }

  #[test]
  fn softmax_sums_to_one() {
    let p = softmax(&[1.0, 3.0, 1.0, 3.0]);
    let (hi, lo) = (1.0 / (2.0 + 2.0 * (-2f32).exp()), 1.0 / (2.0 + 2.0 * 2f32.exp()));
    for (got, want) in p.iter().zip([lo, hi, lo, hi]) {
      assert!((got - want).abs() < 1e-6, "{got}, want {want}");
    }
    // Far apart logits don't overflow.
    assert_eq!(softmax(&[1000.0, 0.0]), [1.0, 0.0]);
  }

  /// A GGUF file of string metadata only.
  fn write_gguf(path: &Path, meta: &[(&str, &str)]) {
    let string = |f: &mut Vec<u8>, s: &str| {
      f.extend((s.len() as u64).to_le_bytes());
      f.extend(s.as_bytes());
    };
    let mut f = b"GGUF".to_vec();
    f.extend(3u32.to_le_bytes());
    f.extend(0u64.to_le_bytes());
    f.extend((meta.len() as u64).to_le_bytes());
    for (key, value) in meta {
      string(&mut f, key);
      f.extend(8u32.to_le_bytes());
      string(&mut f, value);
    }
    std::fs::write(path, f).unwrap();
  }

  #[test]
  fn diarization_has_no_neural_engine_program() {
    let path = std::env::temp_dir().join(format!("wavo-{}-program.gguf", std::process::id()));
    let program = |meta: &[(&str, &str)]| {
      write_gguf(&path, meta);
      program_of(&gguf::Gguf::open(&path).unwrap()).unwrap().is_some()
    };
    assert!(program(&[("general.architecture", "parakeet")]));
    assert!(program(&[("general.architecture", "gigaam")]));
    assert!(!program(&[("general.architecture", "whisper")]));
    // parakeet.cpp's GGUF of the diarization model names its architecture parakeet too.
    assert!(!program(&[("general.architecture", "parakeet"), ("parakeet.arch", "diarization")]));
    assert!(!program(&[("general.architecture", "gigaam"), ("stt.gigaam.head_kind", "vad")]));
    assert!(!Model::prepare(&path, |_| ControlFlow::Continue(())).unwrap());
    assert_eq!(Model::prepared(&path), None);
    std::fs::remove_file(&path).unwrap();
  }

  #[test]
  fn model_and_device_are_send_and_sync() {
    fn check<T: Send + Sync>() {}
    check::<super::Model>();
    check::<super::Diarizer>();
    check::<super::Separator>();
    check::<super::Translator>();
    check::<super::TranslateOptions>();
    check::<super::Vad>();
    check::<super::Device>();
  }

  /// Token times in audio of joined ranges go back to the whole audio's.
  #[test]
  fn shifted_tokens() {
    let token = |start_ms| Token { id: 0, piece: String::new(), start_ms };
    let mut tokens: Vec<Token> = [0, 500, 1000, 1999, 2500].into_iter().map(token).collect();
    // 1–2 s and 3–4 s of the whole: 2 s of audio, the last time past its end.
    shift(&mut tokens, &[16_000..32_000, 48_000..64_000]);
    let starts: Vec<u32> = tokens.iter().map(|t| t.start_ms).collect();
    assert_eq!(starts, [1000, 1500, 3000, 3999, 4500]);

    let ranges = [16_000..32_000, 48_000..64_000];
    let mut utts = vec![
      Utterance { speaker: Some(0), start_ms: 0, end_ms: 1000, ..Default::default() },
      Utterance { speaker: Some(1), start_ms: 1000, end_ms: 2000, ..Default::default() },
      Utterance { speaker: Some(1), start_ms: 1000, end_ms: 1000, ..Default::default() },
    ];
    shift_utterances(&mut utts, &ranges);
    assert_eq!((utts[0].start_ms, utts[0].end_ms), (1000, 2000));
    assert_eq!((utts[1].start_ms, utts[1].end_ms), (3000, 4000));
    assert_eq!((utts[2].start_ms, utts[2].end_ms), (3000, 3000));
  }

  fn piece(text: &str, lang: Option<&str>, tokens: &[(&str, u32)]) -> Transcript {
    Transcript {
      text: text.into(),
      language: lang.map(str::to_owned),
      tokens: tokens
        .iter()
        .enumerate()
        .map(|(i, &(p, start_ms))| Token { id: i as u32, piece: p.into(), start_ms })
        .collect(),
      ..Default::default()
    }
  }

  #[test]
  fn joiner_resolves_language_and_joins_pieces() {
    // Empty input falls back to the model's single language when present.
    assert_eq!(Joiner::new(false).finish(Some("ru")).language.as_deref(), Some("ru"));
    assert_eq!(Joiner::new(false).finish(None).language, None);

    // Empty-text pieces keep the first piece's language instead of overriding it.
    let mut empty = Joiner::new(false);
    empty.push(piece("", Some("en"), &[]), 100);
    empty.push(piece("", Some("fr"), &[]), 500);
    assert_eq!(empty.finish(Some("ru")).language.as_deref(), Some("en"));

    // Most-heard non-empty language wins; ties keep the first language seen.
    let mut tied = Joiner::new(false);
    tied.push(piece("a", Some("de"), &[("a", 0)]), 200);
    tied.push(piece("b", Some("fr"), &[("b", 100)]), 200);
    assert_eq!(tied.finish(None).language.as_deref(), Some("de"));

    let mut weighted = Joiner::new(true);
    weighted.push(piece("hi", Some("en"), &[("hi", 0)]), 100);
    weighted.push(piece("bonjour", Some("fr"), &[("bonjour", 100)]), 150);
    weighted.push(piece("salut", Some("fr"), &[("salut", 200)]), 100);
    let out = weighted.finish(None);
    assert_eq!(out.language.as_deref(), Some("fr"));
    assert_eq!(out.text, "hi bonjour salut");
    assert_eq!(
      out.tokens.iter().map(|t| t.piece.as_str()).collect::<Vec<_>>(),
      ["hi", " bonjour", " salut"]
    );
  }

  #[test]
  fn shift_transcript_shifts_tokens_utterances_and_events() {
    let ranges = [16_000..32_000, 48_000..64_000];
    let mut t = Transcript {
      tokens: vec![Token { id: 0, piece: "a".into(), start_ms: 1000 }],
      utterances: vec![Utterance { start_ms: 500, end_ms: 1500, ..Default::default() }],
      events: vec![AcousticEvent { start_ms: 200, end_ms: 1000, ..Default::default() }],
      ..Default::default()
    };
    shift_transcript(&mut t, &ranges);
    assert_eq!(t.tokens[0].start_ms, 3000);
    assert_eq!((t.utterances[0].start_ms, t.utterances[0].end_ms), (1500, 3500));
    assert_eq!((t.events[0].start_ms, t.events[0].end_ms), (1200, 2000));
  }
}
