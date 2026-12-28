## v0.11.1 – 2026-12-28

### Improvements

- Improved speed on Intel and AMD CPUs with VNNI: on two cores of an Intel N100, 30s of Russian take 3.4s with `gigaam-v3` instead of 6s and 4.7s with `parakeet-v3` instead of 9s; loading takes a little longer, and a word or a comma may differ from the GPU's text (#169)

**Full Changelog**: https://github.com/vladkens/wavo/compare/v0.11.0...v0.11.1

---

## v0.11.0 – 2026-12-28

### Features

- Added `gigaam-v4-dev` (0.26GB): a GigaAM v4 fine-tune for developers' Russian with English terms (#167)
- Added `GET /models` to `wavo serve`: what each downloaded model can do, such as its languages, word times and hotwords (#152, by @mjc)
- Added language routing to `wavo serve`: a request with `language` and no model of wavo's, or with `model=auto`, gets a downloaded model that transcribes that language (#152, by @mjc)

### Fixes

- Fixed `wavo serve` rejecting a `language` sent to a model that detects it itself, such as `parakeet-v3`: a language the model knows is now accepted (#152, by @mjc)
- Fixed wavo failing to start on GPUs with little workgroup memory, such as the PowerVR ones in some Android phones (#159, by @mjc)
- Fixed a wrong word in Hebrew Whisper on recent Intel and AMD CPUs (#153, by @mjc)

### Improvements

- Improved speed on ARM phones and other ARM CPUs: on a Nothing Phone 2a Plus, `gigaam-v3` transcribes 11s of Russian in 0.7s instead of 3.8s; a word or a comma may differ from the text on other machines (#154, by @mjc, #165, #166)
- Improved speed on the CPU: `gigaam-v3` is 2.2× faster on an M1 and 1.6× on a Ryzen 5 8600G (#154, by @mjc)
- Improved speed on AMD GPUs under Linux: 1.8–2.3× on a Radeon 760M (#155, by @mjc)
- Improved speed on NVIDIA GPUs: `gigaam-v3` 1.2× and `parakeet-v3` 1.4× on an RTX 4060 (#155, by @mjc, #163)

**Full Changelog**: https://github.com/vladkens/wavo/compare/v0.10.0...v0.11.0

---

## v0.10.0 – 2026-12-18

### Features

- Added custom models from a Hugging Face link: `wavo pull` takes a link to a GGUF of a family wavo runs, such as a fine-tune of GigaAM, says what it is or why it can't run it before downloading anything, and `wavo run`, `serve`, `list` and `rm` take it as `OWNER/REPO/FILE`; in the library, `Hub::inspect`, `Hub::lookup`, `Hub::pull_model` and `ModelInfo::custom` (#150)
- Added Qwen3-ASR, `qwen3-asr-0.6b` (0.85GB) and `qwen3-asr-1.7b` (2.19GB): 30 languages, Chinese and Cantonese above all (#142)
- Added `HF_TOKEN`: when set, downloads get an account's higher rate limit, and private or gated custom models open (#143, #150)

### Fixes

- Fixed `wavo pull` failing at once when the Hub rate-limits it: it now waits as long as the Hub asks and retries, and the library's `Progress::waiting` reports the wait (#143)
- Fixed GigaAM v4 dropping short words mid-phrase: on 1000 dictations it loses 0.43% of words, not 1.26% (#146)
- Fixed diarization giving short extra speakers, of half a second, when a voice briefly doesn't match its own: a voice with less than 5 s of speech, or 2% of the audio's speech, is no speaker now (#148)

### Improvements

- Improved downloads: every file pulled is checked against its SHA-256, so a corrupt download is an error, not a broken model (#150)
- Improved loading of damaged or crafted model files: an error instead of a crash or a huge memory allocation (#150)

**Full Changelog**: https://github.com/vladkens/wavo/compare/v0.9.0...v0.10.0

---

## v0.9.0 – 2026-12-10

### Features

- Added Cohere Transcribe 2, `cohere-v2-nano` (0.53GB) and `cohere-v2` (2.35GB): 14 languages, cased and punctuated, with the fewest errors of all wavo's models in each of them; `hub::best_for` now picks `cohere-v2` for these languages (#139)
- Added clean transcripts without fillers, repetitions and false starts for Cohere Transcribe 2: `wavo run --clean`, `wavo serve --clean`, the `clean` request field and `Options::clean` in the library (#139)
- Added the Neural Engine for `cohere-v2-nano` on a Mac: an hour of audio 1.3× faster than on the GPU, with 40% less energy (#139)

### Fixes

- Fixed GigaAM's RNN-T models losing the first word when the audio starts right on the speech, as in dictation (#138)
- Fixed a space inserted between the pieces of long Chinese and Japanese audio, with Whisper too (#139)

### Improvements

- Improved model loading on the Neural Engine: about 14% faster for GigaAM and Parakeet (#140)

**Full Changelog**: https://github.com/vladkens/wavo/compare/v0.8.0...v0.9.0

---

## v0.8.0 – 2026-12-07

### Breaking Changes

- `Options` is no longer `UnwindSafe` or `RefUnwindSafe`, since it can now hold a voice activity detector (#136)

### Features

- Added `--vad` to `wavo run` and `wavo serve` for meetings and other long recordings with pauses: GigaAM's voice activity detector (`gigaam-vad`, 2.9MB) finds the speech, and the model transcribes only that, losing fewer words after long pauses (#136)
- Added `wavo::Vad` and `Options::vad` to the library, so `Model::transcribe_long` cuts long audio the same way (#136)

**Full Changelog**: https://github.com/vladkens/wavo/compare/v0.7.2...v0.8.0

---

## v0.7.2 – 2026-12-06

### Features

- Added `Transcript::words()` to the library: each word of a transcript with its start and end times, as fine as the model's timing (#133)

### Fixes

- Fixed an empty speaker line, with no text, that `wavo run --diarize`, `wavo serve`'s `diarized_json` and the library's `Transcript::utterances` could give (#133)

**Full Changelog**: https://github.com/vladkens/wavo/compare/v0.7.1...v0.7.2

---

## v0.7.1 – 2026-12-04

### Improvements

- Pinned each model to the exact file wavo was tested with, so a new upload to the model's repository or another program updating the Hugging Face cache can't break wavo (#131)

### Fixes

- Fixed a false warning from `wavo pull nemotron-diarization` on a Mac: the diarization model has no Neural Engine path to prepare (#131)

**Full Changelog**: https://github.com/vladkens/wavo/compare/v0.7.0...v0.7.1

---

## v0.7.0 – 2026-12-03

### Features

- Added Sber's GigaAM v4 and Multilingual v2 models, `gigaam-v4` and `gigaam-multilingual-v2` (#120, by @kalpakprod)
- Added the Neural Engine for GigaAM v4 and Multilingual v2 (#124)
- Added hotwords: names and terms to favor with Parakeet and GigaAM's RNN-T models, in the library, `wavo run --hotwords` and `wavo serve` (#129)
- Added a one-line install script for macOS and Linux (#128)

### Improvements

- Improved GigaAM v3's accuracy on the Neural Engine (#127)
- Improved `wavo --help` to list only the commands; each command's options are in `wavo help <command>` (#129)

**Full Changelog**: https://github.com/vladkens/wavo/compare/v0.6.0...v0.7.0

---

## v0.6.0 – 2026-11-18

### Features

- Added speaker diarization: who speaks when, up to 8 speakers, in text, JSON and subtitles (#100, #105)
- Added a CPU backend: every model runs without a GPU, with the same text (#104)
- Added a Docker image for Linux, with Intel and AMD GPU support (#116)
- Added language detection, in the library and for Bazarr (#77)
- Added the `gigaam-multilingual` and `parakeet-uk` models (#97, #98)
- Added `wavo devices` and `--device` to pick a GPU (#103)
- Added `--unload-after` to free idle models in `wavo serve` (#99)

### Improvements

- Improved subtitles to follow Netflix's style guide: two short lines, cut at sentences and pauses (#108)

### Fixes

- Fixed words glued together on long audio with GigaAM's character models (#102)

**Full Changelog**: https://github.com/vladkens/wavo/compare/v0.5.0...v0.6.0

---

## v0.5.0 – 2026-11-09

### Features

- Added `ModelInfo::wer`, `ModelInfo::speed` and `hub::best_for`: the error rate of every model on each of its languages, measured on FLEURS, and its speed relative to `whisper-turbo`, so apps can pick the best model for a language (#89, #93, #94)
- Added installation with Homebrew on macOS and Linux: `brew install vladkens/tap/wavo` (#92)
- Added `--backend auto|gpu|ane` to `wavo serve`, as in `wavo run` (#86)

### Fixes

- Fixed Parakeet losing text on some clip lengths: a 5s clip could come back empty and a 10s clip could lose its last words (#90)
- Fixed GPUs without fast matrix kernels misreading some words, seen with the Hebrew Whisper model (#88, by @mjc)
- Fixed two programs on one Mac, such as an installed app and a dev build, falling back to the GPU instead of the Neural Engine until a restart (#95)

### Docs

- Added a comparison of wavo with FluidAudio, transcribe.cpp, parakeet.cpp, parakeet-mlx and sherpa-onnx in speed and energy, and a table of the best model for each language (#86, #89)

**Full Changelog**: https://github.com/vladkens/wavo/compare/v0.4.0...v0.5.0

---

## v0.4.0 – 2026-11-04

### Breaking Changes

- `wavo` now transcribes with `parakeet-ultra` by default instead of `parakeet-v3`: Moondream's retraining of Parakeet v3 with fewer errors in each of its 25 languages, at the same speed (#70)
- `Model::transcribe` returns `Error::AudioTooLong` for GigaAM and Moonshine audio longer than 1.5 times their window instead of failing on the GPU or losing text; use `Model::transcribe_long` for long audio (#54, by @Dtatarchuk)

### Features

- Added `wavo serve`, a local server with OpenAI's transcription API (`/v1/audio/transcriptions`, `/v1/models`), an optional API key and limits on request size and audio length (#67)
- Added `POST /asr` and `GET /status` to `wavo serve`, the API of whisper-asr-webservice, so Bazarr can generate subtitles through wavo (#72)
- Added a Neural Engine backend on Apple Silicon for Parakeet and GigaAM: about 2× faster on 11 s clips, ~10× less memory and ~6× less energy per call than the GPU; `wavo pull` compiles the model once, `--backend auto|gpu|ane` picks the backend, and compiled models of deleted files are cleaned up in the background (#37, #73)
- Added the `parakeet-ultra` model (#65)
- Added Hebrew models: ivrit.ai's Whisper turbo fine-tune (`whisper-turbo-he`) and a Parakeet v3 fine-tune (`parakeet-he`) (#64)
- Added `--language` and `Options::language` to set the speech language for Whisper models instead of detecting it (#61)
- Added `Model::transcribe_long`, which splits long audio at pauses and reports each piece to a callback that can cancel, and `wavo::split` (#66, #74)
- Added `Model::languages`, `Model::takes_language` and `Error::is_fatal` for apps (#74)
- Added `Hub::resolve`, `Hub::downloaded` and the `langs`, `family`, `maker` and `card` fields of `ModelInfo` (#53, #75)
- Added `ModelInfo::neural_engine` and `Device::warning`, so apps can mark the models that run on the Neural Engine and show the slow software-GPU warning (#81)
- Added `wavo debug`, which prints the system, its GPUs, kernel tiers and models for bug reports (#58)

### Fixes

- Fixed garbage output from Parakeet GGUFs that store decoder tensors as F32 or F16, and Parakeet and GigaAM printing byte tokens such as `<0xD7>` literally instead of the characters they spell (#56)
- Fixed `wavo pull` hanging forever on a stalled connection: it now times out and retries (#68)
- Fixed building wavo with ureq 3.5 (#69)
- Fixed resuming downloads on Windows when a server ignores range requests (#51)
- Fixed loading Whisper fine-tunes whose GGUF has no suppress-token lists (#53)

### Improvements

- Improved CLI errors for mistyped file names, extra arguments and silent audio (#62)

**Full Changelog**: https://github.com/vladkens/wavo/compare/v0.3.1...v0.4.0

---

## v0.3.1 – 2026-10-14

### Features

- Added `Model::device()`, which tells which API (Metal, Vulkan, DX12) and which GPU a loaded model runs on; `wavo bench` prints it (#49)
- Added a DirectX 12 fallback on Windows machines without a Vulkan driver, such as virtual machines; it shipped in 0.3.0 but was missing from its notes (#46)

### Fixes

- Fixed a crash at the first transcription on software renderers such as WARP in Windows virtual machines (#48)

**Full Changelog**: https://github.com/vladkens/wavo/compare/v0.3.0...v0.3.1

---

## v0.3.0 – 2026-10-14

### Features

- Added a fast path for Apple M5 and newer GPUs that runs matrix math on their neural accelerators through the Metal 4 tensor API, about twice as fast as before on GigaAM, Parakeet and Whisper (#43)
- `wavo rm` and `Hub::remove` now also delete models that `hf` keeps in its shared blob store, once no other model uses the file (#41)

### Improvements

- Improved Whisper speed on NVIDIA GPUs about 3× and Moonshine's speed and memory everywhere with flash attention (#36)
- Improved Whisper decoding speed on NVIDIA GPUs (#38)
- Improved the first transcription after loading a model on discrete GPUs, e.g. Parakeet on an RTX 4060 from ~100 to ~77 ms (#44)
- Improved speed on integrated and other GPUs without fast kernels: Parakeet about 1.6–2× faster on an Intel N100 (#45)

### Docs

- Updated the readme with per-machine speed numbers (Apple M2 and M5, RTX 4060, Intel N100), how wavo is made and tested, and credits (#42)

**Full Changelog**: https://github.com/vladkens/wavo/compare/v0.2.0...v0.3.0

---

## v0.2.0 – 2026-10-12

### Breaking Changes

- Marked the library's `Transcript`, `Token` and `Error` as non-exhaustive, so code outside wavo can no longer build them with struct literals or match them without a wildcard (#21)

### Features

- Added `wavo AUDIO` as a shortcut for `wavo run AUDIO`; `wavo run` now offers to download a missing model, and `-y` downloads it without asking (#29)
- Added Moonshine tiny and base models for fast English transcription (#30)
- Added the other Whisper models: tiny, base, small, medium and their English-only versions, large, large-v2, large-v3 and Breeze-ASR-25 for Taiwanese Mandarin (#20)
- Added model downloads to the library: `wavo::hub` behind the `hub` feature finds, downloads and removes models in the Hugging Face cache (#21)
- Added downloading several models at once with `wavo pull` (#17)
- Added progress bars for `wavo pull` and `wavo run` (#18)
- Added prebuilt binaries for macOS, Linux and Windows on GitHub releases, and builds of the latest code in the dev release (#9, #32)

### Improvements

- Improved speed on NVIDIA GPUs by 10–40% with tensor cores (#28)
- Improved model load time by about half, so dictation with a model loaded per recording finishes sooner (#24)
- Improved downloads to retry and resume after a dropped connection (#19)

**Full Changelog**: https://github.com/vladkens/wavo/compare/v0.1.0...v0.2.0

---

## v0.1.0 – 2026-10-10

### Features

- Added local speech-to-text with Parakeet TDT v2 and v3, plus GigaAM v3 E2E-RNNT, E2E-CTC, RNNT and CTC models.
- Added Whisper large-v3-turbo for multilingual transcription with segment timestamps ([#8](https://github.com/vladkens/wavo/pull/8)).
- Added GPU acceleration through Metal on Apple Silicon and Vulkan on Linux and Windows ([#5](https://github.com/vladkens/wavo/pull/5), [#7](https://github.com/vladkens/wavo/pull/7)).
- Added a pure Rust library for loading models and transcribing audio into text and timestamped tokens, with optional CLI dependencies ([#2](https://github.com/vladkens/wavo/pull/2)).
- Added `pull`, `list` and `rm` commands to manage models in the shared Hugging Face cache, plus `run` for offline transcription and `bench` to measure speed ([#2](https://github.com/vladkens/wavo/pull/2)).
- Added WAV, MP3, M4A/AAC, FLAC and Ogg/Vorbis input with automatic downmixing and resampling ([#2](https://github.com/vladkens/wavo/pull/2)).
- Added plain text, timestamped JSON and SRT subtitle output, with one subtitle cue per Whisper segment ([#2](https://github.com/vladkens/wavo/pull/2), [#10](https://github.com/vladkens/wavo/pull/10)).
- Added automatic splitting of long recordings at pauses, with `--segment` to control or disable splitting ([#3](https://github.com/vladkens/wavo/pull/3)).

**Full Changelog**: https://github.com/vladkens/wavo/commits/v0.1.0
