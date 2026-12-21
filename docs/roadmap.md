<!-- For agents, not for people. -->

# Roadmap

Priority models: GigaAM v3 e2e-rnnt (Russian) and Parakeet TDT V2 (English). Work on one model
at a time: port it, match the reference exactly, make it fast, move on. Tick a phase when done.

Open:

- **Moonshine:** fast (phase 16), the language fine-tunes (17), the streaming variants one-shot
  (18, optional). [Plan](plans/20261011-moonshine.md)
- **Cohere Transcribe 2** (nano and 2B, 14 languages, `clean` transcripts): word times from its
  CTC and boundary heads (task 7); the portable flash kernel for heads over 64 dims (other GPUs
  than Apple's). [Plan](plans/20261208-cohere.md)
- **Qwen3-ASR** (0.6B and 1.7B, 30 languages, Chinese and Cantonese above all): the prompt's
  rows through the GEMM at small M (1.7B `jfk` 665 against transcribe.cpp's 623 ms on the M5,
  a 5 s clip 832 against 692 on the M2, where 70 rows take 156 ms against its ~80;
  `docs/perf.md`), a decode step over the time to read its weights, the 1.7B's load (265
  against 149 ms), word times from Qwen3-ForcedAligner, the Neural Engine.
  [Plan](plans/completed/20261211-qwen3-asr.md)
- **MOSS-Transcribe-Diarize** (`moss-transcribe`, 0.9B, 32 languages, joint transcription, native
  speakers and non-speech events, GPU and CPU, 120 s overlapping windows): decouple from the F16
  subgroup encoder branch, measure FLEURS WER and speed scores (`results/` and `src/hub/scores.rs`),
  word times from Qwen3-ForcedAligner, and ZTSS/EAGLE speculative decoding.
- **Fast kernels beyond Apple.** The GEMM on F16 16×16 cooperative matrices runs on NVIDIA
  (#28, [plan](plans/completed/20261011-nvidia-fast.md)): 10–40% faster on an RTX 4060, Parakeet ahead of
  transcribe.cpp; flash attention on them and a portable one (#36) put Whisper ahead too, and the
  first call after load on a discrete GPU within a few ms of later ones. Open: the
  rest of the [speed plan](plans/20261012-speed.md), the tier on AMD and Intel Arc, and the Linux
  plan's portable-encoder items. On Apple M5 and newer the GEMM runs on the Metal 4 tensor API:
  GigaAM, Parakeet and Whisper 1.5–1.9× faster there, ahead of transcribe.cpp on every model.
- **Hotwords, more:** Whisper (the same hook in its CPU-side search, against the reference's
  prompt) and the CTC heads (NeMo's word spotter). [Plan](plans/20261202-phrase-boost.md)
- **Server, more:** the Wyoming protocol (Home Assistant).
- **Diarization, more:** the low-latency streaming presets, the Neural Engine (fixed shapes).
- **Fast build.** The in-house FFT replaced `rustfft` (#15); left: wgpu features per target.
  [Plan](plans/20261010-fast-build.md)
- **Other engines.** Measure wavo against the other ways to run the same models on a Mac, not
  only transcribe.cpp. [Plan](plans/20261010-other-engines.md)
- **GPU headroom on Parakeet.** Core ML on the same M2 GPU takes 8–15% less time end to end
  (FluidAudio GPU 134 vs wavo 145 ms on jfk, 372 vs 437 ms on dots). Profile our encoder against
  it and close the gap.
- **Auto language** (#31): `wavo run`, `serve` and wavo-app pick the downloaded model for the
  spoken language. [Plan](plans/20261116-auto-language.md)
- **Subtitles for Bazarr, Plex and Jellyfin.** [Plan](plans/20261116-subtitles.md)
- **GigaAM on the Neural Engine** in overlapping windows with one decode, as Parakeet (#78):
  its 15 s pieces break sentences too. On FLEURS's Russian clips over 15 s, wrong words per 100
  on the ANE against the GPU in one pass: v3 6.1 / 5.8, v4 4.8 / 3.6, Multilingual-v2 4.7 / 3.7.
- **Other kinds of models,** each its own type beside `Model`, `Diarizer` and `Vad`, not a mode
  of a speech model; `ModelInfo` gains the kind later, additively (`diarization()` and `vad()`
  stay):
  - translation (#83): a separate model from the text, for every speech model; candidates
    NLLB, MADLAD-400, small LLMs, to research;
  - text cleanup, text to text: punctuation, numbers as digits (#78; wavo-app's Russian rules),
    filler words;
  - speaker names: a voice-print model and a sample per person, as OpenAI's
    `known_speaker_names` and `known_speaker_references`; then names in SRT and WebVTT `<v>`.

Later research: **accuracy against the originals.** Plan: [docs/plans/20261011-accuracy.md](plans/20261011-accuracy.md).

Later, only on request: streaming, slowing fast speech down before recognition
(pitch-keeping time-stretch such as WSOLA; first measure WER on samples sped up with ffmpeg
`atempo`, with and without slowing them back down). `parakeet-unified-en-0.6b` comes with
streaming: its value is one model for offline and low-latency streaming; it was tried in #65
(branch history).
