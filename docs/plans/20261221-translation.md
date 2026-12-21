# Offline text translation

Offline text-to-text translation as a separate pure-Rust model type beside `Model`, `Diarizer`,
and `Vad`, translating transcripts from any Wavo speech model (including segment-timed and
speaker-attributed models) and stdin text from locally cached GGUF artifacts. `main` reads
`F32`/`F16`/`Q8_0` only (K-quants separate if needed). Initial evaluation targets RU↔EN; the
first Bazarr flow outputs English. Streaming and the desktop app are out of scope. Public API,
CLI, and `serve` changes require maintainer approval before shipping.

- [x] Hand-written RU↔EN smoke fixture (`scripts/translation/eval-v1.tsv`) and dependency-free
      corpus chrF scorer (`scripts/translation-eval.py`).
- [ ] Licensed paired evaluation set (clean text + Wavo transcripts, including short speech,
      unpunctuated/lowercased text, names, numbers, negation, silence, mixed-silence language
      drift, and long subtitle cases); keep audio out of the repo.
- [ ] Model selection: compare a small redistributable Qwen3-compatible text MT GGUF (reusing
      `src/qwen3/lm.rs` + `src/qwen3/cpu.rs` and Qwen BPE in `src/whisper/tokenizer.rs`)
      against MADLAD-400 3B (T5 encoder-decoder, needs encoder + cross-attention +
      SentencePiece parity), with NLLB-200 distilled 600M (CC-BY-NC-4.0) and Canary-1B v2
      (audio-only) as research comparators; record license, pinned revision, quant format, chrF,
      human errors, cold load, first result, throughput, and peak combined ASR+MT memory.
- [ ] Loader & tokenizer parity: validate GGUF metadata/shapes once at load, match reference
      tokenization (Unicode, byte fallback, whitespace, language/control tokens, EOS) for the
      chosen architecture.
- [ ] Reusable CPU translator model beside `Model`, `Diarizer`, and `Vad` (empty input,
      unsupported pairs, context bounds, sequential reuse).
- [ ] GPU backend verification on Metal and Vulkan (output tolerance vs CPU, cold load,
      throughput, peak combined memory).
- [ ] Model catalog & cache: add pinned artifact to `hub::MODELS` with an explicit translation
      model kind excluded from speech defaults, `GET /v1/models`, and speech language routing
      (`!diarization() && !vad()`).
- [ ] CLI opt-in translation for stdin text and recordings (explicit source/target semantics,
      never passing target language as an ASR hint, preserving `--vad`, `--hotwords`,
      `--clean`, and expanding `src/cli/lid.rs` coverage for multilingual ASR fallback).
- [ ] Translated SRT and WebVTT preserving source cue timing (reflow overlong lines, handle
      segment-timed and piece-timed models, keep native speaker IDs and acoustic events
      separate, avoid inventing translated word timestamps, handle untimed fallback text).
- [ ] Bazarr server flow: startup translator slot reusing idle eviction and `/health`,
      `POST /asr?task=translate` returning English SRT (including `encode=false`), capability
      discovery separate from native ASR, preserving `task=transcribe` and `/v1/models`.
- [ ] End-to-end offline verification, `make check`, `make test`, required model/kernel checks,
      and docs.
