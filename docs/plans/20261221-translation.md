# Offline text translation

Offline text-to-text translation as a separate pure-Rust model type beside `Model`, `Diarizer`,
and `Vad`, translating transcripts from any Wavo speech model (including segment-timed and
speaker-attributed models) and stdin text from locally cached GGUF artifacts. `main` reads
`F32`/`F16`/`Q8_0` only (K-quants separate if needed). Initial evaluation targets RU↔EN; the
first Bazarr flow outputs English. Streaming and the desktop app are out of scope. Public API,
CLI, and `serve` changes require maintainer approval before shipping.

- [x] Hand-written RU↔EN smoke fixture (`scripts/translation/eval-v1.tsv`) and dependency-free
      corpus chrF scorer (`wavo eval-translation`).
- [x] Paired evaluation sets: hand-written RU↔EN smoke (`scripts/translation/eval-v1.tsv`),
      5-direction multilingual (`scripts/translation/eval-multilingual.tsv`), and real Wavo
      transcripts of repo samples (`scripts/translation/eval-real.tsv`: short speech,
      unpunctuated/lowercased CTC text, names, numbers, negation, silence, mixed-language drift,
      and long subtitle phrasing; no audio copied into the repo).
- [x] Model selection: compare modern small text MT GGUFs (`Hy-MT3-1.8B` Apache-2.0, 102 langs,
      `1.78 GiB` Q8_0, `HunYuanDenseV1` — close to `src/qwen3/lm.rs` except RoPE-before-QK-norm
      and Hunyuan BPE pre-tokenizer; `Hy-MT2-1.8B` regression baseline; `Index-Translate-2B`
      subtitle-specialized hybrid attention, `1.93 GiB` Q8_0; `Riva-Translate-4B-Instruct-v2`
      dense Mistral-NeMo, `4.14 GiB` Q8_0, no HE) with `Qwen3-4B-Instruct-2507` (`3.99 GiB` Q8_0)
      as a zero-arch control on existing `src/qwen3/{lm,cpu}.rs` and Qwen2 BPE. Keep
      MADLAD-400 3B (T5 encoder-decoder), `TranslateGemma-4B` (gated Gemma Terms), `Tower+ 2B`
      (noncommercial), `Translate Gemma 4 Sub E2B` (Apache-2.0, Q4_K_XL only), `Canary-1B-v2`
      (direct RU↔EN speech MT, `1.07 GiB` Q8_0), and `Index-Echo-S2TT-2B` / `OWSM v4 1B` /
      `PDO_S2TT` as benchmark comparators or watch items; separate personal local evaluation from
      upstream default-pin redistribution. Record license, pinned revision, quant format, chrF,
      human errors, cold load, first result, throughput (greedy vs recommended sampling), and
      peak combined ASR+MT memory.
- [x] Loader & tokenizer parity: validate GGUF metadata/shapes once at load, match reference
      tokenization (Unicode, byte fallback, whitespace, language/control tokens, EOS) for the
      chosen architecture.
- [x] Reusable CPU translator model beside `Model`, `Diarizer`, and `Vad` (empty input,
      unsupported pairs, context bounds, sequential reuse).
- [ ] GPU backend verification on Metal and Vulkan (Linux Vulkan RX 5700 XT verified across
      `index-translate-2b`, `hy-mt3-1.8b`, `qwen3-4b-translate`, and combined `moss-transcribe` +
      `index-translate-2b` residency; Metal/macOS and Windows/DX12 still pending).
- [x] Model catalog & cache: add pinned artifact to `hub::MODELS` with an explicit translation
      model kind excluded from speech defaults, `GET /v1/models`, and speech language routing
      (`!diarization() && !vad()`).
- [x] CLI opt-in translation for stdin text and recordings (explicit source/target semantics,
      never passing target language as an ASR hint, preserving `--vad`, `--hotwords`,
      `--clean`, and expanding `src/cli/lid.rs` coverage for multilingual ASR fallback).
- [x] Translated SRT and WebVTT preserving source cue timing (reflow overlong lines, handle
      segment-timed and piece-timed models, keep native speaker IDs and acoustic events
      separate, avoid inventing translated word timestamps, handle untimed fallback text).
- [x] Bazarr server flow: startup translator slot reusing idle eviction and `/health`,
      `POST /asr?task=translate` returning English SRT (including `encode=false`), capability
      discovery separate from native ASR, preserving `task=transcribe` and `/v1/models`.
- [ ] End-to-end offline verification, `make check`, `make test`, required model/kernel checks,
      and docs.
