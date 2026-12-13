# Qwen3-ASR, more

What #142 left, on the person's request: Linux and Windows, speed on short clips, word times, the
Neural Engine. Follow `AGENTS.md`; read `docs/perf.md` before speed work.

## Goal

- Qwen3-ASR's fixtures and every other model's exact on Linux (mele, Intel N100, Vulkan) and
  Windows (win, RTX 4060, Vulkan and DX12), as on the Mac.
- Against transcribe.cpp 0.6.0, the same Q8_0 GGUF and WAV: `scripts/speed.py`'s 5 s phrase on
  the M2 and `jfk` warm on the M5 at least on par for both variants, the 1.7B's load too; else
  the gap goes to the person. Today on the M2 0.54 / 1.20 s against 0.49 / 0.89 s.
- Word times for Qwen3-ASR from Qwen3-ForcedAligner, within one class (80 ms) of Qwen's own
  aligner.
- The encoder on the Neural Engine where it measurably helps; else the numbers go to the person.

## Model facts

- Qwen3-ForcedAligner-0.6B (Apache-2.0): transcribe.cpp 0.6.0 has no such family (its issue
  #200), so the GGUF is a fork's, in transcribe.cpp's layout: `Adit2K/Qwen3-ForcedAligner-0.6B-gguf`
  @ b2b125c, `Qwen3-ForcedAligner-0.6B-Q8_0.gguf`, 994 515 296 B, `general.architecture`
  `qwen3_forced_aligner`, keys `stt.qwen3_forced_aligner.*`, tensors named as Qwen3-ASR's.
- Encoder 24 × 1024 (16 heads, ffn 4096), LM 28 × 1024 (GQA 16/8 × 128, ffn 3072), vocab
  152 064 untied, and `dec.classify_head` 1024 → 5000 classes of 80 ms (up to 400 s per pass).
- Qwen's `qwen_asr/inference/qwen3_forced_aligner.py`: the transcript into words (letters,
  digits and `'` kept; CJK characters one word each; Japanese by nagisa, Korean by soynlp), the
  prompt `<|audio_start|>` + audio rows + `<|audio_end|>` + each word followed by two
  `<timestamp>` tokens, with no chat template; one causal pass, the head's argmax at each
  `<timestamp>` row times 80 ms; then the times off the longest non-decreasing run are filled
  from their neighbours (`fix_timestamp`), start and end per word.
- Languages: the GGUF's 9 (zh, yue, en, de, es, fr, it, pt, ru); Japanese and Korean need
  nagisa's and soynlp's dictionaries and stay out.

## Tasks

- [ ] 1. Linux: every model's tests on mele at main (`make test-all`).
- [ ] 2. Windows: the same on win, Vulkan and DX12.
- [ ] 3. Profile a 5 s clip per pass on the M2 and the M5: the prompt's rows through the GEMM at
  small M, the decode step's dispatches, the 1.7B's load; close what the profile shows, each
  kept with its gain and every model's tests on each kernel tier.
- [ ] 4. `scripts/speed.py` again on the M2; `docs/benchmarks.md`, `docs/perf.md`.
- [ ] 5. Fixtures from Qwen's aligner (`qwen_asr`, on m2) by a script, as GigaAM's VAD's:
  `jfk`, `zh-short`, `yue`, `dots`, word times per clip.
- [ ] 6. The API for word times with Qwen3-ASR, agreed with the person before it is written.
- [ ] 7. `qwen3-forced-aligner-0.6b` in `hub::MODELS` and `src/qwen3/`: the words, the prompt,
  one pass, the head, the fix; GPU and CPU; the fixtures exact.
- [ ] 8. The encoder on the Neural Engine, as Cohere nano's; `*_ane` tests and `scripts/wer.py
  --backend ane`; kept only with a measured gain on the 5 s phrase or its energy.
- [ ] 9. `docs/models.md`, `docs/roadmap.md`.
