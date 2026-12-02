# Zapformer on the Neural Engine

Done: 2026-12-02, PR #124

GigaAM-v4 and Multilingual-v2 on the Apple Neural Engine, as the Conformer of v3 runs there
([Neural Engine backend](20261011-ane.md)): the same 15 s window, weights, prepare,
cache and correctness rules; only the program is new.

## Decisions

- **Program.** `src/gigaam/ane.rs` also writes the Zapformer's encoder as `zap.rs` runs it on the
  GPU: frontend, stacks, out norm, late fusion and the joint's encoder projection, with the ops of
  `src/ane/conformer.rs`'s `Graph`. The v3 program doesn't change, so `GRAPH` stays.
- **Frontend.** The mel goes in as `[1][1][frames][mels]`; the three 3×3 convs and the causal
  ConvNeXt are Core ML convs with the GPU's paddings. The first two convs' outputs are zeroed past
  the audio, as the GPU's next conv sees zero padding there.
- **Stacks.** At each stack's rate (`ds` frames concatenated: a reshape) its own frame mask, key
  mask and mean row (1/n on the n frames of audio): padded frames are zeroed before a stack that
  concatenates them and before the depthwise conv, and left out of attention and the conv
  module's mean.
- **Rotary.** The table `zap.rs` builds (the checkpoint's F16 one) as a constant per stack rate.
  The q and k columns of each head are reordered at build from interleaved pairs to two halves,
  so the rotation is the Conformer's rotate-half; the same order on q and k leaves the scores as
  they are.
- **RMS norm.** `layer_norm` over `[8x, −8x]` with 64·eps, whose mean is exactly zero, so nothing
  is squared in F16 and a small eps stays a normal F16; the language's FiLM folded into the norm's
  weight and bias as on the GPU.
- **SiLU** as `x·(½ + ½·tanh(x/2))`: Core ML's `silu` is off by up to ~0.01 on the ANE, which
  changed the text of a third of Multilingual-v2's pieces (see Result).
- **Weights.** F16 where the program stays under the ~1 GiB the M2's ANE takes (v4, 0.46 GB),
  else Q8_0 linear layers as int8 per output row as for v3 (Multilingual-v2, 0.75 GB; 1.4 GB in
  F16, which the M2 runs on the CPU).
- **Correctness.** The ANE rules of AGENTS.md: `*_ane` tests within `check_ane`'s tolerances, and
  `make compare` of ANE against GPU on an hour of Russian speech for both models: WER ≤ 0.2%, the
  same text on ≥ 95% of the 2–15 s pieces. Since #125, the ANE is held to FLEURS's transcripts
  instead (`scripts/wer.py run --backend ane`): no more errors than the GPU within the noise.
- **Backend choice.** `Backend::Auto` takes the ANE for GigaAM, now v4 and Multilingual-v2 too;
  measured against the GPU on the M2 and M5 before it stays so.

## Tasks

- [x] GigaAM-v4's program; `gigaam_v4_e2e_rnnt_ane` within `check_ane`.
- [x] Multilingual-v2: Swish activations, FiLM, late fusion; `gigaam_multilingual_v2_e2e_rnnt_ane`.
- [x] `program()`, `ModelInfo::neural_engine`, the rustdoc: Zapformer models prepare on `wavo pull`.
- [x] Corpus check on the M5 and M2 (`make compare`).
- [x] ANE against GPU on the M5 and M2: warm and first call, prepare time, compiled size, energy.
- [x] Readme, roadmap, `docs/perf.md`; results here.

## Result

Warm `wavo bench` medians, ms, ANE / GPU, on `ru` 4.5 s, `jfk` 11 s, `ru-long` 33.8 s and `dots`
35.3 s (three 15 s pieces on the ANE):

- gigaam-v4: M2 31 / 35, 36 / 71, 113 / 195, 120 / 202
- gigaam-multilingual-v2: M2 86 / 95, 103 / 221, 310 / 585, 338 / 625
- M5, `jfk` and `ru-long`, the three models in turn on a cool machine: v3 37 / 35, 110 / 99; v4
  30 / 29, 97 / 81; Multilingual-v2 88 / 86, 242 / 230. The M5's GPU keeps up with its ANE.
- first call on `jfk`: v4 42 / 80 (M2), 35 / 38 (M5); Multilingual-v2 114 / 249, 91 / 106
- an hour of Russian on the M2: v4 15 / 25 s, Multilingual-v2 40 / 73 s
- energy per `jfk` call, the accelerator net of idle: v4 0.21 / 0.69 J (M2), 0.11 / 0.33 J (M5);
  Multilingual-v2 0.61 / 2.22 J, 0.19 / 0.82 J
- cold prepare: v4 12.7 s (M2), 32.7 s (M5), peak 0.7 GB, 460 MB compiled; Multilingual-v2 27.3 s,
  24.5 s, peak 1.0 GB, 750 MB compiled

FLEURS on
the M5, clips up to 15 s, wrong words per 100 against the transcripts: v4 4.17 / 4.19 over Russian
and English, Multilingual-v2 3.64 / 3.64 over 8 languages, within #125's bounds. Past 15 s the
cuts cost about a point: v4 4.81 / 3.61 on Russian.
