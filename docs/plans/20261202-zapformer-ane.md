# Zapformer on the Neural Engine

GigaAM-v4 and Multilingual-v2 on the Apple Neural Engine, as the Conformer of v3 runs there
([Neural Engine backend](completed/20261011-ane.md)): the same 15 s window, weights, prepare,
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
- [ ] ANE against GPU on the M5 and M2: warm and first call, prepare time, compiled size, energy.
- [ ] Readme, roadmap, `docs/perf.md`; results here.
