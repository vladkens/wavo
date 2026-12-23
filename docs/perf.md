<!-- For agents, not for people. -->

# Performance

The log of every optimization attempt, kept or rejected, so that no idea is tried twice without
knowing it. Read it before speed work and add each attempt to the Log. Current speed is the
readme's Speed table; a task's benchmark numbers go in its plan's "## Result" section and its PR.

Measure with `wavo bench` against the reference's `transcribe-bench` on the same GGUF and WAV: at least 10 warm calls, median and min, A/B/A back to back, one GPU job at a time; when the two A runs differ by more than 3%, rerun later instead of concluding. For text agreement and speed on many recordings, use `make compare`.

Unless stated: Apple M2 (8 CPU and 10 GPU cores, 24 GiB), macOS 27, wgpu 30.0.1 on Metal, warm
medians without model load, against transcribe.cpp 5bb2deb on Metal on the same Q8_0 GGUF. Clips:
GigaAM `ru` 4.5 s, `ru-short` 11 s, `ru-long` 33.8 s; Parakeet `jfk` 11 s, `dots` 35.3 s,
`jobs-silence` 5.3 s, for V3 `jfk`, `ru-short` and `uk-short`; Whisper `jfk` (one 30 s window).
Numbers a / b / c follow that clip order.

## How each family runs

**GigaAM.** Load reads the GGUF header and streams each tensor from the file into weight buffers
mapped on unified memory (no staging copy), on a discrete GPU into wgpu staging buffers whose
copies are submitted every 16 MB while the rest loads; weights stay Q8_0/Q4_K/F16 on the GPU,
Q8_0 scales as f16. Apart from those copies, load runs nothing on the GPU but the fast-kernel probes,
in one submission. Metal caches compiled pipelines across runs by shader source, so new shaders
cost 0.2–0.4 s once. Per call: CPU log-mel
(autovectorized 8-frame real mixed-radix FFT, compact sparse mel dot + Estrin `ln`, 4 threads on
longer clips), then the encoder over an arena sized for the longest input so far,
bind groups cached per dispatch: one submission with the fast kernels, one per layer on the
portable path (`Pass::layers`). The fast kernels (cooperative-matrix GEMM on f16 operands with
Q8_0/F16 dequantized while staging and W rounded to f16 as the reference does, barrier-free flash
attention with the output in registers, one subgroup per row for LayerNorm and the conv module)
each turn on after a probe dispatch. On NVIDIA GPUs, which have 16×16 F16 matrices instead of
8×8 F32 ones, the GEMM (a GEMM of fewer than 16 such workgroups runs the portable one) and flash
attention (its own kernel, `flash_f16.wgsl`, on f16 operands) are fast; without cooperative
matrices attention is the portable flash kernel. On Apple M5 and newer every GEMM runs on the
Metal 4 tensor API instead, on the GPU's neural accelerators (`gemm_tensor.metal`, an MSL module
passed through wgpu): a `cast` dispatch writes a as f16, the GEMM reads it from device memory with
W staged as half and accumulates in F32, so it rounds as the 8×8 kernel does; on M1–M4 the
GEMM is `gemm_simd.metal`, simdgroup 8×8 matrices on f16 a and W in threadgroup memory. The head's linear layer is the last GEMM: the joint's encoder
projection for RNN-T, the logits (rows padded to 64) for CTC. The RNN-T loop (LSTM, joint, argmax)
runs on one CPU thread with NEON (AVX2 + FMA on x86) tiles that score two frames per pass over the
joint weights; CTC is an argmax and collapse per frame.

**Parakeet.** The shared Conformer block (`src/conformer.rs`) with relative attention: one GEMM for
`[q | k | v]` whose epilogue writes `[q + u | k | v | q + v]`, `P = linear_pos(pos_emb)` per block,
then flash attention that scores each 16-query × 64-key block against the 80 positions it needs
and skews them onto the keys in shared memory (Apple), or the portable flash kernel, which reads
the 63 position rows of a 32 × 32 block and indexes each score's row directly. The sinusoidal table is cached on the CPU for the
longest T so far; its 2T + 15 rows are written per call. Subsampling runs in 8 chunks of output
rows, with conv0 + ReLU fused into the first depthwise conv and the pointwise convs through the
GEMM; BatchNorm is folded into a per-channel affine at load. The TDT loop and two LSTM layers run
on the CPU. Q8_0 stays packed (`cpu::Q8`: int8 values and an f32 scale per 32) and is dequantized
in NEON or AVX2 registers. Q4_K stays packed (`cpu::Q4K`: nibbles, and `d·scale` and `dmin·min`
as f32 per 32) and is dequantized in AVX2 registers, or one row at a time elsewhere. `q·d` and
`code·d − m` are exact in f32 and the lanes are `dot`'s, so results equal the F32 path bit for
bit. A step's LSTM (6.6 MB) and V3 joint (5.2 MB) fit in the performance cores' 16 MB L2. Each
product goes out in blocks of 64 rows to the caller and up to three persistent workers (running
inline on the caller if all pools are busy) that take the next block when free (`matvecs`); a layer's `Wx·x` and `Wh·h`
share one queue.

**Whisper.** CPU log-mel; per 30 s window one submission: the conv stem (im2col and GEMM with GELU,
conv2 added onto the positions), pre-LN blocks with one `[q | k | v]` GEMM and flash attention, the
cross `[K | V]` of every decoder layer packed into F16 caches, and the SOT step. Shapes are fixed
(1500 frames, 448 positions), so the arena is allocated at load. The decoder runs on the GPU, one
pass per token (gemv on Q8_0 rows, attention over the F16 self and cross caches with K transposed,
the tied head over the vocabulary), and reads the logits back; the next pass is recorded while the
GPU runs one. Suppression, timestamp rules, argmax, language and no-speech run on the CPU, and
windows advance as the reference's seek loop.

**Moonshine.** No frontend: the whole input in one pass, with the arena and the rotary table
(computed on the CPU) sized for the longest input so far. One submission (one per layer on the
portable path) holds the conv stem over the raw samples (im2col and GEMM with tanh, a one-workgroup
GroupNorm, two more convs with GELU), the shared pre-LN blocks of `src/transformer.rs` with rotary
q and k and flash attention (heads of 36 and 52 dims), the cross `[K | V]` packed into F16
caches, and the `<s>` step. The decoder is Whisper's step on the GPU with SwiGLU and rotary q and
k, ending in an argmax, so a token reads back 4 bytes; EOS, the 194-position cap and the
repetition guard run on the CPU.

**Qwen3-ASR.** Whisper's CPU log-mel over the audio's own length; one submission (one per layer
on the portable path) holds the encoder (per group of 4 chunks of 100 frames the three convs as
im2col with PyTorch's transposed taps and GEMM with GELU, flattened onto the chunk's positions,
then the shared pre-LN blocks with flash attention over all rows and the projection to the LM's
width straight into the LM's rows), the prompt after its prefix as one causal pass of
`audio + suffix − 1` rows (GEMMs, q/k head RMS norms with NeoX rotary, rows packed into the F16
cache, `attend_rows` in groups whose scratch fits 64 MB) and 4 decoder steps (gemv, `attend`, the
tied head, argmax); each step after them is a pass of its own, recorded while the GPU runs the one
before. The prefix's K/V stay in the cache across calls until hotwords change it; a call that
lacks them runs the prefix's rows first in the prompt's pass. The repetition guard and the budget
run on the CPU.

**Neural Engine (Parakeet, GigaAM).** `Model::prepare` writes the encoder (subsampling, blocks,
head projection) as one Core ML ML Program (`src/ane/`, opset CoreML8) over a fixed 15 s window:
Q8_0 linear weights re-quantized to int8 with an F16 scale per output row
(`constexpr_blockwise_shift_scale`), the rest F16, relative positions projected on the CPU into a
constant per block, BatchNorm folded into the depthwise conv, SiLU as `x·(½ + ½·tanh(x/2))` for
GigaAM and Core ML's `silu` for Parakeet. Per call the CPU mel (padded with zeros to the window,
F16), per-stage frame masks and an additive key mask go in, the head's projection `[t][width]` in
F16 comes out, and the decoders run as on the GPU path. The system compiles the program for the
ANE at the first load per program (10–30 s) and caches it. GigaAM's Zapformer (v4,
Multilingual-v2) is such a program too, with a frame mask, a key mask and the conv module's mean
row per stack rate, RMS norm as `layer_norm` of `[8x, −8x]`, and F16 weights where the program
stays under ~1 GiB (v4's 0.46 GB, not Multilingual-v2's 1.4 GB, which is int8 at 0.75 GB).

## Not tried yet

GigaAM:

1. Attention: q fragments in registers in a kernel specialized for head_dim 48 (only constant
   loop bounds were tried). Its softmax (~17 of 50 ms on ru-long before the output moved to
   registers) ran 32 subgroup reductions per 64-key block; re-profile first.
2. q·k and v projections as one GEMM (concatenated weights, one A buffer holding `yr | y`): one
   dispatch less per block and more workgroups at small M.
3. Q8_0 prepacked in fragment order: low priority, W traffic is not the GEMM's limit.
4. Decoder: `Wx · embed[token]` depends only on the token, so a per-call cache would skip half of
   the LSTM step (~68 µs) for repeated tokens. On Parakeet V2 it was within noise.
5. Short recordings: under 2 s (24% of real dictation) wavo's call costs ~1 ms (5%) more than the
   reference's, at 2–5 s (37%) the same. At T ≤ 64 frames (2.5 s) FFN down has 12–24 workgroups,
   under two per GPU core. Profile a 1–2 s clip first; candidates are split-K or a 16-row tile at
   small M, item 2, and fixed CPU costs per call.

Parakeet: conv_glu's depthwise taps as [tap][ch] (≤ 2% of GPU time, shared with GigaAM); GEMM tile
shapes at M = 138 (1.5 vs 1.8 TFLOP/s at M = 442 before the f16 64×64 GEMM; re-profile first).
FluidAudio on Core ML's GPU path (F16 activations, 6-bit weights) runs V3 end to end in 8–15%
less time than wavo (jfk 134 vs 145, dots 372 vs 437 ms); its encoder alone takes 103 ms per 15 s
window: time wavo's encoder on the same window to find the gap. An opt-in ANE backend for the
Conformer families (31 ms per window, a third of the energy) is costed in [Other
engines](plans/20261010-other-engines.md).

Whisper, open in [the Whisper plan](plans/completed/20261010-whisper.md) (Task 6): decoder gemv bandwidth
on Apple against ~100 GB/s, the two prompt tokens as one two-row step. On the RTX 4060 the decoder
is at the memory's pace (see the 2026-10-12 profile): what is left there is ~25 small dispatches
per token (LayerNorm, merge, pack: ~0.12 ms of ~1.03 ms on turbo when removed outright), which
folding into the gemvs didn't save.

GPUs without cooperative matrices, open in [the Linux plan](plans/20261010-linux.md) (Tasks 5 and
7): the portable GEMM is ~90% of Parakeet's GPU time on the N100 (~120 GFLOP/s of its ~290 peak in
FFN up); F16 math in it; subgroup LayerNorm and conv_glu at any subgroup width, apart from the
cooperative-matrix gate; Parakeet's fixed cost per call (`first_depthwise`, frames padded to 64);
with the person's approval, since it changes arithmetic, an int8 GEMM (`dot4I8Packed`) on Q8_0
activations as the reference's CPU path does.

Apple M5: the GEMM's inputs written as f16 by their producers (LayerNorm, attention, conv_glu,
the GEMM epilogue, im2col) instead of the `cast` pass, which costs 2–5% of a call (see the Log);
F16 weights read from device memory without staging; flash attention on the tensor API (ggml
keeps it off there).

GPUs with 16×16 F16 cooperative matrices ([plan](plans/completed/20261011-nvidia-fast.md)):
Parakeet's relative attention as a flash kernel on 16×16 matrices (the portable flash kernel took
it from ~58 ms of kernels on V3 `dots`, see the Log); the GEMM under 16 workgroups (split-K or a 64-wide tile); the
tier on AMD (a Radeon 610M's driver crashed, see the Log; RDNA3 and newer drivers untested) and
Intel Arc.

Load: compiling the pipelines while the weights upload (~7 ms, but every kernel lookup would
wait on a thread); starting the device while the GGUF header is read (≤ 3 ms left). On Windows
(RTX 4060) the Vulkan instance takes ~110 ms of Parakeet V3's ~296 ms load and the device ~35:
reading the weights into memory meanwhile would hide part of it, at the cost of a copy and the
weights' size in RAM. Whisper's and Moonshine's first call still compiles the decoder pipelines
(first − warm: whisper-tiny ~5, moonshine-tiny ~12 ms on the RTX 4060). transcribe.cpp 0.6.0 maps
the GGUF and wraps it as Metal buffers without a copy, so its load skips the upload and its peak
footprint leaves the weights out: on the Cohere 2B (2.35 GB, M5) wavo's load + first call on `jfk`
is ~393 vs ~339 ms (the upload ~115 ms on 48 threads, the first pass ~33 ms over warm, likely the
GPU's first touch of the weights), footprint 2279 vs 186 MiB (2419 with `--no-mmap`). wgpu has no
buffer over host memory, so it needs Metal interop.

Cohere: the portable flash kernel for heads over 64 dims (96, 160): without Apple's 8×8 kernel
the encoder runs scores, softmax and values, which took ~70 of the nano's 135 ms encoder on 32.5 s
on the M5 before that kernel; the prompt's first 5 tokens run as 5 decoder steps in the first
pass (~6 of its 47 ms on the M2's 5 s clip): as one step over 5 rows they would read the weights
once; the first call (M2 5 s clip: ~14 ms over warm, the reference's ~6).

Qwen3-ASR (M5, against transcribe.cpp 0.6.0, 2026-12-11): the prompt's rows run through the
tensor GEMM, whose grid at small M is n/64 workgroups (FFN down 16 on the 0.6B, 32 on the 1.7B):
a pass of the 9-row prefix took 40 ms on the 1.7B against 16–20 for a gemv step over the same
weights, and the 158 rows of `jfk` 92 ms; this is the gap left on `jfk` (1.7B 665 vs 623 ms).
Split-K or a 16-row tile at small M would help every model's short clips. The prompt's attention
(a workgroup per row, head and 256 keys) took ~70 of the 0.6B's ~165 ms prompt on `dots`: a
flash kernel over a tile of rows would read each key once per tile. A step is ~6.7 ms on the 0.6B
against ~4 to read its 0.63 GB of weights at 153 GB/s; 12 dispatches per layer.

On the M2 (`matrix8`, 2026-12-12) the gap is wider: `scripts/speed.py`'s 5 s clip warm 1.7B 832
vs 692 ms, 0.6B 366 vs 325; its hour 1.7B 430 vs 392 s, 0.6B 194 vs 186. Per pass on a 5 s clip
with 70 rows of prompt: encoder 52 ms against the reference's 60 (0.6B 38 vs 49); the prompt's
rows 156 ms (0.6B 58), 197 GFLOP at 1.3 TFLOP/s, where the reference's whole decode (631 ms, 27
tokens) leaves it ~80 ms; a step 22.3 ms (0.6B 9.6) against 18.3 to read the 1.7B's 1.83 GB at
100 GB/s (0.6B 6.3) and the reference's ~20.5. The prompt's GEMMs at M = 70 are the first thing
to profile (tile rows past M wasted), then the 0.6B's step: ~340 dispatches, a few µs each.

Memory: in one pass, peak footprint grows with length faster than the reference's (1 → 10 minutes
+509 vs +185 MiB for GigaAM, +695 vs +376 MiB for Parakeet); `wavo run` splits by default. Over a
batch GigaAM keeps the arena of the longest input so far (452 vs 421 MiB).

Research: a fused attention with a larger query tile; items 1–3 of its rejected list (see the
Log), whose verdicts came from a busy machine.

## Generic GPU lessons

- Bound in-flight work: queuing all 32 encoder blocks at once kept every intermediate alive
  (22.7 GB footprint). Waiting every 4 blocks cut it to 9 GB and was faster.
- Dynamic indexing of private arrays in WGSL is slow on Metal. Explicitly unrolled scalar
  accumulators made a GEMM 2× faster.
- M=1 (decoder step, output head) needs a dedicated matvec kernel. A 32-row GEMM tile with one
  useful row was 2× slower (16.6 → 8.6 ms on a 51866×1280 head).
- Q8_0 storage is about memory and load time, not speed: transcribe.cpp on F32-expanded weights
  ran GigaAM 45 / 110 / 368 ms against 44–45 / 102–103 / 312–326 on Q8_0, so Q8 buys it 0–14%
  warm.

## Naga / wgpu quirks (30.0.1)

- `enable subgroups;` is rejected even when `SUBGROUP` is supported; just use subgroup builtins.
- Cooperative matrix splat `CM(0.0)` is rejected: use a zero-initialized `var c: CM`.
- Cooperative ops inside a workgroup-position-dependent branch fail uniformity validation. Keep
  them and barriers outside bounds branches; zero-fill partial tiles instead.
- Cooperative matrix addition compiles in Naga but emits Metal ops that don't exist.
- Verify cooperative support by running a tiny probe dispatch with the real pipeline. Adapter
  subgroup min/max (M2 reports 4..64) is not enough.
- Naga sizes a module's immediates (`var<immediate>`) from the first immediate variable it finds,
  so a second, larger struct in the same module overruns: use one params struct per module.
- A dispatch must set every immediate byte its entry point reads, but bytes it doesn't read may
  stay unset.
- Workgroup arrays sized by override constants (`array<f32, N>` with `override N: u32 = ...`)
  and `@workgroup_size(32 * GROUPS)` work: one source gives pipelines with different shared
  memory layouts.
- `PipelineCompilationOptions { zero_initialize_workgroup_memory: false }`: Naga otherwise clears
  shared memory from a single lane.
- WGSL has square `coop_mat8x8` and `coop_mat16x16` only, of f16 or f32, and takes an f32
  accumulator for f16 operands; the SPIR-V backend emits `OpCooperativeMatrixMulAddKHR`. The
  Vulkan backend lists the driver's subgroup-scope shapes of sizes 8 and 16 (NVIDIA's 16×8 too,
  which WGSL can't name) and offers `EXPERIMENTAL_COOPERATIVE_MATRIX` only with
  `vulkanMemoryModelDeviceScope`. A type can't be an override constant: one source serves 8×8
  and 16×16 by text replacement at load.

## Where to look for kernel ideas

- `3rd/transcribe.cpp/ggml/src/ggml-metal/` is what the reference runs on Apple Silicon:
  `kernels/mul_mm.metal` (matmul), `kernels/mul_mv.metal` (matrix-vector), `kernels/fa.metal`
  (flash attention), `ggml-metal-fusion.cpp` (which ops it fuses), `ggml-metal-tuning.cpp`
  (per-device parameters). Its Q8_0 matmul (`kernel_mul_mm_q8_0_f32`) dequantizes weights to
  half, casts activations to half, multiplies with `simdgroup_half8x8` and accumulates in F32.
- `3rd/transcribe.cpp/ggml/src/ggml-webgpu/wgsl-shaders/` is ggml's WebGPU backend, written in
  WGSL like ours, with Q8_0 `mul_mat`, `mul_mat_vec` and flash attention. transcribe.cpp doesn't
  use this backend, but its shaders can be adapted directly (research did this for the Whisper
  output head).

## Log

Each entry sits under its topic, newest first: date, model, what was tried, the result in one or
two numbers (A/B/A, warm median unless stated), kept or rejected and why.

### GEMM

- 2026-12-23, GigaAM v3 and Parakeet Ultra, AMD Radeon 760M (RADV PHOENIX, Wave64): prefetched the
  next K step's first 8 activations (two `vec4<f32>`) in `gemm_fast.wgsl`, issued either before the
  WMMA loop or just before its trailing barrier. `wavo bench -n 5` A/B/A vs `529cb0d`, warm median
  ms: GigaAM v3 `ru-long` `321.6 / 393.9 / 331.5 / 390.7 / 336.1 / 392.2` (before the loop) and
  `340.3 / 379.7 / 320.8 / 390.5 / 315.3 / 386.5` (before the barrier); Parakeet Ultra `dots`
  `572.0 / 673.9 / 602.9` for the first. VGPRs stayed at `112–120` with no spills, so the loss is
  the longer live range across the WMMA loop, not occupancy. Rejected (the earlier
  `pa[4] + pw[4]` prefetch had spilled at `232` VGPRs). The host was heavily loaded (load average
  12–36), so the absolute times are inflated, but every interleaved pair agrees. Two nearby ideas
  were left alone for a known reason: aliasing `tile` and `ct` is not expressible in WGSL (no
  union or pointer cast between `array<f16>` and `array<f32>` workgroup variables), and the driver
  does not alias them either (`shaderstats`: `28 KiB` at the 8F-row tile, `20 KiB` `tile` + `8 KiB`
  `ct`, `23 KiB` at 4F rows); a `vec2<f32>` view of the `scales` binding for `q4k_dm` would be a
  second resource variable at one binding, which WGSL forbids in one entry point (as with
  `w`/`wf16`, which needs a second module), and both live in `wgsl/weights.wgsl`, shared with
  `gemm.wgsl`.

- 2026-12-20, all models, AMD Radeon RX 5700 XT (RADV NAVI10) and Radeon 760M (RADV PHOENIX,
  portable `shader-f16`): in `gemm_f16.wgsl`, deferred prefetch conversions (`nav0`/`nav1` kept as
  `vec4<f32>`, `scales_u32` unpack after the `kq` loop, `nw0`/`nw1` kept as `vec4<f32>` in
  `gemm_w_f32`) and dropped redundant `if (n < p.n)` guards (weights and scales are zero-padded to
  `rows.next_multiple_of(64)`). `wavo bench` A/B/A vs `3d4ff64` (warm median ms): RX 5700 XT
  `gigaam-v3` `ru` `20.0 / 19.1 / 20.3` (−5.2%), `ru-long` `98.0 / 97.1 / 97.2` (−0.5%),
  `parakeet-ultra` `jfk` `66.3 / 63.1 / 66.6` (−5.0%), `dots` `197.8 / 200.9 / 199.5` (+1.1%),
  `whisper-turbo` `jfk` `367.4 / 362.2 / 367.2` (−1.4%); Radeon 760M `ru` `55.4 / 51.2 / 56.4`
  (−8.4%), `ru-long` `320.5 / 300.0 / 323.7` (−6.9%), `jfk` `211.4 / 187.9 / 211.1` (−11.1%),
  `dots` `506.9 / 482.5 / 499.8` (−4.1%), `whisper-turbo` `jfk` `1564.7 / 1468.9 / 1579.7`
  (−6.6%). Layering paired odd-step `scales_u32` reload skipping in `gemm_q8` (`if ((s_idx & 1u)
  == 0u)`) further improved RX 5700 XT `whisper-turbo` `jfk` `364.0 / 354.7 / 362.0` (−2.3%) and
  `ru-long` `95.7 / 95.0 / 96.1` (−0.9%), within noise on 760M. Layering grid-aware
  `use_32 = m8 * cols < 64 || (m <= 224 && m4 * 32 < m8 * 64)` cut RX 5700 XT `gigaam-v3`
  `ru-short` `37.7 / 34.8 / 38.6` (−8.8%), with +2.4% (`105.6 / 108.4 / 106.2`) on 8-CU 760M.
  Kept. Rejected `override AT_LEN = 512u` for `ROWS = 32` (`16 → 12 KiB` LDS): flat on both GPUs
  (`ru` `19.1 / 19.5 / 19.5`, `ru-short` `38.3 / 38.5 / 37.7` on 5700 XT) because `shaderstats`
  stayed at `VGPRs: 64` (`Pre-Sched: 54`), capping occupancy before LDS.

- 2026-12-19, Parakeet Ultra and GigaAM v3 RNN-T (Q8_0/F16/F32), AMD Radeon RX 5700 XT (RADV
  NAVI10, `shader-f16`): peeled the final K step out of `gemm_q8`, `gemm_w_f16`, and `gemm_w_f32` in
  `gemm_f16.wgsl` (with an early `total_steps == 0u` guard) to drop both `next_step < total_steps`
  branches and the conditional trailing barrier inside the loop. `--profile` call 2 GPU timestamps
  (unpeeled → peeled, ms, `gemm` sum): with `cswave32`, Parakeet Ultra
  `dots` `89.973 → 88.889` (`gemm_q8` `78.680 → 77.939`, `gemm_w_f16` `10.515 → 10.170`), `jfk`
  `41.559 → 41.367`, GigaAM v3 `ru-long` `55.260 → 54.574`; on Wave64, `dots` `98.651 → 96.670`
  (−2.0%), `jfk` `43.220 → 42.911`, `ru-long` `61.237 → 60.060` (−1.9%). Kept. Rejected on the same
  GPU (all regressed `gemm_q8` on `dots` with `cswave32` vs `78.6–79.0 ms`): double-buffered 64×128
  tiles (`24 KiB` LDS, `100` VGPRs, `94.5 ms`, halved WGs/WGP and grid parallelism), single-buffered
  64×128 tiles (`12 KiB` LDS, `93.3 ms`), `workgroup_size(128)` 4×8 tiling on 64×64 (`84.5 ms`,
  halved wave occupancy, `7413` ACO instructions), and `wt` column XOR-swizzle `col ^ (kw << 3u)`
  combined with peeling (`78.36` vs `77.94 ms` peel-only).

- 2026-12-19, Parakeet Ultra and GigaAM v3 RNN-T (Q8_0/F16/F32), AMD Radeon RX 5700 XT (RADV
  NAVI10, `shader-f16`): added `gemm_f16.wgsl` for portable adapters with `shader-f16` (double-
  buffered `vec4<f16>` LDS, prefetch + one barrier per K step, `at` stride 8, streamed `b0..b3`,
  `tile_origin` row-tile pairing at `ROWS = 64` for `n >= 1024 && k >= 1024`, and adaptive 32-row
  tiles for `m <= 128 || (m <= 224 && m.div_ceil(32) * 32 < m.div_ceil(64) * 64)`). `wavo bench -n 10`
  A/B/A vs `v0.10.0` (`7305df3`, `--device 0`, warm median ms): Parakeet Ultra `dots` `257.0 / 202.6 /
  255.6` (−20.9%, with `cswave32` `250.9 / 196.3 / 250.7`, −21.7%), `jfk` `110.2 / 65.5 / 110.8`
  (−40.7%); GigaAM v3 `ru-long` `143.0 / 102.8 / 143.4` (−28.2%). `gpu::tests` pass on RX 5700 XT
  and Radeon 760M; smoke models + `parakeet_ultra` match fixtures exactly. Kept.

- 2026-12-13, all models on Apple M1–M4 (the `matrix8` tier, no tensor API): the GEMM in MSL
  passed through wgpu as the tensor one is (`gemm_simd.metal`, after ggml's `kernel_mul_mm`:
  simdgroup 8×8 matrices on f16 a and W staged in threadgroup memory, 32 rows × 64 columns a
  tile, K step 32, the epilogue through threadgroup memory) instead of the WGSL 8×8 GEMM. M2,
  WGSL / MSL: Qwen3-ASR 5 s 0.6B 317.6 / 303.6, 1.7B 821.1 / 785.7; GigaAM `ru-5s` 43.5 / 37.6,
  `ru-30s` 214.3 / 201.7; Parakeet V3 10 s 128.5 / 120.6, 30 s 362.2 / 347.1; whisper-turbo 10 s
  1268.4 / 1216.4; Cohere 2B 5 s 240.3 / 219.8 ms. Fixtures exact on the M5 under
  `WAVO_KERNELS=matrix8`. Kept.

- 2026-12-13, Qwen3-ASR 1.7B on the M5, the tensor GEMM with a K step of 64: the prompt's GEMMs
  ~6% less GPU time a dispatch (FFN up 361 → 340 µs), but k = 4320 (Cohere) needs a tail loop
  for it; not measured a call. Rejected.

- 2026-11-30, Radeon 760M (RADV PHOENIX): schedule two output row tiles together so adjacent
  workgroups read the same weights. Enable for cooperative GEMMs when N and K are both at least
  1024. `wavo bench -n 10` A/B/A against the Wave64 staging branch, Q8_0 warm medians in ms:
  Parakeet Ultra `jfk` 131.1 / 112.9 / 130.3 and `dots` 394.2 / 366.6 / 398.7, GigaAM v3
  `ru-long` 192.0 / 192.4 / 193.1. All three transcripts matched byte for byte.

- 2026-11-30, all models, AMD Radeon 760M (RADV PHOENIX, Wave64): padded `gemm_fast.wgsl` shared
  fragment stride on wide tiles (`TF = F + 4 = 20` halfs when `WIDE`) to eliminate LDS bank
  conflicts, halved `ct` to `8 * F * F` floats flushed in two quadrant halves (`flush2`, keeping
  total LDS at 28 KiB, 2 workgroups/WGP), and widened `KS >= 32` staging to 8 activations (`stage_a8`),
  16 `Q8_0`/`F16` weights (`stage_q8_16`/`stage_w16_f16`), or 8 `F32` weights (`stage_f32_8`) per thread. `wavo bench -n 10`
  A/B/A against `feat/radv-wave64-wmma` (`--device 1`): Parakeet Ultra `dots` `466.9 / 402.2 / 465.0`
  (−13.7%), `jfk` `185.7 / 159.7 / 184.7` (−13.8%); GigaAM v3 `ru-long` `232.4 / 199.8 / 236.4`
  (−14.8%); Whisper Turbo `jfk` `1251.9 / 1094.2 / 1287.7` (−13.8%) ms. Rejected on 760M: `TF = F + 2`
  (36-byte unaligned stride, Q8 `244 -> 369` ms), `pa[4]+pw[4]` software prefetch (232 VGPRs, Q8
  `244 -> 390` ms), `ct = 4 * F * F` (81 KiB L1I overflow, Q8 `244 -> 266` ms), `ROWS = 64, KS = 64`
  (doubled W reads, Q8 `244 -> 317` ms), and `subgroupShuffle` on `Q8_0` scales (`190 -> 203` ms in
  `--profile`). Transcripts match byte-for-byte. Kept.

- 2026-11-30, all models, AMD Radeon 760M Graphics (RADV PHOENIX, Mesa 26.3.1, GFX1103): enabled
  16×16 F16→F32 cooperative matrices (`gemm_fast.wgsl`, `flash_f16.wgsl`) in Wave64 (`WG = 256`,
  probe `[64.0, 4.0]`), made `subgroup.wgsl` (`group_sums` via 5-step `subgroupShuffleXor`,
  `reduce` via `subgroupAdd(1u)` and subgroup-reduced partials when `count <= width`) safe on
  64-lane waves, set `KS = 32` at `F = 16, wave = 64`, and tuned `tile_rows` for 8-CU
  `IntegratedGpu` (`cols * m4 < 8` fallback, `ROWS = 128` when `m8 * cols >= 16 && m8 * 4 <= m4 * 3`). `wavo bench -n 10` A/B/A against `main` (`--device 1`):
  Parakeet Ultra `jfk` `210.0 / 158.7 / 213.8`, `dots` `626.8 / 473.1 / 626.0`; GigaAM v3 `ru-short`
  `120.8 / 84.9 / 117.6`, `ru-long` `346.0 / 233.3 / 345.9`; Whisper Turbo `jfk` `1886.8 / 1160.7 /
  1859.0`; Moonshine Base `dots` `299.3 / 266.6 / 298.7` ms. Transcripts on 760M match `main`
  byte-for-byte across all four families. Kept.

- 2026-11-21, Apple M1 (Metal), `gemm_fast.wgsl` cooperative staging:
  - Keeping F16 weights directly in `f16` via a dedicated `gemm_f16` module variant reading
    `@group(0) @binding(3) wf16: array<vec4<f16>>` instead of `unpack2x16float` + `f16(...)`
    (Naga 30.0.2 rejects `bitcast<vec2<f16>>(u32)` because `bitcast` preserves 32-bit element
    width): `gpu::tests::gemm` and smoke + `whisper_large_v3_turbo` fixtures exact; M1 warm
    medians within noise (`gigaam-v3` `ru-long` 409.5 vs 409.6 ms; `parakeet-v3` `jfk` 285.5 /
    291.8 / 276.7 ms, min 272.4 / 271.8 / 262.4 ms). Kept (avoids redundant f16→f32→f16
    conversions in `stage_w_f16`).
  - Contiguous K staging (`STRIDE = KS + 8` row stride, `coopLoad<BM>` transpose for W instead of
    scalar scatter in `stage_w`): fixtures exact, but slower on M1 Metal (`gigaam-v3` `ru-long`
    A/B/A 458.2 / 482.2 / 457.0 ms, +5.2%; `parakeet-v3` `jfk` 293.4 / 305.9 / 281.2 ms, min
    273.0 / 285.5 / 273.7 ms). Rejected on M1 Metal (`simdgroup_load` with transpose and padded
    shared-memory stride cost more than the pre-transposed fragment staging).

- 2026-11-19, Whisper Q5_K, Apple M1: cache `q4k_dm` in a private scale/minimum pair keyed
  by the absolute group of 32 in `gemm_fast.wgsl`. At ROWS=64 each thread reuses it over four
  K steps. `jfk`, warm median of 10, bytes / cache / bytes: turbo 1992.1 / 2016.7 / 1996.7 ms
  (mins 1983.4 / 2005.8 / 1986.1), large-v3 2909.6 / 2916.5 / 2902.1 ms
  (mins 2882.9 / 2903.2 / 2891.3). Baseline drift 0.23% and 0.26%. Rejected: turbo is slower
  and large-v3 has no clear gain. Both transcripts match. The byte layout and Q4_K scale math
  stay as before.

- 2026-11-19, Whisper Q5_K: store the GPU codes as bytes 0..31, 256 per block, and load a quad with
  `unpack4xI8`. On the Apple M1 nibble binary, turbo Q5 / Q4 / Q5 was 2136.6 / 2080.4 / 2132.3 ms.
  `jfk`, warm median of 10. Apple M1, nibbles / bytes / nibbles: turbo 2131.5 / 1988.1 / 2136.6 ms,
  large-v3 2983.6 / 2903.0 / 2981.4 ms. RX 5700 XT, nibbles / bytes / nibbles: large-v3
  815.6 / 813.8 / 812.8 ms, turbo 587.2 / 579.8 / 576.7 ms. Transcripts match Q8. The two layouts
  tie on the 5700 XT. Kept.

- 2026-11-18, Apple M1, Metal 8×8 kernels, the Q5_K nibble plane unchanged. `jfk`, warm median of 10.
  Q8 / Q5 / Q8: turbo 1934.1 / 2143.4 / 1945.3 ms, large-v3 2833.2 / 2986.3 / 2838.2 ms.
  `WAVO_KERNELS=matrix8` on turbo Q5 was 2133.5 ms. Transcripts match Q8.

- 2026-11-18, Whisper Q5_K: pack the GPU codes as low nibbles plus a fifth-bit plane, 160 bytes per
  block, and load eight gemv weights from one word. RX 5700 XT, `jfk`, warm median of 10. Bytes /
  nibbles / bytes: large-v3 796.7 / 774.6 / 795.6 ms. Turbo bytes 556.4, 556.9, 555.3 and nibbles
  558.5, 558.3. Both jfk transcripts match Q8. Kept.

- 2026-11-18, Whisper large-v3 Q5_K: timestamp each dispatch in its own pass on `jfk` (RX 5700 XT,
  one warm call; the sums run a little high). One call's gemv is Q8 93.8 ms, Q4_K 103.6, Q5_K 119.2.
  Attention and the other kernels match, about 194 ms. Encoder GEMMs are Q8 454 ms, Q4_K 460, Q5_K
  463. The wall gap is that gemv. The 5-bit pack already cost more than these extra code bytes.
  No shader change.

- 2026-11-18, Whisper Q5_K: upload the codes as bytes 0..31, 256 per block, instead of the
  Q5_0 5-bit pack. The gemv spent the difference on that extract. RX 5700 XT, `jfk`, warm
  median. 5-bit pack, Q8 / Q5 / Q4 / Q8: turbo 554.9 / 576.9 / 552.9 / 545.3, large-v3
  768.0 / 859.2 / 781.1 / 761.4. Bytes, Q8 / Q5 / Q8: turbo 545.3 / 556.6 / 545.8, large-v3
  762.2 / 795.7 / 762.2. Both Q5 transcripts match Q8. Kept.

- 2026-11-18, Parakeet Ultra and GigaAM v3 RNN-T (Q8_0), portable GEMM (`gemm.wgsl`) on RX 5700 XT
  (RADV NAVI10): staged the rounded weight tile as f16 pairs (`wt16`, 8 KiB vs 16 KiB LDS) for
  every weight type. `wavo bench -n 10` A/B/A (warm median ms): Parakeet Ultra `jfk` `113.4 / 108.9 /
  112.4`, GigaAM v3 `ru-long` `140.8 / 128.3 / 142.7`. Kept for portable adapters without
  `shader-f16`.

- 2026-11-18, Parakeet Ultra and GigaAM v3 RNN-T, portable GEMM on an RX 5700 XT (RADV NAVI10).
  Every weight type stages the rounded K tile as f16 pairs, and Q4_K computes 64 columns per
  workgroup instead of 128. `wavo bench -n 10`, warm medians, previous / this / previous: Q4
  Ultra `jfk` 103.3 / 96.4 / 103.7, `dots` 246.6 / 249.9 / 252.8; GigaAM Q4 `ru-short` 52.8 /
  50.2 / 52.9, `ru-long` 131.6 / 124.6 / 132.1. Q8 Ultra `jfk` 113.4 / 108.9 / 112.4, GigaAM Q8
  `ru-long` 140.8 / 128.3 / 142.7 ms. The two previous runs agreed. Ultra `dots` stayed inside
  that spread. Parakeet and GigaAM `jfk`, `dots`, `ru`, `ru-short`, `ru-long` match the previous
  Q4 text. Kept. The cooperative-matrix GEMM is unchanged.

- 2026-11-18, Parakeet Ultra and GigaAM v3 RNN-T Q4_K_M, portable GEMM on an RX 5700 XT (RADV
  NAVI10). The upload stores each group's `d·scale` and `dmin·min` as f32, and the K tile keeps
  the rounded weights as f16 pairs instead of f32. `wavo bench -n 10`, warm medians, Q8 / Q4 /
  Q8: Ultra `jfk` 111.5 / 102.3 / 111.6, `dots` 267.8 / 251.2 / 264.6; GigaAM `ru-short` 56.5 /
  52.9 / 56.8, `ru-long` 140.5 / 129.7 / 140.5 ms. A `wavo serve whisper-medium` was already
  resident; the two Q8 runs still agreed. Staging those weights as f32 left GigaAM tied
  (`ru-long` 142.1 / 142.1 / 142.5) and Ultra about 3 ms ahead. `q4_k_gemm` matches. Parakeet
  `jfk`, `dots`, `ru`, `ru-short`, `ru-long` and GigaAM `ru`, `ru-short`, `ru-long` match the
  Q8 text and the Q4 text saved before this change. GigaAM `jfk` and `dots` differ from Q8.
  Kept. The cooperative-matrix GEMM is unchanged.

- 2026-11-07, all models, the portable GEMM rounds `a` to f16 as `kernel_mul_mm` does (PR #88):
  without it ivrit he-long gave `החללה` where the fixture has `החלאה`, a near-tie. This reverses
  the rejection of rounding `a` in the 2026-10-09 entry on rounding W below, now that a fixture
  needs it. Portable path on Apple M5 on Metal, main → PR: GigaAM `ru` 53.2 → 54.4, `ru-long`
  303.8 → 308.5, Parakeet V3 `jfk` 211.1 → 216.0, whisper-tiny `jfk` 56.3 → 56.9 ms. Fixtures
  exact on all tiers. Not measured on the N100. Kept.

- 2026-10-12, all models, the portable GEMM (all GEMMs on GPUs without cooperative matrices, and
  those under 16 tiles of the 16×16 GEMM on NVIDIA): tiles of ROWS × 128 (64 rows; 32 on the
  16×16 tier, for more workgroups), each of 256 threads on 4 (2) rows × two column quads, a
  staged as [row][k quad] quads (16-byte loads) and W transposed to [k][column quad], so a step of
  4 k takes 4 (2) a loads and 8 W loads for 32 (16) vector FMAs; the next K step's a and W words
  are loaded before this step's products. Each output sums k in the same order: fixtures exact
  (N100, RTX 4060, M2). N100 A/B/A (main / this / main, with the relative attention above):
  Parakeet V3 `jfk` 3508 / 2199 / 3492, `dots` 11690 / 5702 / 11688, GigaAM `ru` 755 / 524 / 755,
  `ru-long` 5627 / 4170 / 5624, whisper-tiny `jfk` 736 / 649 / 736, `dots` 1868 / 1696 / 1870,
  Moonshine `dots` tiny 1531 / 1452 / 1531, base 2757 / 2531 / 2758, whisper-turbo `jfk` 30110 /
  23224 / 30116 ms. RTX 4060: GigaAM `ru` 19.1 / 16.9 / 18.7 ms, the rest within noise or faster
  through the attention. Kept.
  - Steps on the N100 (GPU timestamps, Parakeet V3 `dots`, FFN up 4096←1024 per dispatch): the
    old 64×64 tile 43.9 ms; 64×128 tiles with per-k scalar a loads 42.7 (F16 layers 25.6 → 22.1).
    Ablations of that one: W not rounded to f16 41.9, W not loaded or dequantized 41.6, the inner
    loop over 1 of 32 k 13.9 ms: the loop's shared-memory loads were the limit. a as quads with 4 k
    per step: 30.5 ms, `dots` 7710 → 5753 ms. Kept.
  - Loads of the next K step before the products: N100 `dots` 5753 → 5848, `jfk` 2168 → 2206 ms
    (+1.5–2%), but on the RTX 4060 it made 32-row tiles beat the old kernel: GigaAM `ru` 21.0 →
    17.5 ms (old 19.0). Kept, one kernel for both.
  - 32-row tiles under 16 workgroups everywhere: N100 GigaAM `ru` 518 → 615 ms. Only on the
    16×16 tier.
  - 8 rows × 8 columns per thread (128 threads): N100 FFN up 96.6 ms, 3× slower (register spills
    under Mesa). Rejected.
  - 64×64 tiles with the quad loop (4 × 4 per thread): N100 `dots` 7378 vs 5641, GigaAM `ru` 705
    vs 518 ms; RTX 4060 `ru` 20.6 vs 18.7 (old). Rejected.

- 2026-10-12, all models, Apple M5 (10 GPU cores, macOS 27.0.1): the GEMM on the Metal 4 tensor
  API (MetalPerformancePrimitives' `matmul2d`, after ggml's tensor `kernel_mul_mm`) through
  wgpu's MSL passthrough (`PASSTHROUGH_SHADERS`, explicit pipeline layouts, wgpu-hal's Metal
  slots). A tile is 128 rows × 64 columns, K step 32: a as f16 from device memory (a `cast`
  dispatch per GEMM), W dequantized to half in threadgroup memory, F32 accumulators, the epilogue
  on the cooperative tensor's elements. Gate: the adapter name's chip is M5 / A19 or newer (ggml
  lists M5/M6/A19/A20), the module compiles, a 130×32×64 probe GEMM is right; an f16 scratch
  grows to the largest input,
  and cached bind groups are now checked against their buffers too. Research before it, one GEMM
  through wgpu: 750×1024×4096 Q8_0 1.89 → 0.60 ms, 1500×1280×5120 5.78 → 1.79 ms; f32 a with
  `relaxed_precision` (ggml's form) 5–15% slower and rounding differently, f32 a without it at
  the 8×8 kernel's speed, a staged in threadgroup memory ~2× slower; on the M2 the tensor API ran
  25–30% slower than the 8×8 kernel. A/B/A against main (warm median, ms; reference with its
  tensor path): GigaAM `ru` 26.3 / 17.3 / 26.3 (20.7), `ru-long` 161.5 / 87.2 / 162.0 (120.0);
  Parakeet V3 `jfk` 95.8 / 60.2 / 95.9 (93.5), `dots` 302.9 / 185.0 / 302.7 (312.7); whisper-turbo
  `jfk` 818.4 / 419.5 / 821.6 (573.3); Moonshine `jfk` tiny 21.7 / 20.3 / 21.6 (70.1), base 35.7 /
  30.9 / 35.6 (120.1); load and first call no slower. Fixtures exact on the M5 (the 11 models
  there) and on the M2 with the tier forced (all 21). The M2 without it unchanged: `ru` 41.8 /
  41.5 / 41.6, `ru-long` 249.2 / 249.5 / 250.8, Parakeet `jfk` 146.6 / 146.1 / 146.2, turbo `jfk`
  1235 / 1234 / 1226, Moonshine tiny `jfk` 53.8 / 53.8 / 54.4 ms. Kept.
  - The `cast` dispatched twice (timing only, same output): `ru` 17.0 → 17.4, `ru-long` 87.0 →
    91.2, turbo `jfk` 420.7 → 434.9 ms, so the cast costs 2–5% of a call. Producers writing f16
    would save at most about two thirds of it, for changes in five kernels and the arenas: not
    tried yet.
  - The 8×8 kernel below 32 rows against the tensor GEMM at any size, on clips cut to 0.5 / 1 /
    2 s: GigaAM 12.3 / 12.6 / 13.1 vs 11.8 / 12.0 / 13.1, Parakeet V3 27.9 / 31.0 / 34.8 vs 26.4 /
    29.7 / 33.5 ms. No fallback: the tensor GEMM takes every size (k is always a multiple of 32).

- 2026-10-12, GigaAM, Parakeet V3, Whisper turbo, encoder Q8_0 weights converted to F16 at load
  (`f16(q·d)`, exact as the GEMM rounds dequantized W to f16; Whisper's decoder stays Q8_0;
  timing-only ablation): fixtures exact. Warm on the M1 ru 71.7 → 69.1, ru-long 391 → 386, jfk 252.4
  → 245.5, dots 645 → 642 ms, turbo jfk within noise; on the M2 ru 42.1 → 39.8, ru-long 248.3 →
  247.2, jfk 147.4 → 138.9, dots 443 → 435, turbo jfk 1256 → 1229 ms. Load 47 → 77, 96 → 190, 110 →
  220 ms; peak +167 / +474 / +564 MiB (292 → 459, 740 → 1212, 981 → 1545). Rejected: with a load per
  recording, load plus a call is slower (GigaAM ru 89 → 117, Parakeet jfk 240 → 338 ms on the M2),
  and writing twice the bytes at load keeps that true even with a faster conversion.

- 2026-10-11, all models, Windows RTX 4060: the fast GEMM on 16×16 F16 cooperative matrices (F32
  accumulators), gemm_fast.wgsl written in F and built with F = 8 or 16 (at 16: 64 or 128 rows ×
  128 columns). GEMMs on turbo `jfk` 536 → 119 ms; warm 10–40% faster on every model (turbo 1082
  → 646, Parakeet V3 `dots` 357 → 233 ms); fixtures exact. Kept.
  [Plan](plans/completed/20261011-nvidia-fast.md).
  - Under 16 workgroups the 128-wide tiles lose (GigaAM `ru`'s 768-wide layers get 12: FFN down
    6.96 → 10.54 ms, `ru` 23.5 → 25.4 ms), so those GEMMs stay portable: `ru` 20.2 ms. Kept.
  - Checking columns past n (W is padded to 64 rows) at F = 8 too cost the M2 8% on `ru-long`;
    staging in loops of one or two steps cost it 3% on `ru`. Both stay off the F = 8 path.
  - The laptop's Radeon 610M (AMD driver 25.10.30.02) reports 16×16 F16 → F32 matrices, but the
    process dies while the driver compiles any shader using them, even a 10-line one; a probe
    can't catch that. The tier is limited to NVIDIA's vendor id.

- 2026-10-10, all models, Windows RTX 4060: NVIDIA's Vulkan driver folds the portable GEMM's
  `pack2x16float` round trip into a no-op (AMD's truncates), so W was not rounded to f16 and
  e2e-ctc ru-short missed its fixture. Rounding to nearest even by hand: fixtures exact, warm
  unchanged (ru-long 1749 / 1755 ms). Kept.
- 2026-10-10, all models, fast GEMM on f16 operands, 64×64 tiles, K step 8 (32×64 for short
  inputs): Whisper jfk 1495 → 1298, GigaAM ru-long 301 → 248, Parakeet dots 498 → 448 ms; fixtures
  exact. Kept.
- 2026-10-10, Parakeet V2, q computed once: the qkv GEMM computes `[q | k | v]` and its epilogue
  writes q again with `pos_bias_v` after v (a bias longer than the rows), exact. Peak −25.5 MiB of
  weights (jfk 807 → 782), jfk 164 → 161 ms. Kept.
- 2026-10-09, GigaAM variants, GEMM rounds dequantized W to f16, as the reference's
  `kernel_mul_mm` does: without it e2e-ctc ru-short emits a token a frame late (a near-tie, mean
  |Δ logits| 0.0026). W only: all four models' fixtures exact, warm unchanged. Kept. Rounding a as
  well: +1.0 ms on ru and no fixture needs it, rejected. Rounding with integer ops instead of
  `pack2x16float`: +2.4 ms (W) / +4 ms (both) on ru, rejected.
- 2026-10-09, GigaAM, skipping the MMAs of a subgroup's lower 8 rows when all are past m (6% of
  the MMAs at M = 113): the fast GEMM no longer passes its probe (a branch on the subgroup id
  around cooperative-matrix calls). Rejected.
- 2026-10-09, GigaAM, GEMM limits (timing-only ablations with wrong outputs, ru-long, FFN down
  72–74 ms): all W loads from one 2 KB region 71.3, all a loads from one region 73.8, staging only
  on the first K step 60.9, MMAs only on the first K step 37.3 ms. Device memory traffic costs
  nothing, staging ~15%, the rest is the on-chip loop (FFN up ~1.8 TFLOP/s, half the M2's FP32
  peak). A 64×64 tile with F32 operands (each subgroup 32×32, 16 accumulators): 73.3 ms, no gain,
  rejected. Prepacking W in fragment order not tried: W traffic is not the limit.
- 2026-10-09, GigaAM, split-K for short clips (timing-only: FFN down with 4 K-slices as `wg.z`,
  no reduction): at M = 113 11.7–12.4 vs 12.3–12.6 ms, only at M = 2 13.8 → 9.6 ms. Its 48
  workgroups already run at FFN up's throughput. Rejected without the reduction pass.
- 2026-10-09, GigaAM, register prefetch (the next K step's a and raw W words loaded before this
  step's multiplies): FFN down on ru 12.4–12.7 vs 12.3–13.4 ms, ru-long noise. Rejected.
- 2026-10-09, GigaAM, Q8_0 cost (timing ablations): q·k 1536←768 Q8_0 27.2 ms vs 16.7 for the
  F16 pointwise1 of the same shape; without the scale lookup 25.6, without the int8 unpack 25.4,
  q·k stored as F16 ~25 ms. So dequantizing costs ~8% (5% the scale lookup); the rest of the gap
  depends on where the GEMM sits in the block (per-dispatch timestamps likely charge the previous
  kernel's write-back). Scales next to the data would add ~12 MB for ≤ 5%: nothing kept. At M = 2
  (load warm-up) FFN down takes 0.37 ms per dispatch: 12 workgroups each walk 192 K steps.
- 2026-10-09, GigaAM, F16 operands (a and dequantized W rounded to f16 in shared memory,
  f16×f16→f32 cooperative matrices, 32×64 K16 tile): fixtures unchanged but ru-long 329.3 →
  353.1, ru 45.4 → 45.9 ms. Rejected (the 64×64 K8 version above kept them).
- 2026-10-09, GigaAM, K step 32 instead of 16 (one Q8_0 block per step, half the barriers):
  ru-long 330.0 → 347.8 ms. Rejected, as in research.
- 2026-10-09, GigaAM, weight type as a pipeline-overridable constant (one pipeline per type)
  instead of a runtime switch: fast ru 56.9 → 50.0, ru-long 431 → 396 ms; portable neutral. Kept.
  The one-entry portable GEMM is slower than Task 1's three-entry one (ru 85 → 118 ms); cause not
  found, fallback only.
- 2026-10-09, GigaAM, fast paths: cooperative-matrix GEMM (research's `gemm_fast` layout: 32×64
  tile, K16, F32 8×8, Q8_0/F16 dequantized while staging W), flash attention (64 queries × 32 keys
  per workgroup, online softmax, accumulator in shared memory), one subgroup per row for
  LayerNorm(+RoPE) and conv_glu. Portable → fast: ru 118.0 → 56.4, ru-long 1046 → 427 ms. Kept.
  After it on ru-long: GEMM ~245 ms (~1.5 TFLOP/s), attention ~109, other GPU ~8; CPU mel 25,
  decoder 43 ms.

### Attention

- 2026-12-20, GigaAM v3 / Moonshine Tiny / Whisper Turbo, AMD Radeon RX 5700 XT and Radeon 760M:
  - Rejected `flash_sg.wgsl` dead-column skipping for `head_dim < 64`: runtime-bound
    `min(h4, 8u)` / `min(h4 - 8u, 8u)` regressed `whisper-turbo` `jfk` (`355.9 / 360.8 / 356.7` ms
    on 5700 XT, `1510.2 / 1532.6 / 1509.3` ms on 760M); constant-bound `if (h4 > 8u)` (`0..4`) and
    `if (h4 > 12u)` (`4..8`) chunks with guarded `vb` still regressed `whisper-turbo` `jfk` on
    5700 XT (`356.3 / 359.6 / 354.9` ms) and `moonshine-tiny` `dots` on 760M (`247.4 / 257.4 /
    245.4` ms).
  - Rejected unrolling `relative_f16.wgsl`'s `c0` loop into 4 blocks with streamed `qv`: stayed at
    `VGPRs: 128` while nearly doubling code size (`23028 → 44724 B`), with no gain on
    `parakeet-ultra` `dots` (`221.9 / 225.6 / 224.7` ms on 5700 XT, `502.4 / 512.3 / 490.8` ms on
    760M).

- 2026-12-19, GigaAM v3 RNN-T (`ru-long.wav`, `head_dim = 64`), AMD Radeon RX 5700 XT (RADV
  NAVI10): added `flash_sg.wgsl` for non-cooperative adapters with `SUBGROUP` and
  `subgroup_min_size >= 8` (register-hoisted `f16`-packed queries shared via `subgroupShuffle`,
  `f16`-packed `k`/`v` tiles in `8 KiB` total LDS, single-barrier `k` staging, `exp2` softmax, and
  8-lane `subgroupShuffleXor` reductions; probe checks `subgroupAll((sg_lane & 7u) == l.x)` and
  `width >= 8 && width * count == 128`). `shaderstats`: `8192 B` LDS, `0` spills, `0` scratch,
  `1926` instructions. `--profile` call 2 GPU timestamps (portable → `flash_sg`, `flash` ms):
  `11.947 → 7.903` (`cswave32`, −33.8%) and `11.959 → 7.902` (Wave64, −33.9%).
  `gpu::tests::attention` passes on Wave64, `cswave32`, and `portable`; GigaAM v3 RNN-T/CTC,
  Moonshine Tiny, and Whisper Tiny match fixtures exactly. Kept.

- 2026-12-19, Parakeet Conformer models, AMD Radeon RX 5700 XT (RADV NAVI10) and Radeon 760M (RADV
  PHOENIX): hoisted `(q + u, q + v)` out of the `j0` key loop into registers (`Q4` per lane, shared
  across the 8 key lanes via `subgroupShuffle` on 1D `@workgroup_size(128)`), reused `rr2` for
  `stage_v`, and dropped `rq` (`14 → 10 KiB` LDS, `0` spills, probe checks
  `subgroupAll((sg_lane & 7u) == l.x)`). `--profile` call 2 GPU timestamps (shared-`rq` →
  register-hoisted, `relative` ms): RX 5700 XT `dots` `13.271 → 8.387` (`cswave32`, −36.8%) and
  `13.49 → 8.489` (Wave64, −37.1%), `jfk` `2.372 → 2.148` (`cswave32`) and `2.396 → 2.148` (Wave64);
  Radeon 760M Wave64 `dots` `48.063 → 23.093` (**−52.0%**), `jfk` `5.597 → 4.441` (−20.7%). Kept.
  Rejected switching `relative_f16.wgsl` to `enable f16;` (`vec4<f16>` LDS and registers): slightly
  slower on RX 5700 XT (`8.387 → 8.608` `cswave32`, `8.489 → 8.566` Wave64) and tied on 760M
  (`23.093 → 23.024`).

- 2026-12-19, Parakeet Conformer models, AMD Radeon RX 5700 XT (RADV NAVI10) and Radeon 760M (RADV
  PHOENIX): added `relative_f16.wgsl` (`f16`-packed shared tiles with `rr2` 64-bit position row
  packing, `exp2` softmax, and 8-lane `subgroupShuffleXor` reductions) for both `F = 16`
  cooperative-matrix adapters and non-cooperative subgroup-capable adapters (`SUBGROUP`,
  `subgroup_min_size >= 8`, probed for `width >= 8 && width * count == 128`). `wavo bench -n 10`
  A/B/A (`WAVO_KERNELS=portable` / this / `portable`) on Parakeet Ultra `dots`: RX 5700 XT warm
  median `255.1 / 244.0 / 255.1` (min `253.2 / 243.4 / 254.0`, −11.1 ms / −4.4%), Radeon 760M min
  `544.7 / 529.0 / 546.1` (−16.4 ms). `gpu::tests` and Parakeet fixtures match on both GPUs. Kept.

- 2026-12-08, Cohere Transcribe 2 (heads of 96 and 160), M5 (a MacBook Air, which throttles, so
  A/B/A): Apple's 8×8 flash kernel for heads of a multiple of 32 in blocks of 64 v columns
  (`wg.z`), each block scoring every key again, instead of the scores, softmax and values kernels,
  which took ~70 of the nano's 135 ms encoder on 32.5 s. A/B/A nano `jfk` 81.6 / 73.9 / 83.2,
  `dots` 356.1 / 299.3 / 363.7; 2B `jfk` 282.2 / 254.2 / 291.3, `dots` 1093.7 / 893.6 / 1181.2 ms
  (the reference 83.5 / 306, 220.8 / 796 when cool, with its word alignment). Fixtures exact.
  Kept. Against the reference without it (`transcribe-cli --timestamps segment`; wavo times
  pieces), idle M5, call medians A/B/A: nano `jfk` 69.0 vs 71.9, `dots` 261 vs 272; 2B `jfk` 193
  vs 197, `dots` 669 vs 689 ms.

- 2026-11-30, Whisper, GigaAM, Moonshine, AMD Radeon 760M (RADV PHOENIX, Wave64): replaced
  `flash_f16.wgsl`'s per-key conditional `sc` loads and second `sc` read in the softmax loop with
  branchless `vec4<f32>` LDS loads into `sv: array<vec4<f32>, KEYS / 4>`, `select` masking by
  `lim`, and contiguous 4-half `kv` writes (removing the per-key `s_cbranch_execz` / `lgkmcnt(0)`
  stalls in RADV's ISA), and narrowed `KS`/`KV` from `72`/`40` to `68`/`36` (`VT = 2304`,
  `kv: array<f16, 4608>`, 1 KiB less LDS) for 16-row conflict-free 8-byte strides. `wavo bench`
  A/B/A (`--device 760M`): GigaAM v3 Q8_0 `ru-long` (`-n 10`) `174.9 / 168.9 / 175.5` (min
  `173.1 / 166.9 / 173.7`), Moonshine Base `dots` (`-n 10`) `243.8 / 229.5 / 252.8` (min
  `233.0 / 227.6 / 234.1`) ms. Transcripts match byte-for-byte. Kept.

- 2026-11-30, Whisper, GigaAM, Moonshine, AMD Radeon 760M (RADV PHOENIX, Wave64): shrank
  `flash_f16.wgsl` from 64-key to 32-key blocks (`KV = 40`, `SS = 36`), aliased `kt`/
  `pt` with transposed `vt` in `kv: array<f16, 5120>` (20 KiB total LDS, raising occupancy from 1
  to 3 workgroups/WGP; 104 VGPRs), changed `put_v` to write transposed `[64][KV]` so `pv()` reads
  columns contiguously with `coopLoad<BM>`, and switched softmax to `exp2` with pre-scaled logits
  and a `j0 > 0` rescale guard. `wavo bench -n 10` A/B/A against `feat/radv-wave64-wmma` (`--device 1`):
  `whisper-turbo` `jfk` `1332.2 / 1211.1 / 1303.6` (min `1321.2 / 1205.4 / 1297.8`, −8.1%),
  `gigaam-v3` `ru-long` `231.3 / 221.7 / 231.6` (min `227.9 / 218.0 / 226.2`, −4.2%),
  `moonshine-base` `dots` `258.4 / 253.6 / 261.5` (min `257.3 / 251.3 / 258.4`, −2.4%) ms. A 24 KiB
  2-WGP layout regressed Whisper `flash` (`277 -> 402` ms in `--profile`). Byte-identical transcripts
  across Whisper Turbo, GigaAM v3, GigaAM v3 e2e-ctc, and Moonshine Base. Kept.
- 2026-10-12, Parakeet V2 and V3, portable flash attention with relative positions (head_dim ≤
  128, a multiple of 4) instead of the scores, softmax and values kernels: the flash kernel's
  layout (32 queries × 32 keys, 128 threads, each on 2 queries × 4 keys), with q + u, q + v, k and
  the block's 63 position rows staged in chunks of 32 columns (25 KB of shared memory); a thread
  reads the 6 consecutive rows its 8 scores need, so the skew is in the indexing and no score
  matrix exists. v is staged in two halves of 64 columns. N100 (GPU timestamps, `dots`):
  attention 4291 → 427 ms per call (the old `scores` alone 3797: 128-long dots of q + v with
  position rows read from memory per score). A/B/A N100 `jfk` 3498 / 3118 / 3502, `dots` 11695 /
  7841 / 11699 ms (reference Vulkan 3271 / 8830); RTX 4060 `dots` 229.2 / 182.3 / 230.0 ms.
  Fixtures exact (N100, M2; Apple keeps its 8×8 kernel). Kept.
- 2026-10-12, Moonshine, M2: Apple's 8×8 flash kernel for heads of a multiple of 4 (36, 52)
  instead of the portable one: a last fragment of 4 columns takes q from a zero-padded copy in
  shared memory (k's extra columns then add zeros), reads 4 floats past each v row and writes
  only its first 4 output columns; Moonshine's qkv rows padded to 64 (+4 floats). A/B/A: `dots`
  tiny 271 / 236 / 277, base 445 / 386 / 442 ms; fixtures exact. Kept. Staging that copy only
  for such heads: GigaAM `ru` 41.1 / 41.9 / 41.2 with it always, within noise without.
  - The partial fragment as a branch inside the d loop fails validation: Naga treats the loop
    variable as non-uniform around cooperative-matrix loads, so the tail is its own block.
- 2026-10-12, Whisper and Moonshine decoder: `attend` split over workgroups of 256 keys per head
  (each writes its maximum, sum and unnormalized output) and a `combine` dispatch per head that
  merges them, always both dispatches so a step's dispatch list (and its cached bind groups)
  doesn't depend on the number of keys. One workgroup per head had left most of the GPU idle (8
  heads on Moonshine). RTX 4060 A/B/A: whisper-turbo `jfk` 206.8 / 201.4 / 207.2, `ru-long`
  493.5 / 472.4 / 495.0, large-v3 `jfk` 472.9 / 420.7 / 472.5, tiny 29.2 / 23.3 / 28.0, Moonshine
  `dots` tiny 112.4 / 90.7 / 112.4, base 190.3 / 140.6 / 190.4 ms. M2: Moonshine `dots` tiny 292 /
  278 / 295, base 489 / 447 / 488, whisper-tiny `jfk` 74.5 / 68.7 / 74.5 ms, turbo within noise.
  Fixtures exact. Kept.
- 2026-10-12, Whisper, Moonshine and GigaAM, RTX 4060: flash attention on 16×16 F16 cooperative
  matrices (`flash_f16.wgsl`, after ggml's `flash_attn_cm1.comp`): four subgroups take 64
  queries, k and v staged as f16 per 64-key block, q and output fragments in registers, the
  scores and f16 probabilities through shared memory (45 KB). A/B/A against the portable flash
  kernel: whisper-turbo `jfk` 260 / 207 / 260, `ru-long` 602 / 495 / 603, large-v3 `jfk` 528 /
  471 / 528, tiny 31.2 / 29.2 / 30.1, GigaAM `ru-long` 75.2 / 70.4 / 75.0, Moonshine `dots` tiny
  114.9 / 112.2 / 114.7, base 194.5 / 190.3 / 194.4 ms; fixtures exact. Kept. Turbo `jfk` per
  call: attention 86 → 39 ms (~9.5 TFLOP/s).
  - A row maximum that moves only when passed by more than 8 (flash.wgsl's, fewer rescales):
    the same speed, but GigaAM e2e-ctc `ru-short` emitted a token a frame late. Rejected for the
    exact maximum.
- 2026-10-12, Whisper, Moonshine and GigaAM, portable flash attention for heads of ≤ 64 dims (a
  multiple of 4) without relative positions: a workgroup of 128 threads takes 32 queries of one
  head and walks the keys in blocks of 32 (q, k transposed and v in shared memory, 21 KB), each
  thread scoring 2 queries × 4 keys and summing 2 × 8 output columns, online softmax; no scores
  in memory. RTX 4060 A/B/A: whisper-turbo `jfk` 639 / 260 / 642, `ru-long` 1365 / 603 / 1370,
  GigaAM `ru-long` 124 / 79 / 124, Moonshine tiny `dots` 138 / 115 / 138, base 228 / 194 / 228
  ms; Parakeet unchanged. M1 A/B/A (main / this / main), Moonshine `dots` tiny 1021 / 835 / 1005,
  base 1980 / 1467 / 2030 ms (main's base spread wide; first and last main within 3%); on the M2
  only a rough A/B on a busy machine: tiny 424 → 302, base 687 → 498 ms, peak 187 → 120 and 259 →
  194 MiB (reference 138 / 236). Fixtures exact (all 21 models on the RTX 4060, M2).
  Kept. Turbo `jfk` on the RTX 4060 after it, GPU timestamps per call: attention 473 → 86 ms,
  GEMM 122, decoder gemv 23.5 and attend 13 ms. With the split decoder attention below, the N100:
  whisper-tiny `jfk` / `dots` 2269 / 5016 → 759 / 1988 ms (reference Vulkan 1340 / 3052).
  - On the M2 in place of the 8×8 `flash.wgsl`: turbo `jfk` 1232 → 1926, GigaAM `ru-long` 248 →
    333 ms. Not used there.
  - Writing a vector component by a runtime index (`a[i][r % 2u] = x` on a workgroup array of
    vectors) gave NaN on the M2: the staging writes whole vectors instead.
- 2026-10-11, Whisper and Moonshine, decoder `attend` in blocks of 2048 keys with an online
  softmax, so cross-attention takes any length (Moonshine runs one pass over the whole input):
  bit-identical up to 2048 keys; whisper-tiny `jfk` on the RTX 4060 50.0 / 51.2 / 51.5 ms on main,
  51.4 / 51.3 with it. Kept.
- 2026-10-10, Whisper and GigaAM, flash attention with the output in registers, 9.5 KB shared:
  Whisper jfk 1550 → 1403, GigaAM ru-long 297 → 276 ms, Parakeet unchanged; fixtures exact. Kept.
- 2026-10-10, Parakeet V2 and GigaAM, one flash kernel for both attentions. One layout (one
  subgroup, scores [16][80], accumulator [16][128]) slowed GigaAM ru-long 296 → 328.6 ms (305.7
  with a [16][64] accumulator): shared memory per query (occupancy) is the cost. Kept: one source
  whose override constant `REL` sizes the shared arrays and workgroup per pipeline; GigaAM
  unchanged. The portable relative attention adds `(q + v)·P` inside `scores` instead of a
  `pos_scores` kernel and buffer.
- 2026-10-10, Parakeet V2, flash attention with relative positions for head_dim 128: one 32-lane
  subgroup owns 16 queries and walks 64-key blocks; per block it scores its q + v rows against the
  80 positions the block needs (two passes of 5 × 2 fragments, 10% over the 72 + 72 needed),
  stores them with a row stride of 81 so position c + 15 − r of row r lands on key c, and loads
  them as the initial accumulators of the q + u · k scores; then online softmax and P·V with a
  [16][128] accumulator. jfk 180.5 → 160.3, dots 762 → 544 ms, no `ps` and `s` buffers. Kept. Two
  subgroups of 16 queries per workgroup: within noise, rejected for the simpler one.
- 2026-10-09, GigaAM, softmax with two lanes per row (each lane loops over 32 keys of one parity,
  one `subgroupShuffleXor` per reduction): rows 66 floats apart (unaligned) 98.5 ms, 72 apart
  (4-way bank conflicts) 55.5, column-major 16-float columns 56, vs 50.5 ms (GPU timestamps,
  ru-long). Rejected. Cooperative-matrix loads and stores on rows not 16-byte aligned cost ~2×.
  Ablations of the kept kernel: scores ~20, softmax ~17 and P·V ~13 ms of the 50.5.
- 2026-10-09, GigaAM, kernel specialized for head_dim 48 (constant loop bounds): 48.9 → 49.8 ms.
  No gain, rejected.
- 2026-10-09, GigaAM, 64-key blocks (scores in two 32-key halves, softmax with two keys per lane,
  one output load/store and rescale check per 64 keys): attention 56.4 → 48.9 ms, warm ru-long
  322.3 → 316.6 ms. Kept.
- 2026-10-09, GigaAM, skip the output rescale when a row's running max didn't move (exact, the
  factor would be 1): attention 71.4 → 56.4 ms, warm ru-long 337 → 322 ms. Kept.
- 2026-10-09, GigaAM, flash attention without workgroup barriers: each subgroup walks all keys on
  its own, loads k and v fragments from memory and syncs only with `subgroupBarrier` around its
  softmax. Attention ~111 → ~85 ms, ru-long 357.9 → 331.3 ms. Kept. Rows of qk/v past t (masked)
  must be finite: the arena's are.
- 2026-10-09, GigaAM, variants of the barrier version (ru-long): q tile staged once in shared
  memory 330.4 → 329.0, no gain, rejected; q fragments in an array of cooperative matrices 375.9 →
  394.2 (spills), rejected; shared memory 32 → 26 KB 376.5 → 374.4, no gain, rejected; k/v
  staging loops without division by head_dim 377.5 → 370.4, kept until the barrier-free kernel
  removed staging; softmax with lane = key and subgroupMax/Add instead of 2 lanes per row (16-way
  bank conflicts) no change alone, kept in the barrier-free kernel. Without the softmax/rescale
  phase attention saved 47 of 111 ms: the serial phase between barriers was the cost.

### Other encoder kernels and dispatches

- 2026-10-11, all models, Windows RTX 4060: the subgroup LayerNorm and conv_glu next to the 16×16
  GEMM: LayerNorm 5.0 → 8.2 ms on turbo `jfk`, conv_glu 0.89 → 1.16 ms on Parakeet V3 `dots` (GPU
  timestamps). Rejected there.

- 2026-10-10, Parakeet V2 and GigaAM, simplification (core + Parakeet 3171 → 3103 lines): one
  LayerNorm kernel whose rotary output runs behind a uniform head_dim check (without rotary the
  table binding aliases x and `yr` is a 4-byte spare, as WebGPU forbids aliased writable
  bindings), one `Pass::depthwise` with an optional first conv, `Norm` and `Depthwise` as one
  `Channels`, the decoder reading the joint's rows at the GEMM's padded width. Speed and fixtures
  unchanged. Kept. The rotary check inside the fast kernel's per-element loop cost GigaAM ru
  +0.3 ms, so the rotary output got its own loop.
- 2026-10-10, Parakeet V2, `first_depthwise` (conv0 + ReLU fused into conv2): 5.7 / 18.9 ms
  (jfk / dots) → 4.8 / 12.4 with weights as [tap][ch] → 3.3 / 11.3 with the 7×7 input pixels in
  shared memory → 0.88 / 3.06 with conv0's nine weights held as scalars (they were reloaded per
  tap). Kept. One workgroup per output row (mel rows in shared memory, weights in private arrays):
  5.1 / 14.7 ms, rejected.
- 2026-10-10, Parakeet V2, shared core for it (Conformer block, relative attention, conv_glu
  kernel size and affine mode, attention kernels in their own module): GigaAM unchanged, ru 43.1 /
  43.3, ru-long 296.1 / 296.3 ms. Kept.
- 2026-10-09, GigaAM, small encoder experiments on ru (encoder wall time with a temporary timer;
  the machine drifts ±1 ms over minutes), all rejected:
  - 48 extra one-workgroup im2col dispatches: 39.9–40.4 vs 39.8–40.5 ms, so a dispatch boundary
    costs little. (48 extra one-row LayerNorms +1.4 ms and 48 fewer −1.2 ms couldn't be told
    apart from the drift.)
  - Each block's output norm fused with the next block's first norm (the first output recomputed
    per element, −15 dispatches): 38.8–38.9 / 38.9–39.3 / 38.9–39.1 ms, no gain.
  - LayerNorm statistics with eight loads issued before their sums: 44.4 / 44.2 / 44.1 ms, no gain.
    LayerNorm rows held in a 32-entry register array: encoder +1.5 ms (likely spilled).

### CPU encoders

- 2026-11-21, all models, Apple M1 (4P + 4E, `aarch64-apple-darwin`, `FEAT_DotProd`):
  - Split-byte exact 16-bit `sdot` Q8_0 GEMM (`q = hi * 256 + lo`, `hi` in `-127..=127`, `lo` in
    `-128..=127`, scale `max / 32639`, two `sdot` passes per 32-weight block with `sum_hi << 8`,
    3×16 sub-tiles with zero register spills, `WAVO_KERNELS=portable` falls back to f32 NEON),
    plus 4× `kk`-unrolled `vfmaq_laneq_f32` f32 NEON tile, 4×4 transposed `Linear::pack` and
    `panels`, per-worker persistent thread pool (`p_cores()` for bandwidth-bound `gemv`/`matvecs`
    and frontends, `threads()` for `gemm`), 128-bit NEON `dot`, full-block `Q8::rows`, Estrin
    `ops::exp`/`gelu`, 16-lane pairwise `moments`/`softmax`/`attend`, and vectorized `rope`/
    `group_norm`/`im2col`.
  - Quiet M1 back-to-back A/B against `085e861` (`wavo bench --backend cpu`, warm median ms):
    `whisper-large-v3-turbo` `jfk` 9240 → 4832 (1.91×), `gigaam-v3` `ru-short` 576 → 259 (2.23×),
    `parakeet-v2` `jfk` 811 → 392 (2.07×), `parakeet-v3` `jfk` 793 → 454 (1.75×; min 391),
    `whisper-tiny` `jfk` 268 → 167 (1.60×), `moonshine-tiny` `jfk` 110 → 71 (1.55×); ANE
    `gigaam-v3` `ru-short` 49.4 → 49.2 (first 66.4 → 55.6); Metal `whisper-turbo` `jfk` 1916 → 1921
    (min 1907 → 1902). Ryzen 5 8600G (AVX2+FMA, AVX512-VNNI, 12t) CPU warm median: `gigaam-v3`
    `ru-short` 271 → 173 (1.57×), `ru-long` 748 → 585 (1.28×), `parakeet-v2` 408 → 320 (1.28×),
    `parakeet-v3` 455 → 338 (1.35×), `whisper-tiny` 180 → 145 (1.24×), `moonshine-tiny` 91 → 62
    (1.47×), `whisper-turbo` 3531 → 3190 (1.11×). Ryzen 9 5950X (AVX2+FMA, 32t) CPU warm median:
    `gigaam-v3` `ru-short` 1710 → 355 (4.82×), `ru-long` 3615 → 867 (4.17×), `parakeet-v2` 1747 →
    817 (2.14×), `parakeet-v3` 2002 → 739 (2.71×), `whisper-tiny` 535 → 317 (1.69×),
    `moonshine-tiny` 287 → 132 (2.17×), `whisper-turbo` 7304 → 4394 (1.66×). All 63 `make test-all`
    fixtures exact on `sdot` and portable CPU fixtures exact on `WAVO_KERNELS=portable`. Kept.

N100 (4 Gracemont cores, AVX2 + AVX-VNNI, one 2 MB L2 for all four; 3.0 GHz on one core, 2.4 on
two, 2.2 on four), `ru-30s.wav` (30 s of Russian), gigaam-v3-e2e-rnnt, `wavo bench --backend cpu`
warm medians under `taskset`. onnx-asr 0.12 int8 (onnxruntime) on the same cores: warm 6.07 / 5.42 s,
first call 11.2 / 12.5 s, load 1.3–1.6 s, 0.55 GB (2 / 4 cores).

- 2026-11-14, GigaAM, f32 GEMM: Q8_0 W unpacked per 16-row panel into f32, groups of panels
  that fit 384 KiB, 6 × 16 FMA tile (AVX2 / NEON), jobs of panel group × row range on scoped
  threads; attention per head in blocks of 48 queries through the same tile; LayerNorm, GLU,
  depthwise conv, softmax and SiLU in vectorized f32 with a branch-free exp. Fixtures exact on
  every GigaAM model. 1 / 2 / 4 cores: 9.3 / 5.8 / 4.4 s. On two cores ff 3.4 s, q/k/v/out
  0.87, pointwise 0.65, attention 0.69, the rest 0.2: the GEMMs run at 65 GFLOP/s, 85% of the
  FMA peak at 2.4 GHz. Kept.
- 2026-11-14, F16 pointwise weights kept F16 and widened per panel, Q8_0 vectors reserved
  exactly: RSS 492 → 338 MB, speed the same. Kept.
- 2026-11-14, Q8_0 GEMMs with `a` rounded per 32 values to i16 (scale max / 32767) and
  `vpdpwssd` (AVX-VNNI), exact i32 sums scaled per block: A/B/A 2 cores 5.77 / 5.35 / 5.78 s,
  4 cores 4.35 / 3.92 / 4.35 s; fixtures exact. Gracemont runs a ymm VNNI no faster per
  multiply-add than two FMAs, so the gain is the halved panels. Kept, `WAVO_KERNELS=portable`
  turns it off.
- 2026-11-14, `a` rounded to i8 per 32 values (ggml's Q8_0 × Q8_0, which `vpdpbusd` / `sdot` would
  run twice as fast as i16), simulated on the f32 tile: ru-short loses a comma, multilingual jfk
  a space. Rejected.
- 2026-11-14, Parakeet V3 (24 layers of d 1024, 8× subsampling): relative attention per head
  through the same tile, `(q + v)·pos` over the position rows a block of queries reads, added to
  the scores before the softmax; the subsampling in chunks of 64 frames, conv0 recomputed per
  conv2 row. Fixtures exact on every Parakeet model. 2 / 4 cores warm 7.70 / 5.63 s, first call
  (whole process) 7.98 / 5.90 s, 0.84 GB; subsampling 0.15 s of 7.4: the blocks run at GigaAM's
  rate, with 1.46× its multiply-adds. onnx-asr int8 `nemo-parakeet-tdt-0.6b-v3`: warm 7.81 /
  5.84 s, first call 12.0 / 12.7 s after a 2.0–2.2 s load, 1.62 GB, and "передов" for
  "периодов". Kept.
- 2026-11-14, Ryzen 9 7945HX (Zen 4: AVX-512 with VNNI but no AVX-VNNI, 512-bit operations in two
  256-bit halves), warm medians on 2 / 16 threads pinned to separate cores, GigaAM v3 e2e-rnnt and
  Parakeet V3 on `ru-30s.wav`. f32 ymm tile: 1401 / 412 and 1985 / 615 ms. The same tile on zmm
  (one vector per row): 1388 / 407 and 1959 / 610. The i16 tile with AVX512-VNNI's `vpdpwssd`
  on ymm: 1070 / 431 and 1424 / 622; on zmm: 1054 / 435 and 1400 / 626. All bit-identical. Kept
  the ymm AVX512-VNNI tier (the AVX-VNNI one with the EVEX instruction, −24–28% on two cores; on
  16 the per-GEMM quantize pass costs about what it saves); zmm rejected at 1–2%.

- 2026-11-14, Whisper and Moonshine (`cpu::transformer`): the conv stems as im2col GEMMs, the
  pre-LN blocks through the same tiles, decoding one token per step with `gemv` over Q8_0 rows and
  the self- and cross-attention caches rounded to f16 as on the GPU. W and `a` of every GEMM
  rounded to f16 first, as the GPU's GEMM rounds them: without it ivrit he-long gives "החללה" for
  "החלאה"; GigaAM and Parakeet fixtures stay exact. Fixtures exact on every Whisper and Moonshine
  model on NEON, AVX-VNNI and AVX512-VNNI. N100 `ru-30s.wav` warm 2 / 4 cores: tiny 1.43 / 1.44,
  base 5.3 / 4.5, small 17.6 / 13.8, turbo 80 / 57 s; small on two cores per 30 s window encoder
  ~6 s, cross K/V 0.77 s, a step ~35 ms (two windows: the first ends at 16 s). faster-whisper int8
  beam 1 on the same cores: tiny 1.03 / 1.04, base 3.3 / 3.0, small 10.1–11.9 / 9.3 s, 0.27–0.84 GB
  against wavo's 0.09–0.56. Moonshine `dots.wav` (35 s) whole process: tiny 2.5 / 2.3, base
  3.7 / 3.3 s. Kept; int8 activations, as faster-whisper's, rejected above.

### CPU decoders

- 2026-11-18, Parakeet Ultra, Q4_K decoder weights stay packed: nibbles in weight order and the
  f32 products `d·scale` and `dmin·min` per 32. The AVX2 tile uses `dot`'s 16-wide FMAs and
  matches it bit for bit, including a short last group of rows (`256×6`) and a row that crosses
  a block (`320×4`). Packing the decoder rows while the K tile was still f32 put Ultra about 3 ms
  ahead of Q8 on `jfk` and `dots`, and GigaAM did not move. Kept with that GEMM change.
  GigaAM's decoder still expands both quants to f32.

- 2026-10-10, all models, x86_64: runtime-dispatched AVX2 + FMA versions of the decoder tiles and
  `Q8::rows`, bit-identical. N100 default build decoder ru-long 1243 → 55, dots 2031 → 236 ms;
  warm ru-long 8515 → 7418 ms. Kept.
- 2026-10-10, x86_64, `-C target-cpu=native` (`mul_add` without FMA is a libm call): N100 decoder
  13–15× faster on GigaAM, 2.6–2.8× on Parakeet V2 (warm ru-short 2536 → 2133, dots 13628 → 12337
  ms); RTX 4060 box warm ru 234 → 24, V3 dots 2799 → 585 ms. Not kept as a build flag: the
  runtime-dispatched AVX2 tiles above replace it.
- 2026-10-10, Parakeet V3 and V2, decoder weights Q8_0 on four threads (direct timer, median of 18
  calls). F32 before: V3 decode 76 / 68 / 70 ms (the 8198 × 640 joint 31–42 ms, the predictor
  0.9–1.1 ms per token against V2's 0.52: the joint's 21 MB evicted the LSTM from L2), V2 20.5 /
  114 ms (jfk / dots).
  - Every decoder weight Q8_0, dequantized in NEON registers, bit-identical: one thread per
    product V3 51 / 77 / 73, with each layer's `Wx·x` on a second thread 41 / 61 / 58 ms. The
    kernel alone (8200 × 640): 486 µs, ~10.8 G weights/s, near its limit of 19 NEON ops per 16
    weights.
  - Rows split evenly over scoped threads: the kernel on 2 / 3 / 4 / 6 / 8 threads 265 / ~197 /
    ~161 / 211 / ~182 µs (past four the efficiency cores set the pace; a scoped spawn costs 7–15
    µs); in place the V3 joint on four threads took 8–17 ms from run to run. Rejected.
  - Blocks of 64 rows handed to four threads as they come free (a locked chunk iterator; a
    layer's two products share it): the kernel 149–152 µs; decode V3 21–25 / 31–36 / 29–35, V2
    13–15 / 71–78 ms; 3, 6 and 8 threads slower. Kept at four. `joint.pred` on one thread or four:
    the same, so `matvecs` always uses four.
  - Dequantizing each group of 4 rows into a buffer for the F32 `tile::<4, 1>` (~29 lines less):
    1965 vs 486 µs per kernel call. Rejected.
  - Warm: V3 jfk 175 → 150, ru-short 197 → 160, uk-short 194 → 162 ms; V2 jfk 150 → 144, dots
    498 → 461 ms; GigaAM unchanged. Peak V3 808 → 762, V2 794 → 766 MiB (dots). Kept (+95 lines
    in `src/cpu.rs`).
- 2026-10-10, Parakeet V2, LSTM (direct timer, dots / jfk; the F32 step streams 28 MB: 129 / 24.0
  ms):
  - Each layer's `Wx·x` on a scoped thread while `Wh·h` runs on the caller (bit-identical, no
    waiting thread between steps): 113 / 20.4 ms, warm dots 517 → 501 ms. Kept (6 lines).
  - Four threads (row halves of `Wx` and `Wh`): 122–130 / 22.3–22.8 ms. Rejected: three spawns per
    layer and one memory bus.
  - LSTM weights Q8_0 (7 MB, fits in L2) dequantized in NEON registers: one thread 142 / 25.5 ms
    (compute-bound on widen, convert and scale), two threads 96.7 / 17.5 ms and −24 MiB. Rejected
    then for ~40 lines of NEON against 16 / 3 ms; adopted with V3 (above).
  - Dequantizing 16 rows at a time into a buffer for the F32 tiles: 129 / 23.3 ms with threads.
    Rejected.
  - Layer 0's `Wx·embed[token]` cached per call (dots repeats 92 of its 194 tokens, jfk 11 of 33):
    warm jfk 149.6 / 148.6 / 149.8, dots 503.8 / 499.5 / 500.1 ms. Within noise, rejected.
- 2026-10-09, GigaAM, NEON tiles (`std::arch::aarch64`): a tile computes 2 rows × 2 frames or 4
  rows × 1 frame with `dot`'s 16 lanes and pairwise sum, bit-identical; the joint scores frames in
  pairs against one predictor output (~8% rescored). Decoder ru-long 38.5 → 27.2 ms, warm 315 →
  306 ms. Kept. 4 × 1 tiles alone 31.3 ms; spans of 4 frames with 1 × 4 tiles 29.8 ms (18%
  rescored). After it: pair spans 13.9, LSTM + predictor 9.8 (~57 GB/s from L2), single-frame
  joints 3.2 ms; the reference spends 19 ms (Accelerate sgemm on 32-frame spans).
- 2026-10-09, GigaAM, removed the helper thread below (a library must not busy-wait a core, and a
  panic in the main loop would hang `thread::scope` on it): decoder 26 → 38.5 ms on ru-long.
  Single-threaded replacements, all slower than the plain matvec (38.7 ms):
  - 4 joint rows per pass over z, so each z chunk loads once for 4 rows: generic `dots<const R>`
    94 ms (accumulators spilled), index loops 43.5 ms (bounds checks, z reloaded per row), zipped
    row iterators 61.6 ms (LLVM's SLP vectorizer transposes across rows with shuffles). Rejected;
    needed NEON intrinsics (the tiles above).
  - Spans of frames sharing one predictor output, rows outer and frames inner (the reference's
    lookahead): not retried after the 8-frame try below. The matvec is bound by L1 loads and FMAs,
    not L2 traffic, so a weight row kept in L1 across frames saves nothing unless its registers
    are reused across frames, and the frames after each emission are rescored (~20% more dots).
- 2026-10-09, GigaAM, a helper thread scores the upper half of the joint vocabulary, spinning on
  an atomic step counter during `decode`: decoder 38 → 26 ms, warm ru-long 343.1 → ~332 ms,
  bit-exact. Kept, then removed (above).
- 2026-10-09, GigaAM, decoder dot: 32 accumulators 43 → 48 ms (the 32 scalar adds of the final sum
  dominate a 320-long dot), rejected; 16 FMA accumulators summed pairwise 43 → 38.5 ms, kept.
- 2026-10-09, GigaAM, joint scored for spans of 8 frames per weight pass while the predictor
  output is unchanged: ru-long 397.5 → 417.2 ms. Rejected: rescoring the frames after each token
  outweighs the cache reuse.
- 2026-11-14, x86_64, `dot` through an AVX2 + FMA version when the CPU has them: built without
  FMA, `mul_add` is a libm call per element, and the Whisper and Moonshine decoders' attention
  scores run through `dot`. Bit-identical (both fused). N100 whisper-small `ru-30s.wav` warm on
  two cores 20.0 → 17.6 s. Kept.
- 2026-12-20, Ryzen 5 8600G, CPU hardening + zero-drift optimizations (cached panel-group packing
  in `gemm::jobs`, L1-blocked 32-weight `x86::pack`, dynamic `gemv` chunk floor, lock-free
  `AtomicUsize` `matvecs_into`, runtime `avx2` dispatch for `Rfft8` and `ops::{mel_filter8, ln_*,
  log10_*}`, `u == 0` twiddle skip in `stage_r4`/`stage_r5`, 16-lane `sum_sq_slice`, Whisper
  silent-tail skip and `par_min_frames = 256`): A/B/A warm medians vs `04ca95e` (`-n 15`):
  `moonshine-tiny` `jfk` 46.3 / 43.2 / 46.3 ms (−6.7%), `parakeet-v3` `jfk` 239.7 / 228.1 /
  235.1 ms (−3.9%), `gigaam-v3` `ru-short` 142.6 / 141.9 / 143.1, `ru-long` 508.5 / 499.6 / 499.8,
  `whisper-tiny` `jfk` (`-n 25`) 116.0 / 117.9 / 117.6 (min 108.3 / 108.0 / 109.0); vs `main`
  (`7305df3`, `-n 15`/`-n 10`): `gigaam-v3` `ru-short` 236.6 / 141.6 / 238.5 (1.68×), `ru-long`
  675.2 / 490.8 / 683.7 (1.38×), `parakeet-v3` `jfk` 351.0 / 229.5 / 354.2 (1.54×),
  `whisper-tiny` `jfk` 154.3 / 119.6 / 154.2 (1.29×), `moonshine-tiny` `jfk` 79.3 / 44.0 / 78.6
  (1.79×), RX 5700 XT `parakeet-ultra` `dots` 273.0 / 243.8 / 273.7 (1.12×). Kept.
- 2026-12-20, Ryzen 5 8600G, x86 Q8 rows in 32-weight blocks: A/B/A warm medians with 10 calls,
  parent PR / candidate / parent PR. GigaAM `ru-short`: 154.6 / 164.5 / 158.6 ms; Parakeet V3
  `jfk`: 250.7 / 259.1 / 249.1 ms. The candidate was 5.0% and 3.7% slower than the mean of its
  two reference runs. Rejected and reverted.

### Whisper decoder

- 2026-12-21, MOSS-Transcribe-Diarize 0.9B (`moss-transcribe-q8_0.gguf`) and shared GPU decoder /
  prefill kernels on AMD Radeon RX 5700 XT (RADV NAVI10, Vulkan, 448 GB/s GDDR6, 9.75 TFLOPS F32):
  baseline `3cbbff7` → `feat/moss-perf` warm medians (`wavo bench -n 5`): `jfk` (11 s)
  `782.5 → 412.6 ms` (−47%, 1.90×), `dots` (35.3 s) `2408.1 → 1193.6 ms` (−50%, 2.02×),
  `nemotron3-diar-8spk-mix-trunc` (`8spk`, 91.4 s, 4 chunks, 1263 prompt, 652 gen)
  `5578.4 → 2751.8 ms` (−51%, 2.03×, 33.2× real-time, `min 2750.8 ms`), load `248 → 195 ms`, all
  transcripts byte-exact. Kept:
  - Enabled Wave64-safe `subgroup.wgsl` in `Gpu::decoder()` for all adapters with `SUBGROUP |
    SUBGROUP_BARRIER`, 4×-unrolled 8-row/wg `gemv` + `a4` `vec4` loads + scalar `group_sum` +
    `gemv_wide` (1 row per 64-thread workgroup for `cols <= 8192 && k >= 512`), 8×/4× unrolled
    `attend`, two-stage parallel `argmax` (`n > 4096`), and parallel MOSS model load (`3d0a945`,
    `42d9a65`).
  - Merged `feat/vulkan-f16-subgroup` (`gemm_f16.wgsl`, `flash_sg.wgsl`, `relative_f16.wgsl`),
    cutting encoder + prefill on `8spk` (`e21fcc7`).
  - Fused `qkv_norm_pack` in `cohere.wgsl` (−56 dispatches/tok), subgroup `total()` in `zap.wgsl`
    and `cohere.wgsl`, single-wave `@workgroup_size(64)` `rms_norm_row` with `vec4` loads, and
    `AHEAD = 8` (`7651b68`, `0a5539d`).
  - Subgroup `flash_causal.wgsl` (register-hoisted f16 Q, 8 KiB LDS, `exp2`, causal early-out) for
    `Pass::attend_rows` (`51.5 → 20.1 ms` on 858 rows, 2.56×), 16×16 LDS-transposed `pack`
    (`10.3 → 3.4 ms`), subgroup `reduce128` in `combine` (`209 → ~145 µs/tok`), and batched
    multi-chunk Whisper encoder (`flash_sg` across `wg.z` + 6000-row GEMMs on `8spk`).
  - Register-only 1-wave `gemv_wide_rms` (zero LDS/barriers on Wave64, fusing `rms_norm` into
    `qkv`) + row-interleaved `linear_interleaved` `[up_0, gate_0, ...]` with fused
    `gemv_wide_rms_swiglu` (7 dispatches/layer, eliminating 84 dispatches/tok: `8spk`
    `2995.8 → 2887.7 ms`, `dots` `1299.4 → 1252.6 ms`, `jfk` `437.4 → 423.7 ms`).
  - Pipelined `Gpu::record` + `Gpu::finish` across `AHEAD = 8` decode batches (overlapping CPU
    command recording with GPU execution and dropping inter-batch `gpu.write`), parallel multi-chunk
    mel frontend, and inlining `Pass::copy_rows` into the active `CommandEncoder` without extra
    submits/polls (`8spk` `2887.7 → 2751.8 ms`, `dots` `1252.6 → 1193.6 ms`, `jfk`
    `423.7 → 412.6 ms`).
  Rejected (all deleted):
  - `ATTEND_KEYS = 64` (`8spk` `5486 → 5780 ms`), `attend_gqa2` at `KEYS = 256` (`3069 → 3423 ms`)
    and at `KEYS = 64` (`2995.8 → 3193.9 ms`; 182 MB unique KV was already L2-cached on the second Q
    head while halving waves and quadrupling `combine` parts hurt), contiguous-4 `V`-loop in
    `attend` (`3002.3 ms`, flat), `combine64` (`2919.6 ms`, +32 ms) and `combine_split` (`2895.0 ms`,
    +7 ms), smaller KV `cols` cap (no change), `Pass::layers` 4-layer batching (wall-neutral).
  - `gemv_swiglu` into `down` (+52 ms, recomputed `exp` per output row) and into stacked `up`
    (+26 ms, split memory streams), 2-row `gemv_wide_rms` on `qkv` (`2953–2989 ms`, +65–101 ms),
    `gemv_wide128` on `out`/`down` (`2908.4 ms`, +21 ms from LDS `sum128` barriers), `dot16_q8`
    (`vec4<u32>`, `3021.3 ms`, +25 ms), `w2: array<vec2<u32>>` 64-bit loads (`2933.4 ms`, +46 ms on
    RDNA1), 2-row `gemv` on `embed` (+10 ms), 2D `gemv_wide` on `embed` (`2905.2 ms`, +18 ms),
    `store_linear` + 4× unroll (`2761.0 ms`, flat), `gemv_rms` LDS prologue (2.2× slower),
    32-weight/lane Q8_0 `gemv` (`3348 → 3812 ms`), `layer_norm_64` (`2896.3 ms`, +9 ms), adaptive
    `AHEAD = 16` (`8spk` −10 ms but `dots` +22 ms EOS overshoot).
  - Trimming Whisper encoder frames on short tail chunks (altered `8spk` transcript).
  - Lossless on-GPU `Q4_0` self-speculative decoding (`pack_q4`, `gemv_q4`, `gemv_batch`,
    `attend_batch`): bit-exact on `jfk`/`dots`/`8spk` with 97.1% / 99.3% / 93.6% clean-KV token
    acceptance (6.3–7.8 tok/round at `K = 7`), but a 28-layer `Q4_0` draft still cost `~2.1–2.4
    ms/tok` (356 MB weights+scales + 183 MB full KV + 254 dispatches, ~73% of `Q8_0`'s 3.3 ms/tok),
    and `verify(8)` took `8.9–15.1 ms` across direct `gemv_batch`, LDS-staged `gemv_batch`, and
    `gemm_f16`; windowed KV (`WIN=256/512`) broke multi-speaker acceptance on `8spk`, and skipping
    4/8/12 layers dropped acceptance to 36.9% / 20.3% / 4.7%. Rejected (tracked separately for
    EAGLE / ZTSS).

- 2026-12-13, Qwen3-ASR, after the first pass (encoder, prompt, 4 steps) a pass a step, recorded
  while the GPU runs the one before as Whisper's, instead of passes of 4: on short clips the steps
  past `<|im_end|>` cost more than a pass of its own. M2 warm medians, 4 / 1 steps a pass, A/B/A:
  0.6B 1 s 137 / 113, 2 s 177 / 154, 5 s 286–291 / 291–293, 10 s 482–492 / 489–496; 1.7B 1 s 315
  / 255–259, 2 s 403–407 / 346–348, 5 s 753–757 / 695–702, 10 s 1199–1208 / 1211–1217 ms (2 steps
  a pass in between). M5: 0.6B 1 s 96 → 81–84, 1.7B 1 s 248–252 → 202–209, 5 s 490–511 → 459 ms.
  Fixtures exact. Kept.
- 2026-12-13, Qwen3-ASR, passes of one step two in flight, each reading its token from the slot
  where the one before left its argmax, submitted before the CPU reads that one (a submit / wait
  pair without the mark): the GPU never waits for the CPU, ~0.35 ms a pass on the M2, so first
  calls on 5–10 s were 1–2% lower (1.7B 5 s 804–814 → 788–797 ms), but the step after the end,
  which nothing waits for, delays the next call: warm 1.7B 1 s 256 → 276, 2 s 347 → 362 ms; the
  M5 the same within noise. Rejected.

- 2026-12-13, every decoder's gemv: a workgroup of 256 on 4 rows, its 8 subgroups splitting k,
  instead of a subgroup a row. M2, 4 Qwen3-ASR steps 0.6B 35.8 → 34.4–35.0, 1.7B 86.4 →
  83.4–84.4 ms; warm 5 s 0.6B 302.6 → 291.6–299.1, 1.7B 785.5 → 766.1–769.6; whisper-turbo 10 s
  1217 → 1211, Cohere 2B 5 s 219.7 → 215.4 ms. Kept.

- 2026-12-13, Qwen3-ASR, fewer and shorter dispatches a step: the argmax in one pass (each
  thread the first of its largest over 4 loads at a time) instead of two; `attend` writes o
  itself when one part holds all keys, without the combine; q's and k's head norms in one
  dispatch (`qk_norm`); `attend`'s scores 8 K words ahead. Together ~1% on the M2 (1.7B 5 s
  ~832 → 821 ms, not A/B/A). Kept.

- 2026-12-09, Cohere, four decoder steps in one GPU pass, each reading its token from the slot
  where the step before left its argmax (`Pass::argmax` takes the slot); the steps after
  `<|endoftext|>` are thrown away. On the M2 a nano step alone was 1.79 ms a pass and a second one
  in the same pass 1.40 more: ~0.39 ms of recording (0.07), submit and readback per pass. Steps
  per pass, M2 call medians on the 5 s / 15 s clips: 1: 96.0 / 225.4, 2: 92.8 / 212.7, 4: 90.7 /
  206.4, 8: 96.3 / 209.9 ms (8 wastes more after the end). The hour of English (392 pieces of 2–15
  s, `batch`, process wall) 1 / 4 / 1 / 4: 55.08 / 52.43 / 55.32 / 52.33 s, transcribe.cpp 0.6.0
  52.5 (`scripts/speed.py`). M5 5 s 56.4 → 52.5 ms. Fixtures exact. Kept.
- 2026-10-12, Whisper and Moonshine, the decoder's reductions on subgroups with the fast tier
  (Apple, NVIDIA: `subgroupAdd` for the gemv's 32-lane sums, subgroup sums and maxima across the 8
  subgroups of `attend`'s and the one-row LayerNorm's 256 threads; subgroup.wgsl's functions put
  in place of the portable ones). A/B/A RTX 4060 turbo `jfk` 197.6 / 196.6 / 197.7, `ru-long`
  456.0 / 451.9 / 456.2, large-v3 `jfk` 385.1 / 375.1 / 385.0 ms; M1 whisper-tiny `jfk` 118.4 /
  113.0 / 117.9, Moonshine tiny `dots` 418.5 / 380.7 / 408.1, turbo `jfk` 1766 / 1754 / 1766 ms;
  N100 (portable, unchanged kernels) `jfk` 734 / 736 / 735, `dots` 1863 / 1869 / 1863 ms. Fixtures
  exact. Kept. Of the large-v3 gain the gemv alone gave 384 → 377, `attend` and LayerNorm the rest.
  - The fast LayerNorm (one subgroup per row) for the decoder's rows on the RTX 4060: a step 1.066
    → 1.186 ms on turbo `ru-long`. Rejected.
- 2026-10-12, Whisper and Moonshine, LayerNorm and the merge of `attend`'s parts computed by every
  workgroup of the gemv after them (a prologue into 5 KB of shared memory, the same arithmetic;
  21 dispatches less per turbo token). RTX 4060 A/B/A turbo `jfk` 197.3 / 197.4 / 197.6, `ru-long`
  455.5 / 457.8 / 456.0, large-v3 `jfk` 383.6 / 386.4 / 384.0 ms; M2 whisper-tiny `jfk` 63.9 / 67.5
  / 63.4, Moonshine tiny `dots` 225.5 / 239.1 / 228.2 ms. Each gemv's prologue (two 256-thread
  sums before its first weight load, in each of the head's 1622 workgroups) cost what the dispatch
  had: head 274 → 280 µs, fc1 32 → 37, the merging gemvs 11 → 14. Rejected.
  - Upper bound, timing only: the 25 LayerNorm, merge and pack dispatches of a turbo token
    removed outright, 1.097 → 0.973 ms per step.
- 2026-10-12, Whisper, the next step recorded while the GPU runs one (`Gpu::record` and
  `finish`; the token comes from a buffer written before the submit). On the RTX 4060 recording a
  step took ~0.1 ms of its ~1.2 with the GPU idle. A/B/A turbo `jfk` 199.2 / 196.5 / 199.6,
  `ru-long` 464.3 / 455.7 / 465.7 ms; M2 whisper-tiny `jfk` 65.3 / 64.5 / 64.4 ms (noise); N100
  whisper-tiny `jfk` 747 / 735 / 747, `dots` 1943 / 1865 / 1943 ms. Fixtures exact. Kept.
- 2026-10-12, Whisper and Moonshine, the decoder caches with K transposed (pair i of position j
  at word i·cols + j; V stays by position), so `attend`'s threads, one key each, read consecutive
  words; the cross cache is packed in runs of 64 positions. RTX 4060 (turbo, GPU timestamps):
  cross `attend` 48 → 35 µs per layer and token, its pack 39 → 116 µs per layer and window.
  A/B/A turbo `jfk` 200.3 / 199.2 / 200.6, `ru-long` 470.5 / 465.5 / 470.8 ms; M2 whisper-tiny
  `jfk` 67.5 / 65.0 / 67.1, Moonshine tiny `dots` 238.2 / 226.0 / 238.4, turbo `jfk` 1242 / 1247
  / 1241 ms (noise); N100 whisper-tiny `jfk` 758 / 749 / 759, `dots` 1992 / 1945 / 1990 ms.
  Fixtures exact. Kept.
  - Ablations before it (RTX 4060, timing only): cross `attend` 48 µs, 24 without the K reads,
    8.5 without K and V. V ran at ~256 GB/s, K (128-byte runs 5 KB apart, a run per thread) at
    ~160. 16-byte K loads per thread on the old layout: 49 µs, no gain.
- 2026-10-12, Whisper, gemv with one 16-byte vector of W per thread and row, 1, 2 or 4 rows per
  32 threads (RTX 4060, turbo, GPU timestamps): every shape within ±3% of the kept kernel
  (1280×1280 10.8 → 10.9–11.4 µs, 5120×1280 32.4 → 30.8–32.3, 1280×5120 31.3 → 31.0–33.4, the
  head 274 → 273–275). The head already streams at ~258 GB/s of the 272 peak, the layers at
  ~200–225 (dispatch ramp and tail). Rejected.
- 2026-10-10, Whisper, decoder gemv over 4 rows per 32 threads: jfk 1603 → 1563 ms. Kept.

### Frontend and FFT

- 2026-12-09, Parakeet's frontend (Parakeet, Cohere, the diarizer), frames in blocks of 32 on the
  CPU's threads (`cpu::par_each`), each computed as before: features bit-identical. M2 nano 5 s
  clip, frontend 1.35 ms one thread (transcribe.cpp 0.5), 15 s 4.19 (1.4). The hour of English
  (392 pieces, `batch`, process wall) A/B ×3: Parakeet V3 52.18 / 50.75, 51.37 / 50.92, 51.40 /
  50.79 s; Cohere nano 52.4 → 51.6 / 51.4 s (with four decoder steps a pass: Whisper decoder).
  Kept.

- 2026-11-21, all models (Apple M1, synthetic 16 kHz audio, warm medians of 25): pure safe
  autovectorized 8-frame batched real-to-complex mixed-radix `{2, 4, 5}` FFT (`Rfft8<f32>` / `Rfft8<f64>`,
  local non-aliasing `[T; 8]` stages so every stage emits zero scalar float ops on ARM64 NEON),
  compact sparse mel filterbank with 4×8 block transposes (`ops::mel_filter8<T>`),
  16-wide Estrin `ops::ln` (`ln_clamp_inplace`, `ln_add_inplace`, `log10_floor_inplace`),
  L1-resident 32-frame pre-emphasis tiles and row-major NEON normalization in Parakeet, active-prefix
  4-thread split in Whisper and thresholded 4-thread splits in GigaAM/Parakeet. GigaAM-64 4.5 / 11 /
  33.8 s: 0.562 / 1.375 / 4.236 → 0.128 / 0.142 / 0.325 ms (4.4–13×); GigaAM-128 33.8 s: 5.461 →
  0.372 ms (14.7×); Parakeet 5.3 / 11 / 35.3 s compute: 1.573 / 3.279 / 10.559 → 0.225 / 0.383 /
  1.058 ms (7–10×; `log_mel` 35.3 s 9.136 → 0.798 ms, max 1 ULP); Whisper-80 11 / 30 s: 3.085 /
  3.260 → 0.311 / 0.542 ms (6–10×); Whisper-128 30 / 33.8 s: 3.584 / 4.011 → 0.617 / 0.680 ms
  (5.8–5.9×). Raw FFT per 1000 frames: 320 f32 0.636 → 0.200 ms, 400 f32 3.234 → 0.304 ms (10.6×,
  eliminating O(25²) leaf), 512 f64 1.812 → 0.564 ms. Kept on `feat/log-mel-simd`.
- 2026-10-10, all models, the own FFT with two radix-2 stages per pass (same butterflies, half
  the memory passes): 7945HX Parakeet jfk mel 4.24 / 4.22 / 4.28 / 4.16 ms, FFT 320 0.41 → 0.54
  µs. Rejected: no gain.
- 2026-10-09, GigaAM, one frame at a time in a reused buffer (no 8.6 MB spectrum on ru-long, no
  div/mod per sample), each mel filter's `dot` only over its nonzero bins in 16-bin chunks (the
  skipped terms are exact zeros): mel bit-identical, frontend ru-long 7.6 → 4.4 ms (the rest is the
  FFT ~3 ms and `ln`), warm ru-long 307.8 → 303.2 ms. Kept.
- 2026-10-09, GigaAM, mel filterbank with the vectorized dot: mel 25 → 8 ms on ru-long. Kept.

### Load and first call

The reference's `load_ms` covers less than wavo's load: not its first GGUF parse (`Loader::open`
runs before the timer) and no Metal pipelines, which ggml compiles in the first call. Compare load
plus first call.

- 2026-12-13, Qwen3-ASR, a call whose prefix the cache lacks (the first after load, or new
  hotwords) runs the prefix's 9 rows in the prompt's pass, before the encoder's rows (written into
  scratch and copied behind them), instead of in a pass of their own, which cost a whole pass of
  the weights through the GEMM. First call on the M5, A/B/A: 0.6B 1 s 114–123 → 98–99, 5 s
  214–215 → 198; 1.7B 1 s 259–321 → 228–231, 5 s 515–539 → 478–498 ms; on the M2, A/B twice: 0.6B
  1 s 160–177 → 141–142, 5 s 338–343 → 325–326, 10 s 549 → 532; 1.7B 1 s 357–361 → 315, 5 s
  806–808 → 762–764, 10 s 1334–1336 → 1282–1292 ms; warm the same within 2%. Fixtures exact. Kept.
- 2026-12-13, Qwen3-ASR 1.7B, M5: its encoder's weights (~33 ms of load) uploaded on a thread
  beside the LM's (~140 ms, 28 threads and the embedding's): load 192–208 → 191–213 ms, A/B/A. The
  upload is bound by memory, not threads. Rejected.
- 2026-10-12, all models, Windows RTX 4060 (discrete, so weights go through wgpu staging
  buffers): the first call ran the staging copies of all weights, which wgpu defers to the next
  submission (~22 ms for Parakeet V3's ~650 MB; after 20–60 s of GPU idle main's first call on
  `jfk` was 150–166 ms against 75 warm, likely from the GPU's idle clocks; the speed plan's
  219–264 ms baseline didn't reproduce). Parakeet V3 `jfk` (fresh processes, medians of 8):
  - Waiting for the copies at the end of load: first 90 → 76.5 ms, but the wait (22 ms) is in
    load, so load + first stayed the same. Rejected.
  - `queue.submit([])` after every 16 MB of weights staged (8 and 32 MB the same), so the
    copies run while the rest uploads: first 97.7 → 76.5 ms, load unchanged. Kept.
  - Weight buffers written through `Queue::write_buffer_with` instead of mapped at creation:
    wgpu zeroes a staging buffer it creates for a buffer mapped at creation, not one for
    `write_buffer_with` (the padding rows stay zero as unwritten ranges of a buffer): load 352 →
    318 ms. Kept. Unified memory keeps the buffers' own mappings.
  - Parakeet's CPU decoder (25 ms) loaded on a thread while the GPU starts: load 314 → 296 ms
    (M2 ~101 → 87). Kept.
  - Together, A/B/A against main (medians of 6, Whisper and Moonshine of 5): Parakeet V3 `jfk`
    load 333 / 296 / 342, first 102.2 / 77.0 / 102.2, load + first 436 / 373 / 446 ms; `dots`
    first 257 / 237 / 256; GigaAM `ru` first 34.0 / 19.8 / 33.8, `ru-long` 81.1 / 72.2 / 81.6;
    whisper-turbo `jfk` first 296 / 198 / 291 ms; whisper-tiny and moonshine-tiny within noise;
    warm unchanged. After 20 s idle Parakeet `jfk` first 150–166 → 85–87 ms. The reference
    (Vulkan): load 674, first 99 (100–105 after idle); `dots` first 251; GigaAM `ru` load 339,
    first 146 ms. M2 and N100 (unified memory): first call unchanged. Fixtures exact (M2, RTX
    4060).
- 2026-10-11, all models, no warm-up at load (the encoder run on 8 silent frames; for Whisper a
  64-frame window and a decoder step), decoder pipelines compiled in the first call: load +
  first call on jfk 5–89 ms lower on every model (GigaAM e2e-rnnt 162.1 → 142.8, Parakeet V3
  298.4 → 253.3, turbo 1486 → 1430 ms), the first call 4–40 ms higher. Kept: the warm-up cost
  12–115 ms at load and saved the first call only 4–40, since its 8-frame arena is allocated again
  by the first call and the weights are mapped since the 2026-10-09 warm-up entry below.
- 2026-10-11, all models, four fixed load costs and a copy: load whisper-base 67.1 → 43.3,
  large-v3 319.0 → 269.2, GigaAM e2e-rnnt 76.6 → 65.4, Parakeet V3 163.6 → 148.5 ms; first call
  unchanged, fixtures exact. Kept. Per part (temporary timers):
  - GGUF metadata decoded when read, not all at open (Whisper's 1.9 MB header holds ~150k values:
    51,866 tokens, their types and 50,000 merges): open 8.1 → 1.2 ms, the tokenizer 0.9 → 1.8 ms.
  - Whisper's 99 language tokens searched from the end of the vocabulary, where the special
    tokens are: 8.1 → 0.2 ms.
  - Fast pipelines compiled on a second thread while the portable ones compile: 7.8 → 4.6 ms.
  - The ten fast-kernel probes in one submission instead of one each: 4.7 → 2.5 ms.
  - Q8_0 blocks written straight into the mapped buffers instead of through a scale and a data
    `Vec` per 278 KB piece: large-v3 upload 170 → 138 ms. The upload is the floor for large
    models: ~10 GB/s from one thread per block, a `read` from the page cache, after wgpu zeroes
    each buffer it maps at creation (the reference: ~3 GB/s). The adapter and device take ~10 ms,
    as in the reference.
- 2026-10-10, all models, warm-up at load only with the fast kernels (the portable GEMM pads one
  frame to 64 rows, 0.4–1 s spent to save 8–20 ms): N100 load ru 586 → 191, jfk 1389 → 390 ms;
  RTX 4060 GigaAM 272 → 230, Parakeet ~440 → ~345 ms, first call +13 / +35–39 ms. Kept; the
  2026-10-11 entry dropped the warm-up everywhere.
- 2026-10-09, GigaAM, warm-up at load, an encoder run on 8 silent frames: first call ru 92.1 /
  71.9 → 50.8 / 51.1, ru-long 369.9 → 348.1 ms; load 65–68 → 77–81 ms. Kept then, dropped
  2026-10-11. With all weights flushed at load (`queue.submit([])` + wait) the first call fell to
  53 ms and load rose to 96 ms: the cost was wgpu's deferred staging copies. Mapped weight buffers
  removed those, but the first GPU use of pipelines and weights still cost ~41 ms of GPU time even
  on 8 frames.
- 2026-10-09, GigaAM, arena allocated for 30 s at load (warm-up on it) instead of on demand:
  first call ru 51.5 / 50.1, ru-short 120.6 / 108.4 ms, no better, +26 MB on short clips.
  Rejected.
- 2026-10-09, GigaAM, Q8_0 repack by per-block memcpy instead of a byte iterator (encoder upload
  181 → 77 ms), the 16 blocks repacked and uploaded from 16 threads (77 → 28 ms), GGUF read in 8
  parallel chunks (36 → 20 ms): load 233 → 60–90 ms. Kept.

### Memory

- 2026-10-10, all models, `MemoryHints::MemoryUsage`: Vulkan suballocates from 8–64 MiB blocks
  instead of 128–256; Metal ignores it. N100 iGPU buffers 529 → 324 (ru) / 436 (ru-long), 914 →
  777 (jfk) / 810 MiB (dots), speed within 0.35%, load and RSS unchanged; M2 unchanged; fixtures
  exact on both. Kept. (A first one-run check on the N100 left it pending A/B/A.)
- 2026-10-10, Parakeet V2, the memory task as a whole (q once, chunked subsampling, flash
  attention without `ps` and `s`): peak 808 → 762, 857 → 791, 796 → 760 MiB (reference 820 / 834 /
  815), warm jfk 161 → 153, dots 568 → 531 ms; GigaAM unchanged. Kept.
- 2026-10-10, Parakeet V2, subsampling in 8 chunks of ⌈T/8⌉ output rows (always 8, empty ones
  dispatch nothing, so the cached bind groups match): conv0 + conv2 into a chunk buffer, conv3
  into `qk`, conv5 into its rows of `h`, so `h` and `qk` shrink to the blocks' size. Peak 780 →
  765, 830 → 789, 771 → 758 MiB, warm unchanged. Kept.
- 2026-10-09, GigaAM, the GGUF header read alone and every tensor streamed from the file in
  278 KB pieces into weight buffers created mapped (`MAPPABLE_PRIMARY_BUFFERS`, no staging copy);
  Q8_0 scales kept f16 (−12 MB); the arena drops its im2col and v buffers (−12 MB on ru-long). Peak
  920 / 922 / 961 → 307 / 318 / 346 MB (reference 338 / 340 / 349); warm unchanged (shared vs
  private weight buffers 334.6 vs 334.0 ms). Kept. Skipping the unused portable pipelines saved
  0.5 MB: rejected.

### Submissions and drivers

- 2026-10-10, all models, `Pass::layers` submits each encoder layer on its own on the portable
  path (Whisper had one submission per window, which i915 cancelled on the N100). M2 unchanged:
  ru 41.3 / 41.4, jfk 137.8 / 137.9, Whisper jfk 1246 / 1245 ms. Kept.
- 2026-10-10, all models, GPU work that fails or that a driver cancels is an error: i915 cancels a
  request 20 s after it was queued and wgpu reports success, so every submission ends with a
  `mark` dispatch that writes the call's number to its own slot, read back with the output, and
  wgpu's uncaptured and device-lost errors are kept. The portable path submits each Conformer
  block on its own, each waiting for the one before (i915 starts the clock when a request is
  queued). N100: `make test` in parallel 0 → 6 of 6, `wavo run parakeet-v2` on 5 minutes 0 → 808
  words. Per block on every GPU cost the M2 ru 43.6 → 44.1, dots 453 → 456 ms, so the fast path
  stays one submission (then within noise). Kept.

### Build

- 2026-10-10, all models, own FFT (`src/fft.rs`, transcribe.cpp's radix-2 over odd DFT leaves in
  Stockham order, FMA on x86_64 when present) for all three frontends instead of `rustfft`.
  Windows 7945HX: clean `cargo build --release` 40.0 → 29.5 s, library rebuild 11.9 → 2.1 s,
  library LLVM IR 353k → 93k lines. Mel bitwise unchanged for Whisper and Parakeet, GigaAM within
  4e-4, fixtures exact; mel per call Whisper jfk 7.3 → 3.4 ms (M1), Parakeet jfk 2.7 → 3.2 ms.
  Kept.

### Long audio

- 2026-10-10, GigaAM e2e-rnnt and Parakeet V3, `wavo run` split at the quietest 300 ms (≤ 25 /
  60 s segments): 10 minutes 15.6 → 5.2 s and 22.9 → 8.9 s, peak 856 → 349 and 1513 → 865 MiB,
  GigaAM 177 → 905 of ~923 words. Kept. Time is linear in length (~0.52 / ~0.88 s per minute of
  audio) and peak flat apart from the decoded audio (~230 MB per hour). Parakeet `--segment` 30 /
  60 / 120 on 10 minutes: 8.6 / 8.9 / 9.8 s, 830 / 863 / 955 MiB; 120 s skips a sentence, and over
  60 minutes 30 s twice inserts a phrase nobody says. 60 s is the default.
- 2026-10-10, GigaAM e2e-rnnt and Parakeet V3, 1 to 10 minutes in one pass: text identical to the
  reference's. GigaAM (trained on ≤ 25 s) drops words past ~1 minute (177 of 923 at 10 minutes);
  Parakeet stays coherent but skips sentences. Time grows faster than length (attention is
  quadratic: ×10 length is ×21 for GigaAM, ×20 for Parakeet).

### Benchmarks and profiles

Numbers are in the plans' "## Result" sections.

- 2026-12-14, Qwen3-ASR on the M2, `scripts/speed.py` after the 2026-12-13 entries, wavo vs
  transcribe.cpp 0.6.0 (0.6B / 1.7B): the 5 s phrase (a process, load, call, exit) 0.47 vs 0.49
  / 1.02 vs 0.89 s; load 110 vs 95 / 217 vs 132 ms; first call on 5 s 335 vs 345 / 780 vs 709,
  warm 305 vs 325 / 698 vs 692, 30 s warm 1438 vs 1485 / 3099 vs 3069 ms; an hour 21.2 vs 19.3× /
  9.3 vs 9.2×, 1572 vs 2137 / 3659 vs 4699 J. The 1.7B's gap is its load (the upload, bound by
  memory, where transcribe.cpp maps the file) and its first call, 82 ms over its warm one against
  transcribe.cpp's 17.

- 2026-12-13, Qwen3-ASR on the M2 after the 2026-12-13 entries, warm medians wavo vs
  transcribe.cpp 0.6.0 (mel + encode + decode): 0.6B 1 s 139 vs 116, 2 s 180 vs 173, 5 s 286 vs
  316, 10 s 497 vs 530; 1.7B 1 s 322 vs 245, 2 s 404 vs 367, 5 s 754 vs 693, 10 s 1203 vs 1216
  ms. On 5 s the first pass (encoder, prompt, 4 steps) takes 113 / 254 ms and a pass of 4 steps
  33.3 / 82.6 (0.6B / 1.7B). A step still has two RMS norms, the pack and the SwiGLU as
  dispatches of their own (~2% if fused into the gemvs). Short clips lose most: to profile. On
  the M5 (tensor tier, A/B, against `transcribe-bench`): 0.6B `jobs-silence` 63 vs 73, `jfk` 258
  vs 267; 1.7B `jobs-silence` 131 vs 133–135, `jfk` 607 vs 612–615 ms; 1.7B load 153–188 vs
  105–146 ms.

- 2026-12-11, Qwen3-ASR on the M5 (a MacBook Air: A/B/A after it cooled), warm medians wavo vs
  transcribe.cpp 0.6.0: 0.6B `jobs-silence` 67 vs 74, `jfk` 300 vs 287, `dots` 1180 vs 1137 ms;
  1.7B `jobs-silence` 136 vs 135, `jfk` 665 vs 623, `dots` 2652–2960 vs 3144 ms. Load 0.6B
  ~100–125 vs 87–124, 1.7B ~265 vs ~149 ms (the upload, as for Cohere's 2B). Kept: the prefix's
  K/V cached across calls (its 9 rows cost a whole pass of the weights through the tensor GEMM):
  1.7B `jobs-silence` 226–276 → 136, `jfk` 776 → 665 ms. Kept: the prompt's attention in row
  groups whose scratch fits 64 MB, `dots-full` (306 s) in one pass peak 3.7 → 2.7 GB.

- 2026-10-12, Whisper turbo decoder on the RTX 4060, `ru-long` (117 steps), after the decoder
  entries of that day (GPU timestamps, each dispatch in its own pass): per token the gemvs 0.74
  ms (168 MB of Q8_0 at ~228 GB/s of the 272 peak; the head alone ~258), cross `attend` 0.14,
  LayerNorm 0.06, self `attend`, merge, pack, embed and mark 0.07; a step 1.03 ms wall, the next
  one recorded meanwhile. The reference's decoder (Vulkan) on the same clip: ~162 ms (`decode_ms`
  324 less the second window's encoder, ~162) against wavo's ~128 (steps 120.5, cross K/V and
  the two SOT steps ~7.5). Warm: `jfk` 196.6 vs 226, `ru-long` 451.9 vs 503, large-v3 `jfk`
  375 vs 427 ms.

- 2026-10-11, Parakeet V3 and Whisper turbo against Neural Engine engines: FluidAudio (ANE) is
  2.2–2.3× faster than wavo on 11–35 s at a third of the energy; WhisperKit (ANE) is 1.4–1.8×
  slower at ~15% more energy; parakeet-mlx 1.7–1.8× slower on 11–35 s. [Other
  engines](plans/20261010-other-engines.md).
- 2026-10-11, Moonshine tiny and base, baseline: fixtures exact on the first run with F16 caches;
  warm 1.7–3.4× faster than the reference's faster backend on a busy M2, faster on the RTX 4060
  but for base `dots` (228 vs 227 ms). [Moonshine plan](plans/20261011-moonshine.md)
- 2026-10-11, Windows RTX 4060, GPU timestamps around the 16×16 GEMM: the portable GEMMs were 50%
  of the kernels on turbo `jfk` and 75% on Parakeet V3 `dots`; after it attention is 74% on turbo
  (471 of 633 ms). [16×16 GEMM plan](plans/completed/20261011-nvidia-fast.md).
- 2026-10-11, Whisper variants, baseline: on the M2 8–30% faster than the reference; on Windows
  the portable encoder is 1.5–3.4× behind the reference's cooperative matrices from base on.
  [Whisper plan](plans/completed/20261010-whisper.md).
- 2026-10-10, Whisper large-v3-turbo, end of phase 12: faster on all four clips (jfk 1239–1343 vs
  1375–1415 ms); one pass over all 32 samples gives the reference's text. [Whisper
  plan](plans/completed/20261010-whisper.md). Against whisper.cpp: a tie on one or two windows, 18% faster
  on 306 s (not investigated). [Other engines](plans/20261010-other-engines.md).
- 2026-10-10, Windows RTX 4060 and Linux N100, portable kernels against the reference's CPU and
  Vulkan builds. [Windows plan](plans/completed/20261010-windows.md), [Linux plan](plans/20261010-linux.md).
- 2026-10-10, GigaAM e2e-rnnt and Parakeet V3, 2,923 dictation recordings (`make compare`): text
  the same in 99.86% / 98.9%, every difference from a near-tie; Parakeet V3 36% less compute,
  GigaAM on par (slower under 2 s, faster from 5 s). [Real recordings
  plan](plans/completed/20261010-real-recordings.md).
- 2026-10-10, Parakeet V2 and V3, end of phase 6: warm 14–35% faster than the reference, load
  ~40% below. [Parakeet V3 plan](plans/completed/20261010-parakeet-tdt-v3.md).
- 2026-10-10, Parakeet V3, first run on the V2 code path: fixtures exact with no code change;
  warm 175 / 198 / 196 ms (reference ~216 / 251 / 240), peak 804 vs 884 MiB.
- 2026-10-10, GigaAM and Parakeet V2, end of phase 5, and the same binaries on an M1.
  [Parakeet speed plan](plans/completed/20261010-parakeet-fast.md).
- 2026-10-10, Parakeet V2, profile at the start of phase 5 (GPU timestamps per dispatch kind,
  temporary tool): attention 23% of GPU time on jfk and 45% on dots (~300 ms: scalar 16×16 tiles
  through memory, position scores over all 2T − 1 positions); GEMMs 1.5–1.9 TFLOP/s; the stacked
  GEMM computed q twice; `first_depthwise` 5.7 / 18.9 ms; the F32 LSTM step 0.6 ms per token,
  ~47 GB/s, memory-bound. Passes of independent dispatches overlap, so kernels sum to more than
  the span.
- 2026-10-10, Parakeet V2, phase 4 baseline: fixtures exact on the first run, no reference
  roundings needed. [Parakeet V2 plan](plans/completed/20261009-parakeet-tdt-v2.md).
- 2026-10-09, GigaAM variants, e2e-ctc, rnnt and ctc as heads of the shared encoder: CTC logits
  as the last GEMM (rows padded to 64 at load), greedy collapse on the CPU, the charwise RNN-T on
  the same decoder. [GigaAM variants plan](plans/completed/20261009-gigaam-variants.md).
- 2026-10-09, GigaAM, state after the memory and first-call task: warm on par (ru 43.7 vs 43.7,
  ru-long 317.9 vs 310.4 ms), the first call 25–37 ms over warm (arena allocation, bind groups,
  buffer zero-init) against the reference's 10–15.
- 2026-10-09, GigaAM, profile (GPU timestamps per dispatch, each in its own pass, ~5% inflated):
  GEMM 88% of GPU time on ru, 72% on ru-long, attention 24% on ru-long. FFN GEMMs ~1.8 TFLOP/s on
  ru-long but ~0.7 on ru (FFN down has 48 workgroups at M = 113). The same 1536←768 shape takes
  26.8 ms with Q8_0 and 16.8 with F16 weights. Recording and submitting 261 dispatches < 0.5 ms.
  The first call's extra ~40 ms was wgpu running the weight uploads with the first submit.
- 2026-10-09, GigaAM, phase 1 baseline: warm on par, peak 878 / 880 / 925 vs 322 / 324 / 333 MiB.
  Portable kernels only: 85.1 / 203.1 / 808.4 vs 46.4 / 99.6 / 311.2 ms (ru-long attention 370 ms
  with the scores in memory, GEMM 425 ms). [GigaAM plan](plans/completed/20261009-gigaam-e2e-rnnt.md).

### Neural Engine

Speed, load and prepare times are in the [plan's Result](plans/completed/20261011-ane.md#result),
for the Zapformer in [its plan's](plans/completed/20261202-zapformer-ane.md#result).

- 2026-12-14, Qwen3-ASR's encoder on the ANE (the LM on the GPU), M2, after the prefix fold: the
  15 s window's chunks through the convs as a batch of images, Whisper's blocks with a key mask, and
  `gelu` in its tanh form (Core ML's is 5% off on the ANE, and the 0.6B wrote "嗯。" on digital
  silence). Against the GPU, `scripts/speed.py`, 0.6B / 1.7B: the 5 s phrase equal, 0.47 / 1.02 s;
  the first call on 15 s 3–8% less; an hour 21.8 vs 21.2× / 9.4 vs 9.3×, 1444 vs 1572 / 3471 vs
  3659 J, 5–8% less, as the LM, most of the work, stays on the GPU. FLEURS within 15 s equal (8.53
  vs 8.51 / 4.79 vs 4.78), past it worse, as each window's text is written alone: 1.7B German 6.17
  vs 3.66, English 5.68 vs 3.98, its whole sets 5.26 vs 4.84. Rejected (the person's call): nothing
  on the 5 s phrase, 5–8% of the energy where Parakeet and GigaAM save half. The encoder's windows
  on the ANE with one prompt over the whole audio would fix the text, not the energy.
- 2026-12-09, every program, on the M2: equal constants (axes, flags, scalars such as an epsilon) as
  one `const` op instead of one per use. Core ML reads the program's text at each load, and the load
  grows with its lines: Cohere nano's compiled `model.mil` 6,652 → 3,957 lines (3,156 → 457
  constants). Load in fresh processes on a 5 s clip, A/B/A in blocks of 6, medians: GigaAM v3 52.7 →
  45.5 ms, Parakeet V3 69.2 → 59.7, Cohere nano (#139) 120.0 → 99.3; the first call unchanged. The
  same text before and after on each of the 392 pieces of an hour of English, for all three. Kept,
  with `GRAPH` 4.
- 2026-12-09, Cohere Transcribe 2's encoder on the ANE (`src/cohere/ane.rs`, the decoder on the
  GPU), M5 (MacBook Air). FluidAudio's notes (`Documentation/ASR/Cohere.md`) warn of channels near
  7000 next to O(1) ones, so the RMS norm can't square the row in F16 as it is. As `x / s` (`s` the
  row's largest magnitude), its squares' `reduce_mean` and `rsqrt`: nano within 15 s on FLEURS
  5.34 / 5.33 over 14 sets, but Greek 7.98 / 7.68 with 103 of 586 clips differing in words, worse
  on 47 and better on 20 (p 0.001), past the bound; the 2B in int8 +2.52 over 14 sets. The same
  nano program on Core ML's GPU: Greek 7.71 / 7.68, 18 differing; with only its norms in fp32 (on
  Core ML's CPU) as close: the ANE's `reduce_mean` and `rsqrt`. No change from Core ML's `silu`
  instead of the tanh form (100 differing), the output as `x · (rsqrt / s)` instead of `(x / s) ·
  rsqrt` (102), or F16 weights (+0.28). Kept: `layer_norm` over `[x·4/s, −x·4/s]` (mean 0,
  variance `mean(x²)`), first half: Greek 7.71 / 7.68 with 16 differing; over 14 sets 5.35 / 5.33
  in words, 10.64 / 10.63 as written, 116 of 7894 clips differing instead of 830; jfk's warm min
  62.6 against 62.3 ms (the Air throttles, medians 67–85). `l2_norm` (over a `[t][d][1][1]` view,
  this opset's has no `axes`) as close (17 differing) but 133 ms on jfk: not all on the ANE. The 2B
  in int8 with it: 3.63 / 3.61 over 14 sets, 8.22 / 8.19 as written, 251 differing, within the
  bounds (its int8 failure was the norm, not the weights as FluidAudio has it).
- 2026-12-09, Cohere on the ANE against the GPU, M5, `wavo bench` jfk, load / first / warm ms:
  nano GPU 52–88 / 87–105 / 65, ANE 106–116 / 70–72 / 58–61; the 2B GPU 292 / 304 / 188, ANE
  267 / 240 / 171–183. The 2B's program is 1.8 GB, over the ~1 GiB the M2 takes: it stays on the
  GPU (not run as two programs: the person's call).
- 2026-12-09, Cohere nano on the ANE against the GPU, M2, `scripts/speed.py` in one run: the hour
  38.9 / 51.6 s (92× / 69×), 231 / 385 J; the 5 s phrase in a new process 0.23 / 0.17 s. Load 117 /
  56 ms: Core ML's load is 97 ms of it, the GPU decoder's 17 (one `const` op per value, #140, takes
  it to 99). First call on 5 / 15 / 30 s 99 / 171 / 342 against 103 / 216 / 403 ms, warm 79 / 149 /
  322 against 90 / 202 / 389. Kept in `Auto` (the person's call): the hour and its energy against
  ~40 ms more on a 5 s phrase. Not tried: the decoder's load in parallel with Core ML's.
- 2026-12-03, GigaAM v3, v4 and Parakeet V3 on the M5 (MacBook Air), how a call hands its arrays
  to Core ML, after FluidAudio's PR #1168 (a prediction with only some of its outputs bound takes a
  slow path: their joint 540 µs with three of five bound, 284 with all). wavo binds none of its one
  output, so it never takes that path. Per call it makes its F16 input arrays, converts the mel and
  masks into them and reads the output with its strides: 0.03 + 0.03 ms of gigaam-v3 `ru`'s 24.7 ms
  `predict`; a program with no work on the same inputs and output takes 0.10 ms per `predict`.
  Tried: the input arrays and their feature provider made once and refilled, with the output bound
  to an array made once (`outputBackings`, which Core ML used); the same over IOSurface pixel
  buffers (`OneComponent16Half`). The three in turn per call in one process, warm medians, ms, now
  / reused and bound / IOSurface: v3 jfk 33.99 / 33.93 / 33.88, ru 27.42 / 27.44 / 27.40, ru-long
  94.23 / 94.15 / 94.27; v4 27.20 / 27.17 / 27.15, 24.15 / 24.11 / 24.07, 85.30 / 85.12 / 85.08;
  Parakeet 47.69 / 47.98 / 48.16, 36.58 / 36.99 / 36.44, 167.7 / 164.2 / 162.2. As separate
  binaries A/B/A the same where the two main runs agree (Parakeet ru-long 157.1 / 158.4 against
  157.7 / 158.5); medians of separate processes jump by up to 11 ms between runs on the Air.
  Rejected: the call is the ANE's own time.
- 2026-12-02, GigaAM v4 and Multilingual-v2 against the GPU on the M2, on an hour of Russian cut at
  pauses (392 pieces), same text / WER: Core ML's `silu` is off by up to ~0.01 on the ANE (the first
  conv's output 1.2% off Core ML's CPU, 0.22% as `x·(½ + ½·tanh(x/2))` or `x / (1 + exp(−x))`). The
  tanh form took Multilingual-v2 from 65.3% / 0.97% to 92.1% / 0.10% and v4 from 91.6% / 0.27% to
  93.4% / 0.13%; Multilingual-v2 then takes 40 s per hour of speech on the ANE instead of 38; kept.
  The gates' `sigmoid` in that form changed nothing. v4 with F16 weights 98.5% / 0.065% at 14.7 s
  per hour instead of 13.9, kept: F16 where the program fits the M2's ~1 GiB. Multilingual-v2 in F16
  (1.4 GB) runs on Core ML's CPU there, F16 for its attention alone (0.94 GB) gave 91.6%, and its
  int8 program on Core ML's CPU 93.4%: its int8 weights now set the limit, not the ANE's
  arithmetic. Scaling the weights' columns before per-row int8 (as SmoothQuant) lowers their error
  by 5–15% only, not tried end to end. In the Conformer programs the tanh form gives GigaAM v3
  95.2% / 0.18% against 88.5% / 0.41% (96.9% / 0.09% with F16 weights, 0.42 GB), Parakeet V3 on an
  hour of English 98.0% / 0.10% against 96.7% / 0.09%, at 24.7 s per hour instead of 22.4: GigaAM's
  take it, Parakeet's keep Core ML's `silu` (next entry).
- 2026-12-02, the tanh form in GigaAM's Conformer programs (v3, Multilingual Large), on the M5:
  v3 against the GPU on the hour of Russian 95.4% / 0.16% instead of 88.3% / 0.41%; on FLEURS
  Russian within 15 s ANE / GPU 4.09 / 4.11 instead of 4.14 / 4.11, 13 clips differing in words
  instead of 31; 37.8 ms per call on jfk instead of 33.9 / 33.5 (A/B/A), 104.2 on ru-long instead
  of 93.5 / 93.7, 13.7 s per hour instead of 12.4. Kept. Parakeet V3 with it on the hour of English
  97.2% / 0.12% instead of 96.7% / 0.09%, at 20.4 s per hour instead of 19.5: no closer to the GPU,
  rejected. SiLU as `x·sigmoid(x)`, two ops instead of five: the same texts as Core ML's `silu`
  (the compiler fuses it, or its `sigmoid` errs alike), rejected.
- 2026-12-02, FLEURS on the M2, the ANE against the GPU: on clips up to 15 s the same rate (v4 3.49
  / 3.51 Russian, 4.83 / 4.83 English; Multilingual-v2 2.90 / 2.89, 4.43 / 4.42); on the longer
  ones, which the ANE splits at 15 s and the GPU runs whole, v4 4.70 / 3.54 and 6.83 / 5.58,
  Multilingual-v2 4.56 / 3.54 and 6.26 / 5.27 (v3 5.93 / 5.72).
- 2026-12-02, FLEURS on the M5 by `scripts/wer.py run --backend ane` (#125), clips up to 15 s,
  wrong words per 100 on the ANE / GPU: v4 4.17 / 4.19 over Russian and English, 10.98 / 10.97 as
  written; Multilingual-v2 3.64 / 3.64 over 8 languages, 8.38 / 8.40 as written. Within the bounds.
- A program's compiled model is cached under the GGUF's hash and `GRAPH`, not the program's: when
  trying a change to a program, delete `~/Library/Caches/wavo/<stem>.*` before each build, or the
  previous build loads.
- 2026-10-12, the system caches the ANE compile per executable, by content: a copy under a new
  name or a rebuild pays the 10–25 s again, a `touch` or a move doesn't. Kept: `Auto` takes the
  ANE only after a load by the same program build on the same OS (a marker per program next to
  the compiled model), so `load` never stalls; `prepare` in a new program skips the build and
  only loads.
- 2026-10-22, on macOS 27 a renamed copy of `wavo` paid 11.5 s (GigaAM) and 13.2 s (Parakeet) at
  its first load, while a rebuild under the same name loaded GigaAM in 65 ms and Parakeet in
  12.9 s: the system's key isn't the content alone. The per-program marker stays.
- 2026-10-12, Parakeet V3 accuracy against the GPU on the same 15 s pieces of 7 clips (637
  tokens): per-row int8 on the ANE 11 tokens moved, at most 560 ms (ru-long's final "." in a
  trailing pause), one word differs (uk-long); F16 weights on the M1's ANE (one 1.1 GB program
  fits there, not on the M2) 11 moved, at most 160 ms, a capital letter at a piece start; F16 on
  Core ML's GPU exact; int8 on Core ML's GPU 3 moved and a comma lost. The 160 ms token on jfk
  (`▁your`, p = 0.925) comes from the ANE's arithmetic: same with F16 weights. Kept per-row int8
  in one program (650 MB, fits the M2, the spike's 35 vs 45 ms for two F16 halves).
- 2026-10-12, rejected: F16 for attention, for the FF down-projections, or both (one program
  under 1 GiB on the M2): the same 11 moved tokens as all-int8. Per-row scales chosen by least
  squared error (50–100% of the max) instead of the max: 8 moved instead of 11, the same outliers,
  4× slower build. LayerNorm input scaled by 1/16: no change (per-block cosine against Core ML's
  GPU falls from 0.99999 to 0.99985 over the blocks, then 0.9994 after the last `norm_out`).
- 2026-10-12, Parakeet V3 jfk on the M2: the spike's 35 ms encoder becomes 55 ms per call with
  the mel, F16 input conversion and the TDT decoder; GigaAM 41 ms on ru-short.

### Research branch (all weights expanded to F32)

The `research` branch before this repository: GigaAM naive 621 / 1389 / 4311 → 56.5 / 118 / 374.5
ms (1.18–1.29× slower than the reference), Parakeet V2 jfk 200.5, dots 644 ms; load 0.65 / 1.8 s
and peak 5.0 / 7.8 GB, all from expanding the 0.27 / 0.73 GB files to F32. What worked there:

- Cooperative-matrix GEMM (Metal simdgroup 8×8 via `EXPERIMENTAL_COOPERATIVE_MATRIX`, F32): 9–15×
  per GEMM over a scalar tiled GEMM. 128 threads = 4 subgroups × 32, output tile 32×32, K step 16;
  larger tiles and larger K were slower. Peak ~1.6 TFLOP/s.
- `zero_initialize_workgroup_memory: false` (see Quirks).
- `gemm_fast`: output tile M32×N64, K16, vec4 loads, 8 accumulators per subgroup: 1.17–1.96× per
  GEMM, most at small M.
- Prepacking weights at load into 8×8 fragment order: 1.02–1.26× per GEMM, ~8% end to end, +0.21 s
  load.
- Subgroup reductions: LayerNorm 2.5–2.9×, softmax 1.4–14× (microbenchmarks).
- One command buffer per Conformer block (17 submits per inference) instead of one per op.
- CPU RNN-T decoder with NEON/FMA matvec; predictor output cached across blanks.

Tried and rejected there. The first three ran on a busy machine (load average up to 30, identical
controls varying 2–3×), so their verdicts are not reliable and they may be retried:

1. CPU weight packing in local 8×8 order to speed up load: GigaAM −26%, Parakeet unclear. Moot
   once weights stay Q8 on the GPU.
2. Caching 128 small parameter uniform buffers: no visible gain. A full activation arena was not
   tried there (wavo has one).
3. Decoder: batched encoder projection (NEON 4×4) plus a 32-frame joint lookahead (what the
   reference does): inconclusive.
4. Fused online-softmax attention on cooperative matrices, 16 queries × 32 keys per workgroup:
   −28% peak memory, +12.6% time on ru-long. Rejected. A larger query tile was not tried.
5. Whisper: compensated (Neumaier) summation in GEMM/LayerNorm to bit-match the CPU reference.
   Correct but several times slower. Never do this; see AGENTS.md → Correctness.

### Portable `gemm_f16` (2026-12-22)

- Rejected: K-tile F16 inner accumulation (`KTILE=8` / `KS=32` and `KTILE=1` / `KS=4`). Verified on
  `llvmpipe` with forced `PortableGemmMode::F16` + `SHADER_F16`: `gemm` and `gemm_padded_k` failed
  at `Δ = 2.5e-3` (`KTILE=8`) and `Δ = 1.25e-3` (`KTILE=1`) against the `2e-5 · max|want|`
  (`≈3e-4`) tolerance; F16's 11-bit significand rounds every product at `~2^-11` regardless of
  tile depth. `gemm_preserves_exponent` passed only because its non-finite guard falls back to
  `exact_acc_*`. Note: default `llvmpipe` tests use `gemm_cpu.wgsl` without `SHADER_F16`, so F16
  kernel changes require forcing `PortableGemmMode::F16` + `SHADER_F16` to test there.

### MOSS batched decode on RX 5700 XT (2026-12-23)

- Rejected: single-pass `gemv_b16` (`BatchCap::M16`, `18 KiB` LDS + paired `up`/`gate` groups via
  `pair_red` for `gemv_b16_rms_swiglu`). Measured on `dots-full.wav × 8` (`2447.3 s`, 14 lanes on
  RX 5700 XT `8176 MiB`): `62.958–63.015 s` (`38.8–38.9× RT`) vs `49.512 s` (`49.4× RT`) with
  `2× gemv_b8` at the same 14 lanes (`+13.45 s`, `+27.2%` slower). Also kept 8 GiB cards at 8
  lanes: `14` lanes with `2× gemv_b8` (`49.512 s`) tied `8` lanes (`49.663 s`, `49.3× RT`) while
  using `~2.3 GiB` KV instead of `~1.4 GiB`.

### ReDimNet2+ CPU encoder (2026-12-23)

Measured on Ryzen 5 8600G (6 cores / 12 threads, AVX-512F, contended with an external `ffmpeg`
job using ~8.7 cores), `redimnet2-plus-F32.gguf`, `real_model_separates_speakers` (4 s clip,
12 embeddings total, all cosines unchanged to 4 decimals):

- Baseline (`af9aced`): `1834.0 ms` (`21.43 s` total, `load 160 ms`). Breakdown: `stem 40–56`,
  `down 71–95`, `blk 1076–1367`, `tc 204–272`, `pool 45–86 ms`.
- Pass 1 (dropped): removed `mul_add` libm `fmaf` calls in `dwconv2d_3x3`/`stem`/`tc`, chunked
  `dwconv2d_3x3` and `conv2d_same_1_to_c` by frame bands instead of per-pixel `par_each` mutexes,
  folded `bn2`/`proj` affines at load, reordered `down_w` for `im2col`, parallelized `astp_pool`,
  and added an AVX2 `matmul_bias_into` using `cpu::tile::<2, 2>`: `660.4 ms` (`8.94 s` total,
  2.8× faster).
- Kept: replaced `matmul_bias_into` with `cpu::gemm::product_bias` over prepacked
  `cpu::gemm::panels` (reusing `tile_f32_avx512_x2` 6×32 on AVX-512, 6×16 on AVX2/NEON), fused
  `pw1` (`relu + bn1`) and `pw2` (per-worker scratch + `residual + relu`) inside each worker
  chunk, and reused `scratch`/`mid` across blocks: `404.6 ms` (`5.16 s` total, `load 179.5 ms`,
  4.5× faster than baseline; profiled stages: `blk 188–270`, `tc 51–82`, `down 17–34`,
  `pool 11–27`, `stem 4.5–10.4 ms`).
