# wavo

Speech-to-text in pure Rust: a library and an ollama-like CLI that run transcribe.cpp's GGUF models with the encoder on the GPU, or on a Mac's Neural Engine for Parakeet, GigaAM and Cohere Transcribe 2 nano. It must be among the fastest engines, above all on GigaAM v3 e2e-rnnt, the primary model; dictation loads a model per recording, so load time and the first call matter as much as warm speed.

Each fact has one source: the public API is the rustdoc, the CLI `wavo --help`, the models `hub::MODELS`, features and dependencies `Cargo.toml`, checks and CI the `Makefile` and `.github/workflows/main.yml`, speed work [docs/perf.md](docs/perf.md), the plan [docs/roadmap.md](docs/roadmap.md) and `docs/plans/`.

## Boundaries

- Keep the library pure Rust: no C/C++, ONNX, BLAS or Python in it or its build. The one exception is `ring` (under `ureq`'s rustls), only in the CLI and the `hub` feature.
- Keep the build fast, also for crates that depend on wavo: prefer a small own routine to a generic dependency that compiles far more code than wavo uses (`cargo build --timings`), and add a heavy dependency only with the person's approval. Change dependencies only with `cargo add` / `cargo remove` / `cargo upgrade`, never by hand.
- Change the public API (what the rustdoc documents) or the CLI (what `wavo --help` shows and its output formats: JSON and SRT fields, `serve` responses) only with the person's approval. Every public struct and enum is `#[non_exhaustive]`.
- Only `wavo pull`, `wavo run`, `wavo serve`, `Hub::pull`, `Hub::pull_model` and `Hub::inspect` use the network, and `inspect` reads only the Hub API's file list and GGUF headers: `run` downloads a missing model only after a confirmation on a terminal or with `-y`, and `bench` never does; `serve` downloads only its startup models, as `run` does, never for a request; `pull` blocks, and the library starts no download threads.
- The library leaves resampling to the caller (the CLI does it) and has no streaming. Its one VAD, GigaAM's, cuts long audio in `transcribe_long` only when the caller passes it (`Options::vad`, `--vad`); `transcribe`, dictation's call, never uses one.

## Code

- Target Metal on Apple Silicon and Vulkan on Linux and Windows; Windows without a Vulkan adapter falls back to DX12, which runs only the portable kernels, so they must compile with FXC. Every kernel has one simple portable version; a fast tier per hardware class, chosen at load from adapter features, stays only with a measured gain on that class.
- Keep weights on the GPU in their GGUF type (Q8_0/F16/F32) and dequantize inside kernels; expand to F32 at load only tiny tensors such as norms and biases, and accumulate in F32.
- One module per model family, `src/<family>/`; a variant is config + head, not a copy. No generic graph runtime, plugin layers or disabled experiment code.
- Validate GGUF metadata and tensor shapes once at load, with clear errors. Model files come from any link: the GGUF reader checks every count, length and offset against the file's size, so a crafted or truncated file is an error, never a panic, an out-of-bounds read or a huge allocation; no defensive checks in hot paths.
- A new model's encoder records its layers through `Pass::layers` (drivers like i915 cancel GPU work over ~20 s).
- The CLI hand-rolls argument parsing, JSON output, SRT and HTTP (on `std::net` with `httparse`); `hub` reads the Hub API's JSON with `serde_json`: no clap, serde derive, HTTP framework or async runtime.
- Public items document their units and failure cases, with examples as doctests.
- Start every `.rs`, `.wgsl` and `.metal` file with `// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo`.
- Helper scripts: `scripts/`, kebab-case, `sh` or Python with `uv run`.

## External sources

- Keep models only in the shared Hugging Face cache (`make models`), never in the repository.
- `hub::MODELS` pins each model to a commit of its repository, so an upload there changes nothing for wavo: move a pin (commit, `sha256`, `size`) only on purpose, in a change whose model tests pass on the new file.
- Keep third-party checkouts in `3rd/` (gitignored) and never modify them. transcribe.cpp, at the Makefile's `REFERENCE_REV` and built by `make reference`, is where wavo's port came from: use it to read source and benchmark, never as a dependency. It isn't the measure of correct: wavo differs from it wherever the text gets better. Its `scripts/convert-<family>.py` is the spec of the `stt.*` GGUF keys, tensor names and bundled frontend tensors.
- When adapting code from `3rd/` (MIT), name the source file in a comment next to it and add the upstream copyright line to `LICENSE` once.
- Take test audio from `3rd/transcribe.cpp/samples/`, or `3rd/samples/` for clips it lacks (`make samples-he`); never copy audio into the repository.
- The `research` branch is a read-only reference from an earlier, bloated attempt: read it with `git show research:<path>` and port ideas; never merge it.

## Adding a model

A GGUF of a family wavo runs needs no code: it runs as a custom model from its link (`docs/models.md`); add it to `hub::MODELS` to give it a name, fixtures and tests.

1. Add the variant from `3rd/transcribe.cpp/catalog/<variant>.json` to `hub::MODELS`, pinned to its repository's current commit, with the file's `lfs.oid` and `lfs.size` at it from `https://huggingface.co/api/models/<repo>/tree/<commit>` as `sha256` and `size`; add it to `docs/models.md` too; `make test-unit` then names every other list to update. Run `make models MODELS=<name>`.
2. Read the reference's `scripts/convert-<family>.py`, `src/arch/<family>/` and `docs/models/<variant>.md`.
3. Generate fixtures with `make fixtures MODEL=<name> SAMPLES="..."`: 2–4 clips in the model's language (short, ~11 s, long, plus silence where relevant). The model's first commit already produces a transcript.
4. Pass the fixtures of every model in the family exactly, then benchmark against the reference; if wavo is slower, work through `docs/perf.md` or report the gap to the person.
5. Update `docs/roadmap.md`.

## Correctness

- Every model has fixtures in `tests/fixtures/<model>.txt`, one block per clip, first written from transcribe.cpp's CLI by `make fixtures` (`scripts/fixtures.sh` is the format's spec), the VAD's from GigaAM's `segment_audio_file` by `scripts/fixtures-gigaam-vad.py` (transcribe.cpp has no such model), and wavo's own from then on. `make test-all` must reproduce text and tokens exactly, and start times within one encoder frame (80ms; the VAD's segment bounds within its 40 ms), and fail (not skip) when a model, sample or block is missing; `make test` does the same for the smoke models (the Makefile's `MODELS`).
- Treat any fixture change as a bug unless it makes the text better against a real transcript (a public test set, a book's text): arithmetic may change (e.g. F16 operands) while the fixtures stay exact. A PR may add blocks, but changes an existing one only with the person's approval, asked before committing, with the fixture diff and the gain it buys.
- The diarization model's fixtures are wavo's own turns in parakeet.cpp's format, since wavo chunks the audio as the model card does and parakeet.cpp as the GGUF does (approved by the person on 2026-11-15); its turns need only be within 1% of their speech frames (`check_turns`): GPU arithmetic tips probabilities near 0.5 (approved on 2026-11-11).
- The Neural Engine is close to the GPU, not exact: F16 tips a model's near-ties (a name, an ending, how a number is written) either way, the same way on every run, and the GPU gets them wrong as often, so the ANE is held to human transcripts, not to the GPU's text. Its `*_ane` tests (macOS, `make test-all`) hold each clip within `check_ane`'s tolerances in `tests/models.rs`, silence included, while the GPU's fixtures stay exact. When ANE code or a model changes, run `scripts/wer.py run --models <name> --fleurs`, then the same with `--backend ane`: on the clips that fit the 15 s window it holds both to FLEURS's transcripts, in words and as written (case and punctuation kept), and fails when the ANE's rate is past the GPU's by more than 0.1 points on a set or 0.05 over the model's sets (or 3 times the noise of the near-ties, if more), or when over its sets the ANE is worse on more clips than it is better at p < 0.01. How many clips differ, and the rates past 15 s, which the ANE's cuts cost, are printed, not held.
- On aarch64 other than Apple's, and in the Conformers on x86 with VNNI, the CPU rounds a GEMM's inputs and F16 weights to i8, so its near-ties tip either way as the Neural Engine's do: there the `*_cpu` fixtures are exact only with `WAVO_KERNELS=portable`, and a change to that path is held to FLEURS's transcripts, by the bounds above.
- Debug mismatches against the reference's own dumps (`TRANSCRIBE_DUMP_DIR`); don't commit dumps or tensor-level oracle tests, and don't chase bit-exact intermediates.
- Unit-test only logic that can break silently; unit tests run in CI without models or `3rd/`, so synthesize their inputs.

## Performance

- Read `docs/perf.md` before speed work: it says how to measure and where each attempt and number goes. Profile with GPU timestamp queries in a temporary local tool.
- Keep a speed change only when the tests of what it touches pass and the gain is clear; delete rejected speed code.

## Workflow

- `make check` and `make test` (the smoke run) pass before every commit that changes code. Before merging, a change also passes the tests of the paths it touches, and only those, on the machines whose path it changes: `cargo test --release --test models -- <tests>` with a model's tests for its own code, the `*_ane` tests of the programs a change to `src/ane/` alters, and every model on a backend for its shared code (`src/gpu/`, `src/cpu/`, the GGUF reader, frontend or decoder numerics). A change to a kernel (`.wgsl`, `.metal`) or to how a tier is chosen runs those tests on each kernel tier too (`WAVO_KERNELS=<tier>`). A release runs no tests of its own: every change in it has passed its paths. `make test-all` (after `make models-all`, `make samples` and `make samples-he`) and `make test-kernels` (every model on each tier, `scripts/test-kernels.py`) only run everything when a change touches every model.
- Agree a multi-step change's plan first; it keeps a checklist in `docs/plans/yyyymmdd-<name>.md`, and during the work only tick its checkboxes, with no progress prose. The PR that finishes its last item adds a `Done: yyyy-mm-dd, PR #N` line under the title and a short final `## Result` section with the key numbers, and moves it to `docs/plans/completed/`, fixing links to it. Never delete plans.
- Every change reaches `main` through a pull request from a `feat/<name>` branch, one per feature or roadmap phase; never commit or push to `main` directly. The maintainer squash-merges it.
- A commit, and the PR title as the squash commit, is one short lowercase line with no body; docs change in the same commit. A speed PR's body gives the numbers.
- A release is a PR with one `release: vX.Y.Z` commit that bumps the version and writes `changelog.md` from the git history; `changelog.md` changes in no other commit. After the squash-merge CI tags it, publishes to crates.io and creates the GitHub release.
- Speed tables in the readme and `docs/benchmarks.md` have the columns `Engine | On | 5s phrase | Long audio | Energy`, fastest first, with `On` as GPU, ANE or CPU, and no space before a unit (`18s`, `0.74GB`, `225J`, `199×`).
- Keep docs to `readme.md` (users), the rustdoc (the library's user guide), `docs/models.md`, `docs/benchmarks.md` with its data in `results/`, `docs/plans/`, and for agents, marked so on their first line, `docs/perf.md` and `docs/roadmap.md`; no progress journals, hand-kept benchmark tables, hash receipts, run logs or disclaimer paragraphs.
