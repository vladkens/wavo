# Custom models

Done: 2026-12-18, PR #150

Any GGUF of a family wavo runs, from a Hugging Face link, for wavo 0.10.0, approved by the
person. The motivating case is [alesha-pro/GigaAM-Dev-GGUF](https://huggingface.co/alesha-pro/GigaAM-Dev-GGUF):
GigaAM v4 e2e-rnnt fine-tuned on IT terms, two Q8_0 files of 255 MB with the same 69 keys and 348
tensors as `gigaam-v4`. A person gives a link; wavo says whether it runs the file before
downloading it, downloads it into the Hugging Face cache as its own models, and lists, runs,
serves and removes it.

## Goal

- `wavo pull <link>` names what it found (family and variant, languages, punctuation, word times,
  hotwords, the Neural Engine) from the repository's file list and the file's header alone, then
  downloads it; an unsupported file gets the reason `Model::load` would give, and no download.
- The cache is the record: a pulled custom model is found again after a restart and removed by
  name, without a registry; GGUFs wavo can't run, such as LLMs, never show up.
- wavo-app treats a custom model like a built-in one: the same `&'static ModelInfo`, `Hub::find`,
  `Hub::pull`, `Hub::remove` and `Hub::downloaded`.
- The GGUF reader takes untrusted files: a crafted or truncated header is an error, never a
  panic, an out-of-bounds read or a huge allocation.

## Design

- Links: `https://huggingface.co/<owner>/<repo>` with or without `/tree/<rev>`,
  `/blob/<rev>/<file>.gguf`, `/resolve/<rev>/<file>.gguf`, `hf.co/...`, `<owner>/<repo>` and
  `<owner>/<repo>/<file>.gguf`. A custom model's name is `<owner>/<repo>/<file>`, the file's path on
  the Hub; `<owner>/<repo>` stands for it while the cache has no other model of that repository.
- Inspect: one `api/models/<repo>/revision/<rev>?blobs=true` pins the revision to a commit and
  lists the files with their LFS SHA-256 and size; each GGUF's header comes in Range requests of
  as many bytes as its metadata and tensor infos take (256 KiB first), its architecture checked
  as soon as it arrives.
- Checks: `Model::load`'s own, on the header alone: the family's CPU load with tensors that read
  as zeros (`Gguf` without data), so every metadata key and tensor shape is the one a load checks.
- `ModelInfo` of a custom model: made at run time from the header and the pin, leaked once per
  distinct model and process, so it is the same `&'static ModelInfo` as the built-in ones.
- Pull: the same `Pin`, `install`, retries and `Progress` as the built-in models; the download's
  SHA-256 is checked against the pin, for every model.

## Tasks

- [x] 1. GGUF reader for untrusted files: counts, lengths and offsets against the file's size,
  tensor data inside the file, byte sizes from shape and type, a 64 MiB header limit, unsupported
  tensor types an error only when read; header-only `Gguf`; tests with truncated and corrupted
  headers; AGENTS.md's trusted-files line.
- [x] 2. `Model::load`'s checks on a header alone (`check`), with the facts `hub` tells:
  languages, punctuation, word times, hotwords, Neural Engine.
- [x] 3. Links, the Hub's API (its JSON read by `serde_json`, the person's choice), Range
  header reads and `Hub::inspect`.
- [x] 4. Custom `ModelInfo`, `Hub::lookup`, `find`, `resolve`, `downloaded`, `remove`, `pull` and
  `pull_model`; the SHA-256 check; tests on a local server imitating the Hub (resolve, inspect,
  pull and resume, list and remove) and an ignored network test on alesha-pro/GigaAM-Dev-GGUF.
- [x] 5. CLI: `pull`, `run`, `list`, `rm` and `serve` with links and custom names; `--help`.
- [x] 6. Docs: the crate and `hub` docs, `docs/models.md`, the readme's CLI section, AGENTS.md's
  network line and "Adding a model".
- [x] 7. End to end on `GigaAM-Dev-Q8_0.gguf` in a temporary `HF_HOME`: `wavo pull <link>`, `wavo
  run <name>` on the samples against `gigaam-v4`.

## Result

- GigaAM-Dev on an Apple M5: `wavo pull` of the repository lists both files from their headers in
  2.1 s, downloading nothing, and asks for one; the file's pull is 255 MB checked against its
  SHA-256 and prepared for the Neural Engine. On the GPU it writes `gigaam-v4`'s text on `ru`,
  `ru-short`, `ru-long`, `fleurs-ru` and `fleurs-en`, a comma elsewhere on `jfk`, and other
  spellings of a dozen names on `product-names` ("Qwirk Qwidd Qwil" for "Quirk Quid Quill"). It
  runs on the Neural Engine, with `--json` word times and `--hotwords`, by link, name or another
  letter case, as `serve`'s startup model; `rm` frees it with its compiled model.
- `check` on the header of every cached model: up to 47 ms and 185 MB; the facts match `MODELS`,
  and LLM, forced-aligner, diarization and VAD files are refused.
- Untrusted files: every metadata key of eight families' files set to edge values, a process per
  key. The panics and huge allocations it found are load errors now: a thread per layer of a
  crafted layer count, zero heads, Cohere's piece length and context, Qwen3-ASR's chunk and
  width, GigaAM's FiLM layer index.
- `serde_json` (with `serde_core`, `itoa`, `memchr` and `zmij`) builds in 2.98 s serially; the
  person chose it over `tinyjson`'s 0.57 s as the crate everyone uses.
- Not run: Linux, Windows (where the cache may hold copies, not links), and a gated or private
  repository with `HF_TOKEN`.
