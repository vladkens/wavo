# Translation

Wavo can translate text offline with local GGUF models. Translation models are text-to-text models, separate from speech recognition models: they are not used as speech defaults, not returned by `best_for`, not listed by `GET /v1/models`, and not used for speech language routing.

## Pinned models

| Name | Hugging Face repo | File | Size | Architecture | License | Notes |
|---|---|---:|---:|---|---|---|
| `index-translate-2b` (default) | `IndexTeam/Index-Translate-2B-GGUF` | `Index-Translate-2B.Q8_0.gguf` | 2.08 GB | `qwen35` | Apache-2.0 | Subtitle-specialized; uses `instTrans` constraints for context and glossary. |
| `hy-mt3-1.8b` | `tencent/Hy-MT3-1.8B-GGUF` | `Hy-MT3-1.8B-Q8_0.gguf` | 1.91 GB | `hunyuan-dense` | Apache-2.0 | General translation model. |
| `qwen3-4b-translate` | `unsloth/Qwen3-4B-Instruct-2507-GGUF` | `Qwen3-4B-Instruct-2507-Q8_0.gguf` | 4.28 GB | `qwen3` | Apache-2.0 | General translation model. |

## Library API

`wavo::Translator` loads a translation GGUF model and runs offline text translation:

- `Translator::load(path)` loads on `Backend::Auto` (GPU when a hardware GPU is available, otherwise CPU).
- `Translator::load_with(path, backend)` loads on a selected `Backend`. `Backend::NeuralEngine` is not supported by translation models; use a GPU backend or `Backend::Cpu`.
- `Translator::device()` returns the `Device` the model runs on.
- `Translator::translate(text, target)` translates into a target ISO 639-1 code with default options.
- `Translator::translate_with(text, &options)` translates with `TranslateOptions`.

`wavo::TranslateOptions` controls a translation request:

- `TranslateOptions::new(target)` creates options for a target ISO 639-1 code such as `"en"` or `"ru"`.
- `.source(code)` sets an optional source ISO 639-1 code.
- `.context(text)` adds prior dialogue context used only for disambiguation.
- `.glossary(pairs)` sets terminology pairs as `(source, target)` entries.
- `.max_tokens(n)` sets the generation token budget; `0` uses the default (`256`).

Empty or whitespace-only input returns an empty string. An empty target is an error. GPU and CPU backends are supported.

```no_run
# fn main() -> wavo::Result<()> {
let tr = wavo::Translator::load("Index-Translate-2B.Q8_0.gguf")?;
let opts = wavo::TranslateOptions::new("en")
    .source("ru")
    .context("Previous subtitle line for context.")
    .glossary(vec![("Резидентура".into(), "Rezidentura".into())]);
let text = tr.translate_with("Резидентура закрыта.", &opts)?;
println!("{text}");
# Ok(()) }
```

## CLI

Translate text directly (reads stdin when `TEXT` is omitted):

```sh
wavo translate [TEXT...] [--to CODE] [--from CODE] [--model MODEL] [--context TEXT] [--glossary TERMS|@FILE] [--backend B] [--device D]
```

`--to` defaults to `en`. `--model` defaults to `index-translate-2b`. `--glossary` accepts `SRC=DST` or `SRC->DST` pairs, comma/newline-separated values, or `@FILE`.

Transcribe audio and translate the result:

```sh
wavo run [MODEL] AUDIO --translate-to CODE [--translate-model MODEL] [--glossary TERMS|@FILE] [--srt|--json]
```

`--translate-model` defaults to `index-translate-2b`. The glossary uses the same `SRC=DST` / `SRC->DST` / `@FILE` form.

Validate or score the built-in translation smoke fixture:

```sh
wavo eval-translation [PREDICTIONS] [--fixture PATH]
```

Without `PREDICTIONS`, it validates the fixture format. With predictions, it reports pure-Rust corpus chrF against `scripts/translation/eval-v1.tsv` by default.

## Server

`wavo serve` can expose translation for ASR clients:

```sh
wavo serve [MODEL...] --translate-model MODEL
```

`--translate-model` defaults to `index-translate-2b`. The translator is lazy-loaded on the first translate request, obeys `--unload-after`, and is reported in `GET /health` when loaded.

Translation requests use the whisper-asr-webservice-compatible endpoint:

```text
POST /asr?task=translate&to=CODE
```

`to` is the target language code and defaults to `en`. `language` remains the ASR source-language hint and is never used as the translation target. The endpoint supports `output=txt|srt|vtt|json|verbose_json|diarized_json`, `encode=false` for raw 16 kHz mono 16-bit PCM, and `glossary=...`, `vad=...`, `channel=...`.

Model discovery endpoints keep speech and translation models separate: `GET /models` reports `"translation": false` for speech models (including `moss-transcribe`, which does not translate natively), and `GET /v1/models` excludes translation models.

## Subtitle and multilingual limits

Per-utterance and per-cue translation leaves target-language turns untouched and clears `Cue::words` on translated cues so word times are not invented. Speakers, start/end timestamps, acoustic events, and untimed fallback spans are preserved.

Short ambiguous lines abstain cleanly when the script already matches the target. With `--vad`, speech segments are packed with bounded chunk length (at most 25 s) and pause gap (at most 1.5 s) so multi-second pauses are not spliced into overly long chunks.
