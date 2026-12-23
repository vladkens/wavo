# Models

## Which model for your language

Wrong words per 100 on the FLEURS test set, lower is better, the best in bold. The last column is for models trained for one language or a few. For Chinese, Cantonese, Japanese and Thai it's wrong characters per 100. Multilingual Whisper, Cohere Transcribe and Qwen3-ASR are told the language; the others find it themselves. `whisper-large-v3` gives 4.1 on Russian and 4.2 on English, at half the speed of `whisper-turbo`. `gigaam-multilingual` spells numbers out, which FLEURS writes as digits: on the Russian clips without digits it gives 3.0, against 3.3 for `gigaam-v3`. `whisper-turbo` is measured on all 82 of its languages in FLEURS, which the library has; on some, such as Amharic, Hausa or Sindhi, it makes more errors than there are words.

| Language | `parakeet-ultra` | `whisper-turbo` | `gigaam-multilingual-v2` | `cohere-v2-nano` | `cohere-v2` | `qwen3-asr-0.6b` | `qwen3-asr-1.7b` | One language |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Arabic | – | 15.5 | – | 10.7 | **9.5** | 22.6 | 14.4 | – |
| Armenian | – | 46.5 | **4.5** | – | – | – | – | – |
| Azerbaijani | – | 22.5 | **6.6** | – | – | – | – | – |
| Belarusian | – | 51.6 | **4.5** | – | – | – | – | – |
| Bulgarian | **11.1** | 13.6 | – | – | – | – | – | – |
| Cantonese | – | 19.9 | – | – | – | 7.5 | **5.9** | – |
| Chinese | – | 8.4 | – | 8.8 | **6.8** | 7.7 | 7.1 | `breeze-asr-25` 8.1 |
| Croatian | **11.3** | 12.4 | – | – | – | – | – | – |
| Czech | **11.1** | 11.7 | – | – | – | 44.8 | 22.7 | – |
| Danish | 15.9 | **13.8** | – | – | – | 36.1 | 21.1 | – |
| Dutch | 6.7 | 5.9 | 4.6 | 5.1 | **3.5** | 13.9 | 7.3 | – |
| English | 4.1 | 4.4 | 4.5 | 4.1 | 3.3 | 4.3 | **3.2** | `parakeet-v2` 4.1<br>`whisper-medium.en` 4.7<br>`gigaam-v4` 4.9 |
| Estonian | **14.5** | 18.6 | – | – | – | – | – | – |
| Filipino | – | – | – | – | – | 35.4 | **24.4** | – |
| Finnish | 11.2 | **8.6** | – | – | – | 46.1 | 25.6 | – |
| French | 4.6 | 5.5 | 4.3 | 4.7 | **3.1** | 7.8 | 4.3 | – |
| Georgian | – | >100 | **6.5** | – | – | – | – | – |
| German | 4.5 | 5.7 | 3.9 | 4.0 | **2.7** | 6.7 | 4.1 | – |
| Greek | 32.2 | 13.2 | – | 7.7 | **4.4** | 49.0 | 28.7 | – |
| Hebrew | – | 29.5 | – | – | – | – | – | `whisper-turbo-he` **18.4**<br>`parakeet-he` 23.1 |
| Hindi | – | 32.9 | – | – | – | 18.6 | **13.1** | – |
| Hungarian | **13.2** | 14.8 | – | – | – | 55.6 | 32.9 | – |
| Indonesian | – | 7.5 | – | – | – | 8.6 | **5.3** | – |
| Italian | 2.3 | 2.7 | 2.1 | 1.9 | **1.4** | 5.2 | 2.6 | – |
| Japanese | – | 4.9 | – | 4.2 | **2.3** | 8.5 | 5.4 | – |
| Kazakh | – | 20.3 | **4.7** | – | – | – | – | `gigaam-multilingual` 9.3 |
| Korean | – | 14.4 | – | 10.7 | **8.9** | 13.7 | 11.0 | – |
| Kyrgyz | – | – | **5.8** | – | – | – | – | `gigaam-multilingual` 10.3 |
| Latvian | **17.9** | 19.2 | – | – | – | – | – | – |
| Lithuanian | **17.1** | 25.0 | – | – | – | – | – | – |
| Macedonian | – | **17.9** | – | – | – | 35.1 | 18.2 | – |
| Malay | – | **8.8** | – | – | – | 17.1 | 10.3 | – |
| Maltese | **17.0** | 72.8 | – | – | – | – | – | – |
| Persian | – | 31.0 | – | – | – | 50.4 | **28.2** | – |
| Polish | 6.2 | 5.8 | 4.6 | 5.8 | **2.8** | 24.9 | 12.2 | – |
| Portuguese | 4.1 | 4.2 | 4.5 | 3.7 | **2.9** | 6.5 | 4.1 | – |
| Romanian | 10.1 | 10.8 | **4.2** | – | – | 40.6 | 20.2 | – |
| Russian | 4.7 | 4.5 | **3.0** | – | – | 9.2 | 5.1 | `gigaam-v4` 3.5<br>`gigaam-v3` 4.5<br>`gigaam-v3-e2e-ctc` 4.7 |
| Slovak | **7.8** | 10.3 | – | – | – | – | – | – |
| Slovenian | **18.9** | 20.9 | – | – | – | – | – | – |
| Spanish | 3.0 | 3.2 | 3.0 | 2.9 | **2.2** | 4.7 | 3.0 | – |
| Swedish | 12.8 | **8.8** | – | – | – | 35.8 | 19.5 | – |
| Tajik | – | >100 | **8.3** | – | – | – | – | – |
| Thai | – | 13.7 | – | – | – | 8.8 | **6.9** | – |
| Turkish | – | **9.0** | – | – | – | 16.4 | 9.4 | – |
| Ukrainian | **5.6** | 7.3 | – | – | – | – | – | `parakeet-uk` 5.7 |
| Uzbek | – | >100 | **6.6** | – | – | – | – | `gigaam-multilingual` 11.9 |
| Vietnamese | – | 9.4 | – | 6.4 | **3.7** | 9.2 | 6.1 | – |

## All models

| Name | Size | Languages | Output | Speed |
|---|---|---|---|---:|
| `parakeet-v3` | 0.74GB | 25 European languages | cased, punctuated | 7× |
| `parakeet-v2` | 0.73GB | English | cased, punctuated | 7.6× |
| `parakeet-ultra` (default) | 0.74GB | 25 European languages | cased, punctuated | 7× |
| `parakeet-he` | 0.74GB | Hebrew | cased, punctuated | 8× |
| `parakeet-uk` | 0.74GB | Ukrainian and English | cased, punctuated | 6.6× |
| `gigaam-v3` | 0.27GB | Russian | cased, punctuated | 13.1× |
| `gigaam-v3-e2e-ctc` | 0.27GB | Russian | cased, punctuated | 16.3× |
| `gigaam-v3-rnnt` | 0.27GB | Russian | lowercase, no punctuation | 13.5× |
| `gigaam-v3-ctc` | 0.27GB | Russian | lowercase, no punctuation | 16.2× |
| `gigaam-v4` | 0.26GB | Russian and English | cased, punctuated | 13.9× |
| `gigaam-multilingual` | 0.71GB | Russian, English, Kazakh, Kyrgyz and Uzbek | lowercase, no punctuation | 8.1× |
| `gigaam-multilingual-v2` | 0.83GB | 21 languages | cased, punctuated | 7.7× |
| `whisper-turbo` | 0.89GB | 100 languages | cased, punctuated | 1× |
| `whisper-turbo-he` | 0.89GB | Hebrew | cased, punctuated | 1× |
| `whisper-tiny` | 0.05GB | 99 languages | cased, punctuated | 9.6× |
| `whisper-base` | 0.08GB | 99 languages | cased, punctuated | 6.1× |
| `whisper-small` | 0.27GB | 99 languages | cased, punctuated | 2.4× |
| `whisper-medium` | 0.83GB | 99 languages | cased, punctuated | 0.9× |
| `whisper-large-v3` | 1.67GB | 100 languages | cased, punctuated | 0.5× |
| `whisper-tiny.en` | 0.05GB | English | cased, punctuated | 11.3× |
| `whisper-base.en` | 0.08GB | English | cased, punctuated | 7.2× |
| `whisper-small.en` | 0.27GB | English | cased, punctuated | 2.8× |
| `whisper-medium.en` | 0.83GB | English | cased, punctuated | 1.1× |
| `whisper-large` | 1.67GB | 99 languages | cased, punctuated | 0.6× |
| `whisper-large-v2` | 1.67GB | 99 languages | cased, punctuated | 0.6× |
| `breeze-asr-25` | 1.67GB | Taiwanese Mandarin and English | cased, punctuated | 0.5× |
| `moonshine-tiny` | 0.04GB | English | cased, punctuated | 15.2× |
| `moonshine-base` | 0.08GB | English | cased, punctuated | 10.2× |
| `cohere-v2-nano` | 0.53GB | 14 languages | cased, punctuated | 6.2× |
| `cohere-v2` | 2.35GB | 14 languages | cased, punctuated | 2.1× |
| `qwen3-asr-0.6b` | 0.85GB | 30 languages | cased, punctuated | 1.4× |
| `qwen3-asr-1.7b` | 2.19GB | 30 languages | cased, punctuated | 0.9× |
| `moss-transcribe` | 0.99GB | 32 languages | cased, punctuated, speakers | – |
| `index-translate-2b` | 2.08GB | multilingual | translated text | – |
| `hy-mt3-1.8b` | 1.91GB | multilingual | translated text | – |
| `qwen3-4b-translate` | 4.28GB | multilingual | translated text | – |
| `gigaam-vad` | 2.9MB | any language | speech segments | – |
| `nemotron-diarization` | 0.11GB | any language | speaker turns | – |
| `redimnet2-plus` | 54.3MB | any language | speaker embeddings | – |

Speed is how many times faster than `whisper-turbo`, on the same clips of the same machine, or through a model of about the same speed run next to it on another machine. Trust the order, not the digits.

`gigaam-multilingual-v2` tells its languages apart itself and takes no language option. Moonshine and Qwen3-ASR give no timestamps, and Cohere Transcribe times only its pieces of up to 35 s, not words; with `--clean` it leaves out fillers, repetitions and false starts. Qwen3-ASR names the language it hears when it isn't given one. `moss-transcribe` runs on GPU, CPU and Apple's Neural Engine (encoder and adaptor), times speaker-attributed segments natively (without `nemotron-diarization`) along with non-speech acoustic events, accepts optional language and hotword hints, and splits long audio into overlapping 120 s windows by default (encoded in 30 s chunks on ANE too). `nemotron-diarization` writes no text: it tells up to 8 speakers apart for `--diarize`. Nor does `gigaam-vad`, GigaAM's voice activity detector: it finds the speech that `--vad` cuts long audio into. Nor does `redimnet2-plus`, a ReDimNet2+ speaker-embedding model (`Soothsayer-CK/redimnet2-plus`, Apache-2.0) run on the CPU by `--cluster-speakers` to merge returning speaker IDs across scenes on long recordings. Full names, such as `parakeet-tdt-0.6b-v3`, and a path to a `.gguf` work too.

## Translation

Three text-to-text models translate text, transcripts and subtitles offline, as a model kind beside the speech models:

```sh
wavo translate "Bonjour" --to en            # text or stdin
wavo run talk.mp3 --translate-to en --srt   # a recording's transcript, as subtitles
wavo serve parakeet-ultra --translate-model index-translate-2b  # Bazarr's task=translate
```

`wavo translate` takes `--from` and `--to`, plus `--context` for prior dialogue; `wavo run` takes `--translate-to CODE` with `--translate-model`. Both take `--glossary` for fixed terms. Translation runs on a GPU or the CPU, never the Neural Engine, and the prompt and reply share 2048 tokens, 256 of them generated by default. `POST /translate` takes plain text, SRT or WebVTT, and `POST /asr?task=translate` translates the audio's transcript while keeping its cue times, into English unless `to=` names another language.

## Custom models

A GGUF on Hugging Face of a family wavo runs, such as a fine-tune, works like the models above. `wavo pull` takes a link to it: a repository (`https://huggingface.co/OWNER/REPO`, with `/tree/REV` or not), a file in it (`/blob/REV/FILE.gguf` or `/resolve/REV/FILE.gguf`), the same on `hf.co`, or just `OWNER/REPO` and `OWNER/REPO/FILE.gguf`.

```sh
wavo pull https://huggingface.co/alesha-pro/GigaAM-Dev-GGUF/blob/main/GigaAM-Dev-Q8_0.gguf
wavo run alesha-pro/GigaAM-Dev-GGUF clip.wav
```

Before downloading, wavo asks the Hub for the files at the link's commit, with their sizes and SHA-256, and reads only the header of each GGUF: it says which family and model the file is like, its languages, and whether it writes punctuation, times words, takes hotwords and runs on the Neural Engine, or why wavo can't run it, and then downloads nothing. A repository with several models needs the FILE. The download is checked against the pinned SHA-256 and lands in the Hugging Face cache, like the models above.

The cache is the list of custom models: `wavo list` shows them under their own heading, and a custom model is named `OWNER/REPO/FILE` in `run`, `serve` and `rm`, or `OWNER/REPO` while the cache holds no other model of that repository; a link works as a name too, but one of a branch other than `main`, a tag or a short commit asks the Hub which commit it is, so `run` and `serve` take it only on a terminal or with `-y`. Other GGUFs in the cache, such as language models, stay out of the list. `wavo run` with a model that isn't downloaded asks first, and `-y` downloads it without asking. `HF_TOKEN` opens private and gated repositories.

## Credits

wavo's kernels and algorithms are built from the ideas and code of these projects:

- [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) (MIT): the reference wavo matches, its GGUF format, converters, models and test clips. wavo's FFT, mel frontends, TDT and Whisper decoding, repetition guard and SentencePiece decoding follow its code.
- [ggml](https://github.com/ggml-org/ggml) (MIT): kernels adapted from it. Flash attention after Vulkan's `flash_attn_cm1.comp`, the Q8_0 matrix multiplication after ggml-metal's `kernel_mul_mm`, and GELU's erf.
- [parakeet.cpp](https://github.com/mudler/parakeet.cpp) (MIT): the diarization model's GGUF and the reference wavo's diarization matches; its streaming speaker cache follows parakeet.cpp's code.
- [moss-transcribe.cpp](https://github.com/localai-org/moss-transcribe.cpp) (MIT) and [MOSS-Transcribe-Diarize](https://github.com/OpenMOSS/MOSS-Transcribe-Diarize) (Apache-2.0): MOSS's GGUF layout, time-marker prompt format and transcript parser grammar.
- [GigaAM](https://huggingface.co/ai-sage/GigaAM-v4) (MIT): wavo's Zapformer encoder follows its `modeling_gigaam.py`, and the cuts of `--vad` follow `segment_audio_file` in [salute-developers/GigaAM](https://github.com/salute-developers/GigaAM)'s `gigaam/vad_utils.py`.
- [whisper.cpp](https://github.com/ggml-org/whisper.cpp) (MIT), [Hugging Face transformers](https://github.com/huggingface/transformers) and [NVIDIA NeMo](https://github.com/NVIDIA/NeMo) (Apache-2.0): algorithms that reached wavo through transcribe.cpp's ports.

**Models.** wavo ships no weights: `wavo pull` downloads the GGUF conversions that [handy-computer](https://huggingface.co/handy-computer) publishes on Hugging Face, and [vladkens](https://huggingface.co/vladkens) for the Hebrew models, the Ukrainian Parakeet, and GigaAM Multilingual, v4 and Multilingual-v2, under the original licenses:

- Parakeet TDT ([v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2), [v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3)) © NVIDIA, CC-BY-4.0
- [Parakeet Ultra](https://huggingface.co/moondream/parakeet-ultra) © Moondream, CC-BY-4.0
- [GigaAM v3](https://huggingface.co/ai-sage/GigaAM-v3) © Sber, MIT
- [GigaAM Multilingual](https://huggingface.co/ai-sage/GigaAM-Multilingual) © Sber, MIT
- [GigaAM v4](https://huggingface.co/ai-sage/GigaAM-v4) and [GigaAM Multilingual v2](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2) © Sber, MIT
- Whisper © OpenAI, MIT for [large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) and Apache-2.0 for the other sizes (such as [large-v3](https://huggingface.co/openai/whisper-large-v3)), as their model cards state
- Moonshine ([tiny](https://huggingface.co/UsefulSensors/moonshine-tiny), [base](https://huggingface.co/UsefulSensors/moonshine-base)) © Useful Sensors, MIT
- [Breeze-ASR-25](https://huggingface.co/MediaTek-Research/Breeze-ASR-25) © MediaTek Research, Apache-2.0
- Cohere Transcribe 2 ([nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano), [2B](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)) © Cohere, Apache-2.0
- Qwen3-ASR ([0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B), [1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)) © Alibaba Cloud, Apache-2.0
- [ivrit-ai/whisper-large-v3-turbo](https://huggingface.co/ivrit-ai/whisper-large-v3-turbo) © ivrit.ai, Apache-2.0
- [parakeet-tdt-0.6b-v3-he](https://huggingface.co/thewh1teagle/parakeet-tdt-0.6b-v3-he) © Yakov Kolani, CC-BY-4.0
- [parakeet-tdt-0.6b-v3-uk](https://huggingface.co/ihnatov-yuri/parakeet-tdt-0.6b-v3-uk) © Yurii Ihnatov, CC-BY-4.0
- [Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) © NVIDIA, OpenMDW 1.1
- [MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize) © OpenMOSS Team, Apache-2.0
