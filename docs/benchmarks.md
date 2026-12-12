# Benchmarks

How fast each engine gives you the text. Every engine runs the same model on the same audio, one at a time, on one machine.

## Parakeet v3, English

| Engine | On | 5s phrase | Long audio | Energy |
|---|---|---:|---:|---:|
| wavo 0.4.0 | ANE | 0.12s | 200× | 225J |
| FluidAudio 0.17.7 | ANE | 0.13s | 175× | 164J |
| wavo 0.4.0 | GPU | 0.14s | 160× | 377J |
| transcribe.cpp 0.4.1 | GPU | 0.12s | 107× | 565J |
| parakeet.cpp 0.6.1 | GPU | 0.77s | 90× | 472J |
| parakeet-mlx 0.7.0 | GPU | 0.63s | 61× | 393J |
| sherpa-onnx 2.0.1 | CPU | 0.83s | 39× | 1474J |

## GigaAM v3, Russian

| Engine | On | 5s phrase | Long audio | Energy |
|---|---|---:|---:|---:|
| wavo 0.4.0 | GPU | 0.10s | 330× | 156J |
| wavo 0.4.0 | ANE | 0.08s | 287× | 83J |
| transcribe.cpp 0.4.1 | GPU | 0.07s | 262× | 221J |
| sherpa-onnx 2.0.1 | CPU | 0.48s | 59× | 992J |

## Cohere Transcribe 2 nano, English

| Engine | On | 5s phrase | Long audio | Energy |
|---|---|---:|---:|---:|
| wavo | ANE | 0.23s | 92× | 231J |
| wavo | GPU | 0.17s | 69× | 385J |
| transcribe.cpp 0.6.0 | GPU | 0.17s | 68× | 486J |
| mlx-audio 0.6.10 | GPU | 0.45s | 63× | 478J |

transcribe.cpp runs with `--timestamps segment`: by default it also times each word, which wavo doesn't do for Cohere yet. mlx-audio runs the model in 8-bit MLX. wavo on the ANE runs the encoder there in int8 and the decoder on the GPU. Measured on a MacBook Pro with an Apple M2 and 24GB, macOS 27.

## Qwen3-ASR 0.6B, English

| Engine | On | 5s phrase | Long audio | Energy |
|---|---|---:|---:|---:|
| transcribe.cpp 0.6.0 | GPU | 0.49s | 19× | 2137J |
| wavo | GPU | 0.54s | 19× | 1536J |

## Qwen3-ASR 1.7B, English

| Engine | On | 5s phrase | Long audio | Energy |
|---|---|---:|---:|---:|
| transcribe.cpp 0.6.0 | GPU | 0.89s | 9× | 4699J |
| wavo | GPU | 1.20s | 8× | 3701J |

Neither is told the language. Measured on a MacBook Pro with an Apple M2 and 24GB, macOS 27.

## Other machines

wavo on an NVIDIA RTX 4060 under Windows 11: Parakeet v3 runs at 124×, GigaAM v3 at 291×.

## How it's measured

- 5s phrase: the whole cycle of a short recording. A new process starts, loads the model, transcribes a 5s clip and exits. The time is the median of 5 runs, with the model file already in the disk cache.
- Long audio: how many times faster than real time. An hour-long recording is cut at pauses into pieces of 2–15s, the same pieces for every engine, and goes through one process, model load included. The number is the median of 3 rounds.
- Energy: joules for that hour on the CPU, GPU and Neural Engine, read with [macmon](https://github.com/vladkens/macmon) every 200ms, minus the idle power of the 15s before the run, with nothing else running. The number is the median of 3 rounds. Good for comparing engines on one Mac, not as an absolute number. Memory isn't counted: macmon has no reading for it on this chip.

Engines store weights differently: wavo and transcribe.cpp in 8-bit Q8_0, FluidAudio and sherpa-onnx in int8, parakeet-mlx in bf16.

ANE is Apple's Neural Engine. Measured on a MacBook Pro with an Apple M5 and 32GB, macOS 27.

Rerun it with `scripts/speed.py run`. The raw numbers, with clips of 5s, 15s and 30s, are in [results/](../results).

## Speaker diarization

Who speaks when in AMI's 16 test meetings: 9.1h of headset mix, 3–4 people each.

| Engine | On | Model | Error, aligned | Error, manual | Wrong speaker | Speaker count | Speed |
|---|---|---|---:|---:|---:|---:|---:|
| wavo | GPU | Nemotron 3 Diarization | 9.2% | 26.0% | 0.7% | 14/16 | 581× |
| FluidAudio 0.17.7 | ANE | Nemotron 3 Diarization | 9.5% | 26.3% | 0.7% | 14/16 | 499× |
| FluidAudio 0.17.7 | ANE | pyannote community-1 | 38.5% | 24.2% | 3.0% | 15/16 | 255× |
| wavo | CPU | Nemotron 3 Diarization | 9.2% | 26.0% | 0.7% | 14/16 | 38× |
| pyannote.audio 4.0.7 | GPU | pyannote community-1 | 34.7% | 17.1% | 4.0% | 12/16 | 13× |

- Error: the diarization error rate of pyannote.metrics with no collar and overlapping speech counted. It is the share of speech time with a speaker missed, made up or confused, all meetings together.
- AMI has two sets of labels, and they rank the models the other way round. *Aligned* are word times from a forced alignment, the pauses between words left out ([nttcslab-sp/diar-forced-alignment](https://github.com/nttcslab-sp/diar-forced-alignment)); NVIDIA's model card scores against them. *Manual* are the annotators' word times ([pyannote/AMI-diarization-setup](https://github.com/pyannote/AMI-diarization-setup), only_words); pyannote's model card scores against them. Each model gets its own card's number: Nemotron 9.2% against 9.25%, pyannote 17.1% against 17.0%. Against the manual labels Nemotron misses more speech (24.1% against 9.5%); against the aligned ones pyannote marks more speech where there is none (24.9% against 3.7%).
- Wrong speaker: the part of the error where speech went to the wrong person, against the manual labels.
- Speaker count: the meetings where the engine finds as many speakers as the labels have.
- Speed: how many times faster than real time. wavo's time is the whole `wavo run` of each meeting, model load and audio decode included. The others' time is the diarization call alone, with the model loaded once.
- Nemotron 3 Diarization tells at most 8 speakers apart. NVIDIA trained it on AMI's train and dev meetings, not test, and on VoxConverse, so VoxConverse is left out.

Measured on a MacBook Air with an Apple M5 and 32GB, macOS 27. Rerun it with `scripts/diarization.py run`. The raw numbers are in [results/](../results).

## Hotwords

How `--hotwords` changes the text on FLEURS's test sets, in English and Russian. A clip's rare words are the words of its transcript outside the language's 5000 most common ([wordfreq](https://github.com/rspeer/wordfreq)), as Le et al. 2021 build LibriSpeech's biasing lists. Each clip goes through three times: with no list, with its own list (its rare words, then rare words of other clips up to 100 terms), and with 100 distractors (rare words of other clips, none in its transcript).

| Model | Language | Rare words | B-WER | B-WER, own list | WER | WER, own list | WER, distractors | False words |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `parakeet-v3` | English | 1094 | 12.2% | 9.9% | 4.56% | 4.17% | 4.59% (+0.00 to +0.07) | 0.14 |
| `parakeet-v3` | Russian | 2737 | 8.3% | 4.8% | 5.46% | 4.10% | 5.47% (-0.03 to +0.06) | 0.26 |
| `parakeet-ultra` | English | 1094 | 9.2% | 7.7% | 3.64% | 3.41% | 3.64% (+0.00 to +0.00) | 0.00 |
| `parakeet-ultra` | Russian | 2737 | 6.8% | 4.1% | 4.65% | 3.64% | 4.71% (+0.00 to +0.12) | 0.13 |
| `parakeet-v2` | English | 1094 | 8.9% | 5.9% | 3.57% | 3.08% | 3.58% (-0.07 to +0.09) | 0.42 |
| `gigaam-v3` | Russian | 2737 | 6.8% | 4.8% | 4.56% | 3.84% | 4.58% (-0.03 to +0.05) | 0.26 |
| `gigaam-v3-rnnt` | Russian | 2737 | 5.3% | 4.0% | 6.80% | 6.33% | 6.81% (+0.00 to +0.04) | 0.26 |
| `gigaam-v4` | Russian | 2737 | 4.0% | 2.9% | 3.15% | 2.78% | 3.17% (-0.03 to +0.08) | 0.13 |
| `gigaam-v4` | English | 1094 | 11.7% | 8.8% | 4.58% | 4.10% | 4.56% (-0.04 to +0.00) | 0.14 |
| `gigaam-multilingual-v2` | Russian | 2737 | 3.9% | 2.3% | 2.89% | 2.33% | 2.89% (+0.00 to +0.00) | 0.00 |
| `gigaam-multilingual-v2` | English | 1094 | 11.2% | 9.4% | 4.52% | 4.26% | 4.55% (-0.06 to +0.10) | 0.56 |

- B-WER: the word error rate on the clips' rare words; WER: on all words, after Whisper's normalizer.
- Distractors: the WER with a list of 100 words that aren't spoken, and in brackets the 95% interval of its change from no list (a paired bootstrap over clips).
- False words: words of the list written that the transcript lacks, per 1000 words, with distractors.
- The numbers are of the odd sentences. The even ones set the bonus a matched piece earns, the highest tried whose distractors kept the interval's upper end within +0.1: 3.0 for Parakeet, as transcribe.cpp (on `parakeet-v2` it reaches +0.11); 2.0 for `gigaam-v3` and `gigaam-multilingual-v2`, and 1.0 for `gigaam-v4` and `gigaam-v3-rnnt`, whose tokens are shorter.
- With 1000–2000 terms each model writes on 15s of noise, 5s of silence in a talk and 10s of digital silence what it writes without them: nothing, but `gigaam-v4`'s "Okay." on the talk's silence.
- Cost: spelling the list takes about 0.3ms per call for 100 terms and 2.5ms for 1000; decoding a 35s clip takes as long as without it.

Measured on a MacBook Air with an Apple M5 and 32GB, macOS 27. Rerun it with `scripts/wer.py hotwords`. The raw numbers, with the even half, are in [results/](../results).
