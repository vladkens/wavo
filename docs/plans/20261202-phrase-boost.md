# Hotwords (phrase boosting)

Names, product names and jargon a person lists come out as they are written: wavo-app's dictionary,
`wavo run --hotwords` and a form field of `wavo serve`.

## How others do it

- transcribe.cpp #221 (in v0.5.0, after our `REFERENCE_REV`), `src/transcribe-phrase-boost.cpp`:
  Parakeet's TDT and RNN-T greedy decoders. An Aho-Corasick automaton over the token ids of each
  term (SentencePiece with the word-start `▁`, and again with the first letter's case flipped,
  ASCII only). 3.0 logits for each matched token after the term's first, none for the first; a
  broken match gives back what it earned, a completed term keeps it. One constant, no weight per
  term. Against false triggers: the model's own argmax decides blank or a token, and only a token
  is re-ranked among the non-blank ones, so no word is written on silence; the free first piece
  keeps it from rewriting ordinary words. CTC heads and streaming ignore the terms. OpenRamble's
  report on Parakeet v3: term recall 22/37 → 31/37 on synthetic sentences, FLEURS en+ru WER
  +0.047 pp (16 of 1422 clips changed, each toward a term), no words on noise, +0.5% p50. The PR
  text says 8.0; the merged code has 3.0, "the lowest bonus that kept the term-recall gains".
- Handy 0.10 (on transcribe-cpp 0.4, before #221): the custom words go to transcribe.cpp's
  `vocabulary` for models that take it (Whisper, Qwen3-ASR and others, as a prompt), else to a fuzzy
  correction after decoding (Soundex and Levenshtein over 1–3 words). #2506 (0.10.1) drops a
  transcript that is the list read back, which a prompted model answers to noise: 3 or more terms
  in the list's order making up 3/4 of the words.
- parakeet-mlx 0.7.0, `boost.py`: a weighted Mealy machine over characters lifted to tokens, a
  weight per word (`words({"trunks": 4.0})`), a partial match earning weight·depth/length and
  giving it back at the end if unfinished, word boundaries optional. Beam search only, where blank
  gets no bonus but competes; greedy ignores it. No guard beyond the weight the user picks.
- sherpa-onnx 2.0, `context-graph.cc`: an Aho-Corasick graph over tokens, 1.5 per token by default,
  the first included; a score per phrase (`WORD :2.0`) in the hotwords file or per stream; an
  unfinished match gives back at the end. Only `modified_beam_search` (NeMo TDT too), so the boosted
  path has to win the beam; greedy ignores hotwords.
- FluidAudio 0.18: no hook in the TDT decoder but a pass after it. A separate 110M CTC model and
  NeMo's CTC word spotter (arXiv:2406.07096) find each term's best alignment, and a span is
  replaced when the term's CTC score plus 3.0 beats the span's own. Guards: string similarity
  floors (0.50–0.85 by length and stopwords) and, since #1100, no bonus against a span TDT decoded
  at ≥ 0.99 token confidence (FLEURS words replaced by 50 unrelated terms: 35 → 12). Its streaming
  Nemotron RNN-T uses greedy shallow fusion on piece text instead: 4.5 per token, terms of 3+
  letters, word starts only, able to beat blank; a term's weight above 6 falls back to 4.5.

## Decisions

- transcribe.cpp's rules, ported: shallow fusion in wavo's greedy decoders, no beam search and no
  second model. They are measured, never write a word the model didn't decide to write, and leave
  unrelated speech alone; a bonus of 3.0 overrides only a token within e³ ≈ 20× of the top one,
  much as FluidAudio's confident-word gate does. Wavo starts as the reference does and differs
  where its measurements say the text gets better.
- Transducers first, where the decoder already runs on the CPU with every token logit, whatever
  runs the encoder (GPU, Neural Engine or CPU):
  - Parakeet TDT (v2, v3, ultra, the fine-tunes), `src/parakeet/decoder.rs`: `Decoder::joint`
    takes the automaton's state and re-ranks the token logits when their argmax isn't blank; the
    duration stays the model's; `greedy`'s closure steps the state on each emitted token.
  - GigaAM RNN-T (`gigaam-v3`, `gigaam-v3-rnnt`, `gigaam-v4`, `gigaam-multilingual-v2`),
    `src/gigaam/decoder.rs`: the same in `Decoder::joint` and `decode`; the two-frame span stays
    valid, as the state moves only on a token.
  - The cost: a copy of the token logits (about 8k in Parakeet v3) and a few adds per emitted token,
    against a joint matrix-vector product per decision; building the automaton per call.
- Whisper after that, in its own PR: the decoder runs on the GPU, but `whisper::search::decode`
  reads back every logit and picks on the CPU, so the same hook fits after the timestamp rules,
  re-ranking only when the model picks a text token. It needs a GPT-2 BPE encoder (the merges are
  in the GGUF). The reference renders the terms as a `<|startofprev|>` prompt instead; wavo's
  decoder runs at most 2 tokens per pass, so a prompt of up to 223 tokens costs a prefill path:
  compare both on the same sets with transcribe.cpp's `--vocabulary` as the prompt side.
- GigaAM CTC heads (`e2e-ctc`, `ctc`, multilingual): their logits are on the CPU, but greedy CTC
  has no per-token step to bias (a boosted frame and the model's next frame write two tokens).
  NeMo's CTC word spotter over those logits, as FluidAudio does with its second model, is a later
  research item. Moonshine: the argmax runs on the GPU (`Pass::argmax`) and only the id comes
  back, so a boost would read back ~32k logits per step or need a kernel; English-only small
  models without it in the reference.
- Models without the hook (CTC, Whisper for now, Moonshine) ignore the list, with no error: the
  same list goes to whichever model auto language picks, and wavo-app keeps one dictionary
  across models.
- Terms to tokens: wavo only decoded before. `src/sentencepiece.rs` gains the encoder: BPE as the
  reference's `encode_sentencepiece_bpe` (greedy merges, the lower id first), and the best-score
  segmentation for unigram vocabularies (GigaAM v3 e2e, whose scores have fractions, where merges
  spell 48 of 78 fixture words as the model does and Viterbi all 78). The piece map is built on
  first use, so load time stays.
- Each term as written and with its first letter's case flipped in any script (Russian is GigaAM's
  language); lowercased for models without capitals (GigaAM `rnnt`); skipped when the model can't
  write a character of it (Latin for GigaAM v3). Word starts only. Vocabularies whose words don't
  carry the `▁` (the space is its own token: GigaAM `rnnt`, Multilingual v2) start each term
  after that token and keep it free too; a character vocabulary also keeps the first letter free,
  so one letter doesn't pull common words toward a term.
- A plain list, no weight per term and no strength knob: the reference ships one constant chosen
  on held-out data, and FluidAudio caps user weights because they over-boost. The bonus is tuned
  on dev halves only: one for Parakeet, and for GigaAM one per kind of vocabulary, as a broken
  match gives back all it earned and so pulls harder toward a term's ending the more tokens a
  word is (v4's and the character ones took a lower bonus than v3's and Multilingual-v2's).
- Without terms the decoder never reaches the automaton: the fixtures stay exact, no time added.
- The automaton is built once per `transcribe_with` or `transcribe_long` call and shared by its
  pieces; its state starts over at each piece (pieces end at pauses). Root's children carry no
  bonus, so states keep only the edges that earn one and follow failure links otherwise: a list
  of 1000 terms stays small.
- Russian speech with English terms: GigaAM and Parakeet write them in Cyrillic, so a Latin term
  can't help (OpenRamble: 2 of 34). That is a text replacement (wavo-app's rules), not this.

## API (approved by the person on 2026-12-02)

- `Options::hotwords: Vec<String>`: words and phrases as they should be written, empty by
  default. "Vocabulary" already means the tokenizer's pieces in wavo. The rustdoc says which
  models use it, that a term the model can't write is skipped, that it only changes words the
  model writes (never adds one on silence), and the cost. The library takes the list only; files
  are the CLI's.
- `wavo run --hotwords TERMS|@FILE`: comma-separated inline, or a file with a term per line, blank
  lines skipped; repeatable, the lists merged; no short alias (`-V` is the version, `-v` would
  read as verbose). Its line in `wavo help run`; the overview lists the commands only, and each
  command's options are in `wavo help COMMAND`.
- `wavo serve --hotwords TERMS|@FILE`: the list of every request. The form field `hotwords`, up to
  64 KB, takes inline terms only, split at commas or line breaks, and replaces the server's list;
  empty for none. The server never reads a file a request names. OpenAI's `prompt` stays ignored:
  it's free text, context for Whisper, and split into terms it would boost arbitrary word runs.

## Measure

- FLEURS test, `scripts/wer.py hotwords`: per clip its rare words (outside the language's 5000
  most common in `wordfreq`, as written), as Le et al. 2021 build LibriSpeech's lists; its own list
  (them, then others' rare words up to 100) and a distractor-only one (100 others' rare words, none
  in its transcript). WER, B-WER (the clip's rare words), U-WER (the rest), recall of the rare
  words, list words written that the reference lacks per 1000 words, and the paired bootstrap
  interval of the WER change with distractors. Even sentences tune the boost, odd ones report.
  LibriSpeech is left out: its transcripts are upper case without punctuation, so its terms
  can't be written as they should be, and Parakeet saw it in training.
- `noise`, `jobs-silence` and digital silence with 1000 terms: no words.
- Gates: B-WER down with own lists on FLEURS en for Parakeet and ru for GigaAM; with distractor
  lists the upper end of the 95% interval of the WER change ≤ +0.1 pp; no words on noise; decode
  time unchanged without terms, and small against a call with 100.

## Checklist

- [x] The person approves the API and the scope.
- [x] `REFERENCE_REV` at transcribe.cpp v0.5.2, which has #221; the fixtures stay as they are.
- [x] `src/hotwords.rs`: the automaton from `transcribe-phrase-boost.cpp` (source named),
      unit tests as its `tests/phrase_boost_unit.cpp`: the first piece free, a broken match gives
      back, a suffix term kept through its failure link, blank untouched.
- [x] The SentencePiece encoder and the term variants (case flip, lowercase, skip), unit tests on
      a synthetic vocabulary.
- [x] Parakeet TDT and GigaAM RNN-T hooks; unit tests on scripted joints: a blank stays blank, a
      token is re-ranked, the duration stays.
- [x] `Options::hotwords` with a doctest, `--hotwords`, serve's `hotwords`, `wavo help`, readme.
- [x] Fixtures: a `CLIP+hotwords=LIST` block (LIST in `tests/fixtures/hotwords/`), passed by
      `scripts/fixtures.sh` as `--vocabulary-file` and by `tests/models.rs` as the option.
- [x] `scripts/wer.py hotwords`: lists per clip in serve's `hotwords`, B-WER, U-WER and false
      triggers.
- [ ] The boost tuned per family on the dev halves; the gates met on the test halves.
- [x] Speed with 0, 100 and 1000 terms.
- [x] Numbers in `docs/benchmarks.md` with data in `results/`; `docs/roadmap.md`.
- [ ] Whisper: the GPT-2 BPE encoder, the hook in `search::decode`, against the reference's
      prompt on the same sets (its own PR).
- [ ] Research: NeMo's CTC word spotter for GigaAM's CTC heads; dropped unless it passes the gates.

## Result

- Bonus, set on the dev halves: Parakeet 3.0 (4.0 went past the gate on `parakeet-v3`); GigaAM
  2.0 for `gigaam-v3` and `gigaam-multilingual-v2` (2.5 went past it on v3), 1.0 for `gigaam-v4`
  (1.5 went past it) and `gigaam-v3-rnnt` (2.0 did).
- Own lists, FLEURS test halves, B-WER: `parakeet-v3` en 12.2% → 9.9%, ru 8.3% → 4.8%;
  `parakeet-ultra` en 9.2% → 7.7%, ru 6.8% → 4.1%; `parakeet-v2` 8.9% → 5.9%; `gigaam-v3`
  6.8% → 4.8%; `gigaam-v3-rnnt` 5.3% → 4.0%; `gigaam-v4` ru 4.0% → 2.9%, en 11.7% → 8.8%;
  `gigaam-multilingual-v2` ru 3.9% → 2.3%, en 11.2% → 9.4%. WER 0.23–1.36 pp lower.
- Distractors: the interval's upper end within +0.1 pp but on `parakeet-ultra` ru, +0.12
  (Russian endings: "превосходное" → "превосходная"), and on `parakeet-v2`'s dev half, +0.11;
  0–0.56 false words per 1000.
- Noise, a talk's silence and digital silence with 1000–2000 terms: the same text as without.
- Cost on an M5 (a 35 s clip): spelling 0.26 ms for 100 terms (0.9 ms on the first call), 2.2–2.5
  ms for 1000; decoding unchanged (Parakeet 82 ms, GigaAM 21 ms).
