// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Qwen3-ASR: Whisper's log-mel frontend over the audio's own length on the CPU, an audio encoder
//! (convs over chunks of 100 mel frames, Whisper's blocks with full attention, a projection to the
//! LM's width) and the Qwen3 LM, both on the GPU or the CPU; greedy as transcribe.cpp runs it
//! (`src/arch/qwen3_asr/model.cpp`): the chat prompt with the encoder's rows in place of its
//! `<|audio_pad|>` tokens, then with a language `language {Name}<asr_text>`, which without one
//! the model writes itself, naming the language it hears. Decoding stops at `<|im_end|>`, at the
//! budget of max(256, 12 tokens per second of audio), or when the text repeats a block
//! (`transcribe-repetition-guard.h`). The audio goes in one pass, up to the context of 65 536
//! tokens (83 minutes); the text has no timestamps.

pub(crate) mod cpu;
mod encoder;
pub(crate) mod lm;

use std::cell::Cell;

use encoder::Encoder;
use lm::Lm;

use crate::ane::{Backend, Target};
use crate::error::{Error, Result, bail};
use crate::gguf::Gguf;
use crate::gpu::{ArenaSlot, Buffer, Gpu, Groups};
use crate::transformer::{self, rope_table};
use crate::whisper::frontend::{Frontend, HOP, N_FFT};
use crate::whisper::tokenizer::{self, Merges, Tokenizer};
use crate::{Token, Transcript};

const ARCH: &str = "qwen3_asr";
/// Decoder steps in the first GPU pass, each on the token the one before chose.
const AHEAD: usize = 4;
/// The longest encoder chunk a file may set, in mel frames (30 s); Qwen3-ASR's are 100.
const MAX_CHUNK: usize = 3000;
/// The budget's floor, which the prompt must leave room for (`k_gen_reserve`).
const RESERVE: usize = 256;
/// The budget's tokens per second of audio (`k_transcript_tokens_per_sec`).
const PER_SECOND: usize = 12;
/// Milliseconds of audio per encoder row: 8 mel frames.
const ROW_MS: usize = 8 * HOP / 16;

/// The languages and the names the prompt gives them (`k_qwen3_asr_language_names`).
const NAMES: [(&str, &str); 30] = [
  ("zh", "Chinese"),
  ("en", "English"),
  ("yue", "Cantonese"),
  ("ar", "Arabic"),
  ("de", "German"),
  ("fr", "French"),
  ("es", "Spanish"),
  ("pt", "Portuguese"),
  ("id", "Indonesian"),
  ("it", "Italian"),
  ("ko", "Korean"),
  ("ru", "Russian"),
  ("th", "Thai"),
  ("vi", "Vietnamese"),
  ("ja", "Japanese"),
  ("tr", "Turkish"),
  ("hi", "Hindi"),
  ("ms", "Malay"),
  ("nl", "Dutch"),
  ("sv", "Swedish"),
  ("da", "Danish"),
  ("fi", "Finnish"),
  ("pl", "Polish"),
  ("cs", "Czech"),
  ("fil", "Filipino"),
  ("fa", "Persian"),
  ("el", "Greek"),
  ("ro", "Romanian"),
  ("hu", "Hungarian"),
  ("mk", "Macedonian"),
];

pub struct Qwen3 {
  frontend: Frontend,
  tok: Tokenizer,
  merges: Merges,
  /// The prompt up to `<|audio_start|>`, and from `<|audio_end|>` on without a language.
  prefix: Vec<u32>,
  suffix: Vec<u32>,
  asr_text: u32,
  eos: u32,
  /// The longest sequence, the prompt included.
  context: usize,
  enc: encoder::Config,
  /// The sinusoidal positions of a chunk's rows, `[rows][d]`.
  positions: Vec<f32>,
  theta: f32,
  hd: usize,
  backend: Backend<OnGpu, OnCpu>,
}

struct OnGpu {
  encoder: Encoder,
  lm: Lm,
  arena: ArenaSlot<Arena>,
}

struct OnCpu {
  encoder: cpu::Encoder,
  lm: cpu::Lm,
}

/// Activations, the cache and the bind groups recorded over them, for the longest call so far.
struct Arena {
  enc: encoder::Buffers,
  lm: lm::Buffers,
  /// The prompt's tokens, then the first pass's steps', as the bits of floats.
  ids: Buffer,
  len: usize,
  read: Buffer,
  /// The prefix whose K and V the cache holds: the same in every call but for hotwords.
  prefix: Vec<u32>,
  first: Groups,
  steps: Groups,
}

/// One call's prompt: `prefix`, `audio` rows of the encoder, `suffix`.
struct Prompt {
  prefix: Vec<u32>,
  audio: usize,
  suffix: Vec<u32>,
}

impl Prompt {
  fn len(&self) -> usize {
    self.prefix.len() + self.audio + self.suffix.len()
  }
}

impl Qwen3 {
  pub fn load(g: &Gguf, target: Target) -> Result<Self> {
    let key = |name: &str| format!("stt.{ARCH}.{name}");
    let u = |name: &str| g.get::<u32>(&key(name)).map(|v| v as usize);
    for (name, want) in [
      ("stt.frontend.type", "mel"),
      ("stt.frontend.window", "hann_periodic"),
      ("stt.frontend.normalize", "per_utterance"),
      ("stt.frontend.pad_mode", "reflect"),
      ("stt.frontend.mel_norm", "slaney"),
      ("stt.qwen3_asr.encoder.activation", "gelu"),
      ("stt.qwen3_asr.decoder.hidden_act", "silu"),
    ] {
      g.check(name, &[want])?;
    }
    for (name, want) in [
      ("stt.frontend.sample_rate", 16000),
      ("stt.frontend.n_fft", N_FFT),
      ("stt.frontend.win_length", N_FFT),
      ("stt.frontend.hop_length", HOP),
    ] {
      g.check(name, &[want as u32])?;
    }
    g.check(&key("decoder.tie_word_embeddings"), &[true])?;
    g.check("stt.frontend.center", &[true])?;

    let mels = u("encoder.num_mel_bins")?;
    let (d, heads) = (u("encoder.d_model")?, u("encoder.n_heads")?);
    let blocks = transformer::Config {
      d,
      heads,
      layers: u("encoder.n_layers")?,
      d_ff: u("encoder.ffn_dim")?,
      bias: true,
      position: transformer::Position::Learned,
      ffn: transformer::Ffn::Gelu,
      kv_heads: heads,
      norm: transformer::Norm::Layer,
    };
    let width = u("decoder.hidden_size")?;
    let enc = encoder::Config {
      mels,
      chunk: 2 * u("encoder.n_window")?,
      ch: u("encoder.downsample_hidden")?,
      out: width,
    };
    // The flash kernels take heads of up to 64; the convs' outputs are as wide as their channels.
    let hd = d / heads.max(1);
    if d == 0
      || hd * heads != d
      || hd > 64
      || !hd.is_multiple_of(8)
      || !enc.ch.is_multiple_of(32)
      || u("encoder.output_dim")? != width
      || g.get::<u32>("stt.frontend.num_mels")? as usize != mels
    {
      bail!("unsupported encoder shape: d_model {d}, {heads} heads, {} channels", enc.ch);
    }
    if !(2..=MAX_CHUNK).contains(&enc.chunk) {
      bail!("{}: {} mel frames a chunk, not 2 to {MAX_CHUNK}", key("encoder.n_window"), enc.chunk);
    }
    let lm = lm::Config {
      d: width,
      heads: u("decoder.n_heads")?,
      kv_heads: u("decoder.n_kv_heads")?,
      hd: u("decoder.head_dim")?,
      layers: u("decoder.n_layers")?,
      d_ff: u("decoder.intermediate_size")?,
      eps: g.get::<f32>(&key("decoder.rms_norm_eps"))?,
      rope_first: false,
      qk_norm: true,
    };
    lm.check()?;
    let theta = g.get::<f32>(&key("decoder.rope_theta"))?;
    let context = u("decoder.max_position_embeddings")?;

    let tok = Tokenizer::new(g)?;
    let vocab = u("decoder.vocab_size")?;
    if tok.len() != vocab {
      bail!("vocabulary of {} tokens, decoder.vocab_size {vocab}", tok.len());
    }
    let find = |piece: &str| match tok.find(piece) {
      Some(id) => Ok(id as u32),
      None => bail!("the vocabulary has no {piece:?}"),
    };
    let [start, end, newline, system, user, assistant] =
      ["<|im_start|>", "<|im_end|>", "\n", "system", "user", "assistant"].map(find);
    let (start, end, newline) = (start?, end?, newline?);
    let audio = |name: &str| u(&format!("{name}_token_id")).map(|v| v as u32);
    let prefix =
      vec![start, system?, newline, end, newline, start, user?, newline, audio("audio_start")?];
    let suffix = vec![audio("audio_end")?, end, newline, start, assistant?, newline];
    let eos = g.get::<u32>("tokenizer.ggml.eos_token_id")?;
    let asr_text = find("<asr_text>")?;
    if prefix.iter().chain(&suffix).chain(&[eos]).any(|&id| id as usize >= vocab) {
      bail!("prompt tokens out of the vocabulary");
    }
    let listed = g.array::<&str>("general.languages")?;
    if let Some(code) = listed.iter().find(|&&c| !NAMES.iter().any(|n| n.0 == c)) {
      bail!("general.languages has {code:?}, which has no name for the prompt");
    }

    let frontend = Frontend::new(g, mels, 0)?;
    let positions = sinusoids(d, encoder::Config::rows(enc.chunk));
    let gpu = |gpu: &Gpu| {
      Ok(OnGpu {
        encoder: Encoder::load(gpu, g, enc, blocks)?,
        lm: Lm::load(gpu, g, lm, vocab)?,
        arena: ArenaSlot::new(),
      })
    };
    let cpu = || {
      Ok(OnCpu { encoder: cpu::Encoder::load(g, enc, blocks)?, lm: cpu::Lm::load(g, lm, vocab)? })
    };
    if let Target::Ane(_) = target {
      bail!("Qwen3-ASR has no Neural Engine program");
    }
    // The merges are read while the weights load.
    let (merges, backend) = std::thread::scope(|s| {
      let merges = s.spawn(|| Merges::new(g));
      let backend = Backend::new(target, gpu, cpu);
      (merges.join().unwrap(), backend)
    });
    Ok(Self {
      frontend,
      tok,
      merges: merges?,
      prefix,
      suffix,
      asr_text,
      eos,
      context,
      enc,
      positions,
      theta,
      hd: lm.hd,
      backend: backend?,
    })
  }

  pub fn device(&self) -> &crate::Device {
    self.backend.device()
  }

  /// The longest audio, in ms, whose rows leave the budget's floor in the context after a suffix
  /// of `suffix` tokens: whole chunks of 13 rows, then a last one of 8 frames a row
  /// (`qwen3_max_audio_ms` counts 80 ms a row, past it).
  fn max_ms(&self, suffix: usize) -> u32 {
    let rows = self.context.saturating_sub(self.prefix.len() + suffix + RESERVE);
    let per = encoder::Config::rows(self.enc.chunk);
    let frames = rows / per * self.enc.chunk + rows % per * 8;
    (frames * HOP / 16).min(u32::MAX as usize) as u32
  }

  /// Transcribes `pcm` in `language` (one of `general.languages`), or in the one the model hears
  /// with `None`, which the transcript then names when it is one of them; `hotwords` go into the
  /// system message, joined by spaces, as many of them as the context has room for.
  pub fn transcribe(
    &self,
    pcm: &[f32],
    language: Option<&str>,
    hotwords: &[String],
  ) -> Result<Transcript> {
    let mut suffix = self.suffix.clone();
    if let Some(code) = language {
      let Some((_, name)) = NAMES.iter().find(|n| n.0 == code) else {
        bail!("language {code:?} has no name for the prompt");
      };
      suffix.extend(self.merges.encode(&format!("language {name}")));
      suffix.push(self.asr_text);
    }
    let mel = self.frontend.compute(pcm);
    let c = &self.enc;
    let frames = mel.len() / c.mels;
    if frames == 0 {
      return Ok(Transcript { language: language.map(str::to_string), ..Default::default() });
    }
    let chunks = frames.div_ceil(c.chunk);
    let last = frames - (chunks - 1) * c.chunk;
    let audio = (chunks - 1) * encoder::Config::rows(c.chunk) + encoder::Config::rows(last);
    let mut prompt = Prompt { prefix: self.prefix.clone(), audio, suffix };
    if prompt.len() + RESERVE > self.context {
      let ms = (pcm.len() as u64).div_ceil(16);
      return Err(Error::AudioTooLong { ms, max_ms: self.max_ms(prompt.suffix.len()) });
    }
    // The first terms that fit (`fit_terms_and_context`), after `<|im_start|>system\n`: the
    // prefix's first 3 tokens.
    let room = self.context - RESERVE - prompt.len();
    let mut terms: Vec<&str> =
      hotwords.iter().map(String::as_str).filter(|t| !t.trim().is_empty()).collect();
    let system = loop {
      let ids = self.merges.encode(&terms.join(" "));
      if ids.len() <= room {
        break ids;
      }
      terms.pop();
    };
    prompt.prefix.splice(3..3, system);
    let seconds = (audio * ROW_MS) as f64 / 1000.0;
    let budget =
      ((seconds * PER_SECOND as f64) as usize).max(RESERVE).min(self.context - prompt.len());
    let mut mel = mel;
    mel.resize(chunks * c.chunk * c.mels, 0.0);

    let ids = match &self.backend {
      Backend::Gpu(b) => self.on_gpu(&b.0, &b.1, &mel, chunks, &prompt, budget)?,
      Backend::Cpu(on) => {
        let enc = on.encoder.run(&mel, &self.positions, audio);
        let init_cols = (prompt.len() + 256).next_multiple_of(256);
        let mut table = rope_table(self.theta, self.hd, init_cols);
        let mut cache = on.lm.cache(init_cols);
        let mut scratch = on.lm.scratch();
        let p = prompt.prefix.len();
        on.lm.rows(&mut cache, on.lm.embed(&prompt.prefix), 0, &table, false);
        let (rest, last) = prompt.suffix.split_at(prompt.suffix.len() - 1);
        let mut x = enc;
        x.extend(on.lm.embed(rest));
        on.lm.rows(&mut cache, x, p, &table, false);
        self.greedy(last[0], prompt.len() - 1, budget, |token, pos, _| {
          if pos + 1 > table.len() / self.hd {
            let need = (pos + 1).max(table.len() / self.hd * 2).next_multiple_of(256);
            transformer::rope_table_extend(&mut table, self.theta, self.hd, need);
          }
          Ok(vec![on.lm.step_argmax(&mut cache, &mut scratch, token, pos, &table)])
        })?
      }
      Backend::Ane(_) => unreachable!("Qwen3-ASR has no Neural Engine program"),
    };
    Ok(self.text(&ids, language))
  }

  /// As the reference's loop: `step(token, pos, room)` gives the token after `token` at `pos`, and
  /// may go on with the ones after it, each from the one before, up to `room` in all; from the
  /// prompt's last token at `pos`, until `<|im_end|>` (left out), `budget` tokens, or a repeating
  /// block, whose repeats are dropped; past the budget, a repeating tail at a lower bar.
  fn greedy(
    &self,
    last: u32,
    pos: usize,
    budget: usize,
    mut step: impl FnMut(u32, usize, usize) -> Result<Vec<u32>>,
  ) -> Result<Vec<u32>> {
    let mut ids = Vec::new();
    let mut token = last;
    loop {
      for next in step(token, pos + ids.len(), budget - ids.len())? {
        if next == self.eos {
          return Ok(ids);
        }
        ids.push(next);
        if let Some(block) = repeating(&ids, STOP) {
          ids.truncate(trim(&ids, block));
          return Ok(ids);
        }
        if ids.len() >= budget {
          if let Some(block) = repeating(&ids, TRIM) {
            ids.truncate(trim(&ids, block));
          }
          return Ok(ids);
        }
      }
      token = ids[ids.len() - 1];
    }
  }

  /// The transcript of the generated `ids`: the text after `<asr_text>`, and the language it names
  /// before it when none was given.
  fn text(&self, ids: &[u32], language: Option<&str>) -> Transcript {
    let (head, ids) = match ids.iter().position(|&id| id == self.asr_text) {
      Some(i) => (&ids[..i], &ids[i + 1..]),
      None => (&[][..], ids),
    };
    let language = language.map(str::to_string).or_else(|| {
      let head: Vec<u8> =
        head.iter().flat_map(|&id| self.tok.bytes(id as usize)).copied().collect();
      let head = String::from_utf8_lossy(&head);
      let name = head.split_once("language ")?.1.trim_end();
      NAMES.iter().find(|n| n.1 == name).map(|n| n.0.to_string())
    });
    let ids: Vec<usize> = ids.iter().map(|&id| id as usize).collect();
    let pieces = tokenizer::pieces(|id| self.tok.bytes(id), &ids);
    let text = tokenizer::trim(&pieces.concat()).to_string();
    if text.is_empty() {
      return Transcript { language, ..Default::default() };
    }
    let token = |(&id, piece): (&usize, String)| Token { id: id as u32, piece, start_ms: 0 };
    let tokens = ids.iter().zip(pieces).map(token).collect();
    Transcript { text, tokens, language, ..Default::default() }
  }

  fn on_gpu(
    &self,
    gpu: &Gpu,
    on: &OnGpu,
    mel: &[f32],
    chunks: usize,
    prompt: &Prompt,
    budget: usize,
  ) -> Result<Vec<u32>> {
    let (p, t, s) = (prompt.prefix.len(), prompt.audio, prompt.suffix.len());
    let rows = p + t + s - 1;
    let cols = prompt.len() + budget;
    let len = p + s + AHEAD;
    // The old arena's sizes, to keep growing to the largest need so far, as the sizes it held:
    // `keep` records them before `build` runs without them.
    let held = Cell::new((0, 0, 0, 0));
    let mut arena = on.arena.get_or_rebuild(
      |a| {
        held.set((a.enc.chunks, a.lm.rows, a.lm.cols, a.len));
        a.enc.chunks >= chunks && a.lm.rows >= rows && a.lm.cols >= cols && a.len >= len
      },
      || {
        let (hchunks, hrows, hcols, hlen) = held.get();
        let chunks = chunks.max(hchunks);
        let rows = rows.max(hrows);
        let cols = cols.next_multiple_of(256).max(hcols).min(self.context);
        let len = len.max(hlen);
        let table = rope_table(self.theta, self.hd, cols);
        Arena {
          enc: on.encoder.buffers(gpu, chunks),
          lm: on.lm.buffers(gpu, rows, cols, &table),
          ids: gpu.buffer(len),
          len,
          read: gpu.readback(len),
          prefix: Vec::new(),
          first: Groups::new(),
          steps: Groups::new(),
        }
      },
    );
    let a = arena.as_mut().expect("the arena is built when missing");
    gpu.write(&a.enc.mel, mel);
    // The encoder's conv_out adds onto each chunk's positions.
    let positions = self.positions.repeat(chunks);
    gpu.write(&a.enc.t.x, &positions);
    let bits: Vec<f32> =
      prompt.prefix.iter().chain(&prompt.suffix).map(|&id| f32::from_bits(id)).collect();
    gpu.write(&a.ids, &bits);
    // The prefix's rows run when the cache doesn't hold them yet.
    let fresh = a.prefix != prompt.prefix;
    a.prefix.clear();
    let Arena { enc, lm, ids, read, first, steps, prefix: held, .. } = a;
    let (enc, lm, ids) = (&*enc, &*lm, &*ids);
    let vocab = on.lm.vocab;
    // The last token of the prompt is a step's.
    let last = p + s - 1;
    // The encoder and the prompt with the first AHEAD steps in one pass, then a pass a step, each
    // recorded while the GPU runs the one before, as Whisper's: on short clips passes of several
    // steps waste more past the end than a pass of its own costs. A step reads its token from `ids`
    // and leaves the next in the slot after.
    let record = |steps: &mut Groups, pos: usize| {
      gpu.record(steps, ids, read, 2, |pass| {
        on.lm.record_step(pass, lm, (ids, 0), pos);
        pass.argmax(&lm.logits, (ids, 1), vocab);
      })
    };
    let mut next = None;
    let out = self.greedy(prompt.suffix[s - 1], prompt.len() - 1, budget, |token, pos, room| {
      if pos == prompt.len() - 1 {
        let n = AHEAD.min(room);
        let got = gpu.run(first, ids, read, last + n + 1, |pass| {
          if fresh {
            // The prefix's rows go first, in the same pass of the weights: the encoder writes
            // into `lm.y`, moved behind them.
            on.encoder.record(pass, enc, chunks, t, &lm.y);
            pass.flatten(&lm.y, (&lm.x, p), t, 1, on.lm.cfg.d);
            on.lm.record_embed(pass, lm, (ids, 0), p, 0);
            on.lm.record_embed(pass, lm, (ids, p), s - 1, p + t);
            on.lm.record_rows(pass, lm, p + t + s - 1, 0);
          } else {
            on.encoder.record(pass, enc, chunks, t, &lm.x);
            on.lm.record_embed(pass, lm, (ids, p), s - 1, t);
            on.lm.record_rows(pass, lm, t + s - 1, p);
          }
          for i in 0..n {
            on.lm.record_step(pass, lm, (ids, last + i), pos + i);
            pass.argmax(&lm.logits, (ids, last + i + 1), vocab);
          }
        })?;
        return Ok(got[last + 1..].iter().map(|x| x.to_bits()).collect());
      }
      let r = match next.take() {
        Some((at, r)) if at == pos => r,
        _ => record(steps, pos),
      };
      gpu.write(ids, &[f32::from_bits(token)]);
      let got = gpu.finish(r, read, || {
        if room > 1 {
          next = Some((pos + 1, record(steps, pos + 1)));
        }
      })?;
      Ok(vec![got[1].to_bits()])
    })?;
    held.clone_from(&prompt.prefix);
    Ok(out)
  }
}

/// The sinusoidal positions of `rows` rows of `d`, as the reference's `build_sinusoid_pe`: per row
/// p, `sin(p · e^(−k·ln(10⁴)/(d/2 − 1)))` for k < d/2, then as many cosines, in f64.
fn sinusoids(d: usize, rows: usize) -> Vec<f32> {
  let half = d / 2;
  let step = 10_000f64.ln() / (half as f64 - 1.0);
  let mut out = vec![0.0; rows * d];
  for (p, row) in out.chunks_exact_mut(d).enumerate() {
    for k in 0..half {
      let a = p as f64 * (-step * k as f64).exp();
      row[k] = a.sin() as f32;
      row[k + half] = a.cos() as f32;
    }
  }
  out
}

/// When a block repeating at the tail counts as a loop (`RepeatBar`): `copies` copies spanning at
/// least `min_tokens`, but once that span passes `max_tokens` only that many, in no fewer than
/// `min_copies` copies; blocks of up to `max_block` tokens.
pub(crate) struct Bar {
  max_block: usize,
  copies: usize,
  min_tokens: usize,
  max_tokens: usize,
  min_copies: usize,
}

/// Stops a decode: 8 copies of a block of up to 27 tokens, down to 4 of 48–128 tokens.
pub(crate) const STOP: Bar =
  Bar { max_block: 128, copies: 8, min_tokens: 64, max_tokens: 192, min_copies: 4 };
/// Trims a decode that reached its budget: 3 copies spanning at least 32 tokens.
pub(crate) const TRIM: Bar =
  Bar { max_block: 256, copies: 3, min_tokens: 32, max_tokens: 768, min_copies: 3 };

/// The length of the shortest block repeating at the end of `ids` under `bar`.
pub(crate) fn repeating<T: PartialEq>(ids: &[T], bar: Bar) -> Option<usize> {
  let n = ids.len();
  let last = ids.last()?;
  let max_block = bar.max_block.min(n / bar.min_copies.max(1));
  (1..=max_block).find(|&block| {
    // Reject on the final token first so non-repeating decode steps skip the span scan.
    if &ids[n - 1 - block] != last {
      return false;
    }
    let span = (bar.copies * block).max(bar.min_tokens).min(bar.max_tokens);
    let copies = bar.min_copies.max(span.div_ceil(block));
    let span = block * copies;
    span <= n && (n - span + block..n).rev().all(|i| ids[i] == ids[i - block])
  })
}

/// The length of `ids` with every copy of its tail `block` but the first dropped.
pub(crate) fn trim<T: PartialEq>(ids: &[T], block: usize) -> usize {
  let mut n = ids.len();
  while n >= 2 * block && ids[n - block..n] == ids[n - 2 * block..n - block] {
    n -= block;
  }
  n
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn repeating_tails() {
    // A one-token block needs 64 copies to stop, a block of 10 tokens 8.
    let mut ids = vec![1, 2, 3];
    ids.extend([7; 63]);
    assert_eq!(repeating(&ids, STOP), None);
    ids.push(7);
    assert_eq!(repeating(&ids, STOP), Some(1));
    assert_eq!(trim(&ids, 1), 4);
    let block: Vec<u32> = (10..20).collect();
    let mut ids = vec![1, 2];
    (0..7).for_each(|_| ids.extend(&block));
    assert_eq!(repeating(&ids, STOP), None);
    ids.extend(&block);
    assert_eq!(repeating(&ids, STOP), Some(10));
    assert_eq!(trim(&ids, 10), 12);
    // At the budget 3 copies spanning 32 tokens do: 11 tokens × 3.
    let block: Vec<u32> = (30..41).collect();
    let mut ids = vec![5];
    (0..3).for_each(|_| ids.extend(&block));
    assert_eq!(repeating(&ids, STOP), None);
    assert_eq!(repeating(&ids, TRIM), Some(11));
  }

  #[test]
  fn repeating_edges() {
    // Nothing repeats in an empty or single-token tail.
    assert_eq!(repeating::<u32>(&[], STOP), None);
    assert_eq!(repeating(&[7], STOP), None);
    assert_eq!(trim::<u32>(&[], 1), 0);
    // A one-token block at exactly its bar: 64 copies stop, and trim keeps one.
    let ids = vec![7u32; 64];
    assert_eq!(repeating(&ids, STOP), Some(1));
    assert_eq!(trim(&ids, 1), 1);
    // A span exactly the length of `ids` counts.
    let block: Vec<u32> = (0..8).collect();
    let ids = block.repeat(8);
    assert_eq!(repeating(&ids, STOP), Some(8));
    assert_eq!(trim(&ids, 8), 8);
  }

  #[test]
  fn sinusoids_start_at_zero() {
    let pe = sinusoids(8, 2);
    assert_eq!(&pe[..8], &[0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]);
    assert!((pe[8] - 1f32.sin()).abs() < 1e-7 && (pe[12] - 1f32.cos()).abs() < 1e-7);
  }
}
