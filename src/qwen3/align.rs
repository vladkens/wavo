// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Qwen3-ForcedAligner as Qwen's `Qwen3ForcedAligner.align` runs it (`qwen_asr/inference/
//! qwen3_forced_aligner.py` of the `qwen-asr` package, Apache-2.0): the text's words (letters,
//! digits and `'` of each space-separated piece, a CJK character a word of its own), each followed
//! by two `<timestamp>` tokens, after the audio; one causal pass, and at each `<timestamp>` row the
//! classifier's top class times 80 ms. The longest non-decreasing run of these stays and the rest
//! are filled in from it (`fix_timestamp`); a word starts at its first and ends at its second.

use std::sync::PoisonError;

use super::{OnGpu, Prompt, Qwen3, ROW_MS, argmax, encoder, lm};
use crate::ane::Backend;
use crate::error::{Error, Result, bail};
use crate::gpu::{Buffer, Gpu, Groups};
use crate::transformer::rope_table;
use crate::whisper::tokenizer::is_letter;

/// A word of the text with where the aligner hears it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Aligned {
  pub text: String,
  /// From the start of the audio, in ms; `end_ms` ≥ `start_ms`.
  pub start_ms: u32,
  pub end_ms: u32,
}

/// Activations, the cache and the bind groups recorded over them, for the longest call so far.
pub struct Arena {
  enc: encoder::Buffers,
  lm: lm::Buffers,
  /// `<|audio_start|>`, `<|audio_end|>`, then the text's tokens, as the bits of floats.
  ids: Buffer,
  /// The classifier's rows of the text, `[text][head_width]`, and their readback.
  logits: Buffer,
  read: Buffer,
  text: usize,
  groups: Groups,
}

impl Qwen3 {
  /// The words of `text` (see the module) with their times in `pcm`; none for a text without
  /// letters or digits.
  pub fn align(&self, pcm: &[f32], text: &str) -> Result<Vec<Aligned>> {
    let Some(timestamp) = self.timestamp else {
      bail!("not a forced aligner");
    };
    let words = words(text);
    let mut ids = Vec::new();
    for w in &words {
      ids.extend(self.merges.encode(w));
      ids.extend([timestamp; 2]);
    }
    let Some((mel, chunks, audio)) = self.mel(pcm).filter(|_| !words.is_empty()) else {
      let at = |text: String| Aligned { text, start_ms: 0, end_ms: 0 };
      return Ok(words.into_iter().map(at).collect());
    };
    let mut suffix = self.suffix.clone();
    suffix.extend(&ids);
    let prompt = Prompt { prefix: self.prefix.clone(), audio, suffix };
    if prompt.len() > self.context {
      let ms = (pcm.len() as u64).div_ceil(16);
      return Err(Error::AudioTooLong { ms, max_ms: self.max_ms(prompt.suffix.len()) });
    }

    // The class of each row of the text, those of `<timestamp>` rows only.
    let stamp = |id: &u32| *id == timestamp;
    let classes: Vec<u32> = match &self.backend {
      Backend::Gpu(b) => self.align_gpu(&b.0, &b.1, &mel, chunks, &prompt, ids.len())?,
      Backend::Cpu(on) => {
        let lm = &on.lm;
        let enc = on.encoder.run(&mel, &self.positions, audio);
        let table = rope_table(self.theta, self.hd, prompt.len());
        let mut cache = lm.cache(prompt.len());
        lm.rows(&mut cache, lm.embed(&prompt.prefix), 0, &table);
        let mut x = enc;
        x.extend(lm.embed(&self.suffix));
        lm.rows(&mut cache, x, 1, &table);
        let x = lm.rows(&mut cache, lm.embed(&ids), audio + 2, &table);
        let rows = x.chunks_exact(x.len() / ids.len()).zip(&ids);
        rows.map(|(row, id)| if stamp(id) { argmax(&lm.logits(row)) } else { 0 }).collect()
      }
      Backend::Ane(_) => unreachable!("Qwen3-ASR has no Neural Engine program"),
    };
    let ms: Vec<u32> =
      ids.iter().zip(classes).filter(|(id, _)| stamp(id)).map(|(_, c)| c * ROW_MS as u32).collect();
    let ms = fix(&ms);
    let at = |(text, t): (String, &[u32; 2])| Aligned { text, start_ms: t[0], end_ms: t[1] };
    Ok(words.into_iter().zip(ms.as_chunks::<2>().0).map(at).collect())
  }

  /// The classes of the text's rows on the GPU: `<|audio_start|>`, the encoder's rows and
  /// `<|audio_end|>`, then the text's `n` rows, the classifier over them read back.
  fn align_gpu(
    &self,
    gpu: &Gpu,
    on: &OnGpu,
    mel: &[f32],
    chunks: usize,
    prompt: &Prompt,
    n: usize,
  ) -> Result<Vec<u32>> {
    let t = prompt.audio;
    let (rows, cols) = ((t + 1).max(n), prompt.len());
    let width = on.lm.head_width();
    let mut arena = on.aligned.lock().unwrap_or_else(PoisonError::into_inner);
    let a = match arena.take() {
      Some(a)
        if a.enc.chunks >= chunks && a.lm.rows >= rows && a.lm.cols >= cols && a.text >= n =>
      {
        arena.insert(a)
      }
      old => {
        let fit = |n: usize, old: Option<usize>| n.max(old.unwrap_or(0));
        let chunks = fit(chunks, old.as_ref().map(|a| a.enc.chunks));
        let rows = fit(rows, old.as_ref().map(|a| a.lm.rows));
        let cols =
          fit(cols.next_multiple_of(256), old.as_ref().map(|a| a.lm.cols)).min(self.context);
        let text = fit(n, old.as_ref().map(|a| a.text));
        drop(old);
        let table = rope_table(self.theta, self.hd, cols);
        arena.insert(Arena {
          enc: on.encoder.buffers(gpu, chunks),
          lm: on.lm.buffers(gpu, rows, cols, &table),
          ids: gpu.buffer(2 + text),
          logits: gpu.buffer(text * width),
          read: gpu.readback(text * width),
          text,
          groups: Vec::new(),
        })
      }
    };
    gpu.write(&a.enc.mel, mel);
    // The encoder's conv_out adds onto each chunk's positions.
    gpu.write(&a.enc.t.x, &self.positions.repeat(chunks));
    let bits: Vec<f32> =
      prompt.prefix.iter().chain(&prompt.suffix).map(|&id| f32::from_bits(id)).collect();
    gpu.write(&a.ids, &bits);
    let Arena { enc, lm, ids, logits, read, groups, .. } = a;
    let got = gpu.run(groups, logits, read, n * width, |pass| {
      on.lm.record_embed(pass, lm, (ids, 0), 1, 0);
      on.lm.record_rows(pass, lm, 1, 0);
      on.encoder.record(pass, enc, chunks, t, &lm.x);
      on.lm.record_embed(pass, lm, (ids, 1), 1, t);
      on.lm.record_rows(pass, lm, t + 1, 1);
      on.lm.record_embed(pass, lm, (ids, 2), n, 0);
      on.lm.record_rows(pass, lm, n, t + 2);
      on.lm.record_head(pass, lm, n, logits);
    })?;
    Ok(got.chunks_exact(width).map(|row| argmax(&row[..self.classes])).collect())
  }
}

/// The words of `text` as Qwen's `tokenize_space_lang`: per piece between spaces its letters,
/// digits and `'`, cut around each CJK ideograph, which is a word of its own.
fn words(text: &str) -> Vec<String> {
  let mut out = Vec::new();
  for piece in text.split_whitespace() {
    let mut word = String::new();
    for c in piece.chars().filter(|&c| c == '\'' || is_letter(c) || c.is_numeric()) {
      if ideograph(c) {
        out.extend((!word.is_empty()).then(|| std::mem::take(&mut word)));
        out.push(c.to_string());
      } else {
        word.push(c);
      }
    }
    out.extend((!word.is_empty()).then_some(word));
  }
  out
}

/// Whether `c` is a CJK ideograph (`is_cjk_char`): the unified ideographs, extensions A–E and the
/// compatibility ideographs.
fn ideograph(c: char) -> bool {
  matches!(c as u32,
    0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x20000..=0x2A6DF | 0x2A700..=0x2B73F | 0x2B740..=0x2B81F
    | 0x2B820..=0x2CEAF | 0xF900..=0xFAFF)
}

/// Qwen's `fix_timestamp`: the longest non-decreasing run of `t` stays (the first longest, each
/// value after the first value before it that runs longest); a gap of up to 2 others takes the
/// nearer value of the run around it, the earlier one on a tie, and a longer gap steps evenly
/// between them, in whole ms.
fn fix(t: &[u32]) -> Vec<u32> {
  let n = t.len();
  let (mut len, mut parent) = (vec![1; n], vec![usize::MAX; n]);
  for i in 1..n {
    for j in 0..i {
      if t[j] <= t[i] && len[j] + 1 > len[i] {
        (len[i], parent[i]) = (len[j] + 1, j);
      }
    }
  }
  let mut kept = vec![false; n];
  let longest = len.iter().max().copied().unwrap_or(0);
  let mut i = len.iter().position(|&l| l == longest).unwrap_or(usize::MAX);
  while i != usize::MAX {
    kept[i] = true;
    i = parent[i];
  }

  let mut out = t.to_vec();
  let mut i = 0;
  while i < n {
    if kept[i] {
      i += 1;
      continue;
    }
    let j = (i..n).find(|&j| kept[j]).unwrap_or(n);
    let left = (0..i).rev().find(|&k| kept[k]).map(|k| t[k]);
    let right = (j..n).find(|&k| kept[k]).map(|k| t[k]);
    for (k, o) in (i..j).zip(&mut out[i..j]) {
      *o = match (left, right) {
        (Some(l), Some(r)) if j - i > 2 => {
          let step = (r as f64 - l as f64) / (j - i + 1) as f64;
          (l as f64 + step * (k - i + 1) as f64) as u32
        }
        (Some(l), Some(r)) => {
          if k + 1 - i <= j - k {
            l
          } else {
            r
          }
        }
        (Some(v), None) | (None, Some(v)) => v,
        (None, None) => unreachable!("the run has at least one value"),
      };
    }
    i = j;
  }
  out
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn words_as_qwen_cuts_them() {
    let got = words("Of course, it's \"well-worn\" 10 years—karma 日本原子能,机构 A日B  ");
    let want =
      ["Of", "course", "it's", "wellworn", "10", "yearskarma", "日", "本", "原", "子", "能"];
    let mut want: Vec<&str> = want.to_vec();
    want.extend(["机", "构", "A", "日", "B"]);
    assert_eq!(got, want);
    assert!(words(" -- ! ").is_empty());
  }

  #[test]
  fn fix_fills_from_the_longest_run() {
    // One value out of order takes its nearer neighbor, the earlier one on a tie.
    assert_eq!(fix(&[80, 160, 9000, 240, 320]), [80, 160, 160, 240, 320]);
    // Two: the first takes the one before, the second the one after.
    assert_eq!(fix(&[80, 160, 9000, 9000, 240, 320, 400]), [80, 160, 160, 240, 240, 320, 400]);
    // Three or more step evenly between their neighbors, truncated to whole ms.
    assert_eq!(fix(&[0, 4000, 3000, 2000, 1000, 1000]), [0, 250, 500, 750, 1000, 1000]);
    let got = fix(&[100, 0, 900, 800, 700, 600, 200, 300]);
    assert_eq!(got, [100, 116, 133, 150, 166, 183, 200, 300]);
    // Without a run on one side, the other side's value.
    assert_eq!(fix(&[500, 400, 300, 320, 400]), [300, 300, 300, 320, 400]);
    assert_eq!(fix(&[]), Vec::<u32>::new());
  }
}
