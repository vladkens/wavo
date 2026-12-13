// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Word times for any transcript: Qwen3-ForcedAligner.

use std::fmt;
use std::path::Path;

use crate::ane::Target;
use crate::error::{Result, bail};
use crate::qwen3::{self, Aligned};
use crate::whisper::tokenizer::is_letter;
use crate::words::WORD_MS;
use crate::{Backend, Device, Token, Transcript, Word, gguf};

/// A forced aligner: Qwen3-ForcedAligner, Alibaba's model that hears where each word of a known
/// text is spoken, loaded on the GPU or the CPU. [`Aligner::align`] times the tokens of a
/// transcript of any model, and [`Options::aligner`](crate::Options::aligner) has
/// [`Model::transcribe_with`](crate::Model::transcribe_with) and
/// [`Model::transcribe_long`](crate::Model::transcribe_long) do it: for Qwen3-ASR, Cohere
/// Transcribe and Moonshine, which have no times of their own, and Whisper, which has its
/// segments'. It hears Chinese, Cantonese, English, German, Spanish, French, Italian, Portuguese
/// and Russian, in 80 ms steps, up to about 5 minutes of audio at a time.
///
/// Load it once with [`Aligner::load`] or [`Aligner::load_with`]. It is `Send` and `Sync`: share
/// it between threads, and concurrent calls take turns. Two `Aligner`s are equal only when they
/// are the same one.
pub struct Aligner(Box<qwen3::Qwen3>);

impl Aligner {
  /// Loads a forced aligner from its GGUF file: `qwen3-aligner`'s
  /// `Qwen3-ForcedAligner-0.6B-Q8_0.gguf` (see the [model table](crate#models)). It runs on the
  /// GPU, or on the CPU when the GPU is a software one or there is none, as
  /// [`Model::load`](crate::Model::load) picks them; [`load_with`](Self::load_with) picks the
  /// backend.
  ///
  /// # Errors
  ///
  /// - [`Error::Io`](crate::Error::Io): the file can't be read.
  /// - [`Error::Model`](crate::Error::Model): not a GGUF, not a forced aligner (a speech-to-text
  ///   model is for `Model::load`), or a missing or mismatched tensor or metadata key.
  ///
  /// # Examples
  ///
  /// ```no_run
  /// let aligner = wavo::Aligner::load("Qwen3-ForcedAligner-0.6B-Q8_0.gguf")?;
  /// # Ok::<(), wavo::Error>(())
  /// ```
  pub fn load(path: impl AsRef<Path>) -> Result<Self> {
    Self::load_with(path, Backend::Auto)
  }

  /// Loads the aligner on `backend`: [`Gpu`](Backend::Gpu) the GPU
  /// [`Model::device`](crate::Model::device) describes, [`GpuAt`](Backend::GpuAt) an adapter of
  /// [`devices`](crate::devices), [`Cpu`](Backend::Cpu) the CPU, and [`Auto`](Backend::Auto) as
  /// [`load`](Self::load).
  ///
  /// # Errors
  ///
  /// As [`load`](Self::load); [`Error::Model`](crate::Error::Model) for
  /// [`Backend::NeuralEngine`], which doesn't run this model;
  /// [`Error::Adapter`](crate::Error::Adapter), [`Error::Device`](crate::Error::Device) for no GPU,
  /// or not one the model can run on; and [`Error::Gpu`](crate::Error::Gpu) for a `GpuAt` index
  /// past the GPUs.
  pub fn load_with(path: impl AsRef<Path>, backend: Backend) -> Result<Self> {
    let g = gguf::Gguf::open(path.as_ref())?;
    if g.get::<&str>("general.architecture")? != qwen3::ALIGNER {
      bail!("not a forced aligner: Model::load takes speech-to-text models");
    }

    let target = match backend {
      Backend::Auto if !crate::hardware_gpu() => Target::Cpu,
      Backend::Auto | Backend::Gpu => Target::Gpu(None),
      Backend::GpuAt(i) => Target::Gpu(Some(i)),
      Backend::Cpu => Target::Cpu,
      Backend::NeuralEngine => {
        bail!("the forced aligner runs on the GPU or the CPU, not the Neural Engine")
      }
    };
    Ok(Self(Box::new(qwen3::Qwen3::load(&g, target)?)))
  }

  /// The words of `text` with where they are spoken in `pcm`, 16 kHz mono samples in [-1, 1], as
  /// the aligner cuts them: the letters, digits and apostrophes between spaces, without the
  /// punctuation (`it's`, `wellworn` for `well-worn`), and a Chinese character a word of its own.
  /// Their [`tokens`](Word::tokens) are empty. Each word starts and ends at a multiple of 80 ms,
  /// or between its neighbors' times where the aligner heard it out of order; a word may end where
  /// it starts, and the next one starts at its end or later. A text without letters or digits has
  /// none, and audio too short for one 10 ms frame times them all at 0.
  ///
  /// # Errors
  ///
  /// - [`Error::AudioTooLong`](crate::Error::AudioTooLong): the audio and the text's tokens pass
  ///   the aligner's context of 8192, which is about 5 minutes of speech.
  /// - The GPU failed: [`Error::Gpu`](crate::Error::Gpu), [`Error::Poll`](crate::Error::Poll),
  ///   [`Error::Readback`](crate::Error::Readback) or [`Error::Map`](crate::Error::Map).
  ///
  /// # Examples
  ///
  /// ```no_run
  /// # let aligner = wavo::Aligner::load("Qwen3-ForcedAligner-0.6B-Q8_0.gguf")?;
  /// # let pcm = vec![0.0f32; 16_000];
  /// for w in aligner.words(&pcm, "Ask not what your country can do for you.")? {
  ///   println!("{:>6} to {:>6} ms  {}", w.start_ms, w.end_ms, w.text);
  /// }
  /// # Ok::<(), wavo::Error>(())
  /// ```
  pub fn words(&self, pcm: &[f32], text: &str) -> Result<Vec<Word>> {
    let word =
      |a: Aligned| Word { start_ms: a.start_ms, end_ms: a.end_ms, text: a.text, tokens: 0..0 };
    Ok(self.0.align(pcm, text)?.into_iter().map(word).collect())
  }

  /// Times the tokens of `transcript`, a transcript of `pcm` by any model, by its
  /// [`words`](Self::words): a token starts where its first letter or digit is heard, the letters
  /// of a word spread evenly over its time, and a token without one (punctuation, a space) where
  /// the letter or digit before it ends. Each token's [`start_ms`](Token::start_ms) changes, from
  /// the start of `pcm`; [`Transcript::words`] then gives words timed as Parakeet's are, to 80 ms.
  ///
  /// # Errors
  ///
  /// As [`words`](Self::words).
  ///
  /// # Examples
  ///
  /// ```no_run
  /// let model = wavo::Model::load("Qwen3-ASR-0.6B-Q8_0.gguf")?;
  /// let aligner = wavo::Aligner::load("Qwen3-ForcedAligner-0.6B-Q8_0.gguf")?;
  /// # let pcm = vec![0.0f32; 16_000];
  /// let mut transcript = model.transcribe(&pcm)?;
  /// aligner.align(&pcm, &mut transcript)?;
  /// for w in transcript.words() {
  ///   println!("{:>6} to {:>6} ms  {}", w.start_ms, w.end_ms, w.text);
  /// }
  /// # Ok::<(), wavo::Error>(())
  /// ```
  pub fn align(&self, pcm: &[f32], transcript: &mut Transcript) -> Result<()> {
    let words = self.0.align(pcm, &transcript.text)?;
    time(&mut transcript.tokens, &words);
    Ok(())
  }

  /// The GPU or the CPU the aligner runs on, as [`Model::device`](crate::Model::device) reports
  /// it.
  pub fn device(&self) -> &Device {
    self.0.device()
  }
}

impl PartialEq for Aligner {
  fn eq(&self, other: &Self) -> bool {
    std::ptr::eq(self, other)
  }
}

impl fmt::Debug for Aligner {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.debug_struct("Aligner").field("device", &self.device().to_string()).finish()
  }
}

/// Starts `tokens` by `words`, the aligner's words of their text: a token where its first kept
/// character (a letter, digit or `'`) is, at its share of its word's time, and a token without
/// one where the character before it ends (the `-` of `well-worn` mid-word, a `,` at its word's
/// end), or at the start of the first word. Tokens past the words' text keep the last time. A
/// token that doesn't start a word starts at most 1 s after the one before, so that
/// [`Transcript::words`] doesn't cut a long word at a pause.
fn time(tokens: &mut [Token], words: &[Aligned]) {
  let Some(first) = words.first() else { return };
  // Each kept character's word and place in it.
  let chars: Vec<(usize, usize, usize)> = (words.iter().enumerate())
    .flat_map(|(w, word)| {
      let n = word.text.chars().count();
      (0..n).map(move |c| (w, c, n))
    })
    .collect();
  // Where the `c`th of a word's `n` kept characters starts; `c = n` is the word's end.
  let at = |&(w, c, n): &(usize, usize, usize)| {
    let word = &words[w];
    word.start_ms + ((word.end_ms - word.start_ms) as usize * c / n) as u32
  };
  let (mut next, mut end, mut before) = (0, first.start_ms, None);
  for t in tokens {
    let kept = t.piece.chars().filter(|&c| c == '\'' || is_letter(c) || c.is_numeric()).count();
    let within = |ms: u32| before.map_or(ms, |b: u32| ms.min(b.saturating_add(WORD_MS)));
    t.start_ms = match chars.get(next) {
      Some(char @ &(_, 0, _)) if kept > 0 => at(char),
      Some(char) if kept > 0 => within(at(char)),
      _ => within(end),
    };
    before = Some(t.start_ms);
    next += kept;
    if let Some(&(w, c, n)) = next.checked_sub(1).and_then(|i| chars.get(i)) {
      end = at(&(w, c + 1, n));
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn tokens_take_their_letters_times() {
    let word = |text: &str, start_ms, end_ms| Aligned { text: text.into(), start_ms, end_ms };
    let words = [word("Hello", 100, 600), word("it's", 800, 1200), word("日", 1200, 1360)];
    let mut tokens: Vec<Token> = ["Hel", "lo", ",", " it", "'s", ".", "日", "。", "!"]
      .iter()
      .map(|&piece| Token { piece: piece.into(), ..Default::default() })
      .collect();
    time(&mut tokens, &words);
    let got: Vec<u32> = tokens.iter().map(|t| t.start_ms).collect();
    assert_eq!(got, [100, 400, 600, 800, 1000, 1200, 1200, 1360, 1360]);

    // A hyphen mid-word starts where the letter before it ends, and a long word's tokens at most
    // 1 s apart, so that it stays one word.
    let words = [word("Of", 0, 200), word("wellworn", 400, 2800)];
    let mut transcript = Transcript {
      tokens: ["Of", " well", "-", "worn"]
        .iter()
        .map(|&piece| Token { piece: piece.into(), ..Default::default() })
        .collect(),
      ..Default::default()
    };
    time(&mut transcript.tokens, &words);
    let got: Vec<u32> = transcript.tokens.iter().map(|t| t.start_ms).collect();
    assert_eq!(got, [0, 400, 1400, 1600]);
    let words: Vec<String> = transcript.words().into_iter().map(|w| w.text).collect();
    assert_eq!(words, ["Of", "well-worn"]);
  }
}
