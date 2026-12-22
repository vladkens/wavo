// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Voice activity detection for long audio: GigaAM's detector, and GigaAM's rules that cut the
//! speech it finds into segments (`segment_audio_file` in salute-developers/GigaAM's
//! `gigaam/vad_utils.py`, MIT), in seconds as there.

use std::fmt;
use std::ops::Range;
use std::path::Path;

use crate::ane::Target;
use crate::error::{Result, bail};
use crate::{Backend, Device, gguf, gigaam};

/// Seconds per probability: GigaAM's encoder frame.
const STEP: f64 = 0.04;
/// Speech starts at a frame this likely...
const THRESHOLD: f64 = 0.5;
/// ...and ends at one less likely than this.
const NEG_THRESHOLD: f64 = 0.35;
/// The shortest speech kept, in seconds.
const MIN_SPEECH: f64 = 0.1;
/// The shortest silence that ends speech, in seconds.
const MIN_SILENCE: f64 = 0.1;
/// Speech with pauses up to this long, in seconds, goes into one segment.
const MERGE_GAP: f64 = 0.7;
/// Audio kept before and after the speech of a segment, in seconds.
const PAD: f64 = 0.2;
/// The shortest limit on a segment, in ms, as [`split`](crate::split)'s.
const MIN_MS: u32 = 5000;

/// A voice activity detector: GigaAM VAD, Sber's model that tells speech from silence and noise in
/// any language, loaded on the GPU or the CPU. [`Vad::speech`] finds the speech in audio of any
/// length, and [`Options::vad`](crate::Options::vad) has
/// [`Model::transcribe_long`](crate::Model::transcribe_long) cut long audio by it.
///
/// Load it once with [`Vad::load`] or [`Vad::load_with`]. It is `Send` and `Sync`: share it
/// between threads, and concurrent calls take turns. Two `Vad`s are equal only when they are the
/// same one.
pub struct Vad(Box<gigaam::vad::Vad>);

impl Vad {
  /// Loads a voice activity detector from its GGUF file: `gigaam-vad`'s `gigaam-vad-F16.gguf`
  /// (see the [model table](crate#models)). It runs on the GPU, or on the CPU when the GPU is a
  /// software one or there is none, as [`Model::load`](crate::Model::load) picks them;
  /// [`load_with`](Self::load_with) picks the backend.
  ///
  /// # Errors
  ///
  /// - [`Error::Io`](crate::Error::Io): the file can't be read.
  /// - [`Error::Model`](crate::Error::Model): not a GGUF, not a voice activity detector (a
  ///   speech-to-text model is for `Model::load`), or a missing or mismatched tensor or metadata
  ///   key.
  ///
  /// # Examples
  ///
  /// ```no_run
  /// let vad = wavo::Vad::load("gigaam-vad-F16.gguf")?;
  /// # Ok::<(), wavo::Error>(())
  /// ```
  pub fn load(path: impl AsRef<Path>) -> Result<Self> {
    Self::load_with(path, Backend::Auto)
  }

  /// Loads the detector on `backend`: [`Gpu`](Backend::Gpu) the GPU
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
    if !crate::detector(&g) {
      bail!("not a voice activity detector: Model::load takes speech-to-text models");
    }

    let target = match backend {
      Backend::Auto if !crate::hardware_gpu() => Target::Cpu,
      Backend::Auto | Backend::Gpu => Target::Gpu(None),
      Backend::GpuAt(i) => Target::Gpu(Some(i)),
      Backend::Cpu => Target::Cpu,
      Backend::NeuralEngine => {
        bail!("the voice activity detector runs on the GPU or the CPU, not the Neural Engine")
      }
    };
    Ok(Self(Box::new(gigaam::vad::Vad::load(&g, target)?)))
  }

  /// The speech in 16 kHz mono PCM samples in [-1, 1], of any length, as sample ranges in order,
  /// apart and each at most `max_ms` milliseconds long (below 5000 counts as 5000), as GigaAM cuts
  /// long audio: speech with pauses of up to 0.7 s between its words is one segment, with 0.2 s
  /// kept before and after it; speech longer than `max_ms` is cut where speech is least likely,
  /// at least a tenth of `max_ms` from its ends; and a segment still past it in the middle of its
  /// longest pause. Silence, noise and audio of less than 20 ms give none.
  ///
  /// The detector hears the audio in independent windows of 10 s, one call each: an hour takes
  /// about 1.2 s on an Apple M2's GPU and 4.4 s on its CPU.
  ///
  /// # Errors
  ///
  /// The GPU failed: [`Error::Gpu`](crate::Error::Gpu), [`Error::Poll`](crate::Error::Poll),
  /// [`Error::Readback`](crate::Error::Readback) or [`Error::Map`](crate::Error::Map).
  ///
  /// # Examples
  ///
  /// ```no_run
  /// # let vad = wavo::Vad::load("gigaam-vad-F16.gguf")?;
  /// # let pcm = vec![0.0f32; 16_000];
  /// for r in vad.speech(&pcm, 30_000)? {
  ///   println!("speech from {} to {} ms", r.start / 16, r.end / 16);
  /// }
  /// # Ok::<(), wavo::Error>(())
  /// ```
  pub fn speech(&self, pcm: &[f32], max_ms: u32) -> Result<Vec<Range<usize>>> {
    let probs = self.0.probabilities(pcm)?;
    let (total, limit) = (pcm.len() as f64 / 16000.0, max_ms.max(MIN_MS) as f64 / 1000.0);
    let sample = |s: f64| ((s * 16000.0).round_ties_even() as usize).min(pcm.len());
    let segments = segments(&probs, total, limit);
    Ok(segments.into_iter().map(|(s, e)| sample(s)..sample(e)).collect())
  }

  /// The GPU or the CPU the detector runs on, as [`Model::device`](crate::Model::device) reports
  /// it.
  pub fn device(&self) -> &Device {
    self.0.device()
  }
}

impl PartialEq for Vad {
  fn eq(&self, other: &Self) -> bool {
    std::ptr::eq(self, other)
  }
}

impl fmt::Debug for Vad {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.debug_struct("Vad").field("device", &self.device().to_string()).finish()
  }
}

/// Consecutive `segments` joined without the audio between them into pieces of up to `max`
/// samples, a longer segment alone.
#[cfg(test)]
pub(crate) fn pack(segments: Vec<Range<usize>>, max: usize) -> Vec<Vec<Range<usize>>> {
  let (mut out, mut len): (Vec<Vec<_>>, usize) = (Vec::new(), 0);
  for r in segments {
    match out.last_mut() {
      Some(piece) if len + r.len() <= max => {
        len += r.len();
        piece.push(r);
      }
      _ => {
        len = r.len();
        out.push(vec![r]);
      }
    }
  }

  out
}

/// Packs consecutive `segments` into chunks of up to `max` samples without joining across gaps
/// longer than `max_gap` samples (or past `max`), keeping a single oversized segment on its own.
///
/// Used to prevent [`pack`] from hard-splicing archival speech directly onto louder speech
/// across multi-second pauses into chunks past ~30 s, which causes Whisper-style and Parakeet
/// decoders to skip early speech.
pub(crate) fn pack_bounded(
  segments: Vec<Range<usize>>,
  max: usize,
  max_gap: usize,
) -> Vec<Vec<Range<usize>>> {
  let (mut out, mut len, mut end): (Vec<Vec<_>>, usize, usize) = (Vec::new(), 0, 0);
  for r in segments {
    match out.last_mut() {
      Some(piece)
        if len.saturating_add(r.len()) <= max && r.start.saturating_sub(end) <= max_gap =>
      {
        len += r.len();
        end = r.end;
        piece.push(r);
      }
      _ => {
        len = r.len();
        end = r.end;
        out.push(vec![r]);
      }
    }
  }

  out
}

/// GigaAM's `segment_audio_file` over `probs`, one per 40 ms frame of `total` seconds of audio:
/// the speech, cut in segments of up to `limit` seconds.
fn segments(probs: &[f32], total: f64, limit: f64) -> Vec<(f64, f64)> {
  let inner = limit - (2.0 * PAD).max(MERGE_GAP) - 1e-3; // fits a segment with its pads
  let margin = 0.1 * limit;
  let mut segs = Vec::new();
  for (start, end) in speech(probs, total) {
    let mut edges = vec![start];
    edges.extend(cuts(start, end, probs, inner, margin));
    edges.push(end);
    segs.extend(edges.windows(2).map(|e| (e[0], e[1])));
  }

  // The first and last of consecutive `segs` with pauses of up to MERGE_GAP.
  let mut groups: Vec<(usize, usize)> = Vec::new();
  for q in 0..segs.len() {
    match groups.last_mut() {
      Some(g) if segs[q].0 - segs[q - 1].1 <= MERGE_GAP + 1e-9 => g.1 = q,
      _ => groups.push((q, q)),
    }
  }

  let mut out = Vec::new();
  for (i, j) in groups {
    let (mut start, end) = ((segs[i].0 - PAD).max(0.0), (segs[j].1 + PAD).min(total));
    let mut k = i;
    while end - start > limit + 1e-9 {
      // The longest pause whose middle is within the limit, the last of equal ones.
      let mut best: Option<(f64, f64, usize)> = None;
      for m in k..j {
        let mid = (segs[m].1 + segs[m + 1].0) / 2.0;
        if mid - start > limit + 1e-9 {
          break;
        }

        let pause = segs[m + 1].0 - segs[m].1;
        if best.is_none_or(|(p, at, _)| (pause, mid) > (p, at)) {
          best = Some((pause, mid, m));
        }
      }

      let Some((_, mid, m)) = best else { break };
      out.push((start, mid));
      (start, k) = (mid, m + 1);
    }

    out.push((start, end));
  }

  out
}

/// GigaAM's `speech_timestamps`: speech starts at a frame of at least THRESHOLD and ends where
/// MIN_SILENCE of frames under NEG_THRESHOLD begins; speech of MIN_SPEECH or less is dropped.
fn speech(probs: &[f32], total: f64) -> Vec<(f64, f64)> {
  let min_silence = (MIN_SILENCE / STEP - 1e-9).ceil() as usize;
  let sps = 1.0 / STEP;
  let (mut out, mut on, mut start, mut end) = (Vec::new(), false, 0, None);
  for (step, &p) in probs.iter().enumerate() {
    let p = p as f64; // as Python compares them
    if p >= THRESHOLD {
      end = None;
      if !on {
        (on, start) = (true, step);
      }

      continue;
    }

    if p < NEG_THRESHOLD && on {
      let last = *end.get_or_insert(step);
      if step - last + 1 < min_silence {
        continue;
      }

      if (last - start) as f64 * STEP > MIN_SPEECH {
        out.push((start as f64 / sps, last as f64 / sps));
      }

      (end, on) = (None, false);
    }
  }

  if on && total - start as f64 / sps > MIN_SPEECH {
    out.push((start as f64 / sps, total));
  }

  out
}

/// GigaAM's `_min_prob_cuts`: where speech from `start` to `end` longer than `limit` seconds is
/// cut, at its least likely frame at least `margin` from its ends whose two sides need no more
/// pieces than the whole, then each side again; into equal parts when no frame fits.
fn cuts(start: f64, end: f64, probs: &[f32], limit: f64, margin: f64) -> Vec<f64> {
  if end - start <= limit {
    return Vec::new();
  }

  let sps = 1.0 / STEP;
  let parts = ((end - start) / limit).ceil();
  let first = ((start + margin) * sps - 1e-9).ceil() as usize;
  let last = ((end - margin) * sps - 1e-9).ceil() as usize;
  let fits = |k: usize| {
    let t = k as f64 / sps;
    ((t - start) / limit).ceil() + ((end - t) / limit).ceil() == parts
  };
  // The first of the least likely.
  let mut least: Option<usize> = None;
  for k in (first..last).filter(|&k| fits(k)) {
    if least.is_none_or(|l| probs[k] < probs[l]) {
      least = Some(k);
    }
  }

  let Some(k) = least else {
    return (1..parts as usize).map(|q| start + (end - start) * q as f64 / parts).collect();
  };

  let cut = k as f64 / sps;
  let mut out = cuts(start, cut, probs, limit, margin);
  out.push(cut);
  out.extend(cuts(cut, end, probs, limit, margin));
  out
}

#[cfg(test)]
mod tests {
  use super::*;

  /// Probabilities of `runs` of frames, each `(count, probability)`.
  fn probs(runs: &[(usize, f32)]) -> Vec<f32> {
    runs.iter().flat_map(|&(n, p)| std::iter::repeat_n(p, n)).collect()
  }

  /// The segments GigaAM's `segment_audio_file` rules give for the same probabilities, its Python
  /// run on them (the values as `repr` prints them): a dropped blip, a dip too short to end
  /// speech, probabilities between the thresholds, speech cut at its least likely frame, a group
  /// cut at the latest of its equally long pauses, and speech to the end.
  #[test]
  fn segments_match_gigaam() {
    let mut p = probs(&[(10, 0.1), (2, 0.9), (20, 0.1), (50, 0.9), (2, 0.2), (30, 0.4)]);
    p.extend(probs(&[(40, 0.9), (10, 0.1), (12, 0.1), (25, 0.8), (50, 0.05)]));
    let mut dips = vec![0.9; 200];
    (dips[60], dips[120], dips[150]) = (0.52, 0.55, 0.51);
    p.extend(dips);
    p.extend(probs(&[(30, 0.1), (60, 0.9), (12, 0.1), (60, 0.9), (12, 0.1), (60, 0.9)]));
    p.extend(probs(&[(30, 0.1), (40, 0.9)]));
    let total = p.len() as f64 * 0.04 + 0.01;
    let segs = [
      (1.08, 3.28),
      (3.28, 6.36),
      (6.84, 8.239999999999998),
      (9.84, 13.76),
      (13.76, 18.24),
      (19.04, 21.880000000000003),
      (21.880000000000003, 24.759999999999998),
      (24.759999999999998, 27.599999999999998),
      (28.400000000000002, 30.21),
    ];
    assert_eq!(segments(&p, total, 5.0), segs);
    let segs = [
      (1.08, 6.36),
      (6.84, 8.239999999999998),
      (9.84, 18.24),
      (19.04, 27.599999999999998),
      (28.400000000000002, 30.21),
    ];
    assert_eq!(segments(&p, total, 25.0), segs);

    assert_eq!(segments(&probs(&[(100, 0.1)]), 4.0, 5.0), []);
    assert_eq!(segments(&probs(&[(10, 0.1), (2, 0.9), (10, 0.1)]), 0.88, 5.0), []);
    assert_eq!(segments(&probs(&[(10, 0.1), (3, 0.9)]), 0.52, 5.0), [(0.2, 0.52)]);
    assert_eq!(segments(&[], 0.0, 5.0), []);
  }

  #[test]
  fn packed_segments() {
    let segs = vec![0..10, 20..25, 30..40, 50..80, 90..95];
    // The starts of each piece's segments.
    let starts: Vec<Vec<usize>> =
      pack(segs, 20).iter().map(|p| p.iter().map(|r| r.start).collect()).collect();
    assert_eq!(starts, [vec![0, 20], vec![30], vec![50], vec![90]]);
    assert!(pack(Vec::new(), 20).is_empty());
  }

  fn bounds(chunks: Vec<Vec<Range<usize>>>) -> Vec<Vec<(usize, usize)>> {
    chunks.into_iter().map(|c| c.into_iter().map(|r| (r.start, r.end)).collect()).collect()
  }

  #[test]
  fn pack_bounded_splits_on_long_gaps() {
    // The two pieces fit `max` together, but the 30-sample pause is past `max_gap`.
    let chunks = pack_bounded(vec![0..10, 40..50], 100, 20);
    assert_eq!(bounds(chunks), [vec![(0, 10)], vec![(40, 50)]]);
    assert!(pack_bounded(Vec::new(), 20, 5).is_empty());
  }

  #[test]
  fn pack_bounded_joins_within_gap_and_max() {
    let chunks = pack_bounded(vec![0..10, 15..25, 40..50], 25, 6);
    assert_eq!(bounds(chunks), [vec![(0, 10), (15, 25)], vec![(40, 50)]]);
  }

  #[test]
  fn pack_bounded_keeps_oversized_segment_alone() {
    // A segment longer than `max` is neither split nor joined with its neighbours.
    assert_eq!(
      bounds(pack_bounded(std::vec::from_elem(100..200, 1), 50, 1000)),
      [vec![(100, 200)]]
    );
    let chunks = pack_bounded(vec![0..10, 100..200, 210..220], 50, 1000);
    assert_eq!(bounds(chunks), [vec![(0, 10)], vec![(100, 200)], vec![(210, 220)]]);
  }

  #[test]
  fn pack_bounded_americans() {
    // americans.wav in tenths of a second: 11 s, a 1.9 s pause, 6.5 s, 2.6 s, 8 s, 3.8 s, 3 s,
    // with chunks capped at 25 s and gaps at 1.5 s.
    let segs = vec![0..110, 129..194, 220..300, 338..368];
    let starts = |chunks: Vec<Vec<Range<usize>>>| -> Vec<Vec<usize>> {
      chunks.iter().map(|c| c.iter().map(|r| r.start).collect()).collect()
    };
    // Every pause is past 1.5 s, so no chunk splices across one.
    assert_eq!(
      starts(pack_bounded(segs.clone(), 250, 15)),
      [vec![0], vec![129], vec![220], vec![338]]
    );
    // `pack` alone splices across the pauses: 11 s + 6.5 s, then 8 s + 3 s.
    assert_eq!(starts(pack(segs.clone(), 250)), [vec![0, 129], vec![220, 338]]);
    // A 4 s gap cap joins 11 s + 6.5 s, while the 25 s cap still keeps 8 s apart.
    assert_eq!(starts(pack_bounded(segs, 250, 40)), [vec![0, 129], vec![220, 338]]);
  }
}
