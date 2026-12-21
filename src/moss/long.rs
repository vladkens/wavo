// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Overlapping windowed inference and cross-window speaker stitching for MOSS-Transcribe-Diarize.

use std::collections::{HashMap, HashSet};
use std::ops::{ControlFlow, Range};

use super::Moss;
use super::parse::{Segment, SpeakerId, to_transcript};
use crate::error::{Error, Result};
use crate::whisper::frontend::HOP;
use crate::{Piece, Transcript};

/// Total overlap between consecutive windows, in milliseconds (half before and half after each
/// quiet cut chosen by [`crate::split`]).
const OVERLAP_MS: u32 = 10_000;
/// Minimum weighted overlap score (in ms) to link speakers directly across a window boundary.
const MIN_OVERLAP_SCORE: f64 = 150.0;
/// Minimum non-overlapping mel frames (10 ms each) required for voice-profile fallback matching.
const MIN_PROFILE_FRAMES: usize = 50;
/// Minimum cosine similarity between zero-mean mel centroids for cross-gap speaker linking.
const MIN_PROFILE_COS: f64 = 0.90;
/// Cosine threshold above which two existing global centroids are treated as the same voice cluster
/// so duplicate centroids do not block each other's margin check.
const SAME_CLUSTER_COS: f64 = 0.85;
/// Maximum cosine gap below the best match within which an earlier canonical global ID is chosen.
const CLUSTER_TIE_SLACK: f64 = 0.02;
/// Required lead over the second-best distinct speaker centroid to prevent ambiguous merges.
const MIN_PROFILE_MARGIN: f64 = 0.05;
/// Temporal slack around a cut point when deduplicating segments jittered across the boundary.
const DEDUP_SLACK_MS: u32 = 3_000;
/// Maximum gap (ms) between two boundary segments still considered potential duplicates.
const DEDUP_GAP_MS: u32 = 500;
/// Minimum text similarity for a boundary duplicate match.
const DEDUP_TEXT_SIM: f64 = 0.65;

/// One overlapping inference window and its ownership bounds for boundary deduplication.
#[derive(Debug, Clone, PartialEq, Eq)]
struct WindowPlan {
  /// Sample range fed into MOSS (`16 kHz`).
  samples: Range<usize>,
  /// Left cut point in ms (`None` for the first window).
  cut_left_ms: Option<u32>,
  /// Right cut point in ms (`None` for the last window).
  cut_right_ms: Option<u32>,
}

/// Plans overlapping windows around the quiet cuts produced by [`crate::split`].
fn plan_windows(pcm: &[f32], window_ms: u32) -> Vec<WindowPlan> {
  let base = crate::split(pcm, window_ms);
  if base.len() <= 1 {
    return base
      .into_iter()
      .map(|samples| WindowPlan { samples, cut_left_ms: None, cut_right_ms: None })
      .collect();
  }

  let overlap_ms = OVERLAP_MS.min(window_ms / 4);
  let half = ((overlap_ms as usize / 2) * 16 / HOP) * HOP;
  let last = base.len() - 1;
  base
    .iter()
    .enumerate()
    .map(|(i, r)| {
      let start = if i == 0 { 0 } else { r.start.saturating_sub(half) };
      let end = if i == last { pcm.len() } else { (r.end + half).min(pcm.len()) };
      let cut_left_ms = (i > 0).then_some((r.start / 16) as u32);
      let cut_right_ms = (i < last).then_some((r.end / 16) as u32);
      WindowPlan { samples: start..end, cut_left_ms, cut_right_ms }
    })
    .collect()
}

/// Running mean of 80-bin (or `mels`-bin) log-mel frames for one speaker.
#[derive(Debug, Clone)]
struct MelProfile {
  sum: Vec<f64>,
  frames: usize,
}

impl MelProfile {
  fn new(mels: usize) -> Self {
    Self { sum: vec![0.0; mels], frames: 0 }
  }

  fn add_frame(&mut self, frame: &[f32]) {
    for (s, &v) in self.sum.iter_mut().zip(frame) {
      *s += v as f64;
    }
    self.frames += 1;
  }

  fn merge(&mut self, other: &Self) {
    if other.frames == 0 {
      return;
    }
    for (s, &o) in self.sum.iter_mut().zip(&other.sum) {
      *s += o;
    }
    self.frames += other.frames;
  }

  fn mean(&self) -> Vec<f64> {
    if self.frames == 0 {
      return vec![0.0; self.sum.len()];
    }
    let inv = 1.0 / self.frames as f64;
    self.sum.iter().map(|&s| s * inv).collect()
  }
}

/// Builds per-local-speaker mel profiles over non-overlapping frames of one window, plus the
/// overall speech mean mel vector of the window.
fn window_mel_profiles(
  segments: &[Segment],
  mel_all: &[f32],
  mel_frames_per_chunk: usize,
  mels: usize,
) -> (HashMap<SpeakerId, MelProfile>, MelProfile) {
  let mut profiles: HashMap<SpeakerId, MelProfile> = HashMap::new();
  let mut speech_mean = MelProfile::new(mels);
  if mels == 0 || mel_all.is_empty() || segments.is_empty() {
    return (profiles, speech_mean);
  }
  let total_frames = mel_all.len() / mels;

  for (idx, seg) in segments.iter().enumerate() {
    if seg.end_ms <= seg.start_ms {
      continue;
    }
    let f0 = (seg.start_ms as usize / 10).min(total_frames);
    let f1 = (seg.end_ms as usize / 10).min(total_frames);
    let prof = profiles.entry(seg.speaker).or_insert_with(|| MelProfile::new(mels));
    for f in f0..f1 {
      let ms = (f * 10) as u32;
      let overlaps_other = segments.iter().enumerate().any(|(j, other)| {
        j != idx && other.speaker != seg.speaker && other.start_ms <= ms && ms < other.end_ms
      });
      if overlaps_other {
        continue;
      }
      // `mel_all` stores consecutive chunks of `mel_frames_per_chunk` frames each.
      let chunk = f / mel_frames_per_chunk;
      let local_f = f % mel_frames_per_chunk;
      let off = (chunk * mel_frames_per_chunk + local_f) * mels;
      if off + mels <= mel_all.len() {
        let frame = &mel_all[off..off + mels];
        prof.add_frame(frame);
        speech_mean.add_frame(frame);
      }
    }
  }
  (profiles, speech_mean)
}

/// Cosine similarity between two zero-meaned mel centroids `(a - bg)` and `(b - bg)`.
fn centered_cosine(a: &[f64], b: &[f64], bg: &[f64]) -> f64 {
  let (mut dot, mut na, mut nb) = (0.0, 0.0, 0.0);
  for ((&av, &bv), &gv) in a.iter().zip(b).zip(bg) {
    let da = av - gv;
    let db = bv - gv;
    dot += da * db;
    na += da * da;
    nb += db * db;
  }
  if na <= 1e-12 || nb <= 1e-12 {
    return 0.0;
  }
  dot / (na.sqrt() * nb.sqrt())
}

/// Normalized word/character overlap similarity in `[0.0, 1.0]` for boundary matching & dedup.
fn text_similarity(a: &str, b: &str) -> f64 {
  let norm = |s: &str| -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in s.chars() {
      if ch.is_alphanumeric() {
        if ch as u32 >= 0x3000 {
          if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
          }
          out.push(ch.to_string());
        } else {
          for lc in ch.to_lowercase() {
            cur.push(lc);
          }
        }
      } else if !cur.is_empty() {
        out.push(std::mem::take(&mut cur));
      }
    }
    if !cur.is_empty() {
      out.push(cur);
    }
    out
  };
  let ta = norm(a);
  let tb = norm(b);
  if ta.is_empty() || tb.is_empty() {
    return 0.0;
  }
  let mut counts: HashMap<&str, usize> = HashMap::new();
  for t in &ta {
    *counts.entry(t.as_str()).or_insert(0) += 1;
  }
  let mut common = 0usize;
  for t in &tb {
    if let Some(c) = counts.get_mut(t.as_str())
      && *c > 0
    {
      *c -= 1;
      common += 1;
    }
  }
  let denom = ta.len().min(tb.len()) as f64;
  common as f64 / denom
}

/// Tracks global 1-based speaker IDs across windows using overlap alignment and mel centroids.
struct SpeakerTracker {
  mels: usize,
  /// Indexed by `global_id - 1`.
  profiles: Vec<MelProfile>,
  global_speech: MelProfile,
}

impl SpeakerTracker {
  fn new(mels: usize) -> Self {
    Self { mels, profiles: Vec::new(), global_speech: MelProfile::new(mels) }
  }

  /// Reconciles local speaker IDs of a window into global 1-based [`SpeakerId`]s and updates
  /// running mel centroids.
  fn reconcile(
    &mut self,
    prev_global: &[Segment],
    cur_local: &[Segment],
    local_profiles: &HashMap<SpeakerId, MelProfile>,
    window_speech: &MelProfile,
    overlap_range: Option<(u32, u32)>,
  ) -> HashMap<SpeakerId, SpeakerId> {
    let mut local_speakers: Vec<SpeakerId> = Vec::new();
    for seg in cur_local {
      if !local_speakers.contains(&seg.speaker) {
        local_speakers.push(seg.speaker);
      }
    }

    let mut mapping: HashMap<SpeakerId, SpeakerId> = HashMap::new();
    let mut used_globals: HashSet<SpeakerId> = HashSet::new();

    // Pass 1: overlap temporal + text similarity alignment.
    if let Some((ov_start, ov_end)) = overlap_range {
      let mut pair_scores: HashMap<(SpeakerId, SpeakerId), f64> = HashMap::new();
      for a in prev_global {
        if a.end_ms <= ov_start || a.start_ms >= ov_end {
          continue;
        }
        for b in cur_local {
          if b.end_ms <= ov_start || b.start_ms >= ov_end {
            continue;
          }
          let ov = a.end_ms.min(b.end_ms).saturating_sub(a.start_ms.max(b.start_ms));
          if ov == 0 {
            continue;
          }
          let sim = text_similarity(&a.text, &b.text);
          let weight = ov as f64 * (0.25 + 0.75 * sim);
          *pair_scores.entry((a.speaker, b.speaker)).or_insert(0.0) += weight;
        }
      }
      let mut ranked: Vec<((SpeakerId, SpeakerId), f64)> = pair_scores.into_iter().collect();
      ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
      for ((g_spk, l_spk), score) in ranked {
        if score < MIN_OVERLAP_SCORE {
          break;
        }
        if !mapping.contains_key(&l_spk) && !used_globals.contains(&g_spk) {
          mapping.insert(l_spk, g_spk);
          used_globals.insert(g_spk);
        }
      }
    }

    // Pass 2: conservative mel-centroid fallback for speakers returning after a gap.
    if self.global_speech.frames >= MIN_PROFILE_FRAMES && !self.profiles.is_empty() {
      let bg = self.global_speech.mean();
      let means: Vec<Option<Vec<f64>>> = self
        .profiles
        .iter()
        .map(|gp| (gp.frames >= MIN_PROFILE_FRAMES).then(|| gp.mean()))
        .collect();
      let mut candidates: Vec<(f64, SpeakerId, SpeakerId)> = Vec::new();
      for &l_spk in &local_speakers {
        if mapping.contains_key(&l_spk) {
          continue;
        }
        let Some(lp) = local_profiles.get(&l_spk) else {
          continue;
        };
        if lp.frames < MIN_PROFILE_FRAMES {
          continue;
        }
        let lm = lp.mean();
        let mut scored: Vec<(usize, f64)> = Vec::new();
        for (idx, gm) in means.iter().enumerate() {
          let g_spk = SpeakerId(idx as u32 + 1);
          if used_globals.contains(&g_spk) {
            continue;
          }
          if let Some(gm) = gm {
            scored.push((idx, centered_cosine(&lm, gm, &bg)));
          }
        }
        let Some(&(best_idx, best_cos)) =
          scored.iter().max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
        else {
          continue;
        };
        if best_cos < MIN_PROFILE_COS {
          continue;
        }
        let best_mean = means[best_idx].as_deref().unwrap();
        // Consolidate onto the earliest canonical global ID within the same voice cluster so a
        // prior false split does not deadlock margin checks and spawn new IDs on every window.
        let (chosen_idx, chosen_cos) = scored
          .iter()
          .copied()
          .filter(|&(idx, cos)| {
            cos >= best_cos - CLUSTER_TIE_SLACK
              && (idx == best_idx
                || centered_cosine(best_mean, means[idx].as_deref().unwrap(), &bg)
                  >= SAME_CLUSTER_COS)
          })
          .min_by_key(|&(idx, _)| idx)
          .unwrap_or((best_idx, best_cos));
        let chosen_mean = means[chosen_idx].as_deref().unwrap();
        let second_distinct = scored
          .iter()
          .filter(|&&(idx, _)| {
            idx != chosen_idx
              && centered_cosine(chosen_mean, means[idx].as_deref().unwrap(), &bg)
                < SAME_CLUSTER_COS
          })
          .map(|&(_, cos)| cos)
          .fold(f64::NEG_INFINITY, f64::max);
        let margin_ok = second_distinct == f64::NEG_INFINITY
          || chosen_cos - second_distinct >= MIN_PROFILE_MARGIN;
        if chosen_cos >= MIN_PROFILE_COS && margin_ok {
          candidates.push((chosen_cos, SpeakerId(chosen_idx as u32 + 1), l_spk));
        }
      }
      candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
      for (_cos, g_spk, l_spk) in candidates {
        if !mapping.contains_key(&l_spk) && !used_globals.contains(&g_spk) {
          mapping.insert(l_spk, g_spk);
          used_globals.insert(g_spk);
        }
      }
    }

    // Pass 3: assign fresh global IDs to remaining local speakers.
    for l_spk in local_speakers {
      if let std::collections::hash_map::Entry::Vacant(e) = mapping.entry(l_spk) {
        let next = SpeakerId(self.profiles.len() as u32 + 1);
        self.profiles.push(MelProfile::new(self.mels));
        e.insert(next);
      }
    }

    // Update running speaker profiles and global speech centroid.
    self.global_speech.merge(window_speech);
    for (l_spk, &g_spk) in &mapping {
      if let Some(lp) = local_profiles.get(l_spk)
        && let Some(gp) = self.profiles.get_mut((g_spk.0 - 1) as usize)
      {
        gp.merge(lp);
      }
    }

    mapping
  }
}

/// Filters `cur_global` to the segments owned by this window (`cut_left_ms..cut_right_ms` by
/// midpoint) and drops boundary duplicates already emitted near `cut_left_ms`.
fn select_kept_segments(
  cur_global: &[Segment],
  emitted_prev: &[Segment],
  cut_left_ms: Option<u32>,
  cut_right_ms: Option<u32>,
) -> Vec<Segment> {
  let mut kept = Vec::new();
  for seg in cur_global {
    let mid = seg.start_ms / 2 + seg.end_ms / 2;
    if cut_left_ms.is_some_and(|c| mid < c) || cut_right_ms.is_some_and(|c| mid >= c) {
      continue;
    }
    if let Some(cut) = cut_left_ms
      && seg.start_ms < cut.saturating_add(DEDUP_SLACK_MS)
      && is_boundary_duplicate(seg, emitted_prev)
    {
      continue;
    }
    kept.push(seg.clone());
  }
  kept
}

fn is_boundary_duplicate(seg: &Segment, emitted_prev: &[Segment]) -> bool {
  for prev in emitted_prev {
    let overlap = seg.end_ms.min(prev.end_ms).saturating_sub(seg.start_ms.max(prev.start_ms));
    let gap =
      seg.start_ms.saturating_sub(prev.end_ms).max(prev.start_ms.saturating_sub(seg.end_ms));
    if overlap == 0 && gap > DEDUP_GAP_MS {
      continue;
    }
    if !seg.text.is_empty() && !prev.text.is_empty() {
      let sim = text_similarity(&seg.text, &prev.text);
      if sim >= DEDUP_TEXT_SIM {
        return true;
      }
    } else if seg.text.is_empty()
      && prev.text.is_empty()
      && seg.speaker == prev.speaker
      && seg.events == prev.events
    {
      return true;
    }
  }
  false
}

/// Runs overlapping windowed MOSS inference with cross-window speaker stitching.
pub(super) fn transcribe_long(
  moss: &Moss,
  pcm: &[f32],
  window_ms: u32,
  language: Option<&str>,
  hotwords: &[String],
  mut on_piece: impl FnMut(Piece<'_>) -> ControlFlow<()>,
) -> Result<Transcript> {
  let windows = plan_windows(pcm, window_ms);
  let count = windows.len();
  let lang_owned = language.map(str::to_string);

  if count <= 1 {
    let transcript = moss.transcribe(pcm, language, hotwords)?;
    if count == 1
      && on_piece(Piece { index: 0, count: 1, start_ms: 0, transcript: &transcript }).is_break()
    {
      return Err(Error::Cancelled);
    }
    return Ok(transcript);
  }

  let mels = moss.cfg.audio.mel_bins;
  let mel_frames = moss.cfg.frontend.nb_max_frames;
  let mut tracker = SpeakerTracker::new(mels);
  let mut prev_all_global: Vec<Segment> = Vec::new();
  let mut prev_emitted: Vec<Segment> = Vec::new();
  let mut prev_win_end_ms: u32 = 0;
  let mut out = Transcript { language: lang_owned.clone(), ..Default::default() };

  for (index, win) in windows.iter().enumerate() {
    let win_start_ms = (win.samples.start / 16) as u32;
    let win_end_ms = (win.samples.end / 16) as u32;
    let (_, raw_segs, mel_all) =
      moss.infer_window(&pcm[win.samples.clone()], language, hotwords)?;
    let (local_profiles, win_speech) = window_mel_profiles(&raw_segs, &mel_all, mel_frames, mels);

    // Shift segment timestamps into global audio time.
    let mut shifted = raw_segs;
    for seg in &mut shifted {
      seg.start_ms = seg.start_ms.saturating_add(win_start_ms);
      seg.end_ms = seg.end_ms.saturating_add(win_start_ms);
    }

    let overlap_range =
      (index > 0 && prev_win_end_ms > win_start_ms).then_some((win_start_ms, prev_win_end_ms));
    let mapping =
      tracker.reconcile(&prev_all_global, &shifted, &local_profiles, &win_speech, overlap_range);

    let global_segs: Vec<Segment> = shifted
      .into_iter()
      .map(|mut seg| {
        if let Some(&g_spk) = mapping.get(&seg.speaker) {
          seg.speaker = g_spk;
        }
        seg
      })
      .collect();

    let kept = select_kept_segments(&global_segs, &prev_emitted, win.cut_left_ms, win.cut_right_ms);
    let piece_transcript = to_transcript(&kept, lang_owned.clone());
    let piece_start_ms = win.cut_left_ms.unwrap_or(0);
    if on_piece(Piece { index, count, start_ms: piece_start_ms, transcript: &piece_transcript })
      .is_break()
    {
      return Err(Error::Cancelled);
    }

    crate::split::append(&mut out, piece_transcript, false);
    prev_all_global = global_segs;
    prev_emitted = kept;
    prev_win_end_ms = win_end_ms;
  }

  Ok(out)
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::moss::parse::Granularity;

  fn seg(start_ms: u32, end_ms: u32, speaker: u32, text: &str) -> Segment {
    Segment {
      start_ms,
      end_ms,
      speaker: SpeakerId(speaker),
      granularity: Granularity::Segment,
      text: text.to_string(),
      events: Vec::new(),
    }
  }

  fn constant_profile(vals: &[f32], frames: usize) -> MelProfile {
    let mut p = MelProfile::new(vals.len());
    for _ in 0..frames {
      p.add_frame(vals);
    }
    p
  }

  #[test]
  fn window_planning_overlaps_around_quiet_cuts() {
    let pcm = vec![0.0f32; 16_000 * 100]; // 100 s
    let plans = plan_windows(&pcm, 45_000);
    assert!(plans.len() >= 3);
    assert_eq!(plans[0].samples.start, 0);
    assert_eq!(plans[0].cut_left_ms, None);
    assert!(plans[0].cut_right_ms.is_some());
    assert_eq!(plans.last().unwrap().samples.end, pcm.len());
    assert_eq!(plans.last().unwrap().cut_right_ms, None);
    for pair in plans.windows(2) {
      let cut_samples = pair[0].cut_right_ms.unwrap() as usize * 16;
      assert_eq!(pair[0].cut_right_ms, pair[1].cut_left_ms);
      assert!(pair[0].samples.end > cut_samples);
      assert!(pair[1].samples.start < cut_samples);
    }

    // Short audio fits in one window with no overlap cuts.
    let short = vec![0.0f32; 16_000 * 20];
    let one = plan_windows(&short, 45_000);
    assert_eq!(
      one,
      [WindowPlan { samples: 0..short.len(), cut_left_ms: None, cut_right_ms: None }]
    );
  }

  #[test]
  fn overlap_reconciles_permuted_speakers_and_dedups_boundary() {
    let mut tracker = SpeakerTracker::new(4);
    let empty_prof = HashMap::new();
    let empty_bg = MelProfile::new(4);

    // Window 0: S01 -> global 1, S02 -> global 2.
    let w0 = [
      seg(1_000, 5_000, 1, "Welcome to the show."),
      seg(42_000, 44_500, 1, "Let us hand it over."),
      seg(44_800, 48_000, 2, "Thanks for having me."),
    ];
    let map0 = tracker.reconcile(&[], &w0, &empty_prof, &empty_bg, None);
    assert_eq!(map0[&SpeakerId(1)], SpeakerId(1));
    assert_eq!(map0[&SpeakerId(2)], SpeakerId(2));
    let kept0 = select_kept_segments(&w0, &[], None, Some(45_000));
    assert_eq!(kept0.len(), 2); // 44.8-48.0 midpoint is 46.4 >= 45.0 -> owned by window 1.

    // Window 1 swaps speaker numbering: local S01 is global 2, local S02 is global 1, plus new S03.
    let w1_local = [
      seg(42_100, 44_600, 2, "Let us hand it over."),
      seg(44_700, 48_100, 1, "Thanks for having me."),
      seg(50_000, 54_000, 3, "I am speaker three."),
    ];
    let map1 = tracker.reconcile(&w0, &w1_local, &empty_prof, &empty_bg, Some((40_000, 50_000)));
    assert_eq!(map1[&SpeakerId(2)], SpeakerId(1));
    assert_eq!(map1[&SpeakerId(1)], SpeakerId(2));
    assert_eq!(map1[&SpeakerId(3)], SpeakerId(3));

    let w1_global: Vec<Segment> = w1_local
      .iter()
      .cloned()
      .map(|mut s| {
        s.speaker = map1[&s.speaker];
        s
      })
      .collect();
    let kept1 = select_kept_segments(&w1_global, &kept0, Some(45_000), None);
    assert_eq!(kept1.len(), 2);
    assert_eq!(kept1[0].speaker, SpeakerId(2));
    assert_eq!(kept1[0].text, "Thanks for having me.");
    assert_eq!(kept1[1].speaker, SpeakerId(3));
    assert_eq!(kept1[1].text, "I am speaker three.");
  }

  #[test]
  fn mel_centroid_fallback_relinks_returning_speaker_after_gap() {
    let mut tracker = SpeakerTracker::new(4);
    let voice_a = [0.9f32, -0.5, 0.4, -0.2];
    let voice_b = [-0.6f32, 0.8, -0.3, 0.5];
    let bg_frame = [0.15f32, 0.15, 0.05, 0.15];

    let mut prof0 = HashMap::new();
    prof0.insert(SpeakerId(1), constant_profile(&voice_a, 80));
    prof0.insert(SpeakerId(2), constant_profile(&voice_b, 80));
    let bg0 = constant_profile(&bg_frame, 160);
    let w0 = [seg(0, 4_000, 1, "Host opening"), seg(5_000, 9_000, 2, "Guest reply")];
    let map0 = tracker.reconcile(&[], &w0, &prof0, &bg0, None);
    assert_eq!(map0[&SpeakerId(1)], SpeakerId(1));
    assert_eq!(map0[&SpeakerId(2)], SpeakerId(2));

    // Window 1 has no overlap speech, and voice_a returns as local S01 with slight perturbation.
    let voice_a_return = [0.88f32, -0.48, 0.42, -0.19];
    let mut prof1 = HashMap::new();
    prof1.insert(SpeakerId(1), constant_profile(&voice_a_return, 70));
    let bg1 = constant_profile(&bg_frame, 70);
    let w1 = [seg(60_000, 64_000, 1, "Host returning")];
    let map1 = tracker.reconcile(&w0, &w1, &prof1, &bg1, Some((50_000, 60_000)));
    assert_eq!(map1[&SpeakerId(1)], SpeakerId(1));
  }

  #[test]
  fn boundary_jitter_duplicate_is_dropped() {
    let prev = [seg(43_800, 45_600, 1, "This line landed near the cut.")];
    // Window 1 jitters the same line slightly later so its midpoint crosses 45_000.
    let cur = [
      seg(44_200, 46_000, 1, "This line landed near the cut."),
      seg(47_000, 49_500, 2, "Completely different next line."),
    ];
    let kept = select_kept_segments(&cur, &prev, Some(45_000), None);
    assert_eq!(kept.len(), 1);
    assert_eq!(kept[0].text, "Completely different next line.");
  }

  #[test]
  fn duplicate_centroids_do_not_deadlock_margin_check() {
    let mut tracker = SpeakerTracker::new(4);
    let voice_a = [0.9f32, -0.5, 0.4, -0.2];
    let voice_b = [-0.6f32, 0.8, -0.3, 0.5];
    let bg_frame = [0.15f32, 0.15, 0.05, 0.15];

    // Window 0 establishes global S1 (voice_a) and S2 (voice_b).
    let mut prof0 = HashMap::new();
    prof0.insert(SpeakerId(1), constant_profile(&voice_a, 80));
    prof0.insert(SpeakerId(2), constant_profile(&voice_b, 80));
    let bg0 = constant_profile(&bg_frame, 160);
    let w0 = [seg(0, 4_000, 1, "Speaker A"), seg(5_000, 9_000, 2, "Speaker B")];
    tracker.reconcile(&[], &w0, &prof0, &bg0, None);

    // Simulate a prior false split that left a near-duplicate centroid S3 for voice_b.
    tracker.profiles.push(constant_profile(&[-0.58f32, 0.82, -0.28, 0.48], 80));
    assert_eq!(tracker.profiles.len(), 3);

    // Window 1 sees voice_b return after a gap: should consolidate onto canonical S2, not spawn S4.
    let mut prof1 = HashMap::new();
    prof1.insert(SpeakerId(1), constant_profile(&[-0.59f32, 0.81, -0.29, 0.49], 70));
    let bg1 = constant_profile(&bg_frame, 70);
    let w1 = [seg(60_000, 64_000, 1, "Speaker B returns")];
    let map1 = tracker.reconcile(&w0, &w1, &prof1, &bg1, Some((50_000, 60_000)));
    assert_eq!(map1[&SpeakerId(1)], SpeakerId(2));
    assert_eq!(tracker.profiles.len(), 3);
  }
}
