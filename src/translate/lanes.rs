// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Shared batched-decode scheduling and stopping helpers for translation families.

/// Per-lane state for an active batched-decode slot. Stored as `Option<ActiveLane>` so active
/// masks and lane metadata cannot fall out of sync.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ActiveLane {
  pub item: usize,
  pub cur_tok: u32,
  pub pos: usize,
  pub limit: usize,
}

/// Builds the physical-lane active bitmask (`bit i` set iff `slots[i].is_some()`).
pub(crate) fn active_mask(slots: &[Option<ActiveLane>]) -> u32 {
  debug_assert!(slots.len() <= 32);
  slots.iter().enumerate().fold(0u32, |m, (i, s)| if s.is_some() { m | (1u32 << i) } else { m })
}

/// Validated compact-to-physical lane map for batched decode with at most 8 physical lanes.
///
/// Every entry in `lanes[..len]` is strictly less than 8 and distinct.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LaneMap {
  lanes: [u8; 8],
  len: u8,
}

impl LaneMap {
  #[cfg(test)]
  pub(crate) fn try_new(src: &[usize]) -> Option<Self> {
    if src.len() > 8 {
      return None;
    }
    let mut lanes = [0u8; 8];
    let mut seen = 0u8;
    for (i, &lane) in src.iter().enumerate() {
      if lane >= 8 {
        return None;
      }
      let bit = 1u8 << lane;
      if (seen & bit) != 0 {
        return None;
      }
      seen |= bit;
      lanes[i] = lane as u8;
    }
    Some(Self { lanes, len: src.len() as u8 })
  }

  pub(crate) fn from_slots(slots: &[Option<ActiveLane>]) -> Option<Self> {
    if slots.len() > 8 {
      return None;
    }
    let mut lanes = [0u8; 8];
    let mut len = 0usize;
    for (lane, slot) in slots.iter().enumerate() {
      if slot.is_some() {
        lanes[len] = lane as u8;
        len += 1;
      }
    }
    Some(Self { lanes, len: len as u8 })
  }

  pub(crate) fn len(self) -> usize {
    self.len as usize
  }

  pub(crate) fn is_empty(self) -> bool {
    self.len == 0
  }

  pub(crate) fn as_slice(&self) -> &[u8] {
    &self.lanes[..self.len as usize]
  }

  pub(crate) fn pack_nibbles(self) -> u32 {
    let mut map = 0u32;
    for (ci, &lane) in self.as_slice().iter().enumerate() {
      map |= (lane as u32) << (4 * ci);
    }
    map
  }

  pub(crate) fn compact_mask(self) -> u32 {
    (1u32 << self.len) - 1
  }

  pub(crate) fn physical_mask(self) -> u32 {
    self.as_slice().iter().fold(0u32, |m, &lane| m | (1u32 << lane))
  }
}

/// Dispatch layout for a batched decode pass: direct lane indexing (`lanes > 8`) or compacted
/// active rows mapped back to physical lanes (`lanes <= 8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LaneDispatch {
  Direct { lanes: usize, active_mask: u32 },
  Compact(LaneMap),
}

impl LaneDispatch {
  pub(crate) fn from_slots(slots: &[Option<ActiveLane>], compact: bool) -> Self {
    if compact {
      Self::Compact(LaneMap::from_slots(slots).expect("compact dispatch requires <= 8 lanes"))
    } else {
      Self::Direct { lanes: slots.len(), active_mask: active_mask(slots) }
    }
  }

  pub(crate) fn rows(self) -> usize {
    match self {
      Self::Direct { lanes, .. } => lanes,
      Self::Compact(map) => map.len(),
    }
  }

  pub(crate) fn step_mask(self) -> u32 {
    match self {
      Self::Direct { active_mask, .. } => active_mask,
      Self::Compact(map) => map.compact_mask(),
    }
  }

  pub(crate) fn physical_mask(self) -> u32 {
    match self {
      Self::Direct { active_mask, .. } => active_mask,
      Self::Compact(map) => map.physical_mask(),
    }
  }

  pub(crate) fn lane_map(self) -> Option<u32> {
    match self {
      Self::Direct { .. } => None,
      Self::Compact(map) => Some(map.pack_nibbles()),
    }
  }

  /// Calls `f(output_col, physical_lane)` for every active lane dispatched in this batch.
  pub(crate) fn for_each_lane(self, mut f: impl FnMut(usize, usize)) {
    match self {
      Self::Direct { lanes, active_mask } => {
        for lane in 0..lanes {
          if ((active_mask >> lane) & 1) != 0 {
            f(lane, lane);
          }
        }
      }
      Self::Compact(map) => {
        for (ci, &lane) in map.as_slice().iter().enumerate() {
          f(ci, lane as usize);
        }
      }
    }
  }
}

/// Schedules items longest-first (ties by caller index) into groups of at most `lanes` so each
/// group finishes together and wastes fewer decode steps on stopped lanes.
pub(crate) fn plan_lpt(keys: &[usize], lanes: usize) -> Vec<Vec<usize>> {
  let mut order: Vec<usize> = (0..keys.len()).collect();
  order.sort_by(|&a, &b| keys[b].cmp(&keys[a]).then(a.cmp(&b)));
  order.chunks(lanes.max(1)).map(|g| g.to_vec()).collect()
}

/// Fills empty `slots` from `queue` in order, calling `make(slot, item)` for each candidate until
/// it returns `Some(entry)`. Returns the filled slot indices.
pub(crate) fn refill_slots<T>(
  slots: &mut [Option<T>],
  queue: &mut std::collections::VecDeque<usize>,
  mut make: impl FnMut(usize, usize) -> Option<T>,
) -> Vec<usize> {
  let mut filled = Vec::new();
  for (slot, entry) in slots.iter_mut().enumerate() {
    if entry.is_some() {
      continue;
    }
    while let Some(item) = queue.pop_front() {
      if let Some(val) = make(slot, item) {
        *entry = Some(val);
        filled.push(slot);
        break;
      }
    }
  }
  filled
}

/// Returns the longest prefix shared by all `prompts`, leaving every prompt at least its final
/// token (the first decode step's input).
pub(crate) fn common_prefix_len(prompts: &[&[u32]]) -> usize {
  let Some((first, rest)) = prompts.split_first() else { return 0 };
  let mut n = first.len();
  let mut last = first.len().saturating_sub(1);
  for p in rest {
    n = n.min(p.iter().zip(first.iter().take(n)).take_while(|(a, b)| a == b).count());
    last = last.min(p.len().saturating_sub(1));
  }
  n.min(last)
}

/// Appends `token` to `out` unless it stops the lane (`is_stop`, or `out` already at `cap`).
/// Returns whether the lane should keep decoding.
pub(crate) fn accept_token(
  out: &mut Vec<u32>,
  token: u32,
  cap: usize,
  mut is_stop: impl FnMut(u32) -> bool,
) -> bool {
  if out.len() >= cap || is_stop(token) {
    return false;
  }
  out.push(token);
  out.len() < cap
}

/// Detects a repeated n-gram loop at the tail of `out`.
///
/// If any n-gram of length `p` in `min_p..=max_p` repeats `times` consecutive times at the tail,
/// returns `Some(out.len() - (times - 1) * p)` to keep the first occurrence and trim the trailing
/// duplicates.
pub(crate) fn repeat_loop_trim(
  out: &[u32],
  min_p: usize,
  max_p: usize,
  times: usize,
) -> Option<usize> {
  if times < 2 {
    return None;
  }
  // An empty n-gram repeats trivially; it is no loop.
  for p in min_p.max(1)..=max_p {
    let need = p * times;
    if out.len() < need {
      continue;
    }
    let tail = &out[out.len() - need..];
    if (1..times).all(|t| tail[t * p..(t + 1) * p] == tail[0..p]) {
      return Some(out.len() - (times - 1) * p);
    }
  }
  None
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn plan_lpt_groups_longest_first_and_preserves_tie_order() {
    assert_eq!(plan_lpt(&[10, 40, 20, 40, 5], 2), vec![vec![1, 3], vec![2, 0], vec![4]]);
    assert!(plan_lpt(&[], 4).is_empty());
  }

  #[test]
  fn common_prefix_len_keeps_last_token_per_prompt() {
    assert_eq!(common_prefix_len(&[]), 0);
    assert_eq!(common_prefix_len(&[&[1, 2, 3]]), 2);
    assert_eq!(common_prefix_len(&[&[1, 2, 3], &[1, 2, 3]]), 2);
    assert_eq!(common_prefix_len(&[&[1, 2, 3, 4], &[1, 2, 9]]), 2);
    assert_eq!(common_prefix_len(&[&[1, 2], &[1, 2, 3, 4]]), 1);
    assert_eq!(common_prefix_len(&[&[], &[1, 2]]), 0);
  }

  #[test]
  fn accept_token_stops_on_eos_or_cap() {
    let mut out = Vec::new();
    let is_stop = |t: u32| t == 9;
    assert!(accept_token(&mut out, 1, 2, &is_stop));
    assert!(!accept_token(&mut out, 2, 2, &is_stop));
    assert_eq!(out, vec![1, 2]);
    assert!(!accept_token(&mut out, 3, 2, &is_stop));
    assert_eq!(out, vec![1, 2]);

    let mut out = Vec::new();
    assert!(!accept_token(&mut out, 9, 5, &is_stop));
    assert!(out.is_empty());
  }

  #[test]
  fn repeat_loop_trim_trims_and_ignores_normal_text() {
    let t: Vec<u32> = [1, 2, 3, 4].into_iter().cycle().take(16).collect();
    assert_eq!(repeat_loop_trim(&t, 4, 12, 4), Some(4));
    let t: Vec<u32> = (10..18).cycle().take(32).collect();
    assert_eq!(repeat_loop_trim(&t, 4, 12, 4), Some(8));
    let three: Vec<u32> = [5, 6, 7, 8].into_iter().cycle().take(12).collect();
    assert_eq!(repeat_loop_trim(&three, 4, 12, 4), None);
    let normal: Vec<u32> = (0..40).collect();
    assert_eq!(repeat_loop_trim(&normal, 4, 12, 4), None);
    assert_eq!(repeat_loop_trim(&t, 4, 12, 1), None);
  }

  #[test]
  fn plan_lpt_edges_and_every_item_once() {
    // No lanes still makes one group per item.
    assert_eq!(plan_lpt(&[3, 1, 2], 0), vec![vec![0], vec![2], vec![1]]);
    assert_eq!(plan_lpt(&[7], 1), vec![vec![0]]);
    // Long cues fill first and a short odd tail forms the last group.
    assert_eq!(plan_lpt(&[1, 9, 5, 9, 3, 7], 3), vec![vec![1, 3, 5], vec![2, 4, 0]]);
    // Equal lengths keep their caller order.
    assert_eq!(plan_lpt(&[5, 5, 5], 2), vec![vec![0, 1], vec![2]]);
    // Every item appears exactly once, whatever the order.
    let keys = [4, 4, 1, 9, 4, 9, 0];
    let flat: Vec<usize> = plan_lpt(&keys, 2).into_iter().flatten().collect();
    let mut sorted = flat;
    sorted.sort_unstable();
    assert_eq!(sorted, (0..keys.len()).collect::<Vec<_>>());
  }

  #[test]
  fn common_prefix_len_edges() {
    // One prompt keeps its last token for the first decode step.
    assert_eq!(common_prefix_len(&[&[7]]), 0);
    // An empty prompt leaves no shared prefix, wherever it sits.
    assert_eq!(common_prefix_len(&[&[], &[1, 2]]), 0);
    assert_eq!(common_prefix_len(&[&[1, 2], &[]]), 0);
    // A prompt that is a prefix of another: the shorter one's last token is kept.
    assert_eq!(common_prefix_len(&[&[1, 2, 3], &[1, 2]]), 1);
    // No shared prefix at all.
    assert_eq!(common_prefix_len(&[&[1, 2, 3], &[9, 2, 3]]), 0);
    // Mixed lengths share only the common head.
    assert_eq!(common_prefix_len(&[&[1, 2, 3, 4], &[1, 2, 9], &[1, 2, 3]]), 2);
  }

  #[test]
  fn accept_token_covers_eos_cap_and_cancel() {
    let stop = |t: u32| t == 9;

    // Immediate EOS: nothing is written.
    let mut out = Vec::new();
    assert!(!accept_token(&mut out, 9, 8, stop));
    assert!(out.is_empty());

    // Cancellation mid-stream: the stop token is not kept.
    let mut out = Vec::new();
    assert!(accept_token(&mut out, 1, 8, stop));
    assert!(!accept_token(&mut out, 9, 8, stop));
    assert_eq!(out, vec![1]);

    // Cap exhaustion: the token that fills the cap stops the lane, later ones are dropped.
    let mut out = Vec::new();
    assert!(accept_token(&mut out, 1, 2, stop));
    assert!(!accept_token(&mut out, 2, 2, stop));
    assert_eq!(out, vec![1, 2]);
    assert!(!accept_token(&mut out, 3, 2, stop));
    assert_eq!(out, vec![1, 2]);

    // A zero cap accepts nothing.
    let mut out = Vec::new();
    assert!(!accept_token(&mut out, 1, 0, stop));
    assert!(out.is_empty());
  }

  #[test]
  fn repeat_loop_trim_edges() {
    // An odd leading token stays; only the repeating tail goes.
    let t: Vec<u32> = [9, 5, 6, 5, 6, 5, 6].into();
    assert_eq!(repeat_loop_trim(&t, 2, 4, 3), Some(3));
    // Only the longest period matches.
    let t: Vec<u32> = [1, 2, 3, 4, 1, 2, 3, 4].into();
    assert_eq!(repeat_loop_trim(&t, 2, 4, 2), Some(4));
    // The first occurrence is kept, the repeats trimmed.
    let t: Vec<u32> = [1, 2, 1, 2, 1, 2].into();
    assert_eq!(repeat_loop_trim(&t, 2, 2, 3), Some(2));
    // Too few tokens, no loop, or one repeat: nothing to trim.
    assert_eq!(repeat_loop_trim(&[1, 2], 2, 4, 2), None);
    assert_eq!(repeat_loop_trim(&[1, 2, 3, 4, 5], 2, 4, 2), None);
    assert_eq!(repeat_loop_trim(&[1, 2, 1, 2], 2, 2, 1), None);
    // A zero-length n-gram is no loop.
    assert_eq!(repeat_loop_trim(&[1, 2, 3], 0, 2, 2), None);
  }

  #[test]
  fn empty_lane_sets_have_no_rows() {
    let none = [None, None];
    assert_eq!(active_mask(&none), 0);
    let map = LaneMap::from_slots(&none).unwrap();
    assert!(map.is_empty());
    assert_eq!((map.len(), map.compact_mask(), map.physical_mask()), (0, 0, 0));

    let dispatch = LaneDispatch::from_slots(&none, true);
    assert_eq!((dispatch.rows(), dispatch.step_mask()), (0, 0));
    assert_eq!(dispatch.physical_mask(), 0);
    let mut seen = Vec::new();
    dispatch.for_each_lane(|c, l| seen.push((c, l)));
    assert!(seen.is_empty());

    // Direct dispatch keeps the physical width, but no lane is active.
    let direct = LaneDispatch::from_slots(&none, false);
    assert_eq!((direct.rows(), direct.step_mask()), (2, 0));
  }

  #[test]
  fn lane_map_validates_and_packs_nibbles() {
    let empty = LaneMap::try_new(&[]).unwrap();
    assert_eq!(empty.len(), 0);
    assert_eq!(empty.pack_nibbles(), 0);
    assert_eq!(empty.compact_mask(), 0);
    assert_eq!(empty.physical_mask(), 0);

    let map = LaneMap::try_new(&[0, 3, 7]).unwrap();
    assert_eq!(map.len(), 3);
    assert_eq!(map.as_slice(), &[0, 3, 7]);
    assert_eq!(map.pack_nibbles(), (3 << 4) | (7 << 8));
    assert_eq!(map.compact_mask(), 0b111);
    assert_eq!(map.physical_mask(), (1 << 0) | (1 << 3) | (1 << 7));

    assert!(LaneMap::try_new(&[0, 1, 2, 3, 4, 5, 6, 7, 8]).is_none());
    assert!(LaneMap::try_new(&[0, 8]).is_none());
    assert!(LaneMap::try_new(&[2, 2]).is_none());
  }

  #[test]
  fn lane_dispatch_tracks_slots_for_direct_and_compact() {
    let lane = |item| Some(ActiveLane { item, cur_tok: 0, pos: 0, limit: 4 });
    let slots = [lane(0), None, lane(1), None, lane(2)];
    assert_eq!(active_mask(&slots), 0b10101);

    let compact = LaneDispatch::from_slots(&slots, true);
    assert_eq!(compact.rows(), 3);
    assert_eq!(compact.step_mask(), 0b111);
    assert_eq!(compact.physical_mask(), 0b10101);
    assert_eq!(compact.lane_map(), Some((2 << 4) | (4 << 8)));
    let mut pairs = Vec::new();
    compact.for_each_lane(|col, l| pairs.push((col, l)));
    assert_eq!(pairs, vec![(0, 0), (1, 2), (2, 4)]);

    let direct = LaneDispatch::from_slots(&slots, false);
    assert_eq!(direct.rows(), 5);
    assert_eq!(direct.step_mask(), 0b10101);
    assert_eq!(direct.physical_mask(), 0b10101);
    assert_eq!(direct.lane_map(), None);
    pairs.clear();
    direct.for_each_lane(|col, l| pairs.push((col, l)));
    assert_eq!(pairs, vec![(0, 0), (2, 2), (4, 4)]);

    let nine = vec![None; 9];
    assert!(LaneMap::from_slots(&nine).is_none());
  }
}
