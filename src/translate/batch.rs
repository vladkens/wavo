// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Independent cue-batching lane planning and KV memory admission.
//!
//! [`plan_batches`] packs independent translation requests into batches whose
//! prompts share one padded prefill matrix: shorter prompts are left-padded so
//! every lane's first real token sits at position `0`. A batch is admitted only
//! when its worst-case KV cache fits both the context window and the KV budget;
//! otherwise the planner shrinks it (`4 -> 2 -> 1`) before giving up.

#![allow(dead_code)]

/// Batch sizes the runtime kernels are compiled for.
pub(crate) const ALLOWED_BATCH_SIZES: &[usize] = &[1, 2, 4];

/// One independent lane's prefill request.
#[derive(Debug, Clone)]
pub(crate) struct LaneRequest {
  /// Stable lane identity, used to break ties when packing.
  pub ordinal: usize,
  /// Prompt tokens fed to the decoder.
  pub prompt_tokens: Vec<u32>,
  /// Upper bound on tokens this lane may generate.
  pub max_new_tokens: usize,
  /// Tokens that stop the lane when sampled.
  pub eos_tokens: Vec<u32>,
}

impl LaneRequest {
  /// Total sequence length this lane can occupy: prompt plus generation cap.
  pub fn max_total_len(&self) -> usize {
    self.prompt_tokens.len().saturating_add(self.max_new_tokens)
  }
}

/// Per-lane decode state carried across batch steps.
#[derive(Debug, Clone)]
pub(crate) struct LaneState {
  /// Lane identity, matching its [`LaneRequest::ordinal`].
  pub ordinal: usize,
  /// Tokens accepted so far, in order; never includes EOS or post-EOS tokens.
  pub generated: Vec<u32>,
  /// Whether the lane hit EOS or its generation cap.
  pub stopped: bool,
  /// Valid tokens in the lane, prompt included.
  pub valid_len: usize,
  /// Highest position index the lane occupies (0-based, `0` when empty).
  pub max_pos: usize,
}

impl LaneState {
  /// Starts a lane whose prompt holds `prompt_len` tokens.
  pub fn new(ordinal: usize, prompt_len: usize) -> Self {
    Self {
      ordinal,
      generated: Vec::new(),
      stopped: false,
      valid_len: prompt_len,
      max_pos: prompt_len.saturating_sub(1),
    }
  }

  /// Accepts `token` unless the lane already stopped, `token` is EOS, or the
  /// lane already generated `max_new` tokens. EOS and cap exhaustion stop the
  /// lane without appending the rejected token.
  pub fn push_token(&mut self, token: u32, eos: &[u32], max_new: usize) {
    if self.stopped {
      return;
    }
    if eos.contains(&token) || self.generated.len() >= max_new {
      self.stopped = true;
      return;
    }
    self.generated.push(token);
    self.valid_len = self.valid_len.saturating_add(1);
    self.max_pos = self.valid_len.saturating_sub(1);
    if self.generated.len() >= max_new {
      self.stopped = true;
    }
  }
}

/// One admitted batch: the lanes it holds and their padded prefill layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BatchPlan {
  /// Lanes admitted to this batch: one of [`ALLOWED_BATCH_SIZES`].
  pub batch_size: usize,
  /// Indices into the `requests` slice, in packing order.
  pub lanes: Vec<usize>,
  /// Longest prompt in the batch; every mask row has this width.
  pub max_prompt_len: usize,
  /// Longest prompt-plus-generation length in the batch.
  pub max_total_len: usize,
  /// Row-major `[batch_size][max_prompt_len]`: `false` for left padding.
  pub attention_mask: Vec<bool>,
  /// Row-major `[batch_size][max_prompt_len]`: `0` for padding, then `0..` per lane.
  pub position_ids: Vec<usize>,
  /// Worst-case KV cache for this batch, in bytes.
  pub estimated_kv_bytes: usize,
}

impl BatchPlan {
  /// The attention mask of row `row`.
  ///
  /// # Panics
  ///
  /// Panics when `row >= batch_size`.
  pub fn mask_row(&self, row: usize) -> &[bool] {
    let start = row * self.max_prompt_len;
    &self.attention_mask[start..start + self.max_prompt_len]
  }

  /// The position ids of row `row`.
  ///
  /// # Panics
  ///
  /// Panics when `row >= batch_size`.
  pub fn position_row(&self, row: usize) -> &[usize] {
    let start = row * self.max_prompt_len;
    &self.position_ids[start..start + self.max_prompt_len]
  }
}

/// Why a candidate batch was rejected; the first two shrink, the rest are final.
enum Reject {
  /// A lane's worst-case length exceeds the context window.
  Context { need: usize, limit: usize },
  /// The batch's KV estimate exceeds the budget.
  Budget { need: usize, budget: usize },
  /// The KV estimate does not fit in `usize`.
  Overflow,
}

/// `batch_size * 2 * max_total_len * kv_per_token_per_lane`, where the caller
/// folds `layers * kv_heads * head_dim * element_bytes` into `kv_per_token_per_lane`.
fn estimate_kv_bytes(
  batch_size: usize,
  max_total_len: usize,
  kv_per_token_per_lane: usize,
) -> Option<usize> {
  batch_size.checked_mul(2)?.checked_mul(max_total_len)?.checked_mul(kv_per_token_per_lane)
}

fn build_plan(
  requests: &[LaneRequest],
  lanes: &[usize],
  max_ctx: usize,
  kv_budget_bytes: usize,
  kv_per_token_per_lane: usize,
) -> Result<BatchPlan, Reject> {
  let batch_size = lanes.len();
  let max_prompt_len = lanes.iter().map(|&i| requests[i].prompt_tokens.len()).max().unwrap_or(0);
  let max_total_len = lanes.iter().map(|&i| requests[i].max_total_len()).max().unwrap_or(0);
  if max_total_len > max_ctx {
    return Err(Reject::Context { need: max_total_len, limit: max_ctx });
  }
  let estimated_kv_bytes =
    estimate_kv_bytes(batch_size, max_total_len, kv_per_token_per_lane).ok_or(Reject::Overflow)?;
  if estimated_kv_bytes > kv_budget_bytes {
    return Err(Reject::Budget { need: estimated_kv_bytes, budget: kv_budget_bytes });
  }

  let width = batch_size.saturating_mul(max_prompt_len);
  let mut attention_mask = Vec::with_capacity(width);
  let mut position_ids = Vec::with_capacity(width);
  for &idx in lanes {
    let prompt_len = requests[idx].prompt_tokens.len();
    let pad = max_prompt_len - prompt_len;
    for col in 0..max_prompt_len {
      let real = col >= pad;
      attention_mask.push(real);
      position_ids.push(if real { col - pad } else { 0 });
    }
  }
  Ok(BatchPlan {
    batch_size,
    lanes: lanes.to_vec(),
    max_prompt_len,
    max_total_len,
    attention_mask,
    position_ids,
    estimated_kv_bytes,
  })
}

/// Largest allowed batch size not above `size` (`3` floors to `2`).
fn floor_allowed(size: usize) -> usize {
  ALLOWED_BATCH_SIZES.iter().copied().filter(|&allowed| allowed <= size).max().unwrap_or(1)
}

/// Packs `requests` into admitted batches, shortest prompts first.
///
/// `kv_per_token_per_lane` is one lane's KV bytes per cached token
/// (`layers * kv_heads * head_dim * element_bytes`), so a batch of `b` lanes at
/// `t` tokens needs `b * 2 * t * kv_per_token_per_lane` bytes.
///
/// # Errors
///
/// - `preferred_batch` is not one of [`ALLOWED_BATCH_SIZES`].
/// - A lane's prompt plus generation cap exceeds `max_ctx`.
/// - Even a single lane exceeds `kv_budget_bytes` (or its estimate overflows `usize`).
pub(crate) fn plan_batches(
  requests: &[LaneRequest],
  preferred_batch: usize,
  max_ctx: usize,
  kv_budget_bytes: usize,
  kv_per_token_per_lane: usize,
) -> Result<Vec<BatchPlan>, String> {
  if !ALLOWED_BATCH_SIZES.contains(&preferred_batch) {
    return Err(format!(
      "preferred batch size {preferred_batch} is not one of {ALLOWED_BATCH_SIZES:?}"
    ));
  }

  let mut order: Vec<usize> = (0..requests.len()).collect();
  order.sort_by_key(|&i| (requests[i].prompt_tokens.len(), requests[i].ordinal));

  let mut plans = Vec::new();
  let mut start = 0;
  while start < order.len() {
    let mut size = floor_allowed(preferred_batch.min(order.len() - start));
    loop {
      let lanes = &order[start..start + size];
      match build_plan(requests, lanes, max_ctx, kv_budget_bytes, kv_per_token_per_lane) {
        Ok(plan) => {
          plans.push(plan);
          start += size;
          break;
        }
        Err(Reject::Context { need, limit }) => {
          return Err(format!("lane needs {need} tokens but the context window holds {limit}"));
        }
        Err(Reject::Overflow) => {
          if size == 1 {
            return Err(format!(
              "KV estimate for a single lane overflows usize ({kv_per_token_per_lane} bytes/token)"
            ));
          }
          size /= 2;
        }
        Err(Reject::Budget { need, budget }) => {
          if size == 1 {
            return Err(format!("lane needs {need} KV bytes but the budget is {budget}"));
          }
          size /= 2;
        }
      }
    }
  }
  Ok(plans)
}

#[cfg(test)]
mod tests {
  use super::*;

  fn request(ordinal: usize, prompt_len: usize, max_new: usize) -> LaneRequest {
    LaneRequest {
      ordinal,
      prompt_tokens: (0..prompt_len as u32).collect(),
      max_new_tokens: max_new,
      eos_tokens: vec![9],
    }
  }

  #[test]
  fn honours_each_allowed_batch_size() {
    let reqs: Vec<_> = (0..5).map(|i| request(i, 4, 4)).collect();
    for &preferred in ALLOWED_BATCH_SIZES {
      let plans = plan_batches(&reqs, preferred, 64, usize::MAX, 1).unwrap();
      let covered: Vec<usize> = plans.iter().flat_map(|p| p.lanes.iter().copied()).collect();
      let mut sorted = covered.clone();
      sorted.sort_unstable();
      assert_eq!(sorted, (0..reqs.len()).collect::<Vec<_>>());
      for plan in &plans {
        assert!(ALLOWED_BATCH_SIZES.contains(&plan.batch_size));
        assert_eq!(plan.batch_size, plan.lanes.len());
        assert!(plan.batch_size <= preferred);
      }
    }
    assert_eq!(plan_batches(&reqs, 4, 64, usize::MAX, 1).unwrap().len(), 2);
    assert_eq!(plan_batches(&reqs, 2, 64, usize::MAX, 1).unwrap().len(), 3);
    assert_eq!(plan_batches(&reqs, 1, 64, usize::MAX, 1).unwrap().len(), 5);
  }

  #[test]
  fn rejects_unsupported_preferred_batch() {
    let reqs = [request(0, 1, 1)];
    for bad in [0, 3, 5, 8] {
      let err = plan_batches(&reqs, bad, 64, usize::MAX, 1).unwrap_err();
      assert!(err.contains("batch"), "{err}");
    }
  }

  #[test]
  fn packs_by_prompt_length_then_ordinal() {
    // lengths: idx0=10, idx1=3, idx2=5, idx3=3
    let reqs = [request(7, 10, 1), request(2, 3, 1), request(9, 5, 1), request(1, 3, 1)];
    let plans = plan_batches(&reqs, 4, 64, usize::MAX, 1).unwrap();
    assert_eq!(plans.len(), 1);
    // (3, ord 1) -> idx3, (3, ord 2) -> idx1, (5, ord 9) -> idx2, (10, ord 7) -> idx0
    assert_eq!(plans[0].lanes, vec![3, 1, 2, 0]);
  }

  #[test]
  fn left_pads_prompts_and_restarts_positions() {
    let reqs = [request(0, 3, 1), request(1, 1, 1), request(2, 2, 1), request(3, 2, 1)];
    // Sorted by (length, ordinal): idx1 (1), idx2 (2), idx3 (2), idx0 (3).
    let plans = plan_batches(&reqs, 4, 64, usize::MAX, 1).unwrap();
    assert_eq!(plans.len(), 1);
    let plan = &plans[0];
    assert_eq!(plan.lanes, vec![1, 2, 3, 0]);
    assert_eq!(plan.max_prompt_len, 3);
    assert_eq!(
      plan.attention_mask,
      vec![false, false, true, false, true, true, false, true, true, true, true, true]
    );
    assert_eq!(plan.position_ids, vec![0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 2]);
    assert_eq!(plan.mask_row(0), &[false, false, true][..]);
    assert_eq!(plan.position_row(1), &[0, 0, 1][..]);
    assert_eq!(plan.mask_row(3), &[true, true, true][..]);
    assert_eq!(plan.position_row(3), &[0, 1, 2][..]);
  }

  #[test]
  fn estimates_kv_bytes_from_geometry() {
    let (layers, kv_heads, head_dim, element_bytes) = (2, 3, 4, 2);
    let per_token = layers * kv_heads * head_dim * element_bytes; // 48
    let reqs = [request(0, 5, 5), request(1, 5, 5)]; // total length 10
    let plans = plan_batches(&reqs, 2, 64, usize::MAX, per_token).unwrap();
    assert_eq!(plans.len(), 1);
    let plan = &plans[0];
    assert_eq!(plan.max_total_len, 10);
    assert_eq!(plan.estimated_kv_bytes, 2 * 2 * layers * 10 * kv_heads * head_dim * element_bytes);
    assert_eq!(plan.estimated_kv_bytes, 1920);
  }

  #[test]
  fn shrinks_batch_to_fit_kv_budget() {
    let reqs: Vec<_> = (0..4).map(|i| request(i, 5, 5)).collect(); // total length 10
    // bytes = batch * 2 * 10 = 20 * batch
    let plans = plan_batches(&reqs, 4, 64, 40, 1).unwrap();
    assert_eq!(plans.len(), 2);
    assert!(plans.iter().all(|p| p.batch_size == 2 && p.estimated_kv_bytes == 40));

    let plans = plan_batches(&reqs, 4, 64, 20, 1).unwrap();
    assert_eq!(plans.len(), 4);
    assert!(plans.iter().all(|p| p.batch_size == 1 && p.estimated_kv_bytes == 20));

    let err = plan_batches(&reqs, 4, 64, 19, 1).unwrap_err();
    assert!(err.contains("budget"), "{err}");
  }

  #[test]
  fn shrinks_before_reporting_overflow() {
    // bytes(b) = b * 2 * 2 * kv = 4b * kv. With kv = 2^(n-4), b = 4 overflows
    // (2^n) while b = 2 fits (2^(n-1)).
    let kv = usize::MAX / 16 + 1;
    let reqs: Vec<_> = (0..4).map(|i| request(i, 1, 1)).collect(); // total length 2
    let plans = plan_batches(&reqs, 4, 64, usize::MAX, kv).unwrap();
    assert_eq!(plans.len(), 2);
    assert!(plans.iter().all(|p| p.batch_size == 2));
  }

  #[test]
  fn reports_kv_estimate_overflow() {
    let reqs = [request(0, 1, 1)]; // total length 2
    let err = plan_batches(&reqs, 1, 64, usize::MAX, usize::MAX).unwrap_err();
    assert!(err.contains("overflow"), "{err}");
  }

  #[test]
  fn rejects_lane_over_context_even_alone() {
    let reqs = [request(0, 10, 10)]; // total length 20
    let err = plan_batches(&reqs, 1, 19, usize::MAX, 1).unwrap_err();
    assert!(err.contains("context"), "{err}");
  }

  #[test]
  fn empty_input_plans_nothing() {
    assert!(plan_batches(&[], 4, 64, 0, 0).unwrap().is_empty());
  }

  #[test]
  fn eos_stops_only_its_own_lane() {
    let eos = [2u32, 3];
    let mut a = LaneState::new(0, 4);
    let mut b = LaneState::new(1, 4);
    a.push_token(2, &eos, 8);
    assert!(a.stopped);
    assert!(a.generated.is_empty());
    b.push_token(7, &eos, 8);
    assert!(!b.stopped);
    assert_eq!(b.generated, vec![7]);
    b.push_token(3, &eos, 8);
    assert!(b.stopped);
    assert_eq!(b.generated, vec![7]);
  }

  #[test]
  fn cap_exhaustion_stops_without_extra_tokens() {
    let mut lane = LaneState::new(0, 2);
    for token in [5, 6, 7] {
      lane.push_token(token, &[], 2);
    }
    assert!(lane.stopped);
    assert_eq!(lane.generated, vec![5, 6]);
    assert_eq!(lane.valid_len, 4); // prompt 2 + 2 generated
    assert_eq!(lane.max_pos, 3);
  }

  #[test]
  fn tokens_after_eos_are_ignored() {
    let mut lane = LaneState::new(3, 1);
    lane.push_token(1, &[1], 4);
    lane.push_token(2, &[1], 4);
    assert!(lane.stopped);
    assert!(lane.generated.is_empty());
    assert_eq!(lane.valid_len, 1);
    assert_eq!(lane.max_pos, 0);
  }

  #[test]
  fn zero_budget_stops_before_any_token() {
    let mut lane = LaneState::new(0, 3);
    lane.push_token(5, &[], 0);
    assert!(lane.stopped);
    assert!(lane.generated.is_empty());
    assert_eq!(lane.valid_len, 3);
  }

  #[test]
  fn lane_state_starts_at_its_prompt() {
    let empty = LaneState::new(1, 0);
    assert_eq!(empty.valid_len, 0);
    assert_eq!(empty.max_pos, 0);
    let filled = LaneState::new(1, 5);
    assert_eq!(filled.valid_len, 5);
    assert_eq!(filled.max_pos, 4);
  }
}
