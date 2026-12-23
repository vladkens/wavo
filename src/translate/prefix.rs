// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Exact common-prefix KV reuse bookkeeping for consecutive translation sessions.

#![allow(dead_code)]

/// Identity of a KV prefix that may be shared between translation sessions.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct PrefixKey {
  pub(crate) model_id: String,
  pub(crate) adapter_digest: Option<String>,
  pub(crate) template_id: String,
  pub(crate) source_lang: Option<String>,
  pub(crate) target_lang: String,
  pub(crate) backend: String,
  pub(crate) precision: String,
  pub(crate) client_scope: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct KvBudget {
  pub(crate) layers: usize,
  pub(crate) max_tokens: usize,
  pub(crate) kv_heads: usize,
  pub(crate) head_dim: usize,
  pub(crate) element_bytes: usize,
}

impl KvBudget {
  pub fn bytes_for(&self, tokens: usize) -> usize {
    self.checked_bytes_for(tokens).unwrap_or(usize::MAX)
  }

  pub fn max_bytes(&self) -> usize {
    self.bytes_for(self.max_tokens)
  }

  pub fn fits(&self, tokens: usize) -> bool {
    tokens <= self.max_tokens && self.checked_bytes_for(tokens).is_some()
  }

  fn checked_bytes_for(&self, tokens: usize) -> Option<usize> {
    if self.layers == 0
      || tokens == 0
      || self.kv_heads == 0
      || self.head_dim == 0
      || self.element_bytes == 0
    {
      return Some(0);
    }

    self
      .layers
      .checked_mul(tokens)?
      .checked_mul(self.kv_heads)?
      .checked_mul(self.head_dim)?
      .checked_mul(self.element_bytes)?
      .checked_mul(2)
  }
}

pub(crate) fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
  a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct PrefixReusePlan {
  pub reuse_tokens: usize,
  pub prefill_from: usize,
  pub truncate_to: usize,
}

pub(crate) struct SessionPrefix {
  key: Option<PrefixKey>,
  tokens: Vec<u32>,
  valid_len: usize,
  budget: KvBudget,
}

impl SessionPrefix {
  pub(crate) fn new(budget: KvBudget) -> Self {
    Self { key: None, tokens: Vec::new(), valid_len: 0, budget }
  }

  pub(crate) fn plan(&self, key: &PrefixKey, prompt: &[u32]) -> PrefixReusePlan {
    if self.key.as_ref() != Some(key)
      || key.client_scope.is_empty()
      || !self.budget.fits(prompt.len())
    {
      return PrefixReusePlan::default();
    }

    let lcp = common_prefix_len(&self.tokens[..self.valid_len], prompt);
    // The final position's logits must be computed from the current prompt.
    let reuse_tokens = lcp.min(prompt.len().saturating_sub(1));

    PrefixReusePlan { reuse_tokens, prefill_from: reuse_tokens, truncate_to: reuse_tokens }
  }

  pub(crate) fn commit(&mut self, key: PrefixKey, prompt: &[u32]) {
    if key.client_scope.is_empty() || !self.budget.fits(prompt.len()) {
      self.clear();
      return;
    }

    self.key = Some(key);
    self.tokens.clear();
    self.tokens.extend_from_slice(prompt);
    self.valid_len = prompt.len();
  }

  pub(crate) fn rollback(&mut self, to_len: usize) {
    let to_len = to_len.min(self.valid_len).min(self.tokens.len());
    self.valid_len = to_len;
    self.tokens.truncate(to_len);
  }

  pub(crate) fn clear(&mut self) {
    self.key = None;
    self.tokens.clear();
    self.valid_len = 0;
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn key() -> PrefixKey {
    PrefixKey {
      model_id: "wavo-translate".into(),
      adapter_digest: None,
      template_id: "chat".into(),
      source_lang: Some("en".into()),
      target_lang: "de".into(),
      backend: "cpu".into(),
      precision: "f16".into(),
      client_scope: "client-a".into(),
    }
  }

  fn budget(max_tokens: usize) -> KvBudget {
    KvBudget { layers: 4, max_tokens, kv_heads: 2, head_dim: 8, element_bytes: 2 }
  }

  fn reuse(tokens: usize) -> PrefixReusePlan {
    PrefixReusePlan { reuse_tokens: tokens, prefill_from: tokens, truncate_to: tokens }
  }

  fn assert_no_reuse(plan: PrefixReusePlan) {
    assert_eq!(plan, PrefixReusePlan::default());
  }

  #[test]
  fn common_prefix_len_stops_at_first_difference() {
    assert_eq!(common_prefix_len(&[], &[1, 2]), 0);
    assert_eq!(common_prefix_len(&[1, 2, 3], &[1, 2, 4]), 2);
    assert_eq!(common_prefix_len(&[1, 2], &[1, 2, 3]), 2);
    assert_eq!(common_prefix_len(&[9], &[8]), 0);
  }

  #[test]
  fn moving_turn_window_reuses_the_stable_prefix() {
    let mut session = SessionPrefix::new(budget(64));
    let k = key();
    let turns: [&[u32]; 5] = [
      &[1, 2],
      &[1, 2, 3, 4],
      &[1, 2, 3, 4, 5],
      &[1, 2, 3, 4, 5, 6, 7],
      &[1, 2, 3, 4, 5, 6, 7, 8, 9],
    ];
    let expected = [0, 2, 4, 5, 7];

    for (turn, want) in turns.into_iter().zip(expected) {
      assert_eq!(session.plan(&k, turn), reuse(want));
      session.commit(k.clone(), turn);
    }
  }

  #[test]
  fn glossary_edit_truncates_at_exact_divergence() {
    let mut session = SessionPrefix::new(budget(32));
    let k = key();

    session.commit(k.clone(), &[11, 12, 13, 14, 15, 16, 17, 18]);

    assert_eq!(session.plan(&k, &[11, 12, 13, 99, 15, 16, 17, 18, 19]), reuse(3));
  }

  #[test]
  fn split_bpe_token_stops_reuse_at_the_split() {
    let mut session = SessionPrefix::new(budget(16));
    let k = key();

    session.commit(k.clone(), &[100, 200, 300, 400]);

    assert_eq!(session.plan(&k, &[100, 20, 0, 300, 400]), reuse(1));
  }

  #[test]
  fn key_mismatch_on_any_shared_dimension_disables_reuse() {
    let base = key();
    let prompt = [1, 2, 3, 4];
    let mut session = SessionPrefix::new(budget(8));
    session.commit(base.clone(), &prompt);

    let variants = [
      PrefixKey { adapter_digest: Some("adapter".into()), ..base.clone() },
      PrefixKey { source_lang: Some("fr".into()), ..base.clone() },
      PrefixKey { target_lang: "es".into(), ..base.clone() },
      PrefixKey { backend: "gpu".into(), ..base.clone() },
      PrefixKey { precision: "q8".into(), ..base.clone() },
      PrefixKey { client_scope: "client-b".into(), ..base.clone() },
    ];

    for variant in variants {
      assert_no_reuse(session.plan(&variant, &[1, 2, 3, 4, 5]));
    }
  }

  #[test]
  fn empty_client_scope_disables_and_invalidates_reuse() {
    let mut session = SessionPrefix::new(budget(8));
    let shared = key();
    session.commit(shared.clone(), &[1, 2, 3]);

    let mut private = shared.clone();
    private.client_scope.clear();
    session.commit(private.clone(), &[4, 5, 6]);

    assert_no_reuse(session.plan(&private, &[4, 5, 6]));
    assert_no_reuse(session.plan(&shared, &[1, 2, 3]));
  }

  #[test]
  fn identical_prompt_recomputes_the_final_token() {
    let mut session = SessionPrefix::new(budget(8));
    let k = key();

    session.commit(k.clone(), &[7, 8, 9, 10]);
    assert_eq!(session.plan(&k, &[7, 8, 9, 10]), reuse(3));

    session.commit(k.clone(), &[7]);
    assert_no_reuse(session.plan(&k, &[7]));
  }

  #[test]
  fn budget_counts_k_and_v_and_rejects_overflow() {
    let b = budget(8);
    assert_eq!(b.bytes_for(3), 2 * 4 * 3 * 2 * 8 * 2);
    assert_eq!(b.max_bytes(), b.bytes_for(8));
    assert!(b.fits(8));
    assert!(!b.fits(9));

    let huge = KvBudget {
      layers: usize::MAX,
      max_tokens: usize::MAX,
      kv_heads: 2,
      head_dim: 2,
      element_bytes: 2,
    };
    assert_eq!(huge.bytes_for(1), usize::MAX);
    assert!(!huge.fits(1));
  }

  #[test]
  fn prompt_past_the_budget_is_neither_reused_nor_committed() {
    let mut session = SessionPrefix::new(budget(4));
    let k = key();

    session.commit(k.clone(), &[1, 2, 3]);
    assert_eq!(session.plan(&k, &[1, 2, 3, 4]), reuse(3));

    session.commit(k.clone(), &[1, 2, 3, 4, 5]);
    assert_no_reuse(session.plan(&k, &[1, 2, 3, 4]));
  }

  #[test]
  fn two_to_five_turn_windows_reuse_the_stable_prefix() {
    for turns in 2..=5usize {
      let mut session = SessionPrefix::new(budget(64));
      let k = key();
      let mut prompt: Vec<u32> = Vec::new();
      for turn in 0..turns {
        prompt.extend([turn as u32 + 10, turn as u32 + 20]);
        // Everything but the final token is shared with the previous turn.
        let want = prompt.len() - 2;
        assert_eq!(session.plan(&k, &prompt), reuse(want), "{turns} turns, turn {turn}");
        session.commit(k.clone(), &prompt);
      }
    }
  }

  #[test]
  fn eos_in_the_prompt_is_just_another_token() {
    let mut session = SessionPrefix::new(budget(16));
    let k = key();
    let eos = 2u32;

    session.commit(k.clone(), &[1, 5, 6, eos]);
    // An identical prompt recomputes the final EOS position from its own token.
    assert_eq!(session.plan(&k, &[1, 5, 6, eos]), reuse(3));
    // A prompt continuing past EOS reuses through EOS, which is part of its own prefix.
    assert_eq!(session.plan(&k, &[1, 5, 6, eos, 9, 10]), reuse(4));
  }

  #[test]
  fn cancelled_run_rolls_back_to_the_common_prefix() {
    let mut session = SessionPrefix::new(budget(16));
    let k = key();
    session.commit(k.clone(), &[1, 2, 3, 4, 5]);

    let plan = session.plan(&k, &[1, 2, 3, 8, 9]);
    assert_eq!(plan, reuse(3));
    // The run was cancelled: drop the rows it would have written.
    session.rollback(plan.truncate_to);

    // The next prompt is measured against the surviving prefix, never the cancelled suffix.
    assert_eq!(session.plan(&k, &[1, 2, 3, 4, 5, 6]), reuse(3));
    assert_eq!(session.plan(&k, &[1, 2, 9]), reuse(2));
  }

  #[test]
  fn prefill_saving_is_the_reused_prefix() {
    let mut session = SessionPrefix::new(budget(32));
    let k = key();
    session.commit(k.clone(), &[1, 2, 3, 4, 5, 6]);

    let prompt = [1, 2, 3, 4, 9, 7, 8];
    let plan = session.plan(&k, &prompt);
    assert_eq!(plan, reuse(4));
    // The final token is always computed, so only the rest can be saved.
    assert_eq!((prompt.len() - 1) - plan.prefill_from, 2);
  }

  #[test]
  fn rollback_and_clear_drop_invalid_suffixes() {
    let mut session = SessionPrefix::new(budget(8));
    let k = key();
    session.commit(k.clone(), &[1, 2, 3, 4, 5]);

    session.rollback(3);
    assert_eq!(session.plan(&k, &[1, 2, 3, 4, 5]), reuse(3));

    session.rollback(usize::MAX);
    assert_eq!(session.plan(&k, &[1, 2, 3, 4, 5]), reuse(3));

    session.rollback(0);
    assert_no_reuse(session.plan(&k, &[1, 2, 3, 4, 5]));

    session.commit(k.clone(), &[1, 2, 3]);
    assert_eq!(session.plan(&k, &[1, 2, 3, 4]), reuse(3));

    session.clear();
    assert_no_reuse(session.plan(&k, &[1, 2, 3, 4]));
  }
}
