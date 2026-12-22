// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
#![allow(dead_code)]

use std::collections::HashSet;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SamplerConfig {
  pub temperature: f32,
  pub top_k: usize,
  pub top_p: f32,
  pub repetition_penalty: f32,
  pub seed: u64,
}

impl Default for SamplerConfig {
  fn default() -> Self {
    Self { temperature: 0.0, top_k: 0, top_p: 1.0, repetition_penalty: 1.0, seed: 0 }
  }
}

impl SamplerConfig {
  pub fn validate(&self) -> Result<(), String> {
    if !self.temperature.is_finite() || self.temperature < 0.0 {
      return Err(format!("temperature must be finite and >= 0.0, got {}", self.temperature));
    }
    if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
      return Err(format!("top_p must be finite and in (0.0, 1.0], got {}", self.top_p));
    }
    if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
      return Err(format!(
        "repetition_penalty must be finite and > 0.0, got {}",
        self.repetition_penalty
      ));
    }
    Ok(())
  }
}

#[derive(Debug, Clone)]
pub(crate) struct SeededRng(u64);

impl SeededRng {
  pub fn new(seed: u64) -> Self {
    // SplitMix64 uses a non-zero state; seed 0 is a valid, deterministic state.
    Self(seed)
  }

  pub fn next_u64(&mut self) -> u64 {
    self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = self.0;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
  }

  pub fn next_f32_unit(&mut self) -> f32 {
    // Use the top 24 bits for a uniform float in [0.0, 1.0).
    let bits = (self.next_u64() >> 40) as u32;
    (bits as f32) / ((1u32 << 24) as f32)
  }
}

#[derive(Debug, Clone)]
pub(crate) struct Sampler {
  cfg: SamplerConfig,
  rng: SeededRng,
}

impl Sampler {
  pub fn new(cfg: SamplerConfig) -> Result<Self, String> {
    cfg.validate()?;
    Ok(Self { rng: SeededRng::new(cfg.seed), cfg })
  }

  pub fn sample(&mut self, logits: &[f32], prior_tokens: &[u32]) -> Result<u32, String> {
    if logits.is_empty() {
      return Err("logits must not be empty".to_string());
    }

    let greedy = self.cfg.temperature == 0.0;
    let penalty = self.cfg.repetition_penalty;
    let needs_penalty = penalty != 1.0 && !prior_tokens.is_empty();

    // Greedy without repetition penalty: avoid allocation and scan logits directly.
    if greedy && !needs_penalty {
      return Ok(argmax_lowest_tie(logits));
    }

    let mut scores: Vec<f32> = logits.to_vec();
    if needs_penalty {
      apply_repetition_penalty(&mut scores, prior_tokens, penalty);
    }

    if greedy {
      return Ok(argmax_lowest_tie(&scores));
    }

    let temperature = self.cfg.temperature;
    for s in &mut scores {
      *s = finite_or_neg_inf(*s) / temperature;
    }

    let mut candidates: Vec<usize> = (0..scores.len()).collect();
    if self.cfg.top_k > 0 && self.cfg.top_k < candidates.len() {
      candidates.sort_by(|&a, &b| cmp_desc_then_id(scores[a], a as u32, scores[b], b as u32));
      candidates.truncate(self.cfg.top_k);
    }

    let mut probs = softmax_f64(&scores, &candidates);
    if probs.is_empty() {
      return Ok(argmax_lowest_tie(&scores));
    }

    if self.cfg.top_p < 1.0 {
      probs = apply_top_p(probs, self.cfg.top_p);
      if probs.is_empty() {
        return Ok(argmax_lowest_tie(&scores));
      }
    }

    let total: f64 = probs.iter().map(|(_, p)| *p).sum();
    if !total.is_finite() || total <= 0.0 {
      return Ok(argmax_lowest_tie(&scores));
    }

    let draw = (self.rng.next_f32_unit() as f64) * total;
    let mut cumulative = 0.0f64;
    for (id, p) in &probs {
      cumulative += *p;
      if draw < cumulative {
        return Ok(*id);
      }
    }
    Ok(probs.last().map(|(id, _)| *id).unwrap_or_else(|| argmax_lowest_tie(&scores)))
  }
}

fn finite_or_neg_inf(v: f32) -> f32 {
  if v.is_finite() { v } else { f32::NEG_INFINITY }
}

fn argmax_lowest_tie(logits: &[f32]) -> u32 {
  let mut best_id: u32 = 0;
  let mut best_val = finite_or_neg_inf(logits[0]);
  for (i, &v) in logits.iter().enumerate().skip(1) {
    let v = finite_or_neg_inf(v);
    if v > best_val {
      best_val = v;
      best_id = i as u32;
    }
    // ties keep the lower token ID (current best)
  }
  best_id
}

fn apply_repetition_penalty(scores: &mut [f32], prior_tokens: &[u32], penalty: f32) {
  let mut seen: HashSet<u32> = HashSet::new();
  for &tok in prior_tokens {
    let idx = tok as usize;
    if idx >= scores.len() || !seen.insert(tok) {
      continue;
    }
    let v = scores[idx];
    if !v.is_finite() {
      continue;
    }
    scores[idx] = if v > 0.0 { v / penalty } else { v * penalty };
  }
}

fn cmp_desc_then_id(a_logit: f32, a_id: u32, b_logit: f32, b_id: u32) -> std::cmp::Ordering {
  let a = finite_or_neg_inf(a_logit);
  let b = finite_or_neg_inf(b_logit);
  match b.partial_cmp(&a).unwrap_or(std::cmp::Ordering::Equal) {
    std::cmp::Ordering::Equal => a_id.cmp(&b_id),
    other => other,
  }
}

fn softmax_f64(scores: &[f32], candidates: &[usize]) -> Vec<(u32, f64)> {
  let mut max_v = f64::NEG_INFINITY;
  for &idx in candidates {
    let v = finite_or_neg_inf(scores[idx]) as f64;
    if v > max_v {
      max_v = v;
    }
  }
  if !max_v.is_finite() {
    return Vec::new();
  }
  let mut out = Vec::with_capacity(candidates.len());
  let mut sum = 0.0f64;
  for &idx in candidates {
    let v = finite_or_neg_inf(scores[idx]) as f64;
    let p = (v - max_v).exp();
    if p.is_finite() && p > 0.0 {
      sum += p;
      out.push((idx as u32, p));
    }
  }
  if !sum.is_finite() || sum <= 0.0 {
    return Vec::new();
  }
  for (_, p) in &mut out {
    *p /= sum;
  }
  out
}

fn apply_top_p(mut probs: Vec<(u32, f64)>, top_p: f32) -> Vec<(u32, f64)> {
  probs.sort_by(|a, b| match b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal) {
    std::cmp::Ordering::Equal => a.0.cmp(&b.0),
    other => other,
  });
  let mut kept: Vec<(u32, f64)> = Vec::new();
  let mut cum = 0.0f64;
  let threshold = top_p as f64;
  for (id, p) in probs.into_iter() {
    cum += p;
    kept.push((id, p));
    if cum >= threshold {
      break;
    }
  }
  let sum: f64 = kept.iter().map(|(_, p)| *p).sum();
  if !sum.is_finite() || sum <= 0.0 {
    return Vec::new();
  }
  for (_, p) in &mut kept {
    *p /= sum;
  }
  kept
}

#[cfg(test)]
mod tests {
  use super::*;

  fn cfg(
    temperature: f32,
    top_k: usize,
    top_p: f32,
    repetition_penalty: f32,
    seed: u64,
  ) -> SamplerConfig {
    SamplerConfig { temperature, top_k, top_p, repetition_penalty, seed }
  }

  #[test]
  fn default_is_exact_greedy() {
    let d = SamplerConfig::default();
    assert_eq!(d.temperature, 0.0);
    assert_eq!(d.top_k, 0);
    assert_eq!(d.top_p, 1.0);
    assert_eq!(d.repetition_penalty, 1.0);
    assert_eq!(d.seed, 0);
    d.validate().unwrap();
  }

  #[test]
  fn greedy_identity_picks_max() {
    let mut s = Sampler::new(SamplerConfig::default()).unwrap();
    let logits = [0.1, -2.0, 3.5, 3.4];
    assert_eq!(s.sample(&logits, &[]).unwrap(), 2);
  }

  #[test]
  fn greedy_lowest_id_tie_breaking() {
    let mut s = Sampler::new(SamplerConfig::default()).unwrap();
    let logits = [1.0, 5.0, 5.0, 5.0, 4.0];
    assert_eq!(s.sample(&logits, &[]).unwrap(), 1);
  }

  #[test]
  fn greedy_handles_nan_and_inf() {
    let mut s = Sampler::new(SamplerConfig::default()).unwrap();
    let logits = [f32::NAN, f32::NEG_INFINITY, 0.5, f32::NAN];
    assert_eq!(s.sample(&logits, &[]).unwrap(), 2);
  }

  #[test]
  fn greedy_all_non_finite_returns_lowest_id() {
    let mut s = Sampler::new(SamplerConfig::default()).unwrap();
    let logits = [f32::NAN, f32::NEG_INFINITY, f32::INFINITY];
    // INFINITY is treated as NEG_INFINITY by finite_or_neg_inf, so all tie at -inf -> lowest id 0.
    // But note: INFINITY is not finite, so it becomes NEG_INFINITY; result is lowest-id tie among
    // all -inf.
    assert_eq!(s.sample(&logits, &[]).unwrap(), 0);
  }

  #[test]
  fn validate_rejects_bad_config() {
    assert!(cfg(f32::NAN, 0, 1.0, 1.0, 0).validate().is_err());
    assert!(cfg(f32::INFINITY, 0, 1.0, 1.0, 0).validate().is_err());
    assert!(cfg(-0.1, 0, 1.0, 1.0, 0).validate().is_err());
    assert!(cfg(0.0, 0, 0.0, 1.0, 0).validate().is_err());
    assert!(cfg(0.0, 0, -0.5, 1.0, 0).validate().is_err());
    assert!(cfg(0.0, 0, 1.5, 1.0, 0).validate().is_err());
    assert!(cfg(0.0, 0, f32::NAN, 1.0, 0).validate().is_err());
    assert!(cfg(0.0, 0, 1.0, 0.0, 0).validate().is_err());
    assert!(cfg(0.0, 0, 1.0, -1.0, 0).validate().is_err());
    assert!(cfg(0.0, 0, 1.0, f32::NAN, 0).validate().is_err());
    assert!(Sampler::new(cfg(-1.0, 0, 1.0, 1.0, 0)).is_err());
  }

  #[test]
  fn sample_rejects_empty_logits() {
    let mut s = Sampler::new(SamplerConfig::default()).unwrap();
    let err = s.sample(&[], &[]).unwrap_err();
    assert!(err.contains("empty"));
  }

  #[test]
  fn signed_repetition_penalty_positive_and_negative() {
    // Without penalty, token 0 would win. With penalty, token 1 should win.
    let logits = [4.0, 3.0, -1.0];
    let mut plain = Sampler::new(SamplerConfig::default()).unwrap();
    assert_eq!(plain.sample(&logits, &[]).unwrap(), 0);

    let mut penalized = Sampler::new(cfg(0.0, 0, 1.0, 2.0, 0)).unwrap();
    // token 0: 4.0 / 2.0 = 2.0, token 1: 3.0, token 2: -1.0
    assert_eq!(penalized.sample(&logits, &[0]).unwrap(), 1);

    // Negative logit becomes more negative when penalized.
    let logits_neg = [-1.0, -2.0];
    let mut p2 = Sampler::new(cfg(0.0, 0, 1.0, 2.0, 0)).unwrap();
    // token 0: -1.0 * 2.0 = -2.0, token 1: -2.0 => tie, lowest id wins => 0
    assert_eq!(p2.sample(&logits_neg, &[0]).unwrap(), 0);
    let mut p3 = Sampler::new(cfg(0.0, 0, 1.0, 3.0, 0)).unwrap();
    // token 0: -1.0 * 3.0 = -3.0, token 1: -2.0 => token 1 wins
    assert_eq!(p3.sample(&logits_neg, &[0]).unwrap(), 1);
  }

  #[test]
  fn repetition_penalty_ignores_out_of_range_and_duplicates() {
    let logits = [2.0, 1.0];
    let mut s = Sampler::new(cfg(0.0, 0, 1.0, 2.0, 0)).unwrap();
    // token 99 out of range ignored; duplicate 0 should only penalize once.
    assert_eq!(s.sample(&logits, &[99, 0, 0, 99]).unwrap(), 0);
    // 2.0/2.0 = 1.0 vs 1.0 => tie broken to lowest id 0.
  }

  #[test]
  fn extreme_logits_do_not_nan() {
    let mut s = Sampler::new(cfg(1.0, 0, 1.0, 1.0, 42)).unwrap();
    let logits = [1e30f32, -1e30f32, 0.0];
    let got = s.sample(&logits, &[]).unwrap();
    assert!(got < 3);
    // With extreme values, softmax should put all mass on the max.
    assert_eq!(got, 0);
  }

  #[test]
  fn top_k_limits_candidates() {
    // With top_k=1, sampling should always pick the max logit regardless of seed.
    for seed in 0..20u64 {
      let mut s = Sampler::new(cfg(1.0, 1, 1.0, 1.0, seed)).unwrap();
      let logits = [0.0, 10.0, 5.0, 1.0];
      assert_eq!(s.sample(&logits, &[]).unwrap(), 1, "seed {seed}");
    }
  }

  #[test]
  fn top_p_nucleus_keeps_minimal_prefix() {
    // Construct logits where token 0 dominates.
    let mut s = Sampler::new(cfg(1.0, 0, 0.5, 1.0, 123)).unwrap();
    let logits = [10.0, 0.0, 0.0, 0.0];
    // token 0 should get ~all probability; top_p 0.5 keeps it as the minimal prefix.
    for _ in 0..10 {
      assert_eq!(s.sample(&logits, &[]).unwrap(), 0);
    }
  }

  #[test]
  fn top_p_renormalizes() {
    // Two close tokens; with a small top_p that includes only the top one after sorting,
    // we should always sample that top one.
    let mut s = Sampler::new(cfg(1.0, 0, 0.01, 1.0, 7)).unwrap();
    let logits = [1.0, 0.9, -5.0];
    for _ in 0..20 {
      let got = s.sample(&logits, &[]).unwrap();
      assert_eq!(got, 0);
    }
  }

  #[test]
  fn seed_replay_determinism() {
    let logits = [0.0, 0.0, 0.0, 0.0, 0.0];
    let mut a = Sampler::new(cfg(1.0, 0, 1.0, 1.0, 999)).unwrap();
    let mut b = Sampler::new(cfg(1.0, 0, 1.0, 1.0, 999)).unwrap();
    let seq_a: Vec<u32> = (0..32).map(|_| a.sample(&logits, &[]).unwrap()).collect();
    let seq_b: Vec<u32> = (0..32).map(|_| b.sample(&logits, &[]).unwrap()).collect();
    assert_eq!(seq_a, seq_b);
    // With uniform logits and 32 draws over 5 tokens, we should see some variety.
    let unique: HashSet<u32> = seq_a.iter().copied().collect();
    assert!(unique.len() > 1, "expected some variety, got {seq_a:?}");
  }

  #[test]
  fn independent_session_isolation() {
    let logits = [0.0, 0.0, 0.0, 0.0];
    let mut a = Sampler::new(cfg(1.0, 0, 1.0, 1.0, 1)).unwrap();
    let mut b = Sampler::new(cfg(1.0, 0, 1.0, 1.0, 2)).unwrap();
    let seq_a: Vec<u32> = (0..32).map(|_| a.sample(&logits, &[]).unwrap()).collect();
    let seq_b: Vec<u32> = (0..32).map(|_| b.sample(&logits, &[]).unwrap()).collect();
    // Different seeds should produce different sequences (overwhelmingly likely).
    assert_ne!(seq_a, seq_b);
    // Advancing one sampler does not affect the other.
    let mut a2 = Sampler::new(cfg(1.0, 0, 1.0, 1.0, 1)).unwrap();
    let _ = a2.sample(&logits, &[]).unwrap(); // advance once
    let mut b2 = Sampler::new(cfg(1.0, 0, 1.0, 1.0, 2)).unwrap();
    let seq_b2: Vec<u32> = (0..32).map(|_| b2.sample(&logits, &[]).unwrap()).collect();
    assert_eq!(seq_b, seq_b2);
  }

  #[test]
  fn temperature_scaling_changes_distribution() {
    // Low temperature should concentrate on max; we test greedily via near-zero temp behavior
    // by using temperature 0.0 (already tested) and also ensure temperature>0 path runs.
    let logits = [0.0, 2.0, 1.0];
    let mut hot = Sampler::new(cfg(10.0, 0, 1.0, 1.0, 42)).unwrap();
    let seq: Vec<u32> = (0..64).map(|_| hot.sample(&logits, &[]).unwrap()).collect();
    let unique: HashSet<u32> = seq.iter().copied().collect();
    // High temperature should make distribution flatter.
    assert!(unique.contains(&0) || unique.contains(&2));
    assert!(unique.contains(&1));
  }

  #[test]
  fn top_k_and_top_p_combined() {
    // top_k keeps top 2, top_p then may narrow further.
    let logits = [0.0, 5.0, 4.9, -10.0];
    for seed in 0..20u64 {
      let mut s = Sampler::new(cfg(0.8, 2, 0.99, 1.0, seed)).unwrap();
      let got = s.sample(&logits, &[]).unwrap();
      assert!(got == 1 || got == 2, "seed {seed} got {got}");
    }
  }

  #[test]
  fn sampler_is_deterministic_given_same_state() {
    let logits = [1.0, 2.0, 3.0, 4.0];
    let mut s = Sampler::new(cfg(0.7, 0, 0.9, 1.2, 12345)).unwrap();
    let a = s.sample(&logits, &[3, 3, 1]).unwrap();
    // Recreate same sampler and same call => same result.
    let mut s2 = Sampler::new(cfg(0.7, 0, 0.9, 1.2, 12345)).unwrap();
    let b = s2.sample(&logits, &[3, 3, 1]).unwrap();
    assert_eq!(a, b);
  }
}
