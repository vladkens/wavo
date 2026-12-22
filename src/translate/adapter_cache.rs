// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

#![allow(dead_code)]

use std::sync::Arc;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct AdapterKey {
  pub base_model: String,
  pub adapter_digest: String,
  pub direction: String,
  pub show_scope: String,
}

#[derive(Debug)]
pub(crate) struct AdapterHandle {
  pub key: AdapterKey,
  pub payload_bytes: usize,
}

#[derive(Debug)]
struct CacheEntry {
  handle: Arc<AdapterHandle>,
  last_used: u64,
  stale: bool,
}

pub(crate) struct AdapterCache {
  max_bytes: usize,
  used_bytes: usize,
  clock: u64,
  entries: Vec<CacheEntry>,
}

impl AdapterCache {
  pub(crate) fn new(max_bytes: usize) -> Self {
    Self { max_bytes, used_bytes: 0, clock: 0, entries: Vec::new() }
  }

  pub(crate) fn get_or_load<F>(
    &mut self,
    key: AdapterKey,
    payload_bytes: usize,
    load: F,
  ) -> Result<Arc<AdapterHandle>, String>
  where
    F: FnOnce() -> Result<AdapterHandle, String>,
  {
    if key.base_model.is_empty() {
      return Err("adapter base_model must not be empty".into());
    }
    if key.adapter_digest.is_empty() {
      return Err("adapter adapter_digest must not be empty".into());
    }
    if key.direction.is_empty() {
      return Err("adapter direction must not be empty".into());
    }
    if payload_bytes > self.max_bytes {
      return Err(format!(
        "adapter payload ({payload_bytes} bytes) exceeds cache budget ({} bytes)",
        self.max_bytes
      ));
    }

    self.reclaim_unheld_stale();

    if let Some(pos) = self.entries.iter().position(|e| !e.stale && e.handle.key == key) {
      if self.entries[pos].handle.payload_bytes != payload_bytes {
        return Err("adapter cache entry payload_bytes mismatch".into());
      }
      self.clock += 1;
      self.entries[pos].last_used = self.clock;
      return Ok(Arc::clone(&self.entries[pos].handle));
    }

    self.evict_unheld_until_fit(payload_bytes)?;
    if payload_bytes > self.max_bytes.saturating_sub(self.used_bytes) {
      return Err("adapter cache budget pinned by active leases".into());
    }

    let loaded = load()?;
    if loaded.key != key {
      return Err("adapter loader returned mismatched key".into());
    }
    if loaded.payload_bytes != payload_bytes {
      return Err("adapter loader returned mismatched payload_bytes".into());
    }

    self.clock += 1;
    let handle = Arc::new(loaded);
    self.entries.push(CacheEntry {
      handle: Arc::clone(&handle),
      last_used: self.clock,
      stale: false,
    });
    self.used_bytes += payload_bytes;
    Ok(handle)
  }

  pub(crate) fn invalidate_show(&mut self, show_scope: &str) {
    for entry in &mut self.entries {
      if entry.handle.key.show_scope == show_scope {
        // Unheld entries are reclaimed below; held leases stay alive but are never returned again.
        entry.stale = true;
      }
    }
    self.reclaim_unheld_stale();
  }

  pub(crate) fn used_bytes(&self) -> usize {
    self.used_bytes
  }

  pub(crate) fn len(&self) -> usize {
    self.entries.iter().filter(|e| !e.stale).count()
  }

  fn reclaim_unheld_stale(&mut self) {
    let mut i = 0;
    while i < self.entries.len() {
      let entry = &self.entries[i];
      if entry.stale && Arc::strong_count(&entry.handle) == 1 {
        self.used_bytes -= entry.handle.payload_bytes;
        self.entries.swap_remove(i);
      } else {
        i += 1;
      }
    }
  }

  fn evict_unheld_until_fit(&mut self, needed: usize) -> Result<(), String> {
    loop {
      if needed <= self.max_bytes.saturating_sub(self.used_bytes) {
        return Ok(());
      }
      // Find oldest unheld entry (stale or not) that can be evicted.
      let mut victim: Option<(usize, u64)> = None;
      for (idx, entry) in self.entries.iter().enumerate() {
        if Arc::strong_count(&entry.handle) == 1 {
          match victim {
            Some((_, age)) if entry.last_used >= age => {}
            _ => victim = Some((idx, entry.last_used)),
          }
        }
      }
      let Some((idx, _)) = victim else {
        return Err("adapter cache budget pinned by active leases".into());
      };
      let removed = self.entries.swap_remove(idx);
      self.used_bytes -= removed.handle.payload_bytes;
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn key(model: &str, digest: &str, dir: &str, show: &str) -> AdapterKey {
    AdapterKey {
      base_model: model.to_owned(),
      adapter_digest: digest.to_owned(),
      direction: dir.to_owned(),
      show_scope: show.to_owned(),
    }
  }

  fn handle(k: AdapterKey, bytes: usize) -> AdapterHandle {
    AdapterHandle { key: k, payload_bytes: bytes }
  }

  #[test]
  fn reuse_ab_none_a() {
    let mut cache = AdapterCache::new(100);
    let ka = key("m", "da", "en-ru", "s1");
    let kb = key("m", "db", "en-ru", "s1");

    let a1 = cache.get_or_load(ka.clone(), 40, || Ok(handle(ka.clone(), 40))).unwrap();
    let b1 = cache.get_or_load(kb.clone(), 40, || Ok(handle(kb.clone(), 40))).unwrap();
    assert_eq!(cache.used_bytes(), 80);
    assert_eq!(cache.len(), 2);

    // Drop caller leases (none held by caller); cache should retain both.
    drop(a1);
    drop(b1);
    assert_eq!(cache.used_bytes(), 80);
    assert_eq!(cache.len(), 2);

    // A must be reused (cache hit), not reloaded.
    let mut loaded_a = false;
    let a2 = cache
      .get_or_load(ka.clone(), 40, || {
        loaded_a = true;
        Ok(handle(ka.clone(), 40))
      })
      .unwrap();
    assert!(!loaded_a, "A should be reused from cache");
    assert_eq!(a2.key, ka);
    assert_eq!(cache.used_bytes(), 80);
    assert_eq!(cache.len(), 2);
  }

  #[test]
  fn active_lease_protects_pinned_entry_during_eviction() {
    let mut cache = AdapterCache::new(100);
    let ka = key("m", "da", "en-ru", "s1");
    let kb = key("m", "db", "en-ru", "s1");
    let kc = key("m", "dc", "en-ru", "s1");

    let a = cache.get_or_load(ka.clone(), 60, || Ok(handle(ka.clone(), 60))).unwrap();
    let b = cache.get_or_load(kb.clone(), 40, || Ok(handle(kb.clone(), 40))).unwrap();
    assert_eq!(cache.used_bytes(), 100);

    // Drop our lease on b; cache remains sole owner of b, while a (60 bytes) is still held.
    drop(b);
    let err = cache.get_or_load(kc.clone(), 60, || Ok(handle(kc.clone(), 60))).unwrap_err();
    assert_eq!(err, "adapter cache budget pinned by active leases");
    // A 40-byte entry fits once unheld b is evicted; a stays pinned and valid.
    let c = cache.get_or_load(kc.clone(), 40, || Ok(handle(kc.clone(), 40))).unwrap();

    assert_eq!(a.key.adapter_digest, "da");
    assert_eq!(c.key.adapter_digest, "dc");
    assert_eq!(Arc::strong_count(&a), 2); // us + cache
    assert_eq!(cache.used_bytes(), 100);
  }

  #[test]
  fn active_lease_pins_budget_when_all_held() {
    let mut cache = AdapterCache::new(100);
    let ka = key("m", "da", "en-ru", "s1");
    let kb = key("m", "db", "en-ru", "s1");
    let kc = key("m", "dc", "en-ru", "s1");

    let _a = cache.get_or_load(ka.clone(), 60, || Ok(handle(ka.clone(), 60))).unwrap();
    let _b = cache.get_or_load(kb.clone(), 40, || Ok(handle(kb.clone(), 40))).unwrap();
    // Both held by test.
    let err = cache.get_or_load(kc.clone(), 60, || Ok(handle(kc.clone(), 60))).unwrap_err();
    assert_eq!(err, "adapter cache budget pinned by active leases");
    assert_eq!(cache.used_bytes(), 100);
  }

  #[test]
  fn invalidate_show_removes_unheld_and_blocks_held_reentry() {
    let mut cache = AdapterCache::new(200);
    let k_show = key("m", "da", "en-ru", "show-x");
    let k_other = key("m", "db", "en-ru", "show-y");

    let held = cache.get_or_load(k_show.clone(), 50, || Ok(handle(k_show.clone(), 50))).unwrap();
    let _other =
      cache.get_or_load(k_other.clone(), 50, || Ok(handle(k_other.clone(), 50))).unwrap();
    assert_eq!(cache.len(), 2);

    // Drop our ref to other so it's unheld; keep held.
    // (we didn't bind _other as usable but it exists; actually _other is held)
    // Make other unheld:
    // We need to restructure: keep only `held`.
    drop(_other);

    cache.invalidate_show("show-x");
    // held entry for show-x is stale but still pinned (we hold it).
    assert_eq!(Arc::strong_count(&held), 2); // us + cache (stale-but-pinned)
    assert_eq!(held.key.show_scope, "show-x");
    // other belongs to show-y, so it stays cached.
    assert_eq!(cache.len(), 1);
    assert!(cache.used_bytes() <= 200);
    // show-x must not be returned from cache.
    let mut reloaded = false;
    // Drop our held lease, then it should be reclaimable and reload.
    drop(held);
    // After drop, cache still has stale entry; next operation reclaims it.
    let fresh = cache
      .get_or_load(k_show.clone(), 50, || {
        reloaded = true;
        Ok(handle(k_show.clone(), 50))
      })
      .unwrap();
    assert!(reloaded, "invalidated entry must not re-enter cache");
    assert_eq!(fresh.key.show_scope, "show-x");
  }

  #[test]
  fn invalidate_show_unheld_removed() {
    let mut cache = AdapterCache::new(100);
    let ka = key("m", "da", "en-ru", "show-x");
    cache.get_or_load(ka.clone(), 30, || Ok(handle(ka.clone(), 30))).unwrap();
    assert_eq!(cache.used_bytes(), 30);
    cache.invalidate_show("show-x");
    assert_eq!(cache.used_bytes(), 0);
    assert_eq!(cache.len(), 0);
  }

  #[test]
  fn reject_mismatched_key() {
    let mut cache = AdapterCache::new(100);
    let ka = key("m", "da", "en-ru", "s1");
    let wrong = key("m", "WRONG", "en-ru", "s1");
    let err = cache.get_or_load(ka.clone(), 10, || Ok(handle(wrong, 10))).unwrap_err();
    assert!(err.contains("mismatched key"));
    assert_eq!(cache.len(), 0);
    assert_eq!(cache.used_bytes(), 0);
  }

  #[test]
  fn reject_mismatched_payload_bytes() {
    let mut cache = AdapterCache::new(100);
    let ka = key("m", "da", "en-ru", "s1");
    let err = cache.get_or_load(ka.clone(), 10, || Ok(handle(ka.clone(), 999))).unwrap_err();
    assert!(err.contains("mismatched payload_bytes"));
    assert_eq!(cache.len(), 0);
  }

  #[test]
  fn reject_empty_fields() {
    let mut cache = AdapterCache::new(100);
    let e1 = cache
      .get_or_load(key("", "d", "en-ru", "s"), 1, || Ok(handle(key("", "d", "en-ru", "s"), 1)))
      .unwrap_err();
    assert!(e1.contains("base_model"));
    let e2 = cache
      .get_or_load(key("m", "", "en-ru", "s"), 1, || Ok(handle(key("m", "", "en-ru", "s"), 1)))
      .unwrap_err();
    assert!(e2.contains("adapter_digest"));
    let e3 = cache
      .get_or_load(key("m", "d", "", "s"), 1, || Ok(handle(key("m", "d", "", "s"), 1)))
      .unwrap_err();
    assert!(e3.contains("direction"));
  }

  #[test]
  fn reject_over_budget_single_entry() {
    let mut cache = AdapterCache::new(100);
    let ka = key("m", "da", "en-ru", "s1");
    let err = cache.get_or_load(ka.clone(), 101, || Ok(handle(ka.clone(), 101))).unwrap_err();
    assert!(err.contains("exceeds cache budget"));
  }

  #[test]
  fn alternation_1000_keeps_budget() {
    // Two entries that together fit but force alternation eviction.
    let mut cache = AdapterCache::new(64);
    let ka = key("m", "da", "en-ru", "s1");
    let kb = key("m", "db", "en-ru", "s1");
    let mut loads = 0usize;
    for i in 0..1000 {
      let (k, bytes) = if i % 2 == 0 { (ka.clone(), 40usize) } else { (kb.clone(), 40usize) };
      let _h = cache
        .get_or_load(k.clone(), bytes, || {
          loads += 1;
          Ok(handle(k.clone(), bytes))
        })
        .unwrap();
      assert!(cache.used_bytes() <= 64, "budget exceeded at iter {i}: {}", cache.used_bytes());
    }
    // Each iteration drops the handle, so cache holds at most 1 entry at a time (40 bytes)
    // but may transiently have had 2; final state is bounded.
    assert!(cache.used_bytes() <= 64);
    assert!(loads >= 1000, "every iteration should reload since previous was evicted or dropped");
    // zero growth: entries vec should not grow unbounded
    assert!(cache.len() <= 2);
  }

  #[test]
  fn hy_mt_qkvo_f32_reference_size() {
    // Hy-MT r16 qkvo f32 adapter reference size (26 MiB).
    let bytes = 27_262_976usize;
    let mut cache = AdapterCache::new(bytes);
    let ka = key("hy-mt3-1.8b", "sha256:deadbeef", "zh-en", "show-1");
    let h = cache.get_or_load(ka.clone(), bytes, || Ok(handle(ka.clone(), bytes))).unwrap();
    assert_eq!(h.payload_bytes, bytes);
    assert_eq!(cache.used_bytes(), bytes);
    assert_eq!(cache.len(), 1);

    // A second same-size adapter does not fit while first is unheld? it fits only after evict.
    drop(h);
    let kb = key("hy-mt3-1.8b", "sha256:cafebabe", "en-zh", "show-1");
    let h2 = cache.get_or_load(kb.clone(), bytes, || Ok(handle(kb.clone(), bytes))).unwrap();
    assert_eq!(cache.used_bytes(), bytes);
    assert_eq!(h2.key.adapter_digest, "sha256:cafebabe");
  }
}
