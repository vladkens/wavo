// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::config::Config;
use super::cpu::{KvCache, LayerKv, Rows};
use crate::error::Result;
use crate::gguf::Gguf;
use crate::gpu::{
  Buffer, Channels, Epilogue, G4AttendArgs, G4RmsAddArgs, Gpu, Groups, Linear as GpuLinear, Pass,
  RmsNormArgs,
};
use crate::transformer::parallel;

pub(super) struct LayerPos {
  pub(super) li: usize,
  pub(super) rows: usize,
  pub(super) pos: usize,
  pub(super) kv_base: usize,
}

pub(super) struct RowsSpan {
  pub(super) rows: usize,
  pub(super) pos: usize,
  pub(super) kv_base: usize,
}

pub(super) struct GpuLayer {
  pub(super) hd: usize,
  pub(super) sliding: bool,
  pub(super) attn_norm: Channels,
  pub(super) q: GpuLinear,
  pub(super) q_norm: Buffer,
  pub(super) kv: LayerKv<GpuLinear, Buffer>,
  pub(super) o: GpuLinear,
  pub(super) post_attn_norm: Channels,
  pub(super) ffn_norm: Channels,
  pub(super) gate: GpuLinear,
  pub(super) up: GpuLinear,
  pub(super) down: GpuLinear,
  pub(super) post_ffw_norm: Channels,
  pub(super) inp_gate: GpuLinear,
  pub(super) proj: GpuLinear,
  pub(super) post_norm: Channels,
  pub(super) out_scale: f32,
}

pub(crate) struct GpuModel {
  pub(super) cfg: Config,
  pub(super) layers: Vec<GpuLayer>,
  pub(super) norm: Channels,
  pub(super) embed: GpuLinear,
  pub(super) ple_model_proj: GpuLinear,
  pub(super) ple_tok: Rows,
  pub(super) ple_norm: Channels,
  rope_freqs: Vec<f32>,
  /// Reusable KV caches, activations, bind groups and PLE scratch, grown on demand.
  cache: std::sync::Mutex<Option<GpuCache>>,
  /// Reusable per-lane KV caches and buffers for the batched decode, grown on demand.
  pub(super) batch: std::sync::Mutex<Option<BatchCache>>,
}

/// The state one translation keeps between its prompt and its decode steps, and across calls
/// while they fit: every cue otherwise reallocates 15 layers of KV cache and re-uploads the RoPE
/// tables, and the bind groups cache saves rebinding each dispatch.
pub(crate) struct GpuCache {
  pub buffers: GpuBuffers,
  pub pre_groups: Groups,
  pub step_groups: Groups,
  /// The per-layer token embedding rows of the token(s) being run, `rows * layers * ple_dim`.
  pub ple: Vec<f32>,
}

/// Reusable activation scratch, RoPE tables and constants shared by single-cue and batched runs.
pub(super) struct GpuScratch {
  pub(super) rows: usize,
  pub(super) cols: usize,
  pub(super) x: Buffer,
  pub(super) y: Buffer,
  pub(super) scratch: Buffer,
  pub(super) q: Buffer,
  pub(super) k: Buffer,
  pub(super) v: Buffer,
  pub(super) att: Buffer,
  pub(super) out: Buffer,
  pub(super) h: Buffer,
  pub(super) f: Buffer,
  pub(super) act: Buffer,
  pub(super) ple_ctx: Buffer,
  pub(super) ple_tok: Buffer,
  pub(super) ple: Buffer,
  pub(super) ple_gate: Buffer,
  pub(super) ple_act: Buffer,
  pub(super) zeros: Buffer,
  pub(super) ones: Buffer,
  pub(super) rope_swa: Buffer,
  pub(super) rope_full: Buffer,
}

/// Single-cue GPU state: activation scratch, one dense K/V cache, and the logits buffer.
pub(crate) struct GpuBuffers {
  scratch: GpuScratch,
  kv: Vec<KvCache<Buffer>>,
  pub logits: Buffer,
}

/// Per-lane KV caches and small buffers for a batched decode, grown on demand and kept across
/// calls: each lane attends its own F16-packed cache, so one weight read serves every lane.
pub(super) struct BatchCache {
  pub(super) lanes: usize,
  pub(super) rows: usize,
  pub(super) cols: usize,
  /// Activation buffers shared by the lanes.
  pub(super) scratch: GpuScratch,
  /// Dense F16-packed K/V caches for owned layers, `[lane][cols]` positions each: lane `l`'s
  /// cache starts at row `l * cols`, so one dispatch packs or attends every lane.
  pub(super) lanes_kv: Vec<KvCache<Buffer>>,
  /// Staging buffer for copying a shared prefix from one lane's K/V slice into another's without
  /// aliasing source and destination in `copy_buffer_to_buffer` (rejected by `wgpu`).
  pub(super) copy_tmp: Buffer,
  /// Every lane's logits, `[lane][embed.width()]`.
  pub(super) logits: Buffer,
  /// The lanes' current token ids (as u32 bits), their positions, the argmax results and their
  /// readback.
  pub(super) ids: Buffer,
  pub(super) pos: Buffer,
  pub(super) out_ids: Buffer,
  pub(super) read: Buffer,
  /// CPU scratch: the PLE rows of the batch, `lanes * layers * ple_dim`.
  pub(super) ple: Vec<f32>,
  /// CPU scratch: token id bits and position bits uploaded on refill and step passes.
  pub(super) bits: Vec<f32>,
  pub(super) pos_bits: Vec<f32>,
  pub(super) pre_groups: Groups,
  pub(super) step_groups: Groups,
}

impl GpuModel {
  pub fn load(gpu: &Gpu, g: &Gguf, cfg: Config) -> Result<Self> {
    let (d, heads, kv_heads) = (cfg.d, cfg.heads, cfg.kv_heads);
    let channels = |name: &str| {
      let w = g.tensor(name, &[d])?.to_f32()?;
      gpu.channels(&w, &vec![0.0; d])
    };
    let layer = |i: usize| {
      let w = |n: &str, dims: &[usize]| g.tensor(&format!("blk.{i}.{n}"), dims);
      let hd = cfg.hd(i);
      let ffn = cfg.ffn[i];
      let q_dim = heads * hd;
      let kv_dim = kv_heads * hd;
      let kv = if cfg.is_shared(i) {
        LayerKv::Shared { slot: cfg.kv_source(i) }
      } else {
        LayerKv::Own {
          slot: i,
          k: gpu.linear(&[w("attn_k.weight", &[d, kv_dim])?], &[])?,
          v: gpu.linear(&[w("attn_v.weight", &[d, kv_dim])?], &[])?,
          k_norm: gpu.upload(&w("attn_k_norm.weight", &[hd])?.to_f32()?)?,
        }
      };
      Ok(GpuLayer {
        hd,
        sliding: cfg.sliding[i],
        attn_norm: channels(&format!("blk.{i}.attn_norm.weight"))?,
        q: gpu.linear(&[w("attn_q.weight", &[d, q_dim])?], &[])?,
        q_norm: gpu.upload(&w("attn_q_norm.weight", &[hd])?.to_f32()?)?,
        kv,
        o: gpu.linear(&[w("attn_output.weight", &[q_dim, d])?], &[])?,
        post_attn_norm: channels(&format!("blk.{i}.post_attention_norm.weight"))?,
        ffn_norm: channels(&format!("blk.{i}.ffn_norm.weight"))?,
        gate: gpu.linear(&[w("ffn_gate.weight", &[d, ffn])?], &[])?,
        up: gpu.linear(&[w("ffn_up.weight", &[d, ffn])?], &[])?,
        down: gpu.linear(&[w("ffn_down.weight", &[ffn, d])?], &[])?,
        post_ffw_norm: channels(&format!("blk.{i}.post_ffw_norm.weight"))?,
        inp_gate: gpu.linear(&[w("inp_gate.weight", &[d, cfg.ple_dim])?], &[])?,
        proj: gpu.linear(&[w("proj.weight", &[cfg.ple_dim, d])?], &[])?,
        post_norm: channels(&format!("blk.{i}.post_norm.weight"))?,
        out_scale: w("layer_output_scale.weight", &[1])?.to_f32()?[0],
      })
    };
    let total_ple = cfg.layers * cfg.ple_dim;
    let (layers, embed, ple_model_proj, ple_tok) = std::thread::scope(|s| {
      let layers = s.spawn(|| parallel(cfg.layers, layer));
      let embed = gpu.linear(&[g.tensor("token_embd.weight", &[d, cfg.vocab])?], &[]);
      let proj = gpu.linear(&[g.tensor("per_layer_model_proj.weight", &[d, total_ple])?], &[]);
      let tok = Rows::load(&g.tensor("per_layer_token_embd.weight", &[total_ple, cfg.vocab])?);
      Ok::<_, crate::Error>((layers.join().unwrap()?, embed?, proj?, tok?))
    })?;
    gpu.prepare_gemms();
    let norm = gpu.channels(&g.tensor("output_norm.weight", &[d])?.to_f32()?, &vec![0.0; d])?;
    let ple_norm_w = g.tensor("per_layer_proj_norm.weight", &[cfg.ple_dim])?.to_f32()?;
    let ple_norm = gpu.channels(&ple_norm_w, &vec![0.0; cfg.ple_dim])?;
    let rope_freqs = g.tensor("rope_freqs.weight", &[cfg.hd_full / 2])?.to_f32()?;
    Ok(Self {
      cfg,
      layers,
      norm,
      embed,
      ple_model_proj,
      ple_tok,
      ple_norm,
      rope_freqs,
      cache: std::sync::Mutex::new(None),
      batch: std::sync::Mutex::new(None),
    })
  }

  /// Returns the cached single-cue GPU buffers and whether the existing KV cache was retained.
  /// When the cache fits `reuse_rows` and `cols` it is kept (`true`); otherwise fresh buffers are
  /// allocated for `full_rows` and `cols` (`false`), so the caller must start at position 0.
  pub fn cache_reused(
    &self,
    gpu: &Gpu,
    reuse_rows: usize,
    full_rows: usize,
    cols: usize,
  ) -> (std::sync::MutexGuard<'_, Option<GpuCache>>, bool) {
    let mut guard = self.cache.lock().unwrap_or_else(|e| e.into_inner());
    let fits = guard
      .as_ref()
      .is_some_and(|c| c.buffers.scratch.rows >= reuse_rows && c.buffers.scratch.cols >= cols);
    if !fits {
      *guard = Some(GpuCache {
        buffers: self.alloc_buffers(gpu, full_rows, cols),
        pre_groups: Groups::new(),
        step_groups: Groups::new(),
        ple: Vec::new(),
      });
    }
    (guard, fits)
  }

  pub(super) fn alloc_scratch(&self, gpu: &Gpu, rows: usize, cols: usize) -> GpuScratch {
    let c = &self.cfg;
    let (d, heads, kv_heads) = (c.d, c.heads, c.kv_heads);
    let total_ple = c.layers * c.ple_dim;
    let max_hd = c.hd_full.max(c.hd_swa);
    let q_max = heads * max_hd;
    let kv_max = kv_heads * max_hd;
    let rope_swa = gpu.buffer(cols * c.hd_swa);
    let rope_full = gpu.buffer(cols * c.hd_full);
    gpu.write(&rope_swa, &c.rope_table(c.rope_theta_swa, c.hd_swa, cols, None));
    gpu.write(
      &rope_full,
      &c.rope_table(c.rope_theta_full, c.hd_full, cols, Some(self.rope_freqs.as_slice())),
    );
    let zeros = gpu.buffer(d.max(total_ple));
    let ones = gpu.buffer(max_hd);
    gpu.write(&ones, &vec![1.0; max_hd]);
    GpuScratch {
      rows,
      cols,
      x: gpu.buffer(rows * d),
      y: gpu.buffer(rows * d),
      scratch: gpu.buffer(rows * d),
      q: gpu.buffer(rows * q_max),
      k: gpu.buffer(rows * kv_max),
      v: gpu.buffer(rows * kv_max),
      att: gpu.buffer(rows * q_max),
      out: gpu.buffer(rows * d),
      h: gpu.buffer(rows * c.d_ff),
      f: gpu.buffer(rows * c.d_ff),
      act: gpu.buffer(rows * c.d_ff),
      ple_ctx: gpu.buffer(rows * total_ple),
      ple_tok: gpu.buffer(rows * total_ple),
      ple: gpu.buffer(rows * total_ple),
      ple_gate: gpu.buffer(rows * c.ple_dim),
      ple_act: gpu.buffer(rows * c.ple_dim),
      zeros,
      ones,
      rope_swa,
      rope_full,
    }
  }

  pub(super) fn alloc_kv(&self, gpu: &Gpu, cols: usize) -> Vec<KvCache<Buffer>> {
    let c = &self.cfg;
    (0..c.own_kv_layers())
      .map(|i| {
        // K/V are cached as F16 pairs in one word each: half the words, half the bytes.
        let n = cols * c.kv_heads * c.hd(i) / 2;
        KvCache { k: gpu.buffer(n), v: gpu.buffer(n) }
      })
      .collect()
  }

  fn alloc_buffers(&self, gpu: &Gpu, rows: usize, cols: usize) -> GpuBuffers {
    GpuBuffers {
      scratch: self.alloc_scratch(gpu, rows, cols),
      kv: self.alloc_kv(gpu, cols),
      logits: gpu.buffer(self.cfg.vocab),
    }
  }

  fn mm(p: &mut Pass, a: &Buffer, l: &GpuLinear, c: &Buffer, rows: usize, e: Epilogue) {
    if rows == 1 {
      p.gemv(a, l, c, e, 0);
    } else {
      p.gemm(a, l, c, rows, e);
    }
  }

  /// Writes the per-layer token embedding rows for `ids` into `b.scratch.ple_tok`.
  /// Keeping this 2.35B-weight table on the CPU avoids a >2 GiB GPU weight buffer.
  pub fn fill_ple_tok(&self, gpu: &Gpu, b: &GpuBuffers, ids: &[u32], scratch: &mut Vec<f32>) {
    self.fill_ple_tok_into(gpu, &b.scratch.ple_tok, ids, scratch);
  }

  pub(super) fn fill_ple_tok_into(
    &self,
    gpu: &Gpu,
    dst: &Buffer,
    ids: &[u32],
    scratch: &mut Vec<f32>,
  ) {
    let total = self.cfg.layers * self.cfg.ple_dim;
    let need = ids.len() * total;
    scratch.resize(need, 0.0);
    for (r, &id) in ids.iter().enumerate() {
      self.ple_tok.row_into(id as usize, &mut scratch[r * total..(r + 1) * total]);
    }
    gpu.write(dst, scratch);
  }

  fn record_ple(&self, p: &mut Pass, s: &GpuScratch, rows: usize) {
    let c = &self.cfg;
    let total = c.layers * c.ple_dim;
    Self::mm(p, &s.x, &self.ple_model_proj, &s.ple_ctx, rows, Epilogue::Bias);
    let eps = c.rms_eps * c.d as f32;
    p.rms_norm(
      &s.ple_ctx,
      &self.ple_norm,
      &s.ple,
      None,
      RmsNormArgs { rows: rows * c.layers, cols: c.ple_dim, eps },
    );
    p.g4_ple(
      &s.ple,
      &s.ple_tok,
      &s.ple_ctx,
      rows * total,
      ((c.ple_dim as f32).sqrt(), std::f32::consts::FRAC_1_SQRT_2),
    );
  }

  pub(super) fn record_layer(
    &self,
    p: &mut Pass,
    s: &GpuScratch,
    kv: &[KvCache<Buffer>],
    lp: LayerPos,
  ) {
    let LayerPos { li, rows, pos, kv_base } = lp;
    let c = &self.cfg;
    let l = &self.layers[li];
    let (d, hd) = (c.d, l.hd);
    let q_dim = c.heads * hd;
    let kv_dim = c.kv_heads * hd;
    let rope = if l.sliding { (&s.rope_swa, pos) } else { (&s.rope_full, pos) };

    p.rms_norm(&s.x, &l.attn_norm, &s.y, None, RmsNormArgs { rows, cols: d, eps: c.rms_eps });
    Self::mm(p, &s.y, &l.q, &s.q, rows, Epilogue::Bias);
    if let LayerKv::Own { k, v, .. } = &l.kv {
      Self::mm(p, &s.y, k, &s.k, rows, Epilogue::Bias);
      Self::mm(p, &s.y, v, &s.v, rows, Epilogue::Bias);
    }
    p.head_norm(&s.q, (&l.q_norm, 0), rows, [q_dim, 0, c.heads, hd], c.rms_eps, Some(rope));
    if let LayerKv::Own { slot, k_norm, .. } = &l.kv {
      p.head_norm(&s.k, (k_norm, 0), rows, [kv_dim, 0, c.kv_heads, hd], c.rms_eps, Some(rope));
      p.head_norm(&s.v, (&s.ones, 0), rows, [kv_dim, 0, c.kv_heads, hd], c.rms_eps, None);
      let cache = &kv[*slot];
      p.g4_pack(&s.k, &cache.k, kv_dim, rows, kv_base + pos);
      p.g4_pack(&s.v, &cache.v, kv_dim, rows, kv_base + pos);
    }
    let cache = &kv[l.kv.slot()];
    let window = if l.sliding { c.sliding_window } else { 0 };
    p.g4_attend_from(
      &s.q,
      &cache.k,
      &cache.v,
      &s.att,
      [pos, kv_base],
      G4AttendArgs { dims: [c.heads, c.kv_heads, hd], cols: s.cols, window, rows },
    );
    Self::mm(p, &s.att, &l.o, &s.out, rows, Epilogue::Bias);
    p.g4_rms_add_scale(
      &s.out,
      &l.post_attn_norm,
      &s.x,
      &s.scratch,
      G4RmsAddArgs { rows, cols: d, eps: c.rms_eps, scale: 1.0 },
    );

    let ffn = c.ffn[li];
    p.rms_norm(&s.scratch, &l.ffn_norm, &s.y, None, RmsNormArgs { rows, cols: d, eps: c.rms_eps });
    Self::mm(p, &s.y, &l.gate, &s.h, rows, Epilogue::Bias);
    Self::mm(p, &s.y, &l.up, &s.f, rows, Epilogue::Bias);
    p.g4_gelu_mul(&s.h, &s.f, &s.act, (rows, ffn), (ffn, 0));
    Self::mm(p, &s.act, &l.down, &s.out, rows, Epilogue::Bias);
    p.g4_rms_add_scale(
      &s.out,
      &l.post_ffw_norm,
      &s.scratch,
      &s.y,
      G4RmsAddArgs { rows, cols: d, eps: c.rms_eps, scale: 1.0 },
    );

    Self::mm(p, &s.y, &l.inp_gate, &s.ple_gate, rows, Epilogue::Bias);
    let total = c.layers * c.ple_dim;
    p.g4_gelu_mul(&s.ple_gate, &s.ple_ctx, &s.ple_act, (rows, c.ple_dim), (total, li * c.ple_dim));
    Self::mm(p, &s.ple_act, &l.proj, &s.out, rows, Epilogue::Bias);
    p.g4_rms_add_scale(
      &s.out,
      &l.post_norm,
      &s.y,
      &s.x,
      G4RmsAddArgs { rows, cols: d, eps: c.rms_eps, scale: l.out_scale },
    );
  }

  /// Records the prompt rows `ids[i..i + rows]` at positions `pos..` into `kv`, leaving the
  /// residual stream in `s.x` (no logits).
  pub(super) fn record_rows_kv(
    &self,
    p: &mut Pass,
    s: &GpuScratch,
    kv: &[KvCache<Buffer>],
    (ids, i): (&Buffer, usize),
    span: RowsSpan,
  ) {
    let RowsSpan { rows, pos, kv_base } = span;
    let c = &self.cfg;
    p.embed_rows(&self.embed, &s.zeros, (&s.x, 0), (ids, i), rows, 0);
    p.scale2(&s.x, &s.scratch, rows * c.d, (c.d as f32).sqrt(), 0.0);
    self.record_ple(p, s, rows);
    p.layers_range(self.layers.len(), |p, li| {
      self.record_layer(p, s, kv, LayerPos { li, rows, pos, kv_base });
      &s.x
    });
  }

  /// Records the prompt rows `ids[i..i + rows]` at positions `pos..`, leaving the residual stream
  /// in `b.scratch.x` (no logits).
  pub fn record_rows(
    &self,
    p: &mut Pass,
    b: &GpuBuffers,
    (ids, i): (&Buffer, usize),
    rows: usize,
    pos: usize,
  ) {
    self.record_rows_kv(p, &b.scratch, &b.kv, (ids, i), RowsSpan { rows, pos, kv_base: 0 });
  }

  /// Records one token `ids[i]` at position `pos`, its logits into `b.logits`.
  pub fn record_step(&self, p: &mut Pass, b: &GpuBuffers, token: (&Buffer, usize), pos: usize) {
    let c = &self.cfg;
    let s = &b.scratch;
    p.embed(&self.embed, &s.zeros, &s.x, token, 0);
    p.scale2(&s.x, &s.scratch, c.d, (c.d as f32).sqrt(), 0.0);
    self.record_ple(p, s, 1);
    for li in 0..c.layers {
      self.record_layer(p, s, &b.kv, LayerPos { li, rows: 1, pos, kv_base: 0 });
    }
    p.rms_norm(&s.x, &self.norm, &s.y, None, RmsNormArgs { rows: 1, cols: c.d, eps: c.rms_eps });
    // Greedy decode argmaxes the logits, and the softcap is strictly monotonic: skip it.
    p.gemv(&s.y, &self.embed, &b.logits, Epilogue::Bias, 0);
  }
}
