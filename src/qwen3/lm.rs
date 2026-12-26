// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! The Qwen3 LM on the GPU: pre-norm layers of RMS norm, grouped-query self-attention with an RMS
//! norm on each head of q and k and NeoX rotary positions, then RMS norm and a SwiGLU FFN, all
//! without biases; a final RMS norm and logits from the tied embedding. Rows of the prompt run
//! together (`record_rows`), each attending causally over the F16 cache; generated tokens one
//! per step (`record_step`), or one step of up to four independent sequences at once
//! (`record_batch_step`, each lane over its own cache).

use crate::error::{Result, bail};
use crate::gguf::Gguf;
#[cfg(test)]
use crate::gpu::Groups;
use crate::gpu::{
  AttendArgs, Buffer, Channels, Epilogue, GemvRmsArgs, Gpu, KvCacheRef, Linear, PackArgs, Pass,
  Q3bAttendArgs, Q3bPackQ8Args, Q3bQkvArgs, QkNormArgs, QkvNormPackArgs, RmsNormArgs,
  StackedLinear, StackedOut, attend_len,
};
use crate::transformer::parallel;

/// Floats of the prompt's attention scratch at most, unless a step needs more.
const PART: usize = 1 << 24;

#[derive(Clone, Copy)]
enum KvAlloc {
  F16,
  Q8,
  #[cfg(test)]
  Prefill,
}

#[derive(Clone, Copy)]
struct LayerCtx<'a> {
  cache: &'a Buffer,
  scales: Option<&'a Buffer>,
  group: usize,
  dims: [usize; 4],
}

#[derive(Clone, Copy)]
pub struct Config {
  pub d: usize,
  pub heads: usize,
  pub kv_heads: usize,
  pub hd: usize,
  pub layers: usize,
  pub d_ff: usize,
  pub eps: f32,
  /// Apply NeoX RoPE before multiplying by learned Q/K RMSNorm weights (Hunyuan Dense V1).
  pub rope_first: bool,
  /// Whether each q/k head has a learned RMS norm (`attn_q_norm`/`attn_k_norm`). Llama-family
  /// models such as Riva-Translate have none: their heads only rotate.
  pub qk_norm: bool,
}

impl Config {
  /// q's floats per row.
  pub fn q(&self) -> usize {
    self.heads * self.hd
  }

  /// K's (or V's) floats per row.
  pub fn kv(&self) -> usize {
    self.kv_heads * self.hd
  }

  /// A row of `[q | k | v]`.
  pub fn qkv(&self) -> usize {
    self.q() + 2 * self.kv()
  }

  /// Checks the shape the kernels take: heads of up to 128 (`attend`), q heads in whole groups.
  pub fn check(&self) -> Result<()> {
    if self.hd > 128
      || !self.hd.is_multiple_of(2)
      || self.kv_heads == 0
      || !self.heads.is_multiple_of(self.kv_heads)
    {
      bail!(
        "unsupported LM shape: {} heads of {}, {} K/V heads",
        self.heads,
        self.hd,
        self.kv_heads
      );
    }
    Ok(())
  }
}

pub struct Lm {
  pub cfg: Config,
  pub vocab: usize,
  layers: Vec<Layer>,
  norm: Channels,
  /// The token embedding, also the output layer unless `lm_head` is set; absent when loaded via
  /// [`load_without_embed`](Self::load_without_embed) for callers that embed on the CPU.
  embed: Option<Linear>,
  lm_head: Option<Linear>,
}

/// `qkv` is `[q | k | v]`, `up` `[up | gate]`; `heads` holds q's head norm, then k's, when the
/// model has one.
struct Layer {
  norm_attn: Channels,
  qkv: StackedLinear,
  heads: Option<Buffer>,
  out: Linear,
  norm_ffn: Channels,
  up: Linear,
  down: Linear,
}

/// Activations of up to `rows` rows (row 0 also a step's), the cache of `cols` positions and the
/// rotary table of as many.
pub struct Buffers {
  pub rows: usize,
  pub cols: usize,
  /// Independent sequences sharing the weights: 1 for one, each with its own KV cache (and
  /// logits row). `record_rows` and `record_step` use lane 0.
  pub lanes: usize,
  /// `[rows][d]`, the residual stream.
  pub x: Buffer,
  /// `[rows][d]`, scratch the layers fill from `x`.
  pub y: Buffer,
  qkv: Buffer,
  qkv_scratch: Buffer,
  /// `record_prefill`'s stacked lanes: one lane's `[q | k | v]` rows at a time, and its attention.
  stack_qkv: Buffer,
  stack_att: Buffer,
  att: Buffer,
  /// The FFN's `[up | gate]` rows, then (`f`) their SwiGLU.
  h: Buffer,
  f: Buffer,
  /// `Pass::attend_rows`' scratch, `part_len` floats.
  part: Buffer,
  part_len: usize,
  /// `[lanes][embed width]`, the LM head's rows.
  pub logits: Buffer,
  /// Zeros: the embedding's position row.
  zeros: Buffer,
  /// Per-layer contiguous KV cache (`lanes * cols * kv` u32 words per layer for F16, or half as
  /// many for per-32-element Q8_0 when `q8_scales` is `Some`).
  cache: Vec<Buffer>,
  /// Optional per-layer F16 block scales (`lanes * 2 * kv_heads * sc_pairs * cols` u32 words) for
  /// Q8_0 batched KV caches.
  q8_scales: Option<Vec<Buffer>>,
  /// Single-layer F16 prefill KV scratch (`rows * kv` u32 words) shared across all layers during
  /// `record_rows_at` when `q8_scales` is `Some`, keeping prefill flash attention untouched.
  prefill_kv: Option<Buffer>,
  /// Scratch buffer for 2-stage batched argmax (`lanes * Q35_ARGMAX_PARTS * 2` u32 words).
  pub arg_scratch: Buffer,
  rope: Buffer,
}

impl Buffers {
  /// Whether this buffer set uses per-32-element Q8_0 KV caches.
  pub fn is_q8(&self) -> bool {
    self.q8_scales.is_some()
  }
}

use crate::lanes::LaneMask;

/// One lane of a batched prefill for [`record_prefill`](Lm::record_prefill): its rows, cache
/// position, physical lane, and residual stream (in place of `Buffers::x`).
#[derive(Clone, Copy)]
pub(crate) struct PrefillLane<'a> {
  pub rows: usize,
  pub pos: usize,
  pub lane: usize,
  pub x: &'a Buffer,
}

/// Tensor names passed to [`Lm::load_with_head`].
#[derive(Clone, Copy)]
pub(crate) struct TensorNames<'a> {
  pub embed: &'a str,
  pub head: Option<&'a str>,
  pub norm: &'a str,
}

impl Lm {
  pub fn load(gpu: &Gpu, g: &Gguf, cfg: Config, vocab: usize) -> Result<Self> {
    Self::load_with(
      gpu,
      g,
      cfg,
      vocab,
      "dec.token_embd.weight",
      "dec.output_norm.weight",
      |i, n| format!("dec.blocks.{i}.{n}.weight"),
    )
  }

  /// Loads a Qwen3 LM whose tensors follow custom names (`layer(i, key)` receives `norm_attn`,
  /// `attn.q`, `attn.k`, `attn.v`, `attn.q_norm`, `attn.k_norm`, `attn.o`, `norm_ffn`, `ffn.up`,
  /// `ffn.gate`, `ffn.down`).
  pub fn load_with(
    gpu: &Gpu,
    g: &Gguf,
    cfg: Config,
    vocab: usize,
    embed_name: &str,
    norm_name: &str,
    layer_name: impl Fn(usize, &str) -> String + Sync,
  ) -> Result<Self> {
    let names = TensorNames { embed: embed_name, head: None, norm: norm_name };
    Self::load_with_head(gpu, g, cfg, vocab, names, layer_name)
  }

  /// Loads a Qwen3 LM without uploading `dec.token_embd.weight` to the GPU (for untied callers
  /// that embed prompt rows on the CPU, saving the embedding table's VRAM and upload time).
  #[cfg(test)]
  pub(crate) fn load_without_embed(gpu: &Gpu, g: &Gguf, cfg: Config, vocab: usize) -> Result<Self> {
    let names =
      TensorNames { embed: "dec.token_embd.weight", head: None, norm: "dec.output_norm.weight" };
    Self::load_inner(gpu, g, cfg, vocab, names, false, |i, n| format!("dec.blocks.{i}.{n}.weight"))
  }

  /// [`load_with`](Self::load_with) with an optional untied output head tensor name.
  pub fn load_with_head(
    gpu: &Gpu,
    g: &Gguf,
    cfg: Config,
    vocab: usize,
    names: TensorNames<'_>,
    layer_name: impl Fn(usize, &str) -> String + Sync,
  ) -> Result<Self> {
    Self::load_inner(gpu, g, cfg, vocab, names, true, layer_name)
  }

  fn load_inner(
    gpu: &Gpu,
    g: &Gguf,
    cfg: Config,
    vocab: usize,
    names: TensorNames<'_>,
    load_embed: bool,
    layer_name: impl Fn(usize, &str) -> String + Sync,
  ) -> Result<Self> {
    cfg.check()?;
    let (d, f) = (cfg.d, cfg.d_ff);
    let channels = |name: &str| gpu.channels(&g.tensor(name, &[d])?.to_f32()?, &vec![0.0; d]);
    let layer = |i: usize| {
      let w = |n: &str, dims: &[usize]| g.tensor(&layer_name(i, n), dims);
      let qkv =
        [w("attn.q", &[d, cfg.q()])?, w("attn.k", &[d, cfg.kv()])?, w("attn.v", &[d, cfg.kv()])?];
      let heads = if cfg.qk_norm {
        let norms =
          [w("attn.q_norm", &[cfg.hd])?.to_f32()?, w("attn.k_norm", &[cfg.hd])?.to_f32()?];
        Some(gpu.upload(&norms.concat())?)
      } else {
        None
      };
      Ok(Layer {
        norm_attn: channels(&layer_name(i, "norm_attn"))?,
        qkv: gpu.linear_grouped(&qkv)?,
        heads,
        out: gpu.linear(&[w("attn.o", &[cfg.q(), d])?], &[])?,
        norm_ffn: channels(&layer_name(i, "norm_ffn"))?,
        up: gpu.linear_interleaved(&w("ffn.up", &[d, f])?, &w("ffn.gate", &[d, f])?)?,
        down: gpu.linear(&[w("ffn.down", &[f, d])?], &[])?,
      })
    };
    let (layers, embed, lm_head) = std::thread::scope(|s| {
      let layers = s.spawn(|| parallel(cfg.layers, layer));
      let embed = if load_embed {
        Some(gpu.linear(&[g.tensor(names.embed, &[d, vocab])?], &[]))
      } else {
        None
      };
      let lm_head = match names.head {
        Some(name) if g.dims(name).is_ok() => {
          Some(gpu.linear(&[g.tensor(name, &[d, vocab])?], &[]))
        }
        _ => None,
      };
      let embed = embed.transpose()?;
      let lm_head = lm_head.transpose()?;
      Ok::<_, crate::Error>((layers.join().unwrap()?, embed, lm_head))
    })?;
    gpu.prepare_gemms();
    Ok(Self { layers, norm: channels(names.norm)?, embed, lm_head, vocab, cfg })
  }

  fn embed_buf(&self) -> &Linear {
    self.embed.as_ref().expect("LM was loaded without a GPU embedding table")
  }

  fn head(&self) -> &Linear {
    self.lm_head.as_ref().unwrap_or_else(|| self.embed_buf())
  }

  /// Buffers for prompts of up to `rows` rows at a time and `cols` positions, with `table` the
  /// rotary table of the positions (`rope_table`).
  pub fn buffers(&self, gpu: &Gpu, rows: usize, cols: usize, table: &[f32]) -> Buffers {
    self.alloc(gpu, [rows, cols, 1], table, KvAlloc::F16)
  }

  /// Buffers for a single causal prefill pass (no subsequent decode steps or logits): ping-pongs
  /// two KV cache buffers across layers so consecutive layers in one GPU submission avoid
  /// write-after-read stalls while saving `(layers - 2) / layers` KV memory, and shrinks
  /// decode-only buffers (`logits`, `arg_scratch`, `stack_*`) to 1 element.
  #[cfg(test)]
  pub(crate) fn prefill_buffers(
    &self,
    gpu: &Gpu,
    rows: usize,
    cols: usize,
    table: &[f32],
  ) -> Buffers {
    self.alloc(gpu, [rows, cols, 1], table, KvAlloc::Prefill)
  }

  /// Buffers for `lanes` independent sequences decoded together: activations of up to `rows` rows,
  /// one KV cache of `cols` positions per lane and `lanes` logits rows. `rows` must be at least
  /// `lanes` (a step uses one row per lane).
  #[cfg(test)]
  pub fn batch_buffers(
    &self,
    gpu: &Gpu,
    rows: usize,
    cols: usize,
    lanes: usize,
    table: &[f32],
  ) -> Buffers {
    self.alloc(gpu, [rows.max(lanes), cols, lanes.max(1)], table, KvAlloc::F16)
  }

  /// Like [`batch_buffers`](Self::batch_buffers), storing the KV cache in per-32-element Q8_0
  /// (~47% smaller VRAM and decode KV bandwidth) with a tiny shared F16 scratch for prefill.
  pub fn batch_buffers_q8(
    &self,
    gpu: &Gpu,
    rows: usize,
    cols: usize,
    lanes: usize,
    table: &[f32],
  ) -> Buffers {
    assert!(
      self.cfg.hd.is_multiple_of(32) && self.cfg.hd <= 128,
      "batch_buffers_q8 requires hd in {{32, 64, 96, 128}}, got {}",
      self.cfg.hd
    );
    self.alloc(gpu, [rows.max(lanes), cols, lanes.max(1)], table, KvAlloc::Q8)
  }

  fn alloc(
    &self,
    gpu: &Gpu,
    [rows, cols, lanes]: [usize; 3],
    table: &[f32],
    mode: KvAlloc,
  ) -> Buffers {
    let c = &self.cfg;
    let r = rows.next_multiple_of(64);
    let q8 = matches!(mode, KvAlloc::Q8);
    let decode = match mode {
      KvAlloc::F16 | KvAlloc::Q8 => true,
      #[cfg(test)]
      KvAlloc::Prefill => false,
    };
    // All rows' attention at once up to 64 MB, else in groups that fit it. When `flash_causal`
    // is active for single-pass prefill, `rows >= 16` skips `part` entirely; keep scratch only for
    // `< 16`-row fallbacks on a shared arena.
    let one_part = attend_len(cols, c.heads, c.hd);
    let part_len = if !decode && gpu.flash_causal_supports(c.heads, c.heads / c.kv_heads, c.hd) {
      rows.min(15) * one_part
    } else {
      (rows.max(lanes) * one_part).min(PART).max(lanes * one_part)
    };
    let rope = gpu.buffer(cols * c.hd);
    gpu.write(&rope, &table[..cols * c.hd]);
    // Ping-pong two KV cache buffers for single-pass prefill so consecutive layers inside an
    // 8-layer discrete-GPU submission avoid WAR/WAW stalls (`C=1` regressed jfk/55s by 4.5/22 ms
    // on RX 5700 XT; `C=2` matches `C=28` while saving ~208 MiB at 2048 positions).
    let cache_layers = if decode { c.layers } else { 2.min(c.layers) };
    let (cache, q8_scales, prefill_kv) = if q8 {
      let sc_pairs = (c.hd / 32).div_ceil(2);
      let cache = (0..cache_layers).map(|_| gpu.buffer(lanes * cols * (c.kv() / 2))).collect();
      let scales =
        (0..cache_layers).map(|_| gpu.buffer(lanes * 2 * c.kv_heads * sc_pairs * cols)).collect();
      let prefill = gpu.buffer(rows * c.kv());
      (cache, Some(scales), Some(prefill))
    } else {
      let cache = (0..cache_layers).map(|_| gpu.buffer(lanes * cols * c.kv())).collect();
      (cache, None, None)
    };
    let scratch_w = self.layers.iter().map(|l| l.qkv.scratch_width()).max().unwrap_or(0);
    let multi = lanes > 1;
    Buffers {
      rows,
      cols,
      lanes,
      x: gpu.buffer(r * c.d),
      y: gpu.buffer(r * c.d),
      qkv: gpu.buffer(r * c.qkv()),
      qkv_scratch: gpu.buffer((r * scratch_w).max(1)),
      stack_qkv: gpu.buffer(if multi { rows * c.qkv() } else { 1 }),
      stack_att: gpu.buffer(if multi { rows * c.q() } else { 1 }),
      att: gpu.buffer(r * c.q()),
      h: gpu.buffer(r * 2 * c.d_ff),
      f: gpu.buffer(r * c.d_ff),
      part: gpu.buffer(part_len),
      part_len,
      logits: gpu.buffer(if decode { lanes * self.head().width() } else { 1 }),
      zeros: gpu.buffer(if decode || self.embed.is_some() { c.d } else { 1 }),
      cache,
      q8_scales,
      prefill_kv,
      arg_scratch: gpu.buffer(if decode { lanes * crate::gpu::Q35_ARGMAX_PARTS * 2 } else { 1 }),
      rope,
    }
  }

  /// A row of [`Buffers::logits`]: the LM head's output width (the vocabulary, padded).
  pub fn logits_width(&self) -> usize {
    self.head().width()
  }

  /// Rows `ids[i..i + n]` of the embedding into rows `row..` of `b.x`.
  pub fn record_embed(
    &self,
    p: &mut Pass,
    b: &Buffers,
    (ids, i): (&Buffer, usize),
    n: usize,
    row: usize,
  ) {
    self.record_embed_into(p, b, &b.x, (ids, i), n, row);
  }

  /// Rows `ids[i..i + n]` of the embedding into rows `row..` of `x`.
  pub(crate) fn record_embed_into(
    &self,
    p: &mut Pass,
    b: &Buffers,
    x: &Buffer,
    (ids, i): (&Buffer, usize),
    n: usize,
    row: usize,
  ) {
    p.embed_rows(self.embed_buf(), &b.zeros, (x, row), (ids, i), n, 0);
  }

  /// Records the layers over the first `rows` rows of `b.x`, at positions `pos..`: their K and V
  /// go to the cache, and each row attends to the positions up to its own.
  pub fn record_rows(&self, p: &mut Pass, b: &Buffers, rows: usize, pos: usize) {
    self.record_rows_at(p, b, rows, pos, 0);
  }

  /// Copies `ts_rows` from `b.x` into `ts_x`, applies the final RMS norm into `ts_y`, projects
  /// through `head` into `ts_logits`, and writes each row's argmax over `0..classes` as float bits
  /// into `out_ids`.
  #[cfg(test)]
  pub(crate) fn record_classify(
    &self,
    p: &mut Pass,
    b: &Buffers,
    (ts_rows, ts_x, ts_y, ts_logits): (&[usize], &Buffer, &Buffer, &Buffer),
    head: &Linear,
    classes: usize,
    out_ids: &Buffer,
  ) {
    if ts_rows.is_empty() {
      return;
    }
    let c = &self.cfg;
    let mut copies: Vec<(usize, usize, usize)> = Vec::with_capacity(ts_rows.len());
    for (dst, &src) in ts_rows.iter().enumerate() {
      if let Some(last) = copies.last_mut()
        && last.0 + last.2 == src
        && last.1 + last.2 == dst
      {
        last.2 += 1;
      } else {
        copies.push((src, dst, 1));
      }
    }
    p.copy_rows(&b.x, ts_x, &copies, c.d);
    p.rms_norm(
      ts_x,
      &self.norm,
      ts_y,
      None,
      RmsNormArgs { rows: ts_rows.len(), cols: c.d, eps: c.eps },
    );
    p.gemm(ts_y, head, ts_logits, ts_rows.len(), Epilogue::Bias);
    p.argmax_rows(ts_logits, head.width(), out_ids, ts_rows.len(), classes);
  }

  /// [`record_rows`](Self::record_rows) into lane `lane`'s KV cache, for a batch's prefill.
  pub fn record_rows_at(&self, p: &mut Pass, b: &Buffers, rows: usize, pos: usize, lane: usize) {
    self.record_prefill(p, b, &[PrefillLane { rows, pos, lane, x: &b.x }]);
  }

  /// Records several lanes' [`record_rows_at`](Self::record_rows_at) in one sweep of the layers,
  /// each over its own residual stream: a batch pays one flush per layer
  /// (`Pass::layers_range`) instead of one per lane per layer. One lane is exactly its
  /// `record_rows_at`; several have their rows stacked (in chunks that fit `b.rows`) so each
  /// layer's projections and norms run once over all of them, while head norms, KV packs and
  /// attention keep each lane's own geometry. Every lane's residual stream, KV cache and numbers
  /// come out exactly as its own `record_rows_at` leaves them.
  ///
  /// `b.x` holds one lane's rows, so the caller keeps the others' residual streams and passes
  /// them in `lanes`; a lane's `x` must not be `Buffers::y`.
  pub(crate) fn record_prefill(&self, p: &mut Pass, b: &Buffers, lanes: &[PrefillLane<'_>]) {
    assert!(!lanes.is_empty(), "record_prefill needs at least one lane");
    for l in lanes {
      assert!(
        l.lane < b.lanes && l.pos + l.rows <= b.cols && l.rows <= b.rows,
        "record_rows_at: lane {} ({} lanes), pos {} + rows {} (cols {}, rows {})",
        l.lane,
        b.lanes,
        l.pos,
        l.rows,
        b.cols,
        b.rows
      );
      if b.q8_scales.is_some() {
        assert_eq!(l.pos, 0, "record_rows_at with Q8_0 KV requires pos == 0");
      }
    }
    let c = &self.cfg;
    let dims = [c.d, c.q(), c.kv(), c.qkv()];
    let group = c.heads / c.kv_heads;
    if lanes.len() == 1 {
      let lane = lanes[0];
      p.layers_range(self.layers.len(), |p, i| {
        let l = &self.layers[i];
        let cache = &b.cache[i % b.cache.len()];
        let scales = b.q8_scales.as_ref().map(|s| &s[i % s.len()]);
        let ctx = LayerCtx { cache, scales, group, dims };
        self.record_layer_at(p, b, lane, l, ctx);
        lane.x
      });
      return;
    }
    assert!(b.lanes > 1, "stacked prefill requires multi-lane buffers");
    // Several lanes: stack their rows contiguously so each layer's GEMMs run once. The rows go in
    // `b.y` (the residual stream) and the norm scratch in `b.x`, leaving every lane's own `x`
    // untouched until it is copied back. `b.rows` bounds a stack, so lanes are chunked.
    assert!(
      lanes.iter().all(|l| !std::ptr::eq(l.x, &b.y)),
      "a prefill lane's residual stream must not be `Buffers::y`"
    );
    let mut start = 0;
    while start < lanes.len() {
      let (mut end, mut total) = (start, 0);
      while end < lanes.len() && total + lanes[end].rows <= b.rows {
        total += lanes[end].rows;
        end += 1;
      }
      debug_assert!(end > start, "each lane's rows fit `b.rows`");
      let chunk = &lanes[start..end];
      let mut base = 0;
      for lane in chunk {
        p.copy_rows(lane.x, &b.y, &[(0, base, lane.rows)], dims[0]);
        base += lane.rows;
      }
      p.layers_range(self.layers.len(), |p, i| {
        let l = &self.layers[i];
        let cache = &b.cache[i];
        let scales = b.q8_scales.as_ref().map(|s| &s[i]);
        let ctx = LayerCtx { cache, scales, group, dims };
        self.record_layer_stacked(p, b, chunk, total, l, ctx);
        &b.y
      });
      let mut base = 0;
      for lane in chunk {
        p.copy_rows(&b.y, lane.x, &[(base, 0, lane.rows)], dims[0]);
        base += lane.rows;
      }
      start = end;
    }
  }

  /// One layer of [`record_prefill`](Self::record_prefill) for one lane, over `lane.x` instead
  /// of `b.x`; `dims` is `[d, q, kv, qkv]`.
  fn record_layer_at(
    &self,
    p: &mut Pass,
    b: &Buffers,
    lane: PrefillLane<'_>,
    l: &Layer,
    ctx: LayerCtx<'_>,
  ) {
    let c = &self.cfg;
    let (rows, pos, x) = (lane.rows, lane.pos, lane.x);
    let [d, _, _, stride] = ctx.dims;
    p.rms_norm(x, &l.norm_attn, &b.y, None, RmsNormArgs { rows, cols: d, eps: c.eps });
    p.gemm_stacked(
      &b.y,
      &l.qkv,
      StackedOut { dst: &b.qkv, scratch: &b.qkv_scratch, stride, rows },
      Epilogue::Bias,
    );
    self.record_attention_at(p, b, (&b.qkv, &b.att), (rows, pos, lane.lane), l.heads.as_ref(), ctx);
    p.gemm(&b.att, &l.out, x, rows, Epilogue::Residual(1.0));
    p.rms_norm(x, &l.norm_ffn, &b.y, None, RmsNormArgs { rows, cols: d, eps: c.eps });
    p.gemm(&b.y, &l.up, &b.h, rows, Epilogue::Bias);
    p.swiglu_rows_layout(&b.h, &b.f, rows, c.d_ff, true);
    p.gemm(&b.f, &l.down, x, rows, Epilogue::Residual(1.0));
  }

  /// One layer of [`record_prefill`](Self::record_prefill) over `lanes` stacked in rows
  /// `0..total` of `b.y` (the residual stream): the projections and norms run once over all rows,
  /// while each lane's head norm, KV pack, attention and Q8 pack keep their own geometry in
  /// `b.stack_qkv` / `b.stack_att`, then their attention is copied back into the stacked `b.att`.
  fn record_layer_stacked(
    &self,
    p: &mut Pass,
    b: &Buffers,
    lanes: &[PrefillLane<'_>],
    total: usize,
    l: &Layer,
    ctx: LayerCtx<'_>,
  ) {
    let c = &self.cfg;
    let [d, q, _, stride] = ctx.dims;
    p.rms_norm(&b.y, &l.norm_attn, &b.x, None, RmsNormArgs { rows: total, cols: d, eps: c.eps });
    p.gemm_stacked(
      &b.x,
      &l.qkv,
      StackedOut { dst: &b.qkv, scratch: &b.qkv_scratch, stride, rows: total },
      Epilogue::Bias,
    );
    let mut base = 0;
    for lane in lanes {
      let rows = lane.rows;
      p.copy_rows(&b.qkv, &b.stack_qkv, &[(base, 0, rows)], stride);
      self.record_attention_at(
        p,
        b,
        (&b.stack_qkv, &b.stack_att),
        (rows, lane.pos, lane.lane),
        l.heads.as_ref(),
        ctx,
      );
      p.copy_rows(&b.stack_att, &b.att, &[(0, base, rows)], q);
      base += rows;
    }
    p.gemm(&b.att, &l.out, &b.y, total, Epilogue::Residual(1.0));
    p.rms_norm(&b.y, &l.norm_ffn, &b.x, None, RmsNormArgs { rows: total, cols: d, eps: c.eps });
    p.gemm(&b.x, &l.up, &b.h, total, Epilogue::Bias);
    p.swiglu_rows_layout(&b.h, &b.f, total, c.d_ff, true);
    p.gemm(&b.f, &l.down, &b.y, total, Epilogue::Residual(1.0));
  }

  /// One lane's head norm, KV pack, attention and Q8 pack over rows `0..rows` of `qkv`, their
  /// attention into rows `0..rows` of `att`, at `pos` in lane `lane`'s cache.
  fn record_attention_at(
    &self,
    p: &mut Pass,
    b: &Buffers,
    (qkv, att): (&Buffer, &Buffer),
    (rows, pos, lane): (usize, usize, usize),
    heads: Option<&Buffer>,
    ctx: LayerCtx<'_>,
  ) {
    let LayerCtx { cache, scales, group, dims: [_, q, kv, stride] } = ctx;
    let c = &self.cfg;
    let rope = Some((&b.rope, pos));
    match (heads, rope) {
      (Some(heads), rope) => p.qk_norm_order(
        qkv,
        heads,
        rows,
        rope,
        QkNormArgs {
          dims: [stride, c.heads, c.kv_heads, c.hd],
          eps: c.eps,
          rope_first: c.rope_first,
        },
      ),
      // No learned head norm: rotate q and k in place, each over its own heads.
      (None, Some((table, pos))) => {
        p.rope_heads(qkv, rows, [stride, 0, c.heads, c.hd], (table, pos));
        p.rope_heads(qkv, rows, [stride, q, c.kv_heads, c.hd], (table, pos));
      }
      (None, None) => {}
    }
    if let (Some(scales), Some(prefill_kv)) = (scales, b.prefill_kv.as_ref()) {
      p.pack_at(qkv, (prefill_kv, 0), PackArgs { src: [q, stride], rows, d: kv, cache: [rows, 0] });
      p.attend_rows_at(
        qkv,
        (prefill_kv, 0),
        (&b.part, b.part_len),
        att,
        [rows, stride],
        AttendArgs { cache: [rows, rows], heads: [c.heads, c.hd, group] },
      );
      p.q3b_pack_q8(
        qkv,
        cache,
        scales,
        Q3bPackQ8Args {
          src: [q, stride],
          lane,
          rows,
          cache: [b.cols, 0],
          dims: [c.kv_heads, c.hd],
        },
      );
    } else {
      let kv_off = lane * b.cols * kv;
      p.pack_at(
        qkv,
        (cache, kv_off),
        PackArgs { src: [q, stride], rows, d: kv, cache: [b.cols, pos] },
      );
      p.attend_rows_at(
        qkv,
        (cache, kv_off),
        (&b.part, b.part_len),
        att,
        [rows, stride],
        AttendArgs { cache: [pos + rows, b.cols], heads: [c.heads, c.hd, group] },
      );
    }
  }

  /// Records a step on the token `ids[i]` (u32 bits) at position `pos`, its logits into
  /// `b.logits`.
  pub fn record_step(&self, p: &mut Pass, b: &Buffers, token: (&Buffer, usize), pos: usize) {
    assert_eq!(b.cache.len(), self.layers.len(), "record_step requires per-layer KV cache");
    let c = &self.cfg;
    let d = c.d;
    p.embed(self.embed_buf(), &b.zeros, &b.x, token, 0);
    for (l, cache) in self.layers.iter().zip(&b.cache) {
      p.gemv_rms_stacked(&b.x, &l.norm_attn, &l.qkv, &b.qkv, c.eps);
      match &l.heads {
        Some(heads) => p.qkv_norm_pack_order(
          &b.qkv,
          heads,
          &b.rope,
          cache,
          QkvNormPackArgs {
            dims: [c.heads, c.kv_heads, c.hd],
            eps: c.eps,
            pos_cols: [b.cols, pos],
          },
          c.rope_first,
        ),
        None => {
          p.qkv_rope_pack_order(&b.qkv, &b.rope, cache, [c.heads, c.kv_heads, c.hd], [b.cols, pos])
        }
      }
      let group = c.heads / c.kv_heads;
      p.attend(
        &b.qkv,
        cache,
        &b.part,
        &b.att,
        AttendArgs { cache: [pos + 1, b.cols], heads: [c.heads, c.hd, group] },
      );
      p.gemv(&b.att, &l.out, &b.x, Epilogue::Residual(1.0), 0);
      p.gemv_rms(&b.x, &l.norm_ffn, &l.up, &b.h, 0, GemvRmsArgs { eps: c.eps, swiglu: true });
      p.gemv(&b.h, &l.down, &b.x, Epilogue::Residual(1.0), 0);
    }
    p.rms_norm(&b.x, &self.norm, &b.y, None, RmsNormArgs { rows: 1, cols: d, eps: c.eps });
    p.gemv(&b.y, self.head(), &b.logits, Epilogue::Bias, 0);
  }

  /// Records one step of `lanes` independent sequences together: the token `tokens.0[tokens.1
  /// [lane]]` (u32 bits) of each lane at `positions[lane]`, each over its own KV cache, all
  /// through one pass of the weights. Lane `l`'s logits go to row `l` of `b.logits` (read with
  /// `Pass::argmax_at` at `l * logits_width()`). Positions must be inside `b.cols`, and each lane's
  /// cache is written at its own position only, so lanes of different lengths never touch each
  /// other's words. A lane may be kept at its last position to freeze it after it stops.
  #[cfg(test)]
  pub fn record_batch_step(
    &self,
    p: &mut Pass,
    b: &Buffers,
    lanes: usize,
    tokens: (&Buffer, &[usize]),
    positions: &[usize],
  ) {
    assert!(
      b.cache.len() == self.layers.len()
        && lanes >= 1
        && lanes <= b.lanes
        && lanes <= b.rows
        && positions.len() >= lanes
        && tokens.1.len() >= lanes,
      "batch of {lanes} lanes needs buffers for it, a token and a position each"
    );
    let c = &self.cfg;
    let (d, q, kv, stride) = (c.d, c.q(), c.kv(), c.qkv());
    let group = c.heads / c.kv_heads;
    for lane in 0..lanes {
      assert!(positions[lane] < b.cols, "lane {lane} position past the cache");
      p.embed_rows(self.embed_buf(), &b.zeros, (&b.x, lane), (tokens.0, tokens.1[lane]), 1, 0);
    }
    for (i, l) in self.layers.iter().enumerate() {
      p.rms_norm(&b.x, &l.norm_attn, &b.y, None, RmsNormArgs { rows: lanes, cols: d, eps: c.eps });
      p.gemv_batch_stacked(
        &b.y,
        &l.qkv,
        StackedOut { dst: &b.qkv, scratch: &b.qkv_scratch, stride, rows: lanes },
        Epilogue::Bias,
      );
      for (lane, &pos) in positions.iter().enumerate().take(lanes) {
        let kv_off = lane * b.cols * kv;
        let cache = &b.cache[i];
        if let Some(heads) = &l.heads {
          p.qk_norm_lane(
            &b.qkv,
            heads,
            lane,
            (&b.rope, pos),
            QkNormArgs {
              dims: [stride, c.heads, c.kv_heads, c.hd],
              eps: c.eps,
              rope_first: c.rope_first,
            },
          );
        } else {
          // No learned head norm: rotate q and k in place, each over its own heads.
          p.rope_heads(&b.qkv, 1, [stride, lane * stride, c.heads, c.hd], (&b.rope, pos));
          p.rope_heads(&b.qkv, 1, [stride, lane * stride + q, c.kv_heads, c.hd], (&b.rope, pos));
        }
        p.pack_at(
          &b.qkv,
          (cache, kv_off),
          PackArgs { src: [lane * stride + q, stride], rows: 1, d: kv, cache: [b.cols, pos] },
        );
        p.attend_lane(
          (&b.qkv, lane),
          (cache, kv_off),
          &b.part,
          &b.att,
          stride,
          AttendArgs { cache: [pos + 1, b.cols], heads: [c.heads, c.hd, group] },
        );
      }
      p.gemv_batch(&b.att, &l.out, &b.x, lanes, Epilogue::Residual(1.0));
      p.gemv_batch_rms(
        &b.x,
        &l.norm_ffn,
        &l.up,
        &b.f,
        lanes,
        GemvRmsArgs { eps: c.eps, swiglu: true },
      );
      p.gemv_batch(&b.f, &l.down, &b.x, lanes, Epilogue::Residual(1.0));
    }
    p.rms_norm(&b.x, &self.norm, &b.y, None, RmsNormArgs { rows: lanes, cols: d, eps: c.eps });
    p.gemv_batch(&b.y, self.head(), &b.logits, lanes, Epilogue::Bias);
  }

  /// Fast batched single-step decode using `qwen3_batch.wgsl` (`qkv_norm_pack_b`, GQA-paired
  /// `attend_b`, `combine_b`), `gemv_batch` / `gemv_batch_swiglu`, and compact active-lane
  /// mapping (`active_lanes` lists the physical KV lanes `0..b.lanes` in increasing order, up to
  /// 16, so finished lanes consume zero projection or attention work).
  pub(crate) fn record_batch_step_fast(
    &self,
    p: &mut Pass,
    b: &Buffers,
    active_lanes: &[usize],
    (tok_buf, tok_off): (&Buffer, usize),
    pos_buf: &Buffer,
    max_pos: usize,
  ) {
    let n_active = active_lanes.len();
    assert!(
      b.cache.len() == self.layers.len()
        && (1..=16).contains(&n_active)
        && n_active <= b.lanes
        && n_active <= b.rows
        && max_pos < b.cols,
      "record_batch_step_fast: active {n_active} (buf {}), max_pos {max_pos} (cols {})",
      b.lanes,
      b.cols
    );
    assert!(active_lanes.iter().all(|&phys| phys < b.lanes), "physical lane out of range");
    let lane_map = LaneMask::from_lanes_max(active_lanes, 16).physical_mask();
    let c = &self.cfg;
    let stride = c.qkv();
    p.embed_rows(self.embed_buf(), &b.zeros, (&b.x, 0), (tok_buf, tok_off), n_active, 0);
    for (i, (l, cache)) in self.layers.iter().zip(&b.cache).enumerate() {
      p.gemv_batch_rms_stacked(
        &b.x,
        &l.norm_attn,
        &l.qkv,
        StackedOut { dst: &b.qkv, scratch: &b.qkv_scratch, stride, rows: n_active },
        c.eps,
      );
      // Without learned head norms the kernel rotates only; its weight binding is ignored, so
      // reuse the rotary table (as the single-sequence `qkv_rope_pack_order` does).
      let no_norm = !c.qk_norm;
      let heads = l.heads.as_ref().unwrap_or(&b.rope);
      let kv = match b.q8_scales.as_ref().map(|s| &s[i]) {
        Some(scales) => KvCacheRef::Q8 { data: cache, scales },
        None => KvCacheRef::F16(cache),
      };
      p.q3b_qkv_norm_pack(
        &b.qkv,
        heads,
        &b.rope,
        kv,
        pos_buf,
        Q3bQkvArgs {
          batch: n_active,
          dims: [c.heads, c.kv_heads, c.hd, c.hd],
          eps: c.eps,
          cache: [b.cols, stride],
          rope_first: c.rope_first,
          no_norm,
          lane_map,
        },
      );
      p.q3b_attend(
        &b.qkv,
        kv,
        &b.part,
        &b.att,
        pos_buf,
        Q3bAttendArgs {
          batch: n_active,
          max_n: max_pos + 1,
          dims: [b.cols, c.heads, c.kv_heads, c.hd, stride],
          lane_map,
        },
      );
      p.gemv_batch(&b.att, &l.out, &b.x, n_active, Epilogue::Residual(1.0));
      p.gemv_batch_rms(
        &b.x,
        &l.norm_ffn,
        &l.up,
        &b.f,
        n_active,
        GemvRmsArgs { eps: c.eps, swiglu: true },
      );
      p.gemv_batch(&b.f, &l.down, &b.x, n_active, Epilogue::Residual(1.0));
    }
    p.rms_norm(&b.x, &self.norm, &b.y, None, RmsNormArgs { rows: n_active, cols: c.d, eps: c.eps });
    p.gemv_batch(&b.y, self.head(), &b.logits, n_active, Epilogue::Bias);
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::gguf::Type;
  use crate::transformer::rope_table;

  fn random(n: usize, seed: u32) -> Vec<f32> {
    let mut x = seed.wrapping_mul(2654435761) | 1;
    (0..n)
      .map(|_| {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        x as f32 / u32::MAX as f32 - 0.5
      })
      .collect()
  }

  fn add(ts: &mut Vec<(String, Vec<usize>, Vec<f32>)>, name: &str, dims: &[usize], seed: u32) {
    let n = dims.iter().product();
    ts.push((name.to_string(), dims.to_vec(), random(n, seed)));
  }

  /// A tiny Qwen3 LM (`d = 2·hd`, 2 heads of `hd`, one K/V head, 2 layers) with random weights,
  /// learned Q/K head norms when `qk_norm`, and the given vocabulary (40 is not a multiple of 32,
  /// so its logits row is wider than it).
  fn tiny_model(gpu: &Gpu, hd: usize, rope_first: bool, qk_norm: bool, vocab: usize) -> Lm {
    let d = 2 * hd;
    let cfg =
      Config { d, heads: 2, kv_heads: 1, hd, layers: 2, d_ff: d, eps: 1e-6, rope_first, qk_norm };
    let mut ts = Vec::new();
    add(&mut ts, "dec.token_embd.weight", &[d, vocab], 1);
    add(&mut ts, "dec.output_norm.weight", &[d], 2);
    for i in 0..cfg.layers {
      let p = |n: &str| format!("dec.blocks.{i}.{n}.weight");
      let s = 10 * i as u32;
      add(&mut ts, &p("norm_attn"), &[d], s + 1);
      add(&mut ts, &p("attn.q"), &[d, 2 * hd], s + 2);
      add(&mut ts, &p("attn.k"), &[d, hd], s + 3);
      add(&mut ts, &p("attn.v"), &[d, hd], s + 4);
      if qk_norm {
        add(&mut ts, &p("attn.q_norm"), &[hd], s + 5);
        add(&mut ts, &p("attn.k_norm"), &[hd], s + 6);
      }
      add(&mut ts, &p("attn.o"), &[2 * hd, d], s + 7);
      add(&mut ts, &p("norm_ffn"), &[d], s + 8);
      add(&mut ts, &p("ffn.up"), &[d, d], s + 9);
      add(&mut ts, &p("ffn.gate"), &[d, d], s + 10);
      add(&mut ts, &p("ffn.down"), &[d, d], s + 11);
    }
    let bytes: Vec<Vec<u8>> = ts.iter().map(|t| bytemuck::cast_slice(&t.2).to_vec()).collect();
    let refs: Vec<(&str, &[usize], Type, &[u8])> = ts
      .iter()
      .zip(&bytes)
      .map(|(t, b)| (t.0.as_str(), t.1.as_slice(), Type::F32, b.as_slice()))
      .collect();
    Lm::load(gpu, &Gguf::with_tensors(&refs), cfg, vocab).unwrap()
  }

  fn tiny_with(gpu: &Gpu, rope_first: bool, vocab: usize) -> Lm {
    tiny_model(gpu, 32, rope_first, true, vocab)
  }

  fn tiny(gpu: &Gpu) -> Lm {
    tiny_with(gpu, false, 40)
  }

  /// Each lane decodes alone (prefill of `prompt[..last]`, then chained `record_step`s) and in
  /// one `record_batch_step` batch of `prompts.len()` lanes over `cols` positions; every lane's
  /// first `freeze[lane]` tokens must match. A lane frozen after step `s` keeps decoding at its
  /// last position, as a stopped lane does.
  fn check_batch(
    gpu: &Gpu,
    lm: &Lm,
    prompts: &[&[u32]],
    cols: usize,
    steps: usize,
    freeze: &[usize],
  ) {
    let table = rope_table(10_000.0, lm.cfg.hd, cols);
    let cap = prompts.iter().map(|p| p.len()).max().unwrap() + steps + 1;

    let mut want: Vec<Vec<u32>> = Vec::new();
    for prompt in prompts {
      let b = lm.buffers(gpu, prompt.len().max(1), cols, &table);
      let (ids, read) = (gpu.buffer(cap), gpu.readback(cap));
      let mut bits: Vec<f32> = prompt.iter().map(|&t| f32::from_bits(t)).collect();
      bits.resize(cap, 0.0);
      gpu.write(&ids, &bits);
      let last = prompt.len() - 1;
      let got = gpu
        .run(&mut Groups::new(), &ids, &read, last + steps + 1, |p| {
          if last > 0 {
            p.embed_rows(lm.embed_buf(), &b.zeros, (&b.x, 0), (&ids, 0), last, 0);
            lm.record_rows(p, &b, last, 0);
          }
          for i in 0..steps {
            lm.record_step(p, &b, (&ids, last + i), last + i);
            p.argmax(&b.logits, (&ids, last + i + 1), lm.vocab);
          }
        })
        .unwrap();
      want.push(got[last + 1..last + 1 + steps].iter().map(|v| v.to_bits()).collect());
    }

    let lanes = prompts.len();
    let max_pre = prompts.iter().map(|p| p.len()).max().unwrap_or(1);
    let bb = lm.batch_buffers(gpu, max_pre, cols, lanes, &table);
    let (ids, read) = (gpu.buffer(lanes * cap), gpu.readback(lanes * cap));
    let mut bits = vec![0.0f32; lanes * cap];
    for (lane, prompt) in prompts.iter().enumerate() {
      for (j, &t) in prompt.iter().enumerate() {
        bits[lane * cap + j] = f32::from_bits(t);
      }
    }
    gpu.write(&ids, &bits);
    let mut positions = vec![0usize; lanes];
    let mut indices = vec![0usize; lanes];
    for lane in 0..lanes {
      positions[lane] = prompts[lane].len() - 1;
      indices[lane] = lane * cap + prompts[lane].len() - 1;
    }
    let got = gpu
      .run(&mut Groups::new(), &ids, &read, lanes * cap, |p| {
        for (lane, prompt) in prompts.iter().enumerate() {
          let last = prompt.len() - 1;
          if last > 0 {
            p.embed_rows(lm.embed_buf(), &bb.zeros, (&bb.x, 0), (&ids, lane * cap), last, 0);
            lm.record_rows_at(p, &bb, last, 0, lane);
          }
        }
        for s in 0..steps {
          lm.record_batch_step(p, &bb, lanes, (&ids, &indices), &positions);
          for (lane, &index) in indices.iter().enumerate() {
            p.argmax_at(&bb.logits, lane * lm.logits_width(), (&ids, index + 1), lm.vocab);
          }
          for lane in 0..lanes {
            if s < freeze[lane] {
              positions[lane] += 1;
              indices[lane] += 1;
            }
          }
        }
      })
      .unwrap();
    for lane in 0..lanes {
      let last = prompts[lane].len() - 1;
      let got_lane: Vec<u32> = (1..=steps).map(|s| got[lane * cap + last + s].to_bits()).collect();
      assert_eq!(
        &got_lane[..freeze[lane]],
        &want[lane][..freeze[lane]],
        "lane {lane}: {:?} vs {:?}",
        &got_lane[..freeze[lane]],
        &want[lane][..freeze[lane]]
      );
    }
  }

  /// Lanes of different prompt lengths decode to the same tokens in one batched pass as each
  /// does alone, also after a lane stops (frozen) while the others go on.
  #[test]
  #[ignore = "requires a GPU"]
  fn batch_step_matches_single_sequence() {
    let gpu = Gpu::new(false, None).expect("GPU required");
    let lm = tiny(&gpu);
    let prompts: [&[u32]; 3] = [&[1, 5, 7], &[2, 3, 9, 11, 13], &[4, 6]];
    check_batch(&gpu, &lm, &prompts, 64, 6, &[2, 4, 6]);
  }

  /// A model without learned Q/K head norms (interleaved RoPE) also batches like it decodes alone.
  #[test]
  #[ignore = "requires a GPU"]
  fn batch_step_no_qk_norm_matches_single_sequence() {
    let gpu = Gpu::new(false, None).expect("GPU required");
    let lm = tiny_model(&gpu, 32, false, false, 40);
    let prompts: [&[u32]; 3] = [&[1, 5, 7], &[2, 3, 9, 11, 13], &[4, 6]];
    check_batch(&gpu, &lm, &prompts, 64, 6, &[2, 4, 6]);
  }

  /// One lane and four lanes: the batch kernels must hold the single-sequence path for one, and
  /// the four KV caches stay apart for four.
  #[test]
  #[ignore = "requires a GPU"]
  fn batch_step_one_and_four_lanes_match_single_sequence() {
    let gpu = Gpu::new(false, None).expect("GPU required");
    let lm = tiny(&gpu);
    check_batch(&gpu, &lm, &[&[1, 5, 7, 9]], 64, 5, &[5]);
    let four: [&[u32]; 4] = [&[1, 5], &[2, 3, 9, 11], &[4, 6, 8], &[7]];
    check_batch(&gpu, &lm, &four, 64, 6, &[6, 6, 6, 6]);
  }

  /// A prompt past 256 keys (and a 320-position cache) makes `attend_lane` split attention into
  /// parts and combine them.
  #[test]
  #[ignore = "requires a GPU"]
  fn batch_step_wide_attention_matches_single_sequence() {
    let gpu = Gpu::new(false, None).expect("GPU required");
    let lm = tiny(&gpu);
    let prompt: Vec<u32> = (0..260).map(|i| (i % 30 + 1) as u32).collect();
    let short: &[u32] = &[9, 4];
    check_batch(&gpu, &lm, &[prompt.as_slice(), short], 320, 3, &[3, 3]);
  }

  /// `rope_first` applies the rotary table before the learned head norms in the batch path too.
  #[test]
  #[ignore = "requires a GPU"]
  fn batch_step_rope_first_matches_single_sequence() {
    let gpu = Gpu::new(false, None).expect("GPU required");
    let lm = tiny_with(&gpu, true, 40);
    let prompts: [&[u32]; 2] = [&[1, 5, 7], &[2, 3, 9, 11]];
    check_batch(&gpu, &lm, &prompts, 64, 5, &[5, 5]);
  }

  /// A vocabulary past 4096 takes `argmax_at`'s two-stage path; 4128 leaves a partial part.
  #[test]
  #[ignore = "requires a GPU"]
  fn argmax_at_two_stage_matches_cpu() {
    let gpu = Gpu::new(false, None).expect("GPU required");
    let n = 4128;
    let (out, read) = (gpu.buffer(1), gpu.readback(1));
    for offset in [0, 64, n] {
      // A permutation of `0..n` after `offset` zeros: the maximum is unique, so the tie rule
      // never decides.
      let mut vals = vec![0.0f32; offset + n];
      for k in 0..n {
        vals[offset + k] = ((k * 7919) % n) as f32;
      }
      let x = gpu.buffer(vals.len());
      gpu.write(&x, &vals);
      let got = gpu
        .run(&mut Groups::new(), &out, &read, 1, |p| p.argmax_at(&x, offset, (&out, 0), n))
        .unwrap();
      let want =
        (offset..offset + n).max_by(|&a, &b| vals[a].total_cmp(&vals[b])).unwrap() - offset;
      assert_eq!(got[0].to_bits() as usize, want, "offset {offset}");
    }
  }

  /// A full LM with a vocabulary past 4096 decodes its batch step as the single path does.
  #[test]
  #[ignore = "requires a GPU"]
  fn batch_step_wide_vocab_matches_single_sequence() {
    let gpu = Gpu::new(false, None).expect("GPU required");
    let lm = tiny_with(&gpu, false, 4128);
    let prompts: [&[u32]; 2] = [&[1, 5, 7], &[2, 3, 9, 11]];
    check_batch(&gpu, &lm, &prompts, 64, 4, &[4, 4]);
  }

  /// Exercises `record_batch_step_fast` (`qkv_norm_pack_b`, GQA-paired `attend_b` with `group = 2`,
  /// `combine_b` past 256 keys, `q35_argmax_b`, `q35_inc_pos`, and `active_mask` stopping).
  #[test]
  fn batch_step_fast_matches_single_sequence() {
    let Ok(gpu) = Gpu::new(false, None) else { return };
    for rope_first in [false, true] {
      let lm = tiny_with(&gpu, rope_first, 4128);
      let long_p: Vec<u32> = (0..260).map(|i| (i % 30 + 1) as u32).collect();
      let prompts: [&[u32]; 3] = [long_p.as_slice(), &[2, 3, 9, 11, 13], &[4, 6]];
      let (cols, steps) = (320, 4);
      let table = rope_table(10_000.0, 32, cols);

      let mut want: Vec<Vec<u32>> = Vec::new();
      for prompt in prompts {
        let cap = prompt.len() + steps + 1;
        let b = lm.buffers(&gpu, prompt.len().max(1), cols, &table);
        let (ids, read) = (gpu.buffer(cap), gpu.readback(cap));
        let mut bits: Vec<f32> = prompt.iter().map(|&t| f32::from_bits(t)).collect();
        bits.resize(cap, 0.0);
        gpu.write(&ids, &bits);
        let last = prompt.len() - 1;
        let got = gpu
          .run(&mut Groups::new(), &ids, &read, last + steps + 1, |p| {
            if last > 0 {
              p.embed_rows(lm.embed_buf(), &b.zeros, (&b.x, 0), (&ids, 0), last, 0);
              lm.record_rows(p, &b, last, 0);
            }
            for i in 0..steps {
              lm.record_step(p, &b, (&ids, last + i), last + i);
              p.argmax(&b.logits, (&ids, last + i + 1), lm.vocab);
            }
          })
          .unwrap();
        want.push(got[last + 1..last + 1 + steps].iter().map(|v| v.to_bits()).collect());
      }

      let lanes = prompts.len();
      let max_pre = prompts.iter().map(|p| p.len()).max().unwrap();
      let bb = lm.batch_buffers(&gpu, max_pre, cols, lanes, &table);
      let pre_ids = gpu.buffer(lanes * max_pre);
      let mut pbits = vec![0.0f32; lanes * max_pre];
      for (l, p) in prompts.iter().enumerate() {
        for (j, &t) in p.iter().enumerate() {
          pbits[l * max_pre + j] = f32::from_bits(t);
        }
      }
      gpu.write(&pre_ids, &pbits);
      let pre_read = gpu.readback(1);
      gpu
        .run(&mut Groups::new(), &bb.x, &pre_read, 1, |p| {
          for (l, prompt) in prompts.iter().enumerate() {
            let last = prompt.len() - 1;
            if last > 0 {
              p.embed_rows(lm.embed_buf(), &bb.zeros, (&bb.x, 0), (&pre_ids, l * max_pre), last, 0);
              lm.record_rows_at(p, &bb, last, 0, l);
            }
          }
        })
        .unwrap();

      // Phase 1: steps 0..2 with all 3 lanes active; phase 2: steps 2..steps with lane 1 frozen
      // (compact active_lanes = [0, 2]), verifying live-lane compaction and non-contiguous KV map.
      let mut got_lanes = vec![Vec::new(); lanes];
      let mut cur_tok: Vec<u32> = prompts.iter().map(|p| *p.last().unwrap()).collect();
      let mut cur_pos: Vec<usize> = prompts.iter().map(|p| p.len() - 1).collect();
      let pos_buf = gpu.buffer(lanes);
      let pos_bits: Vec<f32> = cur_pos.iter().map(|&pos| f32::from_bits(pos as u32)).collect();
      gpu.write(&pos_buf, &pos_bits);
      for (phase_steps, active) in [(2usize, &[0usize, 1, 2][..]), (steps - 2, &[0usize, 2][..])] {
        let na = active.len();
        let mask: u32 = active.iter().fold(0, |m, &l| m | (1u32 << l));
        let tok_buf = gpu.buffer((phase_steps + 1) * na);
        let read = gpu.readback((phase_steps + 1) * na);
        let tbits: Vec<f32> = active.iter().map(|&l| f32::from_bits(cur_tok[l])).collect();
        gpu.write(&tok_buf, &tbits);
        let max_pos = active.iter().map(|&l| cur_pos[l]).max().unwrap();
        let got = gpu
          .run(&mut Groups::new(), &tok_buf, &read, (phase_steps + 1) * na, |p| {
            for s in 0..phase_steps {
              lm.record_batch_step_fast(p, &bb, active, (&tok_buf, s * na), &pos_buf, max_pos + s);
              p.q35_argmax_b(
                &bb.logits,
                &bb.arg_scratch,
                &tok_buf,
                crate::gpu::Q35ArgmaxArgs {
                  batch: na,
                  n: lm.vocab,
                  stride: lm.logits_width(),
                  out_off: (s + 1) * na,
                  active_mask: (1u32 << na) - 1,
                },
              );
              p.q35_inc_pos(&pos_buf, lanes, mask);
            }
          })
          .unwrap();
        for (ci, &l) in active.iter().enumerate() {
          for s in 0..phase_steps {
            let id = got[(s + 1) * na + ci].to_bits();
            got_lanes[l].push(id);
            cur_tok[l] = id;
            cur_pos[l] += 1;
          }
        }
      }
      for (l, active_steps) in [steps, 2, steps].into_iter().enumerate() {
        assert_eq!(&got_lanes[l][..], &want[l][..active_steps], "rope_first={rope_first} lane {l}");
      }
    }
  }

  /// Per-32-element Q8_0 batched KV (`batch_buffers_q8`) matches F16 batched logits closely across
  /// both `hd = 32` (1 block) and `hd = 128` (4 blocks, MOSS geometry), including multi-part
  /// attention (`> 256` keys -> `combine_b`) and live-lane compaction.
  #[test]
  fn batch_step_fast_q8_matches_f16_logits() {
    let Ok(gpu) = Gpu::new(false, None) else { return };
    for (hd, cols, prompt_len) in [(32usize, 64usize, 5usize), (128, 320, 270)] {
      let d = 2 * hd;
      let cfg = Config {
        d,
        heads: 2,
        kv_heads: 1,
        hd,
        layers: 2,
        d_ff: d,
        eps: 1e-6,
        rope_first: false,
        qk_norm: true,
      };
      let vocab = 40usize;
      let mut ts = Vec::new();
      add(&mut ts, "dec.token_embd.weight", &[d, vocab], 101);
      add(&mut ts, "dec.output_norm.weight", &[d], 102);
      for i in 0..cfg.layers {
        let p = |n: &str| format!("dec.blocks.{i}.{n}.weight");
        let s = 200 + 20 * i as u32;
        add(&mut ts, &p("norm_attn"), &[d], s + 1);
        add(&mut ts, &p("attn.q"), &[d, 2 * hd], s + 2);
        add(&mut ts, &p("attn.k"), &[d, hd], s + 3);
        add(&mut ts, &p("attn.v"), &[d, hd], s + 4);
        add(&mut ts, &p("attn.q_norm"), &[hd], s + 5);
        add(&mut ts, &p("attn.k_norm"), &[hd], s + 6);
        add(&mut ts, &p("attn.o"), &[2 * hd, d], s + 7);
        add(&mut ts, &p("norm_ffn"), &[d], s + 8);
        add(&mut ts, &p("ffn.up"), &[d, d], s + 9);
        add(&mut ts, &p("ffn.gate"), &[d, d], s + 10);
        add(&mut ts, &p("ffn.down"), &[d, d], s + 11);
      }
      let bytes: Vec<Vec<u8>> = ts.iter().map(|t| bytemuck::cast_slice(&t.2).to_vec()).collect();
      let refs: Vec<(&str, &[usize], Type, &[u8])> = ts
        .iter()
        .zip(&bytes)
        .map(|(t, b)| (t.0.as_str(), t.1.as_slice(), Type::F32, b.as_slice()))
        .collect();
      let lm = Lm::load(&gpu, &Gguf::with_tensors(&refs), cfg, vocab).unwrap();
      let table = rope_table(10_000.0, hd, cols);
      let p0: Vec<u32> = (0..prompt_len).map(|i| (i % vocab) as u32).collect();
      let p1: Vec<u32> =
        (0..prompt_len.saturating_sub(2).max(2)).map(|i| ((i * 3 + 1) % vocab) as u32).collect();
      let p2: Vec<u32> =
        (0..prompt_len.saturating_sub(1).max(3)).map(|i| ((i * 7 + 2) % vocab) as u32).collect();
      let prompts: [&[u32]; 3] = [&p0, &p1, &p2];
      let lanes = prompts.len();
      let max_pre = prompts.iter().map(|p| p.len()).max().unwrap();

      let run_mode = |q8: bool| -> Vec<f32> {
        let bb = if q8 {
          lm.batch_buffers_q8(&gpu, max_pre, cols, lanes, &table)
        } else {
          lm.batch_buffers(&gpu, max_pre, cols, lanes, &table)
        };
        let pre_ids = gpu.buffer(lanes * max_pre);
        let mut pbits = vec![0.0f32; lanes * max_pre];
        for (l, p) in prompts.iter().enumerate() {
          for (j, &t) in p.iter().enumerate() {
            pbits[l * max_pre + j] = f32::from_bits(t);
          }
        }
        gpu.write(&pre_ids, &pbits);
        let pre_read = gpu.readback(1);
        gpu
          .run(&mut Groups::new(), &bb.x, &pre_read, 1, |p| {
            for (l, prompt) in prompts.iter().enumerate() {
              let last = prompt.len() - 1;
              if last > 0 {
                p.embed_rows(
                  lm.embed_buf(),
                  &bb.zeros,
                  (&bb.x, 0),
                  (&pre_ids, l * max_pre),
                  last,
                  0,
                );
                lm.record_rows_at(p, &bb, last, 0, l);
              }
            }
          })
          .unwrap();

        let pos_buf = gpu.buffer(lanes);
        let pos_bits: Vec<f32> =
          prompts.iter().map(|p| f32::from_bits((p.len() - 1) as u32)).collect();
        gpu.write(&pos_buf, &pos_bits);
        // Step 0 with all 3 lanes, step 1 with compact active lanes [0, 2].
        let tok_buf = gpu.buffer(3);
        let tbits: Vec<f32> = prompts.iter().map(|p| f32::from_bits(*p.last().unwrap())).collect();
        gpu.write(&tok_buf, &tbits);
        let max_pos = prompts.iter().map(|p| p.len() - 1).max().unwrap();
        let w = lm.logits_width();
        let read = gpu.readback(2 * w);
        gpu
          .run(&mut Groups::new(), &bb.logits, &read, 2 * w, |p| {
            lm.record_batch_step_fast(p, &bb, &[0, 1, 2], (&tok_buf, 0), &pos_buf, max_pos);
            p.q35_inc_pos(&pos_buf, lanes, 0b111);
            lm.record_batch_step_fast(p, &bb, &[0, 2], (&tok_buf, 0), &pos_buf, max_pos + 1);
          })
          .unwrap()
      };

      let f16_logits = run_mode(false);
      let q8_logits = run_mode(true);
      let w = lm.logits_width();
      let mut max_err = 0.0f32;
      for row in 0..2 {
        for j in 0..vocab {
          let a = f16_logits[row * w + j];
          let b = q8_logits[row * w + j];
          assert!(a.is_finite() && b.is_finite(), "hd={hd} non-finite logit");
          max_err = max_err.max((a - b).abs());
        }
      }
      assert!(max_err < 0.08, "hd={hd}: Q8_0 KV max logit diff {max_err} too large");
    }
  }

  /// A batched prefill (`record_prefill`: several lanes in one layer sweep, each over its own
  /// residual stream) leaves every lane's residual stream exactly as that lane's own
  /// `record_rows_at` does, for F16 and Q8_0 KV caches. Covers one, two, three and many lanes
  /// (whose stacked rows exceed `b.rows`, so the sweep chunks), with lanes of different lengths.
  #[test]
  fn prefill_lanes_match_record_rows_at() {
    let Ok(gpu) = Gpu::new(false, None) else { return };
    let cols = 64;
    let cases: Vec<Vec<Vec<u32>>> = vec![
      vec![vec![1, 5, 7, 9]],
      vec![vec![1, 5, 7, 9], vec![2, 3, 9, 11, 13]],
      vec![vec![1, 5, 7, 9], vec![2, 3, 9, 11, 13], vec![4, 6, 8]],
      // 20 lanes of 3 rows: 60 stacked rows against `b.rows` = 20, so the sweep chunks them.
      (0..20).map(|l| (0..4).map(|j| ((l * 7 + j) % 40) as u32).collect()).collect(),
    ];
    for (rope_first, qk_norm) in [(false, true), (true, true), (false, false)] {
      let lm = tiny_model(&gpu, 32, rope_first, qk_norm, 40);
      let table = rope_table(10_000.0, lm.cfg.hd, cols);
      for (case, prompts) in cases.iter().enumerate() {
        for q8 in [false, true] {
          let lanes = prompts.len();
          let max_pre = prompts.iter().map(std::vec::Vec::len).max().unwrap();
          let bb = if q8 {
            lm.batch_buffers_q8(&gpu, max_pre, cols, lanes, &table)
          } else {
            lm.batch_buffers(&gpu, max_pre, cols, lanes, &table)
          };
          let elems = bb.x.size() as usize / 4;
          let x: Vec<Vec<f32>> = (0..lanes).map(|l| random(elems, 30 + l as u32)).collect();
          let xb: Vec<Buffer> = x.iter().map(|v| gpu.buffer(v.len())).collect();
          for l in 0..lanes {
            gpu.write(&xb[l], &x[l]);
          }
          let prefill: Vec<PrefillLane<'_>> = prompts
            .iter()
            .enumerate()
            .map(|(l, prompt)| PrefillLane { rows: prompt.len() - 1, pos: 0, lane: l, x: &xb[l] })
            .collect();

          // One sweep for all lanes, then each lane's residual stream read back.
          let read = gpu.readback(elems);
          let mut got = Vec::with_capacity(lanes);
          got.push(
            gpu
              .run(&mut Groups::new(), &xb[0], &read, elems, |p| {
                lm.record_prefill(p, &bb, &prefill)
              })
              .unwrap(),
          );
          for xl in xb.iter().skip(1) {
            got.push(gpu.run(&mut Groups::new(), xl, &read, elems, |_p| {}).unwrap());
          }

          for l in 0..lanes {
            gpu.write(&bb.x, &x[l]);
            let want = gpu
              .run(&mut Groups::new(), &bb.x, &gpu.readback(elems), elems, |p| {
                lm.record_rows_at(p, &bb, prompts[l].len() - 1, 0, l);
              })
              .unwrap();
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
            assert_eq!(
              bits(&got[l]),
              bits(&want),
              "rope_first={rope_first} qk_norm={qk_norm} case {case} q8={q8} lane {l}"
            );
          }
        }
      }
    }
  }

  /// Prefill each prompt into its own lane, run one `record_batch_step_fast` step, and return the
  /// logits of every lane (`q8` selects the Q8_0 KV cache).
  fn fast_step_logits(gpu: &Gpu, lm: &Lm, prompts: &[&[u32]], cols: usize, q8: bool) -> Vec<f32> {
    let table = rope_table(10_000.0, lm.cfg.hd, cols);
    let lanes = prompts.len();
    let max_pre = prompts.iter().map(|p| p.len()).max().unwrap();
    let bb = if q8 {
      lm.batch_buffers_q8(gpu, max_pre, cols, lanes, &table)
    } else {
      lm.batch_buffers(gpu, max_pre, cols, lanes, &table)
    };
    let pre_ids = gpu.buffer(lanes * max_pre);
    let mut pbits = vec![0.0f32; lanes * max_pre];
    for (l, p) in prompts.iter().enumerate() {
      for (j, &t) in p.iter().enumerate() {
        pbits[l * max_pre + j] = f32::from_bits(t);
      }
    }
    gpu.write(&pre_ids, &pbits);
    let pre_read = gpu.readback(1);
    gpu
      .run(&mut Groups::new(), &bb.x, &pre_read, 1, |p| {
        for (l, prompt) in prompts.iter().enumerate() {
          let last = prompt.len() - 1;
          if last > 0 {
            p.embed_rows(lm.embed_buf(), &bb.zeros, (&bb.x, 0), (&pre_ids, l * max_pre), last, 0);
            lm.record_rows_at(p, &bb, last, 0, l);
          }
        }
      })
      .unwrap();
    let pos_buf = gpu.buffer(lanes);
    let pos_bits: Vec<f32> = prompts.iter().map(|p| f32::from_bits((p.len() - 1) as u32)).collect();
    gpu.write(&pos_buf, &pos_bits);
    let tok_buf = gpu.buffer(lanes);
    let tbits: Vec<f32> = prompts.iter().map(|p| f32::from_bits(*p.last().unwrap())).collect();
    gpu.write(&tok_buf, &tbits);
    let max_pos = prompts.iter().map(|p| p.len() - 1).max().unwrap();
    let active: Vec<usize> = (0..lanes).collect();
    let w = lm.logits_width();
    let read = gpu.readback(lanes * w);
    gpu
      .run(&mut Groups::new(), &bb.logits, &read, lanes * w, |p| {
        lm.record_batch_step_fast(p, &bb, &active, (&tok_buf, 0), &pos_buf, max_pos);
      })
      .unwrap()
  }

  /// One single-sequence `record_step` step's logits after prefill.
  fn single_step_logits(gpu: &Gpu, lm: &Lm, prompt: &[u32], cols: usize) -> Vec<f32> {
    let table = rope_table(10_000.0, lm.cfg.hd, cols);
    let b = lm.buffers(gpu, prompt.len().max(1), cols, &table);
    let (ids, read) = (gpu.buffer(prompt.len()), gpu.readback(lm.logits_width()));
    let bits: Vec<f32> = prompt.iter().map(|&t| f32::from_bits(t)).collect();
    gpu.write(&ids, &bits);
    let last = prompt.len() - 1;
    gpu
      .run(&mut Groups::new(), &b.logits, &read, lm.logits_width(), |p| {
        if last > 0 {
          p.embed_rows(lm.embed_buf(), &b.zeros, (&b.x, 0), (&ids, 0), last, 0);
          lm.record_rows(p, &b, last, 0);
        }
        lm.record_step(p, &b, (&ids, last), last);
      })
      .unwrap()
  }

  /// A model without learned Q/K head norms (Riva-style interleaved RoPE) decodes the same tokens
  /// through the batched `qk_norm == false` kernel as through single-sequence `record_step`, for
  /// both the generic (`hd = 32`) and the HD=128 register-resident path, and its Q8_0 KV keeps the
  /// F16 logits within a small tolerance.
  #[test]
  fn batch_step_fast_no_qk_norm_matches_single_sequence() {
    let Ok(gpu) = Gpu::new(false, None) else { return };
    for hd in [32usize, 128] {
      let lm = tiny_model(&gpu, hd, false, false, 40);
      let cols = 64;
      let p0: Vec<u32> = (1..=7).collect();
      let p1: Vec<u32> = (2..=9).collect();
      let p2: Vec<u32> = (3..=5).collect();
      let prompts: [&[u32]; 3] = [p0.as_slice(), p1.as_slice(), p2.as_slice()];
      let f16 = fast_step_logits(&gpu, &lm, &prompts, cols, false);
      let q8 = fast_step_logits(&gpu, &lm, &prompts, cols, true);
      let w = lm.logits_width();
      let am = |v: &[f32]| (0..lm.vocab).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap();
      for (lane, prompt) in prompts.iter().enumerate() {
        let want = single_step_logits(&gpu, &lm, prompt, cols);
        let row = &f16[lane * w..lane * w + lm.vocab];
        assert_eq!(am(row), am(&want), "hd={hd} lane {lane}: batched no-norm argmax");
        let mut max_err = 0.0f32;
        for j in 0..lm.vocab {
          let (a, b) = (row[j], q8[lane * w + j]);
          assert!(a.is_finite() && b.is_finite(), "hd={hd} non-finite logit");
          max_err = max_err.max((a - b).abs());
        }
        assert!(max_err < 0.08, "hd={hd} lane {lane}: Q8_0 KV max logit diff {max_err} too large");
      }
    }
  }

  /// The active-lane mask packs any increasing set of up to 16 physical lanes, and walking its set
  /// bits (as `lane_phys` does in `qwen3_batch.wgsl`) returns each compact row's physical lane.
  #[test]
  fn lane_map_packs_and_unpacks_up_to_sixteen_lanes() {
    fn lane_phys(map: u32, lane: usize) -> usize {
      let mut seen = 0;
      for i in 0..16 {
        if map >> i & 1 != 0 {
          if seen == lane {
            return i;
          }
          seen += 1;
        }
      }
      panic!("lane {lane} not in map {map:#x}");
    }
    let cases: [&[usize]; 4] = [
      &[0],
      &[0, 2, 3],
      &[1, 4, 5, 6, 7, 9, 11, 14],
      &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    ];
    for active in cases {
      let map = LaneMask::from_lanes_max(active, 16).physical_mask();
      for (ci, &phys) in active.iter().enumerate() {
        assert_eq!(lane_phys(map, ci), phys, "active {active:?}");
      }
    }
    assert_eq!(LaneMask::from_lanes_max(&[0, 1, 2, 3, 4, 5, 6, 7], 16).physical_mask(), 0xff);
    assert_eq!(LaneMask::from_lanes_max(&[8, 9], 16).physical_mask(), 0x300);
    assert_eq!(LaneMask::from_lanes_max(&[15], 16).physical_mask(), 1 << 15);
  }
}
