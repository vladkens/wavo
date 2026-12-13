// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! The Qwen3 LM on the GPU: pre-norm layers of RMS norm, grouped-query self-attention with an RMS
//! norm on each head of q and k and NeoX rotary positions, then RMS norm and a SwiGLU FFN, all
//! without biases; a final RMS norm and logits from the tied embedding, or the forced aligner's
//! classifier (`record_head`). Rows of the prompt run together (`record_rows`), each attending
//! causally over the F16 cache; generated tokens one per step (`record_step`).

use crate::error::{Result, bail};
use crate::gguf::Gguf;
use crate::gpu::{Buffer, Channels, Epilogue, Gpu, Linear, Pass, attend_len};
use crate::transformer::parallel;

/// Floats of the prompt's attention scratch at most, unless a step needs more.
const PART: usize = 1 << 24;

#[derive(Clone, Copy)]
pub struct Config {
  pub d: usize,
  pub heads: usize,
  pub kv_heads: usize,
  pub hd: usize,
  pub layers: usize,
  pub d_ff: usize,
  pub eps: f32,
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
  /// The token embedding, also the output layer of Qwen3-ASR.
  embed: Linear,
  /// The forced aligner's classifier, `[classes][d]`.
  head: Option<Linear>,
}

/// `qkv` is `[q | k | v]`, `up` `[up | gate]`; `heads` holds q's head norm, then k's.
struct Layer {
  norm_attn: Channels,
  qkv: Linear,
  heads: Buffer,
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
  /// `[rows][d]`, the residual stream.
  pub x: Buffer,
  y: Buffer,
  qkv: Buffer,
  att: Buffer,
  /// The FFN's `[up | gate]` rows, then (`f`) their SwiGLU.
  h: Buffer,
  f: Buffer,
  /// `Pass::attend_rows`' scratch, `part_len` floats.
  part: Buffer,
  part_len: usize,
  pub logits: Buffer,
  /// Zeros: the embedding's position row.
  zeros: Buffer,
  /// Per layer `[cols][kv]` words, `Pass::pack`'s layout.
  cache: Vec<Buffer>,
  rope: Buffer,
}

impl Lm {
  /// The LM of `vocab` tokens, with the forced aligner's classifier of `classes` classes.
  pub fn load(
    gpu: &Gpu,
    g: &Gguf,
    cfg: Config,
    vocab: usize,
    classes: Option<usize>,
  ) -> Result<Self> {
    cfg.check()?;
    let (d, f) = (cfg.d, cfg.d_ff);
    let channels = |name: &str| gpu.channels(&g.tensor(name, &[d])?.to_f32()?, &vec![0.0; d]);
    let layer = |i: usize| {
      let p = |n: &str| format!("dec.blocks.{i}.{n}.weight");
      let w = |n: &str, dims: &[usize]| g.tensor(&p(n), dims);
      let qkv =
        [w("attn.q", &[d, cfg.q()])?, w("attn.k", &[d, cfg.kv()])?, w("attn.v", &[d, cfg.kv()])?];
      let norms = [w("attn.q_norm", &[cfg.hd])?.to_f32()?, w("attn.k_norm", &[cfg.hd])?.to_f32()?];
      Ok(Layer {
        norm_attn: channels(&p("norm_attn"))?,
        qkv: gpu.linear(&qkv, &[])?,
        heads: gpu.upload(&norms.concat())?,
        out: gpu.linear(&[w("attn.o", &[cfg.q(), d])?], &[])?,
        norm_ffn: channels(&p("norm_ffn"))?,
        up: gpu.linear(&[w("ffn.up", &[d, f])?, w("ffn.gate", &[d, f])?], &[])?,
        down: gpu.linear(&[w("ffn.down", &[f, d])?], &[])?,
      })
    };
    let (layers, embed) = std::thread::scope(|s| {
      let layers = s.spawn(|| parallel(cfg.layers, layer));
      let embed = gpu.linear(&[g.tensor("dec.token_embd.weight", &[d, vocab])?], &[]);
      Ok::<_, crate::Error>((layers.join().unwrap()?, embed?))
    })?;
    let head = classes
      .map(|n| gpu.linear(&[g.tensor("dec.classify_head.weight", &[d, n])?], &[]))
      .transpose()?;
    Ok(Self { layers, norm: channels("dec.output_norm.weight")?, embed, head, vocab, cfg })
  }

  /// Buffers for prompts of up to `rows` rows at a time and `cols` positions, with `table` the
  /// rotary table of the positions (`rope_table`).
  pub fn buffers(&self, gpu: &Gpu, rows: usize, cols: usize, table: &[f32]) -> Buffers {
    let c = &self.cfg;
    let r = rows.next_multiple_of(64);
    // All rows' attention at once up to 64 MB, else in groups that fit it.
    let part_len = attend_len(cols, c.heads, c.hd);
    let part_len = (rows * part_len).min(PART).max(part_len);
    let rope = gpu.buffer(cols * c.hd);
    gpu.write(&rope, &table[..cols * c.hd]);
    Buffers {
      rows,
      cols,
      x: gpu.buffer(r * c.d),
      y: gpu.buffer(r * c.d),
      qkv: gpu.buffer(r * c.qkv()),
      att: gpu.buffer(r * c.q()),
      h: gpu.buffer(r * 2 * c.d_ff),
      f: gpu.buffer(r * c.d_ff),
      part: gpu.buffer(part_len),
      part_len,
      logits: gpu.buffer(self.embed.width()),
      zeros: gpu.buffer(c.d),
      cache: (0..c.layers).map(|_| gpu.buffer(cols * c.kv())).collect(),
      rope,
    }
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
    p.embed_rows(&self.embed, &b.zeros, (&b.x, row), (ids, i), n, 0);
  }

  /// Records the layers over the first `rows` rows of `b.x`, at positions `pos..`: their K and V
  /// go to the cache, and each row attends to the positions up to its own.
  pub fn record_rows(&self, p: &mut Pass, b: &Buffers, rows: usize, pos: usize) {
    let c = &self.cfg;
    let (d, q, kv, stride) = (c.d, c.q(), c.kv(), c.qkv());
    let rope = Some((&b.rope, pos));
    p.layers(&self.layers.iter().zip(&b.cache).collect::<Vec<_>>(), |p, &(l, cache)| {
      p.rms_norm(&b.x, &l.norm_attn, &b.y, None, rows, d, c.eps);
      p.gemm(&b.y, &l.qkv, &b.qkv, rows, Epilogue::Bias);
      p.head_norm(&b.qkv, (&l.heads, 0), rows, [stride, 0, c.heads, c.hd], c.eps, rope);
      p.head_norm(&b.qkv, (&l.heads, c.hd), rows, [stride, q, c.kv_heads, c.hd], c.eps, rope);
      p.pack(&b.qkv, [q, stride], cache, rows, kv, [b.cols, pos]);
      let group = c.heads / c.kv_heads;
      let (n, at) = ([pos + rows, b.cols], [rows, stride]);
      p.attend_rows(&b.qkv, cache, (&b.part, b.part_len), &b.att, n, at, c.heads, c.hd, group);
      p.gemm(&b.att, &l.out, &b.x, rows, Epilogue::Residual(1.0));
      p.rms_norm(&b.x, &l.norm_ffn, &b.y, None, rows, d, c.eps);
      p.gemm(&b.y, &l.up, &b.h, rows, Epilogue::Bias);
      p.swiglu_rows(&b.h, &b.f, rows, c.d_ff);
      p.gemm(&b.f, &l.down, &b.x, rows, Epilogue::Residual(1.0));
      &b.x
    });
  }

  /// Records the classifier over the first `rows` rows of `b.x` into `out`, `[rows][head_width]`.
  pub fn record_head(&self, p: &mut Pass, b: &Buffers, rows: usize, out: &Buffer) {
    let c = &self.cfg;
    p.rms_norm(&b.x, &self.norm, &b.y, None, rows, c.d, c.eps);
    p.gemm(&b.y, self.head.as_ref().expect("the aligner's LM"), out, rows, Epilogue::Bias);
  }

  /// The width of a row of `record_head`'s output: the classes, padded.
  pub fn head_width(&self) -> usize {
    self.head.as_ref().map_or(0, Linear::width)
  }

  /// Records a step on the token `ids[i]` (u32 bits) at position `pos`, its logits into
  /// `b.logits`.
  pub fn record_step(&self, p: &mut Pass, b: &Buffers, token: (&Buffer, usize), pos: usize) {
    let c = &self.cfg;
    let (d, q, kv) = (c.d, c.q(), c.kv());
    let rope = Some((&b.rope, pos));
    p.embed(&self.embed, &b.zeros, &b.x, token, 0);
    for (l, cache) in self.layers.iter().zip(&b.cache) {
      p.rms_norm(&b.x, &l.norm_attn, &b.y, None, 1, d, c.eps);
      p.gemv(&b.y, &l.qkv, &b.qkv, Epilogue::Bias, 0);
      p.head_norm(&b.qkv, (&l.heads, 0), 1, [0, 0, c.heads, c.hd], c.eps, rope);
      p.head_norm(&b.qkv, (&l.heads, c.hd), 1, [0, q, c.kv_heads, c.hd], c.eps, rope);
      p.pack(&b.qkv, [q, 0], cache, 1, kv, [b.cols, pos]);
      let group = c.heads / c.kv_heads;
      p.attend(&b.qkv, cache, &b.part, &b.att, pos + 1, b.cols, c.heads, c.hd, group);
      p.gemv(&b.att, &l.out, &b.x, Epilogue::Residual(1.0), 0);
      p.rms_norm(&b.x, &l.norm_ffn, &b.y, None, 1, d, c.eps);
      p.gemv(&b.y, &l.up, &b.h, Epilogue::Bias, 0);
      p.swiglu(&b.h, c.d_ff);
      p.gemv(&b.h, &l.down, &b.x, Epilogue::Residual(1.0), 0);
    }
    p.rms_norm(&b.x, &self.norm, &b.y, None, 1, d, c.eps);
    p.gemv(&b.y, &self.embed, &b.logits, Epilogue::Bias, 0);
  }
}
