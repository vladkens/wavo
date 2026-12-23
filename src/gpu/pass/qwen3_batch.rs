// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::super::{ATTEND_KEYS, Buffer, Gpu, Pipeline, module, pipeline, shader};
use super::{HeadNormMode, Pass};

/// Borrowed KV cache storage for batched Qwen3/MOSS attention kernels.
#[derive(Clone, Copy)]
pub(crate) enum KvCacheRef<'a> {
  /// Contiguous F16 KV cache.
  F16(&'a Buffer),
  /// Per-32-element Q8_0 KV codes paired with F16 block scales.
  Q8 { data: &'a Buffer, scales: &'a Buffer },
}

/// `qwen3_batch.wgsl`.
pub(in crate::gpu) struct Qwen3Batch {
  pub(super) qkv_norm_pack_b: Pipeline,
  pub(super) attend_b: Pipeline,
  pub(super) combine_b: Pipeline,
  pub(super) pack_q8_at: Pipeline,
  pub(super) qkv_norm_pack_b_q8: Pipeline,
  pub(super) attend_b_q8: Pipeline,
}

impl Qwen3Batch {
  pub(super) fn compile(gpu: &Gpu) -> Self {
    let m = module(&gpu.device, &shader::qwen3_batch_source(gpu.reduction(0)));
    let k = |entry: &str| pipeline(&gpu.device, &m, entry, &[]);
    Qwen3Batch {
      qkv_norm_pack_b: k("qkv_norm_pack_b"),
      attend_b: k("attend_b"),
      combine_b: k("combine_b"),
      pack_q8_at: k("pack_q8_at"),
      qkv_norm_pack_b_q8: k("qkv_norm_pack_b_q8"),
      attend_b_q8: k("attend_b_q8"),
    }
  }

  fn get(gpu: &Gpu) -> &Self {
    gpu.kernels.qwen3_batch.get_or_init(|| Self::compile(gpu))
  }
}

impl<'a> Pass<'a> {
  /// Batched Q/K RMSNorm + NeoX RoPE (in place on `qkv`) and KV pack into `kv` (F16 or Q8_0),
  /// using per-lane `pos_buf[lane]` and compact `lane_map`. With `no_norm` (a model without learned
  /// Q/K head norms) the norms are skipped and the rope is interleaved: pairs `(2i, 2i + 1)` rotate
  /// instead of NeoX `(i, i + hd/2)`.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q3b_qkv_norm_pack(
    &mut self,
    qkv: &Buffer,
    w: &Buffer,
    rope: &Buffer,
    kv: KvCacheRef<'_>,
    pos_buf: &Buffer,
    batch: usize,
    [heads, kv_heads, hd, rope_dim]: [usize; 4],
    eps: f32,
    [cols, stride]: [usize; 2],
    rope_first: bool,
    no_norm: bool,
    lane_map: u32,
  ) {
    let mode = HeadNormMode::from_q3b(eps, rope_first, no_norm);
    let rope_param = (rope_dim as u32 & 0x3fffffff) | mode.q3b_flags();
    let params = [
      heads as u32,
      kv_heads as u32,
      hd as u32,
      mode.eps_bits(),
      cols as u32,
      stride as u32,
      lane_map,
      rope_param,
    ];
    let k = Qwen3Batch::get(self.gpu);
    let grid = [heads + 2 * kv_heads, batch, 1];
    match kv {
      KvCacheRef::F16(data) => {
        self.run(&k.qkv_norm_pack_b, &[qkv, w, rope, data, pos_buf], &params, grid);
      }
      KvCacheRef::Q8 { data, scales } => {
        assert!(
          hd.is_multiple_of(32) && hd <= 128,
          "q3b_qkv_norm_pack with Q8_0 requires hd in {{32, 64, 96, 128}}"
        );
        self.run(&k.qkv_norm_pack_b_q8, &[qkv, w, rope, data, pos_buf, scales], &params, grid);
      }
    }
  }

  /// GQA-paired batched attention over contiguous `[lanes][cols][kv]` cache `kv` (F16 or Q8_0)
  /// using per-lane `pos_buf[phys]` and a 16-bit `lane_map`: compact row `i` maps to the `i`-th
  /// set bit, so increasing physical lanes fill up to 16 rows.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q3b_attend(
    &mut self,
    q: &Buffer,
    kv: KvCacheRef<'_>,
    part: &Buffer,
    o: &Buffer,
    pos_buf: &Buffer,
    batch: usize,
    max_n: usize,
    [cols, heads, kv_heads, hd, stride]: [usize; 5],
    lane_map: u32,
  ) {
    if matches!(kv, KvCacheRef::Q8 { .. }) {
      assert!(
        hd.is_multiple_of(32) && hd <= 128,
        "q3b_attend with Q8_0 requires hd in {{32, 64, 96, 128}}"
      );
    }
    let group = heads / kv_heads;
    let scale = (1.0 / (hd as f32).sqrt()).to_bits();
    // When `batch * kv_heads` already fills a 40-CU GPU, run `ceil(max_n / 256)` online-softmax
    // tiles per workgroup up to `8 * ATTEND_KEYS` (2048 keys, covering a full 60 s MOSS window)
    // so `parts == 1` (zero `combine_b` dispatches/barriers); beyond that use 4 tiles/wg.
    let tpw: usize = if max_n > ATTEND_KEYS && batch * kv_heads >= 40 {
      if max_n <= 8 * ATTEND_KEYS { max_n.div_ceil(ATTEND_KEYS) } else { 4 }
    } else {
      1
    };
    let part_keys = tpw * ATTEND_KEYS;
    let params = [
      max_n as u32,
      hd as u32,
      scale,
      cols as u32,
      group as u32,
      stride as u32,
      lane_map,
      (heads as u32) | ((tpw as u32) << 16),
    ];
    let k = Qwen3Batch::get(self.gpu);
    let grid = [max_n.div_ceil(part_keys), kv_heads, batch];
    match kv {
      KvCacheRef::F16(data) => {
        self.run(&k.attend_b, &[q, data, part, o, pos_buf], &params, grid);
      }
      KvCacheRef::Q8 { data, scales } => {
        self.run(&k.attend_b_q8, &[q, data, part, o, pos_buf, scales], &params, grid);
      }
    }
    if max_n > part_keys {
      assert!(max_n <= part_keys * 256, "qwen3 combine_b supports at most 256 parts");
      self.run(&k.combine_b, &[part, o], &params, [heads, batch, 1]);
    }
  }

  /// Quantizes `rows` of F32 K and V from `qkv` into `lane`'s per-32-element Q8_0 KV cache
  /// (`kv` + F16 block `scales`) at positions `pos..pos + rows`.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q3b_pack_q8(
    &mut self,
    qkv: &Buffer,
    [src, stride]: [usize; 2],
    kv: &Buffer,
    scales: &Buffer,
    lane: usize,
    rows: usize,
    [cols, pos]: [usize; 2],
    [kv_heads, hd]: [usize; 2],
  ) {
    assert!(hd.is_multiple_of(32) && hd <= 128, "q3b_pack_q8 requires hd in {{32, 64, 96, 128}}");
    let sc_pairs = (hd / 32).div_ceil(2);
    let params = [
      rows as u32,
      kv_heads as u32,
      hd as u32,
      cols as u32,
      pos as u32,
      src as u32,
      stride as u32,
      lane as u32,
    ];
    self.run(
      &Qwen3Batch::get(self.gpu).pack_q8_at,
      &[qkv, kv, scales],
      &params,
      [rows, 2 * kv_heads * sc_pairs, 1],
    );
  }
}
