// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::super::{ATTEND_KEYS, Buffer, Gpu, kernels, shader};
use super::{HeadNormMode, Pass};

fn qwen3_batch(gpu: &Gpu) -> &kernels::Qwen3Batch {
  gpu.kernels.qwen3_batch.get_or_init(|| {
    kernels::Qwen3Batch::new(&gpu.device, gpu.reduction(0) == shader::Reduction::Subgroup)
  })
}

/// Most parts `attend_b`/`attend_b_q8` split a lane's keys into once the grid already fills a
/// 40-CU GPU: beyond three, the extra `combine_b` work outweighs the parallelism.
const ATTEND_PARTS: usize = 3;

/// Online-softmax tiles per workgroup of `attend_b`/`attend_b_q8` (each `ATTEND_KEYS` keys) for
/// `max_n` keys and `workgroups = lanes * kv_heads` per part.
///
/// `tpw = 1` splits the keys as far as possible, which is what a grid below the GPU's size
/// needs; `tpw = tiles` keeps a lane in one part and skips `combine_b`. A grid that already
/// fills the GPU (40 workgroups on 40 CUs) gains nothing past [`ATTEND_PARTS`] parts, and a
/// short cache (up to [`ATTEND_PARTS`] tiles) stays whole to spare it the combine. Past
/// `8 * ATTEND_KEYS` (a full 60 s MOSS window) four tiles per workgroup keep parts small.
///
/// A grid of `>= 96` workgroups (12-16 lanes on 8 KV heads: 2.4-3.2 workgroups per CU on 40
/// CUs) already hides the latency, so splitting there only adds `combine_b` dispatches and
/// full cache flushes between parts; it stays single-part up to `8 * ATTEND_KEYS` keys.
fn attend_tpw(max_n: usize, workgroups: usize) -> usize {
  let tiles = max_n.div_ceil(ATTEND_KEYS);
  if workgroups < 40 {
    return 1;
  }
  if tiles <= ATTEND_PARTS {
    return tiles;
  }
  if max_n <= 8 * ATTEND_KEYS {
    if workgroups >= 96 { tiles } else { tiles.div_ceil(ATTEND_PARTS) }
  } else {
    4
  }
}

/// Borrowed KV cache storage for batched Qwen3/MOSS attention kernels.
#[derive(Clone, Copy)]
pub(crate) enum KvCacheRef<'a> {
  /// Contiguous F16 KV cache.
  F16(&'a Buffer),
  /// Per-32-element Q8_0 KV codes paired with F16 block scales.
  Q8 { data: &'a Buffer, scales: &'a Buffer },
}

/// Parameters for [`Pass::q3b_qkv_norm_pack`].
#[derive(Clone, Copy)]
pub(crate) struct Q3bQkvArgs {
  pub batch: usize,
  /// `[heads, kv_heads, head_dim, rope_dim]`.
  pub dims: [usize; 4],
  pub eps: f32,
  /// `[cols, stride]`.
  pub cache: [usize; 2],
  pub rope_first: bool,
  pub no_norm: bool,
  pub lane_map: u32,
}

/// Parameters for [`Pass::q3b_attend`].
#[derive(Clone, Copy)]
pub(crate) struct Q3bAttendArgs {
  pub batch: usize,
  pub max_n: usize,
  /// `[cols, heads, kv_heads, head_dim, stride]`.
  pub dims: [usize; 5],
  pub lane_map: u32,
}

/// Parameters for [`Pass::q3b_pack_q8`].
#[derive(Clone, Copy)]
pub(crate) struct Q3bPackQ8Args {
  /// `[src, stride]` in `qkv`.
  pub src: [usize; 2],
  pub lane: usize,
  pub rows: usize,
  /// `[cols, pos]` in the KV cache.
  pub cache: [usize; 2],
  /// `[kv_heads, head_dim]`.
  pub dims: [usize; 2],
}

impl Pass<'_> {
  /// Batched Q/K RMSNorm + NeoX RoPE (in place on `qkv`) and KV pack into `kv` (F16 or Q8_0),
  /// using per-lane `pos_buf[lane]` and compact `args.lane_map`. With `args.no_norm` (a model
  /// without learned Q/K head norms) the norms are skipped and the rope is interleaved: pairs
  /// `(2i, 2i + 1)` rotate instead of NeoX `(i, i + hd/2)`.
  pub(crate) fn q3b_qkv_norm_pack(
    &mut self,
    qkv: &Buffer,
    w: &Buffer,
    rope: &Buffer,
    kv: KvCacheRef<'_>,
    pos_buf: &Buffer,
    args: Q3bQkvArgs,
  ) {
    let [heads, kv_heads, hd, rope_dim] = args.dims;
    let [cols, stride] = args.cache;
    let mode = HeadNormMode::from_q3b(args.eps, args.rope_first, args.no_norm);
    let (no_norm, rope_first) = match mode {
      HeadNormMode::RopeOnly => (1, 0),
      HeadNormMode::RopeThenNorm { .. } => (0, 1),
      HeadNormMode::NormOnly { .. } | HeadNormMode::NormThenRope { .. } => (0, 0),
    };
    let rope_spec = kernels::Q3bRopeSpec::new(rope_dim, no_norm, rope_first)
      .expect("q3b_qkv_norm_pack rope spec overflow");
    let params = kernels::Q3bQkvParams {
      heads: heads as u32,
      kv_heads: kv_heads as u32,
      hd: hd as u32,
      eps: f32::from_bits(mode.eps_bits()),
      cols: cols as u32,
      stride: stride as u32,
      lane_map: args.lane_map,
      rope: rope_spec,
    };
    let k = qwen3_batch(self.gpu);
    let grid = [heads + 2 * kv_heads, args.batch, 1];
    match kv {
      KvCacheRef::F16(data) => {
        self.run_sg_or_portable(
          &k.qkv_abi,
          k.sg.then_some(&k.qkv_norm_pack_sg),
          &k.qkv_norm_pack,
          &kernels::Q3bQkvBind {
            qnp_x: qkv,
            qnp_w: w,
            qnp_rope: rope,
            qnp_kv: data,
            qnp_pos: pos_buf,
          },
          &params,
          grid,
        );
      }
      KvCacheRef::Q8 { data, scales } => {
        assert!(
          hd.is_multiple_of(32) && hd <= 128,
          "q3b_qkv_norm_pack with Q8_0 requires hd in {{32, 64, 96, 128}}"
        );
        self.run_sg_or_portable(
          &k.qkv_q8_abi,
          k.sg.then_some(&k.qkv_norm_pack_q8_sg),
          &k.qkv_norm_pack_q8,
          &kernels::Q3bQkvQ8Bind {
            qnp_x: qkv,
            qnp_w: w,
            qnp_rope: rope,
            qnp_kv: data,
            qnp_pos: pos_buf,
            qnp_sc: scales,
          },
          &params,
          grid,
        );
      }
    }
  }

  /// GQA-paired batched attention over contiguous `[lanes][cols][kv]` cache `kv` (F16 or Q8_0)
  /// using per-lane `pos_buf[phys]` and a 16-bit `args.lane_map`: compact row `i` maps to the
  /// `i`-th set bit, so increasing physical lanes fill up to 16 rows.
  pub(crate) fn q3b_attend(
    &mut self,
    q: &Buffer,
    kv: KvCacheRef<'_>,
    part: &Buffer,
    o: &Buffer,
    pos_buf: &Buffer,
    args: Q3bAttendArgs,
  ) {
    let [cols, heads, kv_heads, hd, stride] = args.dims;
    let max_n = args.max_n;
    if matches!(kv, KvCacheRef::Q8 { .. }) {
      assert!(
        hd.is_multiple_of(32) && hd <= 128,
        "q3b_attend with Q8_0 requires hd in {{32, 64, 96, 128}}"
      );
    }
    let group = heads / kv_heads;
    let tpw = attend_tpw(max_n, args.batch * kv_heads);
    let part_keys = tpw * ATTEND_KEYS;
    let heads_tpw = kernels::Q3bHeadsTpw::new(heads, tpw).expect("q3b_attend heads/tpw overflow");
    let params = kernels::Q3bAttendParams {
      max_n: max_n as u32,
      hd: hd as u32,
      scale: 1.0 / (hd as f32).sqrt(),
      cols: cols as u32,
      group: group as u32,
      stride: stride as u32,
      lane_map: args.lane_map,
      heads_tpw,
    };
    let k = qwen3_batch(self.gpu);
    let grid = [max_n.div_ceil(part_keys), kv_heads, args.batch];
    match kv {
      KvCacheRef::F16(data) => {
        self.run_sg_or_portable(
          &k.attend_abi,
          k.sg.then_some(&k.attend_sg),
          &k.attend,
          &kernels::Q3bAttendBind { at_q: q, at_kv: data, at_part: part, at_o: o, at_pos: pos_buf },
          &params,
          grid,
        );
      }
      KvCacheRef::Q8 { data, scales } => {
        self.run_sg_or_portable(
          &k.attend_q8_abi,
          k.sg.then_some(&k.attend_q8_sg),
          &k.attend_q8,
          &kernels::Q3bAttendQ8Bind {
            at_q: q,
            at_kv: data,
            at_part: part,
            at_o: o,
            at_pos: pos_buf,
            at_sc: scales,
          },
          &params,
          grid,
        );
      }
    }
    if max_n > part_keys {
      assert!(max_n <= part_keys * 256, "qwen3 combine_b supports at most 256 parts");
      self.run_sg_or_portable(
        &k.combine_abi,
        k.sg.then_some(&k.combine_sg),
        &k.combine,
        &kernels::Q3bCombineBind { cb_part: part, cb_o: o },
        &params,
        [heads, args.batch, 1],
      );
    }
  }

  /// Quantizes `args.rows` of F32 K and V from `qkv` into `args.lane`'s per-32-element Q8_0 KV
  /// cache (`kv` + F16 block `scales`) at positions `pos..pos + rows`.
  pub(crate) fn q3b_pack_q8(
    &mut self,
    qkv: &Buffer,
    kv: &Buffer,
    scales: &Buffer,
    args: Q3bPackQ8Args,
  ) {
    let [src, stride] = args.src;
    let [cols, pos] = args.cache;
    let [kv_heads, hd] = args.dims;
    assert!(hd.is_multiple_of(32) && hd <= 128, "q3b_pack_q8 requires hd in {{32, 64, 96, 128}}");
    let k = qwen3_batch(self.gpu);
    self.run_sg_or_portable(
      &k.pack_q8_abi,
      k.sg.then_some(&k.pack_q8_at_sg),
      &k.pack_q8_at,
      &kernels::Q3bPackQ8Bind { pq8_x: qkv, pq8_kv: kv, pq8_sc: scales },
      &kernels::Q3bPackQ8Params {
        rows: args.rows as u32,
        kv_heads: kv_heads as u32,
        hd: hd as u32,
        cols: cols as u32,
        pos: pos as u32,
        src_off: src as u32,
        stride: stride as u32,
        lane: args.lane as u32,
      },
      [args.rows, 2 * kv_heads * (hd / 32).div_ceil(2), 1],
    );
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn parts(max_n: usize, workgroups: usize) -> usize {
    max_n.div_ceil(attend_tpw(max_n, workgroups) * ATTEND_KEYS)
  }

  #[test]
  fn attend_tpw_splits_a_full_grid_into_a_few_parts() {
    // 5-8 lanes over 8 KV heads: 40-64 workgroups on a 40-CU GPU.
    for workgroups in [40, 48, 64] {
      for max_n in [1024, 1536, 2048, 2816] {
        let (tpw, parts) = (attend_tpw(max_n, workgroups), parts(max_n, workgroups));
        assert!(
          (2..=3).contains(&parts),
          "{max_n} keys, {workgroups} wgs: tpw {tpw}, {parts} parts"
        );
        assert!(workgroups * parts >= 80, "{max_n} keys, {workgroups} wgs: {parts} parts");
      }
    }
  }

  #[test]
  fn attend_tpw_keeps_short_caches_whole() {
    for max_n in [1, 256, 512, 768] {
      assert_eq!(attend_tpw(max_n, 64), max_n.div_ceil(ATTEND_KEYS), "{max_n} keys");
      assert_eq!(parts(max_n, 64), 1, "{max_n} keys");
    }
    assert_eq!(attend_tpw(1024, 64), 2);
  }

  #[test]
  fn attend_tpw_splits_far_for_a_tiny_grid() {
    // A grid below the GPU keeps one tile per workgroup: every extra part is parallelism.
    for workgroups in [1, 4, 8, 39] {
      assert_eq!(attend_tpw(2048, workgroups), 1, "{workgroups} wgs");
      assert_eq!(attend_tpw(8192, workgroups), 1, "{workgroups} wgs");
    }
    assert_eq!(attend_tpw(2048, 40), 3);
  }

  #[test]
  fn attend_tpw_keeps_a_wide_grid_single_part() {
    // 12-16 lanes over 8 KV heads: 96-128 workgroups, past 2 workgroups per CU on 40 CUs.
    for workgroups in [96, 112, 128] {
      for max_n in [1024, 1536, 2048] {
        assert_eq!(
          attend_tpw(max_n, workgroups),
          max_n.div_ceil(ATTEND_KEYS),
          "{max_n} keys, {workgroups} wgs"
        );
        assert_eq!(parts(max_n, workgroups), 1, "{max_n} keys, {workgroups} wgs");
      }
      // Past a full 60 s window the parts come back.
      assert!(parts(4096, workgroups) > 1, "{workgroups} wgs");
    }
    // One workgroup short of 96 still splits.
    assert_eq!(attend_tpw(2048, 95), 3);
  }

  #[test]
  fn attend_tpw_bounds_parts_for_long_caches() {
    for max_n in [2048, 4096, 16384] {
      assert!(parts(max_n, 64) <= 16, "{max_n} keys");
    }
    assert_eq!(parts(16384, 64), 16);
  }
}
