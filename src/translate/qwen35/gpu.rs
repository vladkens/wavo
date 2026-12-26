// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use std::sync::Mutex;

use super::config::Config;
use crate::error::Result;
use crate::gguf::Gguf;
use crate::gpu::{
  Buffer, Channels, Epilogue, GemvRmsArgs, Gpu, Linear as GpuLinear, Pass, Q35AttendArgs,
  Q35AttnPrepArgs, Q35ConvArgs, Q35GdnArgs, Q35GdnAt, RmsNormArgs, StackedLinear, StackedOut,
  attend_len,
};
use crate::lanes::MAX_LANES;
use crate::transformer::parallel;

/// Floats of prompt attention scratch at most, unless a single step needs more.
const PART: usize = 1 << 24;

pub(super) struct GpuRecurrent {
  pub(super) state_idx: usize,
  /// Stacked `[attn_qkv | attn_gate | ssm_alpha | ssm_beta]` (`conv_dim + val_dim + 2 *
  /// num_v_heads`).
  pub(super) qkvz: StackedLinear,
  pub(super) conv_w: Buffer,
  pub(super) dt_a: Buffer,
  pub(super) ssm_norm: Buffer,
  pub(super) ssm_out: GpuLinear,
}

pub(super) struct GpuFullAttn {
  pub(super) state_idx: usize,
  pub(super) qkv: StackedLinear,
  pub(super) heads: Buffer,
  pub(super) out: GpuLinear,
}

pub(super) enum GpuLayerKind {
  Recurrent(Box<GpuRecurrent>),
  FullAttn(Box<GpuFullAttn>),
}

pub(super) struct GpuLayer {
  pub(super) norm_attn: Channels,
  pub(super) kind: GpuLayerKind,
  pub(super) norm_ffn: Channels,
  pub(super) up: GpuLinear,
  pub(super) down: GpuLinear,
}

pub(crate) struct GpuModel {
  pub cfg: Config,
  pub(super) layers: Vec<GpuLayer>,
  pub(super) norm: Channels,
  pub(super) embed: GpuLinear,
  pub(super) lm_head: Option<GpuLinear>,
  pub(super) qkvz_stride: usize,
  pub(super) attn_qkv_stride: usize,
  /// Largest stacked-projection scratch width per row when any layer mixes quant types (`0` else).
  pub(super) qkv_scratch_width: usize,
  /// Reusable batched prefill + decode buffers (grown on demand, never shrunk).
  pub(super) batch_cache: Mutex<Option<GpuBatchBuffers>>,
}

pub(crate) struct GpuBuffers {
  pub cols: usize,
  pub x: Buffer,
  pub y: Buffer,
  qkvz: Buffer,
  qkv_scratch: Buffer,
  qkv_conv: Buffer,
  att: Buffer,
  h: Buffer,
  f: Buffer,
  part: Buffer,
  part_len: usize,
  pub logits: Buffer,
  zeros: Buffer,
  rope: Buffer,
  /// Dense recurrent-layer `(conv_state, ssm_state)`.
  recr: Vec<(Buffer, Buffer)>,
  /// Dense full-attention F16 KV cache.
  kv: Vec<Buffer>,
}

/// Buffers for batched single-step decode across `batch` independent cues (`1..=32`).
///
/// Each lane keeps its own recurrent `(conv_state, ssm_state)` and F16 KV slice packed flat at
/// `lane * slice_len`, so all linear projections run through `gemv_batch`, reading quantized
/// weights once per group of up to 8 rows per decode step.
pub(crate) struct GpuBatchBuffers {
  pub batch: usize,
  pub rows: usize,
  pub cols: usize,
  pub(super) x: Buffer,
  pub(super) y: Buffer,
  pub(super) qkvz: Buffer,
  pub(super) qkv_scratch: Buffer,
  pub(super) qkv_conv: Buffer,
  pub(super) att: Buffer,
  pub(super) h: Buffer,
  pub(super) f: Buffer,
  pub(super) part: Buffer,
  pub(super) part_len: usize,
  pub(super) logits: Buffer,
  pub(super) argmax_scratch: Buffer,
  pub(super) zeros: Buffer,
  pub(super) rope: Buffer,
  pub(super) recr: Vec<(Buffer, Buffer)>,
  pub(super) kv: Vec<Buffer>,
}

/// Lanes batched decode may run: capped by both `max_lanes` (clamped to `1..=MAX_LANES`) and the
/// adapter's dedicated VRAM tier (8 lanes up to 11 GiB, unknown, or uncertain, then 12/16/24/32 at
/// 12/16/24/32 GiB).
pub(super) fn batch_lanes(vram: crate::gpu::Vram, max_lanes: usize) -> usize {
  let gib = match vram {
    crate::gpu::Vram::Known(b) => b >> 30,
    crate::gpu::Vram::AtMost(_) | crate::gpu::Vram::Unknown => 0,
  };
  let vram_cap = match gib {
    12..=15 => 12,
    16..=23 => 16,
    24..=31 => 24,
    32.. => 32,
    _ => 8,
  };
  max_lanes.clamp(1, MAX_LANES).min(vram_cap)
}

/// Shrinks `lanes` so every packed-prefill buffer (`r * max_row_elems`, `r` rounded up to 64) and
/// every per-lane buffer (`lanes * max_lane_elems`) fits within `max_binding_bytes`. Stops at `1`
/// without validating whether a single lane alone exceeds `max_binding_bytes`.
pub(super) fn cap_lanes_for_binding(
  lens_desc: &[usize],
  mut lanes: usize,
  max_row_elems: usize,
  max_lane_elems: usize,
  max_binding_bytes: u64,
) -> usize {
  let max_elems = (max_binding_bytes / 4) as usize;
  while lanes > 1 {
    let need_rows_sum: usize = lens_desc.iter().take(lanes).sum();
    let r = need_rows_sum.max(lanes).next_multiple_of(64);
    let rows_ok = r.checked_mul(max_row_elems).is_some_and(|n| n <= max_elems);
    let lanes_ok = lanes.checked_mul(max_lane_elems).is_some_and(|n| n <= max_elems);
    if rows_ok && lanes_ok {
      break;
    }
    lanes -= 1;
  }
  lanes
}

/// Speculative decode steps recorded past a readback: the work of one submission grows with the
/// lane count, so fewer steps are recorded as lanes grow (four at 8, two at 12-16, one from 17).
/// A non-discrete or DX12 adapter, where Windows' ~2 s display watchdog can reset a long
/// submission, keeps one step past 8 lanes.
pub(super) fn decode_ahead(lanes: usize, slow: bool) -> usize {
  if slow && lanes > 8 {
    return 1;
  }
  (32 / lanes.max(1)).clamp(1, 4)
}

impl GpuModel {
  pub fn load(gpu: &Gpu, g: &Gguf, cfg: Config) -> Result<Self> {
    let (d, f) = (cfg.d, cfg.d_ff);
    let channels = |name: &str| gpu.channels(&g.tensor(name, &[d])?.to_f32()?, &vec![0.0; d]);
    let layer = |i: usize| {
      let w = |n: &str, dims: &[usize]| g.tensor(&format!("blk.{i}.{n}"), dims);
      let norm_attn = channels(&format!("blk.{i}.attn_norm.weight"))?;
      let is_r = cfg.recurrent[i];
      let state_idx = cfg.recurrent[..i].iter().filter(|&&r| r == is_r).count();
      let kind = if is_r {
        let qkvz = gpu.linear_grouped(&[
          w("attn_qkv.weight", &[d, cfg.conv_dim()])?,
          w("attn_gate.weight", &[d, cfg.val_dim()])?,
          w("ssm_alpha.weight", &[d, cfg.num_v_heads])?,
          w("ssm_beta.weight", &[d, cfg.num_v_heads])?,
        ])?;
        let conv_w =
          gpu.upload(&w("ssm_conv1d.weight", &[cfg.conv_k, cfg.conv_dim()])?.to_f32()?)?;
        let dt_a_data = [
          w("ssm_dt.bias", &[cfg.num_v_heads])?.to_f32()?,
          w("ssm_a", &[cfg.num_v_heads])?.to_f32()?,
        ]
        .concat();
        let dt_a = gpu.upload(&dt_a_data)?;
        let ssm_norm = gpu.upload(&w("ssm_norm.weight", &[cfg.head_k_dim])?.to_f32()?)?;
        let ssm_out = gpu.linear(&[w("ssm_out.weight", &[cfg.val_dim(), d])?], &[])?;
        GpuLayerKind::Recurrent(Box::new(GpuRecurrent {
          state_idx,
          qkvz,
          conv_w,
          dt_a,
          ssm_norm,
          ssm_out,
        }))
      } else {
        let qkv = gpu.linear_grouped(&[
          w("attn_q.weight", &[d, cfg.attn_q_total()])?,
          w("attn_k.weight", &[d, cfg.attn_kv_dim()])?,
          w("attn_v.weight", &[d, cfg.attn_kv_dim()])?,
        ])?;
        let heads_data = [
          w("attn_q_norm.weight", &[cfg.hd])?.to_f32()?,
          w("attn_k_norm.weight", &[cfg.hd])?.to_f32()?,
        ]
        .concat();
        let heads = gpu.upload(&heads_data)?;
        let out = gpu.linear(&[w("attn_output.weight", &[cfg.attn_q_dim(), d])?], &[])?;
        GpuLayerKind::FullAttn(Box::new(GpuFullAttn { state_idx, qkv, heads, out }))
      };
      let norm_ffn = channels(&format!("blk.{i}.post_attention_norm.weight"))?;
      let up =
        gpu.linear_interleaved(&w("ffn_up.weight", &[d, f])?, &w("ffn_gate.weight", &[d, f])?)?;
      let down = gpu.linear(&[w("ffn_down.weight", &[f, d])?], &[])?;
      Ok(GpuLayer { norm_attn, kind, norm_ffn, up, down })
    };
    let (layers, embed, lm_head) = std::thread::scope(|s| {
      let layers = s.spawn(|| parallel(cfg.layers, layer));
      let embed = gpu.linear(&[g.tensor("token_embd.weight", &[d, cfg.vocab_size])?], &[]);
      let lm_head = if g.dims("output.weight").is_ok() {
        Some(gpu.linear(&[g.tensor("output.weight", &[d, cfg.vocab_size])?], &[]))
      } else {
        None
      };
      let lm_head = lm_head.transpose()?;
      Ok::<_, crate::Error>((layers.join().unwrap()?, embed?, lm_head))
    })?;
    gpu.prepare_gemms();
    let norm = channels("output_norm.weight")?;

    let mut qkvz_stride = cfg.qkvz_dim() + 2 * cfg.num_v_heads;
    let mut attn_qkv_stride = cfg.attn_qkv_stride();
    let mut qkv_scratch_width = 0usize;
    for l in &layers {
      match &l.kind {
        GpuLayerKind::Recurrent(r) => {
          qkvz_stride = r.qkvz.width();
          qkv_scratch_width = qkv_scratch_width.max(r.qkvz.scratch_width());
        }
        GpuLayerKind::FullAttn(a) => {
          attn_qkv_stride = a.qkv.width();
          qkv_scratch_width = qkv_scratch_width.max(a.qkv.scratch_width());
        }
      }
    }
    Ok(Self {
      cfg,
      layers,
      norm,
      embed,
      lm_head,
      qkvz_stride,
      attn_qkv_stride,
      qkv_scratch_width,
      batch_cache: Mutex::new(None),
    })
  }

  pub fn buffers(&self, gpu: &Gpu, rows: usize, cols: usize, table: &[f32]) -> GpuBuffers {
    let c = &self.cfg;
    let r = rows.next_multiple_of(64);
    let part_len = attend_len(cols, c.heads, c.hd);
    let part_len = (rows * part_len).min(PART).max(part_len);
    let rope = gpu.buffer(cols * c.rope_dim);
    gpu.write(&rope, &table[..cols * c.rope_dim]);
    let head = self.lm_head.as_ref().unwrap_or(&self.embed);
    let qkv_stride = self.qkvz_stride.max(self.attn_qkv_stride);
    let att_dim = c.val_dim().max(c.attn_q_dim());
    let n_recr = c.recurrent.iter().filter(|&&is_r| is_r).count();
    let n_kv = c.layers - n_recr;
    let recr = (0..n_recr)
      .map(|_| {
        (
          gpu.buffer(c.conv_dim() * (c.conv_k - 1)),
          gpu.buffer(c.num_v_heads * c.head_k_dim * c.head_k_dim),
        )
      })
      .collect();
    let kv = (0..n_kv).map(|_| gpu.buffer(cols * c.attn_kv_dim())).collect();
    GpuBuffers {
      cols,
      x: gpu.buffer(r * c.d),
      y: gpu.buffer(r * c.d),
      qkvz: gpu.buffer(r * qkv_stride),
      qkv_scratch: gpu.buffer((r * self.qkv_scratch_width).max(1)),
      qkv_conv: gpu.buffer(r * c.conv_dim()),
      att: gpu.buffer(r * att_dim),
      h: gpu.buffer(r * 2 * c.d_ff),
      f: gpu.buffer(r * c.d_ff),
      part: gpu.buffer(part_len),
      part_len,
      logits: gpu.buffer(head.width()),
      zeros: gpu.buffer(c.d),
      rope,
      recr,
      kv,
    }
  }

  pub fn record_embed(
    &self,
    p: &mut Pass,
    b: &GpuBuffers,
    (ids, i): (&Buffer, usize),
    n: usize,
    row: usize,
  ) {
    p.embed_rows(&self.embed, &b.zeros, (&b.x, row), (ids, i), n, 0);
  }

  pub fn record_rows(&self, p: &mut Pass, b: &GpuBuffers, rows: usize, pos: usize) {
    let c = &self.cfg;
    p.layers_range(self.layers.len(), |p, li| {
      let l = &self.layers[li];
      p.rms_norm(&b.x, &l.norm_attn, &b.y, None, RmsNormArgs { rows, cols: c.d, eps: c.rms_eps });
      match &l.kind {
        GpuLayerKind::Recurrent(r) => {
          let (conv_state, ssm_state) = &b.recr[r.state_idx];
          let ba_off = c.qkvz_dim();
          p.gemm_stacked(
            &b.y,
            &r.qkvz,
            StackedOut { dst: &b.qkvz, scratch: &b.qkv_scratch, stride: self.qkvz_stride, rows },
            Epilogue::Bias,
          );
          p.q35_conv_silu(
            &b.qkvz,
            &r.conv_w,
            conv_state,
            &b.qkv_conv,
            Q35ConvArgs {
              rows,
              conv_dim: c.conv_dim(),
              conv_k: c.conv_k,
              in_stride: self.qkvz_stride,
            },
          );
          p.q35_gdn_prep_at(
            &b.qkv_conv,
            &b.qkvz,
            &r.dt_a,
            rows,
            [c.conv_dim(), c.num_k_heads, c.head_k_dim, c.num_v_heads, self.qkvz_stride, ba_off],
            c.rms_eps,
          );
          p.q35_gdn_recur_at(
            &b.qkv_conv,
            &b.qkvz,
            ssm_state,
            &b.att,
            Q35GdnArgs {
              rows,
              dims: [
                c.conv_dim(),
                c.num_k_heads,
                c.head_k_dim,
                c.num_v_heads,
                self.qkvz_stride,
                ba_off,
              ],
            },
            Q35GdnAt { start_row: 0, lane: 0, reset: false },
          );
          p.q35_norm_gated(
            &b.att,
            &b.qkvz,
            &r.ssm_norm,
            rows,
            [c.num_v_heads, c.head_k_dim, self.qkvz_stride, c.conv_dim()],
            c.rms_eps,
          );
          p.gemm(&b.att, &r.ssm_out, &b.x, rows, Epilogue::Residual(1.0));
        }
        GpuLayerKind::FullAttn(a) => {
          let cache = &b.kv[a.state_idx];
          p.gemm_stacked(
            &b.y,
            &a.qkv,
            StackedOut {
              dst: &b.qkvz,
              scratch: &b.qkv_scratch,
              stride: self.attn_qkv_stride,
              rows,
            },
            Epilogue::Bias,
          );
          p.q35_attn_prep(
            &b.qkvz,
            &a.heads,
            &b.rope,
            cache,
            pos,
            Q35AttnPrepArgs {
              rows,
              dims: [c.heads, c.kv_heads, c.hd, c.rope_dim, b.cols, self.attn_qkv_stride],
              eps: c.rms_eps,
            },
          );
          let group = c.heads / c.kv_heads;
          p.q35_attend_gated(
            &b.qkvz,
            cache,
            (&b.part, b.part_len),
            &b.att,
            Q35AttendArgs {
              cache: [pos + rows, b.cols, self.attn_qkv_stride],
              heads: [c.heads, c.hd, group],
              rows,
            },
          );
          p.gemm(&b.att, &a.out, &b.x, rows, Epilogue::Residual(1.0));
        }
      }
      p.rms_norm(&b.x, &l.norm_ffn, &b.y, None, RmsNormArgs { rows, cols: c.d, eps: c.rms_eps });
      p.gemm(&b.y, &l.up, &b.h, rows, Epilogue::Bias);
      p.swiglu_rows_layout(&b.h, &b.f, rows, c.d_ff, true);
      p.gemm(&b.f, &l.down, &b.x, rows, Epilogue::Residual(1.0));
      &b.x
    });
  }

  pub fn record_step(&self, p: &mut Pass, b: &GpuBuffers, token: (&Buffer, usize), pos: usize) {
    let c = &self.cfg;
    p.embed(&self.embed, &b.zeros, &b.x, token, 0);
    for l in &self.layers {
      match &l.kind {
        GpuLayerKind::Recurrent(r) => {
          let (conv_state, ssm_state) = &b.recr[r.state_idx];
          let ba_off = c.qkvz_dim();
          p.gemv_rms_stacked(&b.x, &l.norm_attn, &r.qkvz, &b.qkvz, c.rms_eps);
          p.q35_conv_silu(
            &b.qkvz,
            &r.conv_w,
            conv_state,
            &b.qkv_conv,
            Q35ConvArgs {
              rows: 1,
              conv_dim: c.conv_dim(),
              conv_k: c.conv_k,
              in_stride: self.qkvz_stride,
            },
          );
          p.q35_gdn_prep_at(
            &b.qkv_conv,
            &b.qkvz,
            &r.dt_a,
            1,
            [c.conv_dim(), c.num_k_heads, c.head_k_dim, c.num_v_heads, self.qkvz_stride, ba_off],
            c.rms_eps,
          );
          p.q35_gdn_recur_at(
            &b.qkv_conv,
            &b.qkvz,
            ssm_state,
            &b.att,
            Q35GdnArgs {
              rows: 1,
              dims: [
                c.conv_dim(),
                c.num_k_heads,
                c.head_k_dim,
                c.num_v_heads,
                self.qkvz_stride,
                ba_off,
              ],
            },
            Q35GdnAt { start_row: 0, lane: 0, reset: false },
          );
          p.q35_norm_gated(
            &b.att,
            &b.qkvz,
            &r.ssm_norm,
            1,
            [c.num_v_heads, c.head_k_dim, self.qkvz_stride, c.conv_dim()],
            c.rms_eps,
          );
          p.gemv(&b.att, &r.ssm_out, &b.x, Epilogue::Residual(1.0), 0);
        }
        GpuLayerKind::FullAttn(a) => {
          let cache = &b.kv[a.state_idx];
          p.gemv_rms_stacked(&b.x, &l.norm_attn, &a.qkv, &b.qkvz, c.rms_eps);
          p.q35_attn_prep(
            &b.qkvz,
            &a.heads,
            &b.rope,
            cache,
            pos,
            Q35AttnPrepArgs {
              rows: 1,
              dims: [c.heads, c.kv_heads, c.hd, c.rope_dim, b.cols, self.attn_qkv_stride],
              eps: c.rms_eps,
            },
          );
          let group = c.heads / c.kv_heads;
          p.q35_attend_gated(
            &b.qkvz,
            cache,
            (&b.part, b.part_len),
            &b.att,
            Q35AttendArgs {
              cache: [pos + 1, b.cols, self.attn_qkv_stride],
              heads: [c.heads, c.hd, group],
              rows: 1,
            },
          );
          p.gemv(&b.att, &a.out, &b.x, Epilogue::Residual(1.0), 0);
        }
      }
      p.gemv_rms(&b.x, &l.norm_ffn, &l.up, &b.f, 0, GemvRmsArgs { eps: c.rms_eps, swiglu: true });
      p.gemv(&b.f, &l.down, &b.x, Epilogue::Residual(1.0), 0);
    }
    p.rms_norm(&b.x, &self.norm, &b.y, None, RmsNormArgs { rows: 1, cols: c.d, eps: c.rms_eps });
    let head = self.lm_head.as_ref().unwrap_or(&self.embed);
    p.gemv(&b.y, head, &b.logits, Epilogue::Bias, 0);
  }

  /// Allocates flat per-lane state buffers sized for both packed prefill (`rows` flattened rows)
  /// and batched single-step decode across `batch` lanes.
  pub fn batch_buffers_for(
    &self,
    gpu: &Gpu,
    batch: usize,
    rows: usize,
    cols: usize,
    table: &[f32],
  ) -> GpuBatchBuffers {
    assert!((1..=32).contains(&batch), "qwen35 batch size must be in 1..=32");
    let c = &self.cfg;
    let min_rows = rows.max(batch);
    let r = min_rows.next_multiple_of(64);
    let one_part = attend_len(cols, c.heads, c.hd);
    let part_len = (min_rows * one_part).min(PART).max(batch * one_part);
    let rope = gpu.buffer(cols * c.rope_dim);
    gpu.write(&rope, &table[..cols * c.rope_dim]);
    let head = self.lm_head.as_ref().unwrap_or(&self.embed);
    let qkv_stride = self.qkvz_stride.max(self.attn_qkv_stride);
    let att_dim = c.val_dim().max(c.attn_q_dim());
    let n_recr = c.recurrent.iter().filter(|&&is_r| is_r).count();
    let n_kv = c.layers - n_recr;
    let recr = (0..n_recr)
      .map(|_| {
        (
          gpu.buffer(batch * c.conv_dim() * (c.conv_k - 1)),
          gpu.buffer(batch * c.num_v_heads * c.head_k_dim * c.head_k_dim),
        )
      })
      .collect();
    let kv = (0..n_kv).map(|_| gpu.buffer(batch * cols * c.kv_heads * c.hd)).collect();
    GpuBatchBuffers {
      batch,
      rows: min_rows,
      cols,
      x: gpu.buffer(r * c.d),
      y: gpu.buffer(r * c.d),
      qkvz: gpu.buffer(r * qkv_stride),
      qkv_scratch: gpu.buffer((r * self.qkv_scratch_width).max(1)),
      qkv_conv: gpu.buffer(r * c.conv_dim()),
      att: gpu.buffer(r * att_dim),
      h: gpu.buffer(r * 2 * c.d_ff),
      f: gpu.buffer(r * c.d_ff),
      part: gpu.buffer(part_len),
      part_len,
      logits: gpu.buffer(batch * head.width()),
      argmax_scratch: gpu.buffer(batch * crate::gpu::Q35_ARGMAX_PARTS * 2),
      zeros: gpu.buffer(c.d),
      rope,
      recr,
      kv,
    }
  }
}
