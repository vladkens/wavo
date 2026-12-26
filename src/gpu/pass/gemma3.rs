// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::super::{ATTEND_KEYS, Buffer, Channels, Gpu, attend_len, kernels};
use super::Pass;

fn gemma3(gpu: &Gpu) -> &kernels::Gemma3 {
  gpu.kernels.gemma3.get_or_init(|| kernels::Gemma3::new(&gpu.device))
}

/// Parameters for [`Pass::g3_rms_add`].
#[derive(Clone, Copy)]
pub(crate) struct G3RmsAddArgs {
  pub rows: usize,
  pub cols: usize,
  pub offset: usize,
  pub eps: f32,
}

/// Parameters for [`Pass::g3_kv_pack`] and [`Pass::g3_kv_pack_at`].
#[derive(Clone, Copy)]
pub(crate) struct G3KvPackArgs {
  pub rows: usize,
  pub pos: usize,
  pub kv_heads: usize,
  pub hd: usize,
  pub cols: usize,
}

/// Shape and sliding-window parameters for [`Pass::g3_attend`] and [`Pass::g3_attend_lane`].
#[derive(Clone, Copy)]
pub(crate) struct G3AttendArgs {
  /// `[n, cols]`: valid key count and KV cache width.
  pub keys: [usize; 2],
  /// `[rows, stride]` for [`Pass::g3_attend`], or `[lane, stride]` for [`Pass::g3_attend_lane`].
  pub query: [usize; 2],
  /// `[heads, head_dim, group]`.
  pub heads: [usize; 3],
  /// Sliding window width in keys (`0` attends to all keys).
  pub window: usize,
}

impl Pass<'_> {
  /// GeGLU over `rows` rows of `ch`: `out = gelu(gate) · up`, in place when `out` is `up`.
  pub(crate) fn g3_geglu(
    &mut self,
    up: &Buffer,
    gate: &Buffer,
    out: &Buffer,
    rows: usize,
    ch: usize,
  ) {
    let g = gemma3(self.gpu);
    self.run_portable_grid(
      kernels::G3GegluKernel,
      &g.geglu_abi,
      &g.geglu,
      &kernels::G3GegluBind { gl_up: up, gl_gate: gate, gl_out: out },
      &kernels::G3GegluParams { ch: ch as u32 },
      [ch.div_ceil(256), rows, 1],
    );
  }

  /// `x[args.offset..] += RMSNorm(t, w, args.eps)` over `args.rows` rows of `args.cols`, in place
  /// on `x`.
  pub(crate) fn g3_rms_add(&mut self, x: &Buffer, t: &Buffer, w: &Channels, args: G3RmsAddArgs) {
    let g = gemma3(self.gpu);
    self.run_portable_grid(
      kernels::G3RmsAddKernel,
      &g.rms_add_abi,
      &g.rms_add,
      &kernels::G3RmsAddBind { ra_x: x, ra_t: t, ra_w: &w.w },
      &kernels::G3RmsAddParams {
        cols: args.cols as u32,
        offset: args.offset as u32,
        eps: args.eps,
      },
      [args.rows, 1, 1],
    );
  }

  /// `x[offset..offset + n] *= s`.
  pub(crate) fn g3_scale(&mut self, x: &Buffer, offset: usize, n: usize, s: f32) {
    let g = gemma3(self.gpu);
    self.run_portable(
      kernels::G3ScaleKernel,
      &g.scale_abi,
      &g.scale,
      &kernels::G3ScaleBind { sc_x: x },
      &kernels::G3ScaleParams { n: n as u32, factor: s, offset: offset as u32 },
    );
  }

  /// Packs `args.rows` rows of K and V into the F16 cache at positions `args.pos..`, K then V by
  /// position.
  pub(crate) fn g3_kv_pack(&mut self, k: &Buffer, v: &Buffer, cache: &Buffer, args: G3KvPackArgs) {
    self.g3_kv_pack_at(k, v, cache, args, 0);
  }

  /// [`g3_kv_pack`](Self::g3_kv_pack) reading the source rows from `src_row` on, so a batched
  /// lane packs straight out of the batch's K/V without copying its row first.
  pub(crate) fn g3_kv_pack_at(
    &mut self,
    k: &Buffer,
    v: &Buffer,
    cache: &Buffer,
    args: G3KvPackArgs,
    src_row: usize,
  ) {
    let g = gemma3(self.gpu);
    self.run_portable_grid(
      kernels::G3KvPackKernel,
      &g.kv_pack_abi,
      &g.kv_pack,
      &kernels::G3KvPackBind { kp_k: k, kp_v: v, kp_kv: cache },
      &kernels::G3KvPackParams {
        kv_heads: args.kv_heads as u32,
        hd: args.hd as u32,
        cols: args.cols as u32,
        pos: args.pos as u32,
        src_row: src_row as u32,
      },
      [args.kv_heads, args.rows, 1],
    );
  }

  /// Causal GQA attention of `args.query[0]` query rows over the F16 cache, each row over at most
  /// the last `args.window` keys (every key when 0), through `part` (`attend_len` floats).
  pub(crate) fn g3_attend(
    &mut self,
    q: &Buffer,
    kv: &Buffer,
    (part, len): (&Buffer, usize),
    o: &Buffer,
    args: G3AttendArgs,
  ) {
    let [n, cols] = args.keys;
    let [rows, stride] = args.query;
    let [heads, hd, group] = args.heads;
    let scale = 1.0 / (hd as f32).sqrt();
    let per = (len / attend_len(n, heads, hd)).max(1);
    let g = gemma3(self.gpu);
    for first in (0..rows).step_by(per) {
      let r = per.min(rows - first);
      let keys = n + first + r - rows;
      let params = kernels::G3AttendParams {
        keys: keys as u32,
        hd: hd as u32,
        scale,
        cols: cols as u32,
        group: group as u32,
        first: first as u32,
        stride: stride as u32,
        window: args.window as u32,
      };
      self.run_portable_grid(
        kernels::G3AttendKernel,
        &g.attend_abi,
        &g.attend,
        &kernels::G3AttendBind { at_q: q, at_kv: kv, at_part: part, at_o: o },
        &params,
        [keys.div_ceil(ATTEND_KEYS), heads, r],
      );
      if keys > ATTEND_KEYS {
        self.run_portable_grid(
          kernels::G3CombineKernel,
          &g.combine_abi,
          &g.combine,
          &kernels::G3CombineBind { cb_part: part, cb_o: o },
          &params,
          [heads, r, 1],
        );
      }
    }
  }

  /// [`g3_attend`](Self::g3_attend) of one row `args.query[0]` of a batch's queries: `q` rows
  /// `args.query[1]` floats apart, over the cache `kv`, at `args.keys[0]` keys, into row
  /// `args.query[0]` of `o`.
  pub(crate) fn g3_attend_lane(
    &mut self,
    q: &Buffer,
    kv: &Buffer,
    part: &Buffer,
    o: &Buffer,
    args: G3AttendArgs,
  ) {
    let [n, cols] = args.keys;
    let [lane, stride] = args.query;
    let [heads, hd, group] = args.heads;
    let g = gemma3(self.gpu);
    let params = kernels::G3AttendParams {
      keys: n as u32,
      hd: hd as u32,
      scale: 1.0 / (hd as f32).sqrt(),
      cols: cols as u32,
      group: group as u32,
      first: lane as u32,
      stride: stride as u32,
      window: args.window as u32,
    };
    self.run_portable_grid(
      kernels::G3AttendKernel,
      &g.attend_abi,
      &g.attend,
      &kernels::G3AttendBind { at_q: q, at_kv: kv, at_part: part, at_o: o },
      &params,
      [n.div_ceil(ATTEND_KEYS), heads, 1],
    );
    if n > ATTEND_KEYS {
      self.run_portable_grid(
        kernels::G3CombineKernel,
        &g.combine_abi,
        &g.combine,
        &kernels::G3CombineBind { cb_part: part, cb_o: o },
        &params,
        [heads, 1, 1],
      );
    }
  }
}
