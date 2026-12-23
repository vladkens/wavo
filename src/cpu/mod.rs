// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! CPU dot products for the frontends and decoders, with NEON tiles on aarch64 and AVX2 on x86_64,
//! and the encoders' kernels for the CPU backend.

pub mod conformer;
pub mod gemm;
pub mod ops;
pub mod transformer;

use std::any::Any;
use std::cell::{Cell, UnsafeCell};
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};

use half::f16;
use half::slice::HalfFloatSliceExt;

use crate::error::{Result, bail};
use crate::gguf::{Tensor, Type, q4_codes, q4k_group_dm, q4k_packed, q5_codes};
use crate::{Api, Device, DeviceKind, Kernels};

/// Dot product with 16 independent accumulators (four FMA vectors in flight), summed pairwise so
/// the final reduction also vectorizes.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
  #[cfg(target_arch = "x86_64")]
  if x86::avx2() {
    // SAFETY: the CPU has AVX2 and FMA.
    return unsafe { x86::dot(a, b) };
  }

  let ((a16, a_tail), (b16, b_tail)) = (a.as_chunks::<16>(), b.as_chunks::<16>());
  let mut acc = [0f32; 16];
  for (x, y) in a16.iter().zip(b16) {
    for ((s, x), y) in acc.iter_mut().zip(x).zip(y) {
      *s = x.mul_add(*y, *s);
    }
  }

  for n in [8, 4, 2, 1] {
    let (lo, hi) = acc.split_at_mut(n);
    for (l, h) in lo.iter_mut().zip(&*hi) {
      *l += h;
    }
  }

  acc[0] + a_tail.iter().zip(b_tail).map(|(x, y)| x * y).sum::<f32>()
}

/// The index of the largest value, the first of equal ones, and 0 for an empty slice.
///
/// It compares with `>`, like the decoders' own argmax did: a NaN never beats a number, and as
/// the first value it stays, since nothing compares greater than it.
pub(crate) fn argmax(values: &[f32]) -> usize {
  let mut best = 0;
  for (i, &v) in values.iter().enumerate() {
    if v > values[best] {
      best = i;
    }
  }
  best
}

/// The VNNI the encoders' GEMM takes, for `device`: `", AVX-VNNI"`, `", AVX512-VNNI"` or none.
fn vnni() -> &'static str {
  #[cfg(target_arch = "x86_64")]
  return match x86::vnni() {
    Some(x86::Vnni::Avx) => ", AVX-VNNI",
    Some(x86::Vnni::Avx512) => ", AVX512-VNNI",
    None => "",
  };
  #[allow(unreachable_code)]
  ""
}

/// The code path `tile` and `Q8::rows` take on this CPU: `NEON`, `AVX2+FMA` or `portable`.
pub fn path() -> &'static str {
  #[cfg(target_arch = "x86_64")]
  if x86::avx2() {
    return "AVX2+FMA";
  }

  if cfg!(target_arch = "aarch64") { "NEON" } else { "portable" }
}

/// What `Model::device` reports on the CPU: `CPU (AVX2+FMA, AVX-VNNI, 4 threads)`.
pub fn device() -> &'static Device {
  static DEVICE: OnceLock<Device> = OnceLock::new();
  DEVICE.get_or_init(|| Device {
    name: "CPU".into(),
    api: Api::Cpu,
    kind: DeviceKind::Cpu,
    driver: format!("{}{}, {} threads", path(), vnni(), threads()),
    kernels: Kernels::Cpu,
  })
}

/// Sums physical core counts of non-Efficiency performance levels (level 0 unless named
/// `"Efficiency"`, plus any further level whose name is present and not `"Efficiency"`).
#[cfg(any(target_os = "macos", test))]
fn perf_core_count(levels: &[(u32, Option<&str>)]) -> Option<usize> {
  let mut total = 0usize;
  for (i, &(cpus, name)) in levels.iter().enumerate() {
    if cpus == 0 {
      continue;
    }
    let include = match name {
      Some(name) => !name.eq_ignore_ascii_case("Efficiency"),
      None => i == 0,
    };
    if include {
      total = total.saturating_add(cpus as usize);
    }
  }
  (total > 0).then_some(total)
}

#[cfg(target_os = "macos")]
mod macos {
  use std::ffi::{CStr, c_char, c_int, c_void};
  use std::sync::atomic::{AtomicBool, Ordering};

  static CLI_USER_INITIATED: AtomicBool = AtomicBool::new(false);

  /// `QOS_CLASS_USER_INITIATED` from `<sys/qos.h>`.
  pub const QOS_CLASS_USER_INITIATED: u32 = 0x19;

  unsafe extern "C" {
    fn sysctlbyname(
      name: *const c_char,
      oldp: *mut c_void,
      oldlenp: *mut usize,
      newp: *const c_void,
      newlen: usize,
    ) -> c_int;
    fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
  }

  fn set_user_initiated_qos() {
    // SAFETY: libSystem FFI call with a valid constant QoS class and relative priority 0.
    unsafe {
      let _ = pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
    }
  }

  pub fn user_initiated() {
    CLI_USER_INITIATED.store(true, Ordering::Relaxed);
    set_user_initiated_qos();
  }

  #[derive(Clone, Copy, PartialEq, Eq)]
  pub enum WorkerQos {
    Default,
    UserInitiated,
  }

  pub fn apply_cli_qos(qos: &mut WorkerQos) {
    if *qos == WorkerQos::Default && CLI_USER_INITIATED.load(Ordering::Relaxed) {
      set_user_initiated_qos();
      *qos = WorkerQos::UserInitiated;
    }
  }

  fn sysctl_pos_u32(name: &CStr) -> Option<u32> {
    let mut val: c_int = 0;
    let mut len = std::mem::size_of::<c_int>();
    // SAFETY: `name` is NUL-terminated and `oldp`/`oldlenp` point to `val`.
    let rc = unsafe {
      sysctlbyname(name.as_ptr(), (&mut val as *mut c_int).cast(), &mut len, std::ptr::null(), 0)
    };
    (rc == 0 && len == std::mem::size_of::<c_int>() && val > 0).then_some(val as u32)
  }

  fn sysctl_str<'a>(name: &CStr, buf: &'a mut [u8; 64]) -> Option<&'a str> {
    let mut len = buf.len();
    // SAFETY: `name` is NUL-terminated and `oldp`/`oldlenp` describe `buf`.
    let rc = unsafe {
      sysctlbyname(name.as_ptr(), buf.as_mut_ptr().cast(), &mut len, std::ptr::null(), 0)
    };
    if rc != 0 || len == 0 || len > buf.len() {
      return None;
    }
    let bytes = &buf[..len];
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    std::str::from_utf8(&bytes[..end]).ok()
  }

  pub fn p_cores() -> Option<usize> {
    const LEVELS: [(&CStr, &CStr); 4] = [
      (c"hw.perflevel0.physicalcpu", c"hw.perflevel0.name"),
      (c"hw.perflevel1.physicalcpu", c"hw.perflevel1.name"),
      (c"hw.perflevel2.physicalcpu", c"hw.perflevel2.name"),
      (c"hw.perflevel3.physicalcpu", c"hw.perflevel3.name"),
    ];
    let n = sysctl_pos_u32(c"hw.nperflevels").unwrap_or(1).min(LEVELS.len() as u32) as usize;
    let mut names = [[0u8; 64]; 4];
    let mut levels = [(0u32, None::<&str>); 4];
    for (i, (slot, name_buf)) in levels.iter_mut().zip(&mut names).enumerate().take(n) {
      let (cpu_key, name_key) = LEVELS[i];
      let Some(cpus) = sysctl_pos_u32(cpu_key) else { continue };
      *slot = (cpus, sysctl_str(name_key, name_buf));
    }
    super::perf_core_count(&levels[..n])
  }
}

/// Non-efficiency physical core count on Apple Silicon (`hw.perflevel*.{physicalcpu,name}`), or
/// `threads()` elsewhere.
pub fn p_cores() -> usize {
  static PCORES: OnceLock<usize> = OnceLock::new();
  *PCORES.get_or_init(|| {
    #[cfg(target_os = "macos")]
    if let Some(n) = macos::p_cores() {
      return n.min(threads());
    }
    threads()
  })
}

/// Mark a CLI transcription request as user initiated so macOS can schedule it appropriately.
///
/// On Apple Silicon, QoS influences performance-core placement, but macOS controls core placement
/// and does not guarantee a specific core. This is a no-op on other operating systems.
#[doc(hidden)]
pub fn cli_user_initiated_qos() {
  #[cfg(target_os = "macos")]
  macos::user_initiated();
}

/// Threads for the encoders' kernels: physical cores this process may run on (`taskset` and
/// cgroup limits count), avoiding SMT sibling contention on compute-heavy AVX/VNNI loops.
pub fn threads() -> usize {
  static THREADS: OnceLock<usize> = OnceLock::new();
  *THREADS.get_or_init(|| {
    let avail = std::thread::available_parallelism().map_or(1, |n| n.get());
    #[cfg(target_os = "linux")]
    if let Some(phys) = physical_cores(avail) {
      return phys;
    }
    avail
  })
}

#[cfg(target_os = "linux")]
fn physical_cores(avail: usize) -> Option<usize> {
  let status = std::fs::read_to_string("/proc/self/status").ok()?;
  let list = status.lines().find_map(|l| l.strip_prefix("Cpus_allowed_list:"))?.trim();
  let mut cores = std::collections::HashSet::new();
  for part in list.split(',') {
    let (lo, hi) = match part.split_once('-') {
      Some((a, b)) => (a.trim().parse::<usize>().ok()?, b.trim().parse::<usize>().ok()?),
      None => {
        let c = part.trim().parse::<usize>().ok()?;
        (c, c)
      }
    };
    for cpu in lo..=hi {
      let path = format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
      let core = std::fs::read_to_string(&path)
        .ok()
        .and_then(|s| s.trim().split([',', '-']).next()?.parse::<usize>().ok())
        .unwrap_or(cpu);
      cores.insert(core);
    }
  }
  let n = cores.len();
  (n > 0).then(|| n.min(avail))
}

thread_local! {
  static IN_POOL: Cell<bool> = const { Cell::new(false) };
}

fn in_pool() -> bool {
  IN_POOL.with(Cell::get)
}

#[derive(Clone, Copy)]
struct PoolJob {
  run: fn(*const (), usize),
  ctx: *const (),
}

// SAFETY: `ctx` is read-only shared across the scoped dispatch while the caller waits.
unsafe impl Send for PoolJob {}
unsafe impl Sync for PoolJob {}

#[repr(align(64))]
struct WorkerSlot {
  epoch: AtomicUsize,
  sleeping: AtomicBool,
  job: UnsafeCell<PoolJob>,
  wake_mu: Mutex<()>,
  wake_cv: Condvar,
}

// SAFETY: each slot's `job` is written only by the serialized dispatcher when the worker is idle,
// published via SeqCst store to `gen`, and read by that single worker before decrementing
// `remaining` with Release.
unsafe impl Sync for WorkerSlot {}

struct PoolShared {
  slots: Vec<WorkerSlot>,
  remaining: AtomicUsize,
  caller_waiting: AtomicBool,
  done_mu: Mutex<()>,
  done_cv: Condvar,
  panic: Mutex<Option<Box<dyn Any + Send>>>,
}

struct Pool {
  dispatch: Mutex<()>,
  shared: Arc<PoolShared>,
}

impl Pool {
  fn global() -> &'static Self {
    static POOL: OnceLock<Pool> = OnceLock::new();
    POOL.get_or_init(|| {
      let n = threads().saturating_sub(1);
      let noop = PoolJob { run: |_, _| {}, ctx: std::ptr::null() };
      let slots: Vec<WorkerSlot> = (0..n)
        .map(|_| WorkerSlot {
          epoch: AtomicUsize::new(0),
          sleeping: AtomicBool::new(false),
          job: UnsafeCell::new(noop),
          wake_mu: Mutex::new(()),
          wake_cv: Condvar::new(),
        })
        .collect();
      let shared = Arc::new(PoolShared {
        slots,
        remaining: AtomicUsize::new(0),
        caller_waiting: AtomicBool::new(false),
        done_mu: Mutex::new(()),
        done_cv: Condvar::new(),
        panic: Mutex::new(None),
      });
      for idx in 0..n {
        let shared = Arc::clone(&shared);
        std::thread::Builder::new()
          .name(format!("wavo-cpu-{idx}"))
          .spawn(move || worker_loop(shared, idx))
          .expect("spawn cpu worker");
      }
      Pool { dispatch: Mutex::new(()), shared }
    })
  }

  fn run<F: Fn(usize) + Sync>(&self, workers: usize, f: F) {
    let workers = workers.min(self.shared.slots.len() + 1);
    if workers <= 1 || in_pool() {
      f(0);
      return;
    }
    let _guard = self.dispatch.lock().unwrap_or_else(PoisonError::into_inner);
    let bg = workers - 1;
    let job = PoolJob {
      run: |ctx, id| {
        // SAFETY: `ctx` points to `f` on the caller's stack, which remains live until
        // `remaining` reaches 0 below.
        let f = unsafe { &*(ctx as *const F) };
        f(id);
      },
      ctx: (&f as *const F).cast(),
    };
    self.shared.remaining.store(bg, Ordering::Relaxed);
    for slot in &self.shared.slots[..bg] {
      // SAFETY: previous dispatch waited until `remaining == 0`, so this worker is idle.
      unsafe { *slot.job.get() = job };
      let next = slot.epoch.load(Ordering::Relaxed).wrapping_add(1);
      slot.epoch.store(next, Ordering::SeqCst);
      if slot.sleeping.load(Ordering::SeqCst) {
        let _w = slot.wake_mu.lock().unwrap_or_else(PoisonError::into_inner);
        slot.wake_cv.notify_one();
      }
    }

    IN_POOL.with(|flag| flag.set(true));
    let caller_res = catch_unwind(AssertUnwindSafe(|| f(0)));
    IN_POOL.with(|flag| flag.set(false));

    let mut spins = 0u32;
    while self.shared.remaining.load(Ordering::Acquire) != 0 {
      if spins < 256 {
        std::hint::spin_loop();
        spins += 1;
      } else {
        self.shared.caller_waiting.store(true, Ordering::SeqCst);
        if self.shared.remaining.load(Ordering::SeqCst) != 0 {
          let mut guard = self.shared.done_mu.lock().unwrap_or_else(PoisonError::into_inner);
          while self.shared.remaining.load(Ordering::Acquire) != 0 {
            guard = self.shared.done_cv.wait(guard).unwrap_or_else(PoisonError::into_inner);
          }
        }
        self.shared.caller_waiting.store(false, Ordering::Relaxed);
        break;
      }
    }

    let worker_panic = self.shared.panic.lock().unwrap_or_else(PoisonError::into_inner).take();
    if let Err(payload) = caller_res {
      resume_unwind(payload);
    }
    if let Some(payload) = worker_panic {
      resume_unwind(payload);
    }
  }
}

fn worker_loop(shared: Arc<PoolShared>, idx: usize) {
  let slot = &shared.slots[idx];
  let worker_id = idx + 1;
  let mut seen = 0usize;
  #[cfg(target_os = "macos")]
  let mut qos = macos::WorkerQos::Default;
  loop {
    let mut g = slot.epoch.load(Ordering::Acquire);
    if g == seen {
      for _ in 0..512 {
        std::hint::spin_loop();
        g = slot.epoch.load(Ordering::Acquire);
        if g != seen {
          break;
        }
      }
    }
    if g == seen {
      slot.sleeping.store(true, Ordering::SeqCst);
      g = slot.epoch.load(Ordering::SeqCst);
      if g == seen {
        let mut guard = slot.wake_mu.lock().unwrap_or_else(PoisonError::into_inner);
        while slot.epoch.load(Ordering::Acquire) == seen {
          guard = slot.wake_cv.wait(guard).unwrap_or_else(PoisonError::into_inner);
        }
        g = slot.epoch.load(Ordering::Acquire);
      }
      slot.sleeping.store(false, Ordering::Relaxed);
    }
    seen = g;
    #[cfg(target_os = "macos")]
    macos::apply_cli_qos(&mut qos);
    // SAFETY: written by dispatcher before SeqCst store to `gen` and immutable until `remaining`
    // is decremented with Release below.
    let job = unsafe { *slot.job.get() };
    IN_POOL.with(|flag| flag.set(true));
    let res = catch_unwind(AssertUnwindSafe(|| (job.run)(job.ctx, worker_id)));
    IN_POOL.with(|flag| flag.set(false));
    if let Err(payload) = res {
      let mut p = shared.panic.lock().unwrap_or_else(PoisonError::into_inner);
      if p.is_none() {
        *p = Some(payload);
      }
    }
    if shared.remaining.fetch_sub(1, Ordering::SeqCst) == 1
      && shared.caller_waiting.load(Ordering::SeqCst)
    {
      let _g = shared.done_mu.lock().unwrap_or_else(PoisonError::into_inner);
      shared.done_cv.notify_one();
    }
  }
}

/// Runs `f(scratch, i)` for `i in 0..n` on up to `threads()` pooled workers via an atomic counter.
pub fn par_range<S>(n: usize, init: impl Fn() -> S + Sync, f: impl Fn(&mut S, usize) + Sync) {
  if n == 0 {
    return;
  }
  let spawn = threads().min(n);
  if spawn <= 1 || in_pool() {
    let mut scratch = init();
    for i in 0..n {
      f(&mut scratch, i);
    }
    return;
  }
  let next = AtomicUsize::new(0);
  Pool::global().run(spawn, |_| {
    let mut i = next.fetch_add(1, Ordering::Relaxed);
    if i >= n {
      return;
    }
    let mut scratch = init();
    while i < n {
      f(&mut scratch, i);
      i = next.fetch_add(1, Ordering::Relaxed);
    }
  });
}

/// `f(scratch, item)` for each item, on at most `max_threads` pooled threads (no more than there
/// can be items) that take the next item as they come free, each with its own `scratch` from
/// `init`.
pub fn par_each_n<T: Send, S>(
  max_threads: usize,
  items: impl Iterator<Item = T> + Send,
  init: impl Fn() -> S + Sync,
  f: impl Fn(&mut S, T) + Sync,
) {
  let spawn = max_threads.max(1).min(items.size_hint().1.unwrap_or(usize::MAX));
  if spawn <= 1 || in_pool() {
    let mut items = items;
    let Some(first) = items.next() else { return };
    let mut scratch = init();
    f(&mut scratch, first);
    for item in items {
      f(&mut scratch, item);
    }
    return;
  }
  let items = Mutex::new(items);
  let next = || items.lock().unwrap_or_else(PoisonError::into_inner).next();
  Pool::global().run(spawn, |_| {
    let Some(first) = next() else { return };
    let mut scratch = init();
    f(&mut scratch, first);
    while let Some(item) = next() {
      f(&mut scratch, item);
    }
  });
}

/// `f(scratch, item)` for each item, on `threads` pooled threads (no more than there can be
/// items) that take the next item as they come free, each with its own `scratch` from `init`.
pub fn par_each<T: Send, S>(
  items: impl Iterator<Item = T> + Send,
  init: impl Fn() -> S + Sync,
  f: impl Fn(&mut S, T) + Sync,
) {
  par_each_n(threads(), items, init, f);
}

/// `w` (`k`-long rows) padded with zero rows to a multiple of 4, as `matmul` takes it.
pub fn rows4(mut w: Vec<f32>, k: usize) -> Vec<f32> {
  w.resize((w.len() / k).next_multiple_of(4) * k, 0.0);
  w
}

/// `[frame][row]` dots of the `k`-long rows of `w` (a multiple of 4 rows) with the `k`-long frames
/// of `z`, each equal to `dot(row, frame)`. Frames go in pairs, two rows at a time; a last single
/// frame goes four rows at a time. Either way each loaded chunk serves several dots.
pub fn matmul(w: &[f32], z: &[f32], k: usize) -> Vec<f32> {
  let rows = w.len() / k;
  let mut out = vec![0.0; z.len() / k * rows];
  let pairs = z.chunks_exact(2 * k);
  let last = pairs.remainder();
  for (z, out) in pairs.zip(out.chunks_exact_mut(2 * rows)) {
    for (r, w) in w.chunks_exact(2 * k).enumerate() {
      let [d0, d1] = tile::<2, 2>(w, z, k);
      out[2 * r..][..2].copy_from_slice(&d0);
      out[rows + 2 * r..][..2].copy_from_slice(&d1);
    }
  }

  if !last.is_empty() {
    let out = out.rchunks_exact_mut(rows).next().unwrap();
    for (w, out) in w.chunks_exact(4 * k).zip(out.as_chunks_mut::<4>().0) {
      [*out] = tile::<4, 1>(w, last, k);
    }
  }

  out
}

/// `dot` of `R` rows of `w` with `F` frames of `z` (`[frame][row]`), loading each chunk once. It
/// keeps `dot`'s lanes, fused multiply-adds and pairwise sum, so the results are identical.
#[cfg(target_arch = "aarch64")]
fn tile<const R: usize, const F: usize>(w: &[f32], z: &[f32], k: usize) -> [[f32; R]; F] {
  use std::arch::aarch64::*;
  let (w, z, n) = (&w[..R * k], &z[..F * k], k / 16 * 16);
  // SAFETY: NEON is part of aarch64, and every load reads 4 floats below `n` ≤ k of a row of `w`
  // or a frame of `z`.
  let acc = unsafe {
    let mut acc = [[[vdupq_n_f32(0.0); 4]; R]; F];
    for i in (0..n).step_by(16) {
      for c in 0..4 {
        let wv: [_; R] = std::array::from_fn(|r| vld1q_f32(w.as_ptr().add(r * k + i + 4 * c)));
        for (f, acc) in acc.iter_mut().enumerate() {
          let zv = vld1q_f32(z.as_ptr().add(f * k + i + 4 * c));
          for (a, wv) in acc.iter_mut().zip(wv) {
            a[c] = vfmaq_f32(a[c], wv, zv);
          }
        }
      }
    }

    acc.map(|acc| {
      acc.map(|[a0, a1, a2, a3]| {
        let lanes = vaddq_f32(vaddq_f32(a0, a2), vaddq_f32(a1, a3));
        let pair = vadd_f32(vget_low_f32(lanes), vget_high_f32(lanes));
        vget_lane_f32::<0>(pair) + vget_lane_f32::<1>(pair)
      })
    })
  };
  std::array::from_fn(|f| {
    std::array::from_fn(|r| {
      let (w, z) = (&w[r * k + n..][..k - n], &z[f * k + n..][..k - n]);
      acc[f][r] + w.iter().zip(z).map(|(x, y)| x * y).sum::<f32>()
    })
  })
}

#[cfg(not(target_arch = "aarch64"))]
fn tile<const R: usize, const F: usize>(w: &[f32], z: &[f32], k: usize) -> [[f32; R]; F] {
  #[cfg(target_arch = "x86_64")]
  if x86::avx2() {
    // SAFETY: the CPU has AVX2 and FMA.
    return unsafe { x86::tile(w, z, k) };
  }

  std::array::from_fn(|f| std::array::from_fn(|r| dot(&w[r * k..][..k], &z[f * k..][..k])))
}

/// Weights `[rows][k]` for `matvecs`. Q8_0, Q5_0 and Q4_0 keep signed codes and one f32 scale per
/// 32 weights (`q · d`, exact in f32). Q4_K keeps nibbles and the f32 products `d·scale` and
/// `dmin·min` per 32 (`code · d · scale − dmin · min`, exact in f32). Q4_1 and Q5_1 expand to
/// f32, because each block also has a minimum; the flat length has to be a whole number of
/// blocks, or the last row is short. Q5_K expands to f32: each block has a superblock scale and
/// minimum. Q6_K expands to f32: each weight is a 6-bit code times an i8 scale times the
/// superblock scale. F32 and F16 stay as f32, as the reference reads them.
pub enum Matrix {
  Q8(Q8),
  Q4K(Q4K),
  F32 { k: usize, w: Vec<f32> },
}

impl Matrix {
  pub fn new(t: &Tensor) -> Result<Self> {
    let k = t.dims[0];
    if matches!(t.ty, Type::Q8_0 | Type::Q5_0 | Type::Q4_0) && !k.is_multiple_of(32) {
      bail!("quantized rows of {k} weights are not a multiple of 32");
    }
    let n = t.len();
    // A header alone has no data to hold: the type and shape checks above are all there is to
    // validate, so skip the weight buffers.
    let data = |t: &Tensor| if t.has_data() { t.to_f32() } else { Ok(Vec::new()) };
    Ok(match t.ty {
      Type::F32 | Type::F16 => Self::F32 { k, w: data(t)? },
      Type::Q4_K => Self::Q4K(Q4K::new(t)?),
      Type::Q8_0 => Self::Q8(Q8::new(&[t])?),
      Type::Q5_0 => {
        let mut b = Vec::new();
        t.read(1 << 20, |_, piece| b.extend_from_slice(piece))?;
        let blocks = b.as_chunks::<22>().0;
        let d = blocks.iter().map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32()).collect();
        let q = blocks.iter().flat_map(|b| q5_codes(b).map(|c| (c as i8) - 16)).collect();
        Self::Q8(Q8 { k, q, d })
      }
      Type::Q4_0 => {
        let mut b = Vec::new();
        t.read(1 << 20, |_, piece| b.extend_from_slice(piece))?;
        let blocks = b.as_chunks::<18>().0;
        let d = blocks.iter().map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32()).collect();
        let q = blocks
          .iter()
          .flat_map(|b| {
            let qs: &[u8; 16] = b[2..].try_into().unwrap();
            q4_codes(qs).map(|c| (c as i8) - 8)
          })
          .collect();
        Self::Q8(Q8 { k, q, d })
      }
      ty => {
        // The flat expansion decodes whole blocks: a short buffer panics on the last row.
        let elems = ty.layout().elems;
        if elems > 1 && !n.is_multiple_of(elems) {
          bail!("quantized weights of {n} are not a whole number of blocks");
        }
        Self::F32 { k, w: data(t)? }
      }
    })
  }

  #[cfg(test)]
  pub fn row(&self, r: usize) -> Vec<f32> {
    match self {
      Self::Q8(q8) => q8.row(r),
      Self::Q4K(q4) => q4.row(r),
      Self::F32 { k, w } => w[r * k..][..*k].to_vec(),
    }
  }

  /// Writes row `r` into `out` without allocating.
  pub fn row_into(&self, r: usize, out: &mut [f32]) {
    match self {
      Self::Q8(q8) => q8.row_into(r, out),
      Self::Q4K(q4) => q4.row_into(r, out),
      Self::F32 { k, w } => out.copy_from_slice(&w[r * k..][..*k]),
    }
  }

  pub(crate) fn len(&self) -> usize {
    match self {
      Self::Q8(q8) => q8.q.len() / q8.k,
      Self::Q4K(q4) => q4.q.len() * 2 / q4.k,
      Self::F32 { k, w } => w.len() / k,
    }
  }

  /// Rows from `r0` times `x` into `out`.
  fn rows(&self, r0: usize, x: &[f32], out: &mut [f32]) {
    match self {
      Self::Q8(q8) => q8.rows(r0, x, out),
      Self::Q4K(q4) => q4.rows(r0, x, out),
      Self::F32 { k, w } => {
        for (o, w) in out.iter_mut().zip(w[r0 * k..].chunks_exact(*k)) {
          *o = dot(w, x);
        }
      }
    }
  }
}

/// Q4_K weights `[rows][k]`. `q` holds two nibbles per byte in weight order (low nibble first).
/// `d` and `m` are `d·scale` and `dmin·min` for each flat group of 32. A weight is
/// `code · d − m`, the same f32 as [`Tensor::to_f32`](crate::gguf::Tensor::to_f32).
pub(crate) struct Q4K {
  k: usize,
  q: Vec<u8>,
  d: Vec<f32>,
  m: Vec<f32>,
}

impl Q4K {
  fn new(t: &Tensor) -> Result<Self> {
    let n = t.len();
    if !n.is_multiple_of(256) {
      bail!("Q4_K weights of {n} are not a whole number of blocks");
    }
    // A header alone has no data to hold: skip the weight buffers.
    let (mut q, mut d, mut m) = if t.has_data() {
      (Vec::with_capacity(n / 2), Vec::with_capacity(n / 32), Vec::with_capacity(n / 32))
    } else {
      (Vec::new(), Vec::new(), Vec::new())
    };
    // Pieces of whole 144-byte blocks.
    t.read(144 << 13, |_, piece| {
      for block in piece.as_chunks::<144>().0 {
        q.extend_from_slice(&q4k_packed(block));
        for (dj, mj) in q4k_group_dm(block) {
          d.push(dj);
          m.push(mj);
        }
      }
    })?;
    Ok(Self { k: t.dims[0], q, d, m })
  }

  fn code(&self, flat: usize) -> f32 {
    let byte = self.q[flat / 2];
    let code = if flat.is_multiple_of(2) { byte & 15 } else { byte >> 4 };
    self.d[flat / 32] * code as f32 - self.m[flat / 32]
  }

  #[cfg(test)]
  fn row(&self, r: usize) -> Vec<f32> {
    let mut out = vec![0.0; self.k];
    self.row_into(r, &mut out);
    out
  }

  fn row_into(&self, r: usize, out: &mut [f32]) {
    let base = r * self.k;
    for (i, o) in out.iter_mut().enumerate() {
      *o = self.code(base + i);
    }
  }

  /// Rows from `r0` times `x` into `out`. A row whose width is a multiple of 32 dequantizes in
  /// the AVX2 tile; every other width dequantizes one row and calls [`dot`].
  fn rows(&self, r0: usize, x: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if x86::avx2() && self.k.is_multiple_of(32) {
      // SAFETY: the CPU has AVX2 and FMA, and each row is a whole number of groups of 32.
      return unsafe { x86::q4k_rows(self, r0, x, out) };
    }

    let mut row = vec![0.0; self.k];
    for (i, o) in out.iter_mut().enumerate() {
      let base = (r0 + i) * self.k;
      for (c, w) in row.iter_mut().enumerate() {
        *w = self.code(base + c);
      }
      *o = dot(&row, x);
    }
  }
}

/// Q8_0, Q5_0 and Q4_0 weights `[rows][k]` (k a multiple of 32) as int8 codes and one f32 scale
/// per 32. A Q8_0 code is the file's i8; a Q5_0 code is `code - 16` (−16..=15); a Q4_0 code is
/// `code - 8` (−8..=7). A weight is `q · d`, exact in f32, so every product below equals `dot` on
/// the dequantized row.
pub struct Q8 {
  k: usize,
  q: Vec<i8>,
  d: Vec<f32>,
}

impl Q8 {
  /// The Q8_0 tensors `ts`, of rows of the same length, stacked.
  pub fn new(ts: &[&Tensor]) -> Result<Self> {
    let k = ts[0].dims[0];
    if !k.is_multiple_of(32) {
      bail!("Q8_0 rows of {k} weights are not a multiple of 32");
    }
    if ts.iter().any(|t| t.dims[0] != k) {
      bail!("stacked Q8_0 weights differ in row length");
    }

    let len = ts.iter().map(|t| t.len()).sum::<usize>();
    // A header alone (`Hub::inspect`, `crate::check`) has no data to hold: the shape checks above
    // are all there is to validate, so skip the weight buffers.
    let any_data = ts.iter().any(|t| t.has_data());
    let (mut q, mut d) = if any_data {
      (Vec::with_capacity(len), Vec::with_capacity(len / 32))
    } else {
      (Vec::new(), Vec::new())
    };
    for t in ts {
      // Pieces of whole 34-byte blocks.
      t.read(34 << 15, |_, piece| {
        for b in piece.as_chunks::<34>().0 {
          d.push(f16::from_le_bytes([b[0], b[1]]).to_f32());
          q.extend(b[2..].iter().map(|&v| v as i8));
        }
      })?;
    }

    Ok(Self { k, q, d })
  }

  #[cfg(any(not(target_arch = "aarch64"), test))]
  fn row(&self, r: usize) -> Vec<f32> {
    let mut out = vec![0.0; self.k];
    self.row_into(r, &mut out);
    out
  }

  pub fn row_into(&self, r: usize, out: &mut [f32]) {
    let (q, d) = (&self.q[r * self.k..][..self.k], &self.d[r * self.k / 32..]);
    for ((out, q), &d) in
      out[..self.k].as_chunks_mut::<32>().0.iter_mut().zip(q.as_chunks::<32>().0).zip(d)
    {
      for (o, &q) in out.iter_mut().zip(q) {
        *o = q as f32 * d;
      }
    }
  }

  /// Rows from `r0` times `x` into `out`, four rows per pass over x.
  #[cfg(target_arch = "aarch64")]
  fn rows(&self, r0: usize, x: &[f32], out: &mut [f32]) {
    use std::arch::aarch64::*;
    let k = self.k;
    let (q, d, x) = (&self.q[r0 * k..][..out.len() * k], &self.d[r0 * k / 32..], &x[..k]);
    // SAFETY: NEON is part of aarch64; the loads read 16 int8 of a row of `q` and 4 floats of `x`
    // below k, and a short last group repeats its last row, so every row is inside `q`.
    unsafe {
      for (g, out) in out.chunks_mut(4).enumerate() {
        let row = |j: usize| 4 * g + j.min(out.len() - 1);
        let mut acc = [[vdupq_n_f32(0.0); 4]; 4];
        for i in (0..k).step_by(16) {
          let xs = [0, 1, 2, 3].map(|c| vld1q_f32(x.as_ptr().add(i + 4 * c)));
          for (j, acc) in acc.iter_mut().enumerate() {
            let at = row(j) * k + i;
            let v = vld1q_s8(q.as_ptr().add(at));
            let (lo, hi) = (vmovl_s8(vget_low_s8(v)), vmovl_high_s8(v));
            let w = [vget_low_s16(lo), vget_high_s16(lo), vget_low_s16(hi), vget_high_s16(hi)];
            for (a, (w, x)) in acc.iter_mut().zip(w.into_iter().zip(xs)) {
              let w = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(w)), d[at / 32]);
              *a = vfmaq_f32(*a, w, x);
            }
          }
        }

        for (o, [a0, a1, a2, a3]) in out.iter_mut().zip(acc) {
          let lanes = vaddq_f32(vaddq_f32(a0, a2), vaddq_f32(a1, a3));
          let pair = vadd_f32(vget_low_f32(lanes), vget_high_f32(lanes));
          *o = vget_lane_f32::<0>(pair) + vget_lane_f32::<1>(pair);
        }
      }
    }
  }

  #[cfg(not(target_arch = "aarch64"))]
  fn rows(&self, r0: usize, x: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if x86::avx512f() {
      // SAFETY: the CPU has AVX-512F, AVX2, and FMA.
      return unsafe { x86::rows_avx512(self, r0, x, out) };
    }
    #[cfg(target_arch = "x86_64")]
    if x86::avx2() {
      // SAFETY: the CPU has AVX2 and FMA.
      return unsafe { x86::rows(self, r0, x, out) };
    }

    for (r, o) in out.iter_mut().enumerate() {
      *o = dot(&self.row(r0 + r), x);
    }
  }
}

/// `tile` and `Q8::rows` with AVX2 and FMA, chosen at run time. Like the NEON ones they keep
/// `dot`'s 16 lanes (two 8-float vectors), fused multiply-adds and pairwise sum, so the results
/// are identical. No intrinsics in closures: those would not get the target features.
#[cfg(target_arch = "x86_64")]
mod x86 {
  use std::arch::x86_64::*;

  use super::{OnceLock, Q4K, Q8};

  pub fn avx2() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
  }

  pub fn f16c() -> bool {
    avx2() && is_x86_feature_detected!("f16c")
  }

  pub fn avx512f() -> bool {
    avx2() && is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512dq")
  }

  /// Converts `src` f32 values to IEEE f16 in `dst` using F16C.
  #[target_feature(enable = "avx2,f16c")]
  pub fn f32_to_f16(src: &[f32], dst: &mut [half::f16]) {
    let n = src.len().min(dst.len());
    let n8 = n / 8 * 8;
    for i in (0..n8).step_by(8) {
      // SAFETY: 8 f32 reads and 8 u16 writes below `n8 <= n`.
      unsafe {
        let v = _mm256_loadu_ps(src.as_ptr().add(i));
        let h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(v);
        _mm_storeu_si128(dst.as_mut_ptr().add(i).cast(), h);
      }
    }
    for i in n8..n {
      dst[i] = half::f16::from_f32(src[i]);
    }
  }

  /// Rounds `src` to IEEE f16 and back to f32 into `dst` using F16C.
  #[target_feature(enable = "avx2,f16c")]
  pub fn round_f16(src: &[f32], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    let n8 = n / 8 * 8;
    for i in (0..n8).step_by(8) {
      // SAFETY: 8 f32 reads and 8 f32 writes below `n8 <= n`.
      unsafe {
        let v = _mm256_loadu_ps(src.as_ptr().add(i));
        let h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(v);
        let r = _mm256_cvtph_ps(h);
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), r);
      }
    }
    for i in n8..n {
      dst[i] = half::f16::from_f32(src[i]).to_f32();
    }
  }

  /// Converts `src` f16 values to f32 in `dst` using F16C.
  #[target_feature(enable = "avx2,f16c")]
  pub fn f16_to_f32(src: &[half::f16], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    let n8 = n / 8 * 8;
    for i in (0..n8).step_by(8) {
      // SAFETY: 8 u16 reads and 8 f32 writes below `n8 <= n`.
      unsafe {
        let h = _mm_loadu_si128(src.as_ptr().add(i).cast());
        let v = _mm256_cvtph_ps(h);
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), v);
      }
    }
    for i in n8..n {
      dst[i] = src[i].to_f32();
    }
  }

  /// Exact 16-lane `dot(a, b_f16_as_f32)` with AVX2+FMA+F16C.
  #[target_feature(enable = "avx2,fma,f16c")]
  pub fn dot_f32_f16(a: &[f32], b: &[half::f16]) -> f32 {
    let n = a.len().min(b.len());
    let n16 = n / 16 * 16;
    let mut acc = [_mm256_setzero_ps(); 2];
    for i in (0..n16).step_by(16) {
      // SAFETY: 16 f32 reads and 16 u16 reads below `n16 <= n`.
      unsafe {
        let x0 = _mm256_loadu_ps(a.as_ptr().add(i));
        let x1 = _mm256_loadu_ps(a.as_ptr().add(i + 8));
        let y0 = _mm256_cvtph_ps(_mm_loadu_si128(b.as_ptr().add(i).cast()));
        let y1 = _mm256_cvtph_ps(_mm_loadu_si128(b.as_ptr().add(i + 8).cast()));
        acc[0] = _mm256_fmadd_ps(x0, y0, acc[0]);
        acc[1] = _mm256_fmadd_ps(x1, y1, acc[1]);
      }
    }
    sum(acc[0], acc[1]) + a[n16..n].iter().zip(&b[n16..n]).map(|(x, y)| x * y.to_f32()).sum::<f32>()
  }

  /// `o[i] += s * v[i].to_f32()` with AVX2+FMA+F16C.
  #[target_feature(enable = "avx2,fma,f16c")]
  pub fn axpy_f16(o: &mut [f32], s: f32, v: &[half::f16]) {
    let n = o.len().min(v.len());
    let n8 = n / 8 * 8;
    let sv = _mm256_set1_ps(s);
    for i in (0..n8).step_by(8) {
      // SAFETY: 8 f32 reads/writes and 8 u16 reads below `n8 <= n`.
      unsafe {
        let ov = _mm256_loadu_ps(o.as_ptr().add(i));
        let vv = _mm256_cvtph_ps(_mm_loadu_si128(v.as_ptr().add(i).cast()));
        _mm256_storeu_ps(o.as_mut_ptr().add(i), _mm256_fmadd_ps(sv, vv, ov));
      }
    }
    for i in n8..n {
      o[i] += s * v[i].to_f32();
    }
  }

  /// The `vpdpwssd` of the encoders' i16 GEMM tile on 256-bit vectors.
  #[derive(Clone, Copy, PartialEq, Eq)]
  pub enum Vnni {
    /// AVX-VNNI (VEX): Intel since Alder Lake, AMD since Zen 5.
    Avx,
    /// AVX512-VNNI with AVX512VL (EVEX): Intel's servers since Cascade Lake, AMD's Zen 4.
    Avx512,
  }

  /// The VNNI on this CPU with AVX2 and FMA, unless `WAVO_KERNELS=portable` asks for the f32 tile.
  pub fn vnni() -> Option<Vnni> {
    static VNNI: OnceLock<Option<Vnni>> = OnceLock::new();
    *VNNI.get_or_init(|| {
      if !avx2() || std::env::var_os("WAVO_KERNELS").is_some_and(|v| v == "portable") {
        return None;
      }

      if is_x86_feature_detected!("avxvnni") {
        return Some(Vnni::Avx);
      }

      let avx512 = is_x86_feature_detected!("avx512vnni")
        && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("avx512dq");
      avx512.then_some(Vnni::Avx512)
    })
  }

  /// `dot`'s pairwise sum of 16 lanes, 0..8 in `a` and 8..16 in `b`.
  #[target_feature(enable = "avx2,fma")]
  fn sum(a: __m256, b: __m256) -> f32 {
    let s = _mm256_add_ps(a, b);
    let s = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps::<1>(s));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    _mm_cvtss_f32(s) + _mm_cvtss_f32(_mm_shuffle_ps::<1>(s, s))
  }

  /// `dot` without `mul_add`'s libm call.
  #[target_feature(enable = "avx2,fma")]
  pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len()) / 16 * 16;
    let mut acc = [_mm256_setzero_ps(); 2];
    for i in (0..n).step_by(16) {
      for (c, acc) in acc.iter_mut().enumerate() {
        // SAFETY: 8 floats below `n` of `a` and of `b`.
        let (x, y) = unsafe {
          (_mm256_loadu_ps(a.as_ptr().add(i + 8 * c)), _mm256_loadu_ps(b.as_ptr().add(i + 8 * c)))
        };
        *acc = _mm256_fmadd_ps(x, y, *acc);
      }
    }

    sum(acc[0], acc[1]) + a[n..].iter().zip(&b[n..]).map(|(x, y)| x * y).sum::<f32>()
  }

  #[target_feature(enable = "avx2,fma")]
  pub fn tile<const R: usize, const F: usize>(w: &[f32], z: &[f32], k: usize) -> [[f32; R]; F] {
    let (w, z, n) = (&w[..R * k], &z[..F * k], k / 16 * 16);
    let mut acc = [[[_mm256_setzero_ps(); 2]; R]; F];
    for i in (0..n).step_by(16) {
      for c in 0..2 {
        let mut wv = [_mm256_setzero_ps(); R];
        for (r, v) in wv.iter_mut().enumerate() {
          // SAFETY: 8 floats below `n` ≤ k of a row of `w`.
          *v = unsafe { _mm256_loadu_ps(w.as_ptr().add(r * k + i + 8 * c)) };
        }

        for (f, acc) in acc.iter_mut().enumerate() {
          // SAFETY: 8 floats below `n` ≤ k of a frame of `z`.
          let zv = unsafe { _mm256_loadu_ps(z.as_ptr().add(f * k + i + 8 * c)) };
          for (a, wv) in acc.iter_mut().zip(wv) {
            a[c] = _mm256_fmadd_ps(wv, zv, a[c]);
          }
        }
      }
    }

    let mut out = [[0.0; R]; F];
    for (f, out) in out.iter_mut().enumerate() {
      for (r, out) in out.iter_mut().enumerate() {
        let (w, z) = (&w[r * k + n..][..k - n], &z[f * k + n..][..k - n]);
        let tail = w.iter().zip(z).map(|(x, y)| x * y).sum::<f32>();
        *out = sum(acc[f][r][0], acc[f][r][1]) + tail;
      }
    }

    out
  }

  /// Single-head attention over f16 K/V cache `[n][128]` with `qh` and `out` kept in 8 ZMM
  /// registers across the entire key/value loops. Bit-exact with `dot_f32_f16` + `axpy_f16`.
  #[target_feature(enable = "avx512f,avx512dq,avx2,fma")]
  pub fn attend_head_f16_128_avx512(
    q: &[f32],
    k: &[half::f16],
    v: &[half::f16],
    n: usize,
    scale: f32,
    scores: &mut [f32],
    out: &mut [f32],
  ) {
    // SAFETY: q and out have 128 floats, k and v have n * 128 f16s, scores has n floats.
    unsafe {
      let mut qh = [_mm512_setzero_ps(); 8];
      for (r, qv) in qh.iter_mut().enumerate() {
        let raw = _mm512_loadu_ps(q.as_ptr().add(r * 16));
        let h = _mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(raw);
        *qv = _mm512_cvtph_ps(h);
      }

      let kp = k.as_ptr();
      for j in 0..n {
        let row = kp.add(j * 128);
        let mut acc = _mm512_setzero_ps();
        for (r, &qv) in qh.iter().enumerate() {
          let kv = _mm512_cvtph_ps(_mm256_loadu_si256(row.add(r * 16).cast()));
          acc = _mm512_fmadd_ps(qv, kv, acc);
        }
        let lo = _mm512_castps512_ps256(acc);
        let hi = _mm512_extractf32x8_ps::<1>(acc);
        *scores.get_unchecked_mut(j) = sum(lo, hi);
      }

      super::ops::softmax_row_avx2(&mut scores[..n], scale);

      let mut ov = [_mm512_setzero_ps(); 8];
      let vp = v.as_ptr();
      for j in 0..n {
        let sv = _mm512_set1_ps(*scores.get_unchecked(j));
        let row = vp.add(j * 128);
        for (r, o) in ov.iter_mut().enumerate() {
          let vv = _mm512_cvtph_ps(_mm256_loadu_si256(row.add(r * 16).cast()));
          *o = _mm512_fmadd_ps(sv, vv, *o);
        }
      }
      for (r, &o) in ov.iter().enumerate() {
        _mm512_storeu_ps(out.as_mut_ptr().add(r * 16), o);
      }
    }
  }

  /// Exact 16-lane Q8_0 matvec with AVX-512F: processes 4 rows per pass over `x`, stepping by 32
  /// elements so each block's scale is loaded once, matching `dot` bit-for-bit.
  #[target_feature(enable = "avx512f,avx512dq,avx2,fma")]
  pub fn rows_avx512(q8: &Q8, r0: usize, x: &[f32], out: &mut [f32]) {
    let k = q8.k;
    let blocks = k / 32;
    let (q, d, x) = (&q8.q[r0 * k..][..out.len() * k], &q8.d[r0 * blocks..], &x[..k]);
    let n = out.len();
    let done4 = n / 4 * 4;
    for (g, out) in out[..done4].as_chunks_mut::<4>().0.iter_mut().enumerate() {
      let base = 4 * g;
      // SAFETY: `base + 3 < n`, every offset `32 * blk + 16 < k` is in bounds.
      unsafe {
        let qp = [0, 1, 2, 3].map(|j| q.as_ptr().add((base + j) * k));
        let dp = [0, 1, 2, 3].map(|j| d.as_ptr().add((base + j) * blocks));
        let xp = x.as_ptr();
        let mut acc = [_mm512_setzero_ps(); 4];
        for blk in 0..blocks {
          let x0 = _mm512_loadu_ps(xp.add(32 * blk));
          let x1 = _mm512_loadu_ps(xp.add(32 * blk + 16));
          for j in 0..4 {
            let scale = _mm512_set1_ps(*dp[j].add(blk));
            let v0 =
              _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(qp[j].add(32 * blk).cast())));
            let v1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
              qp[j].add(32 * blk + 16).cast(),
            )));
            acc[j] = _mm512_fmadd_ps(_mm512_mul_ps(v0, scale), x0, acc[j]);
            acc[j] = _mm512_fmadd_ps(_mm512_mul_ps(v1, scale), x1, acc[j]);
          }
        }
        for (o, a) in out.iter_mut().zip(acc) {
          *o = sum(_mm512_castps512_ps256(a), _mm512_extractf32x8_ps::<1>(a));
        }
      }
    }
    for (r, o) in out[done4..].iter_mut().enumerate() {
      let row = done4 + r;
      // SAFETY: `row < n`, every offset `32 * blk + 16 < k` is in bounds.
      unsafe {
        let qp = q.as_ptr().add(row * k);
        let dp = d.as_ptr().add(row * blocks);
        let xp = x.as_ptr();
        let mut acc = _mm512_setzero_ps();
        for blk in 0..blocks {
          let x0 = _mm512_loadu_ps(xp.add(32 * blk));
          let x1 = _mm512_loadu_ps(xp.add(32 * blk + 16));
          let scale = _mm512_set1_ps(*dp.add(blk));
          let v0 =
            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(qp.add(32 * blk).cast())));
          let v1 =
            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(qp.add(32 * blk + 16).cast())));
          acc = _mm512_fmadd_ps(_mm512_mul_ps(v0, scale), x0, acc);
          acc = _mm512_fmadd_ps(_mm512_mul_ps(v1, scale), x1, acc);
        }
        *o = sum(_mm512_castps512_ps256(acc), _mm512_extractf32x8_ps::<1>(acc));
      }
    }
  }

  /// AVX512-VNNI + AVX512BW Q8_0 matvec over pre-quantized `x` (`xq` i16 + `xd` f32 per 32),
  /// 4 rows at a time.
  #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vnni,avx2,fma")]
  pub fn rows_vnni_avx512(q8: &Q8, r0: usize, xq: &[i16], xd: &[f32], out: &mut [f32]) {
    let k = q8.k;
    let blocks = k / 32;
    let (q, d) = (&q8.q[r0 * k..][..out.len() * k], &q8.d[r0 * blocks..]);
    let n = out.len();
    let done4 = n / 4 * 4;
    for (g, out) in out[..done4].as_chunks_mut::<4>().0.iter_mut().enumerate() {
      let base = 4 * g;
      // SAFETY: `base + 3 < n`, every `32 * blk + 32 <= k` is in bounds.
      unsafe {
        let qp = [0, 1, 2, 3].map(|j| q.as_ptr().add((base + j) * k));
        let dp = [0, 1, 2, 3].map(|j| d.as_ptr().add((base + j) * blocks));
        let xqp = xq.as_ptr();
        let xdp = xd.as_ptr();
        let mut acc = [_mm512_setzero_ps(); 4];
        let zero = _mm512_setzero_si512();
        for blk in 0..blocks {
          let xv = _mm512_loadu_si512(xqp.add(32 * blk).cast());
          let dx = *xdp.add(blk);
          for j in 0..4 {
            let w = _mm512_cvtepi8_epi16(_mm256_loadu_si256(qp[j].add(32 * blk).cast()));
            let p = _mm512_dpwssd_epi32(zero, w, xv);
            let s = _mm512_set1_ps(dx * *dp[j].add(blk));
            acc[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p), s, acc[j]);
          }
        }
        for (o, a) in out.iter_mut().zip(acc) {
          *o = sum(_mm512_castps512_ps256(a), _mm512_extractf32x8_ps::<1>(a));
        }
      }
    }
    for (r, o) in out[done4..].iter_mut().enumerate() {
      let row = done4 + r;
      // SAFETY: `row < n`, every `32 * blk + 32 <= k` is in bounds.
      unsafe {
        let qp = q.as_ptr().add(row * k);
        let dp = d.as_ptr().add(row * blocks);
        let xqp = xq.as_ptr();
        let xdp = xd.as_ptr();
        let mut acc = _mm512_setzero_ps();
        let zero = _mm512_setzero_si512();
        for blk in 0..blocks {
          let xv = _mm512_loadu_si512(xqp.add(32 * blk).cast());
          let dx = *xdp.add(blk);
          let w = _mm512_cvtepi8_epi16(_mm256_loadu_si256(qp.add(32 * blk).cast()));
          let p = _mm512_dpwssd_epi32(zero, w, xv);
          let s = _mm512_set1_ps(dx * *dp.add(blk));
          acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p), s, acc);
        }
        *o = sum(_mm512_castps512_ps256(acc), _mm512_extractf32x8_ps::<1>(acc));
      }
    }
  }

  pub fn avx512_vnni_bw() -> bool {
    vnni() == Some(Vnni::Avx512)
      && is_x86_feature_detected!("avx512f")
      && is_x86_feature_detected!("avx512bw")
      && is_x86_feature_detected!("avx512dq")
  }

  /// AVX-VNNI (256-bit) Q8_0 matvec over pre-quantized `x` (`xq` i16 + `xd` f32 per 32),
  /// 4 rows at a time.
  #[target_feature(enable = "avx2,fma,avxvnni")]
  pub fn rows_vnni_avx2(q8: &Q8, r0: usize, xq: &[i16], xd: &[f32], out: &mut [f32]) {
    let k = q8.k;
    let blocks = k / 32;
    let (q, d) = (&q8.q[r0 * k..][..out.len() * k], &q8.d[r0 * blocks..]);
    let n = out.len();
    let done4 = n / 4 * 4;
    for (g, out) in out[..done4].as_chunks_mut::<4>().0.iter_mut().enumerate() {
      let base = 4 * g;
      // SAFETY: `base + 3 < n`, every `32 * blk + 32 <= k` is in bounds.
      unsafe {
        let qp = [0, 1, 2, 3].map(|j| q.as_ptr().add((base + j) * k));
        let dp = [0, 1, 2, 3].map(|j| d.as_ptr().add((base + j) * blocks));
        let xqp = xq.as_ptr();
        let xdp = xd.as_ptr();
        let mut acc = [_mm256_setzero_ps(); 4];
        let zero = _mm256_setzero_si256();
        for blk in 0..blocks {
          let xv0 = _mm256_loadu_si256(xqp.add(32 * blk).cast());
          let xv1 = _mm256_loadu_si256(xqp.add(32 * blk + 16).cast());
          let dx = *xdp.add(blk);
          for j in 0..4 {
            let w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(qp[j].add(32 * blk).cast()));
            let w1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(qp[j].add(32 * blk + 16).cast()));
            let p = _mm256_dpwssd_avx_epi32(_mm256_dpwssd_avx_epi32(zero, w0, xv0), w1, xv1);
            let s = _mm256_set1_ps(dx * *dp[j].add(blk));
            acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), s, acc[j]);
          }
        }
        for (o, a) in out.iter_mut().zip(acc) {
          *o = sum(a, _mm256_setzero_ps());
        }
      }
    }
    for (r, o) in out[done4..].iter_mut().enumerate() {
      let row = done4 + r;
      // SAFETY: `row < n`, every `32 * blk + 32 <= k` is in bounds.
      unsafe {
        let qp = q.as_ptr().add(row * k);
        let dp = d.as_ptr().add(row * blocks);
        let xqp = xq.as_ptr();
        let xdp = xd.as_ptr();
        let mut acc = _mm256_setzero_ps();
        let zero = _mm256_setzero_si256();
        for blk in 0..blocks {
          let xv0 = _mm256_loadu_si256(xqp.add(32 * blk).cast());
          let xv1 = _mm256_loadu_si256(xqp.add(32 * blk + 16).cast());
          let dx = *xdp.add(blk);
          let w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(qp.add(32 * blk).cast()));
          let w1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(qp.add(32 * blk + 16).cast()));
          let p = _mm256_dpwssd_avx_epi32(_mm256_dpwssd_avx_epi32(zero, w0, xv0), w1, xv1);
          let s = _mm256_set1_ps(dx * *dp.add(blk));
          acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), s, acc);
        }
        *o = sum(acc, _mm256_setzero_ps());
      }
    }
  }

  /// Single-head attention over f16 K/V cache `[n][hd]` in one AVX2+FMA+F16C function (no
  /// per-position feature checks or function calls), bit-exact with `dot_f32_f16` + `axpy_f16`.
  #[allow(clippy::too_many_arguments)]
  #[target_feature(enable = "avx2,fma,f16c")]
  pub fn attend_head_f16_avx2(
    q: &[f32],
    k: &[half::f16],
    v: &[half::f16],
    n: usize,
    hd: usize,
    scale: f32,
    scores: &mut [f32],
    out: &mut [f32],
  ) {
    let mut qh = [0.0f32; 128];
    let qh = &mut qh[..hd];
    round_f16(&q[..hd], qh);
    let n16 = hd / 16 * 16;
    // SAFETY: qh, out have `hd` floats, k and v have `n * hd` f16s, scores has `n` floats.
    unsafe {
      let qp = qh.as_ptr();
      let kp = k.as_ptr();
      for j in 0..n {
        let row = kp.add(j * hd);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0;
        while i < n16 {
          let x0 = _mm256_loadu_ps(qp.add(i));
          let x1 = _mm256_loadu_ps(qp.add(i + 8));
          let y0 = _mm256_cvtph_ps(_mm_loadu_si128(row.add(i).cast()));
          let y1 = _mm256_cvtph_ps(_mm_loadu_si128(row.add(i + 8).cast()));
          acc0 = _mm256_fmadd_ps(x0, y0, acc0);
          acc1 = _mm256_fmadd_ps(x1, y1, acc1);
          i += 16;
        }
        let mut s = sum(acc0, acc1);
        for ii in n16..hd {
          s += *qp.add(ii) * (*row.add(ii)).to_f32();
        }
        *scores.get_unchecked_mut(j) = s;
      }

      super::ops::softmax_row_avx2(&mut scores[..n], scale);

      let op = out.as_mut_ptr();
      let vp = v.as_ptr();
      out[..hd].fill(0.0);
      let n8 = hd / 8 * 8;
      for j in 0..n {
        let sv = _mm256_set1_ps(*scores.get_unchecked(j));
        let row = vp.add(j * hd);
        let mut i = 0;
        while i < n8 {
          let ov = _mm256_loadu_ps(op.add(i));
          let vv = _mm256_cvtph_ps(_mm_loadu_si128(row.add(i).cast()));
          _mm256_storeu_ps(op.add(i), _mm256_fmadd_ps(sv, vv, ov));
          i += 8;
        }
        for ii in n8..hd {
          *op.add(ii) += *scores.get_unchecked(j) * (*row.add(ii)).to_f32();
        }
      }
    }
  }

  #[target_feature(enable = "avx2,fma")]
  pub fn rows(q8: &Q8, r0: usize, x: &[f32], out: &mut [f32]) {
    let k = q8.k;
    let blocks = k / 32;
    let (q, d, x) = (&q8.q[r0 * k..][..out.len() * k], &q8.d[r0 * blocks..], &x[..k]);
    let n = out.len();
    let done4 = n / 4 * 4;
    for (g, out) in out[..done4].as_chunks_mut::<4>().0.iter_mut().enumerate() {
      let base = 4 * g;
      // SAFETY: `base + 3 < n`, every offset `i + 8 < k` is in bounds.
      unsafe {
        let qp = [0, 1, 2, 3].map(|j| q.as_ptr().add((base + j) * k));
        let dp = [0, 1, 2, 3].map(|j| d.as_ptr().add((base + j) * blocks));
        let xp = x.as_ptr();
        let mut acc = [[_mm256_setzero_ps(); 2]; 4];
        for i in (0..k).step_by(16) {
          let x0 = _mm256_loadu_ps(xp.add(i));
          let x1 = _mm256_loadu_ps(xp.add(i + 8));
          let blk = i / 32;
          for j in 0..4 {
            let v = _mm_loadu_si128(qp[j].add(i).cast());
            let scale = _mm256_set1_ps(*dp[j].add(blk));
            let lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
            let hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(v)));
            acc[j][0] = _mm256_fmadd_ps(_mm256_mul_ps(lo, scale), x0, acc[j][0]);
            acc[j][1] = _mm256_fmadd_ps(_mm256_mul_ps(hi, scale), x1, acc[j][1]);
          }
        }
        for (o, [a, b]) in out.iter_mut().zip(acc) {
          *o = sum(a, b);
        }
      }
    }
    for (r, o) in out[done4..].iter_mut().enumerate() {
      let row = done4 + r;
      // SAFETY: `row < n`, every offset `i + 8 < k` is in bounds.
      unsafe {
        let qp = q.as_ptr().add(row * k);
        let dp = d.as_ptr().add(row * blocks);
        let xp = x.as_ptr();
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        for i in (0..k).step_by(16) {
          let x0 = _mm256_loadu_ps(xp.add(i));
          let x1 = _mm256_loadu_ps(xp.add(i + 8));
          let v = _mm_loadu_si128(qp.add(i).cast());
          let scale = _mm256_set1_ps(*dp.add(i / 32));
          let lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
          let hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(v)));
          a0 = _mm256_fmadd_ps(_mm256_mul_ps(lo, scale), x0, a0);
          a1 = _mm256_fmadd_ps(_mm256_mul_ps(hi, scale), x1, a1);
        }
        *o = sum(a0, a1);
      }
    }
  }

  /// `dot` of Q4_K rows: each group of 32 is `code · d − m` in registers, then the same 16-wide
  /// FMAs as [`dot`](super::dot). A short last group of rows repeats its last row.
  #[target_feature(enable = "avx2,fma")]
  pub fn q4k_rows(q4: &Q4K, r0: usize, x: &[f32], out: &mut [f32]) {
    let k = q4.k;
    let (q, d, m, x) = (&q4.q, &q4.d, &q4.m, &x[..k]);
    let nib = _mm_set1_epi8(0x0f);
    for (g, out) in out.chunks_mut(4).enumerate() {
      let mut acc = [[_mm256_setzero_ps(); 2]; 4];
      for i in (0..k).step_by(32) {
        // SAFETY: 32 floats of `x` below k.
        let xs = unsafe {
          [
            _mm256_loadu_ps(x.as_ptr().add(i)),
            _mm256_loadu_ps(x.as_ptr().add(i + 8)),
            _mm256_loadu_ps(x.as_ptr().add(i + 16)),
            _mm256_loadu_ps(x.as_ptr().add(i + 24)),
          ]
        };
        for (j, acc) in acc.iter_mut().enumerate() {
          let flat = (r0 + 4 * g + j.min(out.len() - 1)) * k + i;
          let scale = _mm256_set1_ps(d[flat / 32]);
          let min = _mm256_set1_ps(m[flat / 32]);
          for (half, xs) in xs.as_chunks::<2>().0.iter().enumerate() {
            let at = flat + 16 * half;
            // SAFETY: eight nibble bytes, weights `at..at + 16`, inside `q`. `movq` has no
            // alignment requirement.
            let raw = unsafe { _mm_loadl_epi64(q.as_ptr().add(at / 2).cast()) };
            let lo = _mm_and_si128(raw, nib);
            let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), nib);
            let seq = _mm_unpacklo_epi8(lo, hi);
            let c0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(seq));
            let c1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(seq)));
            let w0 = _mm256_sub_ps(_mm256_mul_ps(c0, scale), min);
            let w1 = _mm256_sub_ps(_mm256_mul_ps(c1, scale), min);
            acc[0] = _mm256_fmadd_ps(w0, xs[0], acc[0]);
            acc[1] = _mm256_fmadd_ps(w1, xs[1], acc[1]);
          }
        }
      }

      for (o, [a, b]) in out.iter_mut().zip(acc) {
        *o = sum(a, b);
      }
    }
  }
}

/// Converts `src` f32 values to IEEE f16 in `dst`.
pub fn f32_to_f16(src: &[f32], dst: &mut [f16]) {
  #[cfg(target_arch = "x86_64")]
  if x86::f16c() {
    // SAFETY: the CPU has AVX2 and F16C.
    return unsafe { x86::f32_to_f16(src, dst) };
  }
  dst.convert_from_f32_slice(src);
}

/// Rounds `src` to IEEE f16 and back to f32 into `dst`.
pub fn round_f16(src: &[f32], dst: &mut [f32]) {
  #[cfg(target_arch = "x86_64")]
  if x86::f16c() {
    // SAFETY: the CPU has AVX2 and F16C.
    return unsafe { x86::round_f16(src, dst) };
  }
  let n = src.len().min(dst.len());
  let mut tmp = [f16::ZERO; 128];
  let mut off = 0;
  while off < n {
    let chunk = (n - off).min(128);
    tmp[..chunk].convert_from_f32_slice(&src[off..off + chunk]);
    tmp[..chunk].convert_to_f32_slice(&mut dst[off..off + chunk]);
    off += chunk;
  }
}

/// Converts `src` f16 values to f32 in `dst`.
pub fn f16_to_f32(src: &[f16], dst: &mut [f32]) {
  #[cfg(target_arch = "x86_64")]
  if x86::f16c() {
    // SAFETY: the CPU has AVX2 and F16C.
    return unsafe { x86::f16_to_f32(src, dst) };
  }
  src.convert_to_f32_slice(dst);
}

/// Dot product of `a` (f32) and `b` (f16), matching `dot` over `b` converted to f32.
pub fn dot_f32_f16(a: &[f32], b: &[f16]) -> f32 {
  #[cfg(target_arch = "x86_64")]
  if x86::f16c() {
    // SAFETY: the CPU has AVX2, FMA, and F16C.
    return unsafe { x86::dot_f32_f16(a, b) };
  }
  #[cfg(target_arch = "aarch64")]
  {
    let n = a.len().min(b.len());
    if n <= 128 {
      let mut tmp = [0.0f32; 128];
      b[..n].convert_to_f32_slice(&mut tmp[..n]);
      return dot(&a[..n], &tmp[..n]);
    }
  }
  let mut acc = [0.0f32; 16];
  let n16 = a.len().min(b.len()) / 16 * 16;
  for i in (0..n16).step_by(16) {
    for c in 0..16 {
      acc[c] = a[i + c].mul_add(b[i + c].to_f32(), acc[c]);
    }
  }
  for n in [8, 4, 2, 1] {
    let (lo, hi) = acc.split_at_mut(n);
    for (l, h) in lo.iter_mut().zip(&*hi) {
      *l += h;
    }
  }
  acc[0] + a[n16..].iter().zip(&b[n16..]).map(|(x, y)| x * y.to_f32()).sum::<f32>()
}

/// `o[i] += s * v[i].to_f32()`.
pub fn axpy_f16(o: &mut [f32], s: f32, v: &[f16]) {
  #[cfg(target_arch = "x86_64")]
  if x86::f16c() {
    // SAFETY: the CPU has AVX2, FMA, and F16C.
    return unsafe { x86::axpy_f16(o, s, v) };
  }
  #[cfg(target_arch = "aarch64")]
  {
    use std::arch::aarch64::*;
    let n = o.len().min(v.len());
    if n <= 128 {
      let mut tmp = [0.0f32; 128];
      v[..n].convert_to_f32_slice(&mut tmp[..n]);
      let n4 = n / 4 * 4;
      // SAFETY: NEON is baseline on aarch64 and `n4 <= n <= 128`.
      unsafe {
        let sv = vdupq_n_f32(s);
        let mut i = 0;
        while i < n4 {
          let ov = vld1q_f32(o.as_ptr().add(i));
          let vv = vld1q_f32(tmp.as_ptr().add(i));
          vst1q_f32(o.as_mut_ptr().add(i), vfmaq_f32(ov, sv, vv));
          i += 4;
        }
      }
      for i in n4..n {
        o[i] += s * tmp[i];
      }
      return;
    }
  }
  for (o, &v) in o.iter_mut().zip(v) {
    *o += s * v.to_f32();
  }
}

/// Single-head attention over f16 K/V cache `[n][hd]`, writing the head output into `out[..hd]`.
#[allow(clippy::too_many_arguments)]
pub fn attend_head_f16(
  q: &[f32],
  k: &[f16],
  v: &[f16],
  n: usize,
  hd: usize,
  scale: f32,
  scores: &mut [f32],
  out: &mut [f32],
) {
  assert!(q.len() >= hd && out.len() >= hd);
  assert!(k.len() >= n * hd && v.len() >= n * hd && scores.len() >= n);
  #[cfg(target_arch = "x86_64")]
  if hd == 128 && x86::avx512f() {
    // SAFETY: CPU has AVX-512F, AVX-512DQ, AVX2, FMA, and `hd == 128`; bounds asserted above.
    return unsafe { x86::attend_head_f16_128_avx512(q, k, v, n, scale, scores, out) };
  }
  #[cfg(target_arch = "x86_64")]
  if x86::f16c() {
    // SAFETY: CPU has AVX2, FMA, and F16C.
    return unsafe { x86::attend_head_f16_avx2(q, k, v, n, hd, scale, scores, out) };
  }
  let mut qh = [0.0f32; 128];
  let qh = &mut qh[..hd];
  round_f16(&q[..hd], qh);
  let scores = &mut scores[..n];
  for (sj, kj) in scores.iter_mut().zip(k[..n * hd].chunks_exact(hd)) {
    *sj = dot_f32_f16(qh, kj);
  }
  ops::softmax_row(scores, scale);
  out[..hd].fill(0.0);
  for (&sj, vj) in scores.iter().zip(v[..n * hd].chunks_exact(hd)) {
    axpy_f16(&mut out[..hd], sj, vj);
  }
}

/// `w · x` into each caller-owned `out` buffer. Blocks of 64 rows go to up to four pool threads
/// (an M1/M2 has four performance cores) as they come free, so a thread on an efficiency core takes
/// fewer.
pub fn matvecs_into<const N: usize>(mut jobs: [(&Matrix, &[f32], &mut [f32]); N]) {
  struct OutPtr(*mut f32);
  // SAFETY: each block index is handed to one thread and maps to a unique disjoint 64-row slice
  // of one job's `out`.
  unsafe impl Sync for OutPtr {}

  struct Job<'a> {
    w: &'a Matrix,
    x: &'a [f32],
    out: OutPtr,
    len: usize,
    blocks: usize,
  }

  let mut total = 0usize;
  let jobs: [Job<'_>; N] = jobs.each_mut().map(|(w, x, out)| {
    assert_eq!(out.len(), w.len());
    let blocks = out.len().div_ceil(64);
    total += blocks;
    Job { w, x, out: OutPtr(out.as_mut_ptr()), len: out.len(), blocks }
  });
  let jobs = &jobs;
  // Up to four threads (an M1/M2 has four performance cores), one block of 64 rows each.
  par_each_n(
    p_cores().min(4),
    0..total,
    || (),
    |_, mut idx| {
      let mut j = 0;
      while j + 1 < N && idx >= jobs[j].blocks {
        idx -= jobs[j].blocks;
        j += 1;
      }
      let job = &jobs[j];
      let r0 = 64 * idx;
      let take = 64.min(job.len - r0);
      // SAFETY: each block index is claimed by one thread only, and `r0 + take <= job.len`.
      let slice = unsafe { std::slice::from_raw_parts_mut(job.out.0.add(r0), take) };
      job.w.rows(r0, job.x, slice);
    },
  );
}

/// `w · x` for each job `(w, x)`. Blocks of 64 rows go to up to four pool threads (an M1/M2 has
/// four performance cores) as they come free, so a thread on an efficiency core takes fewer.
#[cfg(test)]
pub fn matvecs<const N: usize>(jobs: [(&Matrix, &[f32]); N]) -> [Vec<f32>; N] {
  let mut out = jobs.map(|(w, _)| vec![0.0; w.len()]);
  {
    let mut i = 0;
    let specs = out.each_mut().map(|buf| {
      let (w, x) = jobs[i];
      i += 1;
      (w, x, buf.as_mut_slice())
    });
    matvecs_into(specs);
  }
  out
}

#[cfg(test)]
mod tests {
  use half::f16;

  use crate::gguf::{Gguf, Type};

  #[test]
  fn argmax_takes_the_first_maximum() {
    assert_eq!(super::argmax(&[]), 0);
    assert_eq!(super::argmax(&[1.0]), 0);
    assert_eq!(super::argmax(&[1.0, 3.0, 3.0, 2.0]), 1);
    assert_eq!(super::argmax(&[-3.0, -1.0, -2.0]), 1);
    assert_eq!(super::argmax(&[f32::NEG_INFINITY; 3]), 0);
    // `>`: a later NaN never wins, and a first NaN keeps the index since nothing beats it.
    assert_eq!(super::argmax(&[1.0, f32::NAN, 0.5]), 0);
    assert_eq!(super::argmax(&[f32::NAN, 0.0, 1.0]), 0);
    assert_eq!(super::argmax(&[f32::NAN, f32::NAN]), 0);
  }

  #[test]
  fn quantized_matrices_require_block_aligned_rows() {
    for (ty, block_size) in [(Type::Q8_0, 34), (Type::Q5_0, 22), (Type::Q4_0, 18)] {
      let bytes = vec![0; block_size];
      let g = Gguf::with_tensors(&[("w", &[40], ty, &bytes)]);
      assert!(super::Matrix::new(&g.tensor("w", &[40]).unwrap()).is_err(), "{ty:?}");

      let bytes = vec![0; block_size];
      let g = Gguf::with_tensors(&[("w", &[32], ty, &bytes)]);
      assert!(super::Matrix::new(&g.tensor("w", &[32]).unwrap()).is_ok(), "{ty:?}");
    }
  }

  #[test]
  fn affine_expansion_needs_whole_blocks() {
    // [40, 2] stores two blocks (64 values). The second 40-wide row used to panic.
    // Four rows of 40 are 160 values, five whole blocks, so a 40-wide row still loads.
    for (ty, block) in [(Type::Q4_1, 20usize), (Type::Q5_1, 24)] {
      let short = vec![0; 2 * block];
      let g = Gguf::with_tensors(&[("w", &[40, 2], ty, &short)]);
      match super::Matrix::new(&g.tensor("w", &[40, 2]).unwrap()) {
        Err(err) => {
          assert!(err.to_string().contains("not a whole number of blocks"), "{ty:?}: {err}")
        }
        Ok(_) => panic!("{ty:?} accepted a short expansion"),
      }

      let full = vec![0; 5 * block];
      let g = Gguf::with_tensors(&[("w", &[40, 4], ty, &full)]);
      let w = super::Matrix::new(&g.tensor("w", &[40, 4]).unwrap()).unwrap();
      assert_eq!(w.row(3), vec![0.0; 40], "{ty:?}");
    }
  }

  #[test]
  fn header_only_matrices_allocate_nothing() {
    let (k, rows) = (32, 2);
    let q8 = vec![0u8; rows * 34];
    let f32s = vec![0u8; k * rows * 4];
    let q4k = vec![0u8; 144];
    let g = Gguf::with_tensors(&[
      ("q8", &[k, rows], Type::Q8_0, &q8),
      ("f32", &[k, rows], Type::F32, &f32s),
      ("q4k", &[256, 1], Type::Q4_K, &q4k),
    ])
    .without_data();
    for (name, dims) in [("q8", [k, rows]), ("f32", [k, rows]), ("q4k", [256, 1])] {
      let t = g.tensor(name, &dims).unwrap();
      assert!(!t.has_data(), "{name}");
      match super::Matrix::new(&t).unwrap() {
        super::Matrix::Q8(q) => assert_eq!((q.q.capacity(), q.d.capacity()), (0, 0), "{name}"),
        super::Matrix::Q4K(q) => {
          assert_eq!((q.q.capacity(), q.d.capacity(), q.m.capacity()), (0, 0, 0), "{name}")
        }
        super::Matrix::F32 { w, .. } => assert_eq!(w.capacity(), 0, "{name}"),
      }
    }
  }

  #[test]
  fn product_without_rows_or_summed_dimension() {
    let mut c = vec![1.0; 8];
    // k == 0: b_rows is 0 too, but nothing is read or written.
    super::gemm::product(&[], 0, 4, &[], 0, &mut c, 8);
    assert_eq!(c, vec![1.0; 8]);
    // m == 0.
    super::gemm::product(&[], 0, 0, &[], 4, &mut c, 8);
    assert_eq!(c, vec![1.0; 8]);
  }

  #[test]
  fn product_bias_handles_partial_panels_and_epilogues() {
    let (m, k, n) = (7, 19, 21); // partial MR=6 tail and partial NR=16 tail
    let a: Vec<f32> = (0..m * k).map(|i| (i * 13 % 29) as f32 / 10.0 - 1.4).collect();
    let b_raw: Vec<f32> = (0..n * k).map(|i| (i * 17 % 23) as f32 / 10.0 - 1.1).collect();
    let bias: Vec<f32> = (0..n).map(|i| i as f32 * 0.1 - 1.0).collect();
    let panels = super::gemm::panels(&b_raw, k, n, k, k, false);
    let mut got = vec![-99.0; m * n];
    super::gemm::product_bias(
      &a,
      k,
      m,
      &panels,
      n,
      k,
      &bias,
      &mut got,
      n,
      crate::gpu::Epilogue::Relu,
    );
    for r in 0..m {
      for col in 0..n {
        let mut s = bias[col];
        for kk in 0..k {
          s += a[r * k + kk] * b_raw[col * k + kk];
        }
        let want = s.max(0.0);
        assert!(
          (got[r * n + col] - want).abs() < 1e-4,
          "r={r} col={col}: {} vs {want}",
          got[r * n + col]
        );
      }
    }
  }

  #[test]
  fn matmul_matches_dot() {
    let (k, rows, frames) = (333, 8, 5);
    let v: Vec<f32> =
      (0..(rows + frames) * k).map(|i| (i * 7919 % 1000) as f32 / 500.0 - 1.0).collect();
    let (z, w) = v.split_at(frames * k);
    let want: Vec<u32> = (z.chunks_exact(k))
      .flat_map(|z| w.chunks_exact(k).map(|r| super::dot(r, z).to_bits()))
      .collect();
    let got: Vec<u32> = super::matmul(w, z, k).into_iter().map(f32::to_bits).collect();
    assert_eq!(got, want);
  }

  #[test]
  fn matvecs_match_dot() {
    // 70 rows: a full 64-row block and a short one whose last 4-row group has 2 rows.
    let (k, rows) = (96, 70);
    let q = (0..rows * k).map(|i| (i * 7919 % 255) as u8 as i8).collect();
    let d = (0..rows * k / 32).map(|i| (i % 7 + 1) as f32 * 1e-3).collect();
    let w = super::Matrix::Q8(super::Q8 { k, q, d });
    let x: Vec<f32> = (0..k).map(|i| (i * 31 % 17) as f32 / 8.0 - 1.0).collect();
    let want: Vec<u32> = (0..rows).map(|r| super::dot(&w.row(r), &x).to_bits()).collect();
    let [got, again] = super::matvecs([(&w, &x), (&w, &x)]);
    assert_eq!(got.into_iter().map(f32::to_bits).collect::<Vec<_>>(), want);
    assert_eq!(again.into_iter().map(f32::to_bits).collect::<Vec<_>>(), want);
  }

  #[test]
  fn matrices_load_every_tensor_type() {
    // 70 rows of 64 weights q/8 with q in -15..=15: exact in all three types, Q8_0 with scale 1/8.
    let (k, rows) = (64, 70);
    let v: Vec<f32> = (0..rows * k)
      .map(|i| {
        let d = 0.5 * (1 + ((i / 32) % 3)) as f32;
        ((i % 31) as f32 - 15.0) * d
      })
      .collect();
    let f32s: Vec<u8> = v.iter().flat_map(|v| v.to_le_bytes()).collect();
    let f16s: Vec<u8> = v.iter().flat_map(|&v| f16::from_f32(v).to_le_bytes()).collect();
    let mut q8 = Vec::new();
    for (i, b) in v.as_chunks::<32>().0.iter().enumerate() {
      let d = 0.5 * (1 + (i % 3)) as f32;
      q8.extend(f16::from_f32(d).to_le_bytes());
      q8.extend(b.map(|v| (v / d) as i8 as u8));
    }

    let x: Vec<f32> = (0..k).map(|i| (i * 31 % 17) as f32 / 8.0 - 1.0).collect();
    let want: Vec<u32> = v.chunks_exact(k).map(|r| super::dot(r, &x).to_bits()).collect();
    for (ty, bytes) in [(Type::F32, f32s), (Type::F16, f16s), (Type::Q8_0, q8)] {
      let g = Gguf::with_tensors(&[("w", &[k, rows], ty, &bytes)]);
      let w = super::Matrix::new(&g.tensor("w", &[k, rows]).unwrap()).unwrap();
      for r in 0..rows {
        assert_eq!(w.row(r), v[r * k..(r + 1) * k], "{ty:?}, row {r}");
      }
      let [got] = super::matvecs([(&w, &x)]);
      assert_eq!(got.into_iter().map(f32::to_bits).collect::<Vec<_>>(), want, "{ty:?}");
    }
  }

  #[test]
  fn perf_core_count_filters_efficiency_and_falls_back() {
    assert_eq!(
      super::perf_core_count(&[(4, Some("Performance")), (4, Some("Efficiency"))]),
      Some(4)
    );
    assert_eq!(super::perf_core_count(&[(6, Some("Super")), (12, Some("Performance"))]), Some(18));
    assert_eq!(super::perf_core_count(&[(8, None), (4, None)]), Some(8));
    assert_eq!(super::perf_core_count(&[(4, Some("Efficiency"))]), None);
    assert_eq!(super::perf_core_count(&[]), None);
  }

  #[test]
  fn q5_0_matches_dot() {
    // Each block is codes 0..31 at scale 0.5, which quantizes back to itself. 70 rows: a full
    // 64-row block and a short one whose last 4-row group has 2 rows.
    let (k, rows) = (64, 70);
    let v: Vec<f32> = (0..rows * k)
      .map(|i| {
        let d = 0.5 * (1 + ((i / 32) % 3)) as f32;
        ((i % 32) as f32 - 16.0) * d
      })
      .collect();
    let q5 = crate::gguf::quantize_q5_0(&v);
    let x: Vec<f32> = (0..k).map(|i| (i * 31 % 17) as f32 / 8.0 - 1.0).collect();
    let want: Vec<u32> = v.chunks_exact(k).map(|r| super::dot(r, &x).to_bits()).collect();
    let g = Gguf::with_tensors(&[("w", &[k, rows], Type::Q5_0, &q5)]);
    let w = super::Matrix::new(&g.tensor("w", &[k, rows]).unwrap()).unwrap();
    for r in 0..rows {
      assert_eq!(w.row(r), v[r * k..(r + 1) * k], "row {r}");
    }
    let [got] = super::matvecs([(&w, &x)]);
    assert_eq!(got.into_iter().map(f32::to_bits).collect::<Vec<_>>(), want);
  }

  #[test]
  fn block32_matches_dot() {
    // Grids that quantize back to themselves. Q4_0 stays on the Q8 tile; Q4_1 and Q5_1 expand.
    // Q4_K stays packed; its block is 256, so it has its own test.
    // 70 rows: a full 64-row block and a short one whose last 4-row group has 2 rows.
    let (k, rows) = (64, 70);
    let x: Vec<f32> = (0..k).map(|i| (i * 31 % 17) as f32 / 8.0 - 1.0).collect();
    for (ty, levels, offset) in
      [(Type::Q4_0, 16, -8.0), (Type::Q4_1, 16, -1.0), (Type::Q5_1, 32, 0.0)]
    {
      let v: Vec<f32> = (0..rows * k)
        .map(|i| {
          let scale = 0.5 * (1 + ((i / 32) % 3)) as f32;
          let code = (i % levels) as f32;
          if ty == Type::Q4_0 { (code - 8.0) * scale } else { code * scale + offset }
        })
        .collect();
      let bytes = match ty {
        Type::Q4_0 => crate::gguf::quantize_q4_0(&v),
        Type::Q4_1 => crate::gguf::quantize_q4_1(&v),
        Type::Q5_1 => crate::gguf::quantize_q5_1(&v),
        _ => unreachable!(),
      };
      let want: Vec<u32> = v.chunks_exact(k).map(|r| super::dot(r, &x).to_bits()).collect();
      let g = Gguf::with_tensors(&[("w", &[k, rows], ty, &bytes)]);
      let w = super::Matrix::new(&g.tensor("w", &[k, rows]).unwrap()).unwrap();
      for r in 0..rows {
        assert_eq!(w.row(r), v[r * k..(r + 1) * k], "{ty:?}, row {r}");
      }
      let [got] = super::matvecs([(&w, &x)]);
      assert_eq!(got.into_iter().map(f32::to_bits).collect::<Vec<_>>(), want, "{ty:?}");
    }
  }

  #[test]
  fn q4_k_matches_dot() {
    // The packed row matches the dequantized block, and the matvec matches a dot of that row.
    // 256×6 hits a short last group of rows. 320×4 crosses a 256-weight block inside the row.
    for (k, rows) in [(256, 6), (320, 4)] {
      let v: Vec<f32> = (0..rows * k).map(|i| (i % 19) as f32 / 3.0 - 2.0).collect();
      let bytes = crate::gguf::quantize_q4_k(&v);
      let x: Vec<f32> = (0..k).map(|i| (i * 31 % 17) as f32 / 8.0 - 1.0).collect();
      let g = Gguf::with_tensors(&[("w", &[k, rows], Type::Q4_K, &bytes)]);
      let t = g.tensor("w", &[k, rows]).unwrap();
      let deq = t.to_f32().unwrap();
      let w = super::Matrix::new(&t).unwrap();
      for r in 0..rows {
        assert_eq!(w.row(r), deq[r * k..(r + 1) * k], "k {k}, row {r}");
      }
      let want: Vec<u32> = deq.chunks_exact(k).map(|r| super::dot(r, &x).to_bits()).collect();
      let [got] = super::matvecs([(&w, &x)]);
      assert_eq!(got.into_iter().map(f32::to_bits).collect::<Vec<_>>(), want, "k {k}");
    }
  }
}
