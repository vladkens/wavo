// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Single declaration per GPU interface and per kernel; the WGSL header, explicit bind-group
//! layout, immediate size checks, lazy pipeline slots, and tier selection derive from it.

use std::fmt::Write as _;
use std::marker::PhantomData;
use std::sync::OnceLock;

use bytemuck::Pod;

use super::tiers::{CompileResult, try_compile};
use super::{Buffer, KernelId, KernelRejection, Pipeline, RejectionReason};

/// Maximum immediate-data payload size requested on wgpu devices.
pub(super) const MAX_IMMEDIATES: usize = 32;

/// A 4-byte scalar shared by Rust `#[repr(C)]` immediate structs, WGSL, and MSL.
///
/// # Safety
/// The implementor must be a 4-byte plain value (or `#[repr(transparent)]` over one) with no
/// padding and no invalid bit patterns.
pub(super) unsafe trait Scalar: Copy + 'static {
  const WGSL: &'static str;
  const MSL: &'static str;
}

// SAFETY: `u32` is a 4-byte plain scalar with no padding or invalid bit patterns.
unsafe impl Scalar for u32 {
  const WGSL: &'static str = "u32";
  const MSL: &'static str = "uint";
}

// SAFETY: `f32` is a 4-byte plain scalar with no padding or invalid bit patterns.
unsafe impl Scalar for f32 {
  const WGSL: &'static str = "f32";
  const MSL: &'static str = "float";
}

/// A WGSL fragment and the fragments it depends on. Stored as a `static`, so its address is its
/// identity during deduplicated DAG assembly.
pub(super) struct Frag {
  pub src: &'static str,
  pub uses: &'static [&'static Frag],
}

/// One immediate-parameter field declared by [`interface!`].
pub(super) struct Field {
  pub name: &'static str,
  pub wgsl: &'static str,
  pub msl: &'static str,
}

/// One storage-buffer binding declared by [`interface!`].
pub(super) struct Binding {
  pub name: &'static str,
  pub access: &'static str,
  pub elem: &'static str,
}

/// Shared parameter layout and storage-buffer signature for one or more kernels.
pub(super) trait Interface: 'static {
  const NAME: &'static str;
  type Params: Pod;
  type Bind<'a>;
  const PARAMS: &'static [Field];
  const BINDS: &'static [Binding];
  fn with_buffers<R>(b: &Self::Bind<'_>, f: impl FnOnce(&[&Buffer]) -> R) -> R;
}

/// Compile-time specialization axis (for example weight type or batch cap).
pub(super) trait Axis: Copy + 'static {
  const COUNT: usize;
  fn index(self) -> usize;
  fn constants(index: usize, out: &mut Vec<(&'static str, f64)>);
}

impl Axis for () {
  const COUNT: usize = 1;

  fn index(self) -> usize {
    0
  }

  fn constants(_: usize, _: &mut Vec<(&'static str, f64)>) {}
}

impl<A: Axis, B: Axis> Axis for (A, B) {
  const COUNT: usize = A::COUNT * B::COUNT;

  fn index(self) -> usize {
    self.0.index() * B::COUNT + self.1.index()
  }

  fn constants(i: usize, out: &mut Vec<(&'static str, f64)>) {
    A::constants(i / B::COUNT, out);
    B::constants(i % B::COUNT, out);
  }
}

/// Adapter capabilities required by a declared kernel.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Caps(pub u8);

impl Caps {
  pub const PORTABLE: Self = Self(0);
  pub const SUBGROUP: Self = Self(1);
  pub const F16: Self = Self(2);
  pub const COOP: Self = Self(4);

  pub const fn has(self, needed: Self) -> bool {
    self.0 & needed.0 == needed.0
  }

  pub const fn or(self, other: Self) -> Self {
    Self(self.0 | other.0)
  }

  pub const fn missing(self, needed: Self) -> Self {
    Self(needed.0 & !self.0)
  }

  /// Human-readable comma-separated capability names (for `wavo debug`).
  pub fn describe(self) -> String {
    let mut names = Vec::new();
    if self.has(Self::SUBGROUP) {
      names.push("subgroup");
    }
    if self.has(Self::F16) {
      names.push("f16");
    }
    if self.has(Self::COOP) {
      names.push("coop");
    }
    if names.is_empty() { "portable".into() } else { names.join("+") }
  }

  pub fn from_features(features: wgpu::Features) -> Self {
    let mut bits = 0u8;
    if features.contains(wgpu::Features::SUBGROUP) {
      bits |= Self::SUBGROUP.0;
    }
    if features.contains(wgpu::Features::SHADER_F16) {
      bits |= Self::F16.0;
    }
    if features.contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX) {
      bits |= Self::COOP.0;
    }
    Self(bits)
  }

  #[cfg(test)]
  pub fn to_naga(self) -> naga::valid::Capabilities {
    use naga::valid::Capabilities as N;
    let mut c = N::IMMEDIATES | N::SHADER_FLOAT16_IN_FLOAT32;
    if self.has(Self::SUBGROUP) {
      c |= N::SUBGROUP;
    }
    if self.has(Self::F16) {
      c |= N::SHADER_FLOAT16;
    }
    if self.has(Self::COOP) {
      c |= N::SUBGROUP_BARRIER | N::COOPERATIVE_MATRIX;
    }
    c
  }
}

/// Type-erased metadata for a declared kernel, consumed by the compiler and shader checks.
pub(super) struct Def {
  pub name: &'static str,
  pub body: &'static str,
  pub uses: &'static [&'static Frag],
  pub needs: Caps,
  pub wg: u32,
  pub params: &'static [Field],
  pub binds: &'static [Binding],
  pub variants: usize,
  pub constants: fn(usize, &mut Vec<(&'static str, f64)>),
}

impl std::fmt::Debug for Def {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.write_str(self.name)
  }
}

impl Def {
  /// Assembles the full WGSL module: required `enable` directives, `WG`, generated `Params`
  /// and `@binding` declarations, each transitively used [`Frag`] once in dependency order, and
  /// the kernel body.
  pub fn wgsl(&self) -> String {
    fn visit(frag: &'static Frag, seen: &mut Vec<&'static Frag>) {
      if seen.iter().any(|&s| std::ptr::eq(s, frag)) {
        return;
      }
      for &dep in frag.uses {
        visit(dep, seen);
      }
      seen.push(frag);
    }

    let mut frags = Vec::new();
    for &frag in self.uses {
      visit(frag, &mut frags);
    }

    let frag_bytes: usize = frags.iter().map(|f| f.src.len() + 2).sum();
    let mut s = String::with_capacity(1024 + self.body.len() + frag_bytes);
    if self.needs.has(Caps::F16) {
      s += "enable f16;\n";
    }
    if self.needs.has(Caps::COOP) {
      s += "enable wgpu_cooperative_matrix;\n";
    }
    let _ = writeln!(s, "const WG: u32 = {}u;\n", self.wg);
    if !self.params.is_empty() {
      s += "struct Params {\n";
      for f in self.params {
        let _ = writeln!(s, "  {}: {},", f.name, f.wgsl);
      }
      s += "}\n\nvar<immediate> p: Params;\n\n";
    }
    for (i, b) in self.binds.iter().enumerate() {
      let _ = writeln!(
        s,
        "@group(0) @binding({i}) var<storage, {}> {}: array<{}>;",
        b.access, b.name, b.elem
      );
    }
    s.push('\n');
    for frag in frags {
      s += frag.src;
      if !frag.src.ends_with('\n') {
        s.push('\n');
      }
      s.push('\n');
    }
    s + self.body
  }
}

/// A typed kernel bound to one [`Interface`] and one specialization [`Axis`].
pub(super) trait Kernel: Copy + 'static {
  type Abi: Interface;
  type Axis: Axis;
  const DEF: &'static Def;
  fn grid(p: &<Self::Abi as Interface>::Params) -> [u32; 3];
}

/// Explicit bind-group and pipeline layout shared by every kernel implementing `I`.
pub(super) struct Abi<I: Interface> {
  pub bgl: wgpu::BindGroupLayout,
  pub layout: wgpu::PipelineLayout,
  _marker: PhantomData<I>,
}

impl<I: Interface> Clone for Abi<I> {
  fn clone(&self) -> Self {
    Self { bgl: self.bgl.clone(), layout: self.layout.clone(), _marker: PhantomData }
  }
}

impl<I: Interface> Abi<I> {
  pub fn new(device: &wgpu::Device) -> Self {
    let bindings: Vec<_> =
      I::BINDS.iter().map(|b| (b.access == "read", elem_bytes(b.elem))).collect();
    let (bgl, layout) = super::shared_pipeline_layout(
      device,
      I::NAME,
      &bindings,
      std::mem::size_of::<I::Params>() as u32,
    );
    Self { bgl, layout, _marker: PhantomData }
  }
}

/// Element byte size for `min_binding_size` validation at bind-group creation.
fn elem_bytes(elem: &str) -> Option<u64> {
  match elem {
    "f16" => Some(2),
    "f32" | "u32" | "i32" | "vec2<f16>" | "atomic<u32>" => Some(4),
    "vec2<f32>" | "vec2<u32>" | "vec2<i32>" | "vec4<f16>" => Some(8),
    "vec4<f32>" | "vec4<u32>" | "vec4<i32>" => Some(16),
    _ => None,
  }
}

/// Lazy per-variant pipeline cache for one kernel; compiles both the shader module and each
/// requested specialization once inside wgpu error scopes, keeping typed [`RejectionReason`]s.
pub(super) struct Slots<K: Kernel> {
  pipes: Box<[OnceLock<CompileResult<Pipeline>>]>,
  module: OnceLock<CompileResult<wgpu::ShaderModule>>,
  _marker: PhantomData<K>,
}

impl<K: Kernel> Slots<K> {
  pub fn new() -> Self {
    Self {
      pipes: (0..K::DEF.variants).map(|_| OnceLock::new()).collect(),
      module: OnceLock::new(),
      _marker: PhantomData,
    }
  }

  pub fn get(
    &self,
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    variant: K::Axis,
  ) -> std::result::Result<&Pipeline, &RejectionReason> {
    self.get_cached(device, layout, variant, None)
  }

  pub fn get_cached(
    &self,
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    variant: K::Axis,
    cache: Option<&wgpu::PipelineCache>,
  ) -> std::result::Result<&Pipeline, &RejectionReason> {
    let i = variant.index();
    self.pipes[i]
      .get_or_init(|| compile_def_cached(device, layout, K::DEF, &self.module, i, cache))
      .as_ref()
  }

  /// Synchronously compiles `variants` into the cache without spawning threads.
  /// Returns the count of newly compiled variants or the first compilation error.
  #[cfg(test)]
  pub fn prewarm(
    &self,
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    cache: Option<&wgpu::PipelineCache>,
    variants: impl IntoIterator<Item = K::Axis>,
  ) -> std::result::Result<usize, RejectionReason> {
    let mut newly = 0usize;
    for variant in variants {
      let was_cached = self.pipes[variant.index()].get().is_some();
      self.get_cached(device, layout, variant, cache).map_err(Clone::clone)?;
      if !was_cached {
        newly += 1;
      }
    }
    Ok(newly)
  }

  #[cfg(test)]
  pub fn is_cached(&self, variant: K::Axis) -> bool {
    self.pipes[variant.index()].get().is_some()
  }
}

pub(super) fn compile_def_cached(
  device: &wgpu::Device,
  layout: &wgpu::PipelineLayout,
  def: &Def,
  module: &OnceLock<CompileResult<wgpu::ShaderModule>>,
  variant: usize,
  cache: Option<&wgpu::PipelineCache>,
) -> CompileResult<Pipeline> {
  let compiled_module = module.get_or_init(|| {
    try_compile(device, || {
      let desc = wgpu::ShaderModuleDescriptor {
        label: Some(def.name),
        source: wgpu::ShaderSource::Wgsl(def.wgsl().into()),
      };
      // SAFETY: the bundled kernels only index inside the buffers their callers size for them.
      unsafe { device.create_shader_module_trusted(desc, wgpu::ShaderRuntimeChecks::unchecked()) }
    })
  });
  let shader = compiled_module.as_ref().map_err(Clone::clone)?;
  let mut constants = Vec::new();
  (def.constants)(variant, &mut constants);
  try_compile(device, || {
    super::pipeline_with_layout(device, shader, def.name, "main", &constants, Some(layout), cache)
  })
}

/// Adapter capabilities and limits inspected by tier rules; built from a device or synthesized in
/// tests.
#[derive(Clone, Copy, Debug)]
pub(super) struct Facts {
  pub backend: wgpu::Backend,
  pub caps: Caps,
  pub min_subgroup: u32,
  pub max_subgroup: u32,
  pub max_lds: u32,
  /// Subgroup width proven by a probe dispatch, overriding conservative driver minimums such as
  /// `wgpu-hal` Metal's hardcoded `subgroup_min_size = 4`.
  pub probed_wave: Option<u32>,
}

impl Facts {
  pub fn from_device(
    backend: wgpu::Backend,
    device: &wgpu::Device,
    subgroups: [u32; 2],
    probed_wave: Option<u32>,
  ) -> Self {
    Self {
      backend,
      caps: Caps::from_features(device.features()),
      min_subgroup: subgroups[0],
      max_subgroup: subgroups[1],
      max_lds: device.limits().max_compute_workgroup_storage_size,
      probed_wave,
    }
  }

  /// Returns the probed subgroup width when available, otherwise the adapter's reported minimum.
  pub const fn effective_min_subgroup(&self) -> u32 {
    match self.probed_wave {
      Some(wave) => wave,
      None => self.min_subgroup,
    }
  }
}

/// Why an [`Op`] candidate was not kept on an adapter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Rejection {
  MissingCaps(Caps),
  DoesNotFit(&'static str),
  Compile { id: Option<KernelId>, reason: RejectionReason },
}

impl Rejection {
  /// Extracts a [`KernelRejection`] when compilation failed for a tracked [`KernelId`].
  pub fn kernel_rejection(&self) -> Option<KernelRejection> {
    match self {
      Self::Compile { id: Some(id), reason } => Some(KernelRejection::new(*id, reason.clone())),
      _ => None,
    }
  }
}

/// One implementation of an [`Interface`] and the load-time and per-dispatch rules guarding it.
pub(super) struct Candidate<I: Interface> {
  pub def: &'static Def,
  pub id: Option<KernelId>,
  pub grid: fn(&I::Params) -> [u32; 3],
  /// Decided once at load: `Err` states why the adapter cannot run this tier.
  pub fits: fn(&Facts) -> std::result::Result<(), &'static str>,
  /// Decided per dispatch for shapes a fast tier does not accept.
  pub takes: fn(&I::Params) -> bool,
}

impl<I: Interface> Candidate<I> {
  pub const fn of<K: Kernel<Abi = I>>(
    id: Option<KernelId>,
    fits: fn(&Facts) -> std::result::Result<(), &'static str>,
    takes: fn(&I::Params) -> bool,
  ) -> Self {
    Self { def: K::DEF, id, grid: K::grid, fits, takes }
  }
}

/// A compiled candidate kept by [`Op::choose`].
pub(super) struct Selected<I: Interface> {
  pub candidate: &'static Candidate<I>,
  pub pipeline: Pipeline,
}

/// Compiled tier chain and shared layout for one [`Op`].
pub(super) struct ActiveOp<I: Interface> {
  pub abi: Abi<I>,
  tiers: Box<[Selected<I>]>,
}

impl<I: Interface> ActiveOp<I> {
  /// First compiled tier whose `takes(params)` predicate accepts `params`, with its grid.
  pub fn pick(&self, params: &I::Params) -> Option<(&Selected<I>, [u32; 3])> {
    self.tiers.iter().find(|s| (s.candidate.takes)(params)).map(|s| (s, (s.candidate.grid)(params)))
  }

  /// Whether any compiled tier accepts `params`.
  pub fn supports(&self, params: &I::Params) -> bool {
    self.tiers.iter().any(|s| (s.candidate.takes)(params))
  }

  /// First compiled pipeline and its shared bind-group layout, for subgroup layout probes.
  pub fn probe_target(&self) -> (&Pipeline, &wgpu::BindGroupLayout) {
    (&self.tiers[0].pipeline, &self.abi.bgl)
  }

  /// Whether candidate `kernel` was compiled and kept in this active op.
  #[cfg(test)]
  pub fn has_compiled(&self, kernel: &str) -> bool {
    self.tiers.iter().any(|s| s.candidate.def.name == kernel)
  }
}

/// Outcome of evaluating one [`Op`] candidate against adapter facts (or live compilation/probing).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum TierOutcome {
  /// Passed capability and `fits` checks without compiling a shader or running a probe.
  Eligible,
  /// Compiled cleanly at runtime (not yet known to have passed a probe).
  #[cfg(test)]
  Compiled,
  /// Compiled and accepted by its runtime probe.
  #[cfg(test)]
  Selected,
  MissingCaps(Caps),
  DoesNotFit(&'static str),
  #[cfg(test)]
  Compile(String),
}

/// One row of a typed tier-selection report for `wavo debug` and tests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct TierEntry {
  pub op: &'static str,
  pub kernel: &'static str,
  pub outcome: TierOutcome,
}

impl std::fmt::Display for TierEntry {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    match &self.outcome {
      TierOutcome::Eligible => write!(f, "{} -> {}: eligible", self.op, self.kernel),
      #[cfg(test)]
      TierOutcome::Compiled => write!(f, "{} -> {}: compiled", self.op, self.kernel),
      #[cfg(test)]
      TierOutcome::Selected => write!(f, "{} -> {}: selected", self.op, self.kernel),
      TierOutcome::MissingCaps(caps) => {
        write!(f, "{} -> {}: missing caps ({})", self.op, self.kernel, caps.describe())
      }
      TierOutcome::DoesNotFit(why) => {
        write!(f, "{} -> {}: does not fit ({why})", self.op, self.kernel)
      }
      #[cfg(test)]
      TierOutcome::Compile(err) => {
        let one_line = err.split_whitespace().collect::<Vec<_>>().join(" ");
        write!(f, "{} -> {}: compile error ({one_line})", self.op, self.kernel)
      }
    }
  }
}

/// Ordered candidate kernels for one op, fastest first with the portable tier last.
pub(super) struct Op<I: Interface>(pub &'static [Candidate<I>]);

impl<I: Interface> Op<I> {
  /// Evaluates each candidate's capability and `fits` checks without creating a device or
  /// compiling any shader, appending typed [`TierEntry`] rows to `out`.
  pub fn evaluate(&self, op_name: &'static str, facts: &Facts, out: &mut Vec<TierEntry>) {
    for c in self.0 {
      let outcome = if !facts.caps.has(c.def.needs) {
        TierOutcome::MissingCaps(facts.caps.missing(c.def.needs))
      } else if let Err(why) = (c.fits)(facts) {
        TierOutcome::DoesNotFit(why)
      } else {
        TierOutcome::Eligible
      };
      out.push(TierEntry { op: op_name, kernel: c.def.name, outcome });
    }
  }

  /// Whether any candidate fits `facts` and accepts `params`, without creating a layout or
  /// compiling any shader.
  pub fn supports_on(&self, facts: &Facts, params: &I::Params) -> bool {
    self
      .0
      .iter()
      .any(|c| facts.caps.has(c.def.needs) && (c.fits)(facts).is_ok() && (c.takes)(params))
  }

  /// Compiles every candidate allowed by `facts`, pushing each skipped or failed candidate and
  /// its typed [`Rejection`] into `rejected`. Returns `None` without allocating a layout when no
  /// candidate compiles.
  pub fn choose(
    &self,
    device: &wgpu::Device,
    facts: &Facts,
    rejected: &mut Vec<(&'static Def, Rejection)>,
  ) -> Option<ActiveOp<I>> {
    self.choose_cached(device, facts, None, rejected)
  }

  /// Like [`Self::choose`], forwarding an optional driver [`wgpu::PipelineCache`].
  pub fn choose_cached(
    &self,
    device: &wgpu::Device,
    facts: &Facts,
    cache: Option<&wgpu::PipelineCache>,
    rejected: &mut Vec<(&'static Def, Rejection)>,
  ) -> Option<ActiveOp<I>> {
    let mut abi = None;
    let mut tiers = Vec::with_capacity(self.0.len());
    for c in self.0 {
      if !facts.caps.has(c.def.needs) {
        rejected.push((c.def, Rejection::MissingCaps(facts.caps.missing(c.def.needs))));
        continue;
      }
      if let Err(why) = (c.fits)(facts) {
        rejected.push((c.def, Rejection::DoesNotFit(why)));
        continue;
      }
      let abi = abi.get_or_insert_with(|| Abi::<I>::new(device));
      match compile_def_cached(device, &abi.layout, c.def, &OnceLock::new(), 0, cache) {
        Ok(pipeline) => tiers.push(Selected { candidate: c, pipeline }),
        Err(reason) => rejected.push((c.def, Rejection::Compile { id: c.id, reason })),
      }
    }
    (!tiers.is_empty()).then(|| ActiveOp {
      abi: abi.expect("non-empty tiers initializes abi"),
      tiers: tiers.into_boxed_slice(),
    })
  }
}

/// Lazy per-candidate pipeline cache for one [`Op`]: checks capabilities and `fits` without
/// creating a layout or compiling any shader until the first matching dispatch.
pub(super) struct LazyOp<I: Interface> {
  op: &'static Op<I>,
  abi: OnceLock<Abi<I>>,
  pipes: Box<[OnceLock<CompileResult<Pipeline>>]>,
}

impl<I: Interface> LazyOp<I> {
  pub fn new(op: &'static Op<I>) -> Self {
    Self { op, abi: OnceLock::new(), pipes: (0..op.0.len()).map(|_| OnceLock::new()).collect() }
  }

  /// Whether any candidate fits `facts` and accepts `params`, without compiling any pipeline.
  pub fn supports(&self, facts: &Facts, params: &I::Params) -> bool {
    self.op.supports_on(facts, params)
  }

  /// Whether candidate `kernel` has compiled cleanly in this cache.
  #[cfg(test)]
  pub fn is_compiled(&self, kernel: &str) -> bool {
    self
      .op
      .0
      .iter()
      .zip(&self.pipes)
      .any(|(c, slot)| c.def.name == kernel && matches!(slot.get(), Some(Ok(_))))
  }

  /// Marks every candidate as having failed lazy compilation so tests can exercise fallbacks.
  #[cfg(test)]
  pub fn force_compile_failure(&self, msg: &str) {
    for slot in &self.pipes {
      let _ = slot.set(Err(RejectionReason::Compile(msg.to_owned())));
    }
  }

  /// First candidate that fits `facts`, accepts `params`, and compiles cleanly, with its shared
  /// bind-group layout and dispatch grid. Calls `on_reject` at most once per failing candidate.
  pub fn pick(
    &self,
    device: &wgpu::Device,
    facts: &Facts,
    cache: Option<&wgpu::PipelineCache>,
    params: &I::Params,
    mut on_reject: impl FnMut(KernelRejection),
  ) -> Option<(&Pipeline, &wgpu::BindGroupLayout, [u32; 3])> {
    for (i, c) in self.op.0.iter().enumerate() {
      if !facts.caps.has(c.def.needs) || (c.fits)(facts).is_err() || !(c.takes)(params) {
        continue;
      }
      let abi = self.abi.get_or_init(|| Abi::<I>::new(device));
      let mut freshly = false;
      let res = self.pipes[i].get_or_init(|| {
        freshly = true;
        compile_def_cached(device, &abi.layout, c.def, &OnceLock::new(), 0, cache)
      });
      match res {
        Ok(pipeline) => return Some((pipeline, &abi.bgl, (c.grid)(params))),
        Err(reason) if freshly => {
          if let Some(id) = c.id {
            on_reject(KernelRejection::new(id, reason.clone()));
          }
        }
        Err(_) => {}
      }
    }
    None
  }
}

/// Renders an interface's `Params` struct for a `.metal` kernel.
pub(super) fn msl_params(fields: &[Field]) -> String {
  let body: String = fields.iter().map(|f| format!("  {} {};\n", f.msl, f.name)).collect();
  format!("struct Params {{\n{body}}};\n")
}

/// Declares an [`Interface`] with a `#[repr(C)]` `bytemuck::Pod` `Params` struct (checked at
/// compile time to be 4-byte-packed `Scalar`s totaling at most 32 bytes) and a typed `Bind<'a>`.
macro_rules! interface {
  ($(#[$doc:meta])* $vis:vis $abi:ident,
   $params:ident { $($(#[$fd:meta])* $f:ident: $ft:ty),+ $(,)? },
   $bind:ident { $($(#[$bd:meta])* $b:ident: $acc:ident $elem:ty),+ $(,)? } $(,)?) => {
    $(#[$doc])*
    #[derive(Clone, Copy)]
    $vis struct $abi;

    #[derive(Clone, Copy)]
    #[repr(C)]
    $vis struct $params { $($(#[$fd])* pub $f: $ft),+ }

    #[derive(Clone, Copy)]
    $vis struct $bind<'a> { $($(#[$bd])* pub $b: &'a crate::gpu::Buffer),+ }

    const _: () = {
      const fn assert_scalar<T: crate::gpu::kernel::Scalar>() {}
      const fn assert_access(acc: &str) {
        match acc.as_bytes() {
          b"read" | b"read_write" => {}
          _ => panic!("binding access must be `read` or `read_write`"),
        }
      }
      $(assert_scalar::<$ft>();)+
      $(assert_access(stringify!($acc));)+
      assert!(std::mem::size_of::<$params>() == 4 * [$(stringify!($f)),+].len());
      assert!(
        std::mem::size_of::<$params>() <= crate::gpu::kernel::MAX_IMMEDIATES,
        "Params exceed 32 bytes"
      );
      assert!([$(stringify!($b)),+].len() <= 8);
    };

    // SAFETY: `repr(C)` over 4-byte `Scalar` fields only (asserted above), so no padding or
    // invalid bit patterns exist.
    unsafe impl bytemuck::Zeroable for $params {}
    // SAFETY: same as `Zeroable` above.
    unsafe impl bytemuck::Pod for $params {}

    impl crate::gpu::kernel::Interface for $abi {
      const NAME: &'static str = stringify!($abi);
      type Params = $params;
      type Bind<'a> = $bind<'a>;
      const PARAMS: &'static [crate::gpu::kernel::Field] = &[$(crate::gpu::kernel::Field {
        name: stringify!($f),
        wgsl: <$ft as crate::gpu::kernel::Scalar>::WGSL,
        msl: <$ft as crate::gpu::kernel::Scalar>::MSL,
      }),+];
      const BINDS: &'static [crate::gpu::kernel::Binding] = &[$(crate::gpu::kernel::Binding {
        name: stringify!($b),
        access: stringify!($acc),
        elem: stringify!($elem),
      }),+];

      fn with_buffers<R>(b: &Self::Bind<'_>, f: impl FnOnce(&[&crate::gpu::Buffer]) -> R) -> R {
        f(&[$(b.$b),+])
      }
    }
  };
  ($(#[$doc:meta])* $vis:vis $abi:ident,
   no_params,
   $bind:ident { $($(#[$bd:meta])* $b:ident: $acc:ident $elem:ty),+ $(,)? } $(,)?) => {
    $(#[$doc])*
    #[derive(Clone, Copy)]
    $vis struct $abi;

    #[derive(Clone, Copy)]
    $vis struct $bind<'a> { $($(#[$bd])* pub $b: &'a crate::gpu::Buffer),+ }

    const _: () = {
      const fn assert_access(acc: &str) {
        match acc.as_bytes() {
          b"read" | b"read_write" => {}
          _ => panic!("binding access must be `read` or `read_write`"),
        }
      }
      $(assert_access(stringify!($acc));)+
      assert!([$(stringify!($b)),+].len() <= 8);
    };

    impl crate::gpu::kernel::Interface for $abi {
      const NAME: &'static str = stringify!($abi);
      type Params = ();
      type Bind<'a> = $bind<'a>;
      const PARAMS: &'static [crate::gpu::kernel::Field] = &[];
      const BINDS: &'static [crate::gpu::kernel::Binding] = &[$(crate::gpu::kernel::Binding {
        name: stringify!($b),
        access: stringify!($acc),
        elem: stringify!($elem),
      }),+];

      fn with_buffers<R>(b: &Self::Bind<'_>, f: impl FnOnce(&[&crate::gpu::Buffer]) -> R) -> R {
        f(&[$(b.$b),+])
      }
    }
  };
  ($(#[$doc:meta])* $vis:vis $abi:ident,
   params: $base:ident,
   $bind:ident { $($(#[$bd:meta])* $b:ident: $acc:ident $elem:ty),+ $(,)? } $(,)?) => {
    $(#[$doc])*
    #[derive(Clone, Copy)]
    $vis struct $abi;

    #[derive(Clone, Copy)]
    $vis struct $bind<'a> { $($(#[$bd])* pub $b: &'a crate::gpu::Buffer),+ }

    const _: () = {
      const fn assert_access(acc: &str) {
        match acc.as_bytes() {
          b"read" | b"read_write" => {}
          _ => panic!("binding access must be `read` or `read_write`"),
        }
      }
      $(assert_access(stringify!($acc));)+
      assert!([$(stringify!($b)),+].len() <= 8);
    };

    impl crate::gpu::kernel::Interface for $abi {
      const NAME: &'static str = stringify!($abi);
      type Params = <$base as crate::gpu::kernel::Interface>::Params;
      type Bind<'a> = $bind<'a>;
      const PARAMS: &'static [crate::gpu::kernel::Field] =
        <$base as crate::gpu::kernel::Interface>::PARAMS;
      const BINDS: &'static [crate::gpu::kernel::Binding] = &[$(crate::gpu::kernel::Binding {
        name: stringify!($b),
        access: stringify!($acc),
        elem: stringify!($elem),
      }),+];

      fn with_buffers<R>(b: &Self::Bind<'_>, f: impl FnOnce(&[&crate::gpu::Buffer]) -> R) -> R {
        f(&[$(b.$b),+])
      }
    }
  };
}

/// Declares typed [`Kernel`] marker structs and collects every kernel's [`Def`] into `ALL`.
macro_rules! kernels {
  ($($(#[$doc:meta])* $ty:ident = $name:literal: $abi:ident {
    body: $body:literal, uses: [$($frag:ident),* $(,)?], needs: $needs:expr, wg: $wg:literal,
    axis: $axis:ty, grid: |$p:pat_param| $grid:expr $(,)?
  })+) => {
    crate::gpu::kernel::kernels!(@emit ALL; $($(#[$doc])* $ty = $name: $abi {
      body: $body, uses: [$($frag),*], needs: $needs, wg: $wg, axis: $axis, grid: |$p| $grid,
    })+);
  };
  (@emit $all:ident; $($(#[$doc:meta])* $ty:ident = $name:literal: $abi:ident {
    body: $body:literal, uses: [$($frag:ident),* $(,)?], needs: $needs:expr, wg: $wg:literal,
    axis: $axis:ty, grid: |$p:pat_param| $grid:expr $(,)?
  })+) => {
    $(
      $(#[$doc])*
      #[derive(Clone, Copy)]
      pub(in crate::gpu) struct $ty;

      impl crate::gpu::kernel::Kernel for $ty {
        type Abi = $abi;
        type Axis = $axis;
        const DEF: &'static crate::gpu::kernel::Def = &crate::gpu::kernel::Def {
          name: $name,
          body: include_str!($body),
          uses: &[$(&$frag),*],
          needs: $needs,
          wg: $wg,
          params: <$abi as crate::gpu::kernel::Interface>::PARAMS,
          binds: <$abi as crate::gpu::kernel::Interface>::BINDS,
          variants: <$axis as crate::gpu::kernel::Axis>::COUNT,
          constants: <$axis as crate::gpu::kernel::Axis>::constants,
        };

        fn grid($p: &<$abi as crate::gpu::kernel::Interface>::Params) -> [u32; 3] {
          $grid
        }
      }
    )+

    /// Every declared kernel in this module, so shader validation cannot skip one.
    #[cfg(test)]
    pub(super) const $all: &[&crate::gpu::kernel::Def] =
      &[$(<$ty as crate::gpu::kernel::Kernel>::DEF),+];
  };
}

/// Declares a checked bit-field `u32` newtype with WGSL accessor fragment `<prefix>_<field>`.
macro_rules! packed {
  ($(#[$doc:meta])* $vis:vis $t:ident($prefix:literal) = $wgsl:ident {
    $($f:ident: $at:literal .. $end:literal),+ $(,)?
  }) => {
    $(#[$doc])*
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[repr(transparent)]
    $vis struct $t(u32);

    const _: () = {
      let mut used = 0u32;
      $(
        assert!($at < $end && $end <= 32, "packed field bounds out of 0..=32");
        let width: u32 = $end - $at;
        let mask = (if width == 32 { u32::MAX } else { (1u32 << width) - 1 }) << $at;
        assert!(used & mask == 0, "packed fields overlap");
        used |= mask;
      )+
      assert!(used != 0);
    };

    // SAFETY: `repr(transparent)` over a single `u32`.
    unsafe impl crate::gpu::kernel::Scalar for $t {
      const WGSL: &'static str = "u32";
      const MSL: &'static str = "uint";
    }

    impl $t {
      /// Returns `None` when any value does not fit in its bit field.
      $vis const fn new($($f: usize),+) -> Option<Self> {
        $(
          if ($f as u64) >> ($end - $at) != 0 {
            return None;
          }
        )+
        Some(Self(0 $(| (($f as u32) << $at))+))
      }
    }

    #[allow(dead_code)]
    impl $t {
      $(
        $vis const fn $f(self) -> u32 {
          let width: u32 = $end - $at;
          let mask = if width == 32 { u32::MAX } else { (1u32 << width) - 1 };
          (self.0 >> $at) & mask
        }
      )+
    }

    $vis static $wgsl: crate::gpu::kernel::Frag = crate::gpu::kernel::Frag {
      uses: &[],
      src: concat!($(
        "fn ", $prefix, "_", stringify!($f),
        "(x: u32) -> u32 { return extractBits(x, ", $at, "u, ", $end, "u - ", $at, "u); }\n"
      ),+),
    };
  };
}

pub(super) use interface;
pub(super) use kernels;
pub(super) use packed;
