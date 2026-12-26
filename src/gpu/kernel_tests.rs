// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
use std::collections::BTreeSet;
use std::sync::PoisonError;

use naga::back::{hlsl, msl, pipeline_constants, spv};
use naga::valid::{Capabilities as Caps, ModuleInfo, ValidationFlags, Validator};

use crate::gpu::device::{AdapterFacts, COOP, Driver, KernelPlan, Metal8Gemm, Silicon, Vendor};
use crate::gpu::kernels::{gemm_simd_source, gemm_tensor_source};
use crate::gpu::tiers::{
  FastGemm, FastTier, Matrix16, Portable, PortableTile, RowTiling, compile_fast, compile_pipeline,
  try_compile, wide_tile,
};
use crate::gpu::{
  GemmWeight, Gpu, KernelId, RejectionReason, compile_simd, compile_tensor, module, pipeline,
};

fn top_level_fns(src: &str) -> Vec<&str> {
  let mut names = Vec::new();
  for line in src.lines() {
    let line = line.trim_start();
    if let Some(rest) = line.strip_prefix("fn ")
      && let Some(end) = rest.find('(')
    {
      names.push(rest[..end].trim());
    }
  }
  names
}

fn assert_valid_module(label: &str, src: &str) {
  let mut seen = BTreeSet::new();
  for name in top_level_fns(src) {
    assert!(seen.insert(name), "{label}: duplicate fn `{name}`");
  }
  let mut past_directives = false;
  for line in src.lines() {
    let t = line.trim();
    if t.is_empty() || t.starts_with("//") {
      continue;
    }
    if t.starts_with("enable ") {
      assert!(!past_directives, "{label}: enable directive after declaration: {t}");
    } else {
      past_directives = true;
    }
  }
}

fn assert_naga_valid(label: &str, src: &str, caps: Caps) -> (naga::Module, ModuleInfo) {
  let module = naga::front::wgsl::parse_str(src)
    .unwrap_or_else(|e| panic!("{label}: naga parse failed:\n{}", e.emit_to_string(src)));
  let mut validator = Validator::new(ValidationFlags::all(), caps);
  let info = validator
    .validate(&module)
    .unwrap_or_else(|e| panic!("{label}: naga validation failed:\n{}", e.emit_to_string(src)));
  let gctx = module.to_ctx();
  for (_, g) in module.global_variables.iter() {
    if g.space == naga::AddressSpace::Immediate {
      let bytes = module.types[g.ty].inner.size(gctx);
      assert!(bytes <= 32, "{label}: immediate struct is {bytes} B (> max_immediate_size 32 B)");
    }
  }
  (module, info)
}

fn workgroup_bytes(module: &naga::Module) -> u32 {
  let gctx = module.to_ctx();
  module
    .global_variables
    .iter()
    .filter(|(_, g)| g.space == naga::AddressSpace::WorkGroup)
    .map(|(_, g)| module.types[g.ty].inner.size(gctx))
    .sum()
}

fn hlsl_shader_model(caps: Caps) -> hlsl::ShaderModel {
  if caps.contains(Caps::SHADER_FLOAT16) {
    hlsl::ShaderModel::V6_2
  } else if caps.contains(Caps::SUBGROUP) {
    hlsl::ShaderModel::V6_0
  } else {
    hlsl::ShaderModel::V5_0
  }
}

fn panic_text(payload: &(dyn std::any::Any + Send)) -> &str {
  payload
    .downcast_ref::<String>()
    .map(String::as_str)
    .or_else(|| payload.downcast_ref::<&str>().copied())
    .unwrap_or("<non-string panic>")
}

fn unchecked_bounds() -> naga::proc::BoundsCheckPolicies {
  use naga::proc::BoundsCheckPolicy::Unchecked;
  naga::proc::BoundsCheckPolicies {
    index: Unchecked,
    buffer: Unchecked,
    image_load: Unchecked,
    binding_array: Unchecked,
  }
}

fn build_binding_maps(
  module: &naga::Module,
) -> (spv::BindingMap, msl::BindingMap, hlsl::BindingMap, bool) {
  let mut spv_map = spv::BindingMap::default();
  let mut msl_map = msl::BindingMap::default();
  let mut hlsl_map = hlsl::BindingMap::default();
  let mut has_immediates = false;
  for (_, g) in module.global_variables.iter() {
    match g.space {
      naga::AddressSpace::Immediate => has_immediates = true,
      naga::AddressSpace::Storage { access } => {
        if let Some(rb) = g.binding {
          spv_map.insert(
            rb,
            spv::BindingInfo {
              descriptor_set: rb.group,
              binding: rb.binding,
              binding_array_size: None,
            },
          );
          msl_map.insert(
            rb,
            msl::BindTarget {
              buffer: Some(rb.binding as u8),
              mutable: access.contains(naga::StorageAccess::STORE),
              ..msl::BindTarget::default()
            },
          );
          hlsl_map.insert(
            rb,
            hlsl::BindTarget {
              space: rb.group as u8,
              register: rb.binding,
              binding_array_size: None,
              dynamic_storage_buffer_offsets_index: None,
              restrict_indexing: false,
            },
          );
        }
      }
      _ => {}
    }
  }
  (spv_map, msl_map, hlsl_map, has_immediates)
}

fn prod_spv_options(binding_map: spv::BindingMap) -> spv::Options<'static> {
  spv::Options {
    lang_version: (1, 3),
    fake_missing_bindings: false,
    binding_map,
    bounds_check_policies: unchecked_bounds(),
    zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::None,
    force_loop_bounding: false,
    ..spv::Options::default()
  }
}

fn translate_all_backends(
  label: &str,
  module: &naga::Module,
  info: &ModuleInfo,
  caps: Caps,
  overrides: &[(&str, f64)],
) -> naga::Module {
  let constants: naga::back::PipelineConstants =
    overrides.iter().map(|&(k, v)| (k.to_string(), v)).collect();
  let (module, _) = pipeline_constants::process_overrides(module, info, None, &constants)
    .unwrap_or_else(|e| panic!("{label}: override processing failed: {e}"));
  let mut module = module.into_owned();
  naga::compact::compact(&mut module, naga::compact::KeepUnused::No);
  let info = Validator::new(ValidationFlags::all(), caps)
    .validate(&module)
    .unwrap_or_else(|e| panic!("{label}: post-compact validation failed: {e}"));

  let (spv_map, msl_map, hlsl_map, has_immediates) = build_binding_maps(&module);
  let spv_opts = prod_spv_options(spv_map);
  if label.starts_with("attention_fast") {
    // `naga` 30.0.2's SPIR-V writer panics on Metal-only `attention_fast`'s `coopStoreT` access
    // chain (`Expression [...] is not cached!`). Keep validating it here so a `naga` upgrade
    // flags when the workaround can be removed, and still run MSL/HLSL below.
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      spv::write_vec(&module, &info, &spv_opts, None)
    }));
    match res {
      Err(payload) => assert!(
        panic_text(&*payload).contains("is not cached!"),
        "{label}: unexpected SPIR-V panic: {}",
        panic_text(&*payload)
      ),
      Ok(other) => panic!("{label}: naga SPIR-V bug fixed (got {other:?}); remove exception"),
    }
  } else {
    spv::write_vec(&module, &info, &spv_opts, None)
      .unwrap_or_else(|e| panic!("{label}: SPIR-V translation failed: {e}"));
  }

  let mut per_entry_point_map = msl::EntryPointResourceMap::new();
  if let Some(ep) = module.entry_points.first() {
    per_entry_point_map.insert(
      ep.name.clone(),
      msl::EntryPointResources {
        resources: msl_map,
        immediates_buffer: has_immediates.then_some(30),
        sizes_buffer: None,
      },
    );
  }
  let msl_opts = msl::Options {
    lang_version: (2, 4),
    per_entry_point_map,
    fake_missing_bindings: false,
    bounds_check_policies: unchecked_bounds(),
    zero_initialize_workgroup_memory: false,
    force_loop_bounding: false,
    ..msl::Options::default()
  };
  msl::write_string(&module, &info, &msl_opts, &msl::PipelineOptions::default())
    .unwrap_or_else(|e| panic!("{label}: MSL translation failed: {e}"));

  let hlsl_opts = hlsl::Options {
    shader_model: hlsl_shader_model(caps),
    binding_map: hlsl_map,
    fake_missing_bindings: false,
    immediates_target: has_immediates.then_some(hlsl::BindTarget {
      space: 0,
      register: 0,
      binding_array_size: None,
      dynamic_storage_buffer_offsets_index: None,
      restrict_indexing: false,
    }),
    zero_initialize_workgroup_memory: false,
    restrict_indexing: false,
    force_loop_bounding: false,
    ..hlsl::Options::default()
  };
  let mut hlsl_out = String::new();
  let hlsl_res = hlsl::Writer::new(&mut hlsl_out, &hlsl_opts, &hlsl::PipelineOptions::default())
    .write(&module, &info, None);
  if caps.contains(Caps::COOPERATIVE_MATRIX) {
    assert!(
      matches!(hlsl_res, Err(hlsl::Error::Unimplemented(ref msg)) if msg.contains("CooperativeMatrix")),
      "{label}: expected HLSL CooperativeMatrix unimplemented, got {hlsl_res:?}"
    );
  } else {
    hlsl_res.unwrap_or_else(|e| panic!("{label}: HLSL translation failed: {e}"));
  }
  module
}

fn is_subgroup_builtin(b: &Option<naga::Binding>) -> bool {
  matches!(
    b,
    Some(naga::Binding::BuiltIn(
      naga::BuiltIn::NumSubgroups
        | naga::BuiltIn::SubgroupId
        | naga::BuiltIn::SubgroupSize
        | naga::BuiltIn::SubgroupInvocationId
    ))
  )
}

/// Walks `module`'s IR returning `(uses_any_subgroup_feature, uses_subgroup_barrier)`.
fn ir_subgroup_usage(module: &naga::Module) -> (bool, bool) {
  let mut any = false;
  let mut sg_barrier = false;
  let check_ty_members = |module: &naga::Module, ty: naga::Handle<naga::Type>, any: &mut bool| {
    if let naga::TypeInner::Struct { ref members, .. } = module.types[ty].inner {
      for m in members {
        if is_subgroup_builtin(&m.binding) {
          *any = true;
        }
      }
    }
  };
  let mut scan_fn = |f: &naga::Function| {
    for arg in &f.arguments {
      if is_subgroup_builtin(&arg.binding) {
        any = true;
      }
      check_ty_members(module, arg.ty, &mut any);
    }
    for (_, expr) in f.expressions.iter() {
      if matches!(
        expr,
        naga::Expression::SubgroupBallotResult | naga::Expression::SubgroupOperationResult { .. }
      ) {
        any = true;
      }
    }
    fn scan_block(block: &naga::Block, any: &mut bool, sg_barrier: &mut bool) {
      for stmt in block.iter() {
        match stmt {
          naga::Statement::SubgroupBallot { .. }
          | naga::Statement::SubgroupGather { .. }
          | naga::Statement::SubgroupCollectiveOperation { .. } => *any = true,
          naga::Statement::ControlBarrier(b) | naga::Statement::MemoryBarrier(b) => {
            if b.contains(naga::Barrier::SUB_GROUP) {
              *any = true;
              *sg_barrier = true;
            }
          }
          naga::Statement::Block(b) => scan_block(b, any, sg_barrier),
          naga::Statement::If { accept, reject, .. } => {
            scan_block(accept, any, sg_barrier);
            scan_block(reject, any, sg_barrier);
          }
          naga::Statement::Switch { cases, .. } => {
            for c in cases {
              scan_block(&c.body, any, sg_barrier);
            }
          }
          naga::Statement::Loop { body, continuing, .. } => {
            scan_block(body, any, sg_barrier);
            scan_block(continuing, any, sg_barrier);
          }
          _ => {}
        }
      }
    }
    scan_block(&f.body, &mut any, &mut sg_barrier);
  };
  for (_, f) in module.functions.iter() {
    scan_fn(f);
  }
  for ep in &module.entry_points {
    scan_fn(&ep.function);
  }
  (any, sg_barrier)
}

fn stmt_touches_workgroup_write(
  module: &naga::Module,
  func: &naga::Function,
  expr_h: naga::Handle<naga::Expression>,
) -> bool {
  let mut cur = expr_h;
  loop {
    match func.expressions[cur] {
      naga::Expression::GlobalVariable(g) => {
        return module.global_variables[g].space == naga::AddressSpace::WorkGroup;
      }
      naga::Expression::Access { base, .. } | naga::Expression::AccessIndex { base, .. } => {
        cur = base;
      }
      _ => return false,
    }
  }
}

/// Checks reduction helper functions in `module`: every `Return` after a `WorkGroup` store must
/// have executed a `ControlBarrier(WORK_GROUP)` since the last `WorkGroup` store on that path.
fn ir_check_reduction_barriers(label: &str, module: &naga::Module) {
  const REDUCTION_FNS: &[&str] =
    &["group_sum", "sum64", "max64", "reduce128", "reduce", "max32", "reduce256_pair"];
  fn check_block(
    label: &str,
    fn_name: &str,
    module: &naga::Module,
    func: &naga::Function,
    block: &naga::Block,
    mut dirty: bool,
  ) -> bool {
    for stmt in block.iter() {
      match stmt {
        naga::Statement::Store { pointer, .. } => {
          if stmt_touches_workgroup_write(module, func, *pointer) {
            dirty = true;
          }
        }
        naga::Statement::ControlBarrier(b) if b.contains(naga::Barrier::WORK_GROUP) => {
          dirty = false;
        }
        naga::Statement::Return { .. } => {
          assert!(
            !dirty,
            "{label}: reduction fn `{fn_name}` returns after a workgroup write without workgroupBarrier()"
          );
        }
        naga::Statement::Block(b) => {
          dirty = check_block(label, fn_name, module, func, b, dirty);
        }
        naga::Statement::If { accept, reject, .. } => {
          let d1 = check_block(label, fn_name, module, func, accept, dirty);
          let d2 = check_block(label, fn_name, module, func, reject, dirty);
          dirty = d1 || d2;
        }
        naga::Statement::Loop { body, continuing, .. } => {
          let d1 = check_block(label, fn_name, module, func, body, dirty);
          let d2 = check_block(label, fn_name, module, func, continuing, d1);
          dirty = d2;
        }
        naga::Statement::Switch { cases, .. } => {
          let mut out = false;
          for c in cases {
            out |= check_block(label, fn_name, module, func, &c.body, dirty);
          }
          dirty = out;
        }
        _ => {}
      }
    }
    dirty
  }
  for (_, f) in module.functions.iter() {
    let name = f.name.as_deref().unwrap_or("");
    if REDUCTION_FNS.contains(&name) {
      let _ = check_block(label, name, module, f, &f.body, false);
    }
  }
}

/// Existing portable kernels whose workgroup-uniform early `return` precedes a later
/// `workgroupBarrier()` (validated uniform by Naga `CONTROL_FLOW_UNIFORMITY`). Keep this list
/// exact so new portable kernels cannot introduce barrier-after-return hazards on FXC SM 5.0.
const ALLOWED_UNIFORM_BARRIER_AFTER_RETURN: &[(&str, &str)] = &[
  ("cohere_qkv_norm_pack", "main"),
  ("decode_combine", "main"),
  ("decode_pack", "main"),
  ("q35_attn_prep", "attn_prep_impl"),
  ("q35_attn_prep_b", "attn_prep_impl"),
  ("q3b_attend", "main"),
  ("q3b_attend_q8", "main"),
  ("q3b_combine", "main"),
  ("q3b_qkv_norm_pack", "qnp_norm_rope"),
  ("q3b_qkv_norm_pack_q8", "main"),
  ("q3b_qkv_norm_pack_q8", "qnp_norm_rope"),
  ("rel_attn_stream", "main"),
];

/// Existing kernels with intentional dynamic indexing into `AddressSpace::Function` arrays
/// (potential register-spill sites tracked explicitly so no new kernel adds one silently).
const ALLOWED_DYNAMIC_FN_ARRAYS: &[(&str, &str, &str)] = &[
  ("attention_fast", "main", "l"),
  ("attention_fast", "main", "m"),
  ("flash_f16_w32", "main", "sv"),
  ("flash_f16_w64", "main", "sv"),
  ("flash_portable", "main", "k"),
  ("q35_conv_silu", "main", "st"),
  ("relative_f16", "main", "k"),
  ("relative_f16", "main", "out"),
  ("relative_f16", "main", "out1"),
  ("relative_portable", "main", "out"),
  ("relative_portable", "main", "out1"),
  ("values", "main", "acc"),
];

/// Checks portable (SM 5.0 / FXC) kernels for `ControlBarrier(WORK_GROUP)` appearing after a
/// conditional `Return` in the same function/block.
fn ir_check_portable_barriers_after_return(
  kernel: &'static str,
  module: &naga::Module,
  findings: &mut BTreeSet<(&'static str, String)>,
) {
  fn check(
    kernel: &'static str,
    fn_name: &str,
    block: &naga::Block,
    mut saw_cond_return: bool,
    findings: &mut BTreeSet<(&'static str, String)>,
  ) -> bool {
    for stmt in block.iter() {
      match stmt {
        naga::Statement::ControlBarrier(b) if b.contains(naga::Barrier::WORK_GROUP) => {
          if saw_cond_return {
            findings.insert((kernel, fn_name.to_owned()));
          }
        }
        naga::Statement::If { accept, reject, .. } => {
          let r1 = check(kernel, fn_name, accept, saw_cond_return, findings);
          let r2 = check(kernel, fn_name, reject, saw_cond_return, findings);
          saw_cond_return |= r1 || r2;
        }
        naga::Statement::Switch { cases, .. } => {
          let mut any_ret = false;
          for c in cases {
            any_ret |= check(kernel, fn_name, &c.body, saw_cond_return, findings);
          }
          saw_cond_return |= any_ret;
        }
        naga::Statement::Loop { body, continuing, .. } => {
          let r1 = check(kernel, fn_name, body, saw_cond_return, findings);
          let r2 = check(kernel, fn_name, continuing, saw_cond_return, findings);
          saw_cond_return |= r1 || r2;
        }
        naga::Statement::Block(b) => {
          saw_cond_return = check(kernel, fn_name, b, saw_cond_return, findings);
        }
        naga::Statement::Return { .. } => saw_cond_return = true,
        _ => {}
      }
    }
    saw_cond_return
  }
  for (_, f) in module.functions.iter() {
    let _ = check(kernel, f.name.as_deref().unwrap_or("<anon>"), &f.body, false, findings);
  }
  for ep in &module.entry_points {
    let _ = check(kernel, &ep.name, &ep.function.body, false, findings);
  }
}

/// Returns `(fn_name, local_var_name)` for any dynamic index (`Expression::Access`) into a
/// `LocalVariable` (`AddressSpace::Function`) array.
fn ir_dynamic_function_array_indices(module: &naga::Module) -> Vec<(String, String)> {
  fn is_const_index(func: &naga::Function, idx: naga::Handle<naga::Expression>) -> bool {
    matches!(func.expressions[idx], naga::Expression::Literal(_) | naga::Expression::Constant(_))
  }
  fn root_local_array(
    module: &naga::Module,
    func: &naga::Function,
    mut expr: naga::Handle<naga::Expression>,
  ) -> Option<String> {
    loop {
      match func.expressions[expr] {
        naga::Expression::LocalVariable(lv) => {
          let var = &func.local_variables[lv];
          if matches!(module.types[var.ty].inner, naga::TypeInner::Array { .. }) {
            return Some(var.name.clone().unwrap_or_else(|| "<unnamed>".into()));
          }
          return None;
        }
        naga::Expression::Access { base, .. } | naga::Expression::AccessIndex { base, .. } => {
          expr = base;
        }
        _ => return None,
      }
    }
  }
  let mut found = BTreeSet::new();
  let mut scan = |f: &naga::Function| {
    let fname = f.name.clone().unwrap_or_else(|| "<entry>".into());
    for (_, expr) in f.expressions.iter() {
      if let naga::Expression::Access { base, index } = *expr
        && !is_const_index(f, index)
        && let Some(var_name) = root_local_array(module, f, base)
      {
        found.insert((fname.clone(), var_name));
      }
    }
  };
  for (_, f) in module.functions.iter() {
    scan(f);
  }
  for ep in &module.entry_points {
    scan(&ep.function);
  }
  found.into_iter().collect()
}

pub(crate) fn assembled_shaders_validate_and_translate_all_backends() {
  use crate::gpu::kernel::{Axis, Kernel};
  use crate::gpu::kernels::{
    FastRowM8, FastRowM16, GemmFastM8F16Kernel, GemmFastM8PackedKernel, GemmFastM16W32F16Kernel,
    GemmFastM16W32PackedKernel,
  };

  // Validate cooperative-matrix gemm_fast staging selection strings across Matrix8/16.
  for (def, w, rows) in [
    (GemmFastM8PackedKernel::DEF, GemmWeight::Q8_0, FastRowM8::Short as usize),
    (GemmFastM8PackedKernel::DEF, GemmWeight::Q8_0, FastRowM8::Tall as usize),
    (GemmFastM8F16Kernel::DEF, GemmWeight::F16, FastRowM8::Short as usize),
    (GemmFastM8F16Kernel::DEF, GemmWeight::F16, FastRowM8::Tall as usize),
    (GemmFastM16W32PackedKernel::DEF, GemmWeight::Q8_0, FastRowM16::Short as usize),
    (GemmFastM16W32PackedKernel::DEF, GemmWeight::Q8_0, FastRowM16::Tall as usize),
    (GemmFastM16W32F16Kernel::DEF, GemmWeight::F16, FastRowM16::Short as usize),
    (GemmFastM16W32F16Kernel::DEF, GemmWeight::F16, FastRowM16::Tall as usize),
  ] {
    let mut ov = Vec::new();
    if w != GemmWeight::F16 {
      GemmWeight::constants(w.index(), &mut ov);
    }
    if def.name.contains("m8") {
      FastRowM8::constants(rows, &mut ov);
    } else {
      FastRowM16::constants(rows, &mut ov);
    }
    let src = def.wgsl();
    let want = if w == GemmWeight::F16 {
      "stage_wf16_tile(n0, k0, lane);"
    } else {
      "stage_w_tile(n0, k0, lane);"
    };
    assert!(src.contains(want), "{}: missing {want}", def.name);
  }

  // Parse once per Def, then override/compact/validate/translate EVERY variant 0..def.variants
  // with production flags and real IR hazard lints.
  let mut dyn_fn_arrays = BTreeSet::new();
  let mut barrier_hazards = BTreeSet::new();
  for def in crate::gpu::kernels::ALL {
    let src = def.wgsl();
    assert_valid_module(def.name, &src);
    let caps = def.needs.to_naga();
    let (base_module, base_info) = assert_naga_valid(def.name, &src, caps);
    for variant in 0..def.variants {
      let mut ov = Vec::new();
      if def.variants > 1 {
        (def.constants)(variant, &mut ov);
      }
      let label =
        if def.variants == 1 { def.name.to_string() } else { format!("{}[v={variant}]", def.name) };
      let module = translate_all_backends(&label, &base_module, &base_info, caps, &ov);

      // IR subgroup & barrier audits.
      let (has_sg, has_sg_barrier) = ir_subgroup_usage(&module);
      if def.needs == crate::gpu::kernel::Caps::PORTABLE {
        assert!(!has_sg && !has_sg_barrier, "{label}: portable kernel uses subgroup ops/barrier");
        ir_check_portable_barriers_after_return(def.name, &module, &mut barrier_hazards);
      } else if def.needs.has(crate::gpu::kernel::Caps::SUBGROUP)
        && !def.needs.has(crate::gpu::kernel::Caps::COOP)
      {
        assert!(
          !has_sg_barrier,
          "{label}: non-coop subgroup kernel must not emit Barrier::SUB_GROUP"
        );
      }
      ir_check_reduction_barriers(&label, &module);

      for item in ir_dynamic_function_array_indices(&module) {
        dyn_fn_arrays.insert((def.name, item.0, item.1));
      }

      // All-kernel / all-variant LDS budgets.
      let lds = workgroup_bytes(&module);
      assert!(lds <= 32768, "{label}: workgroup storage {lds} B exceeds 32 KiB");
      let exact_lds = match def.name {
        "flash_portable" => Some(crate::gpu::kernels::FLASH_LDS),
        "relative_portable" => Some(crate::gpu::kernels::RELATIVE_LDS),
        "relative_16k" => Some(crate::gpu::kernels::RELATIVE_16K_LDS),
        "flash_sg" => Some(crate::gpu::kernels::FLASH_SG_LDS),
        "relative_f16" => Some(crate::gpu::kernels::RELATIVE_F16_LDS),
        "flash_coop8" => Some(crate::gpu::kernels::FLASH_COOP8_LDS),
        "flash_f16_w32" | "flash_f16_w64" => Some(crate::gpu::kernels::FLASH_F16_LDS),
        "attention_fast" => Some(crate::gpu::kernels::ATTENTION_FAST_LDS),
        "gemm_f16_16k_q8" | "gemm_f16_16k_f16" | "gemm_f16_16k_f32" => Some(2052),
        "gemm_f16_16k_exact_q8" | "gemm_f16_16k_exact_f16" | "gemm_f16_16k_exact_f32" => Some(4),
        _ => None,
      };
      if let Some(want) = exact_lds {
        assert_eq!(lds, want, "{label}: LDS constant drifted");
      }
      if def.name == "flash_causal" {
        assert!(lds <= 8192, "{label}: exceeds flash_causal 8 KiB floor ({lds} B)");
      }
      if def.name == "relative_16k"
        || def.name.starts_with("gemm_f16_16k_")
        || (def.name == "gemm_wide" && variant % 4 == 3)
      {
        assert!(lds <= 16384, "{label}: compact variant exceeds 16 KiB ({lds} B)");
      }
    }
  }
  let got_barriers: Vec<(&str, &str)> =
    barrier_hazards.iter().map(|(k, f)| (*k, f.as_str())).collect();
  assert_eq!(
    got_barriers, ALLOWED_UNIFORM_BARRIER_AFTER_RETURN,
    "portable barrier-after-return set drifted"
  );
  let got_dyn: Vec<(&str, &str, &str)> =
    dyn_fn_arrays.iter().map(|(k, f, v)| (*k, f.as_str(), v.as_str())).collect();
  assert_eq!(
    got_dyn, ALLOWED_DYNAMIC_FN_ARRAYS,
    "dynamic AddressSpace::Function array set drifted"
  );
}

fn coop_matrix(n: u32, scalar: wgpu::CooperativeScalarType) -> wgpu::CooperativeMatrixProperties {
  wgpu::CooperativeMatrixProperties {
    m_size: n,
    n_size: n,
    k_size: n,
    ab_type: scalar,
    cr_type: wgpu::CooperativeScalarType::F32,
    saturating_accumulation: false,
  }
}

fn noop_limits(max_lds: u32, max_inter_stage: u32) -> wgpu::Limits {
  wgpu::Limits {
    max_immediate_size: 32,
    max_compute_workgroup_storage_size: max_lds,
    max_inter_stage_shader_variables: max_inter_stage,
    ..wgpu::Limits::default()
  }
}

fn noop_adapter(
  features: wgpu::Features,
  limits: wgpu::Limits,
  device_type: wgpu::DeviceType,
  subgroups: [u32; 2],
) -> wgpu::Adapter {
  let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
    backends: wgpu::Backends::NOOP,
    backend_options: wgpu::BackendOptions {
      noop: wgpu::NoopBackendOptions {
        enable: true,
        limits: Some(limits),
        features: Some(features),
        device_type: Some(device_type),
        subgroup_min_size: Some(subgroups[0]),
        subgroup_max_size: Some(subgroups[1]),
      },
      ..Default::default()
    },
    ..wgpu::InstanceDescriptor::new_without_display_handle()
  });
  pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
    .expect("noop adapter")
}

struct NoopTierProfile {
  name: &'static str,
  backend: wgpu::Backend,
  driver: Driver,
  vendor: Vendor,
  silicon: Silicon,
  device_type: wgpu::DeviceType,
  features: wgpu::Features,
  subgroups: [u32; 2],
  matrices: Vec<wgpu::CooperativeMatrixProperties>,
  limits: wgpu::Limits,
  fast: bool,
  expected: KernelPlan,
  compact_lds: bool,
}

fn assert_no_failure(label: &str, gpu: &Gpu) {
  let err = gpu.failure.lock().unwrap_or_else(PoisonError::into_inner).clone();
  assert!(err.is_none(), "{label}: unexpected wgpu error: {err:?}");
}

fn check_lazy_gemm(
  device: &wgpu::Device,
  layout: &wgpu::PipelineLayout,
  tier: FastTier,
  name: &str,
) {
  let fg = FastGemm::new(tier);
  assert_eq!(fg.compiled_count(), 0, "{name}: FastGemm must start empty");
  for (idx, ty) in GemmWeight::ALL.into_iter().enumerate() {
    let init = || {
      let shader =
        fg.module_for(device, ty, |label, err| panic!("{name}: {label} failed: {err}")).unwrap();
      Some(
        fg.compile_pair(device, layout, shader, ty, None)
          .unwrap_or_else(|e| panic!("{name}: gemm_fast({ty:?}) failed: {e}")),
      )
    };
    assert!(fg.get_or_init(ty, init).is_some(), "{name}: gemm_fast({ty:?}) missing");
    assert_eq!(fg.compiled_count(), (idx + 1) * 2, "{name}: unexpected lazy pipeline count");
    // Second lookup must reuse the cached slot without invoking the initializer.
    assert!(
      fg.get_or_init(ty, || panic!("{name}: gemm_fast({ty:?}) recompiled")).is_some(),
      "{name}: cached gemm_fast({ty:?}) missing"
    );
  }
}

pub(crate) fn noop_tier_plans_construct_cleanly() {
  use wgpu::{Backend, CooperativeScalarType as Scalar, DeviceType, Features};

  let m8 = vec![coop_matrix(8, Scalar::F32), coop_matrix(8, Scalar::F16)];
  let m16 = vec![coop_matrix(16, Scalar::F16)];
  let navi_features =
    Features::IMMEDIATES | Features::SHADER_F16 | Features::SUBGROUP | Features::SUBGROUP_BARRIER;
  let profiles = [
    NoopTierProfile {
      name: "AMD Radeon RX 5700 XT (RADV NAVI10)",
      backend: Backend::Vulkan,
      driver: Driver::Radv,
      vendor: Vendor::Amd,
      silicon: Silicon::Generic,
      device_type: DeviceType::DiscreteGpu,
      features: navi_features,
      subgroups: [32, 64],
      matrices: vec![],
      limits: noop_limits(65536, 16),
      fast: true,
      expected: KernelPlan::NonCoop { f16_gemm: true, subgroup_attention: true },
      compact_lds: false,
    },
    NoopTierProfile {
      name: "PowerVR BXM-8-256",
      backend: Backend::Vulkan,
      driver: Driver::Other,
      vendor: Vendor::Other(0x1010),
      silicon: Silicon::Generic,
      device_type: DeviceType::IntegratedGpu,
      features: Features::IMMEDIATES | Features::SHADER_F16,
      subgroups: [128, 128],
      matrices: vec![],
      limits: noop_limits(16384, 8),
      fast: true,
      expected: KernelPlan::NonCoop { f16_gemm: true, subgroup_attention: false },
      compact_lds: true,
    },
    NoopTierProfile {
      name: "AMD Radeon 760M (RADV PHOENIX)",
      backend: Backend::Vulkan,
      driver: Driver::Radv,
      vendor: Vendor::Amd,
      silicon: Silicon::AmdPhoenix,
      device_type: DeviceType::IntegratedGpu,
      features: Features::IMMEDIATES | COOP,
      subgroups: [32, 64],
      matrices: m16.clone(),
      limits: noop_limits(65536, 16),
      fast: true,
      expected: KernelPlan::Matrix16(Matrix16::Wave64(RowTiling::Paired)),
      compact_lds: false,
    },
    NoopTierProfile {
      name: "AMD RDNA3 Wave64 (RADV)",
      backend: Backend::Vulkan,
      driver: Driver::Radv,
      vendor: Vendor::Amd,
      silicon: Silicon::Generic,
      device_type: DeviceType::DiscreteGpu,
      features: Features::IMMEDIATES | COOP,
      subgroups: [32, 64],
      matrices: m16.clone(),
      limits: noop_limits(65536, 16),
      fast: true,
      expected: KernelPlan::Matrix16(Matrix16::Wave64(RowTiling::Single)),
      compact_lds: false,
    },
    NoopTierProfile {
      name: "NVIDIA GeForce RTX 4060",
      backend: Backend::Vulkan,
      driver: Driver::Nvidia,
      vendor: Vendor::Nvidia,
      silicon: Silicon::Generic,
      device_type: DeviceType::DiscreteGpu,
      features: Features::IMMEDIATES | COOP,
      subgroups: [32, 32],
      matrices: m16,
      limits: noop_limits(49152, 16),
      fast: true,
      expected: KernelPlan::Matrix16(Matrix16::Wave32),
      compact_lds: false,
    },
    NoopTierProfile {
      name: "Apple M1",
      backend: Backend::Metal,
      driver: Driver::Metal,
      vendor: Vendor::Other(0),
      silicon: Silicon::Generic,
      device_type: DeviceType::IntegratedGpu,
      features: Features::IMMEDIATES | COOP,
      subgroups: [4, 64],
      matrices: m8.clone(),
      limits: noop_limits(32768, 16),
      fast: true,
      expected: KernelPlan::Matrix8(Metal8Gemm::Coop),
      compact_lds: false,
    },
    NoopTierProfile {
      name: "Apple M2",
      backend: Backend::Metal,
      driver: Driver::Metal,
      vendor: Vendor::Other(0),
      silicon: Silicon::Generic,
      device_type: DeviceType::IntegratedGpu,
      features: Features::IMMEDIATES | COOP | Features::PASSTHROUGH_SHADERS,
      subgroups: [4, 64],
      matrices: m8.clone(),
      limits: noop_limits(32768, 16),
      fast: true,
      expected: KernelPlan::Matrix8(Metal8Gemm::Simd),
      compact_lds: false,
    },
    NoopTierProfile {
      name: "Apple M5",
      backend: Backend::Metal,
      driver: Driver::Metal,
      vendor: Vendor::Other(0),
      silicon: Silicon::AppleM5OrNewer,
      device_type: DeviceType::IntegratedGpu,
      features: Features::IMMEDIATES | COOP | Features::PASSTHROUGH_SHADERS,
      subgroups: [4, 64],
      matrices: m8,
      limits: noop_limits(32768, 16),
      fast: true,
      expected: KernelPlan::Matrix8(Metal8Gemm::Tensor),
      compact_lds: false,
    },
    NoopTierProfile {
      name: "DX12 portable fallback",
      backend: Backend::Dx12,
      driver: Driver::Dx12,
      vendor: Vendor::Intel,
      silicon: Silicon::Generic,
      device_type: DeviceType::IntegratedGpu,
      features: Features::IMMEDIATES,
      subgroups: [32, 32],
      matrices: vec![],
      limits: noop_limits(32768, 16),
      fast: true,
      expected: KernelPlan::NonCoop { f16_gemm: false, subgroup_attention: false },
      compact_lds: false,
    },
    NoopTierProfile {
      name: "DX12 portable forced",
      backend: Backend::Dx12,
      driver: Driver::Dx12,
      vendor: Vendor::Intel,
      silicon: Silicon::Generic,
      device_type: DeviceType::IntegratedGpu,
      features: Features::IMMEDIATES,
      subgroups: [32, 32],
      matrices: vec![],
      limits: noop_limits(32768, 16),
      fast: false,
      expected: KernelPlan::Portable(PortableTile::Rows64),
      compact_lds: false,
    },
    NoopTierProfile {
      name: "llvmpipe CPU",
      backend: Backend::Vulkan,
      driver: Driver::Llvmpipe,
      vendor: Vendor::Llvmpipe,
      silicon: Silicon::Generic,
      device_type: DeviceType::Cpu,
      features: Features::IMMEDIATES | Features::SHADER_F16 | Features::SUBGROUP,
      subgroups: [8, 8],
      matrices: vec![],
      limits: noop_limits(32768, 16),
      fast: true,
      expected: KernelPlan::Portable(PortableTile::Cpu),
      compact_lds: false,
    },
  ];

  for profile in profiles {
    let adapter = noop_adapter(
      profile.features,
      profile.limits.clone(),
      profile.device_type,
      profile.subgroups,
    );
    let info = wgpu::AdapterInfo {
      name: profile.name.into(),
      backend: profile.backend,
      device_type: profile.device_type,
      subgroup_min_size: profile.subgroups[0],
      subgroup_max_size: profile.subgroups[1],
      ..wgpu::AdapterInfo::new(profile.device_type, profile.backend)
    };
    let facts = AdapterFacts {
      backend: profile.backend,
      driver: profile.driver,
      vendor: profile.vendor,
      silicon: profile.silicon,
      device_type: profile.device_type,
      features: profile.features,
      subgroups: profile.subgroups,
      matrices: profile.matrices,
    };
    let plan = KernelPlan::resolve(profile.fast, None, &facts, profile.name)
      .unwrap_or_else(|e| panic!("{}: resolve failed: {e}", profile.name));
    assert_eq!(plan, profile.expected, "{}: unexpected plan", profile.name);

    let gpu = Gpu::from_plan(&adapter, &info, &facts, plan)
      .unwrap_or_else(|e| panic!("{}: Gpu::from_plan failed: {e}", profile.name));
    assert_no_failure(profile.name, &gpu);
    assert_eq!(
      gpu.fast_gemm_pipeline_count(),
      0,
      "{}: fast GEMMs must not compile upfront",
      profile.name
    );

    // Lazy decoder module, lazy ops_test module, and explicit GemvCache bind-group layout.
    let _ = gpu.decoder();
    let _ = gpu.kernels.ops_test(&gpu.device);
    assert!(
      gpu.kernels.softmax.get(&gpu.device, &gpu.kernels.softmax_abi.layout, ()).is_ok(),
      "{}: softmax slot missing",
      profile.name
    );
    assert_no_failure(profile.name, &gpu);
    assert!(
      !gpu
        .rejected()
        .iter()
        .any(|r| matches!(r.kernel, KernelId::FlashCausal | KernelId::DecoderLayerNormSg)),
      "{}: unexpected lazy decoder rejection: {:?}",
      profile.name,
      gpu.rejected()
    );

    // Re-check fast / compact compilation directly so silent `try_compile` fallbacks cannot hide.
    match plan {
      KernelPlan::NonCoop { f16_gemm, subgroup_attention } => {
        if f16_gemm {
          let f16 = Portable::compile_f16_gemm(&gpu.device, None)
            .unwrap_or_else(|e| panic!("{}: compile_f16_gemm failed: {e}", profile.name));
          assert_eq!(f16.is_compact(), profile.compact_lds, "{}: compact mismatch", profile.name);
        }
        if profile.compact_lds {
          assert!(gpu.compact_ovf.is_some(), "{}: missing compact overflow guard", profile.name);
          let op_facts = gpu.op_facts();
          assert!(
            gpu.kernels.portable_flash_supports(&op_facts, 64, true),
            "{}: missing relative_16k",
            profile.name
          );
          assert!(
            !gpu.kernels.portable_flash_supports(&op_facts, 64, false),
            "{}: 16 KiB LDS cannot hold flash",
            profile.name
          );
          let (cols, rows) =
            wide_tile(PortableTile::Rows64, gpu.device.limits().max_compute_workgroup_storage_size);
          assert_eq!((cols, rows), (64, 32), "{}: expected compact wide tile", profile.name);
          let _ = module(
            &gpu.device,
            &<crate::gpu::kernels::GemmWideKernel as crate::gpu::kernel::Kernel>::DEF.wgsl(),
          );
        }
        if subgroup_attention {
          let op_facts = gpu.op_facts();
          let mut sk = Vec::new();
          assert!(
            crate::gpu::kernels::RELATIVE_F16.choose(&gpu.device, &op_facts, &mut sk).is_some(),
            "{}: relative_f16 failed: {sk:?}",
            profile.name
          );
          sk.clear();
          assert!(
            crate::gpu::kernels::FLASH_SG.choose(&gpu.device, &op_facts, &mut sk).is_some(),
            "{}: flash_sg failed: {sk:?}",
            profile.name
          );
          let mut skipped = Vec::new();
          let fc = crate::gpu::kernels::FLASH_CAUSAL.choose(&gpu.device, &op_facts, &mut skipped);
          assert!(fc.is_some(), "{}: flash_causal rejected: {skipped:?}", profile.name);
        }
      }
      KernelPlan::Matrix8(gemm) => {
        let op_facts = gpu.op_facts();
        compile_fast(&gpu.device, FastTier::Matrix8, &op_facts, &gpu.kernels.ops, None)
          .unwrap_or_else(|e| panic!("{}: Matrix8 compile_fast failed: {e}", profile.name));
        let mut sk = Vec::new();
        assert!(
          crate::gpu::kernels::ATTENTION_FAST.choose(&gpu.device, &op_facts, &mut sk).is_some(),
          "{}: attention_fast failed: {sk:?}",
          profile.name
        );
        assert!(
          crate::gpu::kernel::compile_def_cached(
            &gpu.device,
            &gpu.kernels.ops.conv_glu_abi.layout,
            <crate::gpu::kernels::ConvGluFastKernel as crate::gpu::kernel::Kernel>::DEF,
            &std::sync::OnceLock::new(),
            0,
            None,
          )
          .is_ok(),
          "{}: conv_glu_fast failed",
          profile.name
        );
        check_lazy_gemm(&gpu.device, &gpu.gemm_abi.layout, FastTier::Matrix8, profile.name);
        match gemm {
          Metal8Gemm::Coop => {}
          // `wgpu-core` rejects `create_shader_module_passthrough` on `Backend::Noop` with
          // `NotCompiledForBackend`; `compile_simd`/`compile_tensor` must fail cleanly with error
          // text recorded on `Device::rejected` without panicking or leaking an uncaptured error.
          Metal8Gemm::Simd => {
            let err = compile_simd(&gpu.device, &gpu.gemm_abi, None)
              .err()
              .unwrap_or_else(|| panic!("{}: noop unexpectedly accepted MSL", profile.name));
            assert!(
              matches!(&err, RejectionReason::Compile(msg) if !msg.is_empty()),
              "{}: unexpected compile_simd error: {err:?}",
              profile.name
            );
            assert!(
              gpu.info().rejected.iter().any(|r| {
                r.kernel == KernelId::GemmSimd
                  && matches!(&r.reason, RejectionReason::Compile(msg) if !msg.is_empty())
              }),
              "{}: missing gemm_simd rejection in {:?}",
              profile.name,
              gpu.info().rejected
            );
          }
          Metal8Gemm::Tensor => {
            let err = compile_tensor(&gpu.device, &gpu.gemm_abi, None)
              .err()
              .unwrap_or_else(|| panic!("{}: noop unexpectedly accepted MSL", profile.name));
            assert!(
              matches!(&err, RejectionReason::Compile(msg) if !msg.is_empty()),
              "{}: unexpected compile_tensor error: {err:?}",
              profile.name
            );
            assert!(
              gpu.info().rejected.iter().any(|r| {
                r.kernel == KernelId::GemmTensor
                  && matches!(&r.reason, RejectionReason::Compile(msg) if !msg.is_empty())
              }),
              "{}: missing gemm_tensor rejection in {:?}",
              profile.name,
              gpu.info().rejected
            );
          }
        }
      }
      KernelPlan::Matrix16(m16) => {
        let op_facts = gpu.op_facts();
        compile_fast(&gpu.device, FastTier::Matrix16(m16), &op_facts, &gpu.kernels.ops, None)
          .unwrap_or_else(|e| panic!("{}: Matrix16 compile_fast failed: {e}", profile.name));
        let mut sk = Vec::new();
        assert!(
          crate::gpu::kernels::RELATIVE_F16.choose(&gpu.device, &op_facts, &mut sk).is_some(),
          "{}: relative_f16 failed: {sk:?}",
          profile.name
        );
        check_lazy_gemm(&gpu.device, &gpu.gemm_abi.layout, FastTier::Matrix16(m16), profile.name);
      }
      KernelPlan::Portable(_) => {}
    }
    assert_no_failure(profile.name, &gpu);
  }

  // `try_compile` preserves wgpu error text for both module validation and pipeline creation.
  let adapter = noop_adapter(
    Features::IMMEDIATES | Features::SUBGROUP,
    noop_limits(32768, 16),
    DeviceType::IntegratedGpu,
    [32, 32],
  );
  let info = wgpu::AdapterInfo::new(DeviceType::IntegratedGpu, Backend::Vulkan);
  let facts = AdapterFacts::from_adapter(&adapter, &info);
  let plan = KernelPlan::NonCoop { f16_gemm: false, subgroup_attention: true };
  let gpu = Gpu::from_plan(&adapter, &info, &facts, plan).expect("noop subgroup device");

  let shader_err = compile_pipeline(
    &gpu.device,
    "@compute @workgroup_size(1) fn broken() { let x: u32 = true; }",
    "broken",
  )
  .expect_err("broken WGSL must fail inside try_compile");
  assert!(
    matches!(&shader_err, RejectionReason::Compile(msg) if msg.contains("u32") || msg.contains("bool")),
    "expected WGSL type error text, got: {shader_err:?}"
  );

  let ln_sg = module(
    &gpu.device,
    &<crate::gpu::kernels::LayerNormSgKernel as crate::gpu::kernel::Kernel>::DEF.wgsl(),
  );
  let pipe_err = try_compile(&gpu.device, || pipeline(&gpu.device, &ln_sg, "missing_entry", &[]))
    .expect_err("missing entry point must fail inside try_compile");
  assert!(
    matches!(&pipe_err, RejectionReason::Compile(msg) if msg.contains("missing_entry")),
    "expected entry-point error text, got: {pipe_err:?}"
  );
  assert_no_failure("try_compile error preservation", &gpu);
}

pub(crate) fn gemm_and_gemm_fast_bodies_share_no_duplicate_helpers() {
  use crate::gpu::kernel::Kernel;
  use crate::gpu::kernels::{GemmFastM8PackedKernel, GemmKernel};
  let a: BTreeSet<&str> = top_level_fns(GemmKernel::DEF.body).into_iter().collect();
  let b: BTreeSet<&str> = top_level_fns(GemmFastM8PackedKernel::DEF.body).into_iter().collect();
  let overlap: Vec<&str> = a.intersection(&b).copied().collect();
  assert_eq!(overlap, vec!["main"], "unexpected duplicated helpers: {overlap:?}");
}

pub(crate) fn metal_sources_share_helpers_without_duplicates() {
  use crate::gpu::kernel::{Interface, msl_params};
  use crate::gpu::kernels::Gemm;
  let tensor = gemm_tensor_source(&GemmWeight::ALL);
  let simd = gemm_simd_source(&crate::gpu::SIMD_WEIGHTS);
  let want_params = msl_params(Gemm::PARAMS);
  for (label, src) in [("gemm_tensor", &tensor), ("gemm_simd", &simd)] {
    for sig in [
      "static float gelu(",
      "static float swish_r(",
      "static float swish_l(",
      "static inline half4 load_dense_w4(",
      "static inline void epilogue(",
      "struct Params {",
    ] {
      assert_eq!(src.matches(sig).count(), 1, "{label}: expected 1 `{sig}`");
    }
    assert!(src.contains("#include <metal_stdlib>"), "{label}: missing metal_stdlib include");
    assert!(
      src.contains(&want_params),
      "{label}: Params struct drifted from kernel::msl_params(Gemm::PARAMS)"
    );
  }
  for w in GemmWeight::ALL {
    let tag = format!("host_name(\"{}\")", w.tensor_entry());
    assert_eq!(tensor.matches(&tag).count(), 1, "gemm_tensor missing {tag}");
    let decl = format!("constant constexpr int {} = {};", w.msl_const(), w as u8);
    assert_eq!(tensor.matches(&decl).count(), 1, "gemm_tensor missing `{decl}`");
    assert_eq!(simd.matches(&decl).count(), 1, "gemm_simd missing `{decl}`");
  }
  // Verify Metal WTYPE discriminants and epilogue mode cases match Rust/WGSL.
  for (w, id) in [
    (GemmWeight::F32, 0),
    (GemmWeight::F16, 1),
    (GemmWeight::Q8_0, 2),
    (GemmWeight::Q5_0, 3),
    (GemmWeight::Q4_0, 4),
    (GemmWeight::Q4_1, 5),
    (GemmWeight::Q5_1, 6),
    (GemmWeight::Q4_K, 7),
    (GemmWeight::Q6_K, 8),
    (GemmWeight::Q5_K, 9),
  ] {
    assert_eq!(w as u8, id, "GemmWeight::{w:?} discriminant drifted");
    if id >= 3 {
      let pat = format!("if (WTYPE == {})", w.msl_const());
      if id != 9 {
        assert!(tensor.contains(&pat), "gemm_tensor missing `{pat}` for {w:?}");
      }
    }
  }
  for &(name, mode) in &crate::gpu::Epilogue::MSL_MODES {
    let decl = format!("constant constexpr uint {name} = {mode}u;");
    assert_eq!(tensor.matches(&decl).count(), 1, "gemm_tensor missing `{decl}`");
    assert_eq!(simd.matches(&decl).count(), 1, "gemm_simd missing `{decl}`");
    if mode != 0 {
      assert!(
        simd.contains(&format!("case {name}:")) && tensor.contains(&format!("case {name}:")),
        "Metal epilogue missing case {name}"
      );
      assert!(
        crate::gpu::kernels::GEMM_EPILOGUE.src.contains(&format!("case {mode}u:")),
        "WGSL epilogue missing case {mode}u"
      );
    }
  }
}

pub(crate) fn reductions_barrier_before_reusing_workgroup_memory() {
  use crate::gpu::kernels::{
    GEMM_GROUP_SUM, GEMM_GROUP_SUM_SG, GEMM_SUM64, GEMM_SUM64_SG, MAX64, MAX64_SG, REDUCE128,
    REDUCE128_SG, REDUCE256, REDUCE256_SG,
  };
  let subgroup_ops = ["subgroupAdd(", "subgroupMax(", "subgroupShuffleXor(", "subgroupShuffle("];
  for (label, src) in [
    ("gemm_group_sum", GEMM_GROUP_SUM.src),
    ("gemm_sum64", GEMM_SUM64.src),
    ("max64", MAX64.src),
    ("reduce128", REDUCE128.src),
    ("reduce256", REDUCE256.src),
    ("q3b_max32", include_str!("kernels/q3b_max32.wgsl")),
    ("q3b_reduce256_pair", include_str!("kernels/q3b_reduce256_pair.wgsl")),
  ] {
    assert!(
      src.contains("workgroupBarrier();\n  return r;"),
      "portable {label} missing trailing barrier before return:\n{src}"
    );
    for op in subgroup_ops {
      assert!(!src.contains(op), "portable {label} contains subgroup op `{op}`");
    }
  }
  let narrow = GEMM_GROUP_SUM_SG.src;
  assert!(!narrow.contains("red["), "group_sum_sg must use zero LDS: {narrow}");
  assert!(!narrow.contains("workgroupBarrier()"), "group_sum_sg must use zero barriers: {narrow}");
  assert!(!narrow.contains("subgroupAdd(1u)"), "group_sum_sg must not query wave width: {narrow}");
  assert!(GEMM_GROUP_SUM_SG.uses.is_empty(), "group_sum_sg must not pull RED256");
  for (label, src) in [("gemm_sum64_sg", GEMM_SUM64_SG.src), ("max64_sg", MAX64_SG.src)] {
    assert!(!src.contains("red["), "{label} must use red8 (32 B), not red (1024 B):\n{src}");
    assert!(src.contains("red8["), "{label} missing 32 B fallback:\n{src}");
    assert!(
      src.contains("if (width >= 64u) {\n    return r;"),
      "{label} must skip barrier on width >= 64:\n{src}"
    );
    assert!(src.contains("workgroupBarrier();\n  return t;"), "{label}:\n{src}");
  }
  for (label, src, wg) in
    [("reduce128_sg", REDUCE128_SG.src, 128), ("reduce256_sg", REDUCE256_SG.src, 256)]
  {
    let fast_return = format!("if (width >= {wg}u) {{\n    workgroupBarrier();\n    return r;");
    assert!(src.contains(&fast_return), "{label} missing fast-path barrier:\n{src}");
    assert!(src.contains("workgroupBarrier();\n  return t;"), "{label}:\n{src}");
  }
  let pair = include_str!("kernels/q3b_reduce256_pair_sg.wgsl");
  assert!(
    pair.contains("if (width >= 256u) {\n    workgroupBarrier();\n    return vec2(r0, r1);"),
    "{pair}"
  );
  assert!(pair.contains("workgroupBarrier();\n  return vec2(t0, t1);"), "{pair}");
}

pub(crate) fn portable_sources_contain_no_subgroup_ops_or_tanh() {
  use crate::gpu::kernel::Kernel;
  let subgroup_ops = ["subgroupAdd(", "subgroupMax(", "subgroupShuffleXor(", "subgroupShuffle("];
  let has_tanh_call = |src: &str| {
    src.lines().any(|line| {
      let code = line.split("//").next().unwrap_or("");
      code.match_indices("tanh(").any(|(i, _)| {
        !code
          .as_bytes()
          .get(i.wrapping_sub(1))
          .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_')
      })
    })
  };
  for def in [
    crate::gpu::kernels::GemmF16Q8Kernel::DEF,
    crate::gpu::kernels::GemmF16F16Kernel::DEF,
    crate::gpu::kernels::GemmF16F32Kernel::DEF,
    crate::gpu::kernels::GemmF16CompactQ8Kernel::DEF,
    crate::gpu::kernels::GemmF16CompactF16Kernel::DEF,
    crate::gpu::kernels::GemmF16CompactF32Kernel::DEF,
  ] {
    let src = def.wgsl();
    for op in subgroup_ops {
      assert!(!src.contains(op), "{} contains subgroup op `{op}`", def.name);
    }
  }
  for def in crate::gpu::kernels::ALL {
    if def.needs == crate::gpu::kernel::Caps::PORTABLE {
      let src = def.wgsl();
      for op in subgroup_ops {
        assert!(!src.contains(op), "portable kernel {} contains subgroup op `{op}`", def.name);
      }
      assert!(!src.contains("enable f16;"), "portable kernel {} contains `enable f16;`", def.name);
      assert!(!has_tanh_call(&src), "portable kernel {} contains FXC-unsafe `tanh(`", def.name);
    }
  }
}

pub(crate) fn pass3_shared_helpers_and_tiger_templates_are_wired() {
  use crate::gpu::kernel::Kernel;
  use crate::gpu::kernels::{
    ArgmaxMergeKernel, ArgmaxPartKernel, ArgmaxRowsKernel, ConvGluFastKernel, LayerNormFastKernel,
    LayerNormKernel, Q3bAttendKernel, Q3bAttendQ8Kernel, Q35ArgmaxBMergeKernel,
    Q35ArgmaxBPartKernel, RotaryKernel,
  };
  let argmax_part = ArgmaxPartKernel::DEF.wgsl();
  let argmax_merge = ArgmaxMergeKernel::DEF.wgsl();
  let argmax_rows = ArgmaxRowsKernel::DEF.wgsl();
  let q35_argmax_part = Q35ArgmaxBPartKernel::DEF.wgsl();
  let q35_argmax_merge = Q35ArgmaxBMergeKernel::DEF.wgsl();
  for (label, src) in [
    ("argmax_part", &argmax_part),
    ("argmax_merge", &argmax_merge),
    ("argmax_rows", &argmax_rows),
    ("q35_argmax_b_part", &q35_argmax_part),
    ("q35_argmax_b_merge", &q35_argmax_merge),
  ] {
    assert_eq!(src.matches("fn argmax_step(").count(), 1, "{label}: argmax_step");
    assert_eq!(src.matches("fn argmax_reduce256(").count(), 1, "{label}: argmax_reduce256");
    assert!(!src.contains("amb_v"), "{label}: stale amb_v declaration");
  }
  assert!(
    LayerNormFastKernel::DEF.wgsl().contains("rope_rot("),
    "layer_norm_fast should reuse rope_rot"
  );
  assert!(
    LayerNormFastKernel::DEF.wgsl().contains("normalized("),
    "layer_norm_fast should reuse normalized"
  );
  assert!(
    ConvGluFastKernel::DEF.wgsl().contains("conv_glu_acc(")
      && ConvGluFastKernel::DEF.wgsl().contains("silu("),
    "conv_glu_fast should reuse conv_glu_acc and silu"
  );
  assert!(LayerNormKernel::DEF.wgsl().contains("rope_rot("), "layer_norm should reuse rope_rot");
  assert!(RotaryKernel::DEF.wgsl().contains("rope_rot("), "rotary should reuse rope_rot");

  let q3b_attend = Q3bAttendKernel::DEF.wgsl();
  for sig in ["fn kv_dot_k_pair(", "fn kv_v_acc_pair(", "fn kv_dot_k(", "fn kv_v_acc("] {
    assert_eq!(q3b_attend.matches(sig).count(), 1, "q3b_attend: expected 1 `{sig}`");
  }
  let q3b_attend_q8 = Q3bAttendQ8Kernel::DEF.wgsl();
  for sig in ["fn q8_dot8_pair(", "fn q8_dot8_single(", "fn load_q4(", "fn load_vsc("] {
    assert_eq!(q3b_attend_q8.matches(sig).count(), 1, "q3b_attend_q8: expected 1 `{sig}`");
  }
  for def in [crate::gpu::kernels::FlashSgKernel::DEF, crate::gpu::kernels::RelativeF16Kernel::DEF]
  {
    let src = def.wgsl();
    assert_eq!(src.matches("online_softmax_exp2(").count(), 2, "{}: def + call", def.name);
  }
  for def in [
    crate::gpu::kernels::FlashPortableKernel::DEF,
    crate::gpu::kernels::RelativePortableKernel::DEF,
  ] {
    let src = def.wgsl();
    assert_eq!(src.matches("online_softmax_fx(").count(), 2, "{}: def + call", def.name);
  }

  use crate::gpu::kernels::{
    TigerDwConvNormHKernel, TigerDwConvNormImsF32Kernel, TigerDwConvNormImsHKernel,
    TigerDwConvNormKernel, TigerDwConvNormPairHKernel, TigerDwConvNormPairKernel,
    TigerGlobLnKernel, TigerLnAddResInplaceKernel, TigerLnAddResPackKernel,
    TigerLnAddResTransposeKernel, TigerOutProjPostKernel, TigerQkvPostKernel,
    TigerQkvPostTiledKernel, TigerSoftmaxRowsKernel,
  };
  for def in [
    TigerGlobLnKernel::DEF,
    TigerDwConvNormKernel::DEF,
    TigerDwConvNormHKernel::DEF,
    TigerDwConvNormPairKernel::DEF,
    TigerDwConvNormPairHKernel::DEF,
    TigerDwConvNormImsHKernel::DEF,
    TigerDwConvNormImsF32Kernel::DEF,
    TigerQkvPostTiledKernel::DEF,
    TigerQkvPostKernel::DEF,
    TigerSoftmaxRowsKernel::DEF,
    TigerOutProjPostKernel::DEF,
    TigerLnAddResTransposeKernel::DEF,
    TigerLnAddResInplaceKernel::DEF,
    TigerLnAddResPackKernel::DEF,
  ] {
    let src = def.wgsl();
    assert_eq!(src.matches("fn main(").count(), 1, "{}: expected 1 `fn main(`", def.name);
  }
  assert!(
    TigerQkvPostTiledKernel::DEF.wgsl().contains("zero_qkv_pad(")
      && TigerQkvPostKernel::DEF.wgsl().contains("zero_qkv_pad("),
    "tiger qkv kernels should share zero_qkv_pad"
  );
  assert!(
    TigerSoftmaxRowsKernel::DEF.wgsl().contains("fn reduce("),
    "tiger_softmax_rows should reuse REDUCE256"
  );
  for def in [
    TigerOutProjPostKernel::DEF,
    TigerLnAddResTransposeKernel::DEF,
    TigerLnAddResInplaceKernel::DEF,
    TigerLnAddResPackKernel::DEF,
  ] {
    let src = def.wgsl();
    assert_eq!(src.matches("fn ln_stats64(").count(), 1, "{}: expected 1 ln_stats64", def.name);
    assert_eq!(src.matches("fn sum64(").count(), 1, "{}: expected 1 sum64", def.name);
  }
  for def in
    [TigerDwConvNormHKernel::DEF, TigerDwConvNormImsHKernel::DEF, TigerDwConvNormImsF32Kernel::DEF]
  {
    let src = def.wgsl();
    assert_eq!(src.matches("fn dw_h_stats(").count(), 1, "{}: expected 1 dw_h_stats", def.name);
    assert_eq!(src.matches("fn dw_h_apply(").count(), 1, "{}: expected 1 dw_h_apply", def.name);
    assert_eq!(src.matches("fn dw_h_store(").count(), 1, "{}: expected 1 dw_h_store", def.name);
  }
}

pub(crate) fn kernel_frag_dedup_packed_and_interface() {
  use crate::gpu::kernel::{Caps, Def, Frag, Interface, Kernel, msl_params};
  use crate::gpu::kernels::{
    ArgmaxMergeParams, ArgmaxParams, ArgmaxRowsParams, AttentionFast, AttentionFastKernel,
    CausalConv2dParams, CausalConvGluParams, ConvGlu, ConvGluFastKernel, ConvGluKernel,
    ConvGluParams, ConvGluSgKernel, CopyColsParams, DepthwiseParams, FddtParams,
    FirstDepthwiseParams, FlashCausal, FlashCausalKernel, FlashCausalParams, FlashCoop8,
    FlashCoop8Kernel, FlashF16, FlashF16W32Kernel, FlashF16W64Kernel, FlashParams,
    FlashPortableKernel, FlashSgKernel, FlashVec4, FlattenParams, GroupNormParams, Im2colParams,
    LayerNorm, LayerNormFastKernel, LayerNormKernel, LayerNormParams, LayerNormSgKernel,
    MarkParams, PV_ACC_FK_32, PV_ACC_FK_F32, PV_ACC_RQ, PV_ACC_RR2, RelAttnStreamParams,
    RelAttnStreamSg, RelAttnStreamSgKernel, Relative16kKernel, RelativeF16, RelativeF16Kernel,
    RelativePortableKernel, RelativeVec4, ReluParams, RotaryParams, ScoresParams, Shape,
    ShiftKvCacheParams, SoftmaxParams, SwigluParams, ValuesParams,
  };

  // Diamond DAG: shared leaf `A` is referenced via both `B` and `C`, emitted once before both.
  static A: Frag = Frag { src: "fn leaf_a() -> u32 { return 1u; }", uses: &[] };
  static B: Frag = Frag { src: "fn mid_b() -> u32 { return leaf_a(); }", uses: &[&A] };
  static C: Frag = Frag { src: "fn mid_c() -> u32 { return leaf_a(); }", uses: &[&A] };
  static DIAMOND: Def = Def {
    name: "diamond",
    body: "@compute @workgroup_size(WG) fn main() { let _ = mid_b() + mid_c(); }",
    uses: &[&B, &C],
    needs: Caps::PORTABLE,
    wg: 1,
    params: &[],
    binds: &[],
    variants: 1,
    constants: |_, _| {},
  };
  let wgsl = DIAMOND.wgsl();
  assert_eq!(wgsl.matches("fn leaf_a(").count(), 1, "diamond leaf duplicated:\n{wgsl}");
  let pos_a = wgsl.find("fn leaf_a(").unwrap();
  let pos_b = wgsl.find("fn mid_b(").unwrap();
  let pos_c = wgsl.find("fn mid_c(").unwrap();
  assert!(pos_a < pos_b && pos_a < pos_c, "diamond dependency order wrong:\n{wgsl}");

  // Checked bit-field packing: valid extremes round-trip, any overflow yields `None`.
  let s = Shape::new(8, 2, 128).expect("valid shape");
  assert_eq!((s.heads(), s.group(), s.hd()), (8, 2, 128));
  let max = Shape::new(0xffff, 0xff, 0xff).expect("max shape");
  assert_eq!((max.heads(), max.group(), max.hd()), (0xffff, 0xff, 0xff));
  assert!(Shape::new(0x1_0000, 1, 64).is_none());
  assert!(Shape::new(8, 0x100, 64).is_none());
  assert!(Shape::new(8, 1, 0x100).is_none());

  // Immediate layout sizes and MSL struct generation.
  assert_eq!(std::mem::size_of::<FlashCausalParams>(), 28);
  assert_eq!(std::mem::size_of::<SoftmaxParams>(), 8);
  for (name, size) in [
    ("LayerNormParams", std::mem::size_of::<LayerNormParams>()),
    ("Im2colParams", std::mem::size_of::<Im2colParams>()),
    ("ConvGluParams", std::mem::size_of::<ConvGluParams>()),
    ("RotaryParams", std::mem::size_of::<RotaryParams>()),
    ("GroupNormParams", std::mem::size_of::<GroupNormParams>()),
    ("SwigluParams", std::mem::size_of::<SwigluParams>()),
    ("ReluParams", std::mem::size_of::<ReluParams>()),
    ("ArgmaxParams", std::mem::size_of::<ArgmaxParams>()),
    ("ArgmaxMergeParams", std::mem::size_of::<ArgmaxMergeParams>()),
    ("MarkParams", std::mem::size_of::<MarkParams>()),
    ("CopyColsParams", std::mem::size_of::<CopyColsParams>()),
    ("DepthwiseParams", std::mem::size_of::<DepthwiseParams>()),
    ("FirstDepthwiseParams", std::mem::size_of::<FirstDepthwiseParams>()),
    ("FlattenParams", std::mem::size_of::<FlattenParams>()),
    ("ScoresParams", std::mem::size_of::<ScoresParams>()),
    ("ValuesParams", std::mem::size_of::<ValuesParams>()),
    ("FlashParams", std::mem::size_of::<FlashParams>()),
    ("ArgmaxRowsParams", std::mem::size_of::<ArgmaxRowsParams>()),
    ("FddtParams", std::mem::size_of::<FddtParams>()),
    ("CausalConv2dParams", std::mem::size_of::<CausalConv2dParams>()),
    ("CausalConvGluParams", std::mem::size_of::<CausalConvGluParams>()),
    ("RelAttnStreamParams", std::mem::size_of::<RelAttnStreamParams>()),
    ("ShiftKvCacheParams", std::mem::size_of::<ShiftKvCacheParams>()),
  ] {
    assert!(size > 0 && size <= crate::gpu::kernel::MAX_IMMEDIATES, "{name}: {size} B");
    assert_eq!(size % 4, 0, "{name}: {size} B not 4-byte aligned");
  }
  assert_eq!(std::mem::size_of::<ScoresParams>(), 24);
  assert_eq!(std::mem::size_of::<ValuesParams>(), 20);
  assert_eq!(std::mem::size_of::<FlashParams>(), 28);
  assert_eq!(
    msl_params(FlashCausal::PARAMS),
    "struct Params {\n  uint rows;\n  uint pos;\n  uint cols;\n  uint stride;\n  uint shape;\n  float scale;\n  uint kv_off;\n};\n"
  );

  // Attention and GEMM ProbeSpecs derive bindings, output index, and immediate counts from
  // `Interface`.
  use crate::gpu::kernels::{Gemm, GemmCompactParams, GemmParams};
  use crate::gpu::tiers::ProbeSpec;
  let check_probe = |spec: ProbeSpec<'_>, bindings: usize, output: usize, params: usize| {
    assert_eq!((spec.bindings, spec.output, spec.params), (bindings, output, params));
  };
  check_probe(ProbeSpec::of_interface::<Gemm>(None), 5, 2, 8);
  assert_eq!(std::mem::size_of::<GemmParams>(), 32);
  assert_eq!(std::mem::size_of::<GemmCompactParams>(), 24);
  check_probe(ProbeSpec::of_interface::<FlashVec4>(None), 3, 2, 7);
  check_probe(ProbeSpec::of_interface::<FlashF16>(None), 3, 2, 7);
  check_probe(ProbeSpec::of_interface::<FlashCoop8>(None), 3, 2, 7);
  check_probe(ProbeSpec::of_interface::<RelativeVec4>(None), 3, 2, 7);
  check_probe(ProbeSpec::of_interface::<RelativeF16>(None), 4, 3, 7);
  check_probe(ProbeSpec::of_interface::<AttentionFast>(None), 4, 3, 7);
  check_probe(ProbeSpec::of_interface_out::<LayerNorm>(None, 3), 6, 3, 4);
  check_probe(ProbeSpec::of_interface::<ConvGlu>(None), 6, 5, 4);
  check_probe(ProbeSpec::of_interface::<RelAttnStreamSg>(None), 5, 4, 6);

  // `ops` / `spatial` shared helper dedup and subgroup capability gates.
  for def in [LayerNormKernel::DEF, LayerNormSgKernel::DEF, LayerNormFastKernel::DEF] {
    let wgsl = def.wgsl();
    assert!(wgsl.matches("fn reduce(").count() <= 1, "{}: duplicate reduce", def.name);
    assert_eq!(wgsl.matches("fn normalized(").count(), 1, "{}: duplicate normalized", def.name);
    assert_eq!(wgsl.matches("fn rope_rot(").count(), 1, "{}: duplicate rope_rot", def.name);
  }
  for def in [ConvGluKernel::DEF, ConvGluSgKernel::DEF, ConvGluFastKernel::DEF] {
    let wgsl = def.wgsl();
    assert!(wgsl.matches("fn reduce(").count() <= 1, "{}: duplicate reduce", def.name);
    assert_eq!(wgsl.matches("fn conv_glu_acc(").count(), 1, "{}: duplicate conv_glu_acc", def.name);
    assert_eq!(wgsl.matches("fn silu(").count(), 1, "{}: duplicate silu", def.name);
  }
  for def in [
    LayerNormSgKernel::DEF,
    LayerNormFastKernel::DEF,
    ConvGluSgKernel::DEF,
    ConvGluFastKernel::DEF,
    RelAttnStreamSgKernel::DEF,
  ] {
    let m = naga::front::wgsl::parse_str(&def.wgsl()).expect("subgroup op parses");
    assert!(
      Validator::new(ValidationFlags::all(), Caps::PORTABLE.to_naga()).validate(&m).is_err(),
      "{} unexpectedly validated without SUBGROUP",
      def.name
    );
  }

  for (label, frag) in [
    ("PV_ACC_FK_32", &PV_ACC_FK_32),
    ("PV_ACC_FK_F32", &PV_ACC_FK_F32),
    ("PV_ACC_RQ", &PV_ACC_RQ),
    ("PV_ACC_RR2", &PV_ACC_RR2),
  ] {
    assert_eq!(frag.src.matches("for (var j = 0u; j < 32u; j++)").count(), 1, "{label} loop");
  }

  // Attention Frag DAG dedup: shared helpers appear once per module.
  for def in [
    FlashPortableKernel::DEF,
    RelativePortableKernel::DEF,
    Relative16kKernel::DEF,
    FlashSgKernel::DEF,
    RelativeF16Kernel::DEF,
    FlashCoop8Kernel::DEF,
    FlashF16W32Kernel::DEF,
    FlashF16W64Kernel::DEF,
    AttentionFastKernel::DEF,
  ] {
    let src = def.wgsl();
    for helper in [
      "fn pack4(",
      "fn unpack4(",
      "fn store_fp(",
      "fn max_lanes(",
      "fn sum_lanes(",
      "fn online_softmax_fx(",
      "fn online_softmax_exp2(",
      "fn pv_acc_fk(",
      "fn pv_acc_rq(",
      "fn pv_acc_rr2(",
      "alias AM =",
    ] {
      assert!(src.matches(helper).count() <= 1, "{}: duplicated `{helper}`", def.name);
    }
  }
  assert!(
    Relative16kKernel::DEF.wgsl().contains("enable f16;")
      && !Relative16kKernel::DEF.wgsl().contains("subgroup"),
    "relative_16k must use f16 without subgroup ops"
  );
  assert!(
    FlashF16W32Kernel::DEF.wgsl().contains("const WG: u32 = 128u;")
      && FlashF16W64Kernel::DEF.wgsl().contains("const WG: u32 = 256u;"),
    "flash_f16 WG constants mismatch"
  );

  // Strict capability gate rejects subgroup/coop/f16 attention kernels when declared portable.
  let fc_src = FlashCausalKernel::DEF.wgsl();
  let module = naga::front::wgsl::parse_str(&fc_src).expect("flash_causal parses");
  assert!(
    Validator::new(ValidationFlags::all(), Caps::PORTABLE.to_naga()).validate(&module).is_err(),
    "flash_causal unexpectedly validated without SUBGROUP"
  );
  Validator::new(ValidationFlags::all(), Caps::SUBGROUP.to_naga())
    .validate(&module)
    .expect("flash_causal validates with SUBGROUP");
  for def in [
    FlashSgKernel::DEF,
    RelativeF16Kernel::DEF,
    FlashCoop8Kernel::DEF,
    FlashF16W32Kernel::DEF,
    AttentionFastKernel::DEF,
  ] {
    let m = naga::front::wgsl::parse_str(&def.wgsl()).expect("attention kernel parses");
    assert!(
      Validator::new(ValidationFlags::all(), Caps::PORTABLE.to_naga()).validate(&m).is_err(),
      "{} unexpectedly validated as PORTABLE",
      def.name
    );
  }

  // F32-staged gemm_wide keeps zero `pack2x16float` calls; F16-staged gemm keeps overflow guard.
  let wide_src = crate::gpu::kernels::GemmWideKernel::DEF.wgsl();
  let wide_code: String = wide_src.lines().filter(|l| !l.trim_start().starts_with("//")).collect();
  assert!(wide_code.contains("var<workgroup> at: array<vec4<f32>, AT>;"));
  assert!(wide_code.contains("var<workgroup> wt: array<vec4<f32>, WT>;"));
  assert!(!wide_code.contains("at16") && !wide_code.contains("wt16"));
  assert!(!wide_code.contains("(pack2x16float("));
  let gemm_src = crate::gpu::kernels::GemmKernel::DEF.wgsl();
  let gemm_code: String = gemm_src.lines().filter(|l| !l.trim_start().starts_with("//")).collect();
  assert!(gemm_code.contains("var<workgroup> at16: array<vec2<u32>, AT>;"));
  assert!(gemm_code.contains("var<workgroup> wt16: array<vec2<u32>, WT>;"));
  assert!(gemm_code.contains(">= vec4(0x477ff000u)"));
  assert!(gemm_code.contains("fn exact_dot("));

  // GEMM/GEMV Frag DAG dedup: shared helpers appear at most once per module.
  for def in crate::gpu::kernels::ALL {
    if def.name.starts_with("gemm") || def.name.starts_with("gemv") || def.name == "embed" {
      let src = def.wgsl();
      for helper in [
        "fn w_words(",
        "fn w_floats(",
        "fn dot8(",
        "fn load_w8(",
        "fn group_sum(",
        "fn sum64(",
        "fn epilogue(",
        "fn to_half(",
        "fn pack4(",
        "fn unpack4(",
        "fn store_row_strided(",
      ] {
        assert!(src.matches(helper).count() <= 1, "{}: duplicated `{helper}`", def.name);
      }
    }
  }

  // Migrated small model/decoder kernels: packed flags, Params sizes, Frag drift, DAG dedup, and
  // subgroup capability gates.
  use crate::gpu::kernels::{
    CohereHeadNormKernel, CohereHeadNormParams, CohereHeadNormSgKernel, CohereQkvNormPackKernel,
    CohereQkvNormPackParams, CohereQkvNormPackSgKernel, CohereSwigluRowsParams, DecodeAttendParams,
    DecodeAttendSgKernel, DecodeCombineSgKernel, DecodePackParams, G3AttendParams, G3GegluParams,
    G3KvPackParams, G3RmsAddParams, G3ScaleParams, G4AttendParams, G4AttendRowsPosSgKernel,
    G4AttendRowsSgKernel, G4GeluMulParams, G4HeadNormRowsParams, G4HeadNormRowsSgKernel,
    G4PackParams, G4PleParams, G4RmsAddScaleParams, G4RmsAddScaleSgKernel, Im2col2dFlags,
    Q3bAttendParams, Q3bAttendQ8SgKernel, Q3bAttendSgKernel, Q3bCombineSgKernel, Q3bHeadsTpw,
    Q3bPackQ8AtSgKernel, Q3bPackQ8Params, Q3bQkvNormPackQ8SgKernel, Q3bQkvNormPackSgKernel,
    Q3bQkvParams, Q3bRopeSpec, Q35ArgmaxBMergeParams, Q35ArgmaxBPartParams, Q35AttendBParams,
    Q35AttendGatedBSgKernel, Q35AttendGatedSgKernel, Q35AttendParams, Q35AttnPrepBParams,
    Q35AttnPrepBSgKernel, Q35AttnPrepParams, Q35AttnPrepSgKernel, Q35BaLayout,
    Q35CombineGatedBSgKernel, Q35CombineGatedSgKernel, Q35ConvBParams, Q35ConvParams,
    Q35CopyU32Params, Q35GdnPrepParams, Q35GdnPrepSgKernel, Q35GdnRecurBParams,
    Q35GdnRecurBSgKernel, Q35GdnRecurParams, Q35GdnRecurSgKernel, Q35HeadCounts, Q35HeadLane,
    Q35HeadRope, Q35IncPosParams, Q35NormGatedParams, Q35NormGatedSgKernel, Q35RowsReset,
    TigerAddPackResParams, TigerAvgPool5HParams, TigerAvgPoolAddHParams,
    TigerConcatTransposeParams, TigerDwConvFlags, TigerDwConvParams, TigerDwImsParams,
    TigerDwPairParams, TigerGlobLnParams, TigerLnAddResTransposeParams, TigerLnResParams,
    TigerOutProjPostParams, TigerQkvPostParams, TigerScatterCtxParams, TigerScatterFlag,
    TigerSoftmaxRowsParams, ZapColMeanParams, ZapConvParams, ZapDw2dParams, ZapGateParams,
    ZapIm2col2dParams, ZapMixNormParams, ZapMixNormSgKernel, ZapRmsNormParams,
    ZapRmsNormRowSgKernel, ZapRmsNormSgKernel, ZapRopePairsParams, ZapScale2Params, ZapZeroParams,
  };
  let tdw = TigerDwConvFlags::new(2, 5, 1, 1, 0, 1).expect("valid tiger dw flags");
  assert_eq!(
    (tdw.stride(), tdw.kernel(), tdw.has_bias(), tdw.do_sig(), tdw.do_relu(), tdw.skip_norm()),
    (2, 5, 1, 1, 0, 1)
  );
  assert!(TigerDwConvFlags::new(16, 5, 0, 0, 0, 0).is_none());
  assert!(TigerDwConvFlags::new(1, 16, 0, 0, 0, 0).is_none());
  assert!(TigerDwConvFlags::new(1, 5, 2, 0, 0, 0).is_none());
  let tsc = TigerScatterFlag::new(128, 1).expect("valid tiger scatter flag");
  assert_eq!((tsc.h_off(), tsc.is_last()), (128, 1));
  assert!(TigerScatterFlag::new(1 << 16, 0).is_none());
  assert!(TigerScatterFlag::new(0, 2).is_none());
  let rr = Q35RowsReset::new(1234, 1).expect("valid rows_reset");
  assert_eq!((rr.rows(), rr.reset()), (1234, 1));
  assert!(Q35RowsReset::new(1 << 31, 0).is_none());
  assert!(Q35RowsReset::new(0, 2).is_none());
  let hl = Q35HeadLane::new(32, 7).expect("valid head_lane");
  assert_eq!((hl.num_v_heads(), hl.lane()), (32, 7));
  assert!(Q35HeadLane::new(1 << 16, 0).is_none());
  let ba = Q35BaLayout::new(64, 48).expect("valid ba_layout");
  assert_eq!((ba.stride(), ba.off()), (64, 48));
  assert!(Q35BaLayout::new(0, 1 << 16).is_none());
  let hc = Q35HeadCounts::new(16, 4).expect("valid head_counts");
  assert_eq!((hc.heads(), hc.kv_heads()), (16, 4));
  let hr = Q35HeadRope::new(128, 64).expect("valid head_rope");
  assert_eq!((hr.hd(), hr.rope_dim()), (128, 64));
  let rs = Q3bRopeSpec::new(128, 1, 0).expect("valid rope_spec");
  assert_eq!((rs.rope_dim(), rs.no_norm(), rs.rope_first()), (128, 1, 0));
  assert!(Q3bRopeSpec::new(1 << 30, 0, 0).is_none());
  assert!(Q3bRopeSpec::new(64, 2, 0).is_none());
  assert!(Q3bRopeSpec::new(64, 0, 2).is_none());
  let ht = Q3bHeadsTpw::new(16, 4).expect("valid heads_tpw");
  assert_eq!((ht.heads(), ht.tpw()), (16, 4));
  assert!(Q3bHeadsTpw::new(1 << 16, 1).is_none());
  let flags = Im2col2dFlags::new(2, 1, 1, 3).expect("valid im2col2d flags");
  assert_eq!((flags.pt(), flags.pf(), flags.transposed(), flags.first()), (2, 1, 1, 3));
  let max_flags = Im2col2dFlags::new(0xff, 0x7f, 1, 0xffff).expect("max im2col2d flags");
  assert_eq!(
    (max_flags.pt(), max_flags.pf(), max_flags.transposed(), max_flags.first()),
    (0xff, 0x7f, 1, 0xffff)
  );
  assert!(Im2col2dFlags::new(0x100, 0, 0, 0).is_none());
  assert!(Im2col2dFlags::new(0, 0x80, 0, 0).is_none());
  assert!(Im2col2dFlags::new(0, 0, 2, 0).is_none());
  assert!(Im2col2dFlags::new(0, 0, 0, 0x1_0000).is_none());

  for (name, size, expected) in [
    ("CohereHeadNormParams", std::mem::size_of::<CohereHeadNormParams>(), 32),
    ("CohereQkvNormPackParams", std::mem::size_of::<CohereQkvNormPackParams>(), 32),
    ("CohereSwigluRowsParams", std::mem::size_of::<CohereSwigluRowsParams>(), 8),
    ("G3GegluParams", std::mem::size_of::<G3GegluParams>(), 4),
    ("G3ScaleParams", std::mem::size_of::<G3ScaleParams>(), 12),
    ("G3KvPackParams", std::mem::size_of::<G3KvPackParams>(), 20),
    ("G3AttendParams", std::mem::size_of::<G3AttendParams>(), 32),
    ("G3RmsAddParams", std::mem::size_of::<G3RmsAddParams>(), 12),
    ("G4GeluMulParams", std::mem::size_of::<G4GeluMulParams>(), 12),
    ("G4PleParams", std::mem::size_of::<G4PleParams>(), 12),
    ("G4RmsAddScaleParams", std::mem::size_of::<G4RmsAddScaleParams>(), 12),
    ("G4PackParams", std::mem::size_of::<G4PackParams>(), 12),
    ("G4HeadNormRowsParams", std::mem::size_of::<G4HeadNormRowsParams>(), 20),
    ("G4AttendParams", std::mem::size_of::<G4AttendParams>(), 24),
    ("ZapIm2col2dParams", std::mem::size_of::<ZapIm2col2dParams>(), 32),
    ("ZapDw2dParams", std::mem::size_of::<ZapDw2dParams>(), 12),
    ("ZapRmsNormParams", std::mem::size_of::<ZapRmsNormParams>(), 12),
    ("ZapMixNormParams", std::mem::size_of::<ZapMixNormParams>(), 8),
    ("ZapGateParams", std::mem::size_of::<ZapGateParams>(), 24),
    ("ZapColMeanParams", std::mem::size_of::<ZapColMeanParams>(), 12),
    ("ZapConvParams", std::mem::size_of::<ZapConvParams>(), 16),
    ("ZapScale2Params", std::mem::size_of::<ZapScale2Params>(), 12),
    ("ZapZeroParams", std::mem::size_of::<ZapZeroParams>(), 8),
    ("ZapRopePairsParams", std::mem::size_of::<ZapRopePairsParams>(), 12),
    ("DecodeAttendParams", std::mem::size_of::<DecodeAttendParams>(), 32),
    ("DecodePackParams", std::mem::size_of::<DecodePackParams>(), 28),
    ("Q35ConvParams", std::mem::size_of::<Q35ConvParams>(), 28),
    ("Q35GdnPrepParams", std::mem::size_of::<Q35GdnPrepParams>(), 28),
    ("Q35GdnRecurParams", std::mem::size_of::<Q35GdnRecurParams>(), 32),
    ("Q35NormGatedParams", std::mem::size_of::<Q35NormGatedParams>(), 20),
    ("Q35AttnPrepParams", std::mem::size_of::<Q35AttnPrepParams>(), 32),
    ("Q35AttendParams", std::mem::size_of::<Q35AttendParams>(), 32),
    ("Q35CopyU32Params", std::mem::size_of::<Q35CopyU32Params>(), 12),
    ("Q35ConvBParams", std::mem::size_of::<Q35ConvBParams>(), 20),
    ("Q35GdnRecurBParams", std::mem::size_of::<Q35GdnRecurBParams>(), 32),
    ("Q35AttnPrepBParams", std::mem::size_of::<Q35AttnPrepBParams>(), 28),
    ("Q35AttendBParams", std::mem::size_of::<Q35AttendBParams>(), 32),
    ("Q35ArgmaxBPartParams", std::mem::size_of::<Q35ArgmaxBPartParams>(), 16),
    ("Q35ArgmaxBMergeParams", std::mem::size_of::<Q35ArgmaxBMergeParams>(), 12),
    ("Q35IncPosParams", std::mem::size_of::<Q35IncPosParams>(), 8),
    ("Q3bQkvParams", std::mem::size_of::<Q3bQkvParams>(), 32),
    ("Q3bAttendParams", std::mem::size_of::<Q3bAttendParams>(), 32),
    ("Q3bPackQ8Params", std::mem::size_of::<Q3bPackQ8Params>(), 32),
    ("TigerGlobLnParams", std::mem::size_of::<TigerGlobLnParams>(), 24),
    ("TigerAvgPool5HParams", std::mem::size_of::<TigerAvgPool5HParams>(), 32),
    ("TigerAvgPoolAddHParams", std::mem::size_of::<TigerAvgPoolAddHParams>(), 20),
    ("TigerConcatTransposeParams", std::mem::size_of::<TigerConcatTransposeParams>(), 28),
    ("TigerAddPackResParams", std::mem::size_of::<TigerAddPackResParams>(), 16),
    ("TigerQkvPostParams", std::mem::size_of::<TigerQkvPostParams>(), 32),
    ("TigerSoftmaxRowsParams", std::mem::size_of::<TigerSoftmaxRowsParams>(), 16),
    ("TigerScatterCtxParams", std::mem::size_of::<TigerScatterCtxParams>(), 28),
    ("TigerDwConvParams", std::mem::size_of::<TigerDwConvParams>(), 20),
    ("TigerDwPairParams", std::mem::size_of::<TigerDwPairParams>(), 20),
    ("TigerDwImsParams", std::mem::size_of::<TigerDwImsParams>(), 24),
    ("TigerOutProjPostParams", std::mem::size_of::<TigerOutProjPostParams>(), 20),
    ("TigerLnAddResTransposeParams", std::mem::size_of::<TigerLnAddResTransposeParams>(), 16),
    ("TigerLnResParams", std::mem::size_of::<TigerLnResParams>(), 12),
  ] {
    assert_eq!(size, expected, "{name} byte size drifted");
    assert!(size <= crate::gpu::kernel::MAX_IMMEDIATES, "{name} exceeds 32 B");
    assert_eq!(size % 4, 0, "{name} not 4-byte aligned");
  }

  for def in crate::gpu::kernels::ALL {
    let is_model = ["cohere_", "g3_", "g4_", "zap_", "decode_", "q35_", "q3b_", "tiger_"]
      .iter()
      .any(|prefix| def.name.starts_with(prefix));
    if is_model {
      let src = def.wgsl();
      for helper in [
        "var<workgroup> red:",
        "var<workgroup> red2:",
        "var<workgroup> red_n:",
        "var<workgroup> red_m:",
        "var<workgroup> red_v:",
        "var<workgroup> red_m2:",
        "var<workgroup> red_v2:",
        "fn sum64(",
        "fn max64(",
        "fn max32(",
        "fn group_sum(",
        "fn reduce(",
        "fn reduce128(",
        "fn reduce256_pair(",
        "fn rope_rot(",
        "fn norm_rotate_pair(",
        "fn g4_attend_row(",
        "fn kv_dot_k(",
        "fn kv_dot_k_pair(",
        "fn kv_v_acc(",
        "fn kv_v_acc_pair(",
        "fn lane_phys(",
        "fn gdn_step_128(",
        "fn attn_prep_impl(",
        "fn attend_gated_impl(",
        "fn combine_gated_row(",
        "fn qnp_norm_rope(",
        "fn q8_quantize_pair(",
        "fn silu(",
        "fn sigmoid(",
        "fn gelu_tanh(",
        "fn to_half(",
        "fn pack_half2(",
        "fn chan_merge(",
        "fn moments_eq(",
        "fn moments(",
        "fn moments_pair_eq(",
        "fn avg_pool_bounds(",
        "fn zero_qkv_pad(",
        "fn ln_stats64(",
        "fn dw_h_stats(",
        "fn dw_h_apply(",
        "fn ims_store(",
      ] {
        assert!(src.matches(helper).count() <= 1, "{}: duplicated `{helper}`", def.name);
      }
    }
  }
  assert!(
    CohereHeadNormKernel::DEF.wgsl().contains("fn norm_rotate_pair(")
      && CohereQkvNormPackKernel::DEF.wgsl().contains("fn norm_rotate_pair("),
    "cohere kernels must share norm_rotate_pair"
  );
  for def in [
    CohereHeadNormSgKernel::DEF,
    CohereQkvNormPackSgKernel::DEF,
    G4RmsAddScaleSgKernel::DEF,
    G4HeadNormRowsSgKernel::DEF,
    G4AttendRowsSgKernel::DEF,
    G4AttendRowsPosSgKernel::DEF,
    ZapRmsNormSgKernel::DEF,
    ZapRmsNormRowSgKernel::DEF,
    ZapMixNormSgKernel::DEF,
    DecodeAttendSgKernel::DEF,
    DecodeCombineSgKernel::DEF,
    Q35GdnPrepSgKernel::DEF,
    Q35GdnRecurSgKernel::DEF,
    Q35NormGatedSgKernel::DEF,
    Q35AttnPrepSgKernel::DEF,
    Q35AttendGatedSgKernel::DEF,
    Q35CombineGatedSgKernel::DEF,
    Q35GdnRecurBSgKernel::DEF,
    Q35AttnPrepBSgKernel::DEF,
    Q35AttendGatedBSgKernel::DEF,
    Q35CombineGatedBSgKernel::DEF,
    Q3bQkvNormPackSgKernel::DEF,
    Q3bQkvNormPackQ8SgKernel::DEF,
    Q3bAttendSgKernel::DEF,
    Q3bAttendQ8SgKernel::DEF,
    Q3bCombineSgKernel::DEF,
    Q3bPackQ8AtSgKernel::DEF,
  ] {
    let m = naga::front::wgsl::parse_str(&def.wgsl()).expect("subgroup model kernel parses");
    assert!(
      Validator::new(ValidationFlags::all(), Caps::PORTABLE.to_naga()).validate(&m).is_err(),
      "{} unexpectedly validated as PORTABLE",
      def.name
    );
  }
}

pub(crate) fn kernel_op_tiers_and_slots_on_noop() {
  use wgpu::{Backend, DeviceType, Features};

  use crate::gpu::kernel::{Abi, Candidate, Caps, Def, Facts, Interface, Op, Rejection, Slots};
  use crate::gpu::kernels::{
    FLASH_CAUSAL, FlashCausalBind, FlashCausalParams, Shape, Softmax, SoftmaxBind, SoftmaxKernel,
    SoftmaxParams,
  };
  use crate::gpu::pass::Pass;

  let features = Features::IMMEDIATES | Features::SUBGROUP | Features::SHADER_F16;
  let adapter = noop_adapter(features, noop_limits(32768, 16), DeviceType::IntegratedGpu, [32, 32]);
  let info = wgpu::AdapterInfo {
    name: "noop subgroup".into(),
    backend: Backend::Vulkan,
    device_type: DeviceType::IntegratedGpu,
    subgroup_min_size: 32,
    subgroup_max_size: 32,
    ..wgpu::AdapterInfo::new(DeviceType::IntegratedGpu, Backend::Vulkan)
  };
  let facts = AdapterFacts::from_adapter(&adapter, &info);
  let plan = KernelPlan::NonCoop { f16_gemm: true, subgroup_attention: true };
  let gpu = Gpu::from_plan(&adapter, &info, &facts, plan).expect("noop subgroup device");

  #[derive(Clone, Copy)]
  struct BrokenKernel;
  impl crate::gpu::kernel::Kernel for BrokenKernel {
    type Abi = Softmax;
    type Axis = ();
    const DEF: &'static Def = &Def {
      name: "broken_softmax",
      body: "@compute @workgroup_size(1) fn main() { let x: u32 = true; }",
      uses: &[],
      needs: Caps::PORTABLE,
      wg: 1,
      params: <Softmax as Interface>::PARAMS,
      binds: <Softmax as Interface>::BINDS,
      variants: 1,
      constants: |_, _| {},
    };

    fn grid(p: &SoftmaxParams) -> [u32; 3] {
      [p.t, p.heads, 1]
    }
  }

  static SOFTMAX_TIERS: Op<Softmax> = Op(&[
    Candidate::of::<BrokenKernel>(Some(KernelId::FlashCausal), |_| Ok(()), |_| true),
    Candidate::of::<SoftmaxKernel>(
      None,
      |f| {
        if f.caps.has(Caps::SUBGROUP) && f.min_subgroup >= 32 {
          Ok(())
        } else {
          Err("subgroups under 32 lanes")
        }
      },
      |p| p.t >= 32,
    ),
    Candidate::of::<SoftmaxKernel>(None, |_| Ok(()), |_| true),
  ]);

  let sg32 = Facts {
    backend: Backend::Vulkan,
    caps: Caps::SUBGROUP,
    min_subgroup: 32,
    max_subgroup: 32,
    max_lds: 32768,
    probed_wave: None,
  };
  let sg8 = Facts {
    backend: Backend::Vulkan,
    caps: Caps::SUBGROUP,
    min_subgroup: 8,
    max_subgroup: 8,
    max_lds: 32768,
    probed_wave: None,
  };
  let portable = Facts {
    backend: Backend::Vulkan,
    caps: Caps::PORTABLE,
    min_subgroup: 0,
    max_subgroup: 0,
    max_lds: 16384,
    probed_wave: None,
  };

  // Tier-chain compile error preserves `KernelRejection`, then falls back to the portable tier.
  let mut skipped = Vec::new();
  let active = SOFTMAX_TIERS.choose(&gpu.device, &sg32, &mut skipped).expect("fallback kept");
  assert_eq!(skipped.len(), 1);
  assert_eq!(skipped[0].0.name, "broken_softmax");
  let kr = skipped[0].1.kernel_rejection().expect("tracked compile error yields KernelRejection");
  assert_eq!(kr.kernel, KernelId::FlashCausal);
  assert!(matches!(kr.reason, RejectionReason::Compile(ref msg) if !msg.is_empty()));
  let pick64 = active.pick(&SoftmaxParams { t: 64, heads: 2 }).expect("t=64 picked");
  assert!(std::ptr::eq(pick64.0.candidate, &SOFTMAX_TIERS.0[1]));
  assert_eq!(pick64.1, [64, 2, 1]);
  let pick8 = active.pick(&SoftmaxParams { t: 8, heads: 2 }).expect("t=8 picked");
  assert!(std::ptr::eq(pick8.0.candidate, &SOFTMAX_TIERS.0[2]));
  assert_eq!(pick8.1, [8, 2, 1]);

  // `DoesNotFit` and `MissingCaps` stay distinct typed rejections without polluting
  // `KernelRejection`.
  let mut skipped_sg8 = Vec::new();
  assert!(FLASH_CAUSAL.choose(&gpu.device, &sg8, &mut skipped_sg8).is_some());
  assert!(skipped_sg8.is_empty(), "8-lane aligned subgroups fit flash_causal");

  let mut skipped_sg4 = Vec::new();
  let sg4 = Facts {
    backend: Backend::Vulkan,
    caps: Caps::SUBGROUP,
    min_subgroup: 4,
    max_subgroup: 32,
    max_lds: 32768,
    probed_wave: None,
  };
  assert!(FLASH_CAUSAL.choose(&gpu.device, &sg4, &mut skipped_sg4).is_none());
  assert!(matches!(skipped_sg4.as_slice(), [(_, Rejection::DoesNotFit(_))]));
  assert!(skipped_sg4[0].1.kernel_rejection().is_none());

  // Metal reports `subgroup_min_size = 4` even when probes prove 32-lane SIMD groups.
  let mut skipped_sg4_probed = Vec::new();
  let sg4_probed = Facts { probed_wave: Some(32), ..sg4 };
  assert_eq!(sg4.effective_min_subgroup(), 4);
  assert_eq!(sg4_probed.effective_min_subgroup(), 32);
  assert!(FLASH_CAUSAL.choose(&gpu.device, &sg4_probed, &mut skipped_sg4_probed).is_some());
  assert!(skipped_sg4_probed.is_empty());

  let mut skipped_port = Vec::new();
  assert!(FLASH_CAUSAL.choose(&gpu.device, &portable, &mut skipped_port).is_none());
  assert!(matches!(skipped_port.as_slice(), [(_, Rejection::MissingCaps(Caps::SUBGROUP))]));
  assert!(skipped_port[0].1.kernel_rejection().is_none());

  // Lazy `Slots<K>` caches failures without leaking uncaptured errors; `prewarm` returns the
  // newly compiled count on success and caches idempotently.
  let broken_abi = Abi::<Softmax>::new(&gpu.device);
  let broken_slots = Slots::<BrokenKernel>::new();
  let err1 = broken_slots.get(&gpu.device, &broken_abi.layout, ()).expect_err("broken fails");
  let err2 = broken_slots.get(&gpu.device, &broken_abi.layout, ()).expect_err("cached failure");
  assert_eq!(err1, err2);
  assert!(matches!(err1, RejectionReason::Compile(msg) if !msg.is_empty()));
  assert!(broken_slots.prewarm(&gpu.device, &broken_abi.layout, None, [()]).is_err());
  let fresh_softmax = Slots::<SoftmaxKernel>::new();
  assert_eq!(fresh_softmax.prewarm(&gpu.device, &broken_abi.layout, None, [()]), Ok(1));
  assert_eq!(fresh_softmax.prewarm(&gpu.device, &broken_abi.layout, None, [()]), Ok(0));
  let report = gpu.tier_report();
  assert!(report.iter().any(
    |e| e.kernel == "flash_portable" && e.outcome == crate::gpu::kernel::TierOutcome::Eligible
  ));
  assert!(
    report
      .iter()
      .all(|e| e.outcome != crate::gpu::kernel::TierOutcome::Selected || e.kernel == "flash_sg"),
    "unprobed candidates must not report Selected: {report:?}"
  );

  // Finding 1: `use_subgroup(RED8_MIN_SUBGROUP)` vs `use_subgroup(32)` across widths and probes.
  for (min_sg, probed, want_red8, want_32) in [
    (4, None, false, false),
    (8, None, true, false),
    (16, None, true, false),
    (32, None, true, true),
    (4, Some(32), true, true),
    (32, Some(4), false, false),
  ] {
    let mut g_check = Gpu::from_plan(&adapter, &info, &facts, plan).expect("noop check gpu");
    g_check.subgroups = [min_sg, 32];
    g_check.probed_wave = probed;
    assert_eq!(
      g_check.use_subgroup(crate::gpu::kernels::RED8_MIN_SUBGROUP),
      want_red8,
      "min={min_sg} probed={probed:?}"
    );
    assert_eq!(g_check.use_subgroup(32), want_32, "min={min_sg} probed={probed:?}");
  }

  // Typed `Pass::run_op` and `Pass::run_typed` execute cleanly on noop.
  let (q, kv, o, s) = (gpu.buffer(4096), gpu.buffer(4096), gpu.buffer(4096), gpu.buffer(4096));
  let mut fc_skipped = Vec::new();
  let fc = FLASH_CAUSAL.choose(&gpu.device, &sg32, &mut fc_skipped).expect("flash_causal compiles");
  assert!(fc_skipped.is_empty());
  let mut groups = crate::gpu::Groups::new();
  let mut pass = Pass::new(&gpu, &mut groups, 1);
  let shape = Shape::new(8, 1, 128).expect("valid shape");
  assert!(pass.run_op(
    &fc,
    &FlashCausalBind { q: &q, kv: &kv, o: &o },
    &FlashCausalParams { rows: 32, pos: 0, cols: 128, stride: 1024, shape, scale: 0.1, kv_off: 0 },
  ));
  assert!(!pass.run_op(
    &fc,
    &FlashCausalBind { q: &q, kv: &kv, o: &o },
    &FlashCausalParams { rows: 8, pos: 0, cols: 128, stride: 1024, shape, scale: 0.1, kv_off: 0 },
  ));
  pass
    .run_typed(
      SoftmaxKernel,
      &gpu.kernels.softmax_abi,
      &gpu.kernels.softmax,
      (),
      &SoftmaxBind { s: &s },
      &SoftmaxParams { t: 16, heads: 2 },
    )
    .expect("softmax dispatch ok");

  // Exercise all migrated ops and spatial kernels through their lazy `Slots` and shared `Abi`s.
  let ops = &gpu.kernels.ops;
  let (dw_b, n_b, y) = (gpu.buffer(4096), gpu.buffer(4096), gpu.buffer(4096));
  let dw = crate::gpu::Channels { w: dw_b.clone(), b: dw_b.clone() };
  let norm = crate::gpu::Channels { w: n_b.clone(), b: n_b.clone() };
  assert!(
    gpu.fast.layer_norm_sg || !gpu.rejected().iter().any(|r| r.kernel == KernelId::LayerNormSg)
  );
  assert!(
    gpu.fast.conv_glu_ln_sg || !gpu.rejected().iter().any(|r| r.kernel == KernelId::ConvGluLnSg)
  );
  pass.layer_norm(&q, &norm, &y, 4, 64, None);
  pass.layer_norm_row(&q, &norm, &y, 64);
  pass.im2col(&q, &y, 8, 16, [3, 2, 1]);
  pass.conv_glu(
    &q,
    &dw,
    &norm,
    &y,
    crate::gpu::pass::ConvGluArgs {
      kernel: 3,
      norm: crate::gpu::ConvNorm::LayerNorm,
      t: 4,
      ch: 32,
    },
  );
  pass.rope(&q, &y, 2, 0, [2, 16, 8], true);
  pass.group_norm(&y, &norm, 2, 16, 1e-5);
  pass.swiglu(&y, 16);
  pass.relu(&y, 32);
  pass.argmax(&q, (&o, 0), 64);
  pass.argmax(&q, (&o, 0), 5000);
  pass.copy_cols(
    &q,
    &y,
    crate::gpu::pass::CopyColsArgs {
      src_stride: 32,
      dst_stride: 32,
      dst_off: 0,
      cols: 16,
      rows: 2,
    },
  );
  pass.depthwise(
    &q,
    None,
    &dw,
    &y,
    crate::gpu::pass::DepthwiseArgs { image: [8, 8, 16], t0: 0, rows: 4 },
  );
  pass.depthwise(
    &q,
    Some((&dw, true)),
    &dw,
    &y,
    crate::gpu::pass::DepthwiseArgs { image: [8, 8, 16], t0: 0, rows: 4 },
  );
  pass.flatten(&q, (&y, 0), 4, 4, 8);
  pass.mark(&y);
  assert!(ops.layer_norm_sg.get(&gpu.device, &ops.layer_norm_abi.layout, ()).is_ok());
  assert!(ops.conv_glu_sg.get(&gpu.device, &ops.conv_glu_abi.layout, ()).is_ok());

  // Attention Op<I> tier-chain `fits` / `takes` selection on wgpu/noop.
  use crate::gpu::kernels::{
    ATTENTION_FAST, FLASH_COOP8, FLASH_F16, FLASH_PORTABLE, FLASH_SG, RELATIVE_F16,
    RELATIVE_PORTABLE, probe_flash_params,
  };
  let mut sk = Vec::new();
  let port_32k = Facts {
    backend: Backend::Vulkan,
    caps: Caps::PORTABLE,
    min_subgroup: 0,
    max_subgroup: 0,
    max_lds: 32768,
    probed_wave: None,
  };
  let f16_16k = Facts {
    backend: Backend::Vulkan,
    caps: Caps::F16,
    min_subgroup: 0,
    max_subgroup: 0,
    max_lds: 16384,
    probed_wave: None,
  };
  let f16_1k = Facts {
    backend: Backend::Vulkan,
    caps: Caps::F16,
    min_subgroup: 0,
    max_subgroup: 0,
    max_lds: 1024,
    probed_wave: None,
  };

  // Portable flash: fits on 32 KiB, rejected on 16 KiB; accepts hd <= 64 divisible by 4.
  let fp = FLASH_PORTABLE.choose(&gpu.device, &port_32k, &mut sk).expect("flash_portable kept");
  assert!(sk.is_empty());
  assert!(fp.pick(&probe_flash_params(64)).is_some());
  assert!(fp.pick(&probe_flash_params(68)).is_none());
  assert!(fp.pick(&probe_flash_params(0)).is_none());
  assert!(fp.pick(&probe_flash_params(6)).is_none());
  sk.clear();
  assert!(FLASH_PORTABLE.choose(&gpu.device, &f16_16k, &mut sk).is_none());
  assert!(matches!(sk.as_slice(), [(_, Rejection::DoesNotFit(_))]));

  // Portable relative: picks `relative_portable` on 32 KiB (q_tile 32), `relative_16k` on 16 KiB
  // f16 (q_tile 16), and rejects both on 1 KiB.
  sk.clear();
  let rp = RELATIVE_PORTABLE.choose(&gpu.device, &port_32k, &mut sk).expect("relative_portable");
  let (_, grid_32) = rp.pick(&probe_flash_params(128)).expect("hd=128 accepted");
  assert_eq!(grid_32, [1, 1, 1]);
  let mut p65 = probe_flash_params(64);
  p65.t = 65;
  assert_eq!(rp.pick(&p65).unwrap().1[0], 3, "relative_portable tiles by 32 queries");
  assert!(rp.pick(&probe_flash_params(132)).is_none());

  sk.clear();
  let r16 = RELATIVE_PORTABLE.choose(&gpu.device, &f16_16k, &mut sk).expect("relative_16k");
  assert_eq!(r16.pick(&p65).unwrap().1[0], 5, "relative_16k tiles by 16 queries");
  assert!(matches!(sk.as_slice(), [(_, Rejection::DoesNotFit(_))]));

  sk.clear();
  assert!(RELATIVE_PORTABLE.choose(&gpu.device, &f16_1k, &mut sk).is_none());
  assert_eq!(sk.len(), 2);

  // Subgroup flash/relative reject < 8-lane unprobed subgroups and < LDS floor, but accept
  // `probed_wave = Some(32)`.
  let sg4_attn = Facts {
    backend: Backend::Vulkan,
    caps: Caps::SUBGROUP,
    min_subgroup: 4,
    max_subgroup: 32,
    max_lds: 32768,
    probed_wave: None,
  };
  let sg4_attn_probed = Facts { probed_wave: Some(32), ..sg4_attn };
  sk.clear();
  assert!(FLASH_SG.choose(&gpu.device, &sg4_attn, &mut sk).is_none());
  assert!(matches!(sk.as_slice(), [(_, Rejection::DoesNotFit(_))]));
  sk.clear();
  assert!(FLASH_SG.choose(&gpu.device, &sg4_attn_probed, &mut sk).is_some());
  sk.clear();
  assert!(RELATIVE_F16.choose(&gpu.device, &sg4_attn, &mut sk).is_none());
  assert!(matches!(sk.as_slice(), [(_, Rejection::DoesNotFit(_))]));
  sk.clear();
  assert!(RELATIVE_F16.choose(&gpu.device, &sg4_attn_probed, &mut sk).is_some());
  sk.clear();
  let fsg = FLASH_SG.choose(&gpu.device, &sg32, &mut sk).expect("flash_sg compiles");
  assert!(fsg.pick(&probe_flash_params(64)).is_some());
  assert!(fsg.pick(&probe_flash_params(68)).is_none());
  sk.clear();
  let rf16 = RELATIVE_F16.choose(&gpu.device, &sg32, &mut sk).expect("relative_f16 compiles");
  assert!(rf16.pick(&probe_flash_params(128)).is_some());
  assert!(rf16.pick(&probe_flash_params(132)).is_none());

  // Coop tier chains reject missing COOP/F16 cleanly.
  sk.clear();
  assert!(FLASH_COOP8.choose(&gpu.device, &sg32, &mut sk).is_none());
  assert!(matches!(sk.as_slice(), [(_, Rejection::MissingCaps(_))]));
  sk.clear();
  assert!(FLASH_F16.choose(&gpu.device, &sg32, &mut sk).is_none());
  assert!(sk.iter().all(|(_, r)| matches!(r, Rejection::MissingCaps(_))));
  sk.clear();
  assert!(ATTENTION_FAST.choose(&gpu.device, &sg32, &mut sk).is_none());
  assert!(matches!(sk.as_slice(), [(_, Rejection::MissingCaps(_))]));

  // Coop tier chains compile and filter head_dim on a coop-capable noop adapter.
  let coop_adapter = noop_adapter(
    Features::IMMEDIATES | COOP,
    noop_limits(32768, 16),
    DeviceType::IntegratedGpu,
    [32, 32],
  );
  let (coop_device, _coop_queue) =
    pollster::block_on(coop_adapter.request_device(&wgpu::DeviceDescriptor {
      required_features: Features::IMMEDIATES | COOP,
      required_limits: noop_limits(32768, 16),
      // SAFETY: noop test device only validates shader modules without running a real GPU.
      experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
      ..Default::default()
    }))
    .expect("noop coop device");
  let coop_facts = Facts {
    backend: Backend::Metal,
    caps: Caps::SUBGROUP.or(Caps::COOP).or(Caps::F16),
    min_subgroup: 32,
    max_subgroup: 32,
    max_lds: 32768,
    probed_wave: None,
  };
  let coop_vulkan = Facts { backend: Backend::Vulkan, ..coop_facts };
  sk.clear();
  let fc8 = FLASH_COOP8.choose(&coop_device, &coop_facts, &mut sk).expect("flash_coop8 compiles");
  assert!(fc8.pick(&probe_flash_params(32)).is_some());
  assert!(fc8.pick(&probe_flash_params(40)).is_some());
  assert!(fc8.pick(&probe_flash_params(96)).is_some());
  assert!(fc8.pick(&probe_flash_params(28)).is_none());
  assert!(fc8.pick(&probe_flash_params(68)).is_none());
  sk.clear();
  let ff16 = FLASH_F16.choose(&coop_device, &coop_facts, &mut sk).expect("flash_f16 compiles");
  assert!(ff16.pick(&probe_flash_params(64)).is_some());
  assert!(ff16.pick(&probe_flash_params(68)).is_none());
  sk.clear();
  assert!(ATTENTION_FAST.choose(&coop_device, &coop_vulkan, &mut sk).is_none());
  assert!(
    matches!(sk.as_slice(), [(_, Rejection::DoesNotFit("attention_fast is Metal-only"))]),
    "attention_fast must reject non-Metal backends: {sk:?}"
  );
  sk.clear();
  let af = ATTENTION_FAST.choose(&coop_device, &coop_facts, &mut sk).expect("attention_fast");
  assert!(af.pick(&probe_flash_params(128)).is_some());
  assert!(af.pick(&probe_flash_params(4)).is_none());
  assert!(af.pick(&probe_flash_params(136)).is_none());

  // Exercise portable `Pass::attention` (flash, relative, and scores+softmax+values fallback).
  let s_big = gpu.buffer(16384);
  pass.attention(
    &q,
    crate::gpu::pass::AttentionInput::Split(&y),
    &s_big,
    &o,
    crate::gpu::pass::AttentionArgs { t: 8, heads: 2, head_dim: 32 },
  );
  pass.attention(
    &q,
    crate::gpu::pass::AttentionInput::Relative(&y),
    &s_big,
    &o,
    crate::gpu::pass::AttentionArgs { t: 8, heads: 2, head_dim: 32 },
  );
  pass.attention(
    &q,
    crate::gpu::pass::AttentionInput::Split(&y),
    &s_big,
    &o,
    crate::gpu::pass::AttentionArgs { t: 8, heads: 1, head_dim: 96 },
  );

  // Lazy GemvKernels `Slots` caching on noop: starts empty, compiles once per (op, weight, cap).
  let dec = gpu.decoder();
  assert_eq!(gpu.decoder_pipeline_count(), 0, "GemvKernels must start empty");
  let p1 = dec.gemvs.plain(&gpu.device, GemmWeight::Q8_0) as *const crate::gpu::Pipeline;
  assert_eq!(gpu.decoder_pipeline_count(), 1);
  let p2 = dec.gemvs.plain(&gpu.device, GemmWeight::Q8_0) as *const crate::gpu::Pipeline;
  assert_eq!(p1, p2);
  assert_eq!(gpu.decoder_pipeline_count(), 1);
  let _ = dec.gemvs.b8(&gpu.device, GemmWeight::Q8_0, crate::gpu::kernels::BatchCap::M2);
  assert_eq!(gpu.decoder_pipeline_count(), 2);
  let _ = dec.gemvs.b8(&gpu.device, GemmWeight::Q8_0, crate::gpu::kernels::BatchCap::M2);
  assert_eq!(gpu.decoder_pipeline_count(), 2);
  let _ = dec.gemvs.b8(&gpu.device, GemmWeight::Q8_0, crate::gpu::kernels::BatchCap::M4);
  assert_eq!(gpu.decoder_pipeline_count(), 3);
  let _ = dec.gemvs.embed(&gpu.device, GemmWeight::Q8_0);
  assert_eq!(gpu.decoder_pipeline_count(), 4);

  // Lazy model families stay uninitialized until first dispatch and execute cleanly on noop.
  assert!(gpu.kernels.cohere.get().is_none());
  assert!(gpu.kernels.gemma3.get().is_none());
  assert!(gpu.kernels.gemma4.get().is_none());
  assert!(gpu.kernels.zap.get().is_none());
  assert!(gpu.kernels.qwen35.get().is_none());
  assert!(gpu.kernels.qwen3_batch.get().is_none());
  assert!(gpu.kernels.tiger.get().is_none());

  let (w_b, t_b, aux_b, kv_b, part_b, pos_b) = (
    gpu.buffer(4096),
    gpu.buffer(4096),
    gpu.buffer(4096),
    gpu.buffer(8192),
    gpu.buffer(8192),
    gpu.buffer(64),
  );
  let ch = crate::gpu::Channels { w: w_b.clone(), b: w_b.clone() };

  // Decode (`decode.rs`) single-row and multi-row pack, single-part and split-part attend/combine.
  pass.pack(&q, &kv_b, crate::gpu::pass::PackArgs { src: [0, 64], rows: 1, d: 32, cache: [32, 0] });
  pass.pack(&q, &kv_b, crate::gpu::pass::PackArgs { src: [0, 64], rows: 4, d: 32, cache: [32, 0] });
  pass.attend(
    &q,
    &kv_b,
    &part_b,
    &o,
    crate::gpu::pass::AttendArgs { cache: [16, 32], heads: [2, 16, 1] },
  );
  pass.attend_rows(
    &q,
    &kv_b,
    (&part_b, 8192),
    &o,
    [2, 32],
    crate::gpu::pass::AttendArgs { cache: [300, 320], heads: [2, 16, 1] },
  );

  // Cohere (`cohere.rs`).
  pass.qk_norm(&y, &w_b, 2, [64, 2, 2, 16], 1e-5, Some((&t_b, 0)));
  pass.rope_heads(&y, 2, [64, 0, 2, 16], (&t_b, 0));
  pass.qkv_norm_pack_order(
    &y,
    &w_b,
    &t_b,
    &kv_b,
    crate::gpu::pass::QkvNormPackArgs { dims: [2, 1, 16], eps: 1e-5, pos_cols: [32, 0] },
    true,
  );
  pass.qkv_rope_pack_order(&y, &t_b, &kv_b, [2, 1, 16], [32, 0]);
  pass.swiglu_rows_layout(&q, &y, 2, 32, false);
  pass.swiglu_rows_layout(&q, &y, 2, 32, true);
  assert!(gpu.kernels.cohere.get().is_some());

  // Gemma 3 (`gemma3.rs`).
  pass.g3_geglu(&q, &t_b, &y, 2, 32);
  pass.g3_scale(&y, 0, 32, 0.5);
  pass.g3_rms_add(
    &y,
    &t_b,
    &ch,
    crate::gpu::pass::G3RmsAddArgs { rows: 2, cols: 32, offset: 0, eps: 1e-6 },
  );
  pass.g3_kv_pack(
    &q,
    &t_b,
    &kv_b,
    crate::gpu::pass::G3KvPackArgs { rows: 2, pos: 0, kv_heads: 1, hd: 16, cols: 32 },
  );
  pass.g3_attend(
    &q,
    &kv_b,
    (&part_b, 8192),
    &o,
    crate::gpu::pass::G3AttendArgs {
      keys: [300, 320],
      query: [2, 32],
      heads: [2, 16, 2],
      window: 64,
    },
  );
  assert!(gpu.kernels.gemma3.get().is_some());

  // Gemma 4 (`gemma4.rs`).
  pass.g4_gelu_mul(&q, &t_b, &y, (2, 32), (32, 0));
  pass.g4_ple(&q, &t_b, &y, 64, (2.0, 0.5));
  pass.g4_rms_add_scale(
    &q,
    &ch,
    &t_b,
    &y,
    crate::gpu::pass::G4RmsAddArgs { rows: 2, cols: 32, eps: 1e-6, scale: 1.0 },
  );
  pass.g4_pack(&q, &kv_b, 32, 2, 0);
  pass.g4_pack_rows(&q, &kv_b, &pos_b, 32, 2, 16);
  pass.g4_head_norm_rows(
    &y,
    &w_b,
    &t_b,
    &pos_b,
    crate::gpu::pass::G4HeadNormArgs { rows: 2, dims: [64, 0, 2, 16], eps: 1e-6 },
  );
  pass.g4_attend(
    &q,
    &kv_b,
    &part_b,
    &o,
    0,
    crate::gpu::pass::G4AttendArgs { dims: [2, 1, 16], cols: 16, window: 0, rows: 2 },
  );
  pass.g4_attend_pos(
    &q,
    &kv_b,
    &part_b,
    &o,
    &pos_b,
    crate::gpu::pass::G4AttendArgs { dims: [2, 1, 16], cols: 16, window: 8, rows: 2 },
  );
  assert!(gpu.kernels.gemma4.get().is_some());

  // Zapformer (`zap.rs`).
  pass.im2col2d(
    &q,
    &y,
    crate::gpu::pass::Im2col2dArgs {
      shape: [4, 4, 2, 4],
      stride: 1,
      pads: [1, 1, 1],
      images: [0, 1],
      transposed: true,
    },
  );
  pass.dw2d(&q, &ch, &y, [2, 4, 8]);
  pass.rms_norm(&q, &ch, &y, None, crate::gpu::pass::RmsNormArgs { rows: 2, cols: 32, eps: 1e-6 });
  pass.rms_norm(
    &q,
    &ch,
    &y,
    Some(&aux_b),
    crate::gpu::pass::RmsNormArgs { rows: 2, cols: 32, eps: 1e-6 },
  );
  pass.mix_norm(
    &y,
    &q,
    &ch,
    &aux_b,
    crate::gpu::pass::MixNormArgs { alpha: 0.5, rows: 2, cols: 32 },
  );
  pass.gate((&q, 0), (&t_b, 0), &y, [32, 32, 32], 2, 32);
  pass.col_mean(&q, &ch, &y, 4, 32, 32);
  pass.zap_conv(
    &q,
    &ch,
    &t_b,
    &y,
    crate::gpu::pass::ZapConvArgs { t: 4, ch: 16, kernel: 3, act: 1 },
  );
  pass.scale2(&y, &aux_b, 64, 0.5, 2.0);
  pass.zero(&y, 0, 64);
  pass.rope_pairs(&t_b, &y, 2, 64, 2, 16);
  assert!(gpu.kernels.zap.get().is_some());

  // Qwen3.5 (`qwen35.rs`).
  let (st_b, ba_b, sc_b) = (gpu.buffer(8192), gpu.buffer(1024), gpu.buffer(4096));
  pass.q35_conv_silu(
    &q,
    &w_b,
    &st_b,
    &y,
    crate::gpu::pass::Q35ConvArgs { rows: 2, conv_dim: 32, conv_k: 4, in_stride: 32 },
  );
  pass.q35_gdn_prep_at(&y, &ba_b, &w_b, 2, [32, 2, 8, 2, 8, 0], 1e-6);
  pass.q35_gdn_recur_at(
    &y,
    &ba_b,
    &st_b,
    &o,
    crate::gpu::pass::Q35GdnArgs { rows: 2, dims: [32, 2, 8, 2, 8, 0] },
    crate::gpu::pass::Q35GdnAt { start_row: 0, lane: 0, reset: true },
  );
  pass.q35_norm_gated(&o, &y, &w_b, 2, [2, 8, 32, 16], 1e-6);
  pass.q35_attn_prep(
    &y,
    &w_b,
    &t_b,
    &kv_b,
    0,
    crate::gpu::pass::Q35AttnPrepArgs { rows: 2, dims: [2, 1, 16, 8, 32, 96], eps: 1e-6 },
  );
  pass.q35_attend_gated(
    &y,
    &kv_b,
    (&part_b, 8192),
    &o,
    crate::gpu::pass::Q35AttendArgs { cache: [300, 320, 96], heads: [2, 16, 2], rows: 2 },
  );
  pass.q35_copy_u32(&kv_b, 0, &part_b, 0, 64);
  pass.q35_conv_silu_b(
    &q,
    &w_b,
    &st_b,
    &y,
    crate::gpu::pass::Q35ConvArgs { rows: 2, conv_dim: 32, conv_k: 4, in_stride: 32 },
    crate::gpu::pass::Q35LaneMask { active_mask: 0b11, lane_map: 0b11 },
  );
  pass.q35_gdn_recur_b(
    &y,
    &ba_b,
    &st_b,
    &o,
    crate::gpu::pass::Q35GdnArgs { rows: 2, dims: [32, 2, 8, 2, 8, 0] },
    crate::gpu::pass::Q35LaneMask { active_mask: 0b11, lane_map: 0b11 },
  );
  let q35_lanes =
    crate::gpu::pass::Q35BatchLanes { pos_buf: &pos_b, active_mask: 0b11, lane_map: 0b11 };
  pass.q35_attn_prep_b(
    &y,
    &w_b,
    &t_b,
    &kv_b,
    q35_lanes,
    crate::gpu::pass::Q35AttnPrepArgs { rows: 2, dims: [2, 1, 16, 8, 32, 96], eps: 1e-6 },
  );
  pass.q35_attend_gated_b(
    &y,
    &kv_b,
    &part_b,
    &o,
    q35_lanes,
    crate::gpu::pass::Q35AttendArgs { cache: [300, 320, 96], heads: [2, 16, 2], rows: 2 },
  );
  pass.q35_argmax_b(
    &y,
    &st_b,
    &pos_b,
    crate::gpu::pass::Q35ArgmaxArgs { batch: 2, n: 64, stride: 64, out_off: 0, active_mask: 0b11 },
  );
  pass.q35_inc_pos(&pos_b, 2, 0b11);
  assert!(gpu.kernels.qwen35.get().is_some());

  // Qwen3Batch (`qwen3_batch.rs`): F16 and Q8_0 KV paths, including split-part combine.
  let q3b_qkv = crate::gpu::pass::Q3bQkvArgs {
    batch: 2,
    dims: [2, 1, 32, 32],
    eps: 1e-6,
    cache: [32, 128],
    rope_first: false,
    no_norm: false,
    lane_map: 0b11,
  };
  pass.q3b_qkv_norm_pack(&y, &w_b, &t_b, crate::gpu::pass::KvCacheRef::F16(&kv_b), &pos_b, q3b_qkv);
  pass.q3b_qkv_norm_pack(
    &y,
    &w_b,
    &t_b,
    crate::gpu::pass::KvCacheRef::Q8 { data: &kv_b, scales: &sc_b },
    &pos_b,
    q3b_qkv,
  );
  let q3b_att = crate::gpu::pass::Q3bAttendArgs {
    batch: 2,
    max_n: 300,
    dims: [320, 2, 1, 32, 128],
    lane_map: 0b11,
  };
  pass.q3b_attend(&y, crate::gpu::pass::KvCacheRef::F16(&kv_b), &part_b, &o, &pos_b, q3b_att);
  pass.q3b_attend(
    &y,
    crate::gpu::pass::KvCacheRef::Q8 { data: &kv_b, scales: &sc_b },
    &part_b,
    &o,
    &pos_b,
    q3b_att,
  );
  pass.q3b_pack_q8(
    &y,
    &kv_b,
    &sc_b,
    crate::gpu::pass::Q3bPackQ8Args {
      src: [0, 64],
      lane: 0,
      rows: 2,
      cache: [32, 0],
      dims: [1, 32],
    },
  );
  assert!(gpu.kernels.qwen3_batch.get().is_some());

  // Tiger (`tiger.rs`): lazy init and all 20 portable FXC-safe kernels + `tiger_linear_view`.
  let tg_w = gpu.buffer(4096);
  let tg_b = gpu.buffer(4096);
  let _ = crate::gpu::pass::tiger_linear_view(&tg_w, &tg_b, 64, 64);
  let tg_glob =
    crate::gpu::pass::TigerGlobLnArgs { other: 2, len: 8, c: 16, eps: 1e-8, prelu: Some(0.1) };
  pass.tiger_glob_ln(&y, &tg_w, &tg_b, tg_glob);
  pass.tiger_glob_ln_to_h(&y, &tg_w, &tg_b, &aux_b, tg_glob);
  let tg_dw = crate::gpu::pass::TigerDwConvArgs {
    other: 2,
    in_len: 8,
    c: 16,
    kernel: 5,
    stride: 1,
    sigmoid: false,
    relu: true,
  };
  pass.tiger_dw_conv_norm(&q, &tg_w, Some(&tg_b), None, &y, tg_dw);
  pass.tiger_dw_conv_norm_h(&q, &tg_w, Some(&tg_b), (&tg_w, &tg_b), &y, tg_dw);
  let tg_conv = crate::gpu::pass::TigerConvDims { other: 2, in_len: 8, c: 16, kernel: 5 };
  pass.tiger_dw_conv_norm_pair(&q, &tg_w, &aux_b, tg_conv);
  pass.tiger_dw_conv_norm_pair_h(&q, &tg_w, &aux_b, tg_conv);
  let tg_ims =
    crate::gpu::pass::TigerImsArgs { other: 2, local_len: 8, global_len: 4, c: 16, kernel: 5 };
  pass.tiger_dw_conv_norm_ims_h(&q, &tg_w, (&tg_w, &tg_b), &aux_b, &y, tg_ims, false);
  pass.tiger_dw_conv_norm_ims_h(&q, &tg_w, (&tg_w, &tg_b), &aux_b, &y, tg_ims, true);
  pass.tiger_avg_pool5_h([&q, &q, &q, &q, &q], [8, 4, 2, 1, 1], &y, 2, 16, 4);
  pass.tiger_avg_pool_add_h(
    &q,
    &y,
    crate::gpu::pass::TigerAvgPoolArgs { other: 2, c: 16, src_len: 8, dst_len: 4, overwrite: true },
  );
  let tg_tr = crate::gpu::pass::TigerTransposeDims { d0: 2, d1: 4, d: 16, d_k: 32 };
  pass.tiger_concat_transpose(&q, &y, Some((&tg_w, &tg_b, 0.1)), &o, tg_tr);
  let tg_pk = crate::gpu::pass::TigerPackDims { rows: 4, d: 16, d_n: 32, d_k: 32 };
  pass.tiger_add_pack_res(&q, &y, &o, tg_pk);
  let tg_qkv_tiled = crate::gpu::pass::TigerQkvPostArgs {
    seq_len: 8,
    other_len: 2,
    hc: 8,
    vh: 8,
    qkv_all_n: 32,
    qk_dim_p: 32,
    seq_len_k: 32,
    head_idx: 0,
  };
  pass.tiger_qkv_post(&q, &tg_w, &y, &o, &aux_b, tg_qkv_tiled);
  let tg_qkv_gen = crate::gpu::pass::TigerQkvPostArgs { hc: 24, vh: 24, ..tg_qkv_tiled };
  pass.tiger_qkv_post(&q, &tg_w, &y, &o, &aux_b, tg_qkv_gen);
  pass.tiger_softmax_rows(&y, 8, 32, 32, 0.25);
  pass.tiger_scatter_ctx(
    &q,
    &y,
    crate::gpu::pass::TigerScatterCtxArgs {
      seq_len: 8,
      other_len: 2,
      vh: 8,
      v_dim_n: 32,
      d: 16,
      d_k: 32,
      head_idx: 0,
      is_last: true,
    },
  );
  pass.tiger_out_proj_post(&q, &tg_w, &tg_b, &y, tg_pk, 0.1);
  pass.tiger_ln_add_res_transpose(&q, &y, &tg_w, &tg_b, &o, tg_tr);
  let tg_ln = crate::gpu::pass::TigerLnResDims { rows: 4, d: 16, d_k: 32 };
  pass.tiger_ln_add_res_inplace(&q, &tg_w, &tg_b, &y, tg_ln);
  pass.tiger_ln_add_res_pack(&q, &y, &tg_w, &tg_b, &o, tg_ln);
  assert!(gpu.kernels.tiger.get().is_some());

  drop(pass.into_encoder());
  assert_no_failure("kernel_op_tiers_and_slots_on_noop", &gpu);

  // Real fast & F16/compact dispatches through `Pass` + `wgpu-core` validation on `Backend::Noop`
  // using the test-only probe-accept path.
  let mk_linear = |g: &Gpu, ty: GemmWeight| {
    let n = 128;
    let k = 64;
    let (weight, fits_f16) = match ty {
      GemmWeight::F32 => (crate::gpu::LinearWeight::F32(g.buffer(n * k)), true),
      GemmWeight::F16 => (crate::gpu::LinearWeight::F16(g.buffer(n * k / 2)), true),
      GemmWeight::Q8_0 => (
        crate::gpu::LinearWeight::Q8_0 { data: g.buffer(n * k / 4), scales: g.buffer(n * k / 64) },
        true,
      ),
      _ => unreachable!("test uses F32/F16/Q8_0"),
    };
    crate::gpu::Linear { n, cols: n, k, src_k: 0, dual: 0, fits_f16, weight, bias: g.buffer(n) }
  };
  let dispatch_fast_suite = |label: &str, g: &Gpu, do_gemm: bool, do_ln_cg: bool| {
    let (x, y, s, o) = (g.buffer(16384), g.buffer(16384), g.buffer(16384), g.buffer(16384));
    let ch = crate::gpu::Channels { w: g.buffer(4096), b: g.buffer(4096) };
    let mut gs = crate::gpu::Groups::new();
    let mut p = Pass::new(g, &mut gs, 1);
    if do_gemm {
      for ty in [GemmWeight::F32, GemmWeight::F16, GemmWeight::Q8_0] {
        let lin = mk_linear(g, ty);
        p.gemm(&x, &lin, &o, 64, crate::gpu::Epilogue::Bias);
      }
    }
    if do_ln_cg {
      p.layer_norm(&x, &ch, &y, 8, 64, None);
      p.conv_glu(
        &x,
        &ch,
        &ch,
        &y,
        crate::gpu::pass::ConvGluArgs {
          kernel: 3,
          norm: crate::gpu::ConvNorm::LayerNorm,
          t: 8,
          ch: 32,
        },
      );
    }
    p.attention(
      &x,
      crate::gpu::pass::AttentionInput::Split(&y),
      &s,
      &o,
      crate::gpu::pass::AttentionArgs { t: 64, heads: 2, head_dim: 64 },
    );
    p.attention(
      &x,
      crate::gpu::pass::AttentionInput::Relative(&y),
      &s,
      &o,
      crate::gpu::pass::AttentionArgs { t: 64, heads: 2, head_dim: 64 },
    );
    drop(p.into_encoder());
    assert_no_failure(label, g);
  };

  // 1. NonCoop F16Gemm + FlashSg + RelativeF16 + LayerNormSg + ConvGluLnSg.
  {
    let features = Features::IMMEDIATES | Features::SHADER_F16 | Features::SUBGROUP;
    let adapter = noop_adapter(features, noop_limits(65536, 16), DeviceType::DiscreteGpu, [32, 64]);
    let info = wgpu::AdapterInfo {
      name: "noop non-coop f16+sg".into(),
      backend: Backend::Vulkan,
      device_type: DeviceType::DiscreteGpu,
      subgroup_min_size: 32,
      subgroup_max_size: 64,
      ..wgpu::AdapterInfo::new(DeviceType::DiscreteGpu, Backend::Vulkan)
    };
    let facts = AdapterFacts::from_adapter(&adapter, &info);
    let plan = KernelPlan::NonCoop { f16_gemm: true, subgroup_attention: true };
    let g = Gpu::from_plan_noop_accepted(&adapter, &info, &facts, plan, None).expect("non-coop");
    assert!(matches!(g.kernels.gemm, crate::gpu::PortableGemm::F16(_)));
    assert!(g.fast.attention.is_some() && g.fast.relative.is_some());
    assert!(g.fast.layer_norm_sg && g.fast.conv_glu_ln_sg);
    let before = g.tier_report();
    assert!(before.iter().any(|e| {
      e.kernel == "flash_sg" && e.outcome == crate::gpu::kernel::TierOutcome::Selected
    }));
    assert!(before.iter().any(|e| {
      e.kernel == "relative_f16" && e.outcome == crate::gpu::kernel::TierOutcome::Eligible
    }));
    dispatch_fast_suite("noop non-coop f16+sg", &g, true, true);
    let after = g.tier_report();
    assert!(after.iter().any(|e| {
      e.kernel == "relative_f16" && e.outcome == crate::gpu::kernel::TierOutcome::Selected
    }));

    // Finding 3: `fits_f16 == false` routes NonCoop F16Gemm to `gemm_wide`.
    let mut ovf = mk_linear(&g, GemmWeight::F32);
    ovf.fits_f16 = false;
    let (x, o) = (g.buffer(16384), g.buffer(16384));
    let mut gs = crate::gpu::Groups::new();
    let mut p = Pass::new(&g, &mut gs, 2);
    p.gemm(&x, &ovf, &o, 64, crate::gpu::Epilogue::Bias);
    drop(p.into_encoder());
    let wide_tile = crate::gpu::kernels::GemmTile::from_dims(128, 64);
    assert!(
      g.kernels.gemm_wide.is_cached((GemmWeight::F32, wide_tile)),
      "overflow F32 must dispatch gemm_wide"
    );
    assert_no_failure("noop non-coop overflow", &g);
  }

  // 2. Compact 16 KiB F16CompactGemm + `run_guarded` + Relative16k.
  {
    let features = Features::IMMEDIATES | Features::SHADER_F16;
    let adapter =
      noop_adapter(features, noop_limits(65536, 16), DeviceType::IntegratedGpu, [32, 32]);
    let info = wgpu::AdapterInfo {
      name: "noop compact 16k".into(),
      backend: Backend::Vulkan,
      device_type: DeviceType::IntegratedGpu,
      subgroup_min_size: 32,
      subgroup_max_size: 32,
      ..wgpu::AdapterInfo::new(DeviceType::IntegratedGpu, Backend::Vulkan)
    };
    let facts = AdapterFacts::from_adapter(&adapter, &info);
    let plan = KernelPlan::NonCoop { f16_gemm: true, subgroup_attention: false };
    let g = Gpu::from_plan_noop_accepted(&adapter, &info, &facts, plan, Some(16384))
      .expect("compact 16k");
    assert_eq!(g.device.limits().max_compute_workgroup_storage_size, 16384);
    let crate::gpu::PortableGemm::F16Compact(ref gc) = g.kernels.gemm else {
      panic!("expected F16CompactGemm");
    };
    assert!(g.compact_ovf.is_some());
    let op_facts = g.op_facts();
    assert!(!g.kernels.portable_flash_supports(&op_facts, 64, false));
    assert!(g.kernels.portable_flash_supports(&op_facts, 64, true));
    // Bug B: both compact F32 pipelines must compile AND be selected (not silently demoted).
    assert!(gc.get_or_init(&g.device, GemmWeight::F32).is_some(), "compact F32 must compile");
    assert!(
      gc.exact.get_or_init(&g.device, GemmWeight::F32).is_some(),
      "compact exact F32 must compile"
    );
    assert!(gc.f32.is_cached(()));
    assert!(gc.exact.f32.is_cached(()));
    dispatch_fast_suite("noop compact 16k", &g, true, false);
    assert!(
      g.tier_report().iter().any(|e| {
        e.kernel == "relative_16k" && e.outcome == crate::gpu::kernel::TierOutcome::Compiled
      }),
      "lazy relative_16k should transition Eligible -> Compiled after dispatch"
    );

    // Bug C: `run_guarded` must not panic when `Groups` hits its 2,048-entry rollover boundary.
    let mut gs = crate::gpu::Groups::new();
    let dummy = g.buffer(64);
    let bgl = &g.kernels.softmax_abi.bgl;
    for _ in 0..2047 {
      let buf = g.buffer(64);
      let bg = g.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: bgl,
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() }],
      });
      gs.insert(bgl.clone(), &[&buf], bg);
    }
    let lin_f32 = mk_linear(&g, GemmWeight::F32);
    let mut p = Pass::new(&g, &mut gs, 2);
    p.gemm(&dummy, &lin_f32, &g.buffer(16384), 64, crate::gpu::Epilogue::Bias);
    drop(p.into_encoder());
    assert_no_failure("noop compact rollover", &g);

    // Bug A: if lazy flash fails after `scores_len` returned `1`, `Pass::attention` must grow
    // `scores_fallback` instead of writing into a 1-float buffer.
    let g_fb = Gpu::from_plan_noop_accepted(&adapter, &info, &facts, plan, Some(16384))
      .expect("compact fallback gpu");
    g_fb.kernels.relative.as_ref().expect("relative lazy op").force_compile_failure("simulated");
    let (qk_fb, pos_fb, o_fb) = (g_fb.buffer(16384), g_fb.buffer(16384), g_fb.buffer(16384));
    let s1 = g_fb.buffer(g_fb.scores_len(8, 2, 64, true));
    assert_eq!(s1.size(), 4, "scores_len predicted flash path (1 float)");
    assert_eq!(g_fb.scores_fallback_bytes(), 0);
    let mut gs_fb = crate::gpu::Groups::new();
    let mut p_fb = Pass::new(&g_fb, &mut gs_fb, 1);
    p_fb.attention(
      &qk_fb,
      crate::gpu::pass::AttentionInput::Relative(&pos_fb),
      &s1,
      &o_fb,
      crate::gpu::pass::AttentionArgs { t: 8, heads: 2, head_dim: 64 },
    );
    drop(p_fb.into_encoder());
    assert_eq!(
      g_fb.scores_fallback_bytes(),
      (2 * 8 * 8 * 4) as u64,
      "Pass::attention must allocate quadratic fallback scratch on lazy flash failure"
    );
    assert_no_failure("noop attention lazy fallback", &g_fb);
    g_fb.kernels.flash.force_compile_failure("simulated");
    let mut p_fb2 = Pass::new(&g_fb, &mut gs_fb, 2);
    p_fb2.attention(
      &qk_fb,
      crate::gpu::pass::AttentionInput::Split(&pos_fb),
      &s1,
      &o_fb,
      crate::gpu::pass::AttentionArgs { t: 16, heads: 2, head_dim: 64 },
    );
    drop(p_fb2.into_encoder());
    assert_eq!(g_fb.scores_fallback_bytes(), (2 * 16 * 16 * 4) as u64);
    assert_no_failure("noop split attention lazy fallback", &g_fb);
  }

  // 3. Matrix8 (Apple Metal `subgroups: [4, 64]` -> `probed_wave = Some(32)`): FastGemm +
  //    FlashCoop8 + AttentionFast + LayerNormFast + ConvGluFast + FlashCausal.
  {
    let features = Features::IMMEDIATES | COOP;
    let adapter =
      noop_adapter(features, noop_limits(32768, 16), DeviceType::IntegratedGpu, [4, 64]);
    let info = wgpu::AdapterInfo {
      name: "Apple M1 noop".into(),
      backend: Backend::Metal,
      device_type: DeviceType::IntegratedGpu,
      subgroup_min_size: 4,
      subgroup_max_size: 64,
      ..wgpu::AdapterInfo::new(DeviceType::IntegratedGpu, Backend::Metal)
    };
    let facts = AdapterFacts::from_adapter(&adapter, &info);
    let plan = KernelPlan::Matrix8(Metal8Gemm::Coop);
    let g = Gpu::from_plan_noop_accepted(&adapter, &info, &facts, plan, None).expect("matrix8");
    assert_eq!(g.probed_wave, Some(32), "Matrix8 probe must record probed_wave = 32");
    assert!(g.use_subgroup(32), "probed_wave = 32 overrides Metal min_subgroup = 4");
    assert!(g.decoder().flash_causal.is_some(), "flash_causal must activate on probed Metal");
    assert!(g.fast.layer_norm.is_some() && g.fast.conv_glu.is_some());
    assert!(g.fast.attention.is_some() && g.fast.relative.is_some());
    dispatch_fast_suite("noop matrix8", &g, true, true);
    let mut ovf = mk_linear(&g, GemmWeight::F32);
    ovf.fits_f16 = false;
    assert!(g.fast_gemm(&ovf, 64).is_none(), "Matrix8 fast_gemm must gate on fits_f16");
    let mut gs = crate::gpu::Groups::new();
    let mut p = Pass::new(&g, &mut gs, 2);
    p.gemm(&g.buffer(16384), &ovf, &g.buffer(16384), 64, crate::gpu::Epilogue::Bias);
    drop(p.into_encoder());
    let crate::gpu::PortableGemm::F32(ref gk) = g.kernels.gemm else {
      panic!("Matrix8 fallback should be PortableGemm::F32");
    };
    assert!(
      gk.f32_staged.is_cached((GemmWeight::F32, crate::gpu::kernels::GemmTile::from_dims(128, 64))),
      "Matrix8 overflow F32 must dispatch f32_staged"
    );
    assert_no_failure("noop matrix8 overflow", &g);
  }

  // 4. Matrix16 Wave32 and Wave64(Paired): FastGemm + FlashF16 + RelativeF16.
  for (name, m16, subgroups) in [
    ("noop matrix16 w32", Matrix16::Wave32, [32, 32]),
    ("noop matrix16 w64 paired", Matrix16::Wave64(RowTiling::Paired), [32, 64]),
  ] {
    let features = Features::IMMEDIATES | COOP;
    let adapter =
      noop_adapter(features, noop_limits(65536, 16), DeviceType::DiscreteGpu, subgroups);
    let info = wgpu::AdapterInfo {
      name: name.into(),
      backend: Backend::Vulkan,
      device_type: DeviceType::DiscreteGpu,
      subgroup_min_size: subgroups[0],
      subgroup_max_size: subgroups[1],
      ..wgpu::AdapterInfo::new(DeviceType::DiscreteGpu, Backend::Vulkan)
    };
    let facts = AdapterFacts::from_adapter(&adapter, &info);
    let plan = KernelPlan::Matrix16(m16);
    let g = Gpu::from_plan_noop_accepted(&adapter, &info, &facts, plan, None).expect(name);
    assert_eq!(g.probed_wave, Some(u32::from(FastTier::Matrix16(m16).wave())));
    assert!(g.fast.attention.is_some() && g.fast.relative.is_some());
    dispatch_fast_suite(name, &g, true, false);
    let mut ovf = mk_linear(&g, GemmWeight::F32);
    ovf.fits_f16 = false;
    assert!(g.fast_gemm(&ovf, 64).is_none(), "{name}: fast_gemm must gate on fits_f16");
    let mut gs = crate::gpu::Groups::new();
    let mut p = Pass::new(&g, &mut gs, 2);
    p.gemm(&g.buffer(16384), &ovf, &g.buffer(16384), 64, crate::gpu::Epilogue::Bias);
    drop(p.into_encoder());
    let crate::gpu::PortableGemm::F32(ref gk) = g.kernels.gemm else {
      panic!("{name}: fallback should be PortableGemm::F32");
    };
    assert!(
      gk.f32_staged.is_cached((GemmWeight::F32, crate::gpu::kernels::GemmTile::from_dims(128, 32))),
      "{name}: overflow F32 must dispatch f32_staged"
    );
    assert_no_failure(name, &g);
  }
}

fn wgsl_scalar_name(scalar: naga::Scalar) -> String {
  match (scalar.kind, scalar.width) {
    (naga::ScalarKind::Float, 2) => "f16".into(),
    (naga::ScalarKind::Float, 4) => "f32".into(),
    (naga::ScalarKind::Uint, 4) => "u32".into(),
    (naga::ScalarKind::Sint, 4) => "i32".into(),
    (k, w) => format!("{k:?}{}", w * 8),
  }
}

fn wgsl_type_name(module: &naga::Module, ty: naga::Handle<naga::Type>) -> String {
  match module.types[ty].inner {
    naga::TypeInner::Scalar(s) => wgsl_scalar_name(s),
    naga::TypeInner::Vector { size, scalar } => {
      format!("vec{}<{}>", size as u8, wgsl_scalar_name(scalar))
    }
    naga::TypeInner::Atomic(s) => format!("atomic<{}>", wgsl_scalar_name(s)),
    ref other => format!("{other:?}"),
  }
}

fn access_matches(access: naga::StorageAccess, declared: &str) -> bool {
  match declared {
    "read" => !access.contains(naga::StorageAccess::STORE),
    "read_write" => access.contains(naga::StorageAccess::STORE),
    _ => false,
  }
}

fn collect_used_param_fields(
  module: &naga::Module,
  imm_handle: naga::Handle<naga::GlobalVariable>,
  field_count: usize,
) -> (Vec<bool>, bool) {
  let mut used = vec![false; field_count];
  let mut dynamic = false;
  let mut scan = |func: &naga::Function| {
    for (_, expr) in func.expressions.iter() {
      match *expr {
        naga::Expression::AccessIndex { base, index } => {
          if matches!(func.expressions[base], naga::Expression::GlobalVariable(h) if h == imm_handle)
            && let Some(slot) = used.get_mut(index as usize)
          {
            *slot = true;
          }
        }
        naga::Expression::Access { base, .. } => {
          if matches!(func.expressions[base], naga::Expression::GlobalVariable(h) if h == imm_handle)
          {
            dynamic = true;
          }
        }
        _ => {}
      }
    }
    // Check if the whole Params struct is loaded/passed by value.
    for (_, expr) in func.expressions.iter() {
      if let naga::Expression::Load { pointer } = *expr
        && matches!(func.expressions[pointer], naga::Expression::GlobalVariable(h) if h == imm_handle)
      {
        dynamic = true;
      }
    }
  };
  for (_, f) in module.functions.iter() {
    scan(f);
  }
  for ep in &module.entry_points {
    scan(&ep.function);
  }
  (used, dynamic)
}

fn compile_spv_stats(
  label: &str,
  module: &naga::Module,
  info: &ModuleInfo,
  overrides: &[(&str, f64)],
) -> Option<(usize, usize)> {
  let constants: naga::back::PipelineConstants =
    overrides.iter().map(|&(k, v)| (k.to_string(), v)).collect();
  let (module, info) = pipeline_constants::process_overrides(module, info, None, &constants)
    .unwrap_or_else(|e| panic!("{label}: override processing failed: {e}"));
  let spv_opts = prod_spv_options(build_binding_maps(&module).0);
  if label == "attention_fast" {
    return None;
  }
  let words = spv::write_vec(&module, &info, &spv_opts, None)
    .unwrap_or_else(|e| panic!("{label}: SPIR-V translation failed: {e}"));
  // Count OpFunction (opcode 54) instructions by walking SPIR-V instruction word lengths.
  let mut idx = 5usize; // skip 5-word SPIR-V header
  let mut fns = 0usize;
  while idx < words.len() {
    let hdr = words[idx];
    let op = hdr & 0xffff;
    let wc = (hdr >> 16) as usize;
    assert!(wc >= 1 && idx + wc <= words.len(), "{label}: malformed SPIR-V word stream");
    if op == 54 {
      fns += 1;
    }
    idx += wc;
  }
  Some((words.len(), fns))
}

/// Intentional binding-slot aliases shared by GEMM/GEMV/embed modules: WGSL permits duplicate
/// `@binding(N)` declarations as long as only one is statically referenced per entry point.
fn is_allowed_binding_alias(kernel: &str, slot: u32, declared: &str, reflected: &str) -> bool {
  let is_gemm_family =
    kernel.starts_with("gemm") || kernel.starts_with("gemv") || kernel == "embed";
  if !is_gemm_family {
    return false;
  }
  match (slot, declared, reflected) {
    // Scalar `a: f32` over `a4: vec4<f32>` in `gemm64` and `embed`.
    (0, "vec4<f32>", "f32") => matches!(kernel, "gemm64" | "embed"),
    // Scalar `bias: f32` over `norm_w4: vec4<f32>` in shared `Gemm`/`Embed` ABI.
    (1, "vec4<f32>", "f32") => true,
    // Scalar `w: u32` or native `wf16: vec4<f16>` over `w2: vec2<u32>` (never wider than 8 B).
    // `gemv_b8*` keeps `w2` live while `GEMM_LOAD_W8` transitively declares unused `w: u32`.
    (3, "vec2<u32>", "vec2<u32>" | "u32" | "vec4<f16>") => true,
    _ => false,
  }
}

/// Intentional unused `Params` fields: either consumed only on the CPU by `Kernel::grid(p)`,
/// fixed in a specialized variant, or shared across paired kernels via `params: Base`.
fn is_allowed_unused_param(kernel: &str, field: &str) -> bool {
  // Grid-only dimensions read by `Kernel::grid(p)` on the CPU.
  if matches!(
    (kernel, field),
    ("softmax", "heads")
      | ("layer_norm" | "layer_norm_sg", "t")
      | ("rotary", "rows")
      | ("depthwise" | "first_depthwise", "rows")
      | ("flatten", "t")
      | ("zap_dw2d", "t")
      | ("q3b_pack_q8_at" | "q3b_pack_q8_at_sg", "rows")
      | ("tiger_avg_pool5_h" | "tiger_avg_pool_add_h", "other_len")
      | ("tiger_scatter_ctx", "other_len")
  ) {
    return true;
  }
  // Shared `Gemm` ABI across `gemm*`, `gemv*`, and `embed`.
  if (kernel.starts_with("gemm") || kernel.starts_with("gemv") || kernel == "embed")
    && matches!(field, "m" | "n" | "mode" | "alpha" | "dual" | "offset" | "src_k")
  {
    return (kernel.starts_with("gemm") && field == "offset")
      || (kernel.starts_with("gemv") && matches!(field, "m" | "n" | "mode" | "dual"))
      || (kernel == "embed" && matches!(field, "mode" | "alpha" | "dual"))
      || (field == "src_k"
        && matches!(
          kernel,
          "gemv_k"
            | "gemv_k_sg"
            | "gemm_fast_m8_f16"
            | "gemm_fast_m16_w32_f16"
            | "gemm_fast_m16_w64_f16"
        ));
  }
  // Shared attention/combine/variant ABIs.
  matches!(
    (kernel, field),
    ("argmax_part", "out_idx")
      | ("relative_portable" | "relative_16k", "v_stride" | "v_offset")
      | ("g3_combine", "scale" | "cols" | "group" | "stride" | "window")
      | ("g4_attend_rows_pos" | "g4_attend_rows_pos_sg", "pos")
      | ("zap_rms_norm_row" | "zap_rms_norm_row_sg", "copy")
      | ("decode_combine" | "decode_combine_sg", "scale" | "cols" | "group" | "stride" | "kv_off")
      | ("q35_combine_gated" | "q35_combine_gated_sg", "scale" | "cols" | "group" | "lane")
      | ("q35_combine_gated_b" | "q35_combine_gated_b_sg", "scale" | "cols" | "group" | "lane_map")
      | ("q3b_combine" | "q3b_combine_sg", "scale" | "cols" | "group" | "stride" | "lane_map")
      | ("causal_conv_glu_p1", "scale")
      | ("causal_conv_glu_p2", "t" | "kernel")
      | ("rel_attn_stream_sg", "head_dim")
  )
}

pub(crate) fn naga_reflection_matches_interfaces() {
  use std::collections::BTreeMap;

  let mut issues = Vec::new();
  for def in crate::gpu::kernels::ALL {
    let src = def.wgsl();
    let (module, info) = assert_naga_valid(def.name, &src, def.needs.to_naga());
    let ep_info = info.get_entry_point(0);

    // 1. Storage bindings: group 0, indices 0..def.binds.len(), access, element type, usage.
    let mut storage: BTreeMap<u32, Vec<_>> = BTreeMap::new();
    let mut imm = None;
    for (handle, g) in module.global_variables.iter() {
      match g.space {
        naga::AddressSpace::Storage { access } => {
          let rb = g.binding.unwrap_or_else(|| panic!("{}: storage var missing binding", def.name));
          assert_eq!(rb.group, 0, "{}: expected @group(0), got {}", def.name, rb.group);
          storage.entry(rb.binding).or_default().push((handle, g, access));
        }
        naga::AddressSpace::Immediate => {
          assert!(imm.replace((handle, g)).is_none(), "{}: multiple immediate globals", def.name);
        }
        _ => {}
      }
    }

    if storage.len() != def.binds.len() {
      issues.push(format!(
        "{}: binding slot count mismatch: reflected={} declared={}",
        def.name,
        storage.len(),
        def.binds.len()
      ));
    }
    for (i, b) in def.binds.iter().enumerate() {
      let Some(entries) = storage.get(&(i as u32)) else {
        issues.push(format!("{}: missing @binding({i}) (`{}`)", def.name, b.name));
        continue;
      };
      let used: Vec<_> = entries.iter().filter(|(h, _, _)| !ep_info[*h].is_empty()).collect();
      if used.len() > 1 {
        let names: Vec<_> = used.iter().map(|(_, g, _)| g.name.as_deref().unwrap_or("?")).collect();
        issues.push(format!("{}: multiple live vars at @binding({i}): {names:?}", def.name));
      }
      let &(handle, g, access) = used.first().copied().unwrap_or(&entries[0]);
      if !access_matches(access, b.access) {
        issues.push(format!(
          "{}: @binding({i}) `{}` access mismatch: reflected={access:?} declared={}",
          def.name, b.name, b.access
        ));
      }
      let elem = match module.types[g.ty].inner {
        naga::TypeInner::Array { base, .. } => wgsl_type_name(&module, base),
        ref other => format!("{other:?}"),
      };
      if elem != b.elem && !is_allowed_binding_alias(def.name, i as u32, b.elem, &elem) {
        issues.push(format!(
          "{}: @binding({i}) `{}` elem mismatch: reflected={elem} declared={}",
          def.name, b.name, b.elem
        ));
      }
      if entries.len() > 1 && !is_allowed_binding_alias(def.name, i as u32, b.elem, &elem) {
        let names: Vec<_> =
          entries.iter().map(|(_, g, _)| g.name.as_deref().unwrap_or("?")).collect();
        issues.push(format!("{}: unexpected aliased @binding({i}): {names:?}", def.name));
      }
      if ep_info[handle].is_empty() {
        issues.push(format!("{}: unused @binding({i}) `{}`", def.name, b.name));
      }
    }

    // 2. Immediate `Params`: field count, names, byte offsets, types, and usage.
    if def.params.is_empty() {
      if imm.is_some() {
        issues.push(format!("{}: unexpected immediate global for no_params", def.name));
      }
    } else if let Some((imm_handle, g)) = imm {
      let gctx = module.to_ctx();
      let size = module.types[g.ty].inner.size(gctx);
      let want_size = (def.params.len() * 4) as u32;
      if size != want_size {
        issues.push(format!(
          "{}: Params size mismatch: reflected={size} declared={want_size}",
          def.name
        ));
      }
      let naga::TypeInner::Struct { ref members, .. } = module.types[g.ty].inner else {
        issues.push(format!("{}: immediate global is not a struct", def.name));
        continue;
      };
      if members.len() != def.params.len() {
        issues.push(format!(
          "{}: Params field count mismatch: reflected={} declared={}",
          def.name,
          members.len(),
          def.params.len()
        ));
      }
      let (used, dynamic) = collect_used_param_fields(&module, imm_handle, def.params.len());
      for (i, f) in def.params.iter().enumerate() {
        let Some(m) = members.get(i) else { continue };
        if m.name.as_deref() != Some(f.name) {
          issues.push(format!(
            "{}: Params[{i}] name mismatch: reflected={:?} declared={}",
            def.name, m.name, f.name
          ));
        }
        let want_off = (i * 4) as u32;
        if m.offset != want_off {
          issues.push(format!(
            "{}: Params[{i}] `{}` offset mismatch: reflected={} expected={want_off}",
            def.name, f.name, m.offset
          ));
        }
        let ty = wgsl_type_name(&module, m.ty);
        if ty != f.wgsl {
          issues.push(format!(
            "{}: Params[{i}] `{}` type mismatch: reflected={ty} declared={}",
            def.name, f.name, f.wgsl
          ));
        }
        if !dynamic && !used[i] && !is_allowed_unused_param(def.name, f.name) {
          issues.push(format!("{}: unused Params[{i}] `{}`", def.name, f.name));
        }
      }
    } else {
      issues.push(format!(
        "{}: missing immediate global for {} params",
        def.name,
        def.params.len()
      ));
    }
  }

  if !issues.is_empty() {
    panic!("naga reflection audit found {} issues:\n  {}", issues.len(), issues.join("\n  "));
  }
}

pub(crate) fn spirv_stats_within_bounds() {
  for def in crate::gpu::kernels::ALL {
    let mut ov = Vec::new();
    if def.variants > 1 {
      (def.constants)(0, &mut ov);
    }
    let (module, info) = assert_naga_valid(def.name, &def.wgsl(), def.needs.to_naga());
    let lds = workgroup_bytes(&module);
    assert!(
      def.wg > 0 && def.wg <= 1024 && def.wg.is_power_of_two(),
      "{}: unexpected workgroup size {}",
      def.name,
      def.wg
    );
    assert!(lds <= 32768, "{}: workgroup storage {lds} B exceeds 32 KiB bound", def.name);
    if let Some((words, fns)) = compile_spv_stats(def.name, &module, &info, &ov) {
      assert!(words > 0 && words <= 16384, "{}: SPIR-V words {words} out of bound", def.name);
      assert!(fns > 0, "{}: SPIR-V has no OpFunction entries", def.name);
    }
  }
}

pub(crate) fn dump_kernel_stats() {
  let mut rows = Vec::new();
  for def in crate::gpu::kernels::ALL {
    let mut ov = Vec::new();
    if def.variants > 1 {
      (def.constants)(0, &mut ov);
    }
    let (module, info) = assert_naga_valid(def.name, &def.wgsl(), def.needs.to_naga());
    let lds = workgroup_bytes(&module);
    let spv = compile_spv_stats(def.name, &module, &info, &ov);
    rows.push((def.name, format!("{:?}", def.needs), def.wg, lds, spv));
  }
  rows.sort_by_key(|r| std::cmp::Reverse(r.4.map_or(0, |(w, _)| w)));
  println!(
    "{:<30} {:<10} {:>4} {:>9} {:>9} {:>7}",
    "name", "caps", "wg", "lds_bytes", "spv_words", "spv_fns"
  );
  for (name, caps, wg, lds, spv) in rows {
    match spv {
      Some((words, fns)) => {
        println!("{name:<30} {caps:<10} {wg:>4} {lds:>9} {words:>9} {fns:>7}");
      }
      None => println!("{name:<30} {caps:<10} {wg:>4} {lds:>9} {:>9} {:>7}", "n/a", "n/a"),
    }
  }
}
