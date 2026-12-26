// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Metal passthrough GEMM shader assembly sharing generated `struct Params` and
//! `gemm_common.metal`.

use super::{METAL_COMMON, assemble};
use crate::gpu::kernel::{Interface, msl_params};
use crate::gpu::kernels::Gemm;

const GEMM_TENSOR_BODY: &str = include_str!("../gemm_tensor.metal");
const GEMM_SIMD_BODY: &str = include_str!("../gemm_simd.metal");

const METAL_TENSOR_PRELUDE: &str = concat!(
  "#include <metal_stdlib>\n",
  "#include <metal_tensor>\n",
  "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n",
  "using namespace metal;\n",
  "using namespace mpp::tensor_ops;\n",
);

const METAL_SIMD_PRELUDE: &str = concat!("#include <metal_stdlib>\n", "using namespace metal;\n");

pub(in crate::gpu) fn gemm_tensor_source(weights: &[crate::gpu::GemmWeight]) -> String {
  use std::fmt::Write as _;
  let params = msl_params(Gemm::PARAMS);
  let mut inst = String::new();
  for &w in weights {
    let _ = writeln!(
      inst,
      "template [[host_name(\"{}\")]] kernel void gemm<{}>(constant Params &, device half *, device const float *, device float *, device const char *, device const half *, uint3, ushort);",
      w.tensor_entry(),
      w as u8,
    );
  }
  assemble(&[METAL_TENSOR_PRELUDE], &[&params, METAL_COMMON, GEMM_TENSOR_BODY, &inst])
}

pub(in crate::gpu) fn gemm_simd_source() -> String {
  let params = msl_params(Gemm::PARAMS);
  assemble(&[METAL_SIMD_PRELUDE], &[&params, METAL_COMMON, GEMM_SIMD_BODY])
}
