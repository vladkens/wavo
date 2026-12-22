// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Declarative GPU weight-format table shared across upload packing and validation.

use super::GemmWeight;
use crate::gguf::Type;

/// Physical file-block and device-buffer layout for one packed quantized weight format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FormatSpec {
  pub ty: Type,
  pub gemm: GemmWeight,
  /// Weights per block in the GGUF file.
  pub elems: usize,
  /// Bytes per block in the GGUF file.
  pub file_bytes: usize,
  /// Bytes per block written into the device quantized-code buffer.
  pub data_bytes: usize,
  /// Bytes per block written into the device scale/metadata buffer.
  pub scale_bytes: usize,
}

/// Checked device layouts for all packed block/super-block formats uploaded by `Gpu`.
pub(super) const PACKED_FORMATS: [FormatSpec; 7] = [
  FormatSpec {
    ty: Type::Q4_0,
    gemm: GemmWeight::Q4_0,
    elems: 32,
    file_bytes: 18,
    data_bytes: 16,
    scale_bytes: 2,
  },
  FormatSpec {
    ty: Type::Q4_1,
    gemm: GemmWeight::Q4_1,
    elems: 32,
    file_bytes: 20,
    data_bytes: 16,
    scale_bytes: 4,
  },
  FormatSpec {
    ty: Type::Q5_0,
    gemm: GemmWeight::Q5_0,
    elems: 32,
    file_bytes: 22,
    data_bytes: 24,
    scale_bytes: 2,
  },
  FormatSpec {
    ty: Type::Q5_1,
    gemm: GemmWeight::Q5_1,
    elems: 32,
    file_bytes: 24,
    data_bytes: 24,
    scale_bytes: 4,
  },
  FormatSpec {
    ty: Type::Q4_K,
    gemm: GemmWeight::Q4_K,
    elems: 256,
    file_bytes: 144,
    data_bytes: 128,
    scale_bytes: 64,
  },
  FormatSpec {
    ty: Type::Q5_K,
    gemm: GemmWeight::Q5_K,
    elems: 256,
    file_bytes: 176,
    data_bytes: 256,
    scale_bytes: 20,
  },
  FormatSpec {
    ty: Type::Q6_K,
    gemm: GemmWeight::Q6_K,
    elems: 256,
    file_bytes: 210,
    data_bytes: 256,
    scale_bytes: 20,
  },
];

/// Layout description for a packed weight format uploaded via `PACKED_FORMATS`.
pub(super) const fn packed_spec(ty: Type) -> Option<FormatSpec> {
  let mut i = 0;
  while i < PACKED_FORMATS.len() {
    if PACKED_FORMATS[i].ty as u8 == ty as u8 {
      return Some(PACKED_FORMATS[i]);
    }
    i += 1;
  }
  None
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn packed_formats_cover_every_packed_type_with_distinct_wtypes() {
    for (i, w) in GemmWeight::ALL.iter().enumerate() {
      assert_eq!(*w as usize, i, "GemmWeight::ALL out of order at {w:?}");
    }
    let mut seen = [false; super::super::WEIGHT_TYPES];
    for spec in PACKED_FORMATS {
      assert_eq!(packed_spec(spec.ty), Some(spec));
      assert!(spec.elems.is_multiple_of(32));
      assert!(spec.file_bytes > 0 && spec.data_bytes > 0 && spec.scale_bytes > 0);
      assert!(!seen[spec.gemm as usize], "duplicate GemmWeight {:?}", spec.gemm);
      seen[spec.gemm as usize] = true;
    }
    assert_eq!(packed_spec(Type::F32), None);
    assert_eq!(packed_spec(Type::F16), None);
    assert_eq!(packed_spec(Type::Q8_0), None);
    assert_eq!(packed_spec(Type::BF16), None);
  }
}
