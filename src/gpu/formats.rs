// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Declarative GPU weight-format table shared across upload packing and validation.

use crate::gguf::{
  Type, q4_0_packed, q4_1_packed, q4k_dm_bytes, q4k_packed, q5_1_packed, q5_packed, q5k_codes,
  q5k_scales, q6k_packed, q6k_scales,
};

/// Device data bytes of the largest packed block, for callers' staging arrays.
pub(super) const MAX_DATA_BYTES: usize = 256;

/// Device scale/metadata bytes of the largest packed block, for callers' staging arrays.
pub(super) const MAX_SCALE_BYTES: usize = 64;

/// Unpacks one file block into its device data and scale/metadata bytes.
pub(super) type PackBlock = fn(&[u8], &mut [u8], &mut [u8]);

/// Upload classification for a GGUF tensor type.
#[derive(Clone, Copy, Debug)]
pub(super) enum WeightClass {
  F32,
  F16,
  BF16,
  Q8_0,
  Packed(FormatSpec),
}

/// Physical file-block and device-buffer layout for one packed quantized weight format.
#[derive(Clone, Copy, Debug)]
pub(super) struct FormatSpec {
  pub ty: Type,
  pub gemm: PackedWeight,
  /// Weights per block in the GGUF file.
  pub elems: usize,
  /// Bytes per block in the GGUF file.
  pub file_bytes: usize,
  /// Bytes per block written into the device quantized-code buffer.
  pub data_bytes: usize,
  /// Bytes per block written into the device scale/metadata buffer.
  pub scale_bytes: usize,
  /// Writes one file block into the device data and scale/metadata buffers.
  pub pack: PackBlock,
}

impl FormatSpec {
  #[cfg(test)]
  pub(super) const fn gemm_weight(self) -> GemmWeight {
    self.gemm.gemm_weight()
  }
}

fn pack_q4_0(blk: &[u8], data: &mut [u8], scale: &mut [u8]) {
  let q: &[u8; 18] = blk.try_into().unwrap();
  data.copy_from_slice(&q4_0_packed(q));
  scale.copy_from_slice(&q[..2]);
}

fn pack_q4_1(blk: &[u8], data: &mut [u8], scale: &mut [u8]) {
  let q: &[u8; 20] = blk.try_into().unwrap();
  data.copy_from_slice(&q4_1_packed(q));
  scale.copy_from_slice(&q[..4]);
}

fn pack_q5_0(blk: &[u8], data: &mut [u8], scale: &mut [u8]) {
  let q: &[u8; 22] = blk.try_into().unwrap();
  data.copy_from_slice(&q5_packed(q));
  scale.copy_from_slice(&q[..2]);
}

fn pack_q5_1(blk: &[u8], data: &mut [u8], scale: &mut [u8]) {
  let q: &[u8; 24] = blk.try_into().unwrap();
  data.copy_from_slice(&q5_1_packed(q));
  scale.copy_from_slice(&q[..4]);
}

fn pack_q4_k(blk: &[u8], data: &mut [u8], scale: &mut [u8]) {
  let q: &[u8; 144] = blk.try_into().unwrap();
  data.copy_from_slice(&q4k_packed(q));
  scale.copy_from_slice(&q4k_dm_bytes(q));
}

fn pack_q5_k(blk: &[u8], data: &mut [u8], scale: &mut [u8]) {
  let q: &[u8; 176] = blk.try_into().unwrap();
  data.copy_from_slice(&q5k_codes(q));
  scale.copy_from_slice(&q5k_scales(q));
}

fn pack_q6_k(blk: &[u8], data: &mut [u8], scale: &mut [u8]) {
  let q: &[u8; 210] = blk.try_into().unwrap();
  data.copy_from_slice(&q6k_packed(q));
  scale.copy_from_slice(&q6k_scales(q));
}

/// Declares each packed weight format once: its `WTYPE` index, `gemm_tensor.metal` entry point,
/// GGUF type, file and device layout, and upload packing. It emits the weight enums and their
/// lookup tables, the [`FormatSpec`] constants, [`PACKED_FORMATS`], [`classify`] and
/// [`packed_spec`], so every list stays in one place.
///
/// `elems` and `file_bytes` come from [`Type::layout`].
macro_rules! packed_formats {
  ($($variant:ident = $id:literal, $gguf:ident, $entry:literal,
      $data_bytes:literal, $scale_bytes:literal, $pack:path;)*) => {
    /// Packed formats in the table, kept apart from [`GemmWeight::ALL`] so its length doesn't
    /// depend on itself.
    const PACKED_COUNT: usize = [$(stringify!($variant)),*].len();

    /// Weight storage types compiled into the GEMM kernels, matching `WTYPE` overrides.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[repr(u8)]
    #[allow(non_camel_case_types)]
    pub(super) enum GemmWeight {
      F32 = 0,
      F16 = 1,
      Q8_0 = 2,
      $($variant = $id,)*
    }

    impl GemmWeight {
      /// Every weight type, in `WTYPE` order.
      pub(super) const ALL: [Self; 3 + PACKED_COUNT] =
        [Self::F32, Self::F16, Self::Q8_0, $(Self::$variant,)*];

      pub(super) const fn wtype(self) -> f64 {
        self as u8 as f64
      }

      /// Entry point name in `gemm_f16.wgsl`; `None` for types it doesn't read.
      pub(super) const fn f16_entry(self) -> Option<&'static str> {
        match self {
          Self::F32 => Some("gemm_w_f32"),
          Self::F16 => Some("gemm_w_f16"),
          Self::Q8_0 => Some("gemm_q8"),
          _ => None,
        }
      }

      /// Entry point name in `gemm_tensor.metal`.
      pub(super) const fn tensor_entry(self) -> &'static str {
        match self {
          Self::F32 => "gemm_f32",
          Self::F16 => "gemm_f16",
          Self::Q8_0 => "gemm_q8",
          $(Self::$variant => $entry,)*
        }
      }

      /// The GGUF type this weight format comes from.
      #[cfg(test)]
      pub(super) const fn gguf_type(self) -> Type {
        match self {
          Self::F32 => Type::F32,
          Self::F16 => Type::F16,
          Self::Q8_0 => Type::Q8_0,
          $(Self::$variant => Type::$gguf,)*
        }
      }
    }

    /// Quantized weight formats unpacked into separate device code and scale/metadata buffers.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[allow(non_camel_case_types)]
    pub(super) enum PackedWeight {
      $($variant,)*
    }

    impl PackedWeight {
      pub(super) const fn gemm_weight(self) -> GemmWeight {
        match self {
          $(Self::$variant => GemmWeight::$variant,)*
        }
      }
    }

    $(
      const $variant: FormatSpec = {
        let layout = Type::$gguf.layout();
        FormatSpec {
          ty: Type::$gguf,
          gemm: PackedWeight::$variant,
          elems: layout.elems,
          file_bytes: layout.bytes,
          data_bytes: $data_bytes,
          scale_bytes: $scale_bytes,
          pack: $pack,
        }
      };
    )*

    /// Checked device layouts for all packed block/super-block formats uploaded by `Gpu`.
    #[cfg(test)]
    pub(super) const PACKED_FORMATS: [FormatSpec; PACKED_COUNT] = [$($variant),*];

    /// Classifies a GGUF tensor type for upload, attaching its [`FormatSpec`] for packed formats.
    pub(super) const fn classify(ty: Type) -> WeightClass {
      match ty {
        Type::F32 => WeightClass::F32,
        Type::F16 => WeightClass::F16,
        Type::BF16 => WeightClass::BF16,
        Type::Q8_0 => WeightClass::Q8_0,
        $(Type::$gguf => WeightClass::Packed($variant),)*
      }
    }

    /// Layout description for a packed weight format, `None` for the formats stored as they are.
    #[cfg(test)]
    pub(super) const fn packed_spec(ty: Type) -> Option<FormatSpec> {
      match classify(ty) {
        WeightClass::Packed(spec) => Some(spec),
        WeightClass::F32 | WeightClass::F16 | WeightClass::BF16 | WeightClass::Q8_0 => None,
      }
    }
  };
}

packed_formats! {
  Q5_0 = 3, Q5_0, "gemm_q5", 24, 2, pack_q5_0;
  Q4_0 = 4, Q4_0, "gemm_q4", 16, 2, pack_q4_0;
  Q4_1 = 5, Q4_1, "gemm_q4_1", 16, 4, pack_q4_1;
  Q5_1 = 6, Q5_1, "gemm_q5_1", 24, 4, pack_q5_1;
  Q4_K = 7, Q4_K, "gemm_q4_k", 128, 64, pack_q4_k;
  Q6_K = 8, Q6_K, "gemm_q6_k", 256, 20, pack_q6_k;
  Q5_K = 9, Q5_K, "gemm_q5_k", 256, 20, pack_q5_k;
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
      let got = packed_spec(spec.ty).expect("packed format spec");
      assert_eq!(
        (got.ty, got.gemm_weight(), got.elems, got.file_bytes, got.data_bytes, got.scale_bytes),
        (
          spec.ty,
          spec.gemm_weight(),
          spec.elems,
          spec.file_bytes,
          spec.data_bytes,
          spec.scale_bytes
        )
      );
      assert_eq!(spec.gemm_weight().gguf_type(), spec.ty);
      assert!(spec.elems.is_multiple_of(32));
      assert!(spec.file_bytes > 0 && spec.data_bytes > 0 && spec.scale_bytes > 0);
      assert!(!seen[spec.gemm_weight() as usize], "duplicate GemmWeight {:?}", spec.gemm_weight());
      seen[spec.gemm_weight() as usize] = true;
    }
    assert_eq!(PACKED_FORMATS.iter().map(|s| s.data_bytes).max(), Some(MAX_DATA_BYTES));
    assert_eq!(PACKED_FORMATS.iter().map(|s| s.scale_bytes).max(), Some(MAX_SCALE_BYTES));
    assert!(packed_spec(Type::F32).is_none());
    assert!(packed_spec(Type::F16).is_none());
    assert!(packed_spec(Type::Q8_0).is_none());
    assert!(packed_spec(Type::BF16).is_none());
  }
}
