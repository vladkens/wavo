// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Declarative GPU weight-format table shared across upload packing and validation.

use half::f16;

use super::f32_fits_f16;
use crate::gguf::{
  Type, q4_0_packed, q4_1_packed, q4k_packed_gpu, q4k_q5k_scales, q5_1_packed, q5_packed,
  q5k_packed_gpu, q6k_packed_gpu, q6k_scales,
};

/// Device data bytes of the largest packed block, for callers' staging arrays.
pub(super) const MAX_DATA_BYTES: usize = 192;

/// Device scale/metadata bytes of the largest packed block, for callers' staging arrays.
pub(super) const MAX_SCALE_BYTES: usize = 20;

/// Unpacks one file block into its device data and scale/metadata bytes, returning whether every
/// dequantized weight in the block is guaranteed finite within binary16 range (`|w| <= 65504`).
pub(super) type PackBlock = fn(&[u8], &mut [u8], &mut [u8]) -> bool;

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

#[inline]
fn f16_le(lo: u8, hi: u8) -> f32 {
  f16::from_le_bytes([lo, hi]).to_f32()
}

fn pack_q4_0(blk: &[u8], data: &mut [u8], scale: &mut [u8]) -> bool {
  let q: &[u8; 18] = blk.try_into().unwrap();
  data.copy_from_slice(&q4_0_packed(q));
  scale.copy_from_slice(&q[..2]);
  f32_fits_f16(f16_le(q[0], q[1]) * 8.0)
}

fn pack_q4_1(blk: &[u8], data: &mut [u8], scale: &mut [u8]) -> bool {
  let q: &[u8; 20] = blk.try_into().unwrap();
  data.copy_from_slice(&q4_1_packed(q));
  scale.copy_from_slice(&q[..4]);
  let s = f16_le(q[0], q[1]);
  let m = f16_le(q[2], q[3]);
  f32_fits_f16(s) && f32_fits_f16(m) && f32_fits_f16(15.0 * s + m)
}

fn pack_q5_0(blk: &[u8], data: &mut [u8], scale: &mut [u8]) -> bool {
  let q: &[u8; 22] = blk.try_into().unwrap();
  data.copy_from_slice(&q5_packed(q));
  scale.copy_from_slice(&q[..2]);
  f32_fits_f16(f16_le(q[0], q[1]) * 16.0)
}

fn pack_q5_1(blk: &[u8], data: &mut [u8], scale: &mut [u8]) -> bool {
  let q: &[u8; 24] = blk.try_into().unwrap();
  data.copy_from_slice(&q5_1_packed(q));
  scale.copy_from_slice(&q[..4]);
  let s = f16_le(q[0], q[1]);
  let m = f16_le(q[2], q[3]);
  f32_fits_f16(s) && f32_fits_f16(m) && f32_fits_f16(31.0 * s + m)
}

fn pack_q4k_q5k_scales(
  first16: &[u8; 16],
  scale: &mut [u8],
  max_code: f32,
  check_dm: bool,
) -> bool {
  let sc = q4k_q5k_scales(first16);
  scale.copy_from_slice(&sc);
  let d = f16_le(sc[0], sc[1]);
  let dmin = f16_le(sc[2], sc[3]);
  if !f32_fits_f16(d) || !f32_fits_f16(dmin) {
    return false;
  }
  (0..8).all(|j| {
    let dm = d * f32::from(sc[4 + j]);
    let mm = dmin * f32::from(sc[12 + j]);
    (!check_dm || f32_fits_f16(dm)) && f32_fits_f16(mm) && f32_fits_f16(max_code * dm - mm)
  })
}

fn pack_q4_k(blk: &[u8], data: &mut [u8], scale: &mut [u8]) -> bool {
  let q: &[u8; 144] = blk.try_into().unwrap();
  data.copy_from_slice(&q4k_packed_gpu(q));
  pack_q4k_q5k_scales(q[..16].try_into().unwrap(), scale, 15.0, true)
}

fn pack_q5_k(blk: &[u8], data: &mut [u8], scale: &mut [u8]) -> bool {
  let q: &[u8; 176] = blk.try_into().unwrap();
  data.copy_from_slice(&q5k_packed_gpu(q));
  pack_q4k_q5k_scales(q[..16].try_into().unwrap(), scale, 31.0, false)
}

fn pack_q6_k(blk: &[u8], data: &mut [u8], scale: &mut [u8]) -> bool {
  let q: &[u8; 210] = blk.try_into().unwrap();
  data.copy_from_slice(&q6k_packed_gpu(q));
  let sc = q6k_scales(q);
  scale.copy_from_slice(&sc);
  let d = f16_le(sc[0], sc[1]);
  let max_sc = sc[2..18].iter().map(|&b| (b as i8).unsigned_abs()).max().unwrap_or(0);
  f32_fits_f16(d) && f32_fits_f16(d.abs() * f32::from(max_sc) * 32.0)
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

      #[cfg(test)]
      pub(super) const fn wtype(self) -> f64 {
        self as u8 as f64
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

      /// C++ constant name generated for MSL sources (`WTYPE_F32`, `WTYPE_Q8_0`, ...).
      pub(super) const fn msl_const(self) -> &'static str {
        match self {
          Self::F32 => "WTYPE_F32",
          Self::F16 => "WTYPE_F16",
          Self::Q8_0 => "WTYPE_Q8_0",
          $(Self::$variant => concat!("WTYPE_", stringify!($variant)),)*
        }
      }

      /// Whether this format is a 256-weight K-quant (`Q4_K`, `Q5_K`, or `Q6_K`).
      pub(super) const fn is_kquant(self) -> bool {
        matches!(self, Self::Q4_K | Self::Q5_K | Self::Q6_K)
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
  Q4_K = 7, Q4_K, "gemm_q4_k", 128, 20, pack_q4_k;
  Q6_K = 8, Q6_K, "gemm_q6_k", 192, 20, pack_q6_k;
  Q5_K = 9, Q5_K, "gemm_q5_k", 160, 20, pack_q5_k;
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

  #[test]
  fn packed_formats_flag_values_outside_f16() {
    let mut data = [0u8; MAX_DATA_BYTES];
    let mut scale = [0u8; MAX_SCALE_BYTES];
    let mut check = |spec: FormatSpec, blk: &[u8]| {
      (spec.pack)(blk, &mut data[..spec.data_bytes], &mut scale[..spec.scale_bytes])
    };

    // Q4_0: max |code - 8| = 8; 8188 * 8 = 65504.
    let mut b = [0u8; 18];
    b[..2].copy_from_slice(&f16::from_f32(8188.0).to_le_bytes());
    assert!(check(Q4_0, &b));
    b[..2].copy_from_slice(&f16::from_f32(8192.0).to_le_bytes());
    assert!(!check(Q4_0, &b));

    // Q4_1: endpoints m and 15*s + m.
    let mut b = [0u8; 20];
    b[..2].copy_from_slice(&f16::from_f32(4000.0).to_le_bytes());
    b[2..4].copy_from_slice(&f16::from_f32(5504.0).to_le_bytes());
    assert!(check(Q4_1, &b));
    b[..2].copy_from_slice(&f16::from_f32(4096.0).to_le_bytes());
    assert!(!check(Q4_1, &b));
    b[..2].copy_from_slice(&f16::INFINITY.to_le_bytes());
    b[2..4].copy_from_slice(&f16::from_f32(0.0).to_le_bytes());
    assert!(!check(Q4_1, &b));

    // Q5_0: max |code - 16| = 16; 4094 * 16 = 65504.
    let mut b = [0u8; 22];
    b[..2].copy_from_slice(&f16::from_f32(4094.0).to_le_bytes());
    assert!(check(Q5_0, &b));
    b[..2].copy_from_slice(&f16::from_f32(4096.0).to_le_bytes());
    assert!(!check(Q5_0, &b));

    // Q5_1: endpoints m and 31*s + m.
    let mut b = [0u8; 24];
    b[..2].copy_from_slice(&f16::from_f32(2048.0).to_le_bytes());
    b[2..4].copy_from_slice(&f16::from_f32(0.0).to_le_bytes());
    assert!(check(Q5_1, &b));
    b[..2].copy_from_slice(&f16::from_f32(2116.0).to_le_bytes());
    assert!(!check(Q5_1, &b));

    // Q4_K: 15*d - m per group.
    let mut b = [0u8; 144];
    b[..2].copy_from_slice(&f16::from_f32(100.0).to_le_bytes());
    b[4] = 10;
    assert!(check(Q4_K, &b));
    b[..2].copy_from_slice(&f16::from_f32(500.0).to_le_bytes());
    assert!(!check(Q4_K, &b));

    // Q5_K: 31*(d*sc) - dmin*mn per group.
    let b = crate::gguf::q5k_block(1.0, 0.5, &[10; 8], &[1; 8], &[0; 256]);
    assert!(check(Q5_K, &b));
    let b = crate::gguf::q5k_block(40.0, 0.0, &[63; 8], &[0; 8], &[0; 256]);
    assert!(!check(Q5_K, &b));
    let b = crate::gguf::q5k_block(f32::INFINITY, 0.0, &[0; 8], &[0; 8], &[0; 256]);
    assert!(!check(Q5_K, &b));

    // Q6_K: max |code| = 32; d=17, sc=127 -> 69088 > 65504.
    let mut b = [0u8; 210];
    b[192] = 127;
    b[208..210].copy_from_slice(&f16::from_f32(16.0).to_le_bytes());
    assert!(check(Q6_K, &b));
    b[208..210].copy_from_slice(&f16::from_f32(17.0).to_le_bytes());
    assert!(!check(Q6_K, &b));
    b[192] = (-128i8) as u8;
    b[208..210].copy_from_slice(&f16::from_f32(16.0).to_le_bytes());
    assert!(!check(Q6_K, &b));
    b[208..210].copy_from_slice(&f16::NAN.to_le_bytes());
    assert!(!check(Q6_K, &b));
  }

  #[test]
  fn kquant_packed_gpu_round_trips_every_code() {
    // Q4_K: 128 B interleaved nibbles + 20 B scale record.
    let q4_codes: [u8; 256] = std::array::from_fn(|i| ((i * 7 + 3) % 16) as u8);
    let mut q4 = [0u8; 144];
    for j in (0..256).step_by(64) {
      for l in 0..32 {
        q4[16 + j / 2 + l] = q4_codes[j + l] | (q4_codes[j + l + 32] << 4);
      }
    }
    let p4 = q4k_packed_gpu(&q4);
    for local in (0..256).step_by(8) {
      let word = u32::from_le_bytes(p4[local / 2..local / 2 + 4].try_into().unwrap());
      let lo = (word & 0x0f0f_0f0f).to_le_bytes();
      let hi = ((word >> 4) & 0x0f0f_0f0f).to_le_bytes();
      assert_eq!(
        [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]],
        q4_codes[local..local + 8]
      );
    }

    // Q5_K: 128 B interleaved nibbles + 32 B high bits.
    let q5_codes: [u8; 256] = std::array::from_fn(|i| ((i * 11 + 5) % 32) as u8);
    let q5 = crate::gguf::q5k_block(1.0, 0.5, &[1; 8], &[1; 8], &q5_codes);
    let p5 = q5k_packed_gpu(&q5);
    for local in (0..256).step_by(16) {
      let bw = (local / 256) * 160;
      let q = bw + (local / 8) * 4;
      let w0 = u32::from_le_bytes(p5[q..q + 4].try_into().unwrap());
      let w1 = u32::from_le_bytes(p5[q + 4..q + 8].try_into().unwrap());
      let qh_off = bw + 128 + (local / 32) * 4;
      let qh = u32::from_le_bytes(p5[qh_off..qh_off + 4].try_into().unwrap()) >> ((local / 4) & 4);
      let c0 = ((w0 & 0x0f0f_0f0f) | ((qh & 0x0101_0101) << 4)).to_le_bytes();
      let c1 = (((w0 >> 4) & 0x0f0f_0f0f) | ((qh & 0x0202_0202) << 3)).to_le_bytes();
      let c2 = ((w1 & 0x0f0f_0f0f) | ((qh & 0x0404_0404) << 2)).to_le_bytes();
      let c3 = (((w1 >> 4) & 0x0f0f_0f0f) | ((qh & 0x0808_0808) << 1)).to_le_bytes();
      let got = [c0, c1, c2, c3].concat();
      assert_eq!(got.as_slice(), &q5_codes[local..local + 16]);
    }

    // Q6_K: 128 B interleaved nibbles + 64 B high 2-bit crumbs (code + 32).
    let q6_codes: [i8; 256] = std::array::from_fn(|i| ((i * 5 + 1) % 64) as i8 - 32);
    let mut q6 = [0u8; 210];
    for ip in 0..2 {
      for il in 0..32 {
        let at = 128 * ip + il;
        let c = |i: usize| (q6_codes[i] as i16 + 32) as u8;
        let (c0, c32, c64, c96) = (c(at), c(at + 32), c(at + 64), c(at + 96));
        q6[64 * ip + il] = (c0 & 0x0f) | ((c64 & 0x0f) << 4);
        q6[64 * ip + 32 + il] = (c32 & 0x0f) | ((c96 & 0x0f) << 4);
        q6[128 + 32 * ip + il] =
          (c0 >> 4) | ((c32 >> 4) << 2) | ((c64 >> 4) << 4) | ((c96 >> 4) << 6);
      }
    }
    let p6 = q6k_packed_gpu(&q6);
    for local in (0..256).step_by(16) {
      let q = (local / 8) * 4;
      let w0 = u32::from_le_bytes(p6[q..q + 4].try_into().unwrap());
      let w1 = u32::from_le_bytes(p6[q + 4..q + 8].try_into().unwrap());
      let qh_off = 128 + (local / 16) * 4;
      let qh = u32::from_le_bytes(p6[qh_off..qh_off + 4].try_into().unwrap());
      let c0 = ((w0 & 0x0f0f_0f0f) | ((qh << 4) & 0x3030_3030)).to_le_bytes();
      let c1 = (((w0 >> 4) & 0x0f0f_0f0f) | ((qh << 2) & 0x3030_3030)).to_le_bytes();
      let c2 = ((w1 & 0x0f0f_0f0f) | (qh & 0x3030_3030)).to_le_bytes();
      let c3 = (((w1 >> 4) & 0x0f0f_0f0f) | ((qh >> 2) & 0x3030_3030)).to_le_bytes();
      let got: Vec<i8> = [c0, c1, c2, c3].concat().into_iter().map(|b| b as i8 - 32).collect();
      assert_eq!(got.as_slice(), &q6_codes[local..local + 16]);
    }
  }
}
