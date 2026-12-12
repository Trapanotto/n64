//! Constant tables: dither matrices, Z compression and the reciprocal table
//! used by the perspective divider.

/// 4x4 "magic square" ordered dither (values 0..7), indexed [y & 3][x & 3].
pub(crate) const MAGIC_SQUARE: [[u8; 4]; 4] = [[0, 6, 1, 7], [4, 2, 5, 3], [1, 7, 0, 6], [5, 3, 4, 2]];

/// 4x4 Bayer ordered dither (values 0..7), indexed [y & 3][x & 3].
pub(crate) const BAYER: [[u8; 4]; 4] = [[0, 4, 1, 5], [4, 0, 5, 1], [3, 7, 2, 6], [7, 3, 6, 2]];

/// Z decompression: per exponent (shift, base).
pub(crate) const Z_DECOMP: [(u32, u32); 8] = [
    (6, 0x00000),
    (5, 0x20000),
    (4, 0x30000),
    (3, 0x38000),
    (2, 0x3C000),
    (1, 0x3E000),
    (0, 0x3F000),
    (0, 0x3F800),
];

/// Compress an 18-bit Z value into the 14-bit floating point format
/// (3-bit exponent = number of leading ones, 11-bit mantissa).
#[inline]
pub(crate) fn z_compress(z: u32) -> u32 {
    let z = z & 0x3FFFF;
    let exp = ((z << 14).leading_ones()).min(7);
    let shift = Z_DECOMP[exp as usize].0;
    (exp << 11) | ((z >> shift) & 0x7FF)
}

/// Decompress a 14-bit Z value into 18 bits.
#[inline]
pub(crate) fn z_decompress(c: u32) -> u32 {
    let (shift, base) = Z_DECOMP[((c >> 11) & 7) as usize];
    ((c & 0x7FF) << shift) + base
}

/// Encode a per-pixel delta Z (integer Z units) into the 4-bit log2 form
/// stored in the Z buffer (rounded up to the next power of two).
#[inline]
pub(crate) fn dz_compress(dz: u32) -> u32 {
    let dz = dz & 0xFFFF;
    if dz <= 1 {
        0
    } else {
        (32 - (dz - 1).leading_zeros()).min(15)
    }
}

/// Reciprocal table for the perspective divider: entry i = 2^29 / (0x4000 +
/// i * 0x100), for normalised W in [0x4000, 0x8000). Linear interpolation
/// between entries uses the low 8 bits of the normalised W.
pub(crate) const RCP: [u32; 65] = build_rcp();

const fn build_rcp() -> [u32; 65] {
    let mut t = [0u32; 65];
    let mut i = 0;
    while i < 65 {
        t[i] = ((1u64 << 29) / (0x4000 + i as u64 * 0x100)) as u32;
        i += 1;
    }
    t
}

/// Perspective divide of the 16-bit integer parts of S/W and T/W by W using
/// the normalisation + table approach. Returns s10.5 texture coordinates,
/// saturated to 16-bit signed.
#[inline]
pub(crate) fn persp_divide(s: i32, t: i32, w: i32) -> (i32, i32) {
    let ss = (s >> 16) as i16 as i64;
    let st = (t >> 16) as i16 as i64;
    let sw = (w >> 16) as i16 as i32;
    if sw <= 0 {
        // Overflow: hardware saturates.
        let sat = |v: i64| if v < 0 { -0x8000 } else { 0x7FFF };
        return (sat(ss), sat(st));
    }
    let shift = (sw as u32).leading_zeros() - 17; // bring bit 14 to the top
    let norm = (sw as u32) << shift; // 0x4000..=0x7FFF
    let idx = ((norm - 0x4000) >> 8) as usize;
    let frac = (norm & 0xFF) as i64;
    let a = RCP[idx] as i64;
    let b = RCP[idx + 1] as i64;
    let rcp = a - (((a - b) * frac) >> 8);
    let sh = 14 - shift;
    let s_out = (ss * rcp) >> sh;
    let t_out = (st * rcp) >> sh;
    (s_out.clamp(-0x8000, 0x7FFF) as i32, t_out.clamp(-0x8000, 0x7FFF) as i32)
}

#[cfg(test)]
mod t {
    use super::*;
    #[test]
    fn z_roundtrip() {
        for z in [0u32, 1, 0x1FFFF, 0x20000, 0x30000, 0x3F7FF, 0x3F800, 0x3FFFF] {
            let c = z_compress(z);
            let d = z_decompress(c);
            assert!(d <= z && z - d < 64, "z={z:x} c={c:x} d={d:x}");
        }
        assert_eq!(z_compress(0x3FFFF), 0x3FFF);
    }
    #[test]
    fn persp_identity() {
        let (s, t) = persp_divide(100 << 16, -50 << 16, 0x7FFF << 16);
        assert!((s - 100).abs() <= 1 && (t + 50).abs() <= 1, "{s} {t}");
        let (s, _) = persp_divide(100 << 16, 0, 0x4000 << 16);
        assert_eq!(s, 200);
    }
}
