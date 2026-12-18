//! Minimal 8 x 16-bit lane vector for the vector unit's hot paths.
//!
//! Backed by SSE2 on x86_64 (always available), by simd128 on wasm32 when
//! that target feature is enabled, and by plain arrays elsewhere. All
//! operations are exact integer lane operations, so every backend gives
//! bit-identical results. Masks are lanes of all ones (true) or zero.

#![allow(dead_code)]

use crate::vu::VReg;

#[cfg(target_arch = "x86_64")]
mod imp {
    use super::VReg;
    use core::arch::x86_64::*;

    #[derive(Clone, Copy)]
    pub struct V(__m128i);

    // SAFETY (all blocks below): SSE2 is part of the x86_64 baseline, and
    // the loads/stores access exactly the 16 bytes of a `VReg`.
    impl V {
        #[inline(always)]
        pub fn load(a: &VReg) -> V {
            unsafe { V(_mm_loadu_si128(a.as_ptr() as *const __m128i)) }
        }
        #[inline(always)]
        pub fn store(self, a: &mut VReg) {
            unsafe { _mm_storeu_si128(a.as_mut_ptr() as *mut __m128i, self.0) }
        }
        #[inline(always)]
        pub fn splat(v: u16) -> V {
            unsafe { V(_mm_set1_epi16(v as i16)) }
        }
        #[inline(always)]
        pub fn zero() -> V {
            unsafe { V(_mm_setzero_si128()) }
        }
        #[inline(always)]
        pub fn add(self, o: V) -> V {
            unsafe { V(_mm_add_epi16(self.0, o.0)) }
        }
        #[inline(always)]
        pub fn sub(self, o: V) -> V {
            unsafe { V(_mm_sub_epi16(self.0, o.0)) }
        }
        #[inline(always)]
        pub fn mullo(self, o: V) -> V {
            unsafe { V(_mm_mullo_epi16(self.0, o.0)) }
        }
        #[inline(always)]
        pub fn mulhs(self, o: V) -> V {
            unsafe { V(_mm_mulhi_epi16(self.0, o.0)) }
        }
        #[inline(always)]
        pub fn mulhu(self, o: V) -> V {
            unsafe { V(_mm_mulhi_epu16(self.0, o.0)) }
        }
        #[inline(always)]
        pub fn and(self, o: V) -> V {
            unsafe { V(_mm_and_si128(self.0, o.0)) }
        }
        #[inline(always)]
        pub fn or(self, o: V) -> V {
            unsafe { V(_mm_or_si128(self.0, o.0)) }
        }
        #[inline(always)]
        pub fn xor(self, o: V) -> V {
            unsafe { V(_mm_xor_si128(self.0, o.0)) }
        }
        /// `self & !o`
        #[inline(always)]
        pub fn andnot(self, o: V) -> V {
            unsafe { V(_mm_andnot_si128(o.0, self.0)) }
        }
        #[inline(always)]
        pub fn eq(self, o: V) -> V {
            unsafe { V(_mm_cmpeq_epi16(self.0, o.0)) }
        }
        /// Signed `self < o`.
        #[inline(always)]
        pub fn lt_s(self, o: V) -> V {
            unsafe { V(_mm_cmplt_epi16(self.0, o.0)) }
        }
        /// Signed `self > o`.
        #[inline(always)]
        pub fn gt_s(self, o: V) -> V {
            unsafe { V(_mm_cmpgt_epi16(self.0, o.0)) }
        }
        /// Unsigned `self < o`.
        #[inline(always)]
        pub fn lt_u(self, o: V) -> V {
            unsafe {
                let b = _mm_set1_epi16(i16::MIN);
                V(_mm_cmplt_epi16(_mm_xor_si128(self.0, b), _mm_xor_si128(o.0, b)))
            }
        }
        /// Each lane's sign bit replicated (arithmetic shift right by 15).
        #[inline(always)]
        pub fn sign(self) -> V {
            unsafe { V(_mm_srai_epi16::<15>(self.0)) }
        }
        #[inline(always)]
        pub fn shl1(self) -> V {
            unsafe { V(_mm_slli_epi16::<1>(self.0)) }
        }
        #[inline(always)]
        pub fn shr15(self) -> V {
            unsafe { V(_mm_srli_epi16::<15>(self.0)) }
        }
        /// Logical shift right by 1.
        #[inline(always)]
        pub fn shr1(self) -> V {
            unsafe { V(_mm_srli_epi16::<1>(self.0)) }
        }
        /// Signed saturating add.
        #[inline(always)]
        pub fn adds(self, o: V) -> V {
            unsafe { V(_mm_adds_epi16(self.0, o.0)) }
        }
        /// Signed saturating subtract.
        #[inline(always)]
        pub fn subs(self, o: V) -> V {
            unsafe { V(_mm_subs_epi16(self.0, o.0)) }
        }
        /// Bit i = sign bit of lane i (lanes are masks).
        #[inline(always)]
        pub fn bitmask(self) -> u8 {
            unsafe { _mm_movemask_epi8(_mm_packs_epi16(self.0, _mm_setzero_si128())) as u8 }
        }
        /// Swap the two bytes of every lane.
        #[inline(always)]
        pub fn bswap(self) -> V {
            unsafe { V(_mm_or_si128(_mm_slli_epi16::<8>(self.0), _mm_srli_epi16::<8>(self.0))) }
        }
        /// 16 bytes as they are in memory (lane i = bytes 2i, 2i+1 little-endian).
        #[inline(always)]
        pub fn load_bytes(b: &[u8; 16]) -> V {
            unsafe { V(_mm_loadu_si128(b.as_ptr() as *const __m128i)) }
        }
        #[inline(always)]
        pub fn store_bytes(self, b: &mut [u8; 16]) {
            unsafe { _mm_storeu_si128(b.as_mut_ptr() as *mut __m128i, self.0) }
        }
        /// 8 bytes into lanes 0..4 (little-endian), lanes 4..8 zero.
        #[inline(always)]
        pub fn load_bytes8(b: &[u8; 8]) -> V {
            unsafe { V(_mm_loadl_epi64(b.as_ptr() as *const __m128i)) }
        }
        /// Lanes 0..4 as 8 bytes.
        #[inline(always)]
        pub fn store_bytes8(self, b: &mut [u8; 8]) {
            unsafe { _mm_storel_epi64(b.as_mut_ptr() as *mut __m128i, self.0) }
        }
        /// Lanes 0..4 from `lo` (its lanes 0..4), lanes 4..8 from self.
        #[inline(always)]
        pub fn with_lo64(self, lo: V) -> V {
            unsafe { V(_mm_castpd_si128(_mm_move_sd(_mm_castsi128_pd(self.0), _mm_castsi128_pd(lo.0)))) }
        }
        /// Lanes 0..4 from self, lanes 4..8 from `hi` (its lanes 0..4).
        #[inline(always)]
        pub fn with_hi64(self, hi: V) -> V {
            unsafe { V(_mm_unpacklo_epi64(self.0, hi.0)) }
        }
        /// Lanes 4..8 moved to lanes 0..4.
        #[inline(always)]
        pub fn hi64(self) -> V {
            unsafe { V(_mm_unpackhi_epi64(self.0, self.0)) }
        }
        /// Lane i = byte i of self (bytes 0..8) shifted left by 8.
        #[inline(always)]
        pub fn bytes_lo_shl8(self) -> V {
            unsafe { V(_mm_unpacklo_epi8(_mm_setzero_si128(), self.0)) }
        }
        /// Element selection of the `e` field for e = 2..=7 (quarters /
        /// halves, see `vu::SHUFFLE`); other values: unchanged.
        #[inline(always)]
        pub fn shuffle_e(self, e: usize) -> V {
            unsafe {
                let x = self.0;
                V(match e {
                    2 => _mm_shufflehi_epi16::<0xA0>(_mm_shufflelo_epi16::<0xA0>(x)),
                    3 => _mm_shufflehi_epi16::<0xF5>(_mm_shufflelo_epi16::<0xF5>(x)),
                    4 => _mm_shufflehi_epi16::<0x00>(_mm_shufflelo_epi16::<0x00>(x)),
                    5 => _mm_shufflehi_epi16::<0x55>(_mm_shufflelo_epi16::<0x55>(x)),
                    6 => _mm_shufflehi_epi16::<0xAA>(_mm_shufflelo_epi16::<0xAA>(x)),
                    7 => _mm_shufflehi_epi16::<0xFF>(_mm_shufflelo_epi16::<0xFF>(x)),
                    _ => x,
                })
            }
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod imp {
    use super::VReg;
    use core::arch::wasm32::*;

    #[derive(Clone, Copy)]
    pub struct V(v128);

    impl V {
        #[inline(always)]
        pub fn load(a: &VReg) -> V {
            // SAFETY: reads exactly the 16 bytes of `a` (unaligned load).
            unsafe { V(v128_load(a.as_ptr() as *const v128)) }
        }
        #[inline(always)]
        pub fn store(self, a: &mut VReg) {
            // SAFETY: writes exactly the 16 bytes of `a` (unaligned store).
            unsafe { v128_store(a.as_mut_ptr() as *mut v128, self.0) }
        }
        #[inline(always)]
        pub fn splat(v: u16) -> V {
            V(u16x8_splat(v))
        }
        #[inline(always)]
        pub fn zero() -> V {
            V(u16x8_splat(0))
        }
        #[inline(always)]
        pub fn add(self, o: V) -> V {
            V(i16x8_add(self.0, o.0))
        }
        #[inline(always)]
        pub fn sub(self, o: V) -> V {
            V(i16x8_sub(self.0, o.0))
        }
        #[inline(always)]
        pub fn mullo(self, o: V) -> V {
            V(i16x8_mul(self.0, o.0))
        }
        #[inline(always)]
        pub fn mulhs(self, o: V) -> V {
            let lo = i32x4_extmul_low_i16x8(self.0, o.0);
            let hi = i32x4_extmul_high_i16x8(self.0, o.0);
            V(i16x8_shuffle::<1, 3, 5, 7, 9, 11, 13, 15>(lo, hi))
        }
        #[inline(always)]
        pub fn mulhu(self, o: V) -> V {
            let lo = u32x4_extmul_low_u16x8(self.0, o.0);
            let hi = u32x4_extmul_high_u16x8(self.0, o.0);
            V(i16x8_shuffle::<1, 3, 5, 7, 9, 11, 13, 15>(lo, hi))
        }
        #[inline(always)]
        pub fn and(self, o: V) -> V {
            V(v128_and(self.0, o.0))
        }
        #[inline(always)]
        pub fn or(self, o: V) -> V {
            V(v128_or(self.0, o.0))
        }
        #[inline(always)]
        pub fn xor(self, o: V) -> V {
            V(v128_xor(self.0, o.0))
        }
        /// `self & !o`
        #[inline(always)]
        pub fn andnot(self, o: V) -> V {
            V(v128_andnot(self.0, o.0))
        }
        #[inline(always)]
        pub fn eq(self, o: V) -> V {
            V(i16x8_eq(self.0, o.0))
        }
        #[inline(always)]
        pub fn lt_s(self, o: V) -> V {
            V(i16x8_lt(self.0, o.0))
        }
        #[inline(always)]
        pub fn gt_s(self, o: V) -> V {
            V(i16x8_gt(self.0, o.0))
        }
        #[inline(always)]
        pub fn lt_u(self, o: V) -> V {
            V(u16x8_lt(self.0, o.0))
        }
        #[inline(always)]
        pub fn sign(self) -> V {
            V(i16x8_shr(self.0, 15))
        }
        #[inline(always)]
        pub fn shl1(self) -> V {
            V(i16x8_shl(self.0, 1))
        }
        #[inline(always)]
        pub fn shr15(self) -> V {
            V(u16x8_shr(self.0, 15))
        }
        #[inline(always)]
        pub fn shr1(self) -> V {
            V(u16x8_shr(self.0, 1))
        }
        #[inline(always)]
        pub fn adds(self, o: V) -> V {
            V(i16x8_add_sat(self.0, o.0))
        }
        #[inline(always)]
        pub fn subs(self, o: V) -> V {
            V(i16x8_sub_sat(self.0, o.0))
        }
        #[inline(always)]
        pub fn bitmask(self) -> u8 {
            i16x8_bitmask(self.0)
        }
        #[inline(always)]
        pub fn bswap(self) -> V {
            V(v128_or(i16x8_shl(self.0, 8), u16x8_shr(self.0, 8)))
        }
        #[inline(always)]
        pub fn load_bytes(b: &[u8; 16]) -> V {
            // SAFETY: reads exactly the 16 bytes of `b` (unaligned load).
            unsafe { V(v128_load(b.as_ptr() as *const v128)) }
        }
        #[inline(always)]
        pub fn store_bytes(self, b: &mut [u8; 16]) {
            // SAFETY: writes exactly the 16 bytes of `b` (unaligned store).
            unsafe { v128_store(b.as_mut_ptr() as *mut v128, self.0) }
        }
        #[inline(always)]
        pub fn load_bytes8(b: &[u8; 8]) -> V {
            // SAFETY: reads exactly the 8 bytes of `b`.
            unsafe { V(v128_load64_zero(b.as_ptr() as *const u64)) }
        }
        #[inline(always)]
        pub fn store_bytes8(self, b: &mut [u8; 8]) {
            // SAFETY: writes exactly the 8 bytes of `b`.
            unsafe { v128_store64_lane::<0>(self.0, b.as_mut_ptr() as *mut u64) }
        }
        #[inline(always)]
        pub fn with_lo64(self, lo: V) -> V {
            V(i64x2_shuffle::<2, 1>(self.0, lo.0))
        }
        #[inline(always)]
        pub fn with_hi64(self, hi: V) -> V {
            V(i64x2_shuffle::<0, 2>(self.0, hi.0))
        }
        #[inline(always)]
        pub fn hi64(self) -> V {
            V(i64x2_shuffle::<1, 1>(self.0, self.0))
        }
        #[inline(always)]
        pub fn bytes_lo_shl8(self) -> V {
            V(i16x8_shl(u16x8_extend_low_u8x16(self.0), 8))
        }
        #[inline(always)]
        pub fn shuffle_e(self, e: usize) -> V {
            let x = self.0;
            V(match e {
                2 => i16x8_shuffle::<0, 0, 2, 2, 4, 4, 6, 6>(x, x),
                3 => i16x8_shuffle::<1, 1, 3, 3, 5, 5, 7, 7>(x, x),
                4 => i16x8_shuffle::<0, 0, 0, 0, 4, 4, 4, 4>(x, x),
                5 => i16x8_shuffle::<1, 1, 1, 1, 5, 5, 5, 5>(x, x),
                6 => i16x8_shuffle::<2, 2, 2, 2, 6, 6, 6, 6>(x, x),
                7 => i16x8_shuffle::<3, 3, 3, 3, 7, 7, 7, 7>(x, x),
                _ => x,
            })
        }
    }
}

#[cfg(not(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128"))))]
mod imp {
    use super::VReg;

    #[derive(Clone, Copy)]
    pub struct V([u16; 8]);

    #[inline(always)]
    fn map2(a: V, b: V, f: impl Fn(u16, u16) -> u16) -> V {
        V(std::array::from_fn(|i| f(a.0[i], b.0[i])))
    }
    #[inline(always)]
    fn mask(b: bool) -> u16 {
        if b {
            0xFFFF
        } else {
            0
        }
    }

    impl V {
        #[inline(always)]
        pub fn load(a: &VReg) -> V {
            V(*a)
        }
        #[inline(always)]
        pub fn store(self, a: &mut VReg) {
            *a = self.0;
        }
        #[inline(always)]
        pub fn splat(v: u16) -> V {
            V([v; 8])
        }
        #[inline(always)]
        pub fn zero() -> V {
            V([0; 8])
        }
        #[inline(always)]
        pub fn add(self, o: V) -> V {
            map2(self, o, u16::wrapping_add)
        }
        #[inline(always)]
        pub fn sub(self, o: V) -> V {
            map2(self, o, u16::wrapping_sub)
        }
        #[inline(always)]
        pub fn mullo(self, o: V) -> V {
            map2(self, o, u16::wrapping_mul)
        }
        #[inline(always)]
        pub fn mulhs(self, o: V) -> V {
            map2(self, o, |a, b| (((a as i16 as i32) * (b as i16 as i32)) >> 16) as u16)
        }
        #[inline(always)]
        pub fn mulhu(self, o: V) -> V {
            map2(self, o, |a, b| ((a as u32 * b as u32) >> 16) as u16)
        }
        #[inline(always)]
        pub fn and(self, o: V) -> V {
            map2(self, o, |a, b| a & b)
        }
        #[inline(always)]
        pub fn or(self, o: V) -> V {
            map2(self, o, |a, b| a | b)
        }
        #[inline(always)]
        pub fn xor(self, o: V) -> V {
            map2(self, o, |a, b| a ^ b)
        }
        /// `self & !o`
        #[inline(always)]
        pub fn andnot(self, o: V) -> V {
            map2(self, o, |a, b| a & !b)
        }
        #[inline(always)]
        pub fn eq(self, o: V) -> V {
            map2(self, o, |a, b| mask(a == b))
        }
        #[inline(always)]
        pub fn lt_s(self, o: V) -> V {
            map2(self, o, |a, b| mask((a as i16) < (b as i16)))
        }
        #[inline(always)]
        pub fn gt_s(self, o: V) -> V {
            map2(self, o, |a, b| mask((a as i16) > (b as i16)))
        }
        #[inline(always)]
        pub fn lt_u(self, o: V) -> V {
            map2(self, o, |a, b| mask(a < b))
        }
        #[inline(always)]
        pub fn sign(self) -> V {
            V(self.0.map(|a| ((a as i16) >> 15) as u16))
        }
        #[inline(always)]
        pub fn shl1(self) -> V {
            V(self.0.map(|a| a << 1))
        }
        #[inline(always)]
        pub fn shr15(self) -> V {
            V(self.0.map(|a| a >> 15))
        }
        #[inline(always)]
        pub fn shr1(self) -> V {
            V(self.0.map(|a| a >> 1))
        }
        #[inline(always)]
        pub fn adds(self, o: V) -> V {
            map2(self, o, |a, b| (a as i16).saturating_add(b as i16) as u16)
        }
        #[inline(always)]
        pub fn subs(self, o: V) -> V {
            map2(self, o, |a, b| (a as i16).saturating_sub(b as i16) as u16)
        }
        #[inline(always)]
        pub fn bitmask(self) -> u8 {
            (0..8).fold(0u8, |m, i| m | (((self.0[i] >> 15) as u8) << i))
        }
        #[inline(always)]
        pub fn bswap(self) -> V {
            V(self.0.map(u16::swap_bytes))
        }
        #[inline(always)]
        pub fn load_bytes(b: &[u8; 16]) -> V {
            V(std::array::from_fn(|i| u16::from_le_bytes([b[2 * i], b[2 * i + 1]])))
        }
        #[inline(always)]
        pub fn store_bytes(self, b: &mut [u8; 16]) {
            for i in 0..8 {
                b[2 * i..2 * i + 2].copy_from_slice(&self.0[i].to_le_bytes());
            }
        }
        #[inline(always)]
        pub fn load_bytes8(b: &[u8; 8]) -> V {
            V(std::array::from_fn(|i| if i < 4 { u16::from_le_bytes([b[2 * i], b[2 * i + 1]]) } else { 0 }))
        }
        #[inline(always)]
        pub fn store_bytes8(self, b: &mut [u8; 8]) {
            for i in 0..4 {
                b[2 * i..2 * i + 2].copy_from_slice(&self.0[i].to_le_bytes());
            }
        }
        #[inline(always)]
        pub fn with_lo64(self, lo: V) -> V {
            V(std::array::from_fn(|i| if i < 4 { lo.0[i] } else { self.0[i] }))
        }
        #[inline(always)]
        pub fn with_hi64(self, hi: V) -> V {
            V(std::array::from_fn(|i| if i < 4 { self.0[i] } else { hi.0[i - 4] }))
        }
        #[inline(always)]
        pub fn hi64(self) -> V {
            V(std::array::from_fn(|i| self.0[4 + (i & 3)]))
        }
        #[inline(always)]
        pub fn bytes_lo_shl8(self) -> V {
            let mut b = [0u8; 16];
            self.store_bytes(&mut b);
            V(std::array::from_fn(|i| (b[i] as u16) << 8))
        }
        #[inline(always)]
        pub fn shuffle_e(self, e: usize) -> V {
            if (2..8).contains(&e) {
                V(std::array::from_fn(|i| self.0[crate::vu::SHUFFLE[e][i] as usize]))
            } else {
                self
            }
        }
    }
}

pub use imp::V;

impl V {
    /// All lanes set.
    #[inline(always)]
    pub fn ones() -> V {
        V::splat(0xFFFF)
    }
    #[inline(always)]
    pub fn not(self) -> V {
        self.xor(V::ones())
    }
    /// Lane masks from the low 8 bits of `bits` (bit i -> lane i).
    #[inline(always)]
    pub fn from_bits(bits: u16) -> V {
        let sel = V::load(&[1, 2, 4, 8, 16, 32, 64, 128]);
        V::splat(bits).and(sel).eq(sel)
    }
    /// `self` with lane `i` (0..8) replaced by `v`.
    #[inline(always)]
    pub fn with_lane(self, i: usize, v: u16) -> V {
        let m = V::load(&[0, 1, 2, 3, 4, 5, 6, 7]).eq(V::splat(i as u16));
        V::select(m, V::splat(v), self)
    }
    /// `mask ? a : b` per lane.
    #[inline(always)]
    pub fn select(mask: V, a: V, b: V) -> V {
        a.and(mask).or(b.andnot(mask))
    }
    #[inline(always)]
    pub fn to_array(self) -> VReg {
        let mut r = [0u16; 8];
        self.store(&mut r);
        r
    }
}

#[cfg(test)]
mod tests {
    use super::V;

    /// Compare every SIMD op against its scalar definition on a spread of
    /// edge values.
    #[test]
    fn ops_match_scalar() {
        let vals: [u16; 16] =
            [0, 1, 2, 0x7FFF, 0x8000, 0x8001, 0xFFFF, 0xFFFE, 0x1234, 0xEDCB, 0x4000, 0xC000, 0x00FF, 0xFF00, 0x7FFE, 3];
        for k in 0..16 {
            let a: [u16; 8] = std::array::from_fn(|i| vals[(i + k) % 16]);
            let b: [u16; 8] = std::array::from_fn(|i| vals[(i * 3 + k * 5 + 1) % 16]);
            let (va, vb) = (V::load(&a), V::load(&b));
            let m = |b: bool| if b { 0xFFFFu16 } else { 0 };
            for i in 0..8 {
                let (x, y) = (a[i], b[i]);
                assert_eq!(va.add(vb).to_array()[i], x.wrapping_add(y));
                assert_eq!(va.sub(vb).to_array()[i], x.wrapping_sub(y));
                assert_eq!(va.mullo(vb).to_array()[i], x.wrapping_mul(y));
                assert_eq!(va.mulhs(vb).to_array()[i], (((x as i16 as i32) * (y as i16 as i32)) >> 16) as u16);
                assert_eq!(va.mulhu(vb).to_array()[i], ((x as u32 * y as u32) >> 16) as u16);
                assert_eq!(va.andnot(vb).to_array()[i], x & !y);
                assert_eq!(va.eq(vb).to_array()[i], m(x == y));
                assert_eq!(va.lt_s(vb).to_array()[i], m((x as i16) < (y as i16)));
                assert_eq!(va.gt_s(vb).to_array()[i], m((x as i16) > (y as i16)));
                assert_eq!(va.lt_u(vb).to_array()[i], m(x < y));
                assert_eq!(va.sign().to_array()[i], ((x as i16) >> 15) as u16);
                assert_eq!(va.shl1().to_array()[i], x << 1);
                assert_eq!(va.shr15().to_array()[i], x >> 15);
                assert_eq!(V::select(va.lt_u(vb), va, vb).to_array()[i], x.min(y));
            }
        }
    }
}
