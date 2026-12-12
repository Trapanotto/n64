//! Reciprocal and inverse-square-root ROM tables of the RSP divide unit.
//!
//! The 512-entry tables are generated at compile time from the formulas that
//! reproduce the hardware ROM contents bit-exactly (same as ares).

/// VRCP/VRCPL ROM.
pub static RCP_TABLE: [u16; 512] = gen_rcp();
/// VRSQ/VRSQL ROM.
pub static RSQ_TABLE: [u16; 512] = gen_rsq();

const fn gen_rcp() -> [u16; 512] {
    let mut t = [0u16; 512];
    let mut i = 0;
    while i < 512 {
        let a = (i + 512) as u64;
        let b = (1u64 << 34) / a;
        let v = (b + 1) >> 8;
        // Values are 17-bit with an implicit leading one (stored as u16).
        // Entry 0 evaluates to 0x20000; the ROM holds 0xFFFF there.
        t[i] = if v >= 0x20000 { 0xFFFF } else { v as u16 };
        i += 1;
    }
    t
}

const fn gen_rsq() -> [u16; 512] {
    let mut t = [0u16; 512];
    let mut i = 0;
    while i < 512 {
        let a = ((i + 512) >> (i & 1)) as u64;
        // Reference formula: b = 1<<17; while a*(b+1)^2 < 1<<44 { b += 1 }.
        // Equivalent: c = smallest integer with a*c*c >= 1<<44, b = max(c-1, 1<<17).
        let target = 1u64 << 44;
        let mut lo = 1u64;
        let mut hi = 1u64 << 23;
        while lo < hi {
            let mid = (lo + hi) / 2;
            if a * mid * mid >= target {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        let mut b = lo - 1;
        if b < (1 << 17) {
            b = 1 << 17;
        }
        t[i] = (b >> 1) as u16;
        i += 1;
    }
    t
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_rom_entries() {
        assert_eq!(&RCP_TABLE[0..4], &[0xFFFF, 0xFF00, 0xFE01, 0xFD04]);
        assert_eq!(RCP_TABLE[256], 0x5555);
        // Odd entries (odd normalisation shift) start at 1.0.
        assert_eq!(RSQ_TABLE[1], 0xFFFF);
        assert_eq!(RSQ_TABLE[3], 0xFF00);
        // Even entries start at 1/sqrt(2).
        assert_eq!(RSQ_TABLE[0], 0x6A09);
    }

    #[test]
    fn rsq_matches_reference_loop() {
        for i in (0..512).step_by(37) {
            let a = ((i + 512) >> (i & 1)) as u64;
            let mut b = 1u64 << 17;
            while a * (b + 1) * (b + 1) < (1u64 << 44) {
                b += 1;
            }
            assert_eq!(RSQ_TABLE[i], (b >> 1) as u16, "index {i}");
        }
    }
}
