//! Test-only reference: the original (pre-SIMD) vector unit, kept verbatim
//! (flags as `[bool; 8]`, per-lane loops) so that the optimised `vu.rs` can be
//! checked against it bit for bit.
#![allow(dead_code)]


use crate::simd::V;
use crate::tables::{RCP_TABLE, RSQ_TABLE};

/// One 128-bit vector register as 8 halfword elements.
pub type VReg = [u16; 8];

const fn gen_shuffle() -> [[u8; 8]; 16] {
    let mut t = [[0u8; 8]; 16];
    let mut e = 0;
    while e < 16 {
        let mut i = 0;
        while i < 8 {
            t[e][i] = match e {
                0 | 1 => i,
                2 | 3 => (i & !1) | (e & 1),
                4..=7 => (i & !3) | (e & 3),
                _ => e & 7,
            } as u8;
            i += 1;
        }
        e += 1;
    }
    t
}

/// Element selection for the `e` field: lane `i` of the operand reads
/// element `SHUFFLE[e][i]` of VT.
pub static SHUFFLE: [[u8; 8]; 16] = gen_shuffle();

/// Element-selection classes of the `e` field (const parameter of
/// [`Vu::execute_op`]): whole register (e = 0, 1), broadcast of one element
/// (e = 8..15), or quarter/half selection through [`SHUFFLE`] (e = 2..7).
pub const SH_NONE: u8 = 0;
pub const SH_BCAST: u8 = 1;
pub const SH_TABLE: u8 = 2;

/// Element-selection class of `e` (0..15).
#[inline]
pub const fn shuffle_class(e: u32) -> u8 {
    match e & 15 {
        0 | 1 => SH_NONE,
        8..=15 => SH_BCAST,
        _ => SH_TABLE,
    }
}

const SAT_MID: u8 = 0;
const SAT_LOW: u8 = 1;
const SAT_UNS: u8 = 2;

#[inline(always)]
fn sclamp16(v: i32) -> u16 {
    v.clamp(-32768, 32767) as u16
}

#[inline(always)]
fn sext7(v: u32) -> i32 {
    ((v as i32) << 25) >> 25
}

#[derive(Clone)]
pub struct Vu {
    pub vr: [VReg; 32],
    pub acc_h: VReg,
    pub acc_m: VReg,
    pub acc_l: VReg,
    /// VCO low byte (carry).
    pub vco_c: [bool; 8],
    /// VCO high byte (not-equal).
    pub vco_ne: [bool; 8],
    /// VCC low byte (compare / "le").
    pub vcc_lo: [bool; 8],
    /// VCC high byte (clip / "ge").
    pub vcc_hi: [bool; 8],
    pub vce: [bool; 8],
    pub div_in: u16,
    pub div_out: u16,
    pub div_dp: bool,
}

impl Default for Vu {
    fn default() -> Self {
        Self::new()
    }
}

#[inline(always)]
fn pack(f: &[bool; 8]) -> u16 {
    let mut v = 0u16;
    for (i, &b) in f.iter().enumerate() {
        v |= (b as u16) << i;
    }
    v
}

#[inline(always)]
fn unpack(v: u16) -> [bool; 8] {
    let mut f = [false; 8];
    for (i, b) in f.iter_mut().enumerate() {
        *b = (v >> i) & 1 != 0;
    }
    f
}

impl Vu {
    pub fn new() -> Self {
        Self {
            vr: [[0; 8]; 32],
            acc_h: [0; 8],
            acc_m: [0; 8],
            acc_l: [0; 8],
            vco_c: [false; 8],
            vco_ne: [false; 8],
            vcc_lo: [false; 8],
            vcc_hi: [false; 8],
            vce: [false; 8],
            div_in: 0,
            div_out: 0,
            div_dp: false,
        }
    }

    // ---------------------------------------------------------------- helpers

    #[inline(always)]
    pub fn byte(&self, r: usize, b: usize) -> u8 {
        let e = self.vr[r][(b >> 1) & 7];
        if b & 1 == 0 {
            (e >> 8) as u8
        } else {
            e as u8
        }
    }

    #[inline(always)]
    pub fn set_byte(&mut self, r: usize, b: usize, v: u8) {
        let e = &mut self.vr[r][(b >> 1) & 7];
        if b & 1 == 0 {
            *e = (*e & 0x00FF) | ((v as u16) << 8);
        } else {
            *e = (*e & 0xFF00) | v as u16;
        }
    }

    /// Accumulator lane as a sign-extended 48-bit value.
    #[inline(always)]
    pub fn acc(&self, i: usize) -> i64 {
        ((self.acc_h[i] as i16 as i64) << 32) | ((self.acc_m[i] as i64) << 16) | self.acc_l[i] as i64
    }

    #[inline(always)]
    pub fn set_acc(&mut self, i: usize, v: i64) {
        self.acc_h[i] = (v >> 32) as u16;
        self.acc_m[i] = (v >> 16) as u16;
        self.acc_l[i] = v as u16;
    }

    /// Clamp ACC[47:16] to 16 bits: in range → mid (or low if `lo`), else
    /// `neg` / `pos`.
    #[inline(always)]
    fn sat(&self, i: usize, lo: bool, neg: u16, pos: u16) -> u16 {
        let hm = ((self.acc_h[i] as i16 as i32) << 16) | self.acc_m[i] as i32;
        if hm < -32768 {
            neg
        } else if hm > 32767 {
            pos
        } else if lo {
            self.acc_l[i]
        } else {
            self.acc_m[i]
        }
    }

    /// Multiply(-accumulate) datapath: ACC = (ACC if `ACCUM`) + P, truncated
    /// to 48 bits; result lane clamped according to `MODE`.
    ///
    /// The 48-bit product P is given as three 16-bit lane vectors (`p.0` =
    /// bits 47..32, `p.1` = 31..16, `p.2` = 15..0); the addition is done in
    /// 16-bit lanes with explicit carries.
    #[inline(always)]
    fn mac<const ACCUM: bool, const MODE: u8>(&mut self, p: (V, V, V)) -> VReg {
        let (ph, pm, pl) = p;
        let (h, m, l) = if ACCUM {
            // Carries are masks (all ones = 1), so `x - carry` adds it.
            let l = V::load(&self.acc_l).add(pl);
            let c1 = l.lt_u(pl);
            let m1 = V::load(&self.acc_m).add(pm);
            let c2a = m1.lt_u(pm);
            let m = m1.sub(c1);
            let c2b = c1.and(m.eq(V::zero()));
            let h = V::load(&self.acc_h).add(ph).sub(c2a.or(c2b));
            (h, m, l)
        } else {
            (ph, pm, pl)
        };
        h.store(&mut self.acc_h);
        m.store(&mut self.acc_m);
        l.store(&mut self.acc_l);
        // ACC[47:16] (= h:m) is a valid signed 16-bit value iff h is the
        // sign extension of m.
        let neg = h.sign();
        let in_range = h.eq(m.sign());
        let out = match MODE {
            // In range: mid; else 0x8000 / 0x7FFF.
            SAT_MID => V::select(in_range, m, V::splat(0x7FFF).xor(neg)),
            // In range: low; else 0 / 0xFFFF.
            SAT_LOW => V::select(in_range, l, V::splat(0xFFFF).xor(neg)),
            // Negative: 0; above 0x7FFF: 0xFFFF; else mid.
            _ => {
                let over = h.eq(V::zero()).xor(V::splat(0xFFFF)).or(m.sign());
                m.or(over).andnot(neg)
            }
        };
        out.to_array()
    }

    pub fn vco(&self) -> u16 {
        pack(&self.vco_c) | (pack(&self.vco_ne) << 8)
    }
    pub fn vcc(&self) -> u16 {
        pack(&self.vcc_lo) | (pack(&self.vcc_hi) << 8)
    }
    pub fn vce(&self) -> u16 {
        pack(&self.vce)
    }
    pub fn set_vco(&mut self, v: u16) {
        self.vco_c = unpack(v & 0xFF);
        self.vco_ne = unpack(v >> 8);
    }
    pub fn set_vcc(&mut self, v: u16) {
        self.vcc_lo = unpack(v & 0xFF);
        self.vcc_hi = unpack(v >> 8);
    }
    pub fn set_vce(&mut self, v: u16) {
        self.vce = unpack(v & 0xFF);
    }

    // ------------------------------------------------------------ moves

    /// MFC2: element byte index `e` (0..15), wraps to byte 0 after 15.
    pub fn mfc2(&self, vs: usize, e: usize) -> u32 {
        let hi = self.byte(vs, e & 15) as u16;
        let lo = self.byte(vs, (e + 1) & 15) as u16;
        ((hi << 8) | lo) as i16 as i32 as u32
    }

    /// MTC2: writes bytes e and e+1; at e = 15 only byte 15 is written.
    pub fn mtc2(&mut self, vt: usize, e: usize, v: u32) {
        let e = e & 15;
        self.set_byte(vt, e, (v >> 8) as u8);
        if e != 15 {
            self.set_byte(vt, e + 1, v as u8);
        }
    }

    pub fn cfc2(&self, rd: usize) -> u32 {
        let v = match rd & 3 {
            0 => self.vco(),
            1 => self.vcc(),
            _ => self.vce(),
        };
        v as i16 as i32 as u32
    }

    pub fn ctc2(&mut self, rd: usize, v: u32) {
        match rd & 3 {
            0 => self.set_vco(v as u16),
            1 => self.set_vcc(v as u16),
            _ => self.set_vce(v as u16),
        }
    }

    // ------------------------------------------------------- computational

    /// Execute a COP2 computational instruction (bit 25 set). `SH` is the
    /// element-selection class of the instruction's `e` field (see
    /// [`shuffle_class`]); it must match `e`.
    #[inline(always)]
    pub fn execute_op<const F: u32, const SH: u8>(&mut self, instr: u32) {
        let e = ((instr >> 21) & 15) as usize;
        let vt_i = ((instr >> 16) & 31) as usize;
        let vs_i = ((instr >> 11) & 31) as usize;
        let vd_i = ((instr >> 6) & 31) as usize;
        let vs = self.vr[vs_i];
        let vt = self.vr[vt_i];
        let sh = &SHUFFLE[e];
        let t: VReg = match SH {
            SH_NONE => vt,
            SH_BCAST => [vt[e & 7]; 8],
            _ => std::array::from_fn(|i| vt[sh[i] as usize & 7]),
        };
        let mut out = [0u16; 8];

        // 48-bit products as (bits 47..32, 31..16, 15..0); see `mac`.
        let (vsv, tv) = (V::load(&vs), V::load(&t));
        let frac = |rnd: bool| {
            // 2 * s16 * s16 (+ 0x8000 when rounding).
            let lo = vsv.mullo(tv);
            let hi = vsv.mulhs(tv);
            let mut pl = lo.shl1();
            let mut pm = hi.shl1().or(lo.shr15());
            let mut ph = hi.sign();
            if rnd {
                let c = pl.sign();
                pl = pl.add(V::splat(0x8000));
                pm = pm.sub(c);
                ph = ph.sub(c.and(pm.eq(V::zero())));
            }
            (ph, pm, pl)
        };
        // (u16 x u16) >> 16.
        let low = || (V::zero(), V::zero(), vsv.mulhu(tv));
        // s16 (vs) x u16 (t).
        let mid = || {
            let hi = vsv.mulhu(tv).sub(vsv.sign().and(tv));
            (hi.sign(), hi, vsv.mullo(tv))
        };
        // u16 (vs) x s16 (t).
        let midn = || {
            let hi = vsv.mulhu(tv).sub(tv.sign().and(vsv));
            (hi.sign(), hi, vsv.mullo(tv))
        };
        // (s16 x s16) << 16.
        let high = || (vsv.mulhs(tv), vsv.mullo(tv), V::zero());

        // Multiply family: specialised per opcode (accumulate / clamp mode
        // are compile-time constants of `mac`), branch-free per lane.
        match F {
            // ---------------------------------------------------- multiply
            0x00 => {
                // VMULF
                self.vr[vd_i] = self.mac::<false, SAT_MID>(frac(true));
                return;
            }
            0x01 => {
                // VMULU
                self.vr[vd_i] = self.mac::<false, SAT_UNS>(frac(true));
                return;
            }
            0x08 => {
                // VMACF
                self.vr[vd_i] = self.mac::<true, SAT_MID>(frac(false));
                return;
            }
            0x09 => {
                // VMACU
                self.vr[vd_i] = self.mac::<true, SAT_UNS>(frac(false));
                return;
            }
            0x04 => {
                // VMUDL
                self.vr[vd_i] = self.mac::<false, SAT_LOW>(low());
                return;
            }
            0x0C => {
                // VMADL
                self.vr[vd_i] = self.mac::<true, SAT_LOW>(low());
                return;
            }
            0x05 => {
                // VMUDM
                self.vr[vd_i] = self.mac::<false, SAT_MID>(mid());
                return;
            }
            0x0D => {
                // VMADM
                self.vr[vd_i] = self.mac::<true, SAT_MID>(mid());
                return;
            }
            0x06 => {
                // VMUDN
                self.vr[vd_i] = self.mac::<false, SAT_LOW>(midn());
                return;
            }
            0x0E => {
                // VMADN
                self.vr[vd_i] = self.mac::<true, SAT_LOW>(midn());
                return;
            }
            0x07 => {
                // VMUDH
                self.vr[vd_i] = self.mac::<false, SAT_MID>(high());
                return;
            }
            0x0F => {
                // VMADH
                self.vr[vd_i] = self.mac::<true, SAT_MID>(high());
                return;
            }
            0x03 => {
                // VMULQ
                for i in 0..8 {
                    let mut p = (vs[i] as i16 as i32) * (t[i] as i16 as i32);
                    if p < 0 {
                        p += 31;
                    }
                    self.acc_h[i] = (p >> 16) as u16;
                    self.acc_m[i] = p as u16;
                    self.acc_l[i] = 0;
                    out[i] = sclamp16(p >> 1) & !15;
                }
            }
            0x0B => {
                // VMACQ
                for i in 0..8 {
                    let mut p = ((self.acc_h[i] as i32) << 16) | self.acc_m[i] as i32;
                    if p < 0 && p & 0x20 == 0 {
                        p += 32;
                    } else if p >= 32 && p & 0x20 == 0 {
                        p -= 32;
                    }
                    self.acc_h[i] = (p >> 16) as u16;
                    self.acc_m[i] = p as u16;
                    out[i] = sclamp16(p >> 1) & !15;
                }
            }
            0x02 | 0x0A => {
                // VRNDP / VRNDN (vs field bit 0 selects shift by 16)
                let neg = instr & 8 != 0;
                for i in 0..8 {
                    let mut p = t[i] as i16 as i64;
                    if vs_i & 1 != 0 {
                        p <<= 16;
                    }
                    let mut a = self.acc(i);
                    if (!neg && a >= 0) || (neg && a < 0) {
                        a += p;
                    }
                    self.set_acc(i, a);
                    out[i] = self.sat(i, false, 0x8000, 0x7FFF);
                }
            }
            // ------------------------------------------------------ add
            0x10 => {
                // VADD
                for i in 0..8 {
                    let r = vs[i] as i16 as i32 + t[i] as i16 as i32 + self.vco_c[i] as i32;
                    self.acc_l[i] = r as u16;
                    out[i] = sclamp16(r);
                }
                self.vco_c = [false; 8];
                self.vco_ne = [false; 8];
            }
            0x11 => {
                // VSUB
                for i in 0..8 {
                    let r = vs[i] as i16 as i32 - t[i] as i16 as i32 - self.vco_c[i] as i32;
                    self.acc_l[i] = r as u16;
                    out[i] = sclamp16(r);
                }
                self.vco_c = [false; 8];
                self.vco_ne = [false; 8];
            }
            0x13 => {
                // VABS
                for i in 0..8 {
                    let s = vs[i] as i16;
                    let r = if s < 0 {
                        if t[i] == 0x8000 {
                            self.acc_l[i] = 0x8000;
                            out[i] = 0x7FFF;
                            continue;
                        }
                        (t[i] as i16).wrapping_neg() as u16
                    } else if s > 0 {
                        t[i]
                    } else {
                        0
                    };
                    self.acc_l[i] = r;
                    out[i] = r;
                }
            }
            0x14 => {
                // VADDC
                for i in 0..8 {
                    let r = vs[i] as u32 + t[i] as u32;
                    self.acc_l[i] = r as u16;
                    out[i] = r as u16;
                    self.vco_c[i] = r >> 16 != 0;
                    self.vco_ne[i] = false;
                }
            }
            0x15 => {
                // VSUBC
                for i in 0..8 {
                    let r = vs[i] as i32 - t[i] as i32;
                    self.acc_l[i] = r as u16;
                    out[i] = r as u16;
                    self.vco_c[i] = r < 0;
                    self.vco_ne[i] = r != 0;
                }
            }
            0x1D => {
                // VSAR: read accumulator slice; accumulator unchanged.
                out = match e {
                    8 => self.acc_h,
                    9 => self.acc_m,
                    10 => self.acc_l,
                    _ => [0; 8],
                };
            }
            // ------------------------------------------------------ select
            0x20 => {
                // VLT
                for i in 0..8 {
                    let (a, b) = (vs[i] as i16, t[i] as i16);
                    let l = a < b || (a == b && self.vco_c[i] && self.vco_ne[i]);
                    self.vcc_lo[i] = l;
                    self.acc_l[i] = if l { vs[i] } else { t[i] };
                    out[i] = self.acc_l[i];
                }
                self.vcc_hi = [false; 8];
                self.vco_c = [false; 8];
                self.vco_ne = [false; 8];
            }
            0x21 => {
                // VEQ
                for i in 0..8 {
                    let l = vs[i] == t[i] && !self.vco_ne[i];
                    self.vcc_lo[i] = l;
                    self.acc_l[i] = if l { vs[i] } else { t[i] };
                    out[i] = self.acc_l[i];
                }
                self.vcc_hi = [false; 8];
                self.vco_c = [false; 8];
                self.vco_ne = [false; 8];
            }
            0x22 => {
                // VNE
                for i in 0..8 {
                    let l = vs[i] != t[i] || self.vco_ne[i];
                    self.vcc_lo[i] = l;
                    self.acc_l[i] = if l { vs[i] } else { t[i] };
                    out[i] = self.acc_l[i];
                }
                self.vcc_hi = [false; 8];
                self.vco_c = [false; 8];
                self.vco_ne = [false; 8];
            }
            0x23 => {
                // VGE
                for i in 0..8 {
                    let (a, b) = (vs[i] as i16, t[i] as i16);
                    let l = a > b || (a == b && !(self.vco_c[i] && self.vco_ne[i]));
                    self.vcc_lo[i] = l;
                    self.acc_l[i] = if l { vs[i] } else { t[i] };
                    out[i] = self.acc_l[i];
                }
                self.vcc_hi = [false; 8];
                self.vco_c = [false; 8];
                self.vco_ne = [false; 8];
            }
            0x24 => {
                // VCL
                for i in 0..8 {
                    let s = vs[i];
                    let tt = t[i];
                    let r = if self.vco_c[i] {
                        if !self.vco_ne[i] {
                            let sum = s as u32 + tt as u32;
                            let carry = sum > 0xFFFF;
                            let zero = sum & 0xFFFF == 0;
                            self.vcc_lo[i] = if self.vce[i] { zero || !carry } else { zero && !carry };
                        }
                        if self.vcc_lo[i] {
                            tt.wrapping_neg()
                        } else {
                            s
                        }
                    } else {
                        if !self.vco_ne[i] {
                            self.vcc_hi[i] = s >= tt;
                        }
                        if self.vcc_hi[i] {
                            tt
                        } else {
                            s
                        }
                    };
                    self.acc_l[i] = r;
                    out[i] = r;
                }
                self.vco_c = [false; 8];
                self.vco_ne = [false; 8];
                self.vce = [false; 8];
            }
            0x25 => {
                // VCH
                for i in 0..8 {
                    let s = vs[i] as i16 as i32;
                    let tt = t[i] as i16 as i32;
                    let r;
                    if (s ^ tt) < 0 {
                        let sum = s + tt;
                        let le = sum <= 0;
                        self.vcc_lo[i] = le;
                        self.vcc_hi[i] = tt < 0;
                        self.vce[i] = sum == -1;
                        self.vco_ne[i] = !(sum == 0 || sum == -1);
                        self.vco_c[i] = true;
                        r = if le { (tt as u16).wrapping_neg() } else { s as u16 };
                    } else {
                        let diff = s - tt;
                        let ge = diff >= 0;
                        self.vcc_hi[i] = ge;
                        self.vcc_lo[i] = tt < 0;
                        self.vce[i] = false;
                        self.vco_ne[i] = diff != 0;
                        self.vco_c[i] = false;
                        r = if ge { tt as u16 } else { s as u16 };
                    }
                    self.acc_l[i] = r;
                    out[i] = r;
                }
            }
            0x26 => {
                // VCR
                for i in 0..8 {
                    let s = vs[i] as i16 as i32;
                    let tt = t[i] as i16 as i32;
                    let r;
                    if (s ^ tt) < 0 {
                        self.vcc_hi[i] = tt < 0;
                        let le = s + tt + 1 <= 0;
                        self.vcc_lo[i] = le;
                        r = if le { !(tt as u16) } else { s as u16 };
                    } else {
                        self.vcc_lo[i] = tt < 0;
                        let ge = s - tt >= 0;
                        self.vcc_hi[i] = ge;
                        r = if ge { tt as u16 } else { s as u16 };
                    }
                    self.acc_l[i] = r;
                    out[i] = r;
                }
                self.vco_c = [false; 8];
                self.vco_ne = [false; 8];
                self.vce = [false; 8];
            }
            0x27 => {
                // VMRG
                for i in 0..8 {
                    self.acc_l[i] = if self.vcc_lo[i] { vs[i] } else { t[i] };
                    out[i] = self.acc_l[i];
                }
                self.vco_c = [false; 8];
                self.vco_ne = [false; 8];
            }
            // ------------------------------------------------------ logical
            0x28 => {
                out = std::array::from_fn(|i| vs[i] & t[i]);
                self.acc_l = out;
            }
            0x29 => {
                out = std::array::from_fn(|i| !(vs[i] & t[i]));
                self.acc_l = out;
            }
            0x2A => {
                out = std::array::from_fn(|i| vs[i] | t[i]);
                self.acc_l = out;
            }
            0x2B => {
                out = std::array::from_fn(|i| !(vs[i] | t[i]));
                self.acc_l = out;
            }
            0x2C => {
                out = std::array::from_fn(|i| vs[i] ^ t[i]);
                self.acc_l = out;
            }
            0x2D => {
                out = std::array::from_fn(|i| !(vs[i] ^ t[i]));
                self.acc_l = out;
            }
            // ------------------------------------------------------ divide
            0x30 | 0x31 | 0x34 | 0x35 => {
                // VRCP / VRCPL / VRSQ / VRSQL
                let low = instr & 1 != 0;
                let sqrt = instr & 4 != 0;
                let elem = vt[e & 7];
                let input: i32 = if low && self.div_dp {
                    ((self.div_in as i32) << 16) | elem as i32
                } else {
                    elem as i16 as i32
                };
                let result = Self::divide(input, sqrt);
                self.div_dp = false;
                self.div_out = (result >> 16) as u16;
                self.acc_l = t;
                self.vr[vd_i][vs_i & 7] = result as u16;
                return;
            }
            0x32 | 0x36 => {
                // VRCPH / VRSQH
                self.acc_l = t;
                self.div_dp = true;
                self.div_in = vt[e & 7];
                self.vr[vd_i][vs_i & 7] = self.div_out;
                return;
            }
            0x33 => {
                // VMOV
                let de = vs_i & 7;
                self.vr[vd_i][de] = vt[sh[de] as usize];
                self.acc_l = t;
                return;
            }
            // ------------------------------------------- reserved / nops
            0x12 | 0x16..=0x1C | 0x1E | 0x1F | 0x2E | 0x2F | 0x38..=0x3E => {
                // Unimplemented opcodes: ACC low = VS + VT, VD = 0.
                for i in 0..8 {
                    self.acc_l[i] = vs[i].wrapping_add(t[i]);
                }
                // out stays zero
            }
            _ => {
                // VNOP (0x37) and VNULL (0x3F): no effect.
                return;
            }
        }
        self.vr[vd_i] = out;
    }

    /// Shared VRCP/VRSQ datapath. Returns the 32-bit result.
    #[inline]
    pub fn divide(input: i32, sqrt: bool) -> u32 {
        let mask = input >> 31;
        let mut data = input ^ mask;
        if input > -32768 {
            data = data.wrapping_sub(mask);
        }
        if data == 0 {
            0x7FFF_FFFF
        } else if input == -32768 {
            0xFFFF_0000
        } else {
            let shift = (data as u32).leading_zeros();
            let index = ((((data as u32 as u64) << shift) & 0x7FC0_0000) >> 22) as usize;
            let r = if sqrt {
                let v = RSQ_TABLE[(index & 0x1FE) | (shift as usize & 1)] as i32;
                ((0x10000 | v) << 14) >> ((31 - shift) >> 1)
            } else {
                let v = RCP_TABLE[index] as i32;
                ((0x10000 | v) << 14) >> (31 - shift)
            };
            (r ^ mask) as u32
        }
    }

    // ------------------------------------------------------- loads/stores

    /// LWC2. `base` is the value of GPR rs; `dmem` is the 4 KiB DMEM.
    #[inline(always)]
    pub fn load_op<const OP: u32>(&mut self, instr: u32, base: u32, dmem: &[u8; 0x1000]) {
        let vt = ((instr >> 16) & 31) as usize;
        let op = OP;
        let e = ((instr >> 7) & 15) as usize;
        let off = sext7(instr);
        let rd = |a: u32| dmem[(a & 0xFFF) as usize];
        match op {
            0..=3 => {
                // LBV LSV LLV LDV
                let n = 1usize << op;
                let addr = base.wrapping_add((off << op) as u32);
                let a = (addr & 0xFFF) as usize;
                let mut bytes = reg_bytes(&self.vr[vt]);
                if e + n <= 16 && a + n <= 0x1000 {
                    bytes[e..e + n].copy_from_slice(&dmem[a..a + n]);
                } else {
                    for k in 0..n {
                        if e + k < 16 {
                            bytes[e + k] = rd(addr.wrapping_add(k as u32));
                        }
                    }
                }
                self.vr[vt] = bytes_reg(&bytes);
            }
            4 => {
                // LQV
                let addr = base.wrapping_add((off << 4) as u32);
                if e == 0 && addr & 15 == 0 {
                    // Aligned full-register load.
                    let a = (addr & 0xFF0) as usize;
                    self.vr[vt] = bytes_reg(dmem[a..a + 16].try_into().unwrap());
                    return;
                }
                let end = (16 + e - (addr & 15) as usize).min(16);
                let mut bytes = reg_bytes(&self.vr[vt]);
                for b in e..end {
                    bytes[b] = rd(addr.wrapping_add((b - e) as u32));
                }
                self.vr[vt] = bytes_reg(&bytes);
            }
            5 => {
                // LRV
                let addr = base.wrapping_add((off << 4) as u32);
                let start = 16 + e as i32 - (addr & 15) as i32;
                let mut a = addr & !15;
                if start < 16 {
                    for b in start.max(0) as usize..16 {
                        // start >= e >= 0 always, max() only for safety
                        self.set_byte(vt, b, rd(a));
                        a = a.wrapping_add(1);
                    }
                }
            }
            6 | 7 => {
                // LPV / LUV
                let shift = if op == 6 { 8 } else { 7 };
                let addr = base.wrapping_add((off << 3) as u32);
                let index = (addr & 7).wrapping_sub(e as u32);
                let a = addr & !7;
                for i in 0..8u32 {
                    self.vr[vt][i as usize] =
                        (rd(a.wrapping_add(index.wrapping_add(i) & 15)) as u16) << shift;
                }
            }
            8 => {
                // LHV
                let addr = base.wrapping_add((off << 4) as u32);
                let index = (addr & 7).wrapping_sub(e as u32);
                let a = addr & !7;
                for i in 0..8u32 {
                    self.vr[vt][i as usize] =
                        (rd(a.wrapping_add(index.wrapping_add(i * 2) & 15)) as u16) << 7;
                }
            }
            9 => {
                // LFV
                let addr = base.wrapping_add((off << 4) as u32);
                let index = (addr & 7).wrapping_sub(e as u32);
                let a = addr & !7;
                let mut tmp = [0u16; 8];
                for i in 0..4u32 {
                    tmp[i as usize] = (rd(a.wrapping_add(index.wrapping_add(i * 4) & 15)) as u16) << 7;
                    tmp[i as usize + 4] =
                        (rd(a.wrapping_add(index.wrapping_add(i * 4 + 8) & 15)) as u16) << 7;
                }
                let end = (e + 8).min(16);
                for b in e..end {
                    let v = if b & 1 == 0 { (tmp[b >> 1] >> 8) as u8 } else { tmp[b >> 1] as u8 };
                    self.set_byte(vt, b, v);
                }
            }
            10 => {
                // LWV: not implemented in hardware, no effect.
            }
            11 => {
                // LTV
                let addr = base.wrapping_add((off << 4) as u32);
                let begin = addr & !7;
                let mut a = begin.wrapping_add((e as u32 + (addr & 8)) & 15);
                let vbase = vt & !7;
                let mut voff = e >> 1;
                let end = begin.wrapping_add(16);
                for i in 0..8 {
                    let hi = rd(a);
                    a = a.wrapping_add(1);
                    if a == end {
                        a = begin;
                    }
                    let lo = rd(a);
                    a = a.wrapping_add(1);
                    if a == end {
                        a = begin;
                    }
                    self.vr[vbase + voff][i] = ((hi as u16) << 8) | lo as u16;
                    voff = (voff + 1) & 7;
                }
            }
            _ => {}
        }
    }

    /// SWC2. `base` is the value of GPR rs; `dmem` is the 4 KiB DMEM.
    #[inline(always)]
    pub fn store_op<const OP: u32>(&self, instr: u32, base: u32, dmem: &mut [u8; 0x1000]) {
        let vt = ((instr >> 16) & 31) as usize;
        let op = OP;
        let e = ((instr >> 7) & 15) as usize;
        let off = sext7(instr);
        let mut wr = |a: u32, v: u8| dmem[(a & 0xFFF) as usize] = v;
        match op {
            0..=3 => {
                // SBV SSV SLV SDV
                let n = 1usize << op;
                let addr = base.wrapping_add((off << op) as u32);
                let a = (addr & 0xFFF) as usize;
                let bytes = reg_bytes(&self.vr[vt]);
                if e + n <= 16 && a + n <= 0x1000 {
                    dmem[a..a + n].copy_from_slice(&bytes[e..e + n]);
                } else {
                    for k in 0..n {
                        wr(addr.wrapping_add(k as u32), bytes[(e + k) & 15]);
                    }
                }
            }
            4 => {
                // SQV
                let addr = base.wrapping_add((off << 4) as u32);
                let bytes = reg_bytes(&self.vr[vt]);
                if e == 0 && addr & 15 == 0 {
                    // Aligned full-register store.
                    let a = (addr & 0xFF0) as usize;
                    dmem[a..a + 16].copy_from_slice(&bytes);
                    return;
                }
                let end = e + 16 - (addr & 15) as usize;
                for b in e..end {
                    wr(addr.wrapping_add((b - e) as u32), bytes[b & 15]);
                }
            }
            5 => {
                // SRV
                let addr = base.wrapping_add((off << 4) as u32);
                let end = e + (addr & 15) as usize;
                let bse = 16 - (addr & 15) as usize;
                let mut a = addr & !15;
                for b in e..end {
                    wr(a, self.byte(vt, (b + bse) & 15));
                    a = a.wrapping_add(1);
                }
            }
            6 | 7 => {
                // SPV / SUV
                let addr = base.wrapping_add((off << 3) as u32);
                let mut a = addr;
                for b in e..e + 8 {
                    let packed_half = (b & 15) < 8;
                    let v = if packed_half == (op == 6) {
                        self.byte(vt, (b & 7) << 1)
                    } else {
                        (self.vr[vt][b & 7] >> 7) as u8
                    };
                    wr(a, v);
                    a = a.wrapping_add(1);
                }
            }
            8 => {
                // SHV
                let addr = base.wrapping_add((off << 4) as u32);
                let index = addr & 7;
                let a = addr & !7;
                for i in 0..8usize {
                    let b = e + i * 2;
                    let v = ((self.byte(vt, b & 15) as u32) << 1) | ((self.byte(vt, (b + 1) & 15) as u32) >> 7);
                    wr(a.wrapping_add(index.wrapping_add(i as u32 * 2) & 15), v as u8);
                }
            }
            9 => {
                // SFV
                let addr = base.wrapping_add((off << 4) as u32);
                let index = addr & 7;
                let a = addr & !7;
                let order: Option<[usize; 4]> = match e {
                    0 | 15 => Some([0, 1, 2, 3]),
                    1 => Some([6, 7, 4, 5]),
                    4 => Some([1, 2, 3, 0]),
                    5 => Some([7, 4, 5, 6]),
                    8 => Some([4, 5, 6, 7]),
                    11 => Some([3, 0, 1, 2]),
                    12 => Some([5, 6, 7, 4]),
                    _ => None,
                };
                for i in 0..4u32 {
                    let v = match order {
                        Some(o) => (self.vr[vt][o[i as usize]] >> 7) as u8,
                        None => 0,
                    };
                    wr(a.wrapping_add(index.wrapping_add(i * 4) & 15), v);
                }
            }
            10 => {
                // SWV
                let addr = base.wrapping_add((off << 4) as u32);
                let mut bse = addr & 7;
                let a = addr & !7;
                for b in e..e + 16 {
                    wr(a.wrapping_add(bse & 15), self.byte(vt, b & 15));
                    bse += 1;
                }
            }
            11 => {
                // STV
                let addr = base.wrapping_add((off << 4) as u32);
                let start = vt & !7;
                let mut element = 16 - (e & !1);
                let mut bse = (addr & 7).wrapping_sub((e & !1) as u32);
                let a = addr & !7;
                for r in start..start + 8 {
                    for _ in 0..2 {
                        wr(a.wrapping_add(bse & 15), self.byte(r, element & 15));
                        bse = bse.wrapping_add(1);
                        element += 1;
                    }
                }
            }
            _ => {}
        }
    }
}

/// Runtime-dispatched wrappers around the const-generic per-opcode bodies.
impl Vu {
    /// Execute a COP2 computational instruction (bit 25 set).
    pub fn execute(&mut self, instr: u32) {
        match shuffle_class(instr >> 21) {
            SH_NONE => crate::seq64!(instr & 63, F => self.execute_op::<F, SH_NONE>(instr)),
            SH_BCAST => crate::seq64!(instr & 63, F => self.execute_op::<F, SH_BCAST>(instr)),
            _ => crate::seq64!(instr & 63, F => self.execute_op::<F, SH_TABLE>(instr)),
        }
    }

    /// LWC2. `base` is the value of GPR rs; `dmem` is the 4 KiB DMEM.
    pub fn load(&mut self, instr: u32, base: u32, dmem: &[u8; 0x1000]) {
        crate::seq64!((instr >> 11) & 31, OP => self.load_op::<OP>(instr, base, dmem))
    }

    /// SWC2. `base` is the value of GPR rs; `dmem` is the 4 KiB DMEM.
    pub fn store(&self, instr: u32, base: u32, dmem: &mut [u8; 0x1000]) {
        crate::seq64!((instr >> 11) & 31, OP => self.store_op::<OP>(instr, base, dmem))
    }
}

/// Register as 16 big-endian bytes (byte 0 = high byte of element 0).
#[inline(always)]
fn reg_bytes(r: &VReg) -> [u8; 16] {
    let mut b = [0u8; 16];
    for i in 0..8 {
        b[2 * i..2 * i + 2].copy_from_slice(&r[i].to_be_bytes());
    }
    b
}

/// Inverse of [`reg_bytes`].
#[inline(always)]
fn bytes_reg(b: &[u8; 16]) -> VReg {
    std::array::from_fn(|i| u16::from_be_bytes([b[2 * i], b[2 * i + 1]]))
}

#[cfg(test)]
mod tests {
    //! The optimised vector unit (`crate::vu`) against this reference.
    use super::Vu as RefVu;
    use crate::vu::Vu;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: u32) -> u32 {
            (self.next() >> 24) as u32 % n
        }
        /// Random 16-bit value, often an edge case.
        fn h(&mut self) -> u16 {
            const EDGE: [u16; 16] =
                [0, 1, 2, 0x7FFF, 0x8000, 0x8001, 0xFFFF, 0xFFFE, 0x4000, 0xC000, 0x00FF, 0xFF00, 0x7FFE, 0x0080, 0xFF80, 0x0100];
            let r = self.next();
            if r & 3 == 0 {
                EDGE[(r >> 8) as usize & 15]
            } else if r & 3 == 1 {
                // Small magnitudes make equal / adjacent values likely.
                ((r >> 16) as i16 >> 12) as u16
            } else {
                (r >> 16) as u16
            }
        }
    }

    fn random_pair(r: &mut Rng) -> (Vu, RefVu) {
        let mut a = Vu::new();
        let mut b = RefVu::new();
        for v in 0..32 {
            for e in 0..8 {
                let x = r.h();
                a.vr[v][e] = x;
                b.vr[v][e] = x;
            }
        }
        for e in 0..8 {
            let (h, m, l) = (r.h(), r.h(), r.h());
            a.acc_h[e] = h;
            a.acc_m[e] = m;
            a.acc_l[e] = l;
            b.acc_h[e] = h;
            b.acc_m[e] = m;
            b.acc_l[e] = l;
        }
        let (vco, vcc, vce) = (r.next() as u16, r.next() as u16, r.next() as u16);
        a.set_vco(vco);
        a.set_vcc(vcc);
        a.set_vce(vce);
        b.set_vco(vco);
        b.set_vcc(vcc);
        b.set_vce(vce);
        let (di, dout, dp) = (r.h(), r.h(), r.next() & 1 != 0);
        a.div_in = di;
        a.div_out = dout;
        a.div_dp = dp;
        b.div_in = di;
        b.div_out = dout;
        b.div_dp = dp;
        (a, b)
    }

    fn same(a: &Vu, b: &RefVu) -> bool {
        a.vr == b.vr
            && a.acc_h == b.acc_h
            && a.acc_m == b.acc_m
            && a.acc_l == b.acc_l
            && a.vco() == b.vco()
            && a.vcc() == b.vcc()
            && a.vce() == b.vce()
            && a.div_in == b.div_in
            && a.div_out == b.div_out
            && a.div_dp == b.div_dp
    }

    #[test]
    fn computational_ops_match_reference() {
        let mut r = Rng(0x0123_4567_89AB_CDEF);
        for funct in 0..64u32 {
            for e in 0..16u32 {
                for _ in 0..300 {
                    let (mut a, mut b) = random_pair(&mut r);
                    // Overlapping registers are common in microcode.
                    let pick = |r: &mut Rng| if r.below(4) == 0 { r.below(3) } else { r.below(32) };
                    let (vd, vs, vt) = (pick(&mut r), pick(&mut r), pick(&mut r));
                    let instr = (0x12 << 26) | (1 << 25) | (e << 21) | (vt << 16) | (vs << 11) | (vd << 6) | funct;
                    a.execute(instr);
                    b.execute(instr);
                    assert!(same(&a, &b), "funct {funct:#x} e {e} vd {vd} vs {vs} vt {vt}");
                }
            }
        }
    }

    #[test]
    fn moves_match_reference() {
        let mut r = Rng(0xFEED_BEEF_1234_5678);
        for _ in 0..20000 {
            let (mut a, mut b) = random_pair(&mut r);
            let (reg, e, v) = (r.below(32) as usize, r.below(16) as usize, r.next() as u32);
            match r.below(4) {
                0 => assert_eq!(a.mfc2(reg, e), b.mfc2(reg, e)),
                1 => {
                    a.mtc2(reg, e, v);
                    b.mtc2(reg, e, v);
                }
                2 => assert_eq!(a.cfc2(reg), b.cfc2(reg)),
                _ => {
                    a.ctc2(reg, v);
                    b.ctc2(reg, v);
                }
            }
            assert!(same(&a, &b));
        }
    }

    #[test]
    fn loads_and_stores_match_reference() {
        let mut r = Rng(0x0BAD_CAFE_D00D_F00D);
        for op in 0..32u32 {
            for e in 0..16u32 {
                for _ in 0..400 {
                    let (mut a, mut b) = random_pair(&mut r);
                    let mut dmem = [0u8; 0x1000];
                    for x in dmem.iter_mut() {
                        *x = r.next() as u8;
                    }
                    // Bases near the DMEM end, aligned and unaligned.
                    let base = match r.below(4) {
                        0 => 0x1000 - r.below(40),
                        1 => r.below(0x100) * 16,
                        2 => r.below(0x200) * 8 + r.below(2) * 4,
                        _ => r.next() as u32,
                    };
                    let (vt, rs) = (r.below(32), 1);
                    let off = r.below(128);
                    let common = (rs << 21) | (vt << 16) | (op << 11) | (e << 7) | off;
                    let mut d2 = dmem;
                    a.load((0x32 << 26) | common, base, &dmem);
                    b.load((0x32 << 26) | common, base, &dmem);
                    assert!(same(&a, &b), "LWC2 op {op} e {e} base {base:#x} off {off}");
                    a.store((0x3A << 26) | common, base, &mut dmem);
                    b.store((0x3A << 26) | common, base, &mut d2);
                    assert!(dmem == d2, "SWC2 op {op} e {e} base {base:#x} off {off}");
                }
            }
        }
    }
}
