//! RSP vector unit (COP2): registers, accumulator, flags, divide unit,
//! computational instructions and LWC2/SWC2 loads/stores.
//!
//! Element 0 is the most significant (lowest-addressed) halfword of a
//! register; byte 0 is the high byte of element 0.
//!
//! Computational instructions run on 8 x 16-bit SIMD lanes (`simd.rs`);
//! the VCO/VCC/VCE flags are kept as lane masks (0 / 0xFFFF per element) so
//! that they can be used directly as SIMD select masks.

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

/// The accumulator as SIMD values, so that a sequence of operations can
/// keep it in registers (see [`Vu::compute`]).
#[derive(Clone, Copy)]
pub struct Acc {
    pub h: V,
    pub m: V,
    pub l: V,
}

#[derive(Clone)]
pub struct Vu {
    pub vr: [VReg; 32],
    pub acc_h: VReg,
    pub acc_m: VReg,
    pub acc_l: VReg,
    /// VCO low byte (carry), one lane mask (0 / 0xFFFF) per element.
    pub vco_c: VReg,
    /// VCO high byte (not-equal).
    pub vco_ne: VReg,
    /// VCC low byte (compare / "le").
    pub vcc_lo: VReg,
    /// VCC high byte (clip / "ge").
    pub vcc_hi: VReg,
    pub vce: VReg,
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
fn pack(f: &VReg) -> u16 {
    V::load(f).bitmask() as u16
}

#[inline(always)]
fn unpack(v: u16) -> VReg {
    V::from_bits(v & 0xFF).to_array()
}

impl Vu {
    pub fn new() -> Self {
        Self {
            vr: [[0; 8]; 32],
            acc_h: [0; 8],
            acc_m: [0; 8],
            acc_l: [0; 8],
            vco_c: [0; 8],
            vco_ne: [0; 8],
            vcc_lo: [0; 8],
            vcc_hi: [0; 8],
            vce: [0; 8],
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

    #[inline(always)]
    pub fn load_acc(&self) -> Acc {
        Acc { h: V::load(&self.acc_h), m: V::load(&self.acc_m), l: V::load(&self.acc_l) }
    }

    #[inline(always)]
    pub fn store_acc(&mut self, a: &Acc) {
        a.h.store(&mut self.acc_h);
        a.m.store(&mut self.acc_m);
        a.l.store(&mut self.acc_l);
    }

    /// Multiply(-accumulate) datapath: ACC = (ACC if `ACCUM`) + P, truncated
    /// to 48 bits; result lane clamped according to `MODE`.
    ///
    /// The 48-bit product P is given as three 16-bit lane vectors (`p.0` =
    /// bits 47..32, `p.1` = 31..16, `p.2` = 15..0); the addition is done in
    /// 16-bit lanes with explicit carries.
    #[inline(always)]
    fn mac<const ACCUM: bool, const MODE: u8>(acc: &mut Acc, p: (V, V, V)) -> V {
        let (ph, pm, pl) = p;
        let (h, m, l) = if ACCUM {
            // Carries are masks (all ones = 1), so `x - carry` adds it.
            let l = acc.l.add(pl);
            let c1 = l.lt_u(pl);
            let m1 = acc.m.add(pm);
            let c2a = m1.lt_u(pm);
            let m = m1.sub(c1);
            let c2b = c1.and(m.eq(V::zero()));
            let h = acc.h.add(ph).sub(c2a.or(c2b));
            (h, m, l)
        } else {
            (ph, pm, pl)
        };
        *acc = Acc { h, m, l };
        // ACC[47:16] (= h:m) is a valid signed 16-bit value iff h is the
        // sign extension of m.
        let neg = h.sign();
        let in_range = h.eq(m.sign());
        match MODE {
            // In range: mid; else 0x8000 / 0x7FFF.
            SAT_MID => V::select(in_range, m, V::splat(0x7FFF).xor(neg)),
            // In range: low; else 0 / 0xFFFF.
            SAT_LOW => V::select(in_range, l, V::splat(0xFFFF).xor(neg)),
            // Negative: 0; above 0x7FFF: 0xFFFF; else mid.
            _ => {
                let over = h.eq(V::zero()).xor(V::splat(0xFFFF)).or(m.sign());
                m.or(over).andnot(neg)
            }
        }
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
        if e & 1 == 0 {
            self.vr[vt][e >> 1] = v as u16;
            return;
        }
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

    /// The VT operand of a computational instruction: register `vt` with
    /// the element selection `e` of class `SH` applied.
    #[inline(always)]
    pub fn operand<const SH: u8>(&self, vt: usize, e: usize) -> V {
        match SH {
            SH_NONE => V::load(&self.vr[vt]),
            SH_BCAST => V::splat(self.vr[vt][e & 7]),
            _ => V::load(&self.vr[vt]).shuffle_e(e),
        }
    }

    /// [`Vu::operand`] with the class given at run time.
    #[inline(always)]
    pub fn operand_dyn(&self, sh: u8, vt: usize, e: usize) -> V {
        match sh {
            SH_NONE => self.operand::<SH_NONE>(vt, e),
            SH_BCAST => self.operand::<SH_BCAST>(vt, e),
            _ => self.operand::<SH_TABLE>(vt, e),
        }
    }

    /// Execute a COP2 computational instruction (bit 25 set). `SH` is the
    /// element-selection class of the instruction's `e` field (see
    /// [`shuffle_class`]); it must match `e`.
    #[inline(always)]
    pub fn execute_op<const F: u32, const SH: u8>(&mut self, instr: u32) {
        let e = ((instr >> 21) & 15) as usize;
        let t = self.operand::<SH>(((instr >> 16) & 31) as usize, e);
        let mut acc = self.load_acc();
        self.compute::<F>(&mut acc, instr, t);
        self.store_acc(&acc);
    }

    /// Execute computational instruction `instr` (function `F`) whose VT
    /// operand, after element selection, is `t`. The accumulator is `acc`,
    /// not `self.acc_*` (which are neither read nor written).
    #[inline(always)]
    pub fn compute<const F: u32>(&mut self, acc: &mut Acc, instr: u32, t: V) {
        let e = ((instr >> 21) & 15) as usize;
        let vt_i = ((instr >> 16) & 31) as usize;
        let vs_i = ((instr >> 11) & 31) as usize;
        let vd_i = ((instr >> 6) & 31) as usize;
        let s = V::load(&self.vr[vs_i]);

        // 48-bit products as (bits 47..32, 31..16, 15..0); see `mac`.
        let frac = |rnd: bool| {
            // 2 * s16 * s16 (+ 0x8000 when rounding).
            let lo = s.mullo(t);
            let hi = s.mulhs(t);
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
        let low = || (V::zero(), V::zero(), s.mulhu(t));
        // s16 (vs) x u16 (t).
        let mid = || {
            let hi = s.mulhu(t).sub(s.sign().and(t));
            (hi.sign(), hi, s.mullo(t))
        };
        // u16 (vs) x s16 (t).
        let midn = || {
            let hi = s.mulhu(t).sub(t.sign().and(s));
            (hi.sign(), hi, s.mullo(t))
        };
        // (s16 x s16) << 16.
        let high = || (s.mulhs(t), s.mullo(t), V::zero());

        let zero = V::zero();
        let out: V = match F {
            // ---------------------------------------------------- multiply
            0x00 => Self::mac::<false, SAT_MID>(acc, frac(true)),  // VMULF
            0x01 => Self::mac::<false, SAT_UNS>(acc, frac(true)),  // VMULU
            0x08 => Self::mac::<true, SAT_MID>(acc, frac(false)),  // VMACF
            0x09 => Self::mac::<true, SAT_UNS>(acc, frac(false)),  // VMACU
            0x04 => Self::mac::<false, SAT_LOW>(acc, low()),       // VMUDL
            0x0C => Self::mac::<true, SAT_LOW>(acc, low()),        // VMADL
            0x05 => Self::mac::<false, SAT_MID>(acc, mid()),       // VMUDM
            0x0D => Self::mac::<true, SAT_MID>(acc, mid()),        // VMADM
            0x06 => Self::mac::<false, SAT_LOW>(acc, midn()),      // VMUDN
            0x0E => Self::mac::<true, SAT_LOW>(acc, midn()),       // VMADN
            0x07 => Self::mac::<false, SAT_MID>(acc, high()),      // VMUDH
            0x0F => Self::mac::<true, SAT_MID>(acc, high()),       // VMADH
            0x03 | 0x0B | 0x02 | 0x0A => {
                // VMULQ / VMACQ / VRNDP / VRNDN (rare): per lane.
                self.store_acc(acc);
                self.vr[vd_i] = self.rare_mul::<F>(instr, s.to_array(), t.to_array());
                *acc = self.load_acc();
                return;
            }
            // ------------------------------------------------------ add
            0x10 => {
                // VADD: vs + vt + carry, clamped; ACC low unclamped.
                let c = V::load(&self.vco_c);
                acc.l = s.add(t).sub(c);
                self.vco_c = [0; 8];
                self.vco_ne = [0; 8];
                // With carry: vs - !vt = vs + vt + 1 (saturating).
                V::select(c, s.subs(t.not()), s.adds(t))
            }
            0x11 => {
                // VSUB: vs - vt - carry.
                let c = V::load(&self.vco_c);
                acc.l = s.sub(t).add(c);
                self.vco_c = [0; 8];
                self.vco_ne = [0; 8];
                // With carry: vs + !vt = vs - vt - 1 (saturating).
                V::select(c, s.adds(t.not()), s.subs(t))
            }
            0x13 => {
                // VABS: vt negated / kept / zeroed by the sign of vs.
                let neg = s.sign();
                let nz = s.eq(zero).not();
                acc.l = V::select(neg, zero.sub(t), t).and(nz);
                V::select(neg, zero.subs(t), t).and(nz)
            }
            0x14 => {
                // VADDC
                let r = s.add(t);
                acc.l = r;
                r.lt_u(s).store(&mut self.vco_c);
                self.vco_ne = [0; 8];
                r
            }
            0x15 => {
                // VSUBC
                let r = s.sub(t);
                acc.l = r;
                s.lt_u(t).store(&mut self.vco_c);
                s.eq(t).not().store(&mut self.vco_ne);
                r
            }
            0x1D => {
                // VSAR: read accumulator slice; accumulator unchanged.
                match e {
                    8 => acc.h,
                    9 => acc.m,
                    10 => acc.l,
                    _ => zero,
                }
            }
            // ------------------------------------------------------ select
            0x20..=0x23 => {
                // VLT / VEQ / VNE / VGE
                let c = V::load(&self.vco_c);
                let ne = V::load(&self.vco_ne);
                let eq = s.eq(t);
                let l = match F {
                    0x20 => s.lt_s(t).or(eq.and(c).and(ne)),
                    0x21 => eq.andnot(ne),
                    0x22 => eq.not().or(ne),
                    _ => s.gt_s(t).or(eq.andnot(c.and(ne))),
                };
                l.store(&mut self.vcc_lo);
                self.vcc_hi = [0; 8];
                self.vco_c = [0; 8];
                self.vco_ne = [0; 8];
                let r = V::select(l, s, t);
                acc.l = r;
                r
            }
            0x24 => {
                // VCL
                let c = V::load(&self.vco_c);
                let nn = V::load(&self.vco_ne).not();
                let ce = V::load(&self.vce);
                let sum = s.add(t);
                let no_carry = sum.lt_u(s).not();
                let z = sum.eq(zero);
                let lo_new = V::select(ce, z.or(no_carry), z.and(no_carry));
                let lo = V::select(c.and(nn), lo_new, V::load(&self.vcc_lo));
                let hi = V::select(nn.andnot(c), s.lt_u(t).not(), V::load(&self.vcc_hi));
                lo.store(&mut self.vcc_lo);
                hi.store(&mut self.vcc_hi);
                self.vco_c = [0; 8];
                self.vco_ne = [0; 8];
                self.vce = [0; 8];
                let r = V::select(c, V::select(lo, zero.sub(t), s), V::select(hi, t, s));
                acc.l = r;
                r
            }
            0x25 => {
                // VCH. With differing signs vs + vt cannot overflow, with
                // equal signs vs - vt cannot.
                let sd = s.xor(t).sign();
                let tneg = t.sign();
                let sum = s.add(t);
                let le = sum.gt_s(zero).not();
                let ge = s.lt_s(t).not();
                let ones = V::ones();
                V::select(sd, le, tneg).store(&mut self.vcc_lo);
                V::select(sd, tneg, ge).store(&mut self.vcc_hi);
                sd.and(sum.eq(ones)).store(&mut self.vce);
                V::select(sd, sum.eq(zero).or(sum.eq(ones)).not(), s.eq(t).not()).store(&mut self.vco_ne);
                sd.store(&mut self.vco_c);
                let r = V::select(sd, V::select(le, zero.sub(t), s), V::select(ge, t, s));
                acc.l = r;
                r
            }
            0x26 => {
                // VCR
                let sd = s.xor(t).sign();
                let tneg = t.sign();
                // vs + vt + 1 <= 0  <=>  vs + vt < 0 (no overflow).
                let le = s.add(t).sign();
                let ge = s.lt_s(t).not();
                V::select(sd, tneg, ge).store(&mut self.vcc_hi);
                V::select(sd, le, tneg).store(&mut self.vcc_lo);
                self.vco_c = [0; 8];
                self.vco_ne = [0; 8];
                self.vce = [0; 8];
                let r = V::select(sd, V::select(le, t.not(), s), V::select(ge, t, s));
                acc.l = r;
                r
            }
            0x27 => {
                // VMRG
                let r = V::select(V::load(&self.vcc_lo), s, t);
                acc.l = r;
                self.vco_c = [0; 8];
                self.vco_ne = [0; 8];
                r
            }
            // ------------------------------------------------------ logical
            0x28..=0x2D => {
                let r = match F {
                    0x28 => s.and(t),
                    0x29 => s.and(t).not(),
                    0x2A => s.or(t),
                    0x2B => s.or(t).not(),
                    0x2C => s.xor(t),
                    _ => s.xor(t).not(),
                };
                acc.l = r;
                r
            }
            // ------------------------------------------------------ divide
            0x30 | 0x31 | 0x34 | 0x35 => {
                // VRCP / VRCPL / VRSQ / VRSQL
                let low = instr & 1 != 0;
                let sqrt = instr & 4 != 0;
                let elem = self.vr[vt_i][e & 7];
                let input: i32 = if low && self.div_dp {
                    ((self.div_in as i32) << 16) | elem as i32
                } else {
                    elem as i16 as i32
                };
                let result = Self::divide(input, sqrt);
                self.div_dp = false;
                self.div_out = (result >> 16) as u16;
                acc.l = t;
                self.vr[vd_i][vs_i & 7] = result as u16;
                return;
            }
            0x32 | 0x36 => {
                // VRCPH / VRSQH
                let elem = self.vr[vt_i][e & 7];
                acc.l = t;
                self.div_dp = true;
                self.div_in = elem;
                self.vr[vd_i][vs_i & 7] = self.div_out;
                return;
            }
            0x33 => {
                // VMOV
                let de = vs_i & 7;
                acc.l = t;
                self.vr[vd_i][de] = t.to_array()[de];
                return;
            }
            // ------------------------------------------- reserved / nops
            0x12 | 0x16..=0x1C | 0x1E | 0x1F | 0x2E | 0x2F | 0x38..=0x3E => {
                // Unimplemented opcodes: ACC low = VS + VT, VD = 0.
                acc.l = s.add(t);
                zero
            }
            _ => {
                // VNOP (0x37) and VNULL (0x3F): no effect.
                return;
            }
        };
        out.store(&mut self.vr[vd_i]);
    }

    /// VMULQ / VMACQ / VRNDP / VRNDN, lane by lane.
    #[inline(never)]
    fn rare_mul<const F: u32>(&mut self, instr: u32, vs: VReg, t: VReg) -> VReg {
        let vs_i = ((instr >> 11) & 31) as usize;
        let mut out = [0u16; 8];
        match F {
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
            _ => {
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
        }
        out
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
                if op >= 1 && e & 1 == 0 && e + n <= 16 && a + n <= 0x1000 {
                    // Whole elements: one 16-byte register write.
                    let r = V::load(&self.vr[vt]);
                    let r = match op {
                        1 => r.with_lane(e >> 1, u16::from_be_bytes([dmem[a], dmem[a + 1]])),
                        2 => r
                            .with_lane(e >> 1, u16::from_be_bytes([dmem[a], dmem[a + 1]]))
                            .with_lane((e >> 1) + 1, u16::from_be_bytes([dmem[a + 2], dmem[a + 3]])),
                        _ if e == 0 || e == 8 => {
                            let d = V::load_bytes8(dmem[a..a + 8].try_into().unwrap()).bswap();
                            if e == 0 {
                                r.with_lo64(d)
                            } else {
                                r.with_hi64(d)
                            }
                        }
                        _ => {
                            let mut r = r;
                            for k in 0..4 {
                                r = r.with_lane((e >> 1) + k, u16::from_be_bytes([dmem[a + 2 * k], dmem[a + 2 * k + 1]]));
                            }
                            r
                        }
                    };
                    r.store(&mut self.vr[vt]);
                    return;
                }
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
                    V::load_bytes(dmem[a..a + 16].try_into().unwrap()).bswap().store(&mut self.vr[vt]);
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
                let a = (addr & 0xFFF) as usize;
                if e == 0 && a <= 0xFF8 {
                    // 8 consecutive bytes from addr (index = addr & 7).
                    let r = V::load_bytes8(dmem[a..a + 8].try_into().unwrap()).bytes_lo_shl8();
                    if op == 6 { r } else { r.shr1() }.store(&mut self.vr[vt]);
                    return;
                }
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
                if op == 3 && (e == 0 || e == 8) && a <= 0xFF8 {
                    let r = V::load(&self.vr[vt]).bswap();
                    let r = if e == 0 { r } else { r.hi64() };
                    r.store_bytes8((&mut dmem[a..a + 8]).try_into().unwrap());
                    return;
                }
                if (op == 1 || op == 2) && e & 1 == 0 && e + n <= 16 && a + n <= 0x1000 {
                    let r = &self.vr[vt];
                    dmem[a..a + 2].copy_from_slice(&r[e >> 1].to_be_bytes());
                    if op == 2 {
                        dmem[a + 2..a + 4].copy_from_slice(&r[(e >> 1) + 1].to_be_bytes());
                    }
                    return;
                }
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
                if e == 0 && addr & 15 == 0 {
                    // Aligned full-register store.
                    let a = (addr & 0xFF0) as usize;
                    V::load(&self.vr[vt]).bswap().store_bytes((&mut dmem[a..a + 16]).try_into().unwrap());
                    return;
                }
                let bytes = reg_bytes(&self.vr[vt]);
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
