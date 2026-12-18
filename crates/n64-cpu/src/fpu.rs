//! CP1 — VR4300 floating point unit.
//!
//! Host arithmetic is only used for the round-to-nearest-even result. The
//! exact relation between the infinitely precise result and that value is
//! then recomputed in software (TwoSum for add/sub, exact 128-bit integer
//! comparisons for mul/div/sqrt), which yields the IEEE inexact flag and the
//! correctly rounded result for all four rounding modes, independently of the
//! host FPU state (works identically on wasm32).

use crate::cop0::*;
use crate::Cpu;
use core::cmp::Ordering;
use core::ops::{Add, Div, Mul, Neg, Sub};

pub(crate) const FCR31_MASK: u32 = 0x0183_FFFF;
pub(crate) const FCR0: u32 = 0x0A00;

const C_E: u32 = 1 << 17;
const C_V: u32 = 1 << 16;
const C_Z: u32 = 1 << 15;
const C_O: u32 = 1 << 14;
const C_U: u32 = 1 << 13;
const C_I: u32 = 1 << 12;
const CAUSE_MASK: u32 = 0x3F000;
const FS_BIT: u32 = 1 << 24;
pub(crate) const COND_BIT: u32 = 1 << 23;

/// Per-operation FP environment.
pub(crate) struct Fx {
    rm: u32,
    fs: bool,
    /// Enable bits moved to the cause bit positions.
    en: u32,
    cause: u32,
}

impl Fx {
    fn new(fcr31: u32) -> Self {
        Fx { rm: fcr31 & 3, fs: fcr31 & FS_BIT != 0, en: (fcr31 & 0xF80) << 5, cause: 0 }
    }
}

pub(crate) trait Fp:
    Copy + PartialOrd + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self> + Neg<Output = Self>
{
    const DNAN: Self;
    const MAXV: Self;
    const MINP: Self;
    const INF: Self;
    const LAT_ADD: u32;
    const LAT_MUL: u32;
    const LAT_DIV: u32;
    fn isneg(self) -> bool;
    fn isnan(self) -> bool;
    fn isinf(self) -> bool;
    fn issub(self) -> bool;
    fn iszero(self) -> bool;
    fn issnan(self) -> bool;
    fn up(self) -> Self;
    fn down(self) -> Self;
    fn wide(self) -> f64;
    fn fsqrt(self) -> Self;
    fn fabs(self) -> Self;
    fn szero(neg: bool) -> Self;
    fn from_i64(i: i64) -> Self;
    /// Arithmetic source operand; `ft` selects the ft-field semantics.
    fn read(cpu: &Cpu, r: usize, ft: bool) -> Self;
    fn write(cpu: &mut Cpu, r: usize, v: Self);
    /// CVT.S from this format (None = unimplemented).
    fn cvt_s(x: &mut Fx, a: Self) -> Option<f32>;
    /// CVT.D from this format (None = unimplemented).
    fn cvt_d(x: &mut Fx, a: Self) -> Option<f64>;
}

impl Fp for f32 {
    const DNAN: f32 = f32::from_bits(0x7FBF_FFFF);
    const MAXV: f32 = f32::MAX;
    const MINP: f32 = f32::MIN_POSITIVE;
    const INF: f32 = f32::INFINITY;
    const LAT_ADD: u32 = 3;
    const LAT_MUL: u32 = 5;
    const LAT_DIV: u32 = 29;
    #[inline]
    fn isneg(self) -> bool {
        self.is_sign_negative()
    }
    #[inline]
    fn isnan(self) -> bool {
        self.is_nan()
    }
    #[inline]
    fn isinf(self) -> bool {
        self.is_infinite()
    }
    #[inline]
    fn issub(self) -> bool {
        self.is_subnormal()
    }
    #[inline]
    fn iszero(self) -> bool {
        self == 0.0
    }
    #[inline]
    fn issnan(self) -> bool {
        self.is_nan() && self.to_bits() & 0x0040_0000 != 0
    }
    fn up(self) -> Self {
        self.next_up()
    }
    fn down(self) -> Self {
        self.next_down()
    }
    #[inline]
    fn wide(self) -> f64 {
        self as f64
    }
    fn fsqrt(self) -> Self {
        self.sqrt()
    }
    fn fabs(self) -> Self {
        self.abs()
    }
    fn szero(neg: bool) -> Self {
        if neg {
            -0.0
        } else {
            0.0
        }
    }
    fn from_i64(i: i64) -> Self {
        i as f32
    }
    #[inline]
    fn read(cpu: &Cpu, r: usize, ft: bool) -> Self {
        f32::from_bits(cpu.fop_src(r, ft) as u32)
    }
    #[inline]
    fn write(cpu: &mut Cpu, r: usize, v: Self) {
        cpu.fop_dst(r, v.to_bits() as u64)
    }
    fn cvt_s(x: &mut Fx, _a: Self) -> Option<f32> {
        x.cause |= C_E;
        None
    }
    fn cvt_d(x: &mut Fx, a: Self) -> Option<f64> {
        if !check1(x, a) {
            return Some(f64::DNAN);
        }
        Some(a as f64)
    }
}

impl Fp for f64 {
    const DNAN: f64 = f64::from_bits(0x7FF7_FFFF_FFFF_FFFF);
    const MAXV: f64 = f64::MAX;
    const MINP: f64 = f64::MIN_POSITIVE;
    const INF: f64 = f64::INFINITY;
    const LAT_ADD: u32 = 3;
    const LAT_MUL: u32 = 8;
    const LAT_DIV: u32 = 58;
    #[inline]
    fn isneg(self) -> bool {
        self.is_sign_negative()
    }
    #[inline]
    fn isnan(self) -> bool {
        self.is_nan()
    }
    #[inline]
    fn isinf(self) -> bool {
        self.is_infinite()
    }
    #[inline]
    fn issub(self) -> bool {
        self.is_subnormal()
    }
    #[inline]
    fn iszero(self) -> bool {
        self == 0.0
    }
    #[inline]
    fn issnan(self) -> bool {
        self.is_nan() && self.to_bits() & 0x0008_0000_0000_0000 != 0
    }
    fn up(self) -> Self {
        self.next_up()
    }
    fn down(self) -> Self {
        self.next_down()
    }
    #[inline]
    fn wide(self) -> f64 {
        self
    }
    fn fsqrt(self) -> Self {
        self.sqrt()
    }
    fn fabs(self) -> Self {
        self.abs()
    }
    fn szero(neg: bool) -> Self {
        if neg {
            -0.0
        } else {
            0.0
        }
    }
    fn from_i64(i: i64) -> Self {
        i as f64
    }
    #[inline]
    fn read(cpu: &Cpu, r: usize, ft: bool) -> Self {
        f64::from_bits(cpu.fop_src(r, ft))
    }
    #[inline]
    fn write(cpu: &mut Cpu, r: usize, v: Self) {
        cpu.fop_dst(r, v.to_bits())
    }
    fn cvt_s(x: &mut Fx, a: Self) -> Option<f32> {
        if !check1(x, a) {
            return Some(f32::DNAN);
        }
        if a.is_infinite() || a == 0.0 {
            return Some(a as f32);
        }
        let r = a as f32;
        if r.is_infinite() {
            return Some(overflow(x, a < 0.0));
        }
        let rw = r as f64;
        let dir = if a > rw {
            1
        } else if a < rw {
            -1
        } else {
            0
        };
        Some(finish(x, r, dir))
    }
    fn cvt_d(x: &mut Fx, _a: Self) -> Option<f64> {
        x.cause |= C_E;
        None
    }
}

// ---------------------------------------------------------------------------
// Exact comparison helpers (all f32/f64 values are exactly representable as
// f64, so these work for both formats).

#[inline]
fn decomp(x: f64) -> (u128, i32) {
    let b = x.to_bits();
    let e = ((b >> 52) & 0x7FF) as i32;
    let f = b & ((1 << 52) - 1);
    if e == 0 {
        (f as u128, -1074)
    } else {
        ((f | (1 << 52)) as u128, e - 1075)
    }
}

/// Compare m1·2^e1 with m2·2^e2.
fn cmp_exact(m1: u128, e1: i32, m2: u128, e2: i32) -> Ordering {
    if m1 == 0 || m2 == 0 {
        return m1.cmp(&m2);
    }
    if e1 >= e2 {
        let s = (e1 - e2) as u32;
        if s >= m1.leading_zeros() {
            Ordering::Greater
        } else {
            (m1 << s).cmp(&m2)
        }
    } else {
        let s = (e2 - e1) as u32;
        if s >= m2.leading_zeros() {
            Ordering::Less
        } else {
            m1.cmp(&(m2 << s))
        }
    }
}

/// Direction of the exact value relative to `r`, given |exact| vs |r|.
#[inline]
fn mag_dir(o: Ordering, neg: bool) -> i32 {
    match o {
        Ordering::Equal => 0,
        Ordering::Greater => {
            if neg {
                -1
            } else {
                1
            }
        }
        Ordering::Less => {
            if neg {
                1
            } else {
                -1
            }
        }
    }
}

fn cmp_mul(a: f64, b: f64, r: f64) -> Ordering {
    let (ma, ea) = decomp(a);
    let (mb, eb) = decomp(b);
    let (mr, er) = decomp(r);
    cmp_exact(ma * mb, ea + eb, mr, er)
}

fn cmp_div(a: f64, b: f64, r: f64) -> Ordering {
    // |a|/|b| vs |r|  <=>  |a| vs |r|·|b|
    let (ma, ea) = decomp(a);
    let (mb, eb) = decomp(b);
    let (mr, er) = decomp(r);
    cmp_exact(ma, ea, mr * mb, er + eb)
}

fn cmp_sqrt(a: f64, r: f64) -> Ordering {
    let (ma, ea) = decomp(a);
    let (mr, er) = decomp(r);
    cmp_exact(ma, ea, mr * mr, 2 * er)
}

// ---------------------------------------------------------------------------
// Rounding / exception logic.

fn round_dir<F: Fp>(r: F, dir: i32, rm: u32) -> F {
    if dir == 0 {
        return r;
    }
    match rm {
        1 => {
            if r.iszero() {
                r
            } else if !r.isneg() && dir < 0 {
                r.down()
            } else if r.isneg() && dir > 0 {
                r.up()
            } else {
                r
            }
        }
        2 => {
            if dir > 0 {
                r.up()
            } else {
                r
            }
        }
        3 => {
            if dir < 0 {
                r.down()
            } else {
                r
            }
        }
        _ => r,
    }
}

fn overflow<F: Fp>(x: &mut Fx, neg: bool) -> F {
    x.cause |= C_O | C_I;
    let mag = match x.rm {
        0 => F::INF,
        1 => F::MAXV,
        2 => {
            if neg {
                F::MAXV
            } else {
                F::INF
            }
        }
        _ => {
            if neg {
                F::INF
            } else {
                F::MAXV
            }
        }
    };
    if neg {
        -mag
    } else {
        mag
    }
}

/// Apply the rounding mode to the RNE result `r` (finite) whose exact value
/// lies in direction `dir` from it; raise I/O/U/E as the VR4300 does.
fn finish<F: Fp>(x: &mut Fx, r: F, dir: i32) -> F {
    let v = round_dir(r, dir, x.rm);
    if v.isinf() {
        return overflow(x, v.isneg());
    }
    if dir != 0 {
        x.cause |= C_I;
    }
    let tiny = v.issub()
        || (v.iszero() && dir != 0)
        || (v.fabs() == F::MINP && (r.issub() || (dir != 0 && (dir < 0) != v.isneg())));
    if tiny {
        if !x.fs || x.en & (C_U | C_I) != 0 {
            x.cause |= C_E;
            return v;
        }
        x.cause |= C_U | C_I;
        return match x.rm {
            2 if !v.isneg() => F::MINP,
            3 if v.isneg() => -F::MINP,
            _ => F::szero(v.isneg()),
        };
    }
    v
}

/// VR4300 operand check: denormals and quiet NaNs are unimplemented,
/// signalling NaNs raise Invalid. Returns true if the operand is ordinary.
#[inline]
fn check1<F: Fp>(x: &mut Fx, a: F) -> bool {
    if a.issub() {
        x.cause |= C_E;
        return false;
    }
    if a.isnan() {
        x.cause |= if a.issnan() { C_V } else { C_E };
        return false;
    }
    true
}

#[inline]
fn check2<F: Fp>(x: &mut Fx, a: F, b: F) -> bool {
    let ca = check1(x, a);
    let cb = check1(x, b);
    ca && cb
}

fn f_add<F: Fp>(x: &mut Fx, a: F, b: F) -> F {
    if !check2(x, a, b) {
        return F::DNAN;
    }
    if a.isinf() || b.isinf() {
        if a.isinf() && b.isinf() && a.isneg() != b.isneg() {
            x.cause |= C_V;
            return F::DNAN;
        }
        return a + b;
    }
    let s = a + b;
    if s.isinf() {
        return overflow(x, s.isneg());
    }
    if s.iszero() {
        return F::szero(if a.isneg() == b.isneg() { a.isneg() } else { x.rm == 3 });
    }
    let bb = s - a;
    let err = (a - (s - bb)) + (b - bb);
    let dir = if err.iszero() {
        0
    } else if err.isneg() {
        -1
    } else {
        1
    };
    finish(x, s, dir)
}

fn f_mul<F: Fp>(x: &mut Fx, a: F, b: F) -> F {
    if !check2(x, a, b) {
        return F::DNAN;
    }
    if (a.isinf() && b.iszero()) || (a.iszero() && b.isinf()) {
        x.cause |= C_V;
        return F::DNAN;
    }
    let r = a * b;
    if a.isinf() || b.isinf() || a.iszero() || b.iszero() {
        return r;
    }
    if r.isinf() {
        return overflow(x, r.isneg());
    }
    let neg = a.isneg() != b.isneg();
    let dir = if r.iszero() {
        if neg {
            -1
        } else {
            1
        }
    } else {
        mag_dir(cmp_mul(a.wide(), b.wide(), r.wide()), neg)
    };
    finish(x, r, dir)
}

fn f_div<F: Fp>(x: &mut Fx, a: F, b: F) -> F {
    if !check2(x, a, b) {
        return F::DNAN;
    }
    if (a.isinf() && b.isinf()) || (a.iszero() && b.iszero()) {
        x.cause |= C_V;
        return F::DNAN;
    }
    if a.isinf() || b.isinf() || a.iszero() {
        return a / b;
    }
    if b.iszero() {
        x.cause |= C_Z;
        return a / b;
    }
    let r = a / b;
    if r.isinf() {
        return overflow(x, r.isneg());
    }
    let neg = a.isneg() != b.isneg();
    let dir = if r.iszero() {
        if neg {
            -1
        } else {
            1
        }
    } else {
        mag_dir(cmp_div(a.wide(), b.wide(), r.wide()), neg)
    };
    finish(x, r, dir)
}

fn f_sqrt<F: Fp>(x: &mut Fx, a: F) -> F {
    if !check1(x, a) {
        return F::DNAN;
    }
    if a.iszero() {
        return a;
    }
    if a.isneg() {
        x.cause |= C_V;
        return F::DNAN;
    }
    if a.isinf() {
        return a;
    }
    let r = a.fsqrt();
    let dir = mag_dir(cmp_sqrt(a.wide(), r.wide()), false);
    finish(x, r, dir)
}

/// Float → integer conversion. `long` selects .L (64-bit) vs .W.
fn f_to_int<F: Fp>(x: &mut Fx, a: F, mode: u32, long: bool) -> Option<i64> {
    if a.issub() || a.isnan() || a.isinf() {
        x.cause |= C_E;
        return None;
    }
    let w = a.wide();
    let r = match mode {
        0 => w.round_ties_even(),
        1 => w.trunc(),
        2 => w.ceil(),
        _ => w.floor(),
    };
    let out_of_range = if long {
        r.abs() >= 9_007_199_254_740_992.0
    } else {
        !(-2_147_483_648.0..=2_147_483_647.0).contains(&r)
    };
    if out_of_range {
        x.cause |= C_E;
        return None;
    }
    if r != w {
        x.cause |= C_I;
    }
    Some(r as i64)
}

/// Integer → float conversion with rounding.
fn f_from_int<F: Fp>(x: &mut Fx, i: i64) -> F {
    let r = F::from_i64(i);
    let back = r.wide() as i128;
    let diff = i as i128 - back;
    let dir = diff.signum() as i32;
    finish(x, r, dir)
}

fn f_compare<F: Fp>(x: &mut Fx, a: F, b: F, cond: u32) -> bool {
    if a.isnan() || b.isnan() {
        if a.issnan() || b.issnan() || cond & 8 != 0 {
            x.cause |= C_V;
        }
        return cond & 1 != 0;
    }
    (cond & 2 != 0 && a == b) || (cond & 4 != 0 && a < b)
}

enum FRes<F> {
    Same(F),
    S(f32),
    D(f64),
    W(i64),
    L(i64),
    Cond(bool),
}

impl Cpu {
    #[inline]
    fn fr(&self) -> bool {
        self.cp0[crate::cp0::STATUS] & ST_FR != 0
    }

    /// 32-bit FPR view (MTC1/MFC1/LWC1/SWC1 and single/word formats).
    #[inline]
    pub(crate) fn fpr_s(&self, r: usize) -> u32 {
        if self.fr() || r & 1 == 0 {
            self.fpr[r] as u32
        } else {
            (self.fpr[r & !1] >> 32) as u32
        }
    }

    #[inline]
    pub(crate) fn set_fpr_s(&mut self, r: usize, v: u32) {
        if self.fr() || r & 1 == 0 {
            self.fpr[r] = (self.fpr[r] & 0xFFFF_FFFF_0000_0000) | v as u64;
        } else {
            let e = r & !1;
            self.fpr[e] = (self.fpr[e] & 0xFFFF_FFFF) | ((v as u64) << 32);
        }
    }

    /// 64-bit FPR view (with FR=0 the odd register number selects its even pair).
    #[inline]
    pub(crate) fn fpr_d(&self, r: usize) -> u64 {
        if self.fr() {
            self.fpr[r]
        } else {
            self.fpr[r & !1]
        }
    }

    #[inline]
    pub(crate) fn set_fpr_d(&mut self, r: usize, v: u64) {
        if self.fr() {
            self.fpr[r] = v
        } else {
            self.fpr[r & !1] = v
        }
    }

    /// Source operand of an arithmetic/conversion instruction: the whole
    /// 64-bit register. With FR=0 the low bit of the fs index is ignored
    /// (the ft index is used as-is).
    #[inline]
    pub(crate) fn fop_src(&self, r: usize, ft: bool) -> u64 {
        self.fpr[if self.fr() || ft { r } else { r & !1 }]
    }

    /// Destination of an arithmetic/conversion instruction: always the
    /// register named by fd (even with FR=0), all 64 bits written (32-bit
    /// results are zero-extended).
    #[inline]
    pub(crate) fn fop_dst(&mut self, r: usize, v: u64) {
        self.fpr[r] = v;
    }

    pub(crate) fn cop1(&mut self, inst: u32, pc: u64, bd: bool) {
        if !self.cu(1) {
            return self.exception(EXC_CPU, pc, bd, 1, 0x180);
        }
        let rt = ((inst >> 16) & 31) as usize;
        let fs = ((inst >> 11) & 31) as usize;
        match (inst >> 21) & 31 {
            0 => {
                let v = self.fpr_s(fs) as i32 as u64;
                self.wgpr(rt, v)
            }
            1 => {
                if !self.allow64() {
                    return self.exc(EXC_RI, pc, bd);
                }
                let v = self.fpr_d(fs);
                self.wgpr(rt, v)
            }
            2 => {
                let v = match fs {
                    0 => FCR0,
                    31 => self.fcr31,
                    _ => 0,
                };
                self.wgpr(rt, v as i32 as u64)
            }
            4 => self.set_fpr_s(fs, self.gpr[rt] as u32),
            5 => {
                if !self.allow64() {
                    return self.exc(EXC_RI, pc, bd);
                }
                self.set_fpr_d(fs, self.gpr[rt])
            }
            6 => {
                if fs == 31 {
                    self.fcr31 = self.gpr[rt] as u32 & FCR31_MASK;
                    let c = self.fcr31;
                    if c & C_E != 0 || c & ((c & 0xF80) << 5) != 0 {
                        self.exc(EXC_FPE, pc, bd);
                    }
                }
            }
            8 => {
                let c = self.fcr31 & COND_BIT != 0;
                let imm = inst as u16 as i16 as i64 as u64;
                let target = pc.wrapping_add(4).wrapping_add(imm << 2);
                match rt & 3 {
                    0 => self.branch(!c, target),
                    1 => self.branch(c, target),
                    2 => self.branch_likely(!c, target),
                    _ => self.branch_likely(c, target),
                }
            }
            16 => self.fpu_op::<f32>(inst, pc, bd),
            17 => self.fpu_op::<f64>(inst, pc, bd),
            20 | 21 => self.fpu_int_op(inst, pc, bd),
            _ => self.fpu_unimplemented(pc, bd),
        }
    }

    fn fpu_unimplemented(&mut self, pc: u64, bd: bool) {
        self.fcr31 = (self.fcr31 & !CAUSE_MASK) | C_E;
        self.exc(EXC_FPE, pc, bd);
    }

    /// Commit cause bits; returns true if the result may be written.
    fn fpu_commit(&mut self, x: &Fx, pc: u64, bd: bool) -> bool {
        let cause = if x.cause & C_E != 0 { C_E } else { x.cause };
        self.fcr31 = (self.fcr31 & !CAUSE_MASK) | cause;
        if cause & (C_E | x.en) != 0 {
            self.exc(EXC_FPE, pc, bd);
            return false;
        }
        self.fcr31 |= (cause >> 10) & 0x7C;
        true
    }

    fn fpu_op<F: Fp>(&mut self, inst: u32, pc: u64, bd: bool) {
        let funct = inst & 63;
        let ft = ((inst >> 16) & 31) as usize;
        let fs = ((inst >> 11) & 31) as usize;
        let fd = ((inst >> 6) & 31) as usize;
        if funct == 6 {
            // MOV.fmt: plain 64-bit copy, no exceptions.
            let a = self.fop_src(fs, false);
            self.fop_dst(fd, a);
            return;
        }
        let mut x = Fx::new(self.fcr31);
        let a = F::read(self, fs, false);
        let b = F::read(self, ft, true);
        let rm = x.rm;
        let (res, lat) = match funct {
            0 => (FRes::Same(f_add(&mut x, a, b)), F::LAT_ADD),
            1 => (FRes::Same(f_add(&mut x, a, -b)), F::LAT_ADD),
            2 => (FRes::Same(f_mul(&mut x, a, b)), F::LAT_MUL),
            3 => (FRes::Same(f_div(&mut x, a, b)), F::LAT_DIV),
            4 => (FRes::Same(f_sqrt(&mut x, a)), F::LAT_DIV),
            5 | 7 => {
                let v = if check1(&mut x, a) {
                    if funct == 5 {
                        a.fabs()
                    } else {
                        -a
                    }
                } else {
                    F::DNAN
                };
                (FRes::Same(v), 1)
            }
            8..=11 => match f_to_int(&mut x, a, funct - 8, true) {
                Some(v) => (FRes::L(v), 5),
                None => (FRes::L(0), 5),
            },
            12..=15 => match f_to_int(&mut x, a, funct - 12, false) {
                Some(v) => (FRes::W(v), 5),
                None => (FRes::W(0), 5),
            },
            32 => match F::cvt_s(&mut x, a) {
                Some(v) => (FRes::S(v), 2),
                None => (FRes::S(0.0), 2),
            },
            33 => match F::cvt_d(&mut x, a) {
                Some(v) => (FRes::D(v), 1),
                None => (FRes::D(0.0), 1),
            },
            36 => match f_to_int(&mut x, a, rm, false) {
                Some(v) => (FRes::W(v), 5),
                None => (FRes::W(0), 5),
            },
            37 => match f_to_int(&mut x, a, rm, true) {
                Some(v) => (FRes::L(v), 5),
                None => (FRes::L(0), 5),
            },
            48..=63 => (FRes::Cond(f_compare(&mut x, a, b, funct & 15)), 1),
            _ => {
                x.cause |= C_E;
                (FRes::W(0), 1)
            }
        };
        if !self.fpu_commit(&x, pc, bd) {
            return;
        }
        match res {
            FRes::Same(v) => F::write(self, fd, v),
            FRes::S(v) => self.fop_dst(fd, v.to_bits() as u64),
            FRes::D(v) => self.fop_dst(fd, v.to_bits()),
            FRes::W(v) => self.fop_dst(fd, v as u32 as u64),
            FRes::L(v) => self.fop_dst(fd, v as u64),
            FRes::Cond(c) => {
                if c {
                    self.fcr31 |= COND_BIT
                } else {
                    self.fcr31 &= !COND_BIT
                }
            }
        }
        self.stall += lat - 1;
    }

    fn fpu_int_op(&mut self, inst: u32, pc: u64, bd: bool) {
        let funct = inst & 63;
        let fs = ((inst >> 11) & 31) as usize;
        let fd = ((inst >> 6) & 31) as usize;
        let long = (inst >> 21) & 31 == 21;
        let i = if long { self.fop_src(fs, false) as i64 } else { self.fop_src(fs, false) as u32 as i32 as i64 };
        let mut x = Fx::new(self.fcr31);
        if long && (i >> 55) != 0 && (i >> 55) != -1 {
            x.cause |= C_E;
        }
        let res: FRes<f32> = match funct {
            32 if x.cause == 0 => FRes::S(f_from_int::<f32>(&mut x, i)),
            33 if x.cause == 0 => FRes::D(f_from_int::<f64>(&mut x, i)),
            _ => {
                x.cause |= C_E;
                FRes::W(0)
            }
        };
        if !self.fpu_commit(&x, pc, bd) {
            return;
        }
        match res {
            FRes::S(v) => self.fop_dst(fd, v.to_bits() as u64),
            FRes::D(v) => self.fop_dst(fd, v.to_bits()),
            _ => {}
        }
        self.stall += 4;
    }
}

#[cfg(test)]
pub(crate) mod soft {
    //! Direct access to the soft-float core for unit tests.
    use super::*;
    pub fn env(fcr31: u32) -> Fx {
        Fx::new(fcr31)
    }
    pub fn cause(x: &Fx) -> u32 {
        x.cause
    }
    pub fn add<F: Fp>(x: &mut Fx, a: F, b: F) -> F {
        f_add(x, a, b)
    }
    pub fn mul<F: Fp>(x: &mut Fx, a: F, b: F) -> F {
        f_mul(x, a, b)
    }
    pub fn div<F: Fp>(x: &mut Fx, a: F, b: F) -> F {
        f_div(x, a, b)
    }
    pub fn sqrt<F: Fp>(x: &mut Fx, a: F) -> F {
        f_sqrt(x, a)
    }
}

/// Normal or zero (not subnormal, infinite or NaN).
#[inline(always)]
fn plain_s(a: f32) -> bool {
    let e = a.to_bits() >> 23 & 0xFF;
    e != 0xFF && (e != 0 || a.to_bits() << 1 == 0)
}

impl Cpu {
    /// Common COP1 arithmetic in single (`fmt` S) and word (`fmt` W) format
    /// whose outcome is easy to establish: round to nearest, ordinary
    /// operands and result, no exception. Exactly the result of `cop1` for
    /// those cases (cause / flag bits, COND, destination, stall). Returns
    /// the instruction's cycle count, or 0 (nothing changed) if `cop1` must
    /// run it. COP1 must be usable.
    #[inline]
    pub(crate) fn cop1_fast(&mut self, inst: u32) -> u32 {
        let fcr = self.fcr31;
        let funct = inst & 63;
        let ft = ((inst >> 16) & 31) as usize;
        let fs = ((inst >> 11) & 31) as usize;
        let fd = ((inst >> 6) & 31) as usize;
        // Commit a result with cause `inexact ? I : 0` (see `fpu_commit`).
        macro_rules! commit {
            ($inexact:expr) => {{
                if $inexact {
                    if fcr & 0x80 != 0 {
                        // Inexact enabled: exception.
                        return 0;
                    }
                    self.fcr31 = (fcr & !CAUSE_MASK) | C_I | (C_I >> 10);
                } else {
                    self.fcr31 = fcr & !CAUSE_MASK;
                }
            }};
        }
        if fcr & 3 != 0 {
            return 0;
        }
        if (inst >> 21) & 31 == 20 {
            // CVT.S.W / CVT.D.W
            let i = self.fop_src(fs, false) as u32 as i32;
            match funct {
                32 => {
                    let r = i as f32;
                    commit!(r as f64 != i as f64);
                    self.fop_dst(fd, r.to_bits() as u64);
                }
                33 => {
                    commit!(false);
                    self.fop_dst(fd, (i as f64).to_bits());
                }
                _ => return 0,
            }
            return 5;
        }
        let a = f32::from_bits(self.fop_src(fs, false) as u32);
        match funct {
            0..=3 => {
                let b = f32::from_bits(self.fop_src(ft, true) as u32);
                if !plain_s(a) || !plain_s(b) {
                    return 0;
                }
                let (r, inexact, lat) = match funct {
                    0 | 1 => {
                        let b = if funct == 1 { -b } else { b };
                        let s = a + b;
                        if s == 0.0 {
                            // (`f_add`: exact zero, sign by the operands.)
                            let neg = a.is_sign_negative() && b.is_sign_negative();
                            (if neg { -0.0 } else { 0.0 }, false, f32::LAT_ADD)
                        } else {
                            let bb = s - a;
                            let err = (a - (s - bb)) + (b - bb);
                            (s, err != 0.0, f32::LAT_ADD)
                        }
                    }
                    2 => {
                        if a == 0.0 || b == 0.0 {
                            (a * b, false, f32::LAT_MUL)
                        } else {
                            // The product of two f32 is exact in f64.
                            let p = a as f64 * b as f64;
                            let r = p as f32;
                            if r == 0.0 {
                                return 0;
                            }
                            (r, r as f64 != p, f32::LAT_MUL)
                        }
                    }
                    _ => {
                        if b == 0.0 {
                            return 0;
                        }
                        if a == 0.0 {
                            (a / b, false, f32::LAT_DIV)
                        } else {
                            let r = a / b;
                            if r == 0.0 {
                                return 0;
                            }
                            // r·b is exact in f64: r is exact iff r·b == a.
                            (r, r as f64 * b as f64 != a as f64, f32::LAT_DIV)
                        }
                    }
                };
                // Infinite, subnormal, or the smallest normal (tininess
                // depends on the direction): leave it to `finish`.
                if r != 0.0 && !(r.abs() > f32::MIN_POSITIVE && r.is_finite()) {
                    return 0;
                }
                commit!(inexact);
                self.fop_dst(fd, r.to_bits() as u64);
                lat
            }
            5 | 7 => {
                if a.is_subnormal() || a.is_nan() {
                    return 0;
                }
                commit!(false);
                let r = if funct == 5 { a.abs() } else { -a };
                self.fop_dst(fd, r.to_bits() as u64);
                1
            }
            6 => {
                let v = self.fop_src(fs, false);
                self.fop_dst(fd, v);
                1
            }
            13 | 36 => {
                // TRUNC.W.S / CVT.W.S (round to nearest).
                if a.is_subnormal() || !a.is_finite() {
                    return 0;
                }
                let w = a as f64;
                let r = if funct == 13 { w.trunc() } else { w.round_ties_even() };
                if !(-2_147_483_648.0..=2_147_483_647.0).contains(&r) {
                    return 0;
                }
                commit!(r != w);
                self.fop_dst(fd, r as i64 as u32 as u64);
                5
            }
            33 => {
                if a.is_subnormal() || a.is_nan() {
                    return 0;
                }
                commit!(false);
                self.fop_dst(fd, (a as f64).to_bits());
                1
            }
            48..=63 => {
                let b = f32::from_bits(self.fop_src(ft, true) as u32);
                if a.is_nan() || b.is_nan() {
                    return 0;
                }
                let c = (funct & 2 != 0 && a == b) || (funct & 4 != 0 && a < b);
                let f = fcr & !CAUSE_MASK;
                self.fcr31 = if c { f | COND_BIT } else { f & !COND_BIT };
                1
            }
            _ => 0,
        }
    }
}
