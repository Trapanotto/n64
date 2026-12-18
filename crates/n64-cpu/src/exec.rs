//! EX stage: integer instruction decode and execution.

use crate::cop0::*;
use crate::mem::op;
use crate::{Cpu, ExDc};

// Total latencies (in PClocks) of the multi-cycle integer ops.
pub(crate) const MULT_CYCLES: u32 = 5;
pub(crate) const DMULT_CYCLES: u32 = 8;
pub(crate) const DIV_CYCLES: u32 = 37;
pub(crate) const DDIV_CYCLES: u32 = 69;

impl Cpu {
    /// Link address of JAL/JALR/BxxAL: the PC of the instruction following
    /// the link instruction in the pipeline (normally its delay slot), + 4.
    /// For a link instruction that itself sits in a delay slot this is the
    /// outer jump's target + 4.
    #[inline]
    fn link(&self, pc: u64) -> u64 {
        if self.icrf.valid {
            self.icrf.pc.wrapping_add(4)
        } else {
            pc.wrapping_add(8)
        }
    }

    #[inline]
    pub(crate) fn branch(&mut self, taken: bool, target: u64) {
        self.icrf.bd = true;
        if taken {
            // The delay slot (in RF) is at branch PC + 4.
            if target.wrapping_add(4) == self.icrf.pc {
                self.idle_flag = true;
            }
            self.pc = target;
        }
    }

    #[inline]
    pub(crate) fn branch_likely(&mut self, taken: bool, target: u64) {
        if taken {
            self.icrf.bd = true;
            self.pc = target;
        } else {
            // Nullify the delay slot.
            self.icrf.valid = false;
        }
    }

    #[inline]
    fn memop(&mut self, opc: u8, inst: u32, pc: u64, bd: bool, data: u64) {
        let rs = ((inst >> 21) & 31) as usize;
        let vaddr = self.gpr[rs].wrapping_add(inst as u16 as i16 as i64 as u64);
        self.exdc = ExDc { valid: true, bd, op: opc, rt: ((inst >> 16) & 31) as u8, pc, vaddr, data };
    }

    #[inline(always)]
    pub(crate) fn execute(&mut self, inst: u32, pc: u64, bd: bool) {
        let rs = ((inst >> 21) & 31) as usize;
        let rt = ((inst >> 16) & 31) as usize;
        let imm = inst as u16 as i16 as i64 as u64;
        let target = pc.wrapping_add(4).wrapping_add(imm << 2);
        let a = self.gpr[rs];
        let b = self.gpr[rt];
        match inst >> 26 {
            0x00 => self.special(inst, pc, bd),
            0x01 => self.regimm(inst, pc, bd),
            0x02 => {
                let t = (pc.wrapping_add(4) & !0x0FFF_FFFF) | ((inst as u64 & 0x03FF_FFFF) << 2);
                self.branch(true, t);
            }
            0x03 => {
                let t = (pc.wrapping_add(4) & !0x0FFF_FFFF) | ((inst as u64 & 0x03FF_FFFF) << 2);
                self.wgpr(31, self.link(pc));
                self.branch(true, t);
            }
            0x04 => self.branch(a == b, target),
            0x05 => self.branch(a != b, target),
            0x06 => self.branch((a as i64) <= 0, target),
            0x07 => self.branch((a as i64) > 0, target),
            0x08 => match (a as i32).checked_add(imm as i32) {
                Some(v) => self.wgpr(rt, v as i64 as u64),
                None => self.exc(EXC_OV, pc, bd),
            },
            0x09 => self.wgpr(rt, sext32(a.wrapping_add(imm))),
            0x0A => self.wgpr(rt, ((a as i64) < (imm as i64)) as u64),
            0x0B => self.wgpr(rt, (a < imm) as u64),
            0x0C => self.wgpr(rt, a & (inst as u64 & 0xFFFF)),
            0x0D => self.wgpr(rt, a | (inst as u64 & 0xFFFF)),
            0x0E => self.wgpr(rt, a ^ (inst as u64 & 0xFFFF)),
            0x0F => self.wgpr(rt, imm << 16),
            0x10 => self.cop0(inst, pc, bd),
            0x11 => self.cop1(inst, pc, bd),
            0x12 => self.cop2(inst, pc, bd),
            // COP3 does not exist: always RI, without the coprocessor index.
            0x13 => self.exc(EXC_RI, pc, bd),
            0x14 => self.branch_likely(a == b, target),
            0x15 => self.branch_likely(a != b, target),
            0x16 => self.branch_likely((a as i64) <= 0, target),
            0x17 => self.branch_likely((a as i64) > 0, target),
            0x18 => {
                if !self.allow64() {
                    return self.exc(EXC_RI, pc, bd);
                }
                match (a as i64).checked_add(imm as i64) {
                    Some(v) => self.wgpr(rt, v as u64),
                    None => self.exc(EXC_OV, pc, bd),
                }
            }
            0x19 => {
                if !self.allow64() {
                    return self.exc(EXC_RI, pc, bd);
                }
                self.wgpr(rt, a.wrapping_add(imm))
            }
            0x1A => self.memop64(op::LDL, inst, pc, bd, 0),
            0x1B => self.memop64(op::LDR, inst, pc, bd, 0),
            0x20 => self.memop(op::LB, inst, pc, bd, 0),
            0x21 => self.memop(op::LH, inst, pc, bd, 0),
            0x22 => self.memop(op::LWL, inst, pc, bd, 0),
            0x23 => self.memop(op::LW, inst, pc, bd, 0),
            0x24 => self.memop(op::LBU, inst, pc, bd, 0),
            0x25 => self.memop(op::LHU, inst, pc, bd, 0),
            0x26 => self.memop(op::LWR, inst, pc, bd, 0),
            0x27 => self.memop64(op::LWU, inst, pc, bd, 0),
            0x28 => self.memop(op::SB, inst, pc, bd, b),
            0x29 => self.memop(op::SH, inst, pc, bd, b),
            0x2A => self.memop(op::SWL, inst, pc, bd, b),
            0x2B => self.memop(op::SW, inst, pc, bd, b),
            0x2C => self.memop64(op::SDL, inst, pc, bd, b),
            0x2D => self.memop64(op::SDR, inst, pc, bd, b),
            0x2E => self.memop(op::SWR, inst, pc, bd, b),
            0x2F => {
                if !self.cp0_usable() {
                    return self.exception(EXC_CPU, pc, bd, 0, 0x180);
                }
                self.memop(op::CACHE, inst, pc, bd, 0)
            }
            0x30 => self.memop(op::LL, inst, pc, bd, 0),
            0x31 => {
                if !self.cu(1) {
                    return self.exception(EXC_CPU, pc, bd, 1, 0x180);
                }
                self.memop(op::LWC1, inst, pc, bd, 0)
            }
            0x32 | 0x36 | 0x3A | 0x3E => self.cop_unusable_or_ri(2, pc, bd),
            0x34 => self.memop64(op::LLD, inst, pc, bd, 0),
            0x35 => {
                if !self.cu(1) {
                    return self.exception(EXC_CPU, pc, bd, 1, 0x180);
                }
                self.memop(op::LDC1, inst, pc, bd, 0)
            }
            0x37 => self.memop64(op::LD, inst, pc, bd, 0),
            0x38 => self.memop(op::SC, inst, pc, bd, b),
            0x39 => {
                if !self.cu(1) {
                    return self.exception(EXC_CPU, pc, bd, 1, 0x180);
                }
                let d = self.fpr_s(rt) as u64;
                self.memop(op::SWC1, inst, pc, bd, d)
            }
            0x3C => self.memop64(op::SCD, inst, pc, bd, b),
            0x3D => {
                if !self.cu(1) {
                    return self.exception(EXC_CPU, pc, bd, 1, 0x180);
                }
                let d = self.fpr_d(rt);
                self.memop(op::SDC1, inst, pc, bd, d)
            }
            0x3F => self.memop64(op::SD, inst, pc, bd, b),
            _ => self.exc(EXC_RI, pc, bd),
        }
    }

    #[inline]
    fn memop64(&mut self, opc: u8, inst: u32, pc: u64, bd: bool, data: u64) {
        if !self.allow64() {
            return self.exc(EXC_RI, pc, bd);
        }
        self.memop(opc, inst, pc, bd, data)
    }

    #[inline]
    pub(crate) fn cu(&self, n: u32) -> bool {
        self.cp0[crate::cp0::STATUS] & (1 << (28 + n)) != 0
    }

    fn cop_unusable_or_ri(&mut self, n: u32, pc: u64, bd: bool) {
        if !self.cu(n) {
            self.exception(EXC_CPU, pc, bd, n, 0x180);
        } else {
            // Undefined instructions of a usable coprocessor raise RI with
            // Cause.CE still set to the coprocessor index.
            self.exception(EXC_RI, pc, bd, n, 0x180);
        }
    }

    /// COP2 does not exist on the VR4300; with CU2 set the move instructions
    /// access an internal latch.
    fn cop2(&mut self, inst: u32, pc: u64, bd: bool) {
        if !self.cu(2) {
            return self.exception(EXC_CPU, pc, bd, 2, 0x180);
        }
        let rt = ((inst >> 16) & 31) as usize;
        match (inst >> 21) & 31 {
            0 => self.wgpr(rt, sext32(self.cop2_latch)),
            1 => self.wgpr(rt, self.cop2_latch),
            2 => self.wgpr(rt, sext32(self.cop2_latch)),
            4..=6 => self.cop2_latch = self.gpr[rt],
            _ => self.exception(EXC_RI, pc, bd, 2, 0x180),
        }
    }

    fn regimm(&mut self, inst: u32, pc: u64, bd: bool) {
        let rs = ((inst >> 21) & 31) as usize;
        let a = self.gpr[rs];
        let imm = inst as u16 as i16 as i64 as u64;
        let target = pc.wrapping_add(4).wrapping_add(imm << 2);
        let neg = (a as i64) < 0;
        match (inst >> 16) & 31 {
            0x00 => self.branch(neg, target),
            0x01 => self.branch(!neg, target),
            0x02 => self.branch_likely(neg, target),
            0x03 => self.branch_likely(!neg, target),
            0x08 => self.trap((a as i64) >= (imm as i64), pc, bd),
            0x09 => self.trap(a >= imm, pc, bd),
            0x0A => self.trap((a as i64) < (imm as i64), pc, bd),
            0x0B => self.trap(a < imm, pc, bd),
            0x0C => self.trap(a == imm, pc, bd),
            0x0E => self.trap(a != imm, pc, bd),
            0x10 => {
                self.wgpr(31, self.link(pc));
                self.branch(neg, target)
            }
            0x11 => {
                self.wgpr(31, self.link(pc));
                self.branch(!neg, target)
            }
            0x12 => {
                self.wgpr(31, self.link(pc));
                self.branch_likely(neg, target)
            }
            0x13 => {
                self.wgpr(31, self.link(pc));
                self.branch_likely(!neg, target)
            }
            _ => self.exc(EXC_RI, pc, bd),
        }
    }

    #[inline]
    fn trap(&mut self, cond: bool, pc: u64, bd: bool) {
        if cond {
            self.exc(EXC_TR, pc, bd);
        }
    }

    #[allow(clippy::manual_checked_ops)]
    fn special(&mut self, inst: u32, pc: u64, bd: bool) {
        let rs = ((inst >> 21) & 31) as usize;
        let rt = ((inst >> 16) & 31) as usize;
        let rd = ((inst >> 11) & 31) as usize;
        let sa = (inst >> 6) & 31;
        let a = self.gpr[rs];
        let b = self.gpr[rt];
        let funct = inst & 63;
        // 64-bit-only functs.
        if matches!(funct, 0x14 | 0x16 | 0x17 | 0x1C..=0x1F | 0x2C..=0x2F | 0x38 | 0x3A..=0x3C | 0x3E | 0x3F)
            && !self.allow64()
        {
            return self.exc(EXC_RI, pc, bd);
        }
        match funct {
            0x00 => self.wgpr(rd, sext32(((b as u32) << sa) as u64)),
            0x02 => self.wgpr(rd, sext32(((b as u32) >> sa) as u64)),
            0x03 => self.wgpr(rd, sext32(((b as i64) >> sa) as u64)),
            0x04 => self.wgpr(rd, sext32(((b as u32) << (a & 31)) as u64)),
            0x06 => self.wgpr(rd, sext32(((b as u32) >> (a & 31)) as u64)),
            0x07 => self.wgpr(rd, sext32(((b as i64) >> (a & 31)) as u64)),
            0x08 => self.branch(true, a),
            0x09 => {
                self.wgpr(rd, self.link(pc));
                self.branch(true, a)
            }
            0x0C => self.exc(EXC_SYS, pc, bd),
            0x0D => self.exc(EXC_BP, pc, bd),
            0x0F => {}
            0x10 => self.wgpr(rd, self.hi),
            0x11 => self.hi = a,
            0x12 => self.wgpr(rd, self.lo),
            0x13 => self.lo = a,
            0x14 => self.wgpr(rd, b << (a & 63)),
            0x16 => self.wgpr(rd, b >> (a & 63)),
            0x17 => self.wgpr(rd, ((b as i64) >> (a & 63)) as u64),
            0x18 => {
                let p = (a as i32 as i64).wrapping_mul(b as i32 as i64);
                self.lo = sext32(p as u64);
                self.hi = sext32((p >> 32) as u64);
                self.stall += MULT_CYCLES - 1;
            }
            0x19 => {
                let p = (a as u32 as u64) * (b as u32 as u64);
                self.lo = sext32(p);
                self.hi = sext32(p >> 32);
                self.stall += MULT_CYCLES - 1;
            }
            0x1A => {
                let (n, d) = (a as i32, b as i32);
                if d == 0 {
                    self.lo = if n < 0 { 1 } else { u64::MAX };
                    self.hi = n as i64 as u64;
                } else {
                    self.lo = n.wrapping_div(d) as i64 as u64;
                    self.hi = n.wrapping_rem(d) as i64 as u64;
                }
                self.stall += DIV_CYCLES - 1;
            }
            0x1B => {
                let (n, d) = (a as u32, b as u32);
                if d == 0 {
                    self.lo = u64::MAX;
                    self.hi = sext32(n as u64);
                } else {
                    self.lo = sext32((n / d) as u64);
                    self.hi = sext32((n % d) as u64);
                }
                self.stall += DIV_CYCLES - 1;
            }
            0x1C => {
                let p = (a as i64 as i128).wrapping_mul(b as i64 as i128);
                self.lo = p as u64;
                self.hi = (p >> 64) as u64;
                self.stall += DMULT_CYCLES - 1;
            }
            0x1D => {
                let p = (a as u128) * (b as u128);
                self.lo = p as u64;
                self.hi = (p >> 64) as u64;
                self.stall += DMULT_CYCLES - 1;
            }
            0x1E => {
                let (n, d) = (a as i64, b as i64);
                if d == 0 {
                    self.lo = if n < 0 { 1 } else { u64::MAX };
                    self.hi = n as u64;
                } else {
                    self.lo = n.wrapping_div(d) as u64;
                    self.hi = n.wrapping_rem(d) as u64;
                }
                self.stall += DDIV_CYCLES - 1;
            }
            0x1F => {
                if b == 0 {
                    self.lo = u64::MAX;
                    self.hi = a;
                } else {
                    self.lo = a / b;
                    self.hi = a % b;
                }
                self.stall += DDIV_CYCLES - 1;
            }
            0x20 => match (a as i32).checked_add(b as i32) {
                Some(v) => self.wgpr(rd, v as i64 as u64),
                None => self.exc(EXC_OV, pc, bd),
            },
            0x21 => self.wgpr(rd, sext32(a.wrapping_add(b))),
            0x22 => match (a as i32).checked_sub(b as i32) {
                Some(v) => self.wgpr(rd, v as i64 as u64),
                None => self.exc(EXC_OV, pc, bd),
            },
            0x23 => self.wgpr(rd, sext32(a.wrapping_sub(b))),
            0x24 => self.wgpr(rd, a & b),
            0x25 => self.wgpr(rd, a | b),
            0x26 => self.wgpr(rd, a ^ b),
            0x27 => self.wgpr(rd, !(a | b)),
            0x2A => self.wgpr(rd, ((a as i64) < (b as i64)) as u64),
            0x2B => self.wgpr(rd, (a < b) as u64),
            0x2C => match (a as i64).checked_add(b as i64) {
                Some(v) => self.wgpr(rd, v as u64),
                None => self.exc(EXC_OV, pc, bd),
            },
            0x2D => self.wgpr(rd, a.wrapping_add(b)),
            0x2E => match (a as i64).checked_sub(b as i64) {
                Some(v) => self.wgpr(rd, v as u64),
                None => self.exc(EXC_OV, pc, bd),
            },
            0x2F => self.wgpr(rd, a.wrapping_sub(b)),
            0x30 => self.trap((a as i64) >= (b as i64), pc, bd),
            0x31 => self.trap(a >= b, pc, bd),
            0x32 => self.trap((a as i64) < (b as i64), pc, bd),
            0x33 => self.trap(a < b, pc, bd),
            0x34 => self.trap(a == b, pc, bd),
            0x36 => self.trap(a != b, pc, bd),
            0x38 => self.wgpr(rd, b << sa),
            0x3A => self.wgpr(rd, b >> sa),
            0x3B => self.wgpr(rd, ((b as i64) >> sa) as u64),
            0x3C => self.wgpr(rd, b << (sa + 32)),
            0x3E => self.wgpr(rd, b >> (sa + 32)),
            0x3F => self.wgpr(rd, ((b as i64) >> (sa + 32)) as u64),
            _ => self.exc(EXC_RI, pc, bd),
        }
    }

    /// Does `inst` (about to enter EX) read the destination of the load `ldop`
    /// that is about to enter DC? (load-use interlock)
    #[inline]
    pub(crate) fn load_use(&self, ldop: u8, dest: u32, inst: u32) -> bool {
        if ldop == op::LWC1 || ldop == op::LDC1 {
            return self.reads_fpr(inst, dest);
        }
        dest != 0 && reads_gpr(inst, dest)
    }

    fn reads_fpr(&self, inst: u32, f: u32) -> bool {
        let fr = self.cp0[crate::cp0::STATUS] & ST_FR != 0;
        let same = |x: u32| if fr { x == f } else { x >> 1 == f >> 1 };
        let ft = (inst >> 16) & 31;
        let fs = (inst >> 11) & 31;
        match inst >> 26 {
            0x11 => {
                let rs = (inst >> 21) & 31;
                match rs {
                    0 | 1 => same(fs),
                    16..=21 => same(fs) || same(ft),
                    _ => false,
                }
            }
            0x39 | 0x3D => same(ft),
            _ => false,
        }
    }
}

/// Does `inst` read GPR `r` as a source operand?
#[inline]
pub(crate) fn reads_gpr(inst: u32, r: u32) -> bool {
    let rs = (inst >> 21) & 31;
    let rt = (inst >> 16) & 31;
    let (use_rs, use_rt) = match inst >> 26 {
        0x00 => match inst & 63 {
            0x00 | 0x02 | 0x03 | 0x38 | 0x3A | 0x3B | 0x3C | 0x3E | 0x3F => (false, true),
            0x08 | 0x09 | 0x11 | 0x13 => (true, false),
            0x0C | 0x0D | 0x0F | 0x10 | 0x12 => (false, false),
            _ => (true, true),
        },
        0x01 => (true, false),
        0x02 | 0x03 | 0x0F => (false, false),
        0x04 | 0x05 | 0x14 | 0x15 => (true, true),
        0x10..=0x12 => {
            let sub = rs;
            (false, matches!(sub, 4..=6))
        }
        0x1A | 0x1B | 0x22 | 0x26 => (true, true),
        0x28..=0x2E | 0x38 | 0x3C | 0x3F => (true, true),
        _ => (true, false),
    };
    (use_rs && rs == r) || (use_rt && rt == r)
}
