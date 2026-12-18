//! Block-stepped RSP core for `Accuracy::Performance` ([`Rsp::run_perf`]).
//!
//! IMEM is split on demand into basic blocks: straight-line runs that end
//! after a jump/branch and its delay slot, after an instruction that can be
//! observed from outside (MFC0, MTC0, BREAK), or at a length limit. Every
//! block's cycle cost (load-use interlocks included) and the load-latency
//! state it leaves behind are computed when it is built, so a block runs as
//! a plain sequence of predecoded operations without per-cycle checks.
//!
//! The block timing is the exact cycle model of [`Rsp::run`] evaluated in
//! closed form, and the run loop only takes the block path when nothing
//! observable can happen inside the block:
//! * an SP DMA row that would complete inside the block (or its branch
//!   bubble) is handled by stepping the exact core up to that row;
//! * host time (`RspHost::tick_n`) is advanced before the block runs, and the
//!   only instructions that look at it (COP0 accesses) end their block, so
//!   they see the exact time of their cycle;
//! * a pending delay slot or bubble, single-step mode, a branch in a delay
//!   slot and the tail of a batch that would end inside a block ending in a
//!   COP0 access/BREAK all use the exact core.
//!
//! The one approximation: a block without COP0 access/BREAK that is longer
//! than the rest of a batch still runs completely, and the extra cycles
//! (`Rsp::debt`) are taken from the next batch. The RSP can therefore be up
//! to one block ahead of the time the rest of the machine assumes, but the
//! total number of RSP cycles and everything the RSP itself observes are
//! those of the exact model.

use crate::vu::shuffle_class;
use crate::{reads_mask, Rsp, RspHost};

/// Polling-loop iterations skipped (coverage of the differential tests).
#[cfg(test)]
pub(crate) static POLL_SKIPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Maximum block length in instructions.
pub(crate) const MAXLEN: usize = 64;

/// Dense operation kind of a predecoded instruction: `K` for scalar
/// operations, [`K_VU`] + funct for vector computational operations,
/// [`K_LWC2`] / [`K_SWC2`] + op for vector loads / stores.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
enum K {
    Nop,
    Sll,
    Srl,
    Sra,
    Sllv,
    Srlv,
    Srav,
    Jr,
    Jalr,
    Break,
    Addu,
    Subu,
    And,
    Or,
    Xor,
    Nor,
    Slt,
    Sltu,
    Bltz,
    Bgez,
    Bltzal,
    Bgezal,
    J,
    Jal,
    Beq,
    Bne,
    Blez,
    Bgtz,
    Addiu,
    Slti,
    Sltiu,
    Andi,
    Ori,
    Xori,
    Lui,
    Mfc0,
    Mtc0,
    Mfc2,
    Cfc2,
    Mtc2,
    Ctc2,
    Lb,
    Lh,
    Lw,
    Lbu,
    Lhu,
    Sb,
    Sh,
    Sw,
}

const K_VU: u8 = 64;
const K_LWC2: u8 = 128;
const K_SWC2: u8 = 144;

/// Scalar kinds as `u8` constants (match patterns).
mod k {
    use super::K;
    pub const NOP: u8 = K::Nop as u8;
    pub const SLL: u8 = K::Sll as u8;
    pub const SRL: u8 = K::Srl as u8;
    pub const SRA: u8 = K::Sra as u8;
    pub const SLLV: u8 = K::Sllv as u8;
    pub const SRLV: u8 = K::Srlv as u8;
    pub const SRAV: u8 = K::Srav as u8;
    pub const JR: u8 = K::Jr as u8;
    pub const JALR: u8 = K::Jalr as u8;
    pub const BREAK: u8 = K::Break as u8;
    pub const ADDU: u8 = K::Addu as u8;
    pub const SUBU: u8 = K::Subu as u8;
    pub const AND: u8 = K::And as u8;
    pub const OR: u8 = K::Or as u8;
    pub const XOR: u8 = K::Xor as u8;
    pub const NOR: u8 = K::Nor as u8;
    pub const SLT: u8 = K::Slt as u8;
    pub const SLTU: u8 = K::Sltu as u8;
    pub const BLTZ: u8 = K::Bltz as u8;
    pub const BGEZ: u8 = K::Bgez as u8;
    pub const BLTZAL: u8 = K::Bltzal as u8;
    pub const BGEZAL: u8 = K::Bgezal as u8;
    pub const J: u8 = K::J as u8;
    pub const JAL: u8 = K::Jal as u8;
    pub const BEQ: u8 = K::Beq as u8;
    pub const BNE: u8 = K::Bne as u8;
    pub const BLEZ: u8 = K::Blez as u8;
    pub const BGTZ: u8 = K::Bgtz as u8;
    pub const ADDIU: u8 = K::Addiu as u8;
    pub const SLTI: u8 = K::Slti as u8;
    pub const SLTIU: u8 = K::Sltiu as u8;
    pub const ANDI: u8 = K::Andi as u8;
    pub const ORI: u8 = K::Ori as u8;
    pub const XORI: u8 = K::Xori as u8;
    pub const LUI: u8 = K::Lui as u8;
    pub const MFC0: u8 = K::Mfc0 as u8;
    pub const MTC0: u8 = K::Mtc0 as u8;
    pub const MFC2: u8 = K::Mfc2 as u8;
    pub const CFC2: u8 = K::Cfc2 as u8;
    pub const MTC2: u8 = K::Mtc2 as u8;
    pub const CTC2: u8 = K::Ctc2 as u8;
    pub const LB: u8 = K::Lb as u8;
    pub const LH: u8 = K::Lh as u8;
    pub const LW: u8 = K::Lw as u8;
    pub const LBU: u8 = K::Lbu as u8;
    pub const LHU: u8 = K::Lhu as u8;
    pub const SB: u8 = K::Sb as u8;
    pub const SH: u8 = K::Sh as u8;
    pub const SW: u8 = K::Sw as u8;
}

/// One predecoded instruction with its operand fields extracted.
///
/// `a`/`b`/`c` are rs/rt/rd; for vector computational operations they are
/// the element-selection class, vt and e.
/// `imm` is the sign-extended immediate (zero-extended for ANDI/ORI/XORI,
/// shifted for LUI), the shift amount, the branch/jump target address, the
/// link address (JALR) or the element (MFC2/MTC2). `w` is the instruction
/// word, or the link address for JAL/BLTZAL/BGEZAL.
#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct POp {
    pub k: u8,
    pub a: u8,
    pub b: u8,
    pub c: u8,
    pub imm: u32,
    pub w: u32,
}

/// GPR read mask and load-latency mask (GPR written with load latency) of
/// one instruction, as used by the interlock of [`Rsp::run`].
#[derive(Clone, Copy, Default)]
pub(crate) struct Tim {
    pub reads: u32,
    pub load: u32,
}

const F_BRANCH: u8 = 1;
const F_SPECIAL: u8 = 2;
const F_SLOW: u8 = 4;
/// A self-loop that only reads state (see [`is_poll_op`]): while nothing
/// outside the RSP changes, an iteration that leaves the GPRs unchanged is
/// repeated identically, so the following iterations can be skipped.
const F_POLL: u8 = 8;

/// A basic block starting at some IMEM word (`len == 0`: not built).
#[derive(Clone, Copy, Default)]
pub(crate) struct Blk {
    len: u8,
    flags: u8,
    /// Cycles from the block's first cycle to the last instruction's
    /// execute cycle, when entered with no load latency pending.
    cost: u16,
    /// GPRs read by the first two instructions (entry interlock check).
    r01: u32,
    /// Load-latency masks after the last instruction (no entry latency).
    lm: u32,
    lm2: u32,
}

const C_NORMAL: u8 = 0;
const C_BRANCH: u8 = 1;
const C_SPECIAL: u8 = 2;
/// MFC0 of an SP register: no host time involved, so it need not end its
/// block, but the block must not run past the end of a batch (its result
/// can depend on what the CPU does at that time).
const C_SPREAD: u8 = 3;

/// Operations allowed in an `F_POLL` block besides its branch: their only
/// effect is writing a GPR, from GPRs, DMEM and SP registers (and not the
/// semaphore, whose read sets it).
fn is_poll_op(op: &POp) -> bool {
    match op.k {
        k::NOP | k::SLL..=k::SRAV | k::ADDU..=k::SLTU | k::ADDIU..=k::LUI | k::LB..=k::LHU => true,
        k::MFC0 => op.c < 7,
        _ => false,
    }
}

/// Predecode `instr` at IMEM byte address `cur`. Returns the operation, its
/// class (normal / jump-branch / externally observable) and timing masks.
fn pdecode(instr: u32, cur: u32) -> (POp, u8, Tim) {
    let rs = (instr >> 21) & 31;
    let rt = (instr >> 16) & 31;
    let rd = (instr >> 11) & 31;
    let sa = (instr >> 6) & 31;
    let simm = instr as i16 as i32 as u32;
    let zimm = instr & 0xFFFF;
    let btarget = (cur + 4).wrapping_add(simm << 2) & 0xFFC;
    let link = (cur + 8) & 0xFFC;
    let mut op = POp { k: 0, a: rs as u8, b: rt as u8, c: rd as u8, imm: simm, w: instr };
    let mut class = C_NORMAL;
    let mut load = 0u32;
    // Kind for an instruction whose only effect is writing GPR `reg`.
    let w = |reg: u32, k: K| if reg == 0 { K::Nop } else { k };
    let kind = match instr >> 26 {
        0x00 => match instr & 63 {
            0x00 => {
                op.imm = sa;
                w(rd, K::Sll)
            }
            0x02 => {
                op.imm = sa;
                w(rd, K::Srl)
            }
            0x03 => {
                op.imm = sa;
                w(rd, K::Sra)
            }
            0x04 => w(rd, K::Sllv),
            0x06 => w(rd, K::Srlv),
            0x07 => w(rd, K::Srav),
            0x08 => {
                class = C_BRANCH;
                K::Jr
            }
            0x09 => {
                class = C_BRANCH;
                op.imm = link;
                K::Jalr
            }
            0x0D => {
                class = C_SPECIAL;
                K::Break
            }
            0x20 | 0x21 => w(rd, K::Addu),
            0x22 | 0x23 => w(rd, K::Subu),
            0x24 => w(rd, K::And),
            0x25 => w(rd, K::Or),
            0x26 => w(rd, K::Xor),
            0x27 => w(rd, K::Nor),
            0x2A => w(rd, K::Slt),
            0x2B => w(rd, K::Sltu),
            _ => K::Nop,
        },
        0x01 => {
            class = C_BRANCH;
            op.imm = btarget;
            op.w = link;
            match rt & 0x11 {
                0x00 => K::Bltz,
                0x01 => K::Bgez,
                0x10 => K::Bltzal,
                _ => K::Bgezal,
            }
        }
        0x02 | 0x03 => {
            class = C_BRANCH;
            op.imm = (instr << 2) & 0xFFC;
            op.w = link;
            if instr >> 26 == 2 {
                K::J
            } else {
                K::Jal
            }
        }
        0x04..=0x07 => {
            class = C_BRANCH;
            op.imm = btarget;
            [K::Beq, K::Bne, K::Blez, K::Bgtz][(instr >> 26) as usize - 4]
        }
        0x08 | 0x09 => w(rt, K::Addiu),
        0x0A => w(rt, K::Slti),
        0x0B => w(rt, K::Sltiu),
        0x0C => {
            op.imm = zimm;
            w(rt, K::Andi)
        }
        0x0D => {
            op.imm = zimm;
            w(rt, K::Ori)
        }
        0x0E => {
            op.imm = zimm;
            w(rt, K::Xori)
        }
        0x0F => {
            op.imm = instr << 16;
            w(rt, K::Lui)
        }
        0x10 => match rs {
            0x00 => {
                class = if rd < 8 { C_SPREAD } else { C_SPECIAL };
                load = (1 << rt) & !1;
                K::Mfc0
            }
            0x04 => {
                class = C_SPECIAL;
                K::Mtc0
            }
            _ => K::Nop,
        },
        0x12 => {
            op.imm = (instr >> 7) & 15;
            if instr & (1 << 25) != 0 {
                let e = (instr >> 21) & 15;
                op.a = shuffle_class(e);
                op.c = e as u8;
                op.k = match instr & 63 {
                    0x37 | 0x3F => k::NOP,
                    f => K_VU + f as u8,
                };
                return (op, class, Tim { reads: reads_mask(instr), load });
            } else {
                match rs {
                    0x00 | 0x02 if rt != 0 => {
                        load = 1 << rt;
                        if rs == 0 {
                            K::Mfc2
                        } else {
                            K::Cfc2
                        }
                    }
                    0x04 => K::Mtc2,
                    0x06 => K::Ctc2,
                    _ => K::Nop,
                }
            }
        }
        0x20 | 0x21 | 0x23 | 0x24 | 0x25 | 0x27 if rt != 0 => {
            load = 1 << rt;
            match instr >> 26 {
                0x20 => K::Lb,
                0x21 => K::Lh,
                0x24 => K::Lbu,
                0x25 => K::Lhu,
                _ => K::Lw,
            }
        }
        0x28 => K::Sb,
        0x29 => K::Sh,
        0x2B => K::Sw,
        0x32 | 0x3A => {
            op.k = match rd {
                0..=9 | 11 => (if instr >> 26 == 0x32 { K_LWC2 } else { K_SWC2 }) + rd as u8,
                10 if instr >> 26 == 0x3A => K_SWC2 + 10,
                _ => k::NOP,
            };
            return (op, class, Tim { reads: reads_mask(instr), load });
        }
        _ => K::Nop,
    };
    op.k = kind as u8;
    (op, class, Tim { reads: reads_mask(instr), load })
}

// ------------------------------------------------------------ DMEM access

#[inline(always)]
fn rd8(m: &[u8; 0x2000], a: u32) -> u32 {
    m[(a & 0xFFF) as usize] as u32
}
#[inline(always)]
fn rd16(m: &[u8; 0x2000], a: u32) -> u32 {
    let i = (a & 0xFFF) as usize;
    if i < 0xFFF {
        u16::from_be_bytes([m[i], m[i + 1]]) as u32
    } else {
        (rd8(m, a) << 8) | rd8(m, a.wrapping_add(1))
    }
}
#[inline(always)]
fn rd32(m: &[u8; 0x2000], a: u32) -> u32 {
    let i = (a & 0xFFF) as usize;
    if i <= 0xFFC {
        u32::from_be_bytes([m[i], m[i + 1], m[i + 2], m[i + 3]])
    } else {
        (rd16(m, a) << 16) | rd16(m, a.wrapping_add(2))
    }
}
#[inline(always)]
fn wr8(m: &mut [u8; 0x2000], a: u32, v: u32) {
    m[(a & 0xFFF) as usize] = v as u8;
}
#[inline(always)]
fn wr16(m: &mut [u8; 0x2000], a: u32, v: u32) {
    let i = (a & 0xFFF) as usize;
    if i < 0xFFF {
        m[i..i + 2].copy_from_slice(&(v as u16).to_be_bytes());
    } else {
        wr8(m, a, v >> 8);
        wr8(m, a.wrapping_add(1), v);
    }
}
#[inline(always)]
fn wr32(m: &mut [u8; 0x2000], a: u32, v: u32) {
    let i = (a & 0xFFF) as usize;
    if i <= 0xFFC {
        m[i..i + 4].copy_from_slice(&v.to_be_bytes());
    } else {
        wr16(m, a, v >> 16);
        wr16(m, a.wrapping_add(2), v);
    }
}

// ------------------------------------------------------------ run loop

impl Rsp {
    /// Like [`Rsp::run`] (`n` RSP cycles, ending early after a cycle for
    /// which `host.stop()` is true), but executes whole basic blocks; see
    /// the module documentation of `perf.rs` for the timing contract. Used
    /// by `Accuracy::Performance`.
    pub fn run_perf<H: RspHost>(&mut self, host: &mut H, n: u32) {
        if self.dec_dirty {
            self.redecode_all();
        }
        let mut left = n;
        // Cycles already run at the end of the previous batch.
        let d = self.debt.min(left);
        if d != 0 {
            self.debt -= d;
            left -= d;
            host.tick_n(d);
        }
        while left != 0 {
            if self.halted {
                self.run_halted(host, left);
                return;
            }
            if self.after_jump | (self.stall != 0) | self.sstep {
                if self.step_exact(host, 1) {
                    return;
                }
                left -= 1;
                continue;
            }
            let w = ((self.pc >> 2) & 0x3FF) as usize;
            let mut b = self.pblk[w];
            if b.len == 0 {
                b = self.build_block(w);
            }
            if b.flags & F_SLOW != 0 {
                if self.step_exact(host, 1) {
                    return;
                }
                left -= 1;
                continue;
            }
            let len = b.len as usize;
            let (lm, lm2) = (self.load_mask, self.load_mask2);
            let (cost, lmo, lm2o) = if (lm | lm2) != 0 && ((lm | lm2) & b.r01 != 0 || len == 1) {
                self.timing(w, len, lm, lm2)
            } else {
                (b.cost as u32, b.lm, b.lm2)
            };
            let branch = (b.flags & F_BRANCH != 0) as u32;
            let _ = branch;
            if self.dma_busy {
                // While an SP DMA row is in flight the address registers
                // count with every cycle, so run exactly up to its end
                // (rows are short: at most 516 cycles).
                let k = self.dma_timer.min(left);
                if self.step_exact(host, k) {
                    return;
                }
                left -= k;
                continue;
            }
            let special = b.flags & F_SPECIAL != 0;
            if special && cost > left {
                // The batch ends before its COP0 access/BREAK.
                self.step_exact(host, left);
                return;
            }

            let poll = b.flags & F_POLL != 0;
            let gpr0 = if poll { self.gpr } else { [0; 32] };
            host.tick_n(cost);
            self.cycles += cost as u64;
            if self.dma_busy {
                self.dma_timer -= cost;
            }
            self.exec_block(w, len, host);
            self.load_mask = lmo;
            self.load_mask2 = lm2o;
            let taken = self.after_jump;
            self.pc = if taken { self.next_pc } else { ((w + len) * 4) as u32 & 0xFFC };
            self.next_pc = (self.pc + 4) & 0xFFC;
            let mut spent = cost;
            if special {
                if self.sstep {
                    self.halted = true;
                }
                let stop = host.stop();
                if stop || self.halted {
                    if taken {
                        // The bubble after the delay slot is still to come.
                        self.after_jump = false;
                        self.stall = 1;
                    }
                    if stop {
                        return;
                    }
                    left -= cost;
                    continue;
                }
            }
            if taken {
                // Taken-branch bubble.
                self.after_jump = false;
                host.tick_n(1);
                self.cycles += 1;
                if self.dma_busy {
                    self.dma_timer -= 1;
                }
                self.load_mask2 = self.load_mask;
                self.load_mask = 0;
                spent += 1;
            }
            if spent > left {
                self.debt = spent - left;
                return;
            }
            left -= spent;
            if poll && taken && self.gpr == gpr0 && self.load_mask == lm && self.load_mask2 == lm2 {
                // Fixed point of a polling loop: the next iterations are
                // identical as long as no SP DMA row completes (the CPU
                // cannot act inside a batch). Skip whole iterations that
                // fit in the batch and end before the next DMA row.
                let mut k = left / spent;
                if self.dma_busy {
                    k = k.min((self.dma_timer - 1) / spent);
                }
                let c = k * spent;
                #[cfg(test)]
                POLL_SKIPS.fetch_add(k as u64, std::sync::atomic::Ordering::Relaxed);
                host.tick_n(c);
                self.cycles += c as u64;
                if self.dma_busy {
                    self.dma_timer -= c;
                }
                left -= c;
            }
        }
    }

    /// `k` cycles of the exact core; true if the batch must end
    /// (`host.stop()`).
    #[inline(never)]
    fn step_exact<H: RspHost>(&mut self, host: &mut H, k: u32) -> bool {
        self.run(host, k);
        host.stop()
    }

    #[inline(always)]
    fn imem_word(&self, w: usize) -> u32 {
        let a = 0x1000 + (w & 0x3FF) * 4;
        u32::from_be_bytes([self.mem[a], self.mem[a + 1], self.mem[a + 2], self.mem[a + 3]])
    }

    /// Exact timing of the `len` instructions at word `w` entered with load
    /// latency masks (`lm`, `lm2`): returns the cycles up to the last
    /// instruction's execute cycle and the masks after it. Same interlock
    /// rule as [`Rsp::run`]: an instruction reading a GPR loaded by the
    /// instruction executed 1 or 2 cycles earlier waits until 3 cycles after
    /// that load.
    fn timing(&self, w: usize, len: usize, lm: u32, lm2: u32) -> (u32, u32, u32) {
        // Execute cycle and load mask of the previous two instructions; the
        // entry masks belong to cycles 0 and -1.
        let (mut tp, mut mp) = (0i32, lm);
        let (mut tpp, mut mpp) = (-1i32, lm2);
        for i in 0..len {
            let t = self.ptim[(w + i) & 0x3FF];
            let mut c = tp + 1;
            if t.reads & mp != 0 {
                c = tp + 3;
            } else if t.reads & mpp != 0 {
                c = c.max(tpp + 3);
            }
            tpp = tp;
            mpp = mp;
            tp = c;
            mp = t.load;
        }
        let lm2_out = if tpp == tp - 1 { mpp } else { 0 };
        (tp as u32, mp, lm2_out)
    }

    #[inline(never)]
    fn build_block(&mut self, w0: usize) -> Blk {
        let mut len = 0usize;
        let mut flags = 0u8;
        let mut w = w0;
        loop {
            let (op, class, tim) = pdecode(self.imem_word(w), (w * 4) as u32);
            self.pops[w] = op;
            self.ptim[w] = tim;
            len += 1;
            if class == C_BRANCH {
                if w == 0x3FF {
                    // Delay slot wraps around IMEM.
                    flags |= F_SLOW;
                    break;
                }
                let (op2, c2, t2) = pdecode(self.imem_word(w + 1), ((w + 1) * 4) as u32);
                self.pops[w + 1] = op2;
                self.ptim[w + 1] = t2;
                len += 1;
                flags |= F_BRANCH;
                if c2 == C_BRANCH {
                    flags |= F_SLOW;
                } else if c2 != C_NORMAL {
                    flags |= F_SPECIAL;
                }
                // Self-loop of state reads?
                let br = self.pops[w];
                let cond = matches!(br.k, k::BEQ | k::BNE | k::BLEZ | k::BGTZ | k::BLTZ | k::BGEZ | k::J);
                if flags & F_SLOW == 0
                    && cond
                    && br.imm == (w0 * 4) as u32
                    && (w0..w0 + len).all(|i| i == w || is_poll_op(&self.pops[i]))
                {
                    flags |= F_POLL;
                }
                break;
            }
            if class == C_SPECIAL {
                flags |= F_SPECIAL;
                break;
            }
            if class == C_SPREAD {
                flags |= F_SPECIAL;
            }
            if len >= MAXLEN - 2 || w == 0x3FF {
                break;
            }
            w += 1;
        }
        let (cost, lm, lm2) = self.timing(w0, len, 0, 0);
        let r01 = self.ptim[w0].reads | if len > 1 { self.ptim[w0 + 1].reads } else { 0 };
        let b = Blk { len: len as u8, flags, cost: cost as u16, r01, lm, lm2 };
        self.pblk[w0] = b;
        b
    }

    /// IMEM words [w0, w0 + n) (mod 1024) changed: drop every block that may
    /// contain one of them.
    pub(crate) fn perf_invalidate(&mut self, w0: usize, n: usize) {
        if n >= 0x400 - MAXLEN {
            self.pblk.fill(Blk::default());
            return;
        }
        for s in (w0 + 0x400 - (MAXLEN - 1))..(w0 + 0x400 + n) {
            self.pblk[s & 0x3FF].len = 0;
        }
    }

    /// Execute the block of `len` instructions at word `w0`. Branches set
    /// `next_pc` / `after_jump` like the exact handlers; timing and PC are
    /// handled by the caller.
    #[inline(always)]
    fn exec_block<H: RspHost>(&mut self, w0: usize, len: usize, host: &mut H) {
        // The accumulator stays in registers for the whole block (nothing
        // else in a block reads or writes it).
        let mut acc = self.vu.load_acc();
        for i in w0..w0 + len {
            let op = self.pops[i & 0x3FF];
            let (a, b, c) = (op.a as usize & 31, op.b as usize & 31, op.c as usize & 31);
            let g = &mut self.gpr;
            crate::dispatch!(op.k,
                F => {
                    // Vector computational op: element selection, then the op.
                    let t = self.vu.operand_dyn(op.a, b, c & 15);
                    self.vu.compute::<F>(&mut acc, op.w, t)
                },
                L => {
                    let dmem: &[u8; 0x1000] = self.mem[..0x1000].try_into().unwrap();
                    self.vu.load_op::<L>(op.w, g[a], dmem)
                },
                S => {
                    let dmem: &mut [u8; 0x1000] = (&mut self.mem[..0x1000]).try_into().unwrap();
                    self.vu.store_op::<S>(op.w, g[a], dmem)
                },
                {
                k::SLL => g[c] = g[b] << (op.imm & 31),
                k::SRL => g[c] = g[b] >> (op.imm & 31),
                k::SRA => g[c] = ((g[b] as i32) >> (op.imm & 31)) as u32,
                k::SLLV => g[c] = g[b] << (g[a] & 31),
                k::SRLV => g[c] = g[b] >> (g[a] & 31),
                k::SRAV => g[c] = ((g[b] as i32) >> (g[a] & 31)) as u32,
                k::ADDU => g[c] = g[a].wrapping_add(g[b]),
                k::SUBU => g[c] = g[a].wrapping_sub(g[b]),
                k::AND => g[c] = g[a] & g[b],
                k::OR => g[c] = g[a] | g[b],
                k::XOR => g[c] = g[a] ^ g[b],
                k::NOR => g[c] = !(g[a] | g[b]),
                k::SLT => g[c] = ((g[a] as i32) < (g[b] as i32)) as u32,
                k::SLTU => g[c] = (g[a] < g[b]) as u32,
                k::ADDIU => g[b] = g[a].wrapping_add(op.imm),
                k::SLTI => g[b] = ((g[a] as i32) < (op.imm as i32)) as u32,
                k::SLTIU => g[b] = (g[a] < op.imm) as u32,
                k::ANDI => g[b] = g[a] & op.imm,
                k::ORI => g[b] = g[a] | op.imm,
                k::XORI => g[b] = g[a] ^ op.imm,
                k::LUI => g[b] = op.imm,
                k::JR => {
                    self.next_pc = g[a] & 0xFFC;
                    self.after_jump = true;
                }
                k::JALR => {
                    let s = g[a];
                    g[c] = op.imm;
                    g[0] = 0;
                    self.next_pc = s & 0xFFC;
                    self.after_jump = true;
                }
                k::J => {
                    self.next_pc = op.imm;
                    self.after_jump = true;
                }
                k::JAL => {
                    g[31] = op.w;
                    self.next_pc = op.imm;
                    self.after_jump = true;
                }
                k::BEQ => {
                    let cnd = g[a] == g[b];
                    self.branch(cnd, op.imm)
                }
                k::BNE => {
                    let cnd = g[a] != g[b];
                    self.branch(cnd, op.imm)
                }
                k::BLEZ => {
                    let cnd = g[a] as i32 <= 0;
                    self.branch(cnd, op.imm)
                }
                k::BGTZ => {
                    let cnd = g[a] as i32 > 0;
                    self.branch(cnd, op.imm)
                }
                k::BLTZ => {
                    let cnd = (g[a] as i32) < 0;
                    self.branch(cnd, op.imm)
                }
                k::BGEZ => {
                    let cnd = g[a] as i32 >= 0;
                    self.branch(cnd, op.imm)
                }
                k::BLTZAL => {
                    let s = g[a];
                    g[31] = op.w;
                    self.branch((s as i32) < 0, op.imm);
                }
                k::BGEZAL => {
                    let s = g[a];
                    g[31] = op.w;
                    self.branch(s as i32 >= 0, op.imm);
                }
                k::BREAK => {
                    self.halted = true;
                    self.broke = true;
                    if self.intr_break {
                        host.set_sp_interrupt(true);
                    }
                }
                k::MFC0 => {
                    let v = self.cop0_read(c & 15, host);
                    self.gpr[b] = v;
                    self.gpr[0] = 0;
                }
                k::MTC0 => {
                    let t = g[b];
                    self.cop0_write(c & 15, t, host);
                }
                k::MFC2 => g[b] = self.vu.mfc2(c, op.imm as usize),
                k::CFC2 => g[b] = self.vu.cfc2(c),
                k::MTC2 => self.vu.mtc2(c, op.imm as usize, g[b]),
                k::CTC2 => self.vu.ctc2(c, g[b]),
                k::LB => g[b] = rd8(&self.mem, g[a].wrapping_add(op.imm)) as i8 as i32 as u32,
                k::LH => g[b] = rd16(&self.mem, g[a].wrapping_add(op.imm)) as i16 as i32 as u32,
                k::LW => g[b] = rd32(&self.mem, g[a].wrapping_add(op.imm)),
                k::LBU => g[b] = rd8(&self.mem, g[a].wrapping_add(op.imm)),
                k::LHU => g[b] = rd16(&self.mem, g[a].wrapping_add(op.imm)),
                k::SB => wr8(&mut self.mem, g[a].wrapping_add(op.imm), g[b]),
                k::SH => wr16(&mut self.mem, g[a].wrapping_add(op.imm), g[b]),
                k::SW => wr32(&mut self.mem, g[a].wrapping_add(op.imm), g[b]),
                k::NOP => {}
                }
            );
        }
        self.vu.store_acc(&acc);
    }

    #[inline(always)]
    fn branch(&mut self, cond: bool, target: u32) {
        if cond {
            self.next_pc = target;
            self.after_jump = true;
        }
    }
}

#[cfg(test)]
mod tests;

/// `dispatch!(kind, F => vector op, L => LWC2, S => SWC2, { scalar arms })`:
/// one flat `match` over all kinds, the vector arms instantiated for every
/// funct / load-store op (`F`, `L`, `S` are consts in their bodies).
#[macro_export]
#[doc(hidden)]
macro_rules! dispatch {
    ($k:expr, $F:ident => $vb:expr, $L:ident => $lb:expr, $S:ident => $sb:expr, { $($arms:tt)* }) => {
        match $k {
            $($arms)*
            64 => { const $F: u32 = 0; $vb }
            65 => { const $F: u32 = 1; $vb }
            66 => { const $F: u32 = 2; $vb }
            67 => { const $F: u32 = 3; $vb }
            68 => { const $F: u32 = 4; $vb }
            69 => { const $F: u32 = 5; $vb }
            70 => { const $F: u32 = 6; $vb }
            71 => { const $F: u32 = 7; $vb }
            72 => { const $F: u32 = 8; $vb }
            73 => { const $F: u32 = 9; $vb }
            74 => { const $F: u32 = 10; $vb }
            75 => { const $F: u32 = 11; $vb }
            76 => { const $F: u32 = 12; $vb }
            77 => { const $F: u32 = 13; $vb }
            78 => { const $F: u32 = 14; $vb }
            79 => { const $F: u32 = 15; $vb }
            80 => { const $F: u32 = 16; $vb }
            81 => { const $F: u32 = 17; $vb }
            82 => { const $F: u32 = 18; $vb }
            83 => { const $F: u32 = 19; $vb }
            84 => { const $F: u32 = 20; $vb }
            85 => { const $F: u32 = 21; $vb }
            86 => { const $F: u32 = 22; $vb }
            87 => { const $F: u32 = 23; $vb }
            88 => { const $F: u32 = 24; $vb }
            89 => { const $F: u32 = 25; $vb }
            90 => { const $F: u32 = 26; $vb }
            91 => { const $F: u32 = 27; $vb }
            92 => { const $F: u32 = 28; $vb }
            93 => { const $F: u32 = 29; $vb }
            94 => { const $F: u32 = 30; $vb }
            95 => { const $F: u32 = 31; $vb }
            96 => { const $F: u32 = 32; $vb }
            97 => { const $F: u32 = 33; $vb }
            98 => { const $F: u32 = 34; $vb }
            99 => { const $F: u32 = 35; $vb }
            100 => { const $F: u32 = 36; $vb }
            101 => { const $F: u32 = 37; $vb }
            102 => { const $F: u32 = 38; $vb }
            103 => { const $F: u32 = 39; $vb }
            104 => { const $F: u32 = 40; $vb }
            105 => { const $F: u32 = 41; $vb }
            106 => { const $F: u32 = 42; $vb }
            107 => { const $F: u32 = 43; $vb }
            108 => { const $F: u32 = 44; $vb }
            109 => { const $F: u32 = 45; $vb }
            110 => { const $F: u32 = 46; $vb }
            111 => { const $F: u32 = 47; $vb }
            112 => { const $F: u32 = 48; $vb }
            113 => { const $F: u32 = 49; $vb }
            114 => { const $F: u32 = 50; $vb }
            115 => { const $F: u32 = 51; $vb }
            116 => { const $F: u32 = 52; $vb }
            117 => { const $F: u32 = 53; $vb }
            118 => { const $F: u32 = 54; $vb }
            119 => { const $F: u32 = 55; $vb }
            120 => { const $F: u32 = 56; $vb }
            121 => { const $F: u32 = 57; $vb }
            122 => { const $F: u32 = 58; $vb }
            123 => { const $F: u32 = 59; $vb }
            124 => { const $F: u32 = 60; $vb }
            125 => { const $F: u32 = 61; $vb }
            126 => { const $F: u32 = 62; $vb }
            127 => { const $F: u32 = 63; $vb }
            128 => { const $L: u32 = 0; $lb }
            129 => { const $L: u32 = 1; $lb }
            130 => { const $L: u32 = 2; $lb }
            131 => { const $L: u32 = 3; $lb }
            132 => { const $L: u32 = 4; $lb }
            133 => { const $L: u32 = 5; $lb }
            134 => { const $L: u32 = 6; $lb }
            135 => { const $L: u32 = 7; $lb }
            136 => { const $L: u32 = 8; $lb }
            137 => { const $L: u32 = 9; $lb }
            138 => { const $L: u32 = 10; $lb }
            139 => { const $L: u32 = 11; $lb }
            144 => { const $S: u32 = 0; $sb }
            145 => { const $S: u32 = 1; $sb }
            146 => { const $S: u32 = 2; $sb }
            147 => { const $S: u32 = 3; $sb }
            148 => { const $S: u32 = 4; $sb }
            149 => { const $S: u32 = 5; $sb }
            150 => { const $S: u32 = 6; $sb }
            151 => { const $S: u32 = 7; $sb }
            152 => { const $S: u32 = 8; $sb }
            153 => { const $S: u32 = 9; $sb }
            154 => { const $S: u32 = 10; $sb }
            155 => { const $S: u32 = 11; $sb }
            _ => {}
        }
    };
}
