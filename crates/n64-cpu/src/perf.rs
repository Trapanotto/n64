//! `Accuracy::Performance` interpreter: [`Cpu::run_perf`].
//!
//! Runs whole instructions exactly like [`Cpu::step_instr`] (same state,
//! same costs, same Count / Random / cache behaviour, same bus accesses at
//! the same times; `perf_tests.rs` compares the two on random programs),
//! but much faster:
//!
//! * Every I-cache word has a predecoded form (`Dec`: a dense opcode plus
//!   operands) next to it in `dec`. A line refill marks its words stale,
//!   so code changed in memory is seen exactly when the I-cache sees it
//!   (after CACHE invalidation and a refill), as before.
//! * The inner loop (`perf_inner`) keeps the PC, the delay-slot state and
//!   the cycle counter in locals. Translation, the alignment check and the
//!   I-cache tag check are done once per 32-byte line entered rather than
//!   per instruction; the mode and interrupt checks once per entry into the
//!   loop. Everything that could change their outcome leaves the loop:
//!   exceptions, COP0 and CACHE instructions, Count reaching Compare (these
//!   clear `pf_env` or are checked directly).
//! * The common integer, branch, load/store, COP1 move/branch and
//!   single-precision FPU instructions have dedicated handlers, with a
//!   direct path for cached KSEG0 data accesses (D-cache hits; misses and
//!   refills use whole-line bus transfers). Everything else, and every case
//!   a handler does not cover (exceptions, uncached or mapped addresses,
//!   unusual FPU operands or rounding modes), runs through the same
//!   `execute` / `dc_stage` code as `step_instr`; a fetch that is not a
//!   cached kernel-mode fetch runs `step_instr` itself.
//!
//! The bus sees the CPU's time only when it is accessed (see [`PerfBus`]).

use crate::cache::{tag_hit, DCACHE_FILL_PENALTY, DCACHE_WRITEBACK_PENALTY, DIRTY, ICACHE_FILL_PENALTY, ICACHE_WORDS, VALID};
use crate::fpu::{COND_BIT, FCR0};
use crate::cop0::sext32;
use crate::exec::{DDIV_CYCLES, DIV_CYCLES, DMULT_CYCLES, MULT_CYCLES};
use crate::cp0::{CONFIG, WATCHLO};
use crate::Cpu;
use n64_common::Bus;

/// What [`Cpu::run_perf`] needs from the machine besides memory accesses.
pub trait PerfBus: Bus {
    /// The CPU has run `cycles` more PClocks. Called before every access
    /// that may leave the CPU's caches and at the end of `run_perf`, so the
    /// bus always sees the time at which the accessing instruction starts.
    fn advance(&mut self, cycles: u64);
    /// Something outside the CPU must be looked at before it continues
    /// (checked after every instruction that accessed the bus).
    fn yield_cpu(&self) -> bool;
    /// `N` bytes (a cache line, `N`-aligned) at `paddr`: must be exactly
    /// what `N / 4` `read_u32` calls in address order return (and do).
    #[inline]
    fn read_block<const N: usize>(&mut self, paddr: u32) -> [u8; N] {
        let mut b = [0u8; N];
        for (i, w) in b.chunks_exact_mut(4).enumerate() {
            w.copy_from_slice(&self.read_u32(paddr + 4 * i as u32).to_be_bytes());
        }
        b
    }
    /// Store a cache line: must be exactly what `N / 4` `write_u32` calls
    /// in address order do.
    #[inline]
    fn write_block<const N: usize>(&mut self, paddr: u32, data: &[u8; N]) {
        for (i, w) in data.chunks_exact(4).enumerate() {
            self.write_u32(paddr + 4 * i as u32, u32::from_be_bytes([w[0], w[1], w[2], w[3]]));
        }
    }
}

/// `perf_inner` line value meaning "no line verified": never equal to
/// `pc & !28` (bit 2 set).
const NO_LINE: u64 = 4;

/// `va` is a multiple of `n` (a power of two).
#[inline(always)]
fn aligned(va: u64, n: u64) -> bool {
    va & (n - 1) == 0
}

/// KSEG0 (`0xFFFF_FFFF_8000_0000..0xFFFF_FFFF_A000_0000`) >> 29.
const KSEG0_HI: u64 = 0xFFFF_FFFF_8000_0000 >> 29;

/// Dense opcode of a predecoded instruction.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum Op {
    /// Not decoded yet: decode, then run generically.
    Undecoded,
    /// Anything without a dedicated handler.
    Generic,
    /// Like `Generic`, but may change translation, the I-cache tags or the
    /// interrupt state without raising an exception (COP0, CACHE).
    GenericSys,
    Nop,
    // Immediate ALU.
    Addi,
    Addiu,
    Slti,
    Sltiu,
    Andi,
    Ori,
    Xori,
    Lui,
    Daddi,
    Daddiu,
    // SPECIAL.
    Sll,
    Srl,
    Sra,
    Sllv,
    Srlv,
    Srav,
    Jr,
    Jalr,
    Mfhi,
    Mthi,
    Mflo,
    Mtlo,
    Dsllv,
    Dsrlv,
    Dsrav,
    Mult,
    Multu,
    Div,
    Divu,
    Dmult,
    Dmultu,
    Ddiv,
    Ddivu,
    Add,
    Addu,
    Sub,
    Subu,
    And,
    Or,
    Xor,
    Nor,
    Slt,
    Sltu,
    Dadd,
    Daddu,
    Dsub,
    Dsubu,
    Dsll,
    Dsrl,
    Dsra,
    Dsll32,
    Dsrl32,
    Dsra32,
    // Branches.
    J,
    Jal,
    Beq,
    Bne,
    Blez,
    Bgtz,
    Beql,
    Bnel,
    Blezl,
    Bgtzl,
    Bltz,
    Bgez,
    Bltzl,
    Bgezl,
    Bltzal,
    Bgezal,
    // Memory.
    Lb,
    Lbu,
    Lh,
    Lhu,
    Lw,
    Lwu,
    Ld,
    Lwc1,
    Ldc1,
    Sb,
    Sh,
    Sw,
    Sd,
    Swc1,
    Sdc1,
    // COP1.
    Mfc1,
    Dmfc1,
    Cfc1,
    Mtc1,
    Dmtc1,
    Bc1f,
    Bc1t,
    Bc1fl,
    Bc1tl,
    /// Arithmetic in S or W format (`Cpu::cop1_fast`).
    Fpu,
}

/// Predecoded instruction. `imm` is the sign-extended immediate (zero-
/// extended for ANDI/ORI/XORI, already shifted for LUI, branches and J/JAL,
/// the shift amount for shifts).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Dec {
    pub op: Op,
    pub rs: u8,
    pub rt: u8,
    pub rd: u8,
    pub imm: u32,
}

impl Dec {
    pub(crate) const UNDECODED: Dec = Dec { op: Op::Undecoded, rs: 0, rt: 0, rd: 0, imm: 0 };
}

/// Decode one instruction word.
pub(crate) fn decode(inst: u32) -> Dec {
    let rs = ((inst >> 21) & 31) as u8;
    let rt = ((inst >> 16) & 31) as u8;
    let rd = ((inst >> 11) & 31) as u8;
    let sa = (inst >> 6) & 31;
    let simm = inst as u16 as i16 as i32 as u32;
    let zimm = inst & 0xFFFF;
    let boff = simm << 2;
    let mk = |op: Op, imm: u32| Dec { op, rs, rt, rd, imm };
    // ALU ops that cannot trap and write `dst`: a NOP when dst is r0.
    let alu = |op: Op, dst: u8, imm: u32| if dst == 0 { mk(Op::Nop, 0) } else { mk(op, imm) };
    use Op::*;
    match inst >> 26 {
        0x00 => match inst & 63 {
            0x00 => alu(Sll, rd, sa),
            0x02 => alu(Srl, rd, sa),
            0x03 => alu(Sra, rd, sa),
            0x04 => alu(Sllv, rd, 0),
            0x06 => alu(Srlv, rd, 0),
            0x07 => alu(Srav, rd, 0),
            0x08 => mk(Jr, 0),
            0x09 => mk(Jalr, 0),
            0x0F => mk(Nop, 0),
            0x10 => alu(Mfhi, rd, 0),
            0x11 => mk(Mthi, 0),
            0x12 => alu(Mflo, rd, 0),
            0x13 => mk(Mtlo, 0),
            0x14 => alu(Dsllv, rd, 0),
            0x16 => alu(Dsrlv, rd, 0),
            0x17 => alu(Dsrav, rd, 0),
            0x18 => mk(Mult, 0),
            0x19 => mk(Multu, 0),
            0x1A => mk(Div, 0),
            0x1B => mk(Divu, 0),
            0x1C => mk(Dmult, 0),
            0x1D => mk(Dmultu, 0),
            0x1E => mk(Ddiv, 0),
            0x1F => mk(Ddivu, 0),
            0x20 => mk(Add, 0),
            0x21 => alu(Addu, rd, 0),
            0x22 => mk(Sub, 0),
            0x23 => alu(Subu, rd, 0),
            0x24 => alu(And, rd, 0),
            0x25 => alu(Or, rd, 0),
            0x26 => alu(Xor, rd, 0),
            0x27 => alu(Nor, rd, 0),
            0x2A => alu(Slt, rd, 0),
            0x2B => alu(Sltu, rd, 0),
            0x2C => mk(Dadd, 0),
            0x2D => alu(Daddu, rd, 0),
            0x2E => mk(Dsub, 0),
            0x2F => alu(Dsubu, rd, 0),
            0x38 => alu(Dsll, rd, sa),
            0x3A => alu(Dsrl, rd, sa),
            0x3B => alu(Dsra, rd, sa),
            0x3C => alu(Dsll32, rd, sa + 32),
            0x3E => alu(Dsrl32, rd, sa + 32),
            0x3F => alu(Dsra32, rd, sa + 32),
            _ => mk(Generic, 0),
        },
        0x01 => match rt {
            0x00 => mk(Bltz, boff),
            0x01 => mk(Bgez, boff),
            0x02 => mk(Bltzl, boff),
            0x03 => mk(Bgezl, boff),
            0x10 => mk(Bltzal, boff),
            0x11 => mk(Bgezal, boff),
            _ => mk(Generic, 0),
        },
        0x02 => mk(J, (inst & 0x03FF_FFFF) << 2),
        0x03 => mk(Jal, (inst & 0x03FF_FFFF) << 2),
        0x04 => mk(Beq, boff),
        0x05 => mk(Bne, boff),
        0x06 => mk(Blez, boff),
        0x07 => mk(Bgtz, boff),
        0x08 => mk(Addi, simm),
        0x09 => alu(Addiu, rt, simm),
        0x0A => alu(Slti, rt, simm),
        0x0B => alu(Sltiu, rt, simm),
        0x0C => alu(Andi, rt, zimm),
        0x0D => alu(Ori, rt, zimm),
        0x0E => alu(Xori, rt, zimm),
        0x0F => alu(Lui, rt, zimm << 16),
        0x10 => mk(GenericSys, 0),
        0x11 => match rs {
            0 => mk(Mfc1, 0),
            1 => mk(Dmfc1, 0),
            2 => mk(Cfc1, 0),
            4 => mk(Mtc1, 0),
            5 => mk(Dmtc1, 0),
            8 => match rt & 3 {
                0 => mk(Bc1f, boff),
                1 => mk(Bc1t, boff),
                2 => mk(Bc1fl, boff),
                _ => mk(Bc1tl, boff),
            },
            16 | 20 => mk(Fpu, 0),
            _ => mk(Generic, 0),
        },
        0x14 => mk(Beql, boff),
        0x15 => mk(Bnel, boff),
        0x16 => mk(Blezl, boff),
        0x17 => mk(Bgtzl, boff),
        0x18 => mk(Daddi, simm),
        0x19 => alu(Daddiu, rt, simm),
        0x20 => mk(Lb, simm),
        0x21 => mk(Lh, simm),
        0x23 => mk(Lw, simm),
        0x24 => mk(Lbu, simm),
        0x25 => mk(Lhu, simm),
        0x27 => mk(Lwu, simm),
        0x28 => mk(Sb, simm),
        0x29 => mk(Sh, simm),
        0x2B => mk(Sw, simm),
        0x2F => mk(GenericSys, 0),
        0x31 => mk(Lwc1, simm),
        0x35 => mk(Ldc1, simm),
        0x37 => mk(Ld, simm),
        0x39 => mk(Swc1, simm),
        0x3D => mk(Sdc1, simm),
        0x3F => mk(Sd, simm),
        _ => mk(Generic, 0),
    }
}

/// Why `perf_inner` returned.
enum Exit {
    /// Stop `run_perf` (the bus wants attention or a branch to itself).
    Stop,
    /// Re-evaluate in `run_perf` (state the inner loop relies on may have
    /// changed, a bubble follows, or the budget is used up).
    Again,
    /// The next instruction cannot be fetched on the fast path: run it
    /// with `step_instr`.
    Step,
}

impl Cpu {
    /// Run instructions in `Accuracy::Performance` until at least `budget`
    /// cycles have passed, an instruction made the bus ask for attention
    /// ([`PerfBus::yield_cpu`]), or a branch to itself was taken (the
    /// caller then checks [`Cpu::fast_idle_budget`]). The result is exactly
    /// that of calling [`Cpu::step_instr`] the same way (and stopping on
    /// the same conditions); the time is passed on to the bus with
    /// [`PerfBus::advance`]. Returns the number of cycles run. Only valid
    /// in fast mode (see [`Cpu::enter_fast`]).
    pub fn run_perf<B: PerfBus>(&mut self, bus: &mut B, budget: u64) -> u64 {
        let start = self.cycles;
        let end = start + budget;
        // The bus has seen the time up to `synced`.
        let mut synced = start;
        while self.cycles < end {
            if !self.icrf.valid {
                // Bubble (after an exception, ERET or a nullified delay slot).
                self.icrf.valid = true;
                self.icrf.bd = false;
                self.icrf.pc = self.pc;
                self.pc = self.pc.wrapping_add(4);
                self.cycles += 1;
                if self.cycles >= self.compare_at {
                    self.compare_hit();
                }
                continue;
            }
            if self.mode().0 == 0 && !self.interrupt_pending() {
                match self.perf_inner(bus, end, &mut synced) {
                    Exit::Stop => break,
                    Exit::Again => continue,
                    Exit::Step => {}
                }
            }
            bus.advance(self.cycles - synced);
            synced = self.cycles;
            self.step_instr(bus);
            if bus.yield_cpu() || self.idle_flag {
                break;
            }
        }
        bus.advance(self.cycles - synced);
        self.cycles - start
    }

    /// The fast loop. Entered in kernel mode with no interrupt to take and
    /// a valid IC→RF latch; the fetch state and the cycle counter live in
    /// locals and are written back on every exit.
    #[inline(never)]
    fn perf_inner<B: PerfBus>(&mut self, bus: &mut B, end: u64, synced: &mut u64) -> Exit {
        use Op::*;
        self.pf_env = true;
        let k0_cached = self.cp0[CONFIG] & 7 != 2;
        let dfast = k0_cached && self.cp0[WATCHLO] & 3 == 0;
        let cu1 = self.cu(1);
        // Leave the loop once `cyc` reaches `stop` (set to 0 to leave after
        // the current instruction; `exit` then says whether to stop
        // `run_perf`).
        let mut stop = end.min(self.compare_at);
        let mut exit = false;
        // Rare events, each also setting `stop` to 0 so that the common
        // path needs a single check: a stall or bus access happened
        // (cycles in `self.stall`); the next instruction is a nullified
        // delay slot.
        let mut slow = false;
        let mut nullify = false;
        let mut cyc = self.cycles;
        // Instruction to execute (`icrf`), its delay-slot flag, and the one
        // after it (`self.pc`).
        let mut cur = self.icrf.pc;
        let mut bd = self.icrf.bd;
        let mut next = self.pc;
        // Verified I-cache line.
        let mut line = NO_LINE;
        macro_rules! save {
            () => {{
                self.cycles = cyc;
                self.icrf.pc = cur;
                self.icrf.bd = bd;
                self.pc = next;
            }};
        }
        loop {
            // `!28` keeps bits 0-1: a misaligned PC (jump to a register)
            // never matches and takes the address error path below.
            if cur & !28 != line {
                if cur & 3 != 0 {
                    save!();
                    return Exit::Step;
                }
                let pa = if cur >> 29 == KSEG0_HI && k0_cached {
                    cur as u32 & 0x1FFF_FFFF
                } else {
                    match self.translate(cur, false, 0) {
                        Ok((p, true)) => p,
                        _ => {
                            save!();
                            return Exit::Step;
                        }
                    }
                };
                let idx = ((cur >> 5) & 511) as usize;
                if !tag_hit(self.itag[idx], pa) {
                    // I-cache miss: refill as `icache_fetch` does.
                    bus.advance(cyc - *synced);
                    *synced = cyc;
                    self.perf_icache_fill(bus, idx, pa);
                    slow = true;
                    stop = 0;
                }
                line = cur & !31;
            }
            // I-cache word index (virtually indexed: line (va >> 5) & 511).
            let wi = (cur >> 2) as usize & (ICACHE_WORDS - 1);
            let mut d = self.dec[wi];
            if d.op == Undecoded {
                d = decode(self.idata[wi]);
                self.dec[wi] = d;
            }
            let rs = d.rs as usize & 31;
            let rt = d.rt as usize & 31;
            let rd = d.rd as usize & 31;
            let simm = d.imm as i32 as i64 as u64;
            // The instruction after the next one; the next one's delay-slot
            // flag.
            let mut nnext = next.wrapping_add(4);
            let mut nbd = false;
            macro_rules! a {
                () => {
                    self.gpr[rs]
                };
            }
            macro_rules! b {
                () => {
                    self.gpr[rt]
                };
            }
            macro_rules! rel {
                () => {
                    cur.wrapping_add(4).wrapping_add(simm)
                };
            }
            macro_rules! branch {
                ($cond:expr, $target:expr) => {{
                    nbd = true;
                    if $cond {
                        let t: u64 = $target;
                        nnext = t;
                        // (`branch`: a taken branch to itself; the delay
                        // slot, `next`, is at target + 4.)
                        if t.wrapping_add(4) == next {
                            self.idle_flag = true;
                            exit = true;
                            stop = 0;
                        }
                    }
                }};
            }
            macro_rules! branch_likely {
                ($cond:expr) => {{
                    if $cond {
                        nbd = true;
                        nnext = rel!();
                    } else {
                        nullify = true;
                        stop = 0;
                    }
                }};
            }
            let handled = 'h: {
                // D-cache line for a fast-path access at KSEG0 `va`:
                // returns the byte offset in `ddata`.
                macro_rules! dline {
                    ($va:expr, $write:expr) => {{
                        let va: u64 = $va;
                        let pa = va as u32 & 0x1FFF_FFFF;
                        let idx = ((va >> 4) & 511) as usize;
                        if tag_hit(self.dtag[idx], pa) {
                            if $write {
                                self.dtag[idx] |= DIRTY;
                            }
                        } else {
                            bus.advance(cyc - *synced);
                            *synced = cyc;
                            self.perf_dcache_fill(bus, idx, pa, $write);
                            slow = true;
                            stop = 0;
                        }
                        idx * 16 + (pa & 15) as usize
                    }};
                }
                macro_rules! fast_va {
                    ($n:literal) => {{
                        let va = self.gpr[rs].wrapping_add(simm);
                        if !(dfast && va >> 29 == KSEG0_HI && aligned(va, $n)) {
                            break 'h false;
                        }
                        va
                    }};
                }
                macro_rules! load {
                    ($n:literal, |$x:ident| $body:expr) => {{
                        let va = fast_va!($n);
                        let o = dline!(va, false);
                        let mut $x = [0u8; $n];
                        $x.copy_from_slice(&self.ddata[o..o + $n]);
                        $body;
                    }};
                }
                macro_rules! store {
                    ($n:literal, $v:expr) => {{
                        let va = fast_va!($n);
                        let v: [u8; $n] = $v;
                        let o = dline!(va, true);
                        self.ddata[o..o + $n].copy_from_slice(&v);
                    }};
                }
                macro_rules! muldiv {
                    ($cycles:expr) => {{
                        self.stall += $cycles - 1;
                        slow = true;
                        stop = 0;
                    }};
                }
                match d.op {
                    Undecoded | Generic | GenericSys => break 'h false,
                    Nop => {}
                    Addi => match (a!() as i32).checked_add(simm as i32) {
                        Some(v) => self.wgpr(rt, v as i64 as u64),
                        None => break 'h false,
                    },
                    Addiu => self.gpr[rt] = sext32(a!().wrapping_add(simm)),
                    Slti => self.gpr[rt] = ((a!() as i64) < (simm as i64)) as u64,
                    Sltiu => self.gpr[rt] = (a!() < simm) as u64,
                    Andi => self.gpr[rt] = a!() & d.imm as u64,
                    Ori => self.gpr[rt] = a!() | d.imm as u64,
                    Xori => self.gpr[rt] = a!() ^ d.imm as u64,
                    Lui => self.gpr[rt] = simm,
                    Daddi => match (a!() as i64).checked_add(simm as i64) {
                        Some(v) => self.wgpr(rt, v as u64),
                        None => break 'h false,
                    },
                    Daddiu => self.gpr[rt] = a!().wrapping_add(simm),
                    Sll => self.gpr[rd] = sext32(((b!() as u32) << (d.imm & 31)) as u64),
                    Srl => self.gpr[rd] = sext32(((b!() as u32) >> (d.imm & 31)) as u64),
                    Sra => self.gpr[rd] = sext32(((b!() as i64) >> (d.imm & 31)) as u64),
                    Sllv => self.gpr[rd] = sext32(((b!() as u32) << (a!() & 31)) as u64),
                    Srlv => self.gpr[rd] = sext32(((b!() as u32) >> (a!() & 31)) as u64),
                    Srav => self.gpr[rd] = sext32(((b!() as i64) >> (a!() & 31)) as u64),
                    Jr => branch!(true, a!()),
                    Jalr => {
                        let t = a!();
                        self.wgpr(rd, next.wrapping_add(4));
                        branch!(true, t)
                    }
                    Mfhi => self.gpr[rd] = self.hi,
                    Mthi => self.hi = a!(),
                    Mflo => self.gpr[rd] = self.lo,
                    Mtlo => self.lo = a!(),
                    Dsllv => self.gpr[rd] = b!() << (a!() & 63),
                    Dsrlv => self.gpr[rd] = b!() >> (a!() & 63),
                    Dsrav => self.gpr[rd] = ((b!() as i64) >> (a!() & 63)) as u64,
                    Mult => {
                        let p = (a!() as i32 as i64).wrapping_mul(b!() as i32 as i64);
                        self.lo = sext32(p as u64);
                        self.hi = sext32((p >> 32) as u64);
                        muldiv!(MULT_CYCLES)
                    }
                    Multu => {
                        let p = (a!() as u32 as u64) * (b!() as u32 as u64);
                        self.lo = sext32(p);
                        self.hi = sext32(p >> 32);
                        muldiv!(MULT_CYCLES)
                    }
                    Div => {
                        let (n, dv) = (a!() as i32, b!() as i32);
                        if dv == 0 {
                            self.lo = if n < 0 { 1 } else { u64::MAX };
                            self.hi = n as i64 as u64;
                        } else {
                            self.lo = n.wrapping_div(dv) as i64 as u64;
                            self.hi = n.wrapping_rem(dv) as i64 as u64;
                        }
                        muldiv!(DIV_CYCLES)
                    }
                    Divu => {
                        let (n, dv) = (a!() as u32, b!() as u32);
                        if dv == 0 {
                            self.lo = u64::MAX;
                            self.hi = sext32(n as u64);
                        } else {
                            self.lo = sext32((n / dv) as u64);
                            self.hi = sext32((n % dv) as u64);
                        }
                        muldiv!(DIV_CYCLES)
                    }
                    Dmult => {
                        let p = (a!() as i64 as i128).wrapping_mul(b!() as i64 as i128);
                        self.lo = p as u64;
                        self.hi = (p >> 64) as u64;
                        muldiv!(DMULT_CYCLES)
                    }
                    Dmultu => {
                        let p = (a!() as u128) * (b!() as u128);
                        self.lo = p as u64;
                        self.hi = (p >> 64) as u64;
                        muldiv!(DMULT_CYCLES)
                    }
                    Ddiv => {
                        let (n, dv) = (a!() as i64, b!() as i64);
                        if dv == 0 {
                            self.lo = if n < 0 { 1 } else { u64::MAX };
                            self.hi = n as u64;
                        } else {
                            self.lo = n.wrapping_div(dv) as u64;
                            self.hi = n.wrapping_rem(dv) as u64;
                        }
                        muldiv!(DDIV_CYCLES)
                    }
                    Ddivu => {
                        let (n, dv) = (a!(), b!());
                        if dv == 0 {
                            self.lo = u64::MAX;
                            self.hi = n;
                        } else {
                            self.lo = n / dv;
                            self.hi = n % dv;
                        }
                        muldiv!(DDIV_CYCLES)
                    }
                    Add => match (a!() as i32).checked_add(b!() as i32) {
                        Some(v) => self.wgpr(rd, v as i64 as u64),
                        None => break 'h false,
                    },
                    Addu => self.gpr[rd] = sext32(a!().wrapping_add(b!())),
                    Sub => match (a!() as i32).checked_sub(b!() as i32) {
                        Some(v) => self.wgpr(rd, v as i64 as u64),
                        None => break 'h false,
                    },
                    Subu => self.gpr[rd] = sext32(a!().wrapping_sub(b!())),
                    And => self.gpr[rd] = a!() & b!(),
                    Or => self.gpr[rd] = a!() | b!(),
                    Xor => self.gpr[rd] = a!() ^ b!(),
                    Nor => self.gpr[rd] = !(a!() | b!()),
                    Slt => self.gpr[rd] = ((a!() as i64) < (b!() as i64)) as u64,
                    Sltu => self.gpr[rd] = (a!() < b!()) as u64,
                    Dadd => match (a!() as i64).checked_add(b!() as i64) {
                        Some(v) => self.wgpr(rd, v as u64),
                        None => break 'h false,
                    },
                    Daddu => self.gpr[rd] = a!().wrapping_add(b!()),
                    Dsub => match (a!() as i64).checked_sub(b!() as i64) {
                        Some(v) => self.wgpr(rd, v as u64),
                        None => break 'h false,
                    },
                    Dsubu => self.gpr[rd] = a!().wrapping_sub(b!()),
                    Dsll | Dsll32 => self.gpr[rd] = b!() << (d.imm & 63),
                    Dsrl | Dsrl32 => self.gpr[rd] = b!() >> (d.imm & 63),
                    Dsra | Dsra32 => self.gpr[rd] = ((b!() as i64) >> (d.imm & 63)) as u64,
                    J => branch!(true, (cur.wrapping_add(4) & !0x0FFF_FFFF) | d.imm as u64),
                    Jal => {
                        self.gpr[31] = next.wrapping_add(4);
                        branch!(true, (cur.wrapping_add(4) & !0x0FFF_FFFF) | d.imm as u64)
                    }
                    Beq => branch!(a!() == b!(), rel!()),
                    Bne => branch!(a!() != b!(), rel!()),
                    Blez => branch!((a!() as i64) <= 0, rel!()),
                    Bgtz => branch!((a!() as i64) > 0, rel!()),
                    Bltz => branch!((a!() as i64) < 0, rel!()),
                    Bgez => branch!((a!() as i64) >= 0, rel!()),
                    Beql => branch_likely!(a!() == b!()),
                    Bnel => branch_likely!(a!() != b!()),
                    Blezl => branch_likely!((a!() as i64) <= 0),
                    Bgtzl => branch_likely!((a!() as i64) > 0),
                    Bltzl => branch_likely!((a!() as i64) < 0),
                    Bgezl => branch_likely!((a!() as i64) >= 0),
                    Bltzal => {
                        let c = (a!() as i64) < 0;
                        self.gpr[31] = next.wrapping_add(4);
                        branch!(c, rel!())
                    }
                    Bgezal => {
                        let c = (a!() as i64) >= 0;
                        self.gpr[31] = next.wrapping_add(4);
                        branch!(c, rel!())
                    }
                    Lb => load!(1, |x| self.wgpr(rt, x[0] as i8 as u64)),
                    Lbu => load!(1, |x| self.wgpr(rt, x[0] as u64)),
                    Lh => load!(2, |x| self.wgpr(rt, i16::from_be_bytes(x) as u64)),
                    Lhu => load!(2, |x| self.wgpr(rt, u16::from_be_bytes(x) as u64)),
                    Lw => load!(4, |x| self.wgpr(rt, i32::from_be_bytes(x) as u64)),
                    Lwu => load!(4, |x| self.wgpr(rt, u32::from_be_bytes(x) as u64)),
                    Ld => load!(8, |x| self.wgpr(rt, u64::from_be_bytes(x))),
                    Lwc1 => {
                        if !cu1 {
                            break 'h false;
                        }
                        load!(4, |x| self.set_fpr_s(rt, u32::from_be_bytes(x)))
                    }
                    Ldc1 => {
                        if !cu1 {
                            break 'h false;
                        }
                        load!(8, |x| self.set_fpr_d(rt, u64::from_be_bytes(x)))
                    }
                    Sb => store!(1, [b!() as u8]),
                    Sh => store!(2, (b!() as u16).to_be_bytes()),
                    Sw => store!(4, (b!() as u32).to_be_bytes()),
                    Sd => store!(8, b!().to_be_bytes()),
                    Swc1 => {
                        if !cu1 {
                            break 'h false;
                        }
                        store!(4, self.fpr_s(rt).to_be_bytes())
                    }
                    Sdc1 => {
                        if !cu1 {
                            break 'h false;
                        }
                        store!(8, self.fpr_d(rt).to_be_bytes())
                    }
                    Mfc1 | Dmfc1 | Cfc1 | Mtc1 | Dmtc1 | Bc1f | Bc1t | Bc1fl | Bc1tl | Fpu if !cu1 => {
                        break 'h false;
                    }
                    Mfc1 => self.wgpr(rt, self.fpr_s(rd) as i32 as u64),
                    Dmfc1 => self.wgpr(rt, self.fpr_d(rd)),
                    Cfc1 => {
                        let v = match rd {
                            0 => FCR0,
                            31 => self.fcr31,
                            _ => 0,
                        };
                        self.wgpr(rt, v as i32 as u64)
                    }
                    Mtc1 => self.set_fpr_s(rd, b!() as u32),
                    Dmtc1 => self.set_fpr_d(rd, b!()),
                    Bc1f => branch!(self.fcr31 & COND_BIT == 0, rel!()),
                    Bc1t => branch!(self.fcr31 & COND_BIT != 0, rel!()),
                    Bc1fl => branch_likely!(self.fcr31 & COND_BIT == 0),
                    Bc1tl => branch_likely!(self.fcr31 & COND_BIT != 0),
                    Fpu => match self.cop1_fast(self.idata[wi]) {
                        0 => break 'h false,
                        1 => {}
                        c => muldiv!(c),
                    },
                }
                true
            };
            if !handled {
                // Generic path: state exactly as `step_instr` has it after
                // the fetch, then execute and account like it.
                self.cycles = cyc;
                self.icrf.pc = next;
                self.icrf.bd = false;
                self.pc = next.wrapping_add(4);
                bus.advance(cyc - *synced);
                *synced = cyc;
                slow = false;
                self.perf_generic(bus, wi, cur, bd);
                let stall = core::mem::take(&mut self.stall);
                self.cycles += 1 + stall as u64;
                self.stalled += stall as u64;
                if self.cycles >= self.compare_at {
                    self.compare_hit();
                }
                if bus.yield_cpu() || self.idle_flag {
                    return Exit::Stop;
                }
                if !self.pf_env || !self.icrf.valid || d.op == GenericSys || self.cycles >= end {
                    return Exit::Again;
                }
                cyc = self.cycles;
                cur = self.icrf.pc;
                bd = self.icrf.bd;
                next = self.pc;
                stop = end.min(self.compare_at);
                continue;
            }
            cyc += 1;
            cur = next;
            next = nnext;
            bd = nbd;
            if cyc >= stop {
                if slow {
                    slow = false;
                    let s = core::mem::take(&mut self.stall);
                    cyc += s as u64;
                    self.stalled += s as u64;
                    exit |= bus.yield_cpu();
                }
                stop = if exit { 0 } else { end.min(self.compare_at) };
                if nullify {
                    nullify = false;
                    // `cur` is the nullified delay slot.
                    if cyc >= stop {
                        // Its bubble cycle is beyond the window: leave it
                        // to `run_perf`.
                        self.cycles = cyc;
                        self.icrf.valid = false;
                        self.icrf.pc = cur;
                        self.icrf.bd = false;
                        self.pc = next;
                        if cyc >= self.compare_at {
                            self.compare_hit();
                        }
                        return if exit { Exit::Stop } else { Exit::Again };
                    }
                    // One bubble cycle, then the instruction after it.
                    cyc += 1;
                    cur = next;
                    next = next.wrapping_add(4);
                }
                if cyc >= stop {
                    save!();
                    if cyc >= self.compare_at {
                        self.compare_hit();
                    }
                    return if exit { Exit::Stop } else { Exit::Again };
                }
            }
        }
    }

    /// I-cache miss at `pa` (line `idx`): `icache_fetch`, one bus block.
    #[inline(never)]
    fn perf_icache_fill<B: PerfBus>(&mut self, bus: &mut B, idx: usize, pa: u32) {
        let b: [u8; 32] = bus.read_block(pa & !31);
        for (i, w) in b.chunks_exact(4).enumerate() {
            self.idata[idx * 8 + i] = u32::from_be_bytes([w[0], w[1], w[2], w[3]]);
        }
        self.dec[idx * 8..idx * 8 + 8].fill(Dec::UNDECODED);
        self.itag[idx] = (pa & !0xFFF) | VALID;
        self.stall += ICACHE_FILL_PENALTY;
    }

    /// D-cache miss at `pa` (line `idx`): `dcache_line` with block
    /// transfers.
    #[inline(never)]
    fn perf_dcache_fill<B: PerfBus>(&mut self, bus: &mut B, idx: usize, pa: u32, write: bool) {
        let line = self.dtag[idx];
        let o = idx * 16;
        if line & (VALID | DIRTY) == VALID | DIRTY {
            let base = (line & !0xFFF) | ((idx as u32) << 4 & 0xFF0);
            let mut b = [0u8; 16];
            b.copy_from_slice(&self.ddata[o..o + 16]);
            bus.write_block(base, &b);
            self.stall += DCACHE_WRITEBACK_PENALTY;
        }
        let b: [u8; 16] = bus.read_block(pa & !15);
        self.ddata[o..o + 16].copy_from_slice(&b);
        self.dtag[idx] = (pa & !0xFFF) | VALID | if write { DIRTY } else { 0 };
        self.stall += DCACHE_FILL_PENALTY;
    }

    /// The generic path: exactly what `step_instr` does after the fetch.
    #[inline(never)]
    fn perf_generic<B: Bus>(&mut self, bus: &mut B, wi: usize, cur: u64, bd: bool) {
        let inst = self.idata[wi];
        self.execute(inst, cur, bd);
        if self.exdc.valid {
            let m = self.exdc;
            self.exdc.valid = false;
            self.dc_stage(bus, m);
        }
    }
}
