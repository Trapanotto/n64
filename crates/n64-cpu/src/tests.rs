use crate::cp0::*;
use crate::fpu::soft;
use crate::Cpu;
use n64_common::{Bus, TestBus};

// ---------------------------------------------------------------- assembler

const NOP: u32 = 0;
const HALT: [u32; 2] = [0x1000_FFFF, 0]; // beq r0,r0,. ; nop

fn sp(funct: u32, rs: u32, rt: u32, rd: u32, sa: u32) -> u32 {
    (rs << 21) | (rt << 16) | (rd << 11) | (sa << 6) | funct
}
fn it(op: u32, rs: u32, rt: u32, imm: i32) -> u32 {
    (op << 26) | (rs << 21) | (rt << 16) | (imm as u32 & 0xFFFF)
}
fn addiu(rt: u32, rs: u32, imm: i32) -> u32 {
    it(0x09, rs, rt, imm)
}
fn addi(rt: u32, rs: u32, imm: i32) -> u32 {
    it(0x08, rs, rt, imm)
}
fn daddiu(rt: u32, rs: u32, imm: i32) -> u32 {
    it(0x19, rs, rt, imm)
}
fn ori(rt: u32, rs: u32, imm: i32) -> u32 {
    it(0x0D, rs, rt, imm)
}
fn lui(rt: u32, imm: i32) -> u32 {
    it(0x0F, 0, rt, imm)
}
fn lw(rt: u32, off: i32, base: u32) -> u32 {
    it(0x23, base, rt, off)
}
fn sw(rt: u32, off: i32, base: u32) -> u32 {
    it(0x2B, base, rt, off)
}
fn lwl(rt: u32, off: i32, base: u32) -> u32 {
    it(0x22, base, rt, off)
}
fn lwr(rt: u32, off: i32, base: u32) -> u32 {
    it(0x26, base, rt, off)
}
fn swl(rt: u32, off: i32, base: u32) -> u32 {
    it(0x2A, base, rt, off)
}
fn swr(rt: u32, off: i32, base: u32) -> u32 {
    it(0x2E, base, rt, off)
}
fn ldl(rt: u32, off: i32, base: u32) -> u32 {
    it(0x1A, base, rt, off)
}
fn ldr(rt: u32, off: i32, base: u32) -> u32 {
    it(0x1B, base, rt, off)
}
fn sdl(rt: u32, off: i32, base: u32) -> u32 {
    it(0x2C, base, rt, off)
}
fn sdr(rt: u32, off: i32, base: u32) -> u32 {
    it(0x2D, base, rt, off)
}
fn ll(rt: u32, off: i32, base: u32) -> u32 {
    it(0x30, base, rt, off)
}
fn sc(rt: u32, off: i32, base: u32) -> u32 {
    it(0x38, base, rt, off)
}
fn lwc1(ft: u32, off: i32, base: u32) -> u32 {
    it(0x31, base, ft, off)
}
fn beq(rs: u32, rt: u32, off: i32) -> u32 {
    it(0x04, rs, rt, off)
}
fn bne(rs: u32, rt: u32, off: i32) -> u32 {
    it(0x05, rs, rt, off)
}
fn beql(rs: u32, rt: u32, off: i32) -> u32 {
    it(0x14, rs, rt, off)
}
fn bnel(rs: u32, rt: u32, off: i32) -> u32 {
    it(0x15, rs, rt, off)
}
fn jal(target: u64) -> u32 {
    (3 << 26) | ((target as u32 >> 2) & 0x03FF_FFFF)
}
fn jr(rs: u32) -> u32 {
    sp(0x08, rs, 0, 0, 0)
}
fn addu(rd: u32, rs: u32, rt: u32) -> u32 {
    sp(0x21, rs, rt, rd, 0)
}
fn add(rd: u32, rs: u32, rt: u32) -> u32 {
    sp(0x20, rs, rt, rd, 0)
}
fn mult(rs: u32, rt: u32) -> u32 {
    sp(0x18, rs, rt, 0, 0)
}
fn mflo(rd: u32) -> u32 {
    sp(0x12, 0, 0, rd, 0)
}
fn mfhi(rd: u32) -> u32 {
    sp(0x10, 0, 0, rd, 0)
}
fn sll(rd: u32, rt: u32, sa: u32) -> u32 {
    sp(0x00, 0, rt, rd, sa)
}
fn sra(rd: u32, rt: u32, sa: u32) -> u32 {
    sp(0x03, 0, rt, rd, sa)
}
fn dsll32(rd: u32, rt: u32, sa: u32) -> u32 {
    sp(0x3C, 0, rt, rd, sa)
}
fn dsrl32(rd: u32, rt: u32, sa: u32) -> u32 {
    sp(0x3E, 0, rt, rd, sa)
}
fn slt(rd: u32, rs: u32, rt: u32) -> u32 {
    sp(0x2A, rs, rt, rd, 0)
}
fn sltu(rd: u32, rs: u32, rt: u32) -> u32 {
    sp(0x2B, rs, rt, rd, 0)
}
fn nor(rd: u32, rs: u32, rt: u32) -> u32 {
    sp(0x27, rs, rt, rd, 0)
}
const SYSCALL: u32 = 0x0C;
fn teq(rs: u32, rt: u32) -> u32 {
    sp(0x34, rs, rt, 0, 0)
}
fn mfc0(rt: u32, rd: u32) -> u32 {
    (0x10 << 26) | (rt << 16) | (rd << 11)
}
fn mtc0(rt: u32, rd: u32) -> u32 {
    (0x10 << 26) | (4 << 21) | (rt << 16) | (rd << 11)
}
const ERET: u32 = 0x4200_0018;
const TLBWI: u32 = 0x4200_0002;
const TLBP: u32 = 0x4200_0008;
const TLBR: u32 = 0x4200_0001;
fn mtc1(rt: u32, fs: u32) -> u32 {
    (0x11 << 26) | (4 << 21) | (rt << 16) | (fs << 11)
}
fn mfc1(rt: u32, fs: u32) -> u32 {
    (0x11 << 26) | (rt << 16) | (fs << 11)
}
fn ctc1(rt: u32, fs: u32) -> u32 {
    (0x11 << 26) | (6 << 21) | (rt << 16) | (fs << 11)
}
fn cfc1(rt: u32, fs: u32) -> u32 {
    (0x11 << 26) | (2 << 21) | (rt << 16) | (fs << 11)
}
fn fop(fmt: u32, ft: u32, fs: u32, fd: u32, funct: u32) -> u32 {
    (0x11 << 26) | (fmt << 21) | (ft << 16) | (fs << 11) | (fd << 6) | funct
}
fn bc1t(off: i32) -> u32 {
    (0x11 << 26) | (8 << 21) | (1 << 16) | (off as u32 & 0xFFFF)
}
const S: u32 = 16;
const D: u32 = 17;
const W: u32 = 20;

// ------------------------------------------------------------------ harness

const KSEG0: u64 = 0xFFFF_FFFF_8000_0000;
const KSEG1: u64 = 0xFFFF_FFFF_A000_0000;
const CODE: u32 = 0x1000;

struct M {
    cpu: Cpu,
    bus: TestBus,
}

impl M {
    fn new(prog: &[u32]) -> M {
        Self::with(prog, true)
    }
    fn uncached(prog: &[u32]) -> M {
        Self::with(prog, false)
    }
    fn with(prog: &[u32], cached: bool) -> M {
        let mut m = M { cpu: Cpu::new(), bus: TestBus::new(0x10_0000) };
        for v in [0x000, 0x080, 0x180] {
            m.load(v, &HALT);
        }
        m.load(CODE, prog);
        m.load(CODE + 4 * prog.len() as u32, &HALT);
        m.cpu.set_cp0_reg(STATUS, 0x3400_0000);
        m.cpu.set_pc(if cached { KSEG0 } else { KSEG1 } + CODE as u64);
        m
    }
    fn load(&mut self, paddr: u32, words: &[u32]) {
        for (i, w) in words.iter().enumerate() {
            self.bus.write_u32(paddr + 4 * i as u32, *w);
        }
    }
    fn run(&mut self, n: u32) {
        for _ in 0..n {
            self.cpu.cycle(&mut self.bus);
        }
    }
    fn r(&self, i: usize) -> u64 {
        self.cpu.gpr(i)
    }
    fn w32(&mut self, paddr: u32) -> u32 {
        self.bus.read_u32(paddr)
    }
    /// Run until the word at `paddr` becomes `val`; returns the cycle count.
    fn until_word(&mut self, paddr: u32, val: u32) -> u64 {
        for _ in 0..100_000 {
            self.cpu.cycle(&mut self.bus);
            if self.bus.read_u32(paddr) == val {
                return self.cpu.cycles();
            }
        }
        panic!("marker never written");
    }
    fn exc_code(&self) -> u64 {
        (self.cpu.cp0_reg(CAUSE) >> 2) & 31
    }
}

fn pc_of(i: usize) -> u64 {
    KSEG0 + CODE as u64 + 4 * i as u64
}

// -------------------------------------------------------------------- tests

#[test]
fn reset_state() {
    let cpu = Cpu::new();
    assert_eq!(cpu.pc(), 0xFFFF_FFFF_BFC0_0000);
    assert_eq!(cpu.cp0_reg(PRID), 0x0B22);
    assert_eq!(cpu.cp0_reg(RANDOM), 31);
    assert_eq!(cpu.cp0_reg(CONFIG), 0x7006_E463);
    assert_eq!(cpu.cycles(), 0);
}

#[test]
fn alu_and_sign_extension() {
    let mut m = M::new(&[
        lui(1, 0x8000),
        ori(2, 0, 0xFFFF),
        addiu(3, 1, -1),
        dsll32(4, 2, 0),
        addu(5, 4, 2),
        sra(6, 4, 4),
        sll(7, 2, 16),
        daddiu(8, 0, -2),
        dsrl32(9, 8, 0),
        slt(10, 1, 0),
        sltu(11, 1, 0),
        nor(12, 0, 0),
        addiu(0, 0, 5),
    ]);
    m.run(200);
    assert_eq!(m.r(1), 0xFFFF_FFFF_8000_0000);
    assert_eq!(m.r(2), 0xFFFF);
    assert_eq!(m.r(3), 0x7FFF_FFFF);
    assert_eq!(m.r(4), 0x0000_FFFF_0000_0000);
    assert_eq!(m.r(5), 0xFFFF);
    assert_eq!(m.r(6), 0xFFFF_FFFF_F000_0000);
    assert_eq!(m.r(7), 0xFFFF_FFFF_FFFF_0000);
    assert_eq!(m.r(8), 0xFFFF_FFFF_FFFF_FFFE);
    assert_eq!(m.r(9), 0xFFFF_FFFF);
    assert_eq!(m.r(10), 1);
    assert_eq!(m.r(11), 0);
    assert_eq!(m.r(12), u64::MAX);
    assert_eq!(m.r(0), 0);
}

#[test]
fn branch_delay_slot_and_jal() {
    let mut m = M::new(&[
        addiu(1, 0, 1),
        beq(0, 0, 2),
        addiu(2, 0, 2), // delay slot: executed
        addiu(3, 0, 3), // skipped
        jal(pc_of(8)),  // index 4
        addiu(4, 0, 4), // delay slot
        addiu(5, 0, 5), // return lands here? (not reached: halt below)
        HALT[0],
        addiu(6, 0, 6), // index 8: jal target
        HALT[0],
        NOP,
    ]);
    m.run(300);
    assert_eq!(m.r(2), 2);
    assert_eq!(m.r(3), 0);
    assert_eq!(m.r(4), 4);
    assert_eq!(m.r(6), 6);
    assert_eq!(m.r(31), pc_of(6));
}

#[test]
fn branch_likely_nullifies_delay_slot() {
    let mut m = M::new(&[
        bnel(0, 0, 2),  // not taken -> delay slot nullified
        addiu(1, 0, 1), // nullified
        addiu(2, 0, 2),
        beql(0, 0, 2),  // taken -> delay slot executes
        addiu(3, 0, 3),
        addiu(4, 0, 4), // skipped
        addiu(5, 0, 5),
    ]);
    m.run(300);
    assert_eq!(m.r(1), 0);
    assert_eq!(m.r(2), 2);
    assert_eq!(m.r(3), 3);
    assert_eq!(m.r(4), 0);
    assert_eq!(m.r(5), 5);
}

#[test]
fn jr_register_target() {
    let mut m = M::new(&[jr(7), addiu(1, 0, 1), addiu(2, 0, 2), HALT[0], NOP, addiu(3, 0, 3)]);
    m.cpu.set_gpr(7, pc_of(5));
    m.run(300);
    assert_eq!(m.r(1), 1);
    assert_eq!(m.r(2), 0);
    assert_eq!(m.r(3), 3);
}

/// Loop timing: a 3-instruction loop body costs exactly 3 cycles/iteration.
#[test]
fn loop_timing_one_cycle_per_instruction() {
    let prog = |n: i32| {
        vec![
            addiu(1, 0, n),
            addiu(1, 1, -1),
            bne(1, 0, -2),
            NOP,
            addiu(2, 0, 0x77),
            sw(2, 0, 10),
        ]
    };
    let mut t = [0u64; 2];
    for (k, n) in [10, 20].iter().enumerate() {
        let mut m = M::uncached(&prog(*n));
        m.cpu.set_gpr(10, KSEG1 + 0x800);
        t[k] = m.until_word(0x800, 0x77);
    }
    assert_eq!(t[1] - t[0], 30);
}

#[test]
fn load_use_interlock_costs_one_cycle() {
    let timing = |dep: bool| {
        let mut m = M::uncached(&[
            lw(1, 0, 10),
            if dep { addu(2, 1, 1) } else { addu(2, 3, 3) },
            sw(2, 0, 11),
        ]);
        m.bus.write_u32(0x800, 21);
        m.cpu.set_gpr(3, 21);
        m.cpu.set_gpr(10, KSEG1 + 0x800);
        m.cpu.set_gpr(11, KSEG1 + 0x900);
        let c = m.until_word(0x900, 42);
        assert_eq!(m.r(2), 42);
        c
    };
    assert_eq!(timing(true) - timing(false), 1);
}

#[test]
fn load_then_dest_overwrite_order() {
    // WAW: the later ALU write must win over the earlier load.
    let mut m = M::uncached(&[lw(1, 0, 10), addiu(1, 0, 5)]);
    m.bus.write_u32(0x800, 99);
    m.cpu.set_gpr(10, KSEG1 + 0x800);
    m.run(100);
    assert_eq!(m.r(1), 5);
}

fn op_timing(op: u32) -> u64 {
    let mut m = M::uncached(&[op, addiu(2, 0, 0x55), sw(2, 0, 11)]);
    m.cpu.set_gpr(3, 7);
    m.cpu.set_gpr(4, 3);
    m.cpu.set_gpr(11, KSEG1 + 0x900);
    m.until_word(0x900, 0x55)
}

#[test]
fn mult_div_timing() {
    let base = op_timing(addu(5, 3, 4));
    assert_eq!(op_timing(mult(3, 4)) - base, 4);
    assert_eq!(op_timing(sp(0x19, 3, 4, 0, 0)) - base, 4);
    assert_eq!(op_timing(sp(0x1C, 3, 4, 0, 0)) - base, 7);
    assert_eq!(op_timing(sp(0x1A, 3, 4, 0, 0)) - base, 36);
    assert_eq!(op_timing(sp(0x1B, 3, 4, 0, 0)) - base, 36);
    assert_eq!(op_timing(sp(0x1E, 3, 4, 0, 0)) - base, 68);
    assert_eq!(op_timing(sp(0x1F, 3, 4, 0, 0)) - base, 68);
}

#[test]
fn mult_div_results() {
    let mut m = M::new(&[
        mult(1, 2),
        mflo(3),
        mfhi(4),
        sp(0x1A, 1, 0, 0, 0), // div r1 / 0
        mflo(5),
        mfhi(6),
        sp(0x1A, 7, 8, 0, 0), // INT_MIN / -1
        mflo(9),
        mfhi(10),
        sp(0x1B, 2, 0, 0, 0), // divu by zero
        mflo(11),
        sp(0x1D, 12, 12, 0, 0), // dmultu
        mflo(13),
        mfhi(14),
        sp(0x1E, 15, 16, 0, 0), // ddiv -7 / 2
        mflo(17),
        mfhi(18),
    ]);
    m.cpu.set_gpr(1, (-6i64) as u64);
    m.cpu.set_gpr(2, 0x7FFF_FFFF);
    m.cpu.set_gpr(7, 0xFFFF_FFFF_8000_0000);
    m.cpu.set_gpr(8, u64::MAX);
    m.cpu.set_gpr(12, u64::MAX);
    m.cpu.set_gpr(15, (-7i64) as u64);
    m.cpu.set_gpr(16, 2);
    m.run(1000);
    let p = -6i64 * 0x7FFF_FFFF;
    assert_eq!(m.r(3), p as u32 as i32 as i64 as u64);
    assert_eq!(m.r(4), (p >> 32) as u32 as i32 as i64 as u64);
    assert_eq!(m.r(5), 1);
    assert_eq!(m.r(6), (-6i64) as u64);
    assert_eq!(m.r(9), 0xFFFF_FFFF_8000_0000);
    assert_eq!(m.r(10), 0);
    assert_eq!(m.r(11), u64::MAX);
    assert_eq!(m.r(13), 1);
    assert_eq!(m.r(14), u64::MAX - 1);
    assert_eq!(m.r(17), (-3i64) as u64);
    assert_eq!(m.r(18), (-1i64) as u64);
}

#[test]
fn overflow_exception_epc_and_bd() {
    let mut m = M::new(&[add(1, 2, 2)]);
    m.cpu.set_gpr(2, 0x7FFF_FFFF);
    m.cpu.set_gpr(1, 0x1234);
    m.run(200);
    assert_eq!(m.exc_code(), 12);
    assert_eq!(m.cpu.cp0_reg(EPC), pc_of(0));
    assert_eq!(m.cpu.cp0_reg(CAUSE) >> 31, 0);
    assert_eq!(m.r(1), 0x1234, "no writeback on overflow");
    assert!(m.cpu.cp0_reg(STATUS) & 2 != 0);

    // In a delay slot: EPC = branch, BD = 1.
    let mut m = M::new(&[addiu(3, 0, 1), beq(0, 0, 4), addi(1, 2, 1)]);
    m.cpu.set_gpr(2, 0x7FFF_FFFF);
    m.run(200);
    assert_eq!(m.exc_code(), 12);
    assert_eq!(m.cpu.cp0_reg(EPC), pc_of(1));
    assert_eq!(m.cpu.cp0_reg(CAUSE) >> 31, 1);
}

#[test]
fn syscall_handler_and_eret() {
    let mut m = M::new(&[SYSCALL, addiu(2, 0, 7), addiu(3, 0, 8)]);
    m.load(
        0x180,
        &[mfc0(26, EPC as u32), addiu(26, 26, 4), mtc0(26, EPC as u32), ERET, addiu(9, 0, 9)],
    );
    m.run(300);
    assert_eq!(m.exc_code(), 8);
    assert_eq!(m.r(2), 7);
    assert_eq!(m.r(3), 8);
    assert_eq!(m.r(9), 0, "instruction after ERET must not execute");
    assert_eq!(m.cpu.cp0_reg(STATUS) & 2, 0);
}

#[test]
fn trap_break_ri_exceptions() {
    let mut m = M::new(&[teq(0, 0)]);
    m.run(100);
    assert_eq!(m.exc_code(), 13);
    let mut m = M::new(&[0x0D]);
    m.run(100);
    assert_eq!(m.exc_code(), 9);
    let mut m = M::new(&[0xEC00_0000]); // opcode 0x3B
    m.run(100);
    assert_eq!(m.exc_code(), 10);
}

#[test]
fn address_error_updates_context() {
    let mut m = M::new(&[lui(1, 0x8040), lw(2, 1, 1)]);
    m.run(100);
    assert_eq!(m.exc_code(), 4);
    assert_eq!(m.cpu.cp0_reg(BADVADDR), 0xFFFF_FFFF_8040_0001);
    assert_eq!(m.cpu.cp0_reg(CONTEXT) & 0x7F_FFF0, 0x40_2000);
    assert_eq!(m.cpu.cp0_reg(XCONTEXT) & 0x7FFF_FFF0, 0x7FC0_2000);
}

#[test]
fn undefined_cop0_function_is_nop() {
    // COP0 CO with function 0x20 (undefined): no exception, rd/rt untouched.
    let mut m = M::new(&[ori(8, 0, 0x1234), 0x4280_0060, ori(9, 0, 1)]);
    m.run(100);
    assert_eq!(m.cpu.cp0_reg(STATUS) & 2, 0, "no exception taken");
    assert_eq!(m.r(8), 0x1234);
    assert_eq!(m.r(9), 1);
}

#[test]
fn external_interrupt() {
    let mut m = M::new(&[]);
    m.load(0x180, &[ori(5, 0, 0x55), HALT[0], NOP]);
    m.cpu.set_cp0_reg(STATUS, 0x3400_0401); // IE, IM2
    m.run(100);
    assert_eq!(m.r(5), 0);
    m.cpu.set_irq(0, true);
    m.run(100);
    assert_eq!(m.r(5), 0x55);
    assert_eq!(m.exc_code(), 0);
    assert!(m.cpu.cp0_reg(CAUSE) & 0x400 != 0);
    let epc = m.cpu.cp0_reg(EPC);
    assert!(epc == pc_of(0) || epc == pc_of(1), "epc {epc:x}");

    // Masked by IE=0.
    let mut m = M::new(&[]);
    m.load(0x180, &[ori(5, 0, 0x55), HALT[0], NOP]);
    m.cpu.set_cp0_reg(STATUS, 0x3400_0400);
    m.cpu.set_irq(0, true);
    m.run(100);
    assert_eq!(m.r(5), 0);
}

#[test]
fn count_and_compare_timer() {
    let mut cpu = Cpu::new();
    let mut bus = TestBus::new(0x1000);
    for _ in 0..1000 {
        cpu.cycle(&mut bus);
    }
    assert_eq!(cpu.cp0_reg(COUNT), 500);

    let mut m = M::new(&[]);
    m.load(0x180, &[ori(5, 0, 0x55), HALT[0], NOP]);
    m.cpu.set_cp0_reg(COMPARE, 50);
    m.cpu.set_cp0_reg(STATUS, 0x3400_8001);
    m.run(99);
    assert_eq!(m.cpu.cp0_reg(COUNT), 49);
    assert_eq!(m.cpu.cp0_reg(CAUSE) & 0x8000, 0);
    m.run(1);
    assert_eq!(m.cpu.cp0_reg(CAUSE) & 0x8000, 0x8000);
    m.run(200);
    assert_eq!(m.r(5), 0x55);
    assert_eq!(m.exc_code(), 0);

    // Writing Compare acknowledges the timer interrupt.
    let mut m = M::new(&[mtc0(0, COMPARE as u32)]);
    m.cpu.set_cp0_reg(CAUSE, 0x8000);
    m.run(200);
    assert_eq!(m.cpu.cp0_reg(CAUSE) & 0x8000, 0);
}

#[test]
fn tlb_refill_exception() {
    let mut m = M::new(&[lw(1, 0x10, 2)]);
    m.cpu.set_gpr(2, 0x0040_0000);
    m.cpu.set_cp0_reg(ENTRYHI, 0x12);
    m.run(200);
    assert_eq!(m.exc_code(), 2);
    assert_eq!(m.cpu.cp0_reg(BADVADDR), 0x0040_0010);
    assert_eq!(m.cpu.cp0_reg(EPC), pc_of(0));
    assert_eq!(m.cpu.cp0_reg(ENTRYHI), 0x0040_0012);
    assert_eq!(m.cpu.cp0_reg(CONTEXT), (0x0040_0010u64 >> 13) << 4);
    // Refill vector (0x80000000) was used: we halted there.
    assert!(m.cpu.pc() < KSEG0 + 0x20, "pc {:x}", m.cpu.pc());
}

#[test]
fn xtlb_refill_vector_in_64bit_mode() {
    let mut m = M::new(&[lw(1, 0, 2)]);
    m.cpu.set_gpr(2, 0x0000_0010_0000_0000);
    m.cpu.set_cp0_reg(STATUS, 0x3400_0080); // KX
    m.run(200);
    assert_eq!(m.exc_code(), 2);
    assert!(m.cpu.pc() >= KSEG0 + 0x80 && m.cpu.pc() < KSEG0 + 0xA0, "pc {:x}", m.cpu.pc());
    assert_eq!(m.cpu.cp0_reg(XCONTEXT), (0x0000_0010_0000_0000u64 >> 13) << 4);
}

#[test]
fn tlb_write_translate_probe_read() {
    let lo0 = (2u32 << 6) | (3 << 3) | 4 | 2; // PFN 2, cached, D, V
    let mut m = M::new(&[
        lui(1, 0x0040),
        mtc0(1, ENTRYHI as u32),
        ori(2, 0, lo0 as i32),
        mtc0(2, ENTRYLO0 as u32),
        mtc0(0, ENTRYLO1 as u32),
        mtc0(0, PAGEMASK as u32),
        ori(3, 0, 5),
        mtc0(3, INDEX as u32),
        TLBWI,
        lw(4, 0x10, 1),          // 0x00400010 -> 0x2010
        mtc0(0, INDEX as u32),
        TLBP,
        mfc0(5, INDEX as u32),
        mtc0(0, ENTRYLO0 as u32),
        TLBR,
        mfc0(6, ENTRYLO0 as u32),
        mfc0(7, ENTRYHI as u32),
        sw(4, 0x1000, 1),         // 0x00401000: odd page invalid -> TLBS
    ]);
    m.bus.write_u32(0x2010, 0xCAFE_BABE);
    m.run(400);
    assert_eq!(m.r(4), 0xFFFF_FFFF_CAFE_BABE);
    assert_eq!(m.r(5), 5);
    assert_eq!(m.r(6), lo0 as u64);
    assert_eq!(m.r(7), 0x0040_0000);
    assert_eq!(m.exc_code(), 3);
    assert_eq!(m.cpu.cp0_reg(BADVADDR), 0x0040_1000);
    assert_eq!(m.cpu.cp0_reg(EPC), pc_of(17));
    // TLB invalid uses the general vector.
    let pc = m.cpu.pc();
    assert!(pc >= KSEG0 + 0x180 && pc < KSEG0 + 0x1A0, "pc {pc:x}");
}

#[test]
fn tlb_modified_and_large_page() {
    // 16 KiB page, not dirty -> store raises Mod.
    let mut m = M::new(&[sw(0, 0x2004, 2), lw(3, 0x2004, 2)]);
    m.cpu.set_cp0_reg(PAGEMASK, 0x6000);
    m.cpu.set_cp0_reg(ENTRYHI, 0x0080_0000);
    m.cpu.set_cp0_reg(ENTRYLO0, (8 << 6) | (2 << 3) | 2 | 1); // PFN 8, V, G
    m.cpu.set_cp0_reg(ENTRYLO1, (16 << 6) | (2 << 3) | 2 | 1);
    m.cpu.set_cp0_reg(INDEX, 3);
    m.cpu.set_gpr(2, 0x0080_0000);
    // Execute a TLBWI first via a tiny prologue.
    m.load(CODE - 8, &[TLBWI, NOP]);
    m.cpu.set_pc(KSEG0 + CODE as u64 - 8);
    m.run(200);
    assert_eq!(m.exc_code(), 1);
    assert_eq!(m.cpu.cp0_reg(BADVADDR), 0x0080_2004);
    assert_eq!(m.cpu.tlb_entry(3).mask, 0x6000);
    // Translation of the even 16K page.
    m.cpu.set_cp0_reg(STATUS, 0x3400_0000);
    assert_eq!(m.cpu.translate_debug(0x0080_2004), Some((0x8000 + 0x2004, false)));
    assert_eq!(m.cpu.translate_debug(0x0080_4004), Some((0x10000 + 0x4, false)));
}

#[test]
fn unaligned_loads_and_stores() {
    let mut m = M::new(&[
        lwl(1, 1, 10),
        lwr(1, 4, 10),
        swl(2, 1, 11),
        swr(2, 4, 11),
        ldl(3, 3, 10),
        ldr(3, 10, 10),
        sdl(4, 3, 12),
        sdr(4, 10, 12),
        lwr(5, 1, 10), // partial: only 2 bytes replaced
        lwr(6, 1, 10), // partial: upper 32 bits preserved
    ]);
    m.cpu.set_gpr(6, 0xBEEF_0000_1234_5678);
    m.load(0x800, &[0x0011_2233, 0x4455_6677, 0x8899_AABB, 0xCCDD_EEFF]);
    m.cpu.set_gpr(2, 0xDEAD_BEEF);
    m.cpu.set_gpr(4, 0x0102_0304_0506_0708);
    m.cpu.set_gpr(5, 0x1234_5678);
    m.cpu.set_gpr(10, KSEG1 + 0x800);
    m.cpu.set_gpr(11, KSEG1 + 0x900);
    m.cpu.set_gpr(12, KSEG1 + 0xA00);
    m.run(500);
    assert_eq!(m.r(1), 0x1122_3344);
    assert_eq!(m.w32(0x900), 0x00DE_ADBE);
    assert_eq!(m.w32(0x904), 0xEF00_0000);
    assert_eq!(m.r(3), 0x3344_5566_7788_99AA);
    assert_eq!(m.w32(0xA00), 0x0000_0001);
    assert_eq!(m.w32(0xA04), 0x0203_0405);
    assert_eq!(m.w32(0xA08), 0x0607_0800);
    assert_eq!(m.r(5), 0x1234_0011);
    assert_eq!(m.r(6), 0xBEEF_0000_1234_0011);
}

#[test]
fn link_in_delay_slot_of_jump_uses_jump_target() {
    // j +3 words ; jal in its delay slot -> ra = J target + 4.
    let j = (0x02 << 26) | (((KSEG0 + CODE as u64 + 16) >> 2) as u32 & 0x03FF_FFFF);
    let jal = (0x03 << 26) | (((KSEG0 + CODE as u64 + 0x40) >> 2) as u32 & 0x03FF_FFFF);
    let mut m = M::new(&[j, jal, NOP, NOP, NOP]);
    m.run(1000);
    assert_eq!(m.r(31), pc_of(4) + 4);
}

#[test]
fn tlb_pagemask_pairs_and_entrylo_width() {
    let mut m = M::new(&[ori(1, 0, 0x2000), mtc0(1, PAGEMASK as u32), lui(2, 0x3FFF), ori(2, 2, 0xFFFF),
        mtc0(2, ENTRYLO0 as u32), mtc0(0, INDEX as u32), TLBWI, TLBR, mfc0(3, PAGEMASK as u32), mfc0(4, ENTRYLO0 as u32)]);
    m.run(1000);
    assert_eq!(m.r(3), 0);
    assert_eq!(m.r(4), 0x03FF_FFFE);
    let mut m = M::new(&[lui(1, 0x0001), mtc0(1, PAGEMASK as u32), mtc0(0, INDEX as u32), TLBWI, TLBR, mfc0(3, PAGEMASK as u32)]);
    m.run(1000);
    assert_eq!(m.r(3), 0x1_8000);
}

#[test]
fn cop2_ri_sets_ce_and_cop3_is_ri() {
    let mut m = M::new(&[0x48E0_0000]); // DCTC2 with CU2 set
    m.cpu.set_cp0_reg(STATUS, 0x7400_0000);
    m.run(100);
    assert_eq!(m.exc_code(), 10);
    assert_eq!((m.cpu.cp0_reg(CAUSE) >> 28) & 3, 2);
    let mut m = M::new(&[0x4C02_3000]); // MFC3 with CU3 clear
    m.run(100);
    assert_eq!(m.exc_code(), 10);
    assert_eq!((m.cpu.cp0_reg(CAUSE) >> 28) & 3, 0);
}

#[test]
fn ll_sc() {
    let mut m = M::new(&[sc(1, 0, 10), ll(2, 0, 10), addiu(2, 2, 1), sc(2, 0, 10)]);
    m.cpu.set_gpr(1, 77);
    m.cpu.set_gpr(10, KSEG1 + 0x800);
    m.bus.write_u32(0x800, 41);
    m.run(300);
    assert_eq!(m.r(1), 0, "sc without ll fails");
    assert_eq!(m.r(2), 1);
    assert_eq!(m.w32(0x800), 42);
    assert_eq!(m.cpu.cp0_reg(LLADDR), 0x800 >> 4);
}

#[test]
fn address_error_on_misaligned_load() {
    let mut m = M::new(&[lw(1, 2, 10)]);
    m.cpu.set_gpr(10, KSEG0 + 0x800);
    m.run(100);
    assert_eq!(m.exc_code(), 4);
    assert_eq!(m.cpu.cp0_reg(BADVADDR), KSEG0 + 0x802);
    let mut m = M::new(&[sw(1, 1, 10)]);
    m.cpu.set_gpr(10, KSEG0 + 0x800);
    m.run(100);
    assert_eq!(m.exc_code(), 5);
}

#[test]
fn fetch_address_error() {
    let mut m = M::new(&[jr(7), NOP]);
    m.cpu.set_gpr(7, KSEG0 + 0x2002);
    m.run(100);
    assert_eq!(m.exc_code(), 4);
    assert_eq!(m.cpu.cp0_reg(BADVADDR), KSEG0 + 0x2002);
    assert_eq!(m.cpu.cp0_reg(EPC), KSEG0 + 0x2002);
}

#[test]
fn user_mode_restrictions() {
    // User mode, 32-bit: kseg0 access is an address error, DADDU is RI,
    // COP0 access without CU0 is CpU.
    let user = 0x0000_0010u64; // KSU=user, CU0=0
    let mut k = M::new(&[TLBWI]);
    k.cpu.set_cp0_reg(ENTRYHI, 0);
    k.cpu.set_cp0_reg(ENTRYLO0, (2 << 3) | 4 | 2 | 1);
    k.cpu.set_cp0_reg(ENTRYLO1, (1 << 6) | (2 << 3) | 4 | 2 | 1);
    k.cpu.set_cp0_reg(INDEX, 0);
    k.run(200);
    for (prog, code) in [(sp(0x2D, 1, 1, 2, 0), 10u64), (mfc0(1, 12), 11), (lw(1, 0, 10), 4)] {
        let mut u = M::new(&[]);
        u.cpu.tlb = k.cpu.tlb;
        u.load(0x1000, &[prog, HALT[0], NOP]);
        u.cpu.set_gpr(10, KSEG0);
        u.cpu.set_cp0_reg(STATUS, user);
        u.cpu.set_pc(0x1000);
        u.run(100);
        assert_eq!(u.exc_code(), code, "prog {prog:08x}");
        assert_eq!(u.cpu.cp0_reg(EPC), 0x1000);
    }
}

#[test]
fn random_and_wired() {
    let mut m = M::new(&[]);
    m.run(10);
    let r = m.cpu.cp0_reg(RANDOM);
    assert!(r < 31);
    let mut m = M::new(&[ori(1, 0, 10), mtc0(1, WIRED as u32)]);
    m.run(10);
    for _ in 0..200 {
        m.run(1);
        let r = m.cpu.cp0_reg(RANDOM);
        assert!((10..=31).contains(&r), "random {r}");
    }
}

#[test]
fn cp0_write_masks_and_reserved_latch() {
    let mut m = M::new(&[
        addiu(1, 0, -1),
        mtc0(1, PRID as u32),
        mtc0(1, CAUSE as u32),
        mtc0(1, PAGEMASK as u32),
        mtc0(1, 7),
        mfc0(2, 7),
        mfc0(3, PAGEMASK as u32),
        mfc0(4, PRID as u32),
    ]);
    m.run(100);
    assert_eq!(m.cpu.cp0_reg(PRID), 0x0B22);
    assert_eq!(m.cpu.cp0_reg(CAUSE) & 0xFFFF, 0x300);
    assert_eq!(m.r(2), u64::MAX);
    assert_eq!(m.r(3), 0x01FF_E000);
    assert_eq!(m.r(4), 0x0B22);
}

#[test]
fn cop1_unusable() {
    let mut m = M::new(&[mfc1(1, 0)]);
    m.cpu.set_cp0_reg(STATUS, 0x1000_0000);
    m.run(100);
    assert_eq!(m.exc_code(), 11);
    assert_eq!((m.cpu.cp0_reg(CAUSE) >> 28) & 3, 1);
}

#[test]
fn icache_and_dcache_penalties() {
    // Same code, cached vs uncached: the cached version pays line fills.
    let prog = [addiu(2, 0, 0x66), sw(2, 0, 11)];
    let run = |cached: bool| {
        let mut m = M::with(&prog, cached);
        m.cpu.set_gpr(11, KSEG1 + 0x900);
        m.until_word(0x900, 0x66)
    };
    let d = run(true) - run(false);
    assert!(d > 0 && d % crate::ICACHE_FILL_PENALTY as u64 == 0, "diff {d}");

    // Two cached loads from the same line: only the first misses.
    let timing = |n: usize| {
        let mut p = vec![];
        for _ in 0..n {
            p.push(lw(1, 0, 10));
        }
        p.push(addiu(2, 0, 0x66));
        p.push(sw(2, 0, 11));
        let mut m = M::uncached(&p);
        m.cpu.set_gpr(10, KSEG0 + 0x800);
        m.cpu.set_gpr(11, KSEG1 + 0x900);
        m.until_word(0x900, 0x66)
    };
    assert_eq!(timing(2) - timing(1), 1);
    assert_eq!(timing(1) - timing(0), 1 + crate::DCACHE_FILL_PENALTY as u64);
}

#[test]
fn set_pc_flushes_pipeline() {
    let mut m = M::new(&[addiu(1, 0, 1), addiu(2, 0, 2), addiu(3, 0, 3)]);
    m.load(0x3000, &[addiu(4, 0, 4), HALT[0], NOP]);
    m.run(2); // first instructions in flight but not executed
    m.cpu.set_pc(KSEG0 + 0x3000);
    m.run(100);
    assert_eq!(m.r(1), 0);
    assert_eq!(m.r(4), 4);
}

// ---------------------------------------------------------------- FPU (core)

fn sbits(x: f32) -> u32 {
    x.to_bits()
}

#[test]
fn soft_float_rounding_modes() {
    let third = |rm: u32| {
        let mut x = soft::env(rm);
        let r: f32 = soft::div(&mut x, 1.0, 3.0);
        (sbits(r), soft::cause(&x))
    };
    assert_eq!(third(0), (0x3EAA_AAAB, 1 << 12));
    assert_eq!(third(1).0, 0x3EAA_AAAA);
    assert_eq!(third(2).0, 0x3EAA_AAAB);
    assert_eq!(third(3).0, 0x3EAA_AAAA);
    let mut x = soft::env(3);
    let r: f32 = soft::div(&mut x, -1.0, 3.0);
    assert_eq!(sbits(r), 0xBEAA_AAAB);

    let d3 = |rm: u32| {
        let mut x = soft::env(rm);
        let r: f64 = soft::div(&mut x, 1.0, 3.0);
        r.to_bits()
    };
    assert_eq!(d3(0), 0x3FD5_5555_5555_5555);
    assert_eq!(d3(1), 0x3FD5_5555_5555_5555);
    assert_eq!(d3(2), 0x3FD5_5555_5555_5556);

    // sqrt(2): RN rounds down.
    let sq = |rm: u32| {
        let mut x = soft::env(rm);
        sbits(soft::sqrt(&mut x, 2.0f32))
    };
    assert_eq!(sq(0), 0x3FB5_04F3);
    assert_eq!(sq(1), 0x3FB5_04F3);
    assert_eq!(sq(2), 0x3FB5_04F4);
    assert_eq!(sq(3), 0x3FB5_04F3);

    // Inexact add, directed: 1 + 2^-30.
    let ad = |rm: u32| {
        let mut x = soft::env(rm);
        let r: f32 = soft::add(&mut x, 1.0, 2f32.powi(-30));
        (sbits(r), soft::cause(&x))
    };
    assert_eq!(ad(0), (0x3F80_0000, 1 << 12));
    assert_eq!(ad(2).0, 0x3F80_0001);
    assert_eq!(ad(3).0, 0x3F80_0000);

    // Exact multiply: no flags.
    let mut x = soft::env(0);
    let r: f64 = soft::mul(&mut x, 1.5, 4.0);
    assert_eq!((r, soft::cause(&x)), (6.0, 0));
    // Inexact multiply in RZ / RP.
    let mut x = soft::env(1);
    let r: f64 = soft::mul(&mut x, 0.1, 0.1);
    let mut y = soft::env(2);
    let s: f64 = soft::mul(&mut y, 0.1, 0.1);
    assert_eq!(s.to_bits() - r.to_bits(), 1);
}

#[test]
fn soft_float_exceptions() {
    // Overflow.
    let mut x = soft::env(0);
    let r: f32 = soft::mul(&mut x, 1e38, 10.0);
    assert!(r.is_infinite());
    assert_eq!(soft::cause(&x), (1 << 14) | (1 << 12));
    let mut x = soft::env(1);
    let r: f32 = soft::mul(&mut x, 1e38, 10.0);
    assert_eq!(r, f32::MAX);
    // Division by zero.
    let mut x = soft::env(0);
    let r: f64 = soft::div(&mut x, -1.0, 0.0);
    assert_eq!(r, f64::NEG_INFINITY);
    assert_eq!(soft::cause(&x), 1 << 15);
    // Invalid: 0/0 -> default NaN.
    let mut x = soft::env(0);
    let r: f32 = soft::div(&mut x, 0.0, 0.0);
    assert_eq!(sbits(r), 0x7FBF_FFFF);
    assert_eq!(soft::cause(&x), 1 << 16);
    // Denormal operand -> unimplemented.
    let mut x = soft::env(0);
    let _: f32 = soft::add(&mut x, f32::from_bits(1), 1.0);
    assert_eq!(soft::cause(&x) & (1 << 17), 1 << 17);
    // Quiet NaN (MIPS encoding: quiet bit clear) -> unimplemented.
    let mut x = soft::env(0);
    let _: f32 = soft::add(&mut x, f32::from_bits(0x7FBF_FFFF), 1.0);
    assert_eq!(soft::cause(&x), 1 << 17);
    // Signalling NaN -> invalid.
    let mut x = soft::env(0);
    let _: f32 = soft::add(&mut x, f32::from_bits(0x7FC0_0000), 1.0);
    assert_eq!(soft::cause(&x), 1 << 16);
    // Tiny result: FS=0 -> unimplemented; FS=1 -> flush with U|I.
    let mut x = soft::env(0);
    let _: f32 = soft::mul(&mut x, 1e-30, 1e-10);
    assert_eq!(soft::cause(&x) & (1 << 17), 1 << 17);
    let mut x = soft::env(1 << 24);
    let r: f32 = soft::mul(&mut x, 1e-30, 1e-10);
    assert_eq!(sbits(r), 0);
    assert_eq!(soft::cause(&x), (1 << 13) | (1 << 12));
    let mut x = soft::env((1 << 24) | 2);
    let r: f32 = soft::mul(&mut x, 1e-30, 1e-10);
    assert_eq!(r, f32::MIN_POSITIVE);
    // x - x: +0, except -0 when rounding toward -inf.
    let mut x = soft::env(0);
    let r: f32 = soft::add(&mut x, 1.5, -1.5);
    assert_eq!(sbits(r), 0);
    let mut x = soft::env(3);
    let r: f32 = soft::add(&mut x, 1.5, -1.5);
    assert_eq!(sbits(r), 0x8000_0000);
}

// ------------------------------------------------------------ FPU (pipeline)

#[test]
fn fpu_instructions() {
    let mut m = M::new(&[
        lui(1, 0x3FC0),             // 1.5f
        mtc1(1, 0),
        lui(2, 0x4020),             // 2.5f
        mtc1(2, 1),
        fop(S, 1, 0, 2, 0),         // add.s f2 = f0 + f1 = 4.0
        mfc1(3, 2),
        fop(S, 1, 0, 4, 2),         // mul.s f4 = 3.75
        fop(S, 0, 4, 5, 13),        // trunc.w.s f5 = 3
        mfc1(5, 5),
        fop(S, 0, 4, 6, 12),        // round.w.s f6 = 4
        mfc1(6, 6),
        fop(S, 0, 4, 7, 33),        // cvt.d.s f7 = 3.75 (double)
        sp(0, 0, 0, 0, 0),
        fop(S, 1, 0, 0, 0x3C),      // c.lt.s f0 < f1 -> true
        bc1t(2),
        NOP,
        addiu(8, 0, 1),             // skipped
        cfc1(9, 31),
        fop(W, 0, 5, 10, 32),       // cvt.s.w f10 = 3.0
        mfc1(10, 10),
    ]);
    m.run(500);
    assert_eq!(m.r(3) as u32, 4.0f32.to_bits());
    assert_eq!(m.r(5), 3);
    assert_eq!(m.r(6), 4);
    assert_eq!(m.cpu.fpr(7), 3.75f64.to_bits());
    assert_eq!(m.r(8), 0);
    assert!(m.r(9) & (1 << 23) != 0, "condition bit");
    assert!(m.r(9) & (1 << 2) != 0, "inexact flag from trunc/round");
    assert_eq!(m.r(10) as u32, 3.0f32.to_bits());
}

#[test]
fn fpu_fr0_register_pairing() {
    let mut m = M::new(&[
        lui(1, 0x1111),
        mtc1(1, 0),
        lui(2, 0x2222),
        mtc1(2, 1), // FR=0: odd reg = high half of f0
        mfc1(3, 1),
    ]);
    m.cpu.set_cp0_reg(STATUS, 0x3000_0000);
    m.run(200);
    assert_eq!(m.cpu.fpr(0), 0x2222_0000_1111_0000);
    assert_eq!(m.r(3), 0x2222_0000);
}

#[test]
fn fpu_exception_trap() {
    // Denormal operand -> FPE with cause E, destination untouched.
    let mut m = M::new(&[lwc1(0, 0, 10), mtc1(0, 1), fop(S, 1, 0, 2, 0)]);
    m.bus.write_u32(0x800, 1); // denormal
    m.cpu.set_gpr(10, KSEG1 + 0x800);
    m.cpu.set_fpr(2, 0x1234);
    m.run(300);
    assert_eq!(m.exc_code(), 15);
    assert_eq!(m.cpu.cp0_reg(EPC), pc_of(2));
    assert_eq!(m.cpu.fcr31() & (1 << 17), 1 << 17);
    assert_eq!(m.cpu.fpr(2), 0x1234);

    // Enabled division-by-zero trap.
    let mut m = M::new(&[
        ori(1, 0, 1 << 10), // enable Z
        ctc1(1, 31),
        lui(2, 0x3F80),
        mtc1(2, 0),
        mtc1(0, 1),
        fop(S, 1, 0, 2, 3), // div.s f2 = 1/0
    ]);
    m.run(300);
    assert_eq!(m.exc_code(), 15);
    assert_eq!(m.cpu.fcr31() & 0x3F000, 1 << 15);
    assert_eq!(m.cpu.fcr31() & 0x7C, 0, "flags not set when trapping");

    // Disabled: result written, flag accumulated.
    let mut m = M::new(&[fop(D, 1, 0, 2, 3)]);
    m.cpu.set_fpr(0, 1.0f64.to_bits());
    m.cpu.set_fpr(1, 0);
    m.run(300);
    assert_eq!(m.cpu.fcr31() & (1 << 5), 1 << 5);
    assert_eq!(m.cpu.fpr(2), f64::INFINITY.to_bits());
}

#[test]
fn fpu_latency() {
    let base = op_timing(addu(5, 3, 4));
    assert_eq!(op_timing(fop(S, 0, 0, 2, 0)) - base, 2); // add.s 3
    assert_eq!(op_timing(fop(D, 0, 0, 2, 2)) - base, 7); // mul.d 8
    assert_eq!(op_timing(fop(D, 0, 0, 2, 4)) - base, 57); // sqrt.d 58
}

#[test]
fn fpu_half_mode_operand_and_destination_registers() {
    // FR=0: sources ignore the low index bit, fd is used as-is and gets the
    // whole zero-extended 64-bit result.
    let mut m = M::new(&[fop(S, 2, 1, 3, 0), fop(S, 2, 0, 5, 6), fop(S, 3, 0, 7, 0)]); // add.s f3 = f1 + f2 ; mov.s f5 = f0 ; add.s f7 = f0 + f3 (ft index used as-is)
    m.cpu.set_cp0_reg(STATUS, 0x3000_0000);
    m.cpu.set_fpr(0, 0x1234_5678_0000_0000 | 1.5f32.to_bits() as u64);
    m.cpu.set_fpr(2, 0xDEAD_BEEF_0000_0000 | 2.0f32.to_bits() as u64);
    m.run(1000);
    assert_eq!(m.cpu.fpr(3), 3.5f32.to_bits() as u64);
    assert_eq!(m.cpu.fpr(2) >> 32, 0xDEAD_BEEF);
    assert_eq!(m.cpu.fpr(5), 0x1234_5678_0000_0000 | 1.5f32.to_bits() as u64);
    assert_eq!(m.cpu.fpr(7), 5.0f32.to_bits() as u64);
}

fn cache(op: u32, off: i32, base: u32) -> u32 {
    it(0x2F, base, op, off)
}

#[test]
fn dcache_is_write_back_and_holds_stale_data() {
    let mut m = M::new(&[
        lw(1, 0, 10),       // fill line from RAM (0x11111111)
        sw(4, 4, 10),       // cached store: RAM untouched
        lw(5, 4, 12),       // uncached read sees old RAM
        cache(0x19, 0, 10), // hit writeback (D)
        lw(6, 4, 12),       // now RAM has it
        sw(3, 0, 12),       // uncached store of 0x22222222 behind the cache's back
        lw(2, 0, 10),       // still the stale cached value
        cache(0x11, 0, 10), // hit invalidate (D)
        lw(7, 0, 10),       // refetch: sees RAM (0x22222222)
    ]);
    m.load(0x800, &[0x1111_1111, 0x3333_3333]);
    m.cpu.set_gpr(3, 0x2222_2222);
    m.cpu.set_gpr(4, 0x4444_4444);
    m.cpu.set_gpr(10, KSEG0 + 0x800);
    m.cpu.set_gpr(12, KSEG1 + 0x800);
    m.run(2000);
    assert_eq!(m.r(1), 0x1111_1111);
    assert_eq!(m.r(2), 0x1111_1111);
    assert_eq!(m.r(5), 0x3333_3333);
    assert_eq!(m.r(6), 0x4444_4444);
    assert_eq!(m.r(7), 0x2222_2222);
}

#[test]
fn icache_holds_stale_code_until_invalidated() {
    // Run a cached subroutine at 0x2000 (ori r1, r0, 1), patch it via an
    // uncached store, call it again (stale), invalidate, call again.
    let sub = KSEG0 + 0x2000;
    let jal_sub = (0x03 << 26) | ((sub >> 2) as u32 & 0x03FF_FFFF);
    let mut m = M::new(&[
        jal_sub, NOP, addu(5, 1, 0),
        sw(3, 0, 12),
        jal_sub, NOP, addu(6, 1, 0),
        cache(0x10, 0, 10), // hit invalidate (I)
        jal_sub, NOP, addu(7, 1, 0),
    ]);
    m.load(0x2000, &[jr(31), ori(1, 0, 1)]);
    m.cpu.set_gpr(3, ori(1, 0, 2) as u64);
    m.cpu.set_gpr(10, sub);
    m.cpu.set_gpr(12, KSEG1 + 0x2004);
    m.run(3000);
    assert_eq!(m.r(5), 1);
    assert_eq!(m.r(6), 1, "stale I-cache line");
    assert_eq!(m.r(7), 2);
}

#[test]
fn reverse_endian_user_mode_fetch_and_data() {
    let lb = |rt: u32, off: i32, base: u32| it(0x20, base, rt, off);
    let mut m = M::new(&[
        ori(1, 0, 0x117), // PFN 4 (0x4000), uncached, D, V, G
        mtc0(1, ENTRYLO0 as u32),
        ori(1, 0, 1),
        mtc0(1, ENTRYLO1 as u32),
        mtc0(0, ENTRYHI as u32),
        mtc0(0, PAGEMASK as u32),
        mtc0(0, INDEX as u32),
        TLBWI,
        mtc0(0, EPC as u32),
        lui(2, 0x0200), // RE
        ori(1, 2, 0x12), // user mode, EXL
        mtc0(1, STATUS as u32),
        NOP,
        NOP,
        ERET,
    ]);
    // User program at va 0: lb r3,0x100 ; lw r4,0x100 ; b . ; nop -- stored
    // with each pair of words swapped, as fetched in reverse-endian mode.
    m.load(0x4000, &[lw(4, 0x100, 0), lb(3, 0x100, 0), NOP, HALT[0]]);
    m.load(0x4100, &[0x1122_3344, 0x5566_7788]);
    m.run(2000);
    assert_eq!(m.r(3), 0xFFFF_FFFF_FFFF_FF88);
    assert_eq!(m.r(4), 0x5566_7788);
}

/// Bus that records the full register passed to sub-word stores.
struct StoreSpy {
    inner: TestBus,
    stores: Vec<(u32, u64, u8)>,
}

impl Bus for StoreSpy {
    fn read_u8(&mut self, a: u32) -> u8 { self.inner.read_u8(a) }
    fn read_u16(&mut self, a: u32) -> u16 { self.inner.read_u16(a) }
    fn read_u32(&mut self, a: u32) -> u32 { self.inner.read_u32(a) }
    fn read_u64(&mut self, a: u32) -> u64 { self.inner.read_u64(a) }
    fn write_u8(&mut self, a: u32, v: u8) { self.inner.write_u8(a, v) }
    fn write_u16(&mut self, a: u32, v: u16) { self.inner.write_u16(a, v) }
    fn write_u32(&mut self, a: u32, v: u32) { self.inner.write_u32(a, v) }
    fn write_u64(&mut self, a: u32, v: u64) { self.inner.write_u64(a, v) }
    fn store_u8(&mut self, a: u32, reg: u64) {
        self.stores.push((a, reg, 1));
        self.inner.write_u8(a, reg as u8)
    }
    fn store_u16(&mut self, a: u32, reg: u64) {
        self.stores.push((a, reg, 2));
        self.inner.write_u16(a, reg as u16)
    }
}

#[test]
fn sb_sh_pass_full_register_to_bus() {
    let sb = |rt: u32, off: i32, base: u32| it(0x28, base, rt, off);
    let sh = |rt: u32, off: i32, base: u32| it(0x29, base, rt, off);
    let m = M::uncached(&[sb(1, 1, 10), sh(1, 2, 10)]);
    let mut cpu = m.cpu;
    let mut bus = StoreSpy { inner: m.bus, stores: Vec::new() };
    cpu.set_gpr(1, 0x1234_5678);
    cpu.set_gpr(10, KSEG1 + 0x800);
    for _ in 0..200 {
        cpu.cycle(&mut bus);
    }
    assert_eq!(bus.stores, vec![(0x801, 0x1234_5678, 1), (0x802, 0x1234_5678, 2)]);
    assert_eq!(bus.inner.read_u32(0x800), 0x0078_5678);
}

// ------------------------------------------------------- run_perf benchmark

impl crate::PerfBus for TestBus {
    fn advance(&mut self, _cycles: u64) {}
    fn yield_cpu(&self) -> bool {
        false
    }
}

#[test]
#[ignore]
fn bench_run_perf() {
    let prog = [
        lui(8, 0x8000),
        ori(8, 8, 0x2000),
        lui(9, 0x7FFF),
        lw(10, 0, 8),
        addiu(10, 10, 1),
        sw(10, 4, 8),
        addu(11, 11, 10),
        sll(12, 11, 2),
        addiu(9, 9, -1),
        bne(9, 0, -7),
        NOP,
    ];
    for old in [true, false, true, false] {
        let mut m = M::new(&prog);
        m.cpu.enter_fast();
        let t = std::time::Instant::now();
        let mut n = 0u64;
        while n < 200_000_000 {
            if old {
                n += m.cpu.step_instr(&mut m.bus) as u64;
            } else {
                n += m.cpu.run_perf(&mut m.bus, 10_000);
            }
        }
        let dt = t.elapsed().as_secs_f64();
        eprintln!("old={old}: {:.2} ns/cycle r11={:x}", dt * 1e9 / n as f64, m.r(11));
    }
}
