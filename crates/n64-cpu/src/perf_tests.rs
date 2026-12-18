//! Differential tests: `run_perf` must leave exactly the state that stepping
//! with `step_instr` (stopping on the same conditions) leaves.

use crate::cp0::*;
use crate::Cpu;
use n64_common::Bus;

/// Physical memory: 1 MiB of RAM; everything at 0x0400_0000 and above is
/// "MMIO" whose reads depend on the time and whose writes are logged and
/// ask the CPU to yield.
struct TBus {
    ram: Vec<u8>,
    now: u64,
    dirty: bool,
    log: Vec<(u32, u64, u64)>,
}

const RAM: usize = 0x10_0000;

impl TBus {
    fn new() -> Self {
        TBus { ram: vec![0; RAM], now: 0, dirty: false, log: Vec::new() }
    }
    fn mmio(&self, a: u32) -> bool {
        a >= 0x0400_0000
    }
    fn rd(&mut self, a: u32, n: usize) -> u64 {
        if self.mmio(a) {
            self.log.push((a, n as u64, self.now | 1 << 63));
            return (self.now ^ a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - 8 * n);
        }
        let a = a as usize % RAM;
        let mut v = 0;
        for i in 0..n {
            v = v << 8 | self.ram[(a + i) % RAM] as u64;
        }
        v
    }
    fn wr(&mut self, a: u32, n: usize, v: u64) {
        if self.mmio(a) {
            self.log.push((a, v, self.now));
            self.dirty = true;
            return;
        }
        let a = a as usize % RAM;
        for i in 0..n {
            self.ram[(a + i) % RAM] = (v >> (8 * (n - 1 - i))) as u8;
        }
    }
}

impl Bus for TBus {
    fn read_u8(&mut self, a: u32) -> u8 {
        self.rd(a, 1) as u8
    }
    fn read_u16(&mut self, a: u32) -> u16 {
        self.rd(a, 2) as u16
    }
    fn read_u32(&mut self, a: u32) -> u32 {
        self.rd(a, 4) as u32
    }
    fn read_u64(&mut self, a: u32) -> u64 {
        self.rd(a, 8)
    }
    fn write_u8(&mut self, a: u32, v: u8) {
        self.wr(a, 1, v as u64)
    }
    fn write_u16(&mut self, a: u32, v: u16) {
        self.wr(a, 2, v as u64)
    }
    fn write_u32(&mut self, a: u32, v: u32) {
        self.wr(a, 4, v as u64)
    }
    fn write_u64(&mut self, a: u32, v: u64) {
        self.wr(a, 8, v)
    }
}

impl crate::PerfBus for TBus {
    fn advance(&mut self, cycles: u64) {
        self.now += cycles;
    }
    fn yield_cpu(&self) -> bool {
        self.dirty
    }
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn chance(&mut self, pct: u64) -> bool {
        self.below(100) < pct
    }
}

/// Everything architecturally visible (plus the timing state).
fn digest(c: &Cpu) -> Vec<u64> {
    let mut v = Vec::new();
    v.extend_from_slice(&c.gpr);
    v.extend_from_slice(&[c.hi, c.lo, c.fcr31 as u64, c.cop2_latch, c.ll_bit as u64, c.cp0_latch]);
    v.extend_from_slice(&c.fpr);
    for i in 0..32 {
        v.push(c.cp0_reg(i));
    }
    v.extend_from_slice(&[c.pc, c.icrf.valid as u64, c.icrf.pc, c.icrf.bd as u64, c.cycles, c.stalled, c.stall as u64]);
    v.extend_from_slice(&[c.compare_at, c.exdc.valid as u64, c.rfex.valid as u64, c.idle_flag as u64]);
    for t in c.tlb.iter() {
        v.extend_from_slice(&[t.mask, t.hi, t.lo0, t.lo1, t.global as u64]);
    }
    v.extend(c.itag.iter().map(|&x| x as u64));
    v.extend(c.dtag.iter().map(|&x| x as u64));
    v.extend(c.idata.iter().map(|&x| x as u64));
    v.extend(c.ddata.iter().map(|&x| x as u64));
    v
}

const KSEG0: u64 = 0xFFFF_FFFF_8000_0000;
const CODE: u32 = 0x1000;
const DATA: u32 = 0x8000;

fn r_type(funct: u32, rs: u32, rt: u32, rd: u32, sa: u32) -> u32 {
    (rs << 21) | (rt << 16) | (rd << 11) | (sa << 6) | funct
}
fn i_type(op: u32, rs: u32, rt: u32, imm: u32) -> u32 {
    (op << 26) | (rs << 21) | (rt << 16) | (imm & 0xFFFF)
}

/// One random instruction (registers 1..=15 are data, 16..=23 hold base
/// addresses, 24..=31 anything).
fn random_inst(r: &mut Rng, i: usize, len: usize) -> u32 {
    let reg = |r: &mut Rng| r.below(16) as u32;
    let any = |r: &mut Rng| r.below(32) as u32;
    let base = |r: &mut Rng| 16 + r.below(8) as u32;
    let off = |r: &mut Rng, align: u32| {
        let o = r.below(64) as u32 * 4 + if r.chance(5) { r.below(8) as u32 } else { 0 };
        o & !(if r.chance(90) { align - 1 } else { 0 })
    };
    // Branch offset staying (mostly) inside the program.
    let boff = |r: &mut Rng| {
        let t = r.below(len as u64) as i64;
        (t - i as i64 - 1) as u32
    };
    match r.below(100) {
        0..=29 => {
            const F: [u32; 34] = [
                0x00, 0x02, 0x03, 0x04, 0x06, 0x07, 0x10, 0x11, 0x12, 0x13, 0x14, 0x16, 0x17, 0x20, 0x21, 0x22,
                0x23, 0x24, 0x25, 0x26, 0x27, 0x2A, 0x2B, 0x2C, 0x2D, 0x2E, 0x2F, 0x38, 0x3A, 0x3B, 0x3C, 0x3E,
                0x3F, 0x18,
            ];
            let f = F[r.below(F.len() as u64) as usize];
            r_type(f, reg(r), reg(r), if r.chance(10) { 0 } else { reg(r) }, r.below(32) as u32)
        }
        30..=33 => {
            const F: [u32; 7] = [0x19, 0x1A, 0x1B, 0x1C, 0x1D, 0x1E, 0x1F];
            r_type(F[r.below(7) as usize], reg(r), reg(r), 0, 0)
        }
        34..=47 => {
            let op = [0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F, 0x18, 0x19][r.below(10) as usize];
            let imm = if r.chance(50) { r.below(16) as u32 } else { r.next() as u32 };
            i_type(op, reg(r), if r.chance(10) { 0 } else { reg(r) }, imm)
        }
        48..=63 => {
            // Loads / stores (incl. unaligned and FPU ones).
            let (op, al) = [
                (0x20, 1),
                (0x21, 2),
                (0x22, 1),
                (0x23, 4),
                (0x24, 1),
                (0x25, 2),
                (0x26, 1),
                (0x27, 4),
                (0x1A, 1),
                (0x1B, 1),
                (0x37, 8),
                (0x28, 1),
                (0x29, 2),
                (0x2A, 1),
                (0x2B, 4),
                (0x2C, 1),
                (0x2D, 1),
                (0x2E, 1),
                (0x3F, 8),
                (0x31, 4),
                (0x35, 8),
                (0x39, 4),
                (0x3D, 8),
                (0x30, 4),
                (0x38, 4),
            ][r.below(25) as usize];
            i_type(op, base(r), if op >= 0x31 && op & 3 != 0 { any(r) } else { reg(r) }, off(r, al))
        }
        64..=75 => {
            // Branches.
            // JR / JALR through r24, r25, r27, r28: code addresses, some
            // misaligned (see `setup`).
            let jreg = |r: &mut Rng| [24, 25, 27, 28][r.below(4) as usize];
            match r.below(12) {
                10 => r_type(0x08, jreg(r), 0, 0, 0),
                11 => r_type(0x09, jreg(r), 0, if r.chance(20) { 0 } else { reg(r) }, 0),
                0 => (2 << 26) | ((KSEG0 as u32 + CODE + 4 * r.below(len as u64) as u32) >> 2 & 0x03FF_FFFF),
                1 => (3 << 26) | ((KSEG0 as u32 + CODE + 4 * r.below(len as u64) as u32) >> 2 & 0x03FF_FFFF),
                2 => i_type(1, reg(r), [0, 1, 2, 3, 0x10, 0x11, 0x12, 0x13][r.below(8) as usize], boff(r)),
                3 => i_type(0x11, 8, r.below(4) as u32, boff(r)),
                _ => i_type([4, 5, 6, 7, 0x14, 0x15, 0x16, 0x17][r.below(8) as usize], reg(r), reg(r), boff(r)),
            }
        }
        76..=89 => {
            // FPU.
            let fr = |r: &mut Rng| r.below(8) as u32 * if r.chance(80) { 2 } else { 1 };
            match r.below(12) {
                0 => (0x11 << 26) | (4 << 21) | (reg(r) << 16) | (fr(r) << 11),
                1 => (0x11 << 26) | (reg(r) << 16) | (fr(r) << 11),
                2 => (0x11 << 26) | (5 << 21) | (reg(r) << 16) | (fr(r) << 11),
                3 => (0x11 << 26) | (1 << 21) | (reg(r) << 16) | (fr(r) << 11),
                4 => (0x11 << 26) | (2 << 21) | (reg(r) << 16) | ([0, 31, 5][r.below(3) as usize] << 11),
                5 => (0x11 << 26) | (20 << 21) | (fr(r) << 11) | (fr(r) << 6) | (32 + r.below(2) as u32),
                6 if r.chance(20) => (0x11 << 26) | (6 << 21) | (reg(r) << 16) | (31 << 11),
                _ => {
                    let f = [0, 1, 2, 3, 4, 5, 6, 7, 13, 12, 36, 33, 32, 48, 50, 52, 54, 60, 62, 63][r.below(20) as usize];
                    let fmt = if r.chance(85) { 16 } else { 17 };
                    (0x11 << 26) | (fmt << 21) | (fr(r) << 16) | (fr(r) << 11) | (fr(r) << 6) | f
                }
            }
        }
        90..=93 => {
            // CP0: Count / Compare / Status reads, Compare writes, CACHE.
            match r.below(6) {
                0 => (0x10 << 26) | (reg(r) << 16) | ([9, 11, 12, 13, 14, 1][r.below(6) as usize] << 11),
                1 => (0x10 << 26) | (4 << 21) | (reg(r) << 16) | (11 << 11),
                2 => (0x10 << 26) | (4 << 21) | (reg(r) << 16) | (9 << 11),
                _ => {
                    let op = [0x00, 0x10, 0x14, 0x18, 0x01, 0x11, 0x15, 0x19, 0x0D, 0x09][r.below(10) as usize];
                    i_type(0x2F, base(r), op, off(r, 1))
                }
            }
        }
        94 => [0x0C, 0x0D, r_type(0x34, reg(r), reg(r), 0, 0), 0x0F][r.below(4) as usize],
        95..=96 => 0,
        _ => r.next() as u32 & !(0x10 << 26) | if r.chance(50) { 0 } else { 0x0400_0000 },
    }
}

/// Exception handler: skip the faulting instruction (EPC += 4) and return.
const HANDLER: [u32; 6] = [
    0x401A_7000, // mfc0 k0, EPC
    0x275A_0004, // addiu k0, k0, 4
    0x409A_7000, // mtc0 k0, EPC
    0x0000_0000,
    0x4200_0018, // eret
    0x0000_0000,
];

fn setup(seed: u64) -> (Cpu, TBus) {
    let mut r = Rng(seed | 1);
    let mut cpu = Cpu::new();
    let mut bus = TBus::new();
    let len = 64 + r.below(400) as usize;
    let mut a = CODE;
    for i in 0..len {
        let w = random_inst(&mut r, i, len);
        bus.write_u32(a, w);
        a += 4;
    }
    // Back to the start.
    bus.write_u32(a, (2 << 26) | ((KSEG0 as u32 + CODE) >> 2 & 0x03FF_FFFF));
    for (i, w) in HANDLER.iter().enumerate() {
        bus.write_u32(0x180 + 4 * i as u32, *w);
        bus.write_u32(0x000 + 4 * i as u32, *w);
        bus.write_u32(0x080 + 4 * i as u32, *w);
    }
    for i in 0..0x2000 {
        bus.ram[DATA as usize + i] = r.next() as u8;
    }
    // Interesting FP values in data.
    let fv: [u32; 12] = [
        0x3F80_0000,
        0x4000_0000,
        0x0000_0001,
        0x0080_0000,
        0x7F80_0000,
        0x7FC0_0000,
        0x7FA0_0000,
        0x8000_0000,
        0x7F7F_FFFF,
        0x3EAA_AAAB,
        0xC2C8_0000,
        0x4B80_0001,
    ];
    for (i, v) in fv.iter().enumerate() {
        bus.write_u32(DATA + 0x100 + 4 * i as u32, *v);
    }
    cpu.set_cp0_reg(STATUS, if r.chance(70) { 0x3400_FF01 } else { 0x2400_8001 } | if r.chance(20) { 0x0400_0000 } else { 0 });
    cpu.set_cp0_reg(COMPARE, r.below(3000));
    if r.chance(20) {
        cpu.set_cp0_reg(WATCHLO, (DATA + 0x10) as u64 | 3);
    }
    cpu.fcr31 = [0, 0, 0, 1, 2, 3, 0x80, 0x0100_0000][r.below(8) as usize];
    for i in 1..16 {
        cpu.gpr[i] = match r.below(4) {
            0 => r.below(16),
            1 => r.next() as u32 as i32 as u64,
            2 => r.next(),
            _ => (DATA as u64 + 0x100 + r.below(12) * 4) | KSEG0,
        };
    }
    for i in 16..24 {
        cpu.gpr[i] = match r.below(10) {
            0 => 0xFFFF_FFFF_A000_0000 + DATA as u64,
            1 => 0xFFFF_FFFF_A400_0000,
            9 if r.chance(30) => 0xFFFF_FFFF_8400_0000 + 0x10 * r.below(64),
            2 => DATA as u64,
            3 => 0xFFFF_FFFF_8000_0000 + CODE as u64,
            4 => r.next(),
            _ => KSEG0 + DATA as u64 + 0x400 * r.below(8),
        };
    }
    let tlb_code = r.chance(25);
    for i in [24, 25, 27, 28] {
        let seg = if tlb_code && r.chance(70) { 0x1000_0000 } else { KSEG0 };
        let mis = if r.chance(25) { 1 + r.below(3) } else { 0 };
        cpu.gpr[i] = seg + CODE as u64 + 4 * r.below(len as u64) + mis;
    }
    for i in 0..32 {
        cpu.fpr[i] = if r.chance(50) { bus.rd(DATA + 0x100 + 4 * r.below(12) as u32, 4) } else { r.next() };
    }
    if tlb_code {
        // Run the code through a TLB mapping: 0x1000_0000 -> 0, cached.
        cpu.set_cp0_reg(PAGEMASK, 0);
        cpu.set_cp0_reg(ENTRYHI, 0x1000_0000);
        cpu.set_cp0_reg(ENTRYLO0, 0x1F);
        cpu.set_cp0_reg(ENTRYLO1, (1 << 6) | 0x1F);
        cpu.tlbw(r.below(32) as usize);
        cpu.set_pc(0x1000_0000 + CODE as u64);
    } else {
        cpu.set_pc(KSEG0 + CODE as u64);
    }
    cpu.enter_fast();
    (cpu, bus)
}

/// Run one window the way `N64::step_perf` used to: `step_instr` until
/// `budget` cycles passed, the bus is dirty or a self-branch was taken.
fn window_ref(cpu: &mut Cpu, bus: &mut TBus, budget: u64) {
    let end = bus.now + budget;
    while bus.now < end {
        bus.now += cpu.step_instr(bus) as u64;
        if bus.dirty || cpu.idle_flag {
            break;
        }
    }
}

fn run_pair(seed: u64, windows: usize) {
    let (mut a, mut ba) = setup(seed);
    let (mut b, mut bb) = setup(seed);
    let mut r = Rng(seed.wrapping_mul(7) | 1);
    for w in 0..windows {
        let max = if r.chance(50) { 40 } else { 600 };
        let budget = 1 + r.below(max);
        window_ref(&mut a, &mut ba, budget);
        let t0 = bb.now;
        let n = b.run_perf(&mut bb, budget);
        assert_eq!(bb.now, t0 + n, "seed {seed}: run_perf result");
        assert_eq!(ba.now, bb.now, "seed {seed} window {w}: time");
        assert_eq!(ba.log, bb.log, "seed {seed} window {w}: bus log");
        let (da, db) = (digest(&a), digest(&b));
        if da != db {
            let i = (0..da.len()).find(|&i| da[i] != db[i]).unwrap();
            panic!("seed {seed} window {w}: state differs at digest index {i}: {:#x} vs {:#x}", da[i], db[i]);
        }
        assert_eq!(ba.ram, bb.ram, "seed {seed} window {w}: memory");
        // What the machine does between windows.
        for (cpu, bus) in [(&mut a, &mut ba), (&mut b, &mut bb)] {
            bus.dirty = false;
            cpu.idle_flag = false;
        }
        if r.chance(10) {
            let (line, on) = (r.below(5) as u8, r.chance(50));
            a.set_irq(line, on);
            b.set_irq(line, on);
        }
    }
}

#[test]
fn run_perf_matches_step_instr() {
    let n = if cfg!(debug_assertions) { 300 } else { 3000 };
    for seed in 1..=n {
        run_pair(seed * 0x9E37_79B9, 200);
    }
}

/// Debug aid: `PERF_SEED=<seed> cargo test debug_seed -- --ignored --nocapture`
/// prints the reference trace of the first differing window.
#[test]
#[ignore]
fn debug_seed() {
    let seed: u64 = std::env::var("PERF_SEED").unwrap().parse().unwrap();
    let (mut a, mut ba) = setup(seed);
    let (mut b, mut bb) = setup(seed);
    let mut r = Rng(seed.wrapping_mul(7) | 1);
    for w in 0..200 {
        let max = if r.chance(50) { 40 } else { 600 };
        let budget = 1 + r.below(max);
        let snap = (digest(&a), ba.now);
        let end = ba.now + budget;
        let mut trace = Vec::new();
        while ba.now < end {
            let (pc, valid, inst) = (a.icrf.pc, a.icrf.valid, a.cached_word(a.icrf.pc));
            let c = a.step_instr(&mut ba) as u64;
            ba.now += c;
            trace.push(format!("t={} pc={pc:x} valid={valid} inst={inst:x?} cost={c} gpr1..4={:x?}", ba.now - c, &a.gpr[1..5]));
            if ba.dirty || a.idle_flag {
                break;
            }
        }
        b.run_perf(&mut bb, budget);
        let (da, db) = (digest(&a), digest(&b));
        if da != db || ba.now != bb.now {
            eprintln!("window {w} budget {budget} start {}: ref now {} perf now {}", snap.1, ba.now, bb.now);
            for t in &trace {
                eprintln!("  {t}");
            }
            for i in 0..da.len() {
                if da[i] != db[i] {
                    eprintln!("  digest[{i}]: ref {:#x} perf {:#x}", da[i], db[i]);
                }
            }
            panic!();
        }
        for (cpu, bus) in [(&mut a, &mut ba), (&mut b, &mut bb)] {
            bus.dirty = false;
            cpu.idle_flag = false;
        }
        if r.chance(10) {
            let (line, on) = (r.below(5) as u8, r.chance(50));
            a.set_irq(line, on);
            b.set_irq(line, on);
        }
    }
}
