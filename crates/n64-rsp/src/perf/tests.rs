//! Differential tests: random RSP programs run through the exact core
//! ([`Rsp::run`]) and the block core ([`Rsp::run_perf`]) must end in the same
//! architectural state after the same number of cycles.

use crate::{Rsp, RspHost};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u32) -> u32 {
        (self.next() >> 20) as u32 % n
    }
    fn chance(&mut self, pct: u32) -> bool {
        self.below(100) < pct
    }
}

/// Mock host whose time is the RSP's own clock: `now` is set to the
/// batch's first cycle before every batch (like `n64-core`'s timed host),
/// and DPC reads return values derived from it, so every COP0 access checks
/// the cycle it happens on.
#[derive(Clone)]
struct Host {
    rdram: Vec<u8>,
    now: u64,
    log: Vec<(u8, u64, u32)>,
    intr: bool,
    stop_on_dirty: bool,
    dirty: bool,
}

impl RspHost for Host {
    fn rdram_len(&self) -> usize {
        self.rdram.len()
    }
    fn rdram_read(&mut self, addr: usize, len: usize) -> &[u8] {
        &self.rdram[addr..addr + len]
    }
    fn rdram_write(&mut self, addr: usize, len: usize) -> &mut [u8] {
        self.log.push((0, self.now, addr as u32 ^ (len as u32) << 24));
        &mut self.rdram[addr..addr + len]
    }
    fn dpc_read(&mut self, reg: usize) -> u32 {
        let v = (self.now as u32).wrapping_mul(0x9E37_79B9) ^ reg as u32;
        self.log.push((1, self.now, v));
        v
    }
    fn dpc_write(&mut self, reg: usize, value: u32) {
        self.log.push((2, self.now, value ^ reg as u32));
        self.dirty = true;
    }
    fn set_sp_interrupt(&mut self, asserted: bool) {
        self.log.push((3, self.now, asserted as u32));
        self.intr = asserted;
        self.dirty = true;
    }
    fn tick(&mut self) {
        self.now += 1;
    }
    fn stop(&self) -> bool {
        self.stop_on_dirty && self.dirty
    }
}

fn it(op: u32, rs: u32, rt: u32, imm: u32) -> u32 {
    (op << 26) | (rs << 21) | (rt << 16) | (imm & 0xFFFF)
}
fn sp(funct: u32, rs: u32, rt: u32, rd: u32, sa: u32) -> u32 {
    (rs << 21) | (rt << 16) | (rd << 11) | (sa << 6) | funct
}

/// Generate one random instruction at word `i` of a program of `n` words.
fn gen(r: &mut Rng, i: u32, n: u32) -> u32 {
    // Registers: mostly 1..=8 so that values and hazards interact; r0 too.
    let reg = |r: &mut Rng| if r.chance(5) { 0 } else { 1 + r.below(8) };
    let off = |r: &mut Rng, i: u32| -> u32 {
        // Branch offset to a word within the program (relative to i+1).
        let t = r.below(n) as i32;
        (t - (i as i32 + 1)) as u32 & 0xFFFF
    };
    match r.below(100) {
        0..=29 => {
            // ALU
            let (s, t, d) = (reg(r), reg(r), reg(r));
            match r.below(22) {
                0 => sp(0x00, 0, t, d, r.below(32)),
                1 => sp(0x02, 0, t, d, r.below(32)),
                2 => sp(0x03, 0, t, d, r.below(32)),
                3 => sp(0x04, s, t, d, 0),
                4 => sp(0x06, s, t, d, 0),
                5 => sp(0x07, s, t, d, 0),
                6 => sp(0x20 + r.below(12), s, t, d, 0),
                7 => sp(0x2A + r.below(2), s, t, d, 0),
                8..=14 => it(0x08 + r.below(8), s, t, r.next() as u32),
                15 => it(0x09, s, t, r.below(64)),
                16 => it(0x0F, 0, t, r.below(2) * 0x0FFF),
                _ => sp(0x21, s, t, d, 0),
            }
        }
        30..=44 => {
            // Scalar loads / stores (also unaligned and wrapping).
            let op = [0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2B][r.below(11) as usize];
            it(op, reg(r), reg(r), r.below(0x1000) | if r.chance(10) { 0xF000 } else { 0 })
        }
        45..=54 => {
            // Branches and jumps.
            let (s, t) = (reg(r), reg(r));
            match r.below(12) {
                0 => it(0x04, s, t, off(r, i)),
                1 => it(0x05, s, t, off(r, i)),
                2 => it(0x06, s, 0, off(r, i)),
                3 => it(0x07, s, 0, off(r, i)),
                4 => it(0x01, s, [0x00, 0x01, 0x10, 0x11][r.below(4) as usize], off(r, i)),
                5 => (0x02 << 26) | r.below(n),
                6 => (0x03 << 26) | r.below(n),
                7 => sp(0x08, s, 0, 0, 0),
                8 => sp(0x09, s, 0, if r.chance(20) { 0 } else { 31 }, 0),
                9 => it(0x04, 0, 0, off(r, i)),
                _ => it(0x05, s, 0, off(r, i)),
            }
        }
        55..=59 => {
            // COP0 reads: SP registers and DPC registers.
            (0x10 << 26) | (reg(r) << 16) | (r.below(16) << 11)
        }
        60..=63 => {
            // COP0 writes: DMA setup, semaphore, status (no halt/sstep
            // mostly), DPC.
            let rd = [0, 0, 1, 1, 2, 3, 4, 7, 8, 9, 11][r.below(11) as usize];
            (0x10 << 26) | (4 << 21) | (reg(r) << 16) | (rd << 11)
        }
        64..=66 => {
            // COP2 moves.
            let e = r.below(16);
            [0x00u32, 0x02, 0x04, 0x06][r.below(4) as usize] << 21 | (0x12 << 26) | (reg(r) << 16) | (r.below(32) << 11) | (e << 7)
        }
        67..=84 => {
            // Vector computational op (any funct incl. reserved ones).
            (0x12 << 26) | (1 << 25) | (r.below(16) << 21) | (r.below(32) << 16) | (r.below(32) << 11) | (r.below(32) << 6) | r.below(64)
        }
        85..=96 => {
            // LWC2 / SWC2, every op, element and offset.
            let op = if r.chance(50) { 0x32 } else { 0x3A };
            (op << 26) | (reg(r) << 21) | (r.below(32) << 16) | (r.below(12) << 11) | (r.below(16) << 7) | r.below(128)
        }
        97 => {
            if r.chance(30) {
                0x0D // BREAK
            } else {
                0
            }
        }
        _ => 0,
    }
}

/// Setup code: initialise registers to values useful as DMA parameters and
/// addresses, then the random body. Returns the full IMEM image.
fn program(r: &mut Rng, n: u32) -> Vec<u32> {
    let mut p: Vec<u32> = (0..n).map(|i| gen(r, i, n)).collect();
    // Seed registers with useful values (also through the body later).
    let vals = [0x0000_0040u32, 0x1000, 0x0000_0FF8, 0x0002_0000, 0x0000_100F, 0x0010_7008, 0x1FF8, 0x0000_0007];
    for (k, v) in vals.iter().enumerate() {
        if r.chance(70) {
            let w = (k as u32 * 2) % n;
            p[w as usize] = it(0x0F, 0, k as u32 + 1, v >> 16);
            p[w as usize + 1] = it(0x0D, k as u32 + 1, k as u32 + 1, v & 0xFFFF);
        }
    }
    // Polling loops on SP registers (DMA busy/full, status bits, DMA
    // progress), in the shapes microcode uses.
    for _ in 0..r.below(4) {
        if n < 24 {
            break;
        }
        let q = 16 + r.below(n - 20) as usize;
        let x = 1 + r.below(8);
        let rd = [4u32, 5, 6, 5, 6, 0, 1, 2, 3][r.below(9) as usize];
        let mfc0 = (0x10 << 26) | (x << 16) | (rd << 11);
        let br = |r: &mut Rng, off: u32| it(if r.chance(70) { 0x05 } else { 0x04 }, x, 0, off & 0xFFFF);
        match r.below(3) {
            0 => {
                p[q] = mfc0;
                p[q + 1] = br(r, (-2i32) as u32);
                p[q + 2] = if r.chance(50) { 0 } else { it(0x09, 9 + r.below(4), 9 + r.below(4), 1) };
            }
            1 => {
                p[q] = br(r, (-1i32) as u32);
                p[q + 1] = mfc0;
            }
            _ => {
                p[q] = mfc0;
                p[q + 1] = it(0x0C, x, x, [1u32, 0x80, 0x200, 0x7F, 0xFFFF][r.below(5) as usize]);
                p[q + 2] = br(r, (-3i32) as u32);
                p[q + 3] = 0;
            }
        }
    }
    p
}

fn snapshot(rsp: &Rsp) -> String {
    format!(
        "pc={:x} next={:x} gpr={:x?} vr={:x?} acc={:x?}{:x?}{:x?} vco={:x} vcc={:x} vce={:x} div={:x} {:x} {} halted={} broke={} sstep={} ib={} sig={:x} sem={} dma={:?} {:?} busy={} full={} timer={} lm={:x} lm2={:x} stall={} aj={} cycles={}",
        rsp.pc,
        rsp.next_pc,
        rsp.gpr,
        rsp.vu.vr,
        rsp.vu.acc_h,
        rsp.vu.acc_m,
        rsp.vu.acc_l,
        rsp.vu.vco(),
        rsp.vu.vcc(),
        rsp.vu.vce(),
        rsp.vu.div_in,
        rsp.vu.div_out,
        rsp.vu.div_dp,
        rsp.halted,
        rsp.broke,
        rsp.sstep,
        rsp.intr_break,
        rsp.signals,
        rsp.semaphore,
        rsp.dma_cur,
        rsp.dma_pend,
        rsp.dma_busy,
        rsp.dma_full,
        rsp.dma_timer,
        rsp.load_mask,
        rsp.load_mask2,
        rsp.stall,
        rsp.after_jump,
        rsp.cycles
    )
}

/// One random scenario: same program and inputs through both cores with
/// random batch sizes and random CPU-side interference between batches.
fn scenario(seed: u64, stop_on_dirty: bool) -> (u64, usize) {
    let mut r = Rng(seed | 1);
    let n = 16 + r.below(240);
    let prog = program(&mut r, n);
    let mut rsp = Rsp::new();
    {
        let m = rsp.mem_mut();
        for b in m[..0x1000].iter_mut() {
            *b = r.next() as u8;
        }
        for (i, w) in prog.iter().enumerate() {
            m[0x1000 + i * 4..0x1004 + i * 4].copy_from_slice(&w.to_be_bytes());
        }
    }
    for k in 1..32 {
        rsp.gpr[k] = if r.chance(50) { r.next() as u32 } else { r.below(0x2000) };
    }
    for v in 0..32 {
        for e in 0..8 {
            rsp.vu.vr[v][e] = r.next() as u16;
        }
    }
    for e in 0..8 {
        rsp.vu.set_acc(e, ((r.next() as i64) << 16) >> 16);
    }
    rsp.vu.set_vco(r.next() as u16);
    rsp.vu.set_vcc(r.next() as u16);
    rsp.vu.set_vce(r.next() as u16);
    let mut rdram = vec![0u8; 0x2_0000];
    for (i, b) in rdram.iter_mut().enumerate() {
        *b = r.next() as u8;
        // Some RDRAM looks like the program itself (IMEM overlays).
        if i < 0x400 && i / 4 < prog.len() && r.chance(50) {
            *b = prog[(i / 4 + 3) % prog.len()].to_be_bytes()[i % 4];
        }
    }
    let host = Host { rdram, now: 0, log: Vec::new(), intr: false, stop_on_dirty, dirty: false };
    let mut ha = host.clone();
    let mut hb = host;
    let mut a = rsp;
    // The exact core's copy: clone the relevant state.
    let mut b = Rsp::new();
    b.mem.copy_from_slice(&a.mem[..]);
    b.dec_dirty = true;
    b.gpr = a.gpr;
    b.vu = a.vu.clone();
    a.write_pc(0);
    b.write_pc(0);
    a.write_reg(4, 1 | 1 << 8, &mut ha); // clear halt, set intr-on-break
    b.write_reg(4, 1 | 1 << 8, &mut hb);

    let total = 3000 + r.below(6000) as u64;
    let (mut ta, mut tb) = (0u64, 0u64);
    let mut batch = 0;
    while ta < total || tb < total {
        batch += 1;
        // Both cores catch up to the same target time.
        let span = if r.chance(20) { 2000 } else { 120 };
        let m = ta.max(tb);
        let target = (m + 1 + r.below(span) as u64).min(total).max(m);
        // CPU-side interference before the batch (identical for both;
        // only while the block core is not ahead in time).
        let calm = b.debt == 0;
        if calm && r.chance(10) {
            let reg = [2usize, 3, 4, 7, 0, 1][r.below(6) as usize];
            let v = match reg {
                4 => [1u32, 2, 1 << 9, 1 << 10, 1 << 3, 1 << 4, 1 << 6, 1 << 5][r.below(8) as usize],
                0 => r.below(0x2000),
                1 => r.below(0x1_F000),
                _ => r.below(0x0030_0FFF),
            };
            a.write_reg(reg, v, &mut ha);
            b.write_reg(reg, v, &mut hb);
        }
        if calm && r.chance(5) {
            let o = 0x1000 + 4 * r.below(n) as usize;
            let w = gen(&mut r, ((o - 0x1000) / 4) as u32, n);
            a.write_mem32(o, w);
            b.write_mem32(o, w);
        }
        if calm && r.chance(3) {
            let pc = 4 * r.below(n);
            a.write_pc(pc);
            b.write_pc(pc);
        }
        ha.dirty = false;
        hb.dirty = false;
        // Exact core (reference).
        if ta < target {
            ha.now = ta;
            a.run(&mut ha, (target - ta) as u32);
            ta = if ha.dirty && stop_on_dirty { ha.now } else { target };
        }
        if tb < target {
            hb.now = tb;
            b.run_perf(&mut hb, (target - tb) as u32);
            tb = if hb.dirty && stop_on_dirty { hb.now } else { target };
        }
        if ta != tb {
            // One side stopped early (MI dirty): run the other one to the
            // same point, then both must agree again.
            assert!(stop_on_dirty, "seed {seed:#x}: time diverged without stop");
        }
        let _ = batch;
    }
    // The block core may have run ahead into the next batch.
    if b.debt != 0 {
        let d = b.debt;
        ha.now = ta;
        a.run(&mut ha, d);
        b.debt = 0;
    }
    assert_eq!(snapshot(&a), snapshot(&b), "seed {seed:#x} (prog len {n})");
    assert_eq!(ha.log, hb.log, "seed {seed:#x}: host interaction log");
    assert!(a.mem[..] == b.mem[..], "seed {seed:#x}: memory");
    assert!(ha.rdram == hb.rdram, "seed {seed:#x}: RDRAM");
    (a.cycles, ha.log.len())
}

#[test]
fn random_programs_match_exact_core() {
    let (mut cyc, mut ev) = (0, 0);
    for s in 0..3000u64 {
        let (c, e) = scenario(0x5EED_0000u64.wrapping_add(s.wrapping_mul(0x9E37_79B9_7F4A_7C15)), false);
        cyc += c;
        ev += e;
    }
    eprintln!("running cycles {cyc}, host events {ev}, polling iterations skipped {}", super::POLL_SKIPS.load(std::sync::atomic::Ordering::Relaxed));
}

#[test]
fn random_programs_match_exact_core_with_stops() {
    for s in 0..1500u64 {
        scenario(0xD1A7_0000u64.wrapping_add(s.wrapping_mul(0x9E37_79B9_7F4A_7C15)), true);
    }
}
