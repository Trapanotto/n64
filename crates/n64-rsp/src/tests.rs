use super::*;

// ------------------------------------------------------------------ mock

struct Host {
    rdram: Vec<u8>,
    dpc: [u32; 8],
    dpc_writes: Vec<(usize, u32)>,
    intr: bool,
    intr_raises: u32,
}

impl Host {
    fn new() -> Self {
        Self { rdram: vec![0; 0x10_0000], dpc: [0; 8], dpc_writes: Vec::new(), intr: false, intr_raises: 0 }
    }
}

impl RspHost for Host {
    fn rdram_len(&self) -> usize {
        self.rdram.len()
    }
    fn rdram_read(&mut self, addr: usize, len: usize) -> &[u8] {
        &self.rdram[addr..addr + len]
    }
    fn rdram_write(&mut self, addr: usize, len: usize) -> &mut [u8] {
        &mut self.rdram[addr..addr + len]
    }
    fn dpc_read(&mut self, reg: usize) -> u32 {
        self.dpc[reg]
    }
    fn dpc_write(&mut self, reg: usize, value: u32) {
        self.dpc[reg] = value;
        self.dpc_writes.push((reg, value));
    }
    fn set_sp_interrupt(&mut self, asserted: bool) {
        if asserted {
            self.intr_raises += 1;
        }
        self.intr = asserted;
    }
}

// ------------------------------------------------------------- assembler

fn sp(funct: u32, rs: u32, rt: u32, rd: u32, sa: u32) -> u32 {
    (rs << 21) | (rt << 16) | (rd << 11) | (sa << 6) | funct
}
fn it(op: u32, rs: u32, rt: u32, imm: u32) -> u32 {
    (op << 26) | (rs << 21) | (rt << 16) | (imm & 0xFFFF)
}
fn addiu(rt: u32, rs: u32, imm: i32) -> u32 {
    it(0x09, rs, rt, imm as u32)
}
fn ori(rt: u32, rs: u32, imm: u32) -> u32 {
    it(0x0D, rs, rt, imm)
}
fn lui(rt: u32, imm: u32) -> u32 {
    it(0x0F, 0, rt, imm)
}
fn addu(rd: u32, rs: u32, rt: u32) -> u32 {
    sp(0x21, rs, rt, rd, 0)
}
fn beq(rs: u32, rt: u32, off: i32) -> u32 {
    it(0x04, rs, rt, off as u32)
}
fn bne(rs: u32, rt: u32, off: i32) -> u32 {
    it(0x05, rs, rt, off as u32)
}
fn j(target: u32) -> u32 {
    (0x02 << 26) | (target >> 2)
}
fn jal(target: u32) -> u32 {
    (0x03 << 26) | (target >> 2)
}
fn lw(rt: u32, rs: u32, imm: i32) -> u32 {
    it(0x23, rs, rt, imm as u32)
}
fn sw(rt: u32, rs: u32, imm: i32) -> u32 {
    it(0x2B, rs, rt, imm as u32)
}
fn mfc0(rt: u32, rd: u32) -> u32 {
    (0x10 << 26) | (rt << 16) | (rd << 11)
}
fn mtc0(rt: u32, rd: u32) -> u32 {
    (0x10 << 26) | (4 << 21) | (rt << 16) | (rd << 11)
}
fn mfc2(rt: u32, vs: u32, e: u32) -> u32 {
    (0x12 << 26) | (rt << 16) | (vs << 11) | (e << 7)
}
fn mtc2(rt: u32, vs: u32, e: u32) -> u32 {
    (0x12 << 26) | (4 << 21) | (rt << 16) | (vs << 11) | (e << 7)
}
fn cfc2(rt: u32, rd: u32) -> u32 {
    (0x12 << 26) | (2 << 21) | (rt << 16) | (rd << 11)
}
fn ctc2(rt: u32, rd: u32) -> u32 {
    (0x12 << 26) | (6 << 21) | (rt << 16) | (rd << 11)
}
fn vop(funct: u32, vd: u32, vs: u32, vt: u32, e: u32) -> u32 {
    (0x12 << 26) | (1 << 25) | (e << 21) | (vt << 16) | (vs << 11) | (vd << 6) | funct
}
fn lwc2(op: u32, vt: u32, base: u32, e: u32, off: i32) -> u32 {
    (0x32 << 26) | (base << 21) | (vt << 16) | (op << 11) | (e << 7) | (off as u32 & 0x7F)
}
fn swc2(op: u32, vt: u32, base: u32, e: u32, off: i32) -> u32 {
    (0x3A << 26) | (base << 21) | (vt << 16) | (op << 11) | (e << 7) | (off as u32 & 0x7F)
}
const NOP: u32 = 0;
const BREAK: u32 = 0x0D;

fn load_prog(rsp: &mut Rsp, at: u32, prog: &[u32]) {
    for (i, w) in prog.iter().enumerate() {
        let a = 0x1000 + ((at as usize + i * 4) & 0xFFC);
        rsp.mem_mut()[a..a + 4].copy_from_slice(&w.to_be_bytes());
    }
}

/// Start at PC 0 and run until halted; returns cycles consumed.
fn run(rsp: &mut Rsp, host: &mut Host) -> u32 {
    rsp.write_pc(0);
    rsp.write_reg(4, 1, host); // clear halt
    let mut n = 0;
    while !rsp.halted() {
        rsp.cycle(host);
        n += 1;
        assert!(n < 100_000, "RSP did not halt");
    }
    n
}

fn exec(rsp: &mut Rsp, host: &mut Host, prog: &[u32]) -> u32 {
    let mut p = prog.to_vec();
    p.push(BREAK);
    load_prog(rsp, 0, &p);
    run(rsp, host)
}

fn setup() -> (Rsp, Host) {
    (Rsp::new(), Host::new())
}

// ----------------------------------------------------------- scalar core

#[test]
fn power_on_state() {
    let (mut rsp, mut h) = setup();
    assert!(rsp.halted());
    assert_eq!(rsp.read_reg(4, &mut h), 1);
    assert_eq!(rsp.read_pc(), 0);
    // cycle while halted does nothing
    rsp.cycle(&mut h);
    assert_eq!(rsp.read_pc(), 0);
    assert!(rsp.idle());
}

#[test]
fn alu_ops() {
    let (mut rsp, mut h) = setup();
    exec(
        &mut rsp,
        &mut h,
        &[
            lui(1, 0x8000),
            ori(1, 1, 0x00F0),
            sp(0x03, 0, 1, 2, 4),    // sra r2 = r1 >> 4
            sp(0x02, 0, 1, 3, 4),    // srl
            sp(0x00, 0, 1, 4, 1),    // sll
            addiu(5, 0, -1),
            sp(0x2A, 5, 0, 6, 0),    // slt r6 = -1 < 0
            sp(0x2B, 5, 0, 7, 0),    // sltu r7 = 0xffffffff < 0
            it(0x0B, 0, 8, 0xFFFF),  // sltiu r8 = 0 < 0xffffffff
            sp(0x27, 0, 0, 9, 0),    // nor r9 = ~0
            sp(0x22, 0, 5, 10, 0),   // sub r10 = 0 - (-1) (no trap)
            addiu(0, 0, 5),          // write r0 ignored
            it(0x0E, 1, 11, 0xFFFF), // xori zero-extends
            addiu(12, 0, 3),
            sp(0x07, 12, 1, 13, 0), // srav by r12
        ],
    );
    assert_eq!(rsp.gpr(1), 0x8000_00F0);
    assert_eq!(rsp.gpr(2), 0xF800_000F);
    assert_eq!(rsp.gpr(3), 0x0800_000F);
    assert_eq!(rsp.gpr(4), 0x0000_01E0);
    assert_eq!(rsp.gpr(6), 1);
    assert_eq!(rsp.gpr(7), 0);
    assert_eq!(rsp.gpr(8), 1);
    assert_eq!(rsp.gpr(9), 0xFFFF_FFFF);
    assert_eq!(rsp.gpr(10), 1);
    assert_eq!(rsp.gpr(0), 0);
    assert_eq!(rsp.gpr(11), 0x8000_FF0F);
    assert_eq!(rsp.gpr(13), 0xF000_001E);
}

#[test]
fn delay_slot_executes() {
    let (mut rsp, mut h) = setup();
    exec(
        &mut rsp,
        &mut h,
        &[
            beq(0, 0, 2),     // 0x00 -> 0x0C
            addiu(1, 0, 1),   // 0x04 delay slot
            addiu(2, 0, 1),   // 0x08 skipped
            addiu(3, 0, 1),   // 0x0C
            bne(0, 0, 10),    // 0x10 not taken
            addiu(4, 0, 1),   // 0x14
        ],
    );
    assert_eq!((rsp.gpr(1), rsp.gpr(2), rsp.gpr(3), rsp.gpr(4)), (1, 0, 1, 1));
}

#[test]
fn branch_in_delay_slot() {
    // 0x00: j 0x40 ; 0x04: j 0x80 (delay slot)
    // Executes 0x40 (one instruction), then jumps to 0x80.
    let (mut rsp, mut h) = setup();
    load_prog(&mut rsp, 0, &[j(0x40), j(0x80), addiu(9, 0, 9)]);
    load_prog(&mut rsp, 0x40, &[addiu(1, 1, 1), addiu(2, 0, 1), BREAK]);
    load_prog(&mut rsp, 0x80, &[addiu(3, 0, 1), BREAK]);
    run(&mut rsp, &mut h);
    assert_eq!(rsp.gpr(1), 1);
    assert_eq!(rsp.gpr(2), 0);
    assert_eq!(rsp.gpr(3), 1);
    assert_eq!(rsp.gpr(9), 0);
    assert_eq!(rsp.read_pc(), 0x88);
}

#[test]
fn jal_link_and_pc_wrap() {
    let (mut rsp, mut h) = setup();
    load_prog(&mut rsp, 0xFF8, &[jal(0x100), NOP]);
    load_prog(&mut rsp, 0x100, &[sp(0x09, 31, 0, 5, 0), NOP]); // jalr r5, r31
    load_prog(&mut rsp, 0x000, &[BREAK]);
    rsp.write_pc(0xFF8);
    rsp.write_reg(4, 1, &mut h);
    for _ in 0..10 {
        if rsp.halted() {
            break;
        }
        rsp.cycle(&mut h);
    }
    assert!(rsp.halted());
    assert_eq!(rsp.gpr(31), 0x000); // 0xFF8 + 8 wraps
    assert_eq!(rsp.gpr(5), 0x108);
    assert_eq!(rsp.read_pc(), 0x004);
}

#[test]
fn bltzal_links_even_if_not_taken() {
    let (mut rsp, mut h) = setup();
    exec(&mut rsp, &mut h, &[addiu(1, 0, 1), it(0x01, 1, 0x10, 5), NOP]);
    assert_eq!(rsp.gpr(31), 0x0C);
}

#[test]
fn scalar_load_store_wrap() {
    let (mut rsp, mut h) = setup();
    rsp.mem_mut()[0xFFE] = 0x11;
    rsp.mem_mut()[0xFFF] = 0x22;
    rsp.mem_mut()[0x000] = 0x33;
    rsp.mem_mut()[0x001] = 0x44;
    rsp.mem_mut()[0x101] = 0x80;
    exec(
        &mut rsp,
        &mut h,
        &[
            lw(1, 0, 0xFFE),
            it(0x21, 0, 2, 0xFFF), // lh 0xFFF -> 0x2233
            it(0x20, 0, 3, 0x101), // lb sign-extends
            it(0x24, 0, 4, 0x101), // lbu
            addiu(5, 0, 0x7FF),
            sw(1, 5, 0x7FD), // 0xFFC: aligned
            sw(1, 5, 0x7FF), // 0xFFE: wraps
            it(0x23, 0, 6, 0x1FFE), // address bits above 12 ignored
        ],
    );
    assert_eq!(rsp.gpr(1), 0x1122_3344);
    assert_eq!(rsp.gpr(2), 0x2233);
    assert_eq!(rsp.gpr(3), 0xFFFF_FF80);
    assert_eq!(rsp.gpr(4), 0x80);
    assert_eq!(&rsp.mem()[0xFFC..0x1000], &[0x11, 0x22, 0x11, 0x22]);
    assert_eq!(&rsp.mem()[0..2], &[0x33, 0x44]);
    assert_eq!(rsp.gpr(6), 0x1122_3344);
}

#[test]
fn load_use_stall() {
    let (mut rsp, mut h) = setup();
    // Results have a 3-cycle latency.
    // lw; dependent addu; break -> 3 instructions + 2 stalls
    assert_eq!(exec(&mut rsp, &mut h, &[lw(1, 0, 0), addu(2, 1, 1)]), 5);
    // lw; independent; break -> 3
    assert_eq!(exec(&mut rsp, &mut h, &[lw(1, 0, 0), addu(2, 3, 3)]), 3);
    // lw; nop; dependent -> 4 + 1 stall
    assert_eq!(exec(&mut rsp, &mut h, &[lw(1, 0, 0), NOP, addu(2, 1, 1)]), 5);
    // lw; nop; nop; dependent -> 5, no stall
    assert_eq!(exec(&mut rsp, &mut h, &[lw(1, 0, 0), NOP, NOP, addu(2, 1, 1)]), 5);
    // mfc0 also has the latency
    assert_eq!(exec(&mut rsp, &mut h, &[mfc0(1, 4), sw(1, 0, 0)]), 5);
}

#[test]
fn taken_branch_bubble() {
    let (mut rsp, mut h) = setup();
    // beq taken to the BREAK at 0x10: beq, delay slot, bubble, break
    assert_eq!(exec(&mut rsp, &mut h, &[beq(0, 0, 3), NOP, NOP, NOP]), 4);
    // not taken: 5 instructions, no bubble
    assert_eq!(exec(&mut rsp, &mut h, &[bne(0, 0, 3), NOP, NOP, NOP]), 5);
    // jump: same penalty as a taken branch
    assert_eq!(exec(&mut rsp, &mut h, &[j(0x10), NOP, NOP, NOP]), 4);
    // taken to the fall-through address still pays the bubble
    assert_eq!(exec(&mut rsp, &mut h, &[beq(0, 0, 1), NOP]), 4);
}

// ------------------------------------------------- status / break / sstep

#[test]
fn break_sets_halt_broke_and_interrupt() {
    let (mut rsp, mut h) = setup();
    exec(&mut rsp, &mut h, &[NOP]);
    assert_eq!(rsp.read_reg(4, &mut h) & 3, 3);
    assert_eq!(rsp.read_pc(), 8);
    assert!(!h.intr);
    // clear broke, enable intr on break
    rsp.write_reg(4, 1 << 2 | 1 << 8, &mut h);
    assert_eq!(rsp.read_reg(4, &mut h), status::HALT | status::INTR_BREAK);
    run(&mut rsp, &mut h);
    assert!(h.intr);
    assert_eq!(h.intr_raises, 1);
    // clear interrupt via status
    rsp.write_reg(4, 1 << 3, &mut h);
    assert!(!h.intr);
}

#[test]
fn status_set_clear_pairs() {
    let (mut rsp, mut h) = setup();
    // set sstep, intbreak, sig0, sig7
    rsp.write_reg(4, 1 << 6 | 1 << 8 | 1 << 10 | 1 << 24, &mut h);
    let s = rsp.read_reg(4, &mut h);
    assert_eq!(s, status::HALT | status::SSTEP | status::INTR_BREAK | (1 << 7) | (1 << 14));
    // both clear and set for halt: no change; set intr pair both: no change
    rsp.write_reg(4, 0b11 | 0b11 << 3 | 0b11 << 9, &mut h);
    assert_eq!(rsp.read_reg(4, &mut h), s);
    assert_eq!(h.intr_raises, 0);
    // clear sig0 + sstep, set sig3
    rsp.write_reg(4, 1 << 9 | 1 << 5 | 1 << 16, &mut h);
    assert_eq!(rsp.read_reg(4, &mut h), status::HALT | status::INTR_BREAK | (1 << 10) | (1 << 14));
    // set intr
    rsp.write_reg(4, 1 << 4, &mut h);
    assert!(h.intr);
    // clear halt
    rsp.write_reg(4, 1, &mut h);
    assert!(!rsp.halted());
    rsp.write_reg(4, 2, &mut h);
    assert!(rsp.halted());
}

#[test]
fn semaphore() {
    let (mut rsp, mut h) = setup();
    assert_eq!(rsp.read_reg(7, &mut h), 0);
    assert_eq!(rsp.read_reg(7, &mut h), 1);
    rsp.write_reg(7, 0, &mut h);
    assert_eq!(rsp.read_reg(7, &mut h), 0);
    // RSP side via MFC0 $7 sees it set
    exec(&mut rsp, &mut h, &[mfc0(1, 7), mtc0(0, 7), mfc0(2, 7)]);
    assert_eq!(rsp.gpr(1), 1);
    assert_eq!(rsp.gpr(2), 0);
}

#[test]
fn single_step() {
    let (mut rsp, mut h) = setup();
    load_prog(&mut rsp, 0, &[addiu(1, 1, 1), addiu(1, 1, 1), addiu(1, 1, 1), BREAK]);
    rsp.write_reg(4, 1 << 6, &mut h); // sstep
    for i in 1..=3 {
        rsp.write_reg(4, 1, &mut h);
        rsp.cycle(&mut h);
        assert!(rsp.halted());
        assert_eq!(rsp.gpr(1), i);
        assert_eq!(rsp.read_reg(4, &mut h) & status::BROKE, 0);
        rsp.cycle(&mut h); // halted: nothing
        assert_eq!(rsp.gpr(1), i);
    }
}

#[test]
fn rsp_halts_itself_via_mtc0() {
    let (mut rsp, mut h) = setup();
    load_prog(&mut rsp, 0, &[addiu(1, 0, 2), mtc0(1, 4), addiu(2, 0, 7), BREAK]);
    run(&mut rsp, &mut h);
    assert_eq!(rsp.gpr(2), 0);
    assert_eq!(rsp.read_reg(4, &mut h) & status::BROKE, 0);
    assert_eq!(rsp.read_pc(), 8);
}

#[test]
fn cpu_halt_stops_at_next_cycle() {
    let (mut rsp, mut h) = setup();
    load_prog(&mut rsp, 0, &[addiu(1, 1, 1), j(0), addiu(1, 1, 1)]);
    rsp.write_reg(4, 1, &mut h);
    for _ in 0..5 {
        rsp.cycle(&mut h);
    }
    rsp.write_reg(4, 2, &mut h);
    let r = rsp.gpr(1);
    let pc = rsp.read_pc();
    rsp.cycle(&mut h);
    assert_eq!(rsp.gpr(1), r);
    assert_eq!(rsp.read_pc(), pc);
}

#[test]
fn cop0_dpc_forwarding() {
    let (mut rsp, mut h) = setup();
    h.dpc[3] = 0x1234;
    exec(&mut rsp, &mut h, &[addiu(1, 0, 0x100), mtc0(1, 8), mfc0(2, 11)]);
    assert_eq!(h.dpc_writes, vec![(0, 0x100)]);
    assert_eq!(rsp.gpr(2), 0x1234);
}

// ------------------------------------------------------------------- DMA

fn finish_dma(rsp: &mut Rsp, h: &mut Host) -> u32 {
    let mut n = 0;
    while rsp.dma_busy() {
        rsp.cycle(h);
        n += 1;
        assert!(n < 100_000);
    }
    n
}

#[test]
fn dma_read_len_count_skip() {
    let (mut rsp, mut h) = setup();
    for i in 0..0x100 {
        h.rdram[0x1000 + i] = i as u8;
    }
    rsp.write_reg(0, 0x0004, &mut h); // masked to 0x000
    rsp.write_reg(1, 0x1003, &mut h); // masked to 0x1000
    // Written addresses are not readable until a transfer starts with them.
    assert_eq!(rsp.read_reg(0, &mut h), 0);
    assert_eq!(rsp.read_reg(1, &mut h), 0);
    // 16 bytes (len 0xF -> rounds to 16), 2 rows, skip 0x10
    rsp.write_reg(2, 0x010 << 20 | 1 << 12 | 0x00F, &mut h);
    assert!(rsp.dma_busy());
    assert_eq!(rsp.read_reg(4, &mut h) & status::DMA_BUSY, status::DMA_BUSY);
    assert_eq!(rsp.read_reg(6, &mut h), 1);
    let n = finish_dma(&mut rsp, &mut h);
    assert_eq!(n, 2 * (2 + DMA_ROW_OVERHEAD));
    assert_eq!(&rsp.mem()[0..16], &h.rdram[0x1000..0x1010]);
    assert_eq!(&rsp.mem()[16..32], &h.rdram[0x1020..0x1030]);
    assert_eq!(rsp.mem()[32], 0);
    assert_eq!(rsp.read_reg(0, &mut h), 0x020);
    // No skip after the last row.
    assert_eq!(rsp.read_reg(1, &mut h), 0x1030);
    assert_eq!(rsp.read_reg(2, &mut h), 0x0100_0FF8);
    assert_eq!(rsp.read_reg(3, &mut h), 0x0100_0FF8);
    assert_eq!(rsp.read_reg(4, &mut h) & (status::DMA_BUSY | status::DMA_FULL), 0);
}

#[test]
fn dma_len_rounding() {
    let (mut rsp, mut h) = setup();
    for i in 0..32 {
        h.rdram[i] = 0xA0 + i as u8;
    }
    rsp.write_reg(0, 0x100, &mut h);
    rsp.write_reg(1, 0, &mut h);
    rsp.write_reg(2, 0, &mut h); // len 0 -> 8 bytes
    finish_dma(&mut rsp, &mut h);
    assert_eq!(&rsp.mem()[0x100..0x108], &h.rdram[0..8]);
    assert_eq!(rsp.mem()[0x108], 0);
    assert_eq!(rsp.read_reg(0, &mut h), 0x108);
}

#[test]
fn dma_wraps_inside_imem_bank() {
    let (mut rsp, mut h) = setup();
    for i in 0..32 {
        h.rdram[0x2000 + i] = 1 + i as u8;
    }
    rsp.write_reg(0, 0x1FF0, &mut h);
    rsp.write_reg(1, 0x2000, &mut h);
    rsp.write_reg(2, 0x1F, &mut h);
    finish_dma(&mut rsp, &mut h);
    assert_eq!(&rsp.mem()[0x1FF0..0x2000], &h.rdram[0x2000..0x2010]);
    assert_eq!(&rsp.mem()[0x1000..0x1010], &h.rdram[0x2010..0x2020]);
    assert_eq!(rsp.mem()[0x0000], 0); // never crosses into DMEM
    assert_eq!(rsp.read_reg(0, &mut h), 0x1010);
}

#[test]
fn dma_write_and_queue_full() {
    let (mut rsp, mut h) = setup();
    for i in 0..0x40 {
        rsp.mem_mut()[0x200 + i] = 0x40 + i as u8;
    }
    rsp.write_reg(0, 0x200, &mut h);
    rsp.write_reg(1, 0x8000, &mut h);
    rsp.write_reg(3, 0x1F, &mut h); // 32 bytes write
    assert!(rsp.dma_busy() && !rsp.dma_full());
    // queue second request while busy
    rsp.write_reg(0, 0x220, &mut h);
    rsp.write_reg(1, 0x9000, &mut h);
    // current registers still show the running transfer
    assert_eq!(rsp.read_reg(0, &mut h), 0x200);
    rsp.write_reg(3, 0x1F, &mut h);
    assert!(rsp.dma_full());
    assert_eq!(rsp.read_reg(5, &mut h), 1);
    assert_eq!(rsp.read_reg(4, &mut h) & status::DMA_FULL, status::DMA_FULL);
    let n = finish_dma(&mut rsp, &mut h);
    assert_eq!(n, 2 * (4 + DMA_ROW_OVERHEAD));
    assert!(!rsp.dma_full());
    assert_eq!(&h.rdram[0x8000..0x8020], &rsp.mem()[0x200..0x220]);
    assert_eq!(&h.rdram[0x9000..0x9020], &rsp.mem()[0x220..0x240]);
    assert_eq!(rsp.read_reg(0, &mut h), 0x240);
    assert_eq!(rsp.read_reg(1, &mut h), 0x9020);
}

#[test]
fn dma_from_rsp_code_with_busy_poll() {
    let (mut rsp, mut h) = setup();
    for i in 0..64 {
        h.rdram[0x4000 + i] = 0x10 + i as u8;
    }
    exec(
        &mut rsp,
        &mut h,
        &[
            addiu(1, 0, 0x300),
            ori(2, 0, 0x4000),
            addiu(3, 0, 0x3F),
            mtc0(1, 0),
            mtc0(2, 1),
            mtc0(3, 2),
            mfc0(4, 6), // 0x18
            bne(4, 0, -2),
            NOP,
            lw(5, 0, 0x300),
        ],
    );
    assert_eq!(&rsp.mem()[0x300..0x340], &h.rdram[0x4000..0x4040]);
    assert_eq!(rsp.gpr(5), 0x1011_1213);
}

// ----------------------------------------------------------- vector unit

fn set_v(rsp: &mut Rsp, r: usize, v: [u16; 8]) {
    rsp.vu_mut().vr[r] = v;
}
fn v(rsp: &Rsp, r: usize) -> [u16; 8] {
    rsp.vu().vr[r]
}
fn splat(x: u16) -> [u16; 8] {
    [x; 8]
}
fn vexec(rsp: &mut Rsp, h: &mut Host, instrs: &[u32]) {
    exec(rsp, h, instrs);
}

#[test]
fn broadcast_patterns() {
    let (mut rsp, mut h) = setup();
    set_v(&mut rsp, 2, [0, 1, 2, 3, 4, 5, 6, 7]);
    set_v(&mut rsp, 1, splat(0));
    let cases: [(u32, [u16; 8]); 8] = [
        (0, [0, 1, 2, 3, 4, 5, 6, 7]),
        (1, [0, 1, 2, 3, 4, 5, 6, 7]),
        (2, [0, 0, 2, 2, 4, 4, 6, 6]),
        (3, [1, 1, 3, 3, 5, 5, 7, 7]),
        (4, [0, 0, 0, 0, 4, 4, 4, 4]),
        (7, [3, 3, 3, 3, 7, 7, 7, 7]),
        (8, [0; 8]),
        (13, [5; 8]),
    ];
    for (e, want) in cases {
        vexec(&mut rsp, &mut h, &[vop(0x2A, 3, 1, 2, e)]); // vor
        assert_eq!(v(&rsp, 3), want, "e={e}");
        assert_eq!(rsp.vu().acc_l, want);
    }
}

#[test]
fn vmulf_vmulu() {
    let (mut rsp, mut h) = setup();
    set_v(&mut rsp, 1, [0x8000, 0x4000, 0xC000, 0, 0x7FFF, 1, 0xFFFF, 0x8000]);
    set_v(&mut rsp, 2, [0x8000, 0x4000, 0x4000, 5, 0x7FFF, 1, 0xFFFF, 0x7FFF]);
    vexec(&mut rsp, &mut h, &[vop(0x00, 3, 1, 2, 0), vop(0x01, 4, 1, 2, 0)]);
    assert_eq!(v(&rsp, 3), [0x7FFF, 0x2000, 0xE000, 0, 0x7FFE, 0, 0, 0x8001]);
    assert_eq!(v(&rsp, 4), [0xFFFF, 0x2000, 0, 0, 0x7FFE, 0, 0, 0]);
    let vu = rsp.vu();
    assert_eq!((vu.acc_h[0], vu.acc_m[0], vu.acc_l[0]), (0, 0x8000, 0x8000));
    assert_eq!((vu.acc_h[2], vu.acc_m[2], vu.acc_l[2]), (0xFFFF, 0xE000, 0x8000));
    // 0x7FFF^2*2+0x8000 = 0x7FFE8002 + ... = 0x7FFF0002 -> mid 0x7FFE? check acc
    assert_eq!(vu.acc(4), 0x7FFE_0002 + 0x8000);
    assert_eq!(vu.acc(7), -0x7FFF_0000i64 + 0x8000);
}

#[test]
fn vmacf_accumulates_and_clamps() {
    let (mut rsp, mut h) = setup();
    set_v(&mut rsp, 1, splat(0x4000));
    vexec(&mut rsp, &mut h, &[vop(0x00, 3, 1, 1, 0), vop(0x08, 3, 1, 1, 0)]);
    assert_eq!(v(&rsp, 3), splat(0x4000));
    vexec(&mut rsp, &mut h, &[vop(0x08, 3, 1, 1, 0), vop(0x08, 3, 1, 1, 0)]);
    assert_eq!(v(&rsp, 3), splat(0x7FFF));
    assert_eq!(rsp.vu().acc(0), 0x8000_8000);
    vexec(&mut rsp, &mut h, &[vop(0x09, 4, 1, 1, 0)]); // vmacu
    assert_eq!(v(&rsp, 4), splat(0xFFFF));
    // drive negative with vmacf of -0.5*0.5 many times
    set_v(&mut rsp, 2, splat(0xC000));
    let mut p = vec![];
    for _ in 0..8 {
        p.push(vop(0x08, 3, 1, 2, 0));
    }
    vexec(&mut rsp, &mut h, &p);
    // acc = 0xA0008000 - 8*0x20000000 -> ACC[47:16] = -0x6000, in range
    assert_eq!(rsp.vu().acc(0), 0xA000_8000 - 8 * 0x2000_0000);
    assert_eq!(v(&rsp, 3), splat(0xA000));
    p.truncate(2);
    p.push(vop(0x09, 4, 1, 2, 0));
    vexec(&mut rsp, &mut h, &p);
    assert_eq!(rsp.vu().acc(0), 0xA000_8000 - 11 * 0x2000_0000);
    assert_eq!(v(&rsp, 3), splat(0x8000)); // last vmacf clamped
    assert_eq!(v(&rsp, 4), splat(0)); // vmacu negative -> 0
}

#[test]
fn vmud_vmad_family() {
    let (mut rsp, mut h) = setup();
    set_v(&mut rsp, 1, [0xFFFF, 0xFFFF, 2, 0x7FFF, 0xFFFE, 0, 0, 0]);
    set_v(&mut rsp, 2, [0xFFFF, 0xFFFF, 3, 0x7FFF, 0x7FFF, 0, 0, 0]);
    vexec(
        &mut rsp,
        &mut h,
        &[
            vop(0x04, 3, 1, 2, 0), // vmudl
            vop(0x05, 4, 1, 2, 0), // vmudm
            vop(0x06, 5, 1, 2, 0), // vmudn
            vop(0x07, 6, 1, 2, 0), // vmudh
        ],
    );
    assert_eq!(v(&rsp, 3)[0], 0xFFFE);
    assert_eq!(v(&rsp, 4)[0], 0xFFFF);
    assert_eq!(v(&rsp, 5)[0], 0x0001);
    assert_eq!(v(&rsp, 6)[2..5], [6, 0x7FFF, 0x8000]);
    // acc now holds vmudh results; vmadn/vmadl/vmadm/vmadh with zero inputs
    // just read clamped slices.
    set_v(&mut rsp, 7, splat(0));
    vexec(
        &mut rsp,
        &mut h,
        &[
            vop(0x0E, 8, 7, 7, 0),
            vop(0x0C, 9, 7, 7, 0),
            vop(0x0D, 10, 7, 7, 0),
            vop(0x0F, 11, 7, 7, 0),
        ],
    );
    // lane 3: acc = 0x3FFF_0001_0000 (positive overflow)
    assert_eq!(v(&rsp, 8)[3], 0xFFFF);
    assert_eq!(v(&rsp, 9)[3], 0xFFFF);
    assert_eq!(v(&rsp, 10)[3], 0x7FFF);
    assert_eq!(v(&rsp, 11)[3], 0x7FFF);
    // lane 4: negative overflow
    assert_eq!(v(&rsp, 8)[4], 0x0000);
    assert_eq!(v(&rsp, 10)[4], 0x8000);
    // lane 2: acc = 6<<16 in range: vmadn returns low (0), vmadh returns mid (6)
    assert_eq!(v(&rsp, 8)[2], 0);
    assert_eq!(v(&rsp, 11)[2], 6);
    // vmadh accumulation: 6<<16 + 2*3<<16 = 12
    vexec(&mut rsp, &mut h, &[vop(0x0F, 12, 1, 2, 0)]);
    assert_eq!(v(&rsp, 12)[2], 12);
    // vmadl accumulates low products: 0xFFFF*0xFFFF>>16 = 0xFFFE on lane 0
    vexec(&mut rsp, &mut h, &[vop(0x04, 13, 1, 2, 0), vop(0x0C, 13, 1, 2, 0)]);
    assert_eq!(rsp.vu().acc(0), 0x1FFFC);
    assert_eq!(v(&rsp, 13)[0], 0xFFFC);
}

#[test]
fn vmulq_vmacq_vrnd() {
    let (mut rsp, mut h) = setup();
    set_v(&mut rsp, 1, [0x0100, 0xFF9C, 0, 0, 0, 0, 0, 0]);
    set_v(&mut rsp, 2, [0x0010, 0x0001, 0, 0, 0, 0, 0, 0]);
    vexec(&mut rsp, &mut h, &[vop(0x03, 3, 1, 2, 0)]);
    assert_eq!(v(&rsp, 3)[0..2], [0x0800, 0xFFD0]);
    let vu = rsp.vu();
    assert_eq!((vu.acc_h[1], vu.acc_m[1], vu.acc_l[1]), (0xFFFF, 0xFFBB, 0));
    // vmacq on lane 0: acc hi:mid = 0x1000 (>= 32, bit5 clear) -> -32
    vexec(&mut rsp, &mut h, &[vop(0x0B, 4, 0, 0, 0)]);
    assert_eq!(rsp.vu().acc_m[0], 0x1000 - 32);
    assert_eq!(v(&rsp, 4)[0], ((0x1000 - 32) >> 1) & !15);
    // lane 1: -69 (negative, bit5 clear: -69 = ...BB -> bit5 = 1) unchanged
    assert_eq!(rsp.vu().acc_m[1], 0xFFBB);

    // VRNDP / VRNDN
    set_v(&mut rsp, 5, splat(0x4000));
    set_v(&mut rsp, 6, splat(5));
    vexec(&mut rsp, &mut h, &[vop(0x00, 7, 5, 5, 0), vop(0x02, 8, 0, 6, 0)]);
    assert_eq!(rsp.vu().acc(0), 0x2000_8005);
    assert_eq!(v(&rsp, 8), splat(0x2000));
    vexec(&mut rsp, &mut h, &[vop(0x00, 7, 5, 5, 0), vop(0x02, 8, 1, 6, 0)]);
    assert_eq!(v(&rsp, 8), splat(0x2005));
    vexec(&mut rsp, &mut h, &[vop(0x00, 7, 5, 5, 0), vop(0x0A, 8, 1, 6, 0)]);
    assert_eq!(rsp.vu().acc(0), 0x2000_8000); // positive acc: VRNDN no-op
}

#[test]
fn vadd_vsub_carry_and_clamp() {
    let (mut rsp, mut h) = setup();
    set_v(&mut rsp, 1, [0x7FFF, 0x8000, 0xFFFF, 1, 2, 0, 0, 0]);
    set_v(&mut rsp, 2, [0x0001, 0x0001, 0x0001, 2, 2, 0, 0, 0]);
    vexec(&mut rsp, &mut h, &[vop(0x10, 3, 1, 2, 0), vop(0x11, 4, 1, 2, 0)]);
    assert_eq!(v(&rsp, 3)[0..5], [0x7FFF, 0x8001, 0, 3, 4]);
    assert_eq!(rsp.vu().acc_l[0], 0x7FFE); // acc from vsub
    assert_eq!(v(&rsp, 4)[0..5], [0x7FFE, 0x8000, 0xFFFE, 0xFFFF, 0]);
    // VADDC / VSUBC flags
    vexec(&mut rsp, &mut h, &[vop(0x14, 5, 1, 2, 0)]);
    assert_eq!(v(&rsp, 5)[0..5], [0x8000, 0x8001, 0, 3, 4]);
    assert_eq!(rsp.vu().vco(), 0x0004);
    // VADD consumes carry and clears VCO
    vexec(&mut rsp, &mut h, &[vop(0x10, 6, 1, 2, 0)]);
    assert_eq!(v(&rsp, 6)[2], 1);
    assert_eq!(rsp.vu().vco(), 0);
    vexec(&mut rsp, &mut h, &[vop(0x15, 7, 1, 2, 0)]);
    assert_eq!(v(&rsp, 7)[0..5], [0x7FFE, 0x7FFF, 0xFFFE, 0xFFFF, 0]);
    // lane3: 1-2 borrow; ne lanes 0..3; lanes 5..7 equal (0-0)
    assert_eq!(rsp.vu().vco(), 0x0F08);
    // VSUB consumes borrow
    vexec(&mut rsp, &mut h, &[vop(0x11, 8, 1, 2, 0)]);
    assert_eq!(v(&rsp, 8)[3], 0xFFFE);
    // VABS
    set_v(&mut rsp, 9, [0xFFFF, 0xFFFF, 0, 5, 0xFFFF, 0, 0, 0]);
    set_v(&mut rsp, 10, [0x0003, 0x8000, 7, 7, 0xFFF0, 0, 0, 0]);
    vexec(&mut rsp, &mut h, &[vop(0x13, 11, 9, 10, 0)]);
    assert_eq!(v(&rsp, 11)[0..5], [0xFFFD, 0x7FFF, 0, 7, 0x0010]);
    assert_eq!(rsp.vu().acc_l[1], 0x8000);
}

#[test]
fn vch_flags() {
    let (mut rsp, mut h) = setup();
    let vs: [i16; 8] = [5, -5, -4, 2, 3, 4, 3, -3];
    let vt: [i16; 8] = [3, 3, 3, -3, -3, -3, 5, -3];
    set_v(&mut rsp, 1, vs.map(|x| x as u16));
    set_v(&mut rsp, 2, vt.map(|x| x as u16));
    vexec(&mut rsp, &mut h, &[vop(0x25, 3, 1, 2, 0)]);
    assert_eq!(v(&rsp, 3), [3, 0xFFFD, 0xFFFD, 3, 3, 4, 3, 0xFFFD]);
    assert_eq!(rsp.vu().vco(), 0x633E);
    assert_eq!(rsp.vu().vcc(), 0xB99E);
    assert_eq!(rsp.vu().vce(), 0x0C);
}

#[test]
fn vcl_flags() {
    let (mut rsp, mut h) = setup();
    set_v(&mut rsp, 1, [5, 3, 7, 0, 0xFFFF, 0, 1, 0xFFFF]);
    set_v(&mut rsp, 2, [3, 5, 9, 2, 1, 0, 2, 2]);
    exec(
        &mut rsp,
        &mut h,
        &[
            ori(1, 0, 0x0408),
            ctc2(1, 1),
            ori(1, 0, 0x0CF8),
            ctc2(1, 0),
            ori(1, 0, 0x00C0),
            ctc2(1, 2),
            vop(0x24, 3, 1, 2, 0),
        ],
    );
    assert_eq!(v(&rsp, 3), [3, 3, 9, 0xFFFE, 0xFFFF, 0, 0xFFFE, 0xFFFF]);
    assert_eq!(rsp.vu().vcc(), 0x0568);
    assert_eq!(rsp.vu().vco(), 0);
    assert_eq!(rsp.vu().vce(), 0);
}

#[test]
fn vcr_flags() {
    let (mut rsp, mut h) = setup();
    let vs: [i16; 8] = [5, -5, -4, -3, 3, 2, 3, -3];
    let vt: [i16; 8] = [3, 3, 3, 3, -3, -3, 5, -5];
    set_v(&mut rsp, 1, vs.map(|x| x as u16));
    set_v(&mut rsp, 2, vt.map(|x| x as u16));
    rsp.vu_mut().set_vco(0xFFFF);
    rsp.vu_mut().set_vce(0xFF);
    vexec(&mut rsp, &mut h, &[vop(0x26, 3, 1, 2, 0)]);
    assert_eq!(v(&rsp, 3), [3, 0xFFFC, 0xFFFC, 0xFFFD, 3, 2, 3, 0xFFFB]);
    assert_eq!(rsp.vu().vcc(), 0xB1A6);
    assert_eq!(rsp.vu().vco(), 0);
    assert_eq!(rsp.vu().vce(), 0);
}

#[test]
fn compare_select_ops() {
    let (mut rsp, mut h) = setup();
    set_v(&mut rsp, 1, [1, 5, 0xFFFF, 4, 4, 4, 4, 4]);
    set_v(&mut rsp, 2, [2, 3, 0x0001, 4, 4, 4, 4, 4]);
    // VLT; lanes 3/4 equal: lane 4 has carry+ne set -> lt true
    rsp.vu_mut().set_vco(0x1010);
    rsp.vu_mut().set_vcc(0xFF00);
    vexec(&mut rsp, &mut h, &[vop(0x20, 3, 1, 2, 0)]);
    assert_eq!(v(&rsp, 3), [1, 3, 0xFFFF, 4, 4, 4, 4, 4]);
    assert_eq!(rsp.vu().vcc(), 0b0001_0101);
    assert_eq!(rsp.vu().vco(), 0);
    // VEQ with ne flag on lane 3
    rsp.vu_mut().set_vco(0x0800);
    vexec(&mut rsp, &mut h, &[vop(0x21, 3, 1, 2, 0)]);
    assert_eq!(rsp.vu().vcc(), 0b1111_0000);
    // VNE
    rsp.vu_mut().set_vco(0x0800);
    vexec(&mut rsp, &mut h, &[vop(0x22, 3, 1, 2, 0)]);
    assert_eq!(rsp.vu().vcc(), 0b0000_1111);
    // VGE: lane 4 equal with c&ne -> false
    rsp.vu_mut().set_vco(0x1010);
    vexec(&mut rsp, &mut h, &[vop(0x23, 3, 1, 2, 0)]);
    assert_eq!(rsp.vu().vcc(), 0b1110_1010);
    assert_eq!(v(&rsp, 3), [2, 5, 1, 4, 4, 4, 4, 4]);
    // VMRG uses VCC low
    rsp.vu_mut().set_vcc(0x0003);
    rsp.vu_mut().set_vco(0xFFFF);
    vexec(&mut rsp, &mut h, &[vop(0x27, 4, 1, 2, 0)]);
    assert_eq!(v(&rsp, 4), [1, 5, 1, 4, 4, 4, 4, 4]);
    assert_eq!(rsp.vu().vcc(), 0x0003);
    assert_eq!(rsp.vu().vco(), 0);
}

#[test]
fn logical_ops() {
    let (mut rsp, mut h) = setup();
    set_v(&mut rsp, 1, splat(0xF0F0));
    set_v(&mut rsp, 2, splat(0xFF00));
    vexec(
        &mut rsp,
        &mut h,
        &[
            vop(0x28, 3, 1, 2, 0),
            vop(0x29, 4, 1, 2, 0),
            vop(0x2A, 5, 1, 2, 0),
            vop(0x2B, 6, 1, 2, 0),
            vop(0x2C, 7, 1, 2, 0),
            vop(0x2D, 8, 1, 2, 0),
        ],
    );
    assert_eq!(v(&rsp, 3)[0], 0xF000);
    assert_eq!(v(&rsp, 4)[0], 0x0FFF);
    assert_eq!(v(&rsp, 5)[0], 0xFFF0);
    assert_eq!(v(&rsp, 6)[0], 0x000F);
    assert_eq!(v(&rsp, 7)[0], 0x0FF0);
    assert_eq!(v(&rsp, 8)[0], 0xF00F);
    assert_eq!(rsp.vu().acc_l, splat(0xF00F));
}

#[test]
fn vsar_vmov_and_reserved() {
    let (mut rsp, mut h) = setup();
    set_v(&mut rsp, 1, splat(0x4000));
    set_v(&mut rsp, 2, [10, 11, 12, 13, 14, 15, 16, 17]);
    vexec(
        &mut rsp,
        &mut h,
        &[
            vop(0x00, 3, 1, 1, 0), // acc = 0x0000_2000_8000
            vop(0x1D, 4, 0, 0, 8),
            vop(0x1D, 5, 0, 0, 9),
            vop(0x1D, 6, 0, 0, 10),
            vop(0x1D, 7, 0, 0, 3),
        ],
    );
    assert_eq!(v(&rsp, 4), splat(0));
    assert_eq!(v(&rsp, 5), splat(0x2000));
    assert_eq!(v(&rsp, 6), splat(0x8000));
    assert_eq!(v(&rsp, 7), splat(0));
    assert_eq!(rsp.vu().acc(0), 0x2000_8000);
    // VMOV v8[5] = v2[e=13 -> element 5]... use e = 10 -> element 2
    set_v(&mut rsp, 8, splat(0xAAAA));
    vexec(&mut rsp, &mut h, &[vop(0x33, 8, 5, 2, 10)]);
    assert_eq!(v(&rsp, 8), [0xAAAA, 0xAAAA, 0xAAAA, 0xAAAA, 0xAAAA, 12, 0xAAAA, 0xAAAA]);
    assert_eq!(rsp.vu().acc_l, splat(12));
    // VMOV with e = 2 ("0q"): lane 3 reads element 2
    vexec(&mut rsp, &mut h, &[vop(0x33, 8, 3, 2, 2)]);
    assert_eq!(v(&rsp, 8)[3], 12);
    // reserved opcode 0x16 (VADDB): ACC low = vs + vt, vd = 0
    set_v(&mut rsp, 9, splat(0x1234));
    vexec(&mut rsp, &mut h, &[vop(0x16, 9, 2, 2, 0)]);
    assert_eq!(v(&rsp, 9), splat(0));
    assert_eq!(rsp.vu().acc_l, [20, 22, 24, 26, 28, 30, 32, 34]);
    // VEXTT..VINSN (0x38..0x3E) behave the same way
    for op in 0x38..=0x3E {
        set_v(&mut rsp, 9, splat(0x1234));
        rsp.vu_mut().acc_l = splat(0);
        vexec(&mut rsp, &mut h, &[vop(op, 9, 2, 2, 0)]);
        assert_eq!(v(&rsp, 9), splat(0), "op {op:#x}");
        assert_eq!(rsp.vu().acc_l, [20, 22, 24, 26, 28, 30, 32, 34]);
    }
    // VNOP / VNULL change nothing
    set_v(&mut rsp, 9, splat(0x1234));
    vexec(&mut rsp, &mut h, &[vop(0x37, 9, 2, 2, 0), vop(0x3F, 9, 2, 2, 0)]);
    assert_eq!(v(&rsp, 9), splat(0x1234));
}

#[test]
fn vrcp_vrsq() {
    let (mut rsp, mut h) = setup();
    set_v(&mut rsp, 1, [1, 2, 0, 0xFFFF, 0x8000, 3, 4, 0]);
    let mut p = vec![];
    // vrcp v2[elem n] = 1/v1[n]; then capture DIVOUT via vrcph into v3[n]
    for n in 0..6u32 {
        p.push(vop(0x30, 2, n, 1, 8 + n));
        p.push(vop(0x32, 3, n, 0, 8));
    }
    vexec(&mut rsp, &mut h, &p);
    assert_eq!(v(&rsp, 2)[0..6], [0xC000, 0xE000, 0xFFFF, 0x3FFF, 0x0000, 0xA000]);
    assert_eq!(v(&rsp, 3)[0..6], [0x7FFF, 0x3FFF, 0x7FFF, 0x8000, 0xFFFF, 0x2AAA]);
    // ACC low = broadcast of the source vector
    assert_eq!(rsp.vu().acc_l, splat(0)); // last vrcph read v0[0]

    let mut p = vec![];
    for n in [0u32, 1, 6] {
        p.push(vop(0x34, 4, n, 1, 8 + n));
        p.push(vop(0x36, 5, n, 0, 8));
    }
    vexec(&mut rsp, &mut h, &p);
    assert_eq!(v(&rsp, 4)[0], 0xC000);
    assert_eq!(v(&rsp, 5)[0], 0x7FFF);
    assert_eq!(v(&rsp, 4)[1], 0x4000);
    assert_eq!(v(&rsp, 5)[1], 0x5A82);
    assert_eq!(v(&rsp, 4)[6], 0xE000);
    assert_eq!(v(&rsp, 5)[6], 0x3FFF);
}

#[test]
fn vrcp_double_precision() {
    let (mut rsp, mut h) = setup();
    set_v(&mut rsp, 1, [0x0001, 0x0000, 0, 0, 0, 0, 0, 0]);
    // vrcph v2[0], v1[0] (DIVIN=1) ; vrcpl v2[1], v1[1] -> input 0x10000
    vexec(&mut rsp, &mut h, &[vop(0x32, 2, 0, 1, 8), vop(0x31, 2, 1, 1, 9), vop(0x32, 2, 2, 0, 8)]);
    assert_eq!(v(&rsp, 2)[1], 0x7FFF);
    assert_eq!(v(&rsp, 2)[2], 0x0000);
    assert!(rsp.vu().div_dp);
    // VRCPL without DP uses the sign-extended 16-bit input
    rsp.vu_mut().div_dp = false;
    set_v(&mut rsp, 1, [0xFFFF, 0, 0, 0, 0, 0, 0, 0]);
    vexec(&mut rsp, &mut h, &[vop(0x31, 2, 3, 1, 8), vop(0x32, 2, 4, 0, 8)]);
    assert_eq!(v(&rsp, 2)[3], 0x3FFF);
    assert_eq!(v(&rsp, 2)[4], 0x8000);
}

#[test]
fn divide_datapath_edge_values() {
    assert_eq!(Vu::divide(0, false), 0x7FFF_FFFF);
    assert_eq!(Vu::divide(-32768, false), 0xFFFF_0000);
    assert_eq!(Vu::divide(1, false), 0x7FFF_C000);
    assert_eq!(Vu::divide(-1, false), 0x8000_3FFF);
    assert_eq!(Vu::divide(1, true), 0x7FFF_C000);
    assert_eq!(Vu::divide(4, true), 0x3FFF_E000);
    assert_eq!(Vu::divide(2, true), 0x5A82_4000);
}

#[test]
fn mtc2_mfc2_cfc2_ctc2() {
    let (mut rsp, mut h) = setup();
    set_v(&mut rsp, 1, [0x0102, 0x0304, 0x0506, 0x0708, 0x090A, 0x0B0C, 0x0D0E, 0x0F80]);
    exec(
        &mut rsp,
        &mut h,
        &[
            mfc2(1, 1, 0),
            mfc2(2, 1, 1),  // misaligned: 0x0203
            mfc2(3, 1, 15), // bytes 15,0: 0x8001 sign-extended
            mfc2(4, 1, 14), // 0x0F80
            ori(5, 0, 0xAABB),
            mtc2(5, 2, 15), // only byte 15 = 0xAA
            mtc2(5, 2, 3),  // bytes 3,4
            lui(6, 0),
            ori(6, 6, 0x8001),
            ctc2(6, 0),
            cfc2(7, 0),
            ctc2(6, 2),
            cfc2(8, 2),
            cfc2(9, 3),
        ],
    );
    assert_eq!(rsp.gpr(1), 0x0102);
    assert_eq!(rsp.gpr(2), 0x0203);
    assert_eq!(rsp.gpr(3), 0xFFFF_8001);
    assert_eq!(rsp.gpr(4), 0x0F80);
    assert_eq!(v(&rsp, 2), [0, 0x00AA, 0xBB00, 0, 0, 0, 0, 0x00AA]);
    assert_eq!(rsp.gpr(7), 0xFFFF_8001);
    assert_eq!(rsp.gpr(8), 0x01);
    assert_eq!(rsp.gpr(9), 0x01);
}

// --------------------------------------------------- vector loads/stores

fn fill_dmem(rsp: &mut Rsp) {
    for i in 0..0x1000 {
        rsp.mem_mut()[i] = i as u8;
    }
}

fn bytes_of(r: [u16; 8]) -> [u8; 16] {
    let mut b = [0u8; 16];
    for i in 0..8 {
        b[2 * i] = (r[i] >> 8) as u8;
        b[2 * i + 1] = r[i] as u8;
    }
    b
}

#[test]
fn lbv_lsv_llv_ldv() {
    let (mut rsp, mut h) = setup();
    fill_dmem(&mut rsp);
    set_v(&mut rsp, 1, splat(0xAAAA));
    set_v(&mut rsp, 2, splat(0xAAAA));
    set_v(&mut rsp, 3, splat(0xAAAA));
    set_v(&mut rsp, 4, splat(0xAAAA));
    exec(
        &mut rsp,
        &mut h,
        &[
            addiu(1, 0, 0x10),
            lwc2(0, 1, 1, 3, 1),  // lbv v1[3], 1(r1) -> 0x11
            lwc2(1, 2, 1, 15, 0), // lsv v2[15] -> only byte 15 = 0x10
            lwc2(2, 3, 1, 14, 1), // llv v3[14], 4(r1) -> 0x14,0x15 at bytes 14,15
            addiu(2, 0, 0xFFE),
            lwc2(3, 4, 2, 0, 0), // ldv v4[0] from 0xFFE wraps
        ],
    );
    let b1 = bytes_of(v(&rsp, 1));
    assert_eq!(b1[3], 0x11);
    assert_eq!(b1[2], 0xAA);
    assert_eq!(b1[4], 0xAA);
    let b2 = bytes_of(v(&rsp, 2));
    assert_eq!(b2[15], 0x10);
    assert_eq!(b2[0], 0xAA);
    let b3 = bytes_of(v(&rsp, 3));
    assert_eq!(&b3[13..16], &[0xAA, 0x14, 0x15]);
    assert_eq!(b3[0], 0xAA);
    let b4 = bytes_of(v(&rsp, 4));
    assert_eq!(&b4[0..8], &[0xFE, 0xFF, 0, 1, 2, 3, 4, 5]);
    assert_eq!(b4[8], 0xAA);
}

#[test]
fn lqv_lrv() {
    let (mut rsp, mut h) = setup();
    fill_dmem(&mut rsp);
    set_v(&mut rsp, 1, splat(0xAAAA));
    set_v(&mut rsp, 2, splat(0xAAAA));
    set_v(&mut rsp, 3, splat(0xAAAA));
    exec(
        &mut rsp,
        &mut h,
        &[
            addiu(1, 0, 0x13),
            lwc2(4, 1, 1, 0, 0), // lqv v1[0], 0(r1) -> 13 bytes 0x13..0x1F
            lwc2(5, 2, 1, 0, 0), // lrv v2[0], 0(r1) -> bytes 13..15 = 0x10..0x12
            lwc2(4, 3, 1, 8, 1), // lqv v3[8], 0x10(r1)=0x23 -> bytes 8..15 = 0x23..0x2A
        ],
    );
    let b1 = bytes_of(v(&rsp, 1));
    for i in 0..13 {
        assert_eq!(b1[i], 0x13 + i as u8);
    }
    assert_eq!(&b1[13..], &[0xAA; 3]);
    let b2 = bytes_of(v(&rsp, 2));
    assert_eq!(&b2[..13], &[0xAA; 13]);
    assert_eq!(&b2[13..], &[0x10, 0x11, 0x12]);
    let b3 = bytes_of(v(&rsp, 3));
    assert_eq!(&b3[..8], &[0xAA; 8]);
    assert_eq!(&b3[8..], &[0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2A]);
}

#[test]
fn sqv_srv_and_small_stores() {
    let (mut rsp, mut h) = setup();
    let mut r = [0u16; 8];
    for i in 0..8 {
        r[i] = (((0x80 + 2 * i) as u16) << 8) | (0x81 + 2 * i) as u16;
    }
    set_v(&mut rsp, 1, r);
    exec(
        &mut rsp,
        &mut h,
        &[
            addiu(1, 0, 0x23),
            swc2(4, 1, 1, 0, 0),    // sqv -> 0x23..0x2F = bytes 0..12
            swc2(5, 1, 1, 0, 0),    // srv -> 0x20..0x22 = bytes 13..15
            addiu(2, 0, 0x40),
            swc2(4, 1, 2, 8, 0),    // sqv e=8 aligned: wraps register
            addiu(3, 0, 0x60),
            swc2(1, 1, 3, 15, 0),   // ssv e=15: bytes 15,0
            swc2(3, 1, 3, 12, 1),   // sdv e=12 at 0x68: bytes 12..15,0..3
            addiu(4, 0, 0xFFF),
            swc2(2, 1, 4, 0, 0),    // slv at 0xFFF wraps DMEM
        ],
    );
    let m = rsp.mem();
    for i in 0..13 {
        assert_eq!(m[0x23 + i], 0x80 + i as u8);
    }
    assert_eq!(m[0x30], 0);
    assert_eq!(&m[0x20..0x23], &[0x8D, 0x8E, 0x8F]);
    for i in 0..16 {
        assert_eq!(m[0x40 + i], 0x80 + ((i + 8) & 15) as u8);
    }
    assert_eq!(&m[0x60..0x62], &[0x8F, 0x80]);
    assert_eq!(&m[0x68..0x70], &[0x8C, 0x8D, 0x8E, 0x8F, 0x80, 0x81, 0x82, 0x83]);
    assert_eq!(m[0xFFF], 0x80);
    assert_eq!(&m[0..3], &[0x81, 0x82, 0x83]);
}

#[test]
fn lpv_luv_spv_suv() {
    let (mut rsp, mut h) = setup();
    fill_dmem(&mut rsp);
    exec(
        &mut rsp,
        &mut h,
        &[
            addiu(1, 0, 0x41),
            lwc2(6, 1, 1, 0, 0), // lpv: index 1
            lwc2(7, 2, 1, 0, 0), // luv
            addiu(2, 0, 0x48),
            lwc2(6, 3, 2, 2, 0), // lpv e=2 at aligned 0x48: index -2 -> wraps in 16-byte window
        ],
    );
    let mut want = [0u16; 8];
    for i in 0..8 {
        want[i] = ((0x41 + i) as u16) << 8;
    }
    assert_eq!(v(&rsp, 1), want);
    assert_eq!(v(&rsp, 2), want.map(|x| x >> 1));
    let mut want3 = [0u16; 8];
    for i in 0..8u32 {
        want3[i as usize] = ((0x48 + ((i.wrapping_sub(2)) & 15)) as u16) << 8;
    }
    assert_eq!(v(&rsp, 3), want3);

    set_v(&mut rsp, 4, [0x1234, 0x5678, 0x9ABC, 0xDEF0, 0x0180, 0x7FFF, 0x8000, 0xFFFF]);
    exec(
        &mut rsp,
        &mut h,
        &[
            addiu(1, 0, 0x100),
            swc2(6, 4, 1, 0, 0), // spv e=0: high bytes
            swc2(7, 4, 1, 0, 1), // suv e=0 at 0x108: element >> 7
            swc2(6, 4, 1, 8, 2), // spv e=8 at 0x110: element >> 7 for e 8..15, then high bytes
        ],
    );
    let m = rsp.mem();
    assert_eq!(&m[0x100..0x108], &[0x12, 0x56, 0x9A, 0xDE, 0x01, 0x7F, 0x80, 0xFF]);
    assert_eq!(&m[0x108..0x110], &[0x24, 0xAC, 0x35, 0xBD, 0x03, 0xFF, 0x00, 0xFF]);
    assert_eq!(&m[0x110..0x118], &[0x24, 0xAC, 0x35, 0xBD, 0x03, 0xFF, 0x00, 0xFF]);
}

#[test]
fn lhv_shv_lfv_sfv() {
    let (mut rsp, mut h) = setup();
    fill_dmem(&mut rsp);
    set_v(&mut rsp, 2, splat(0xAAAA));
    exec(
        &mut rsp,
        &mut h,
        &[
            addiu(1, 0, 0x50),
            lwc2(8, 1, 1, 0, 0), // lhv
            addiu(2, 0, 0x60),
            lwc2(9, 2, 2, 0, 0), // lfv e=0: elements 0..3
        ],
    );
    let mut want = [0u16; 8];
    for i in 0..8 {
        want[i] = ((0x50 + 2 * i) as u16) << 7;
    }
    assert_eq!(v(&rsp, 1), want);
    assert_eq!(
        v(&rsp, 2),
        [0x60 << 7, 0x64 << 7, 0x68 << 7, 0x6C << 7, 0xAAAA, 0xAAAA, 0xAAAA, 0xAAAA]
    );

    // SHV round trip of LHV
    exec(&mut rsp, &mut h, &[addiu(1, 0, 0x200), swc2(8, 1, 1, 0, 0)]);
    for i in 0..8 {
        assert_eq!(rsp.mem()[0x200 + 2 * i], (0x50 + 2 * i) as u8);
    }
    // SFV
    set_v(&mut rsp, 3, [0x0080, 0x0100, 0x0180, 0x0200, 0x0280, 0x0300, 0x0380, 0x0400]);
    rsp.mem_mut()[0x300..0x340].fill(0xEE);
    exec(
        &mut rsp,
        &mut h,
        &[
            addiu(1, 0, 0x300),
            swc2(9, 3, 1, 0, 0),  // e=0: elements 0..3 at +0,4,8,12
            swc2(9, 3, 1, 8, 1),  // e=8 at 0x310: elements 4..7
            swc2(9, 3, 1, 2, 2),  // e=2 at 0x320: zeros
            swc2(9, 3, 1, 1, 3),  // e=1 at 0x330: 6,7,4,5
        ],
    );
    let m = rsp.mem();
    assert_eq!([m[0x300], m[0x304], m[0x308], m[0x30C]], [1, 2, 3, 4]);
    assert_eq!(m[0x301], 0xEE);
    assert_eq!([m[0x310], m[0x314], m[0x318], m[0x31C]], [5, 6, 7, 8]);
    assert_eq!([m[0x320], m[0x324], m[0x328], m[0x32C]], [0, 0, 0, 0]);
    assert_eq!([m[0x330], m[0x334], m[0x338], m[0x33C]], [7, 8, 5, 6]);
}

#[test]
fn ltv_stv_swv() {
    let (mut rsp, mut h) = setup();
    fill_dmem(&mut rsp);
    for r in 16..24 {
        set_v(&mut rsp, r, splat(0xAAAA));
    }
    // ltv v16, e=2 from 0x100: reg 16+((1+i)&7) element i = mem[0x100 + (2+2i)&15 ..]
    exec(&mut rsp, &mut h, &[addiu(1, 0, 0x100), lwc2(11, 16, 1, 2, 0)]);
    for i in 0..8usize {
        let reg = 16 + ((1 + i) & 7);
        let a = 0x100 + ((2 + 2 * i) & 15);
        let want = ((a as u16 & 0xFF) << 8) | ((a + 1) as u16 & 0xFF);
        assert_eq!(v(&rsp, reg)[i], want, "lane {i}");
        // other lanes untouched
        assert_eq!(v(&rsp, reg)[(i + 1) & 7], 0xAAAA);
    }

    // stv v8, e=2 at 0x200
    for r in 8..16 {
        let mut x = [0u16; 8];
        for i in 0..8 {
            x[i] = ((r as u16) << 8) | i as u16;
        }
        set_v(&mut rsp, r, x);
    }
    exec(&mut rsp, &mut h, &[addiu(1, 0, 0x200), swc2(11, 8, 1, 2, 0)]);
    let m = rsp.mem();
    // reg 8 -> bytes 14,15 (element 7) at mem 14,15; reg 9+k -> element k at mem 2k
    assert_eq!(&m[0x20E..0x210], &[8, 7]);
    for k in 0..7usize {
        assert_eq!(&m[0x200 + 2 * k..0x202 + 2 * k], &[9 + k as u8, k as u8]);
    }

    // swv e=0 at 0x303: byte k at 0x300 + ((3+k)&15)
    set_v(&mut rsp, 1, [0x0001, 0x0203, 0x0405, 0x0607, 0x0809, 0x0A0B, 0x0C0D, 0x0E0F]);
    exec(&mut rsp, &mut h, &[addiu(1, 0, 0x303), swc2(10, 1, 1, 0, 0)]);
    for k in 0..16usize {
        assert_eq!(rsp.mem()[0x300 + ((3 + k) & 15)], k as u8);
    }
    // lwv is a no-op
    set_v(&mut rsp, 2, splat(0x5555));
    exec(&mut rsp, &mut h, &[addiu(1, 0, 0x300), lwc2(10, 2, 1, 0, 0)]);
    assert_eq!(v(&rsp, 2), splat(0x5555));
}

#[test]
fn vector_load_negative_offset() {
    let (mut rsp, mut h) = setup();
    fill_dmem(&mut rsp);
    // lqv v1, -1(r1) with r1 = 0x20 -> address 0x10
    exec(&mut rsp, &mut h, &[addiu(1, 0, 0x20), lwc2(4, 1, 1, 0, -1)]);
    assert_eq!(bytes_of(v(&rsp, 1))[0], 0x10);
    assert_eq!(bytes_of(v(&rsp, 1))[15], 0x1F);
}

#[test]
fn reset_clears_state() {
    let (mut rsp, mut h) = setup();
    exec(&mut rsp, &mut h, &[addiu(1, 0, 5)]);
    rsp.reset();
    assert!(rsp.halted());
    assert_eq!(rsp.gpr(1), 0);
    assert_eq!(rsp.read_pc(), 0);
    assert_eq!(rsp.read_reg(4, &mut h), 1);
}

/// Addresses written while a transfer is running belong to the next request,
/// even if the running transfer completes before the length register is
/// written (F3DZEX queues its display-list fetch behind an output flush this
/// way). A register that is not rewritten keeps the value last written to
/// it; it does not continue from where the finished transfer stopped
/// (krom's DMAAlignment-SP tests).
#[test]
fn dma_addresses_written_while_busy_survive_completion() {
    let (mut rsp, mut h) = setup();
    for i in 0..0x20 {
        rsp.mem_mut()[0x200 + i] = 0x60 + i as u8;
        h.rdram[0x5000 + i] = 0x90 + i as u8;
    }
    rsp.write_reg(0, 0x200, &mut h);
    rsp.write_reg(1, 0x8000, &mut h);
    rsp.write_reg(3, 0x1F, &mut h); // 32-byte flush to RDRAM
    rsp.write_reg(0, 0x920, &mut h);
    rsp.write_reg(1, 0x5000, &mut h);
    finish_dma(&mut rsp, &mut h); // flush completes before the length write
    assert_eq!(rsp.read_reg(0, &mut h), 0x220);
    rsp.write_reg(2, 0x1F, &mut h);
    finish_dma(&mut rsp, &mut h);
    assert_eq!(&rsp.mem()[0x920..0x940], &h.rdram[0x5000..0x5020]);
    assert_eq!(&h.rdram[0x8000..0x8020], &rsp.mem()[0x200..0x220]);

    // Only DRAM_ADDR rewritten: MEM_ADDR starts again at the written 0x920.
    rsp.write_reg(1, 0x5010, &mut h);
    rsp.write_reg(2, 0x7, &mut h);
    finish_dma(&mut rsp, &mut h);
    assert_eq!(&rsp.mem()[0x920..0x928], &h.rdram[0x5010..0x5018]);
    assert_eq!(&rsp.mem()[0x940..0x948], &[0u8; 8]);
    assert_eq!(rsp.read_reg(0, &mut h), 0x928);
}

// ------------------------------------------- multiply reference (48-bit i64)

/// Reference model of the multiply family written directly on the 48-bit
/// accumulator (the original straightforward formulation); the optimised
/// 16-bit-lane implementation must match it bit for bit.
fn ref_mul(funct: u32, vs: [u16; 8], t: [u16; 8], acc: &mut [i64; 8]) -> [u16; 8] {
    let ss = |i: usize| (vs[i] as i16 as i64) * (t[i] as i16 as i64);
    let mut out = [0u16; 8];
    for i in 0..8 {
        let (accum, p) = match funct {
            0x00 | 0x01 => (false, ss(i) * 2 + 0x8000),
            0x08 | 0x09 => (true, ss(i) * 2),
            0x04 | 0x0C => (funct == 0x0C, ((vs[i] as u32 * t[i] as u32) >> 16) as i64),
            0x05 | 0x0D => (funct == 0x0D, (vs[i] as i16 as i64) * (t[i] as i64)),
            0x06 | 0x0E => (funct == 0x0E, (vs[i] as i64) * (t[i] as i16 as i64)),
            _ => (funct == 0x0F, ss(i) << 16),
        };
        let a = if accum { acc[i] + p } else { p };
        let a = (a << 16) >> 16; // truncate to 48 bits, sign-extended
        acc[i] = a;
        let hm = (a >> 16) as i32;
        let (l, m) = (a as u16, (a >> 16) as u16);
        out[i] = match funct {
            0x04 | 0x0C | 0x06 | 0x0E => {
                if hm < -32768 {
                    0
                } else if hm > 32767 {
                    0xFFFF
                } else {
                    l
                }
            }
            0x01 | 0x09 => {
                if hm < 0 {
                    0
                } else if hm > 0x7FFF {
                    0xFFFF
                } else {
                    m
                }
            }
            _ => hm.clamp(-32768, 32767) as u16,
        };
    }
    out
}

#[test]
fn multiply_family_matches_reference() {
    let edge: [u16; 12] = [0, 1, 0x7FFF, 0x8000, 0x8001, 0xFFFF, 0xFFFE, 0x4000, 0xC000, 0x1234, 0xFEDC, 0x00FF];
    let mut seed = 0x1234_5678_9ABC_DEF0u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut pick = || {
        let r = rnd();
        if r & 1 == 0 {
            edge[(r >> 8) as usize % edge.len()]
        } else {
            (r >> 16) as u16
        }
    };
    for &funct in &[0x00u32, 0x01, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0C, 0x0D, 0x0E, 0x0F] {
        for e in 0..16u32 {
            for _ in 0..200 {
                let mut vu = Vu::new();
                let vs: [u16; 8] = std::array::from_fn(|_| pick());
                let vt: [u16; 8] = std::array::from_fn(|_| pick());
                vu.vr[1] = vs;
                vu.vr[2] = vt;
                let mut acc = [0i64; 8];
                for i in 0..8 {
                    let a = ((pick() as u64) << 32 | (pick() as u64) << 16 | pick() as u64) as i64;
                    acc[i] = (a << 16) >> 16;
                    vu.set_acc(i, acc[i]);
                }
                let t: [u16; 8] = std::array::from_fn(|i| vt[vu::SHUFFLE[e as usize][i] as usize]);
                let want = ref_mul(funct, vs, t, &mut acc);
                vu.execute(vop(funct, 3, 1, 2, e));
                assert_eq!(vu.vr[3], want, "funct {funct:#x} e {e} vs {vs:04x?} t {t:04x?}");
                for i in 0..8 {
                    assert_eq!(vu.acc(i), acc[i], "acc funct {funct:#x} lane {i}");
                }
            }
        }
    }
}
