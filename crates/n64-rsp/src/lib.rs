//! Reality Signal Processor — cycle-stepped LLE (scalar unit + vector unit).
//!
//! The public signatures of [`RspHost`] and the core methods of [`Rsp`] are
//! the fixed contract used by `n64-core`.
//!
//! # Timing model
//! * At most one instruction retires per [`Rsp::cycle`] call (dual issue of
//!   SU+VU pairs is NOT modelled).
//! * A scalar load (LB/LH/LW/LBU/LHU/LWU) or a move from a coprocessor
//!   (MFC0/MFC2/CFC2) has a 3-cycle result latency: an instruction reading the
//!   destination GPR right after it stalls 2 cycles, one instruction later
//!   1 cycle (n64brew "RSP CPU pipeline"; same rule as ares).
//! * A jump or taken branch costs one bubble after its delay slot (branch +
//!   delay slot = 3 cycles).
//!   IPL3's semaphore wait loop depends on this timing: with the faster
//!   model its timeout expired before the CPU's 1 MiB PI DMA finished, which
//!   made the OoT/6105 anti-piracy check fail.
//! * Branches have one delay slot; a branch in a delay slot behaves like the
//!   pipelined hardware: the first branch target executes for exactly one
//!   instruction, then control transfers to the second target.
//! * A HALT written by the CPU takes effect at the next cycle boundary (the
//!   instruction in flight completes). An MTC0 to SP_STATUS that sets HALT,
//!   or BREAK, stops the RSP after that instruction.
//! * Vector-unit result latencies / dependency stalls are NOT modelled (all
//!   vector ops complete in one cycle).
//! * SP DMA: each row of `L` bytes takes `L/8 + DMA_ROW_OVERHEAD` RSP cycles
//!   and is transferred at the end of that period. This is an approximation
//!   (≈8 bytes/cycle RDRAM bandwidth plus a fixed per-row latency).

pub mod tables;
pub mod vu;

pub use vu::{VReg, Vu};

/// RSP clock rate (one [`Rsp::cycle`] call = one period of this clock).
pub const RSP_HZ: u64 = n64_common::RSP_HZ;

/// Fixed per-row DMA latency in RSP cycles (approximation).
pub const DMA_ROW_OVERHEAD: u32 = 4;

/// What the RSP needs from the rest of the system.
pub trait RspHost {
    /// Whole RDRAM (big-endian bytes) for SP DMA.
    fn rdram(&mut self) -> &mut [u8];
    /// RDP command registers as seen through COP0 registers 8..=15
    /// (`reg` is 0..=7: START, END, CURRENT, STATUS, CLOCK, BUFBUSY, PIPEBUSY, TMEM).
    fn dpc_read(&mut self, reg: usize) -> u32;
    fn dpc_write(&mut self, reg: usize, value: u32);
    /// Raise (true) or clear (false) the SP interrupt in MI.
    fn set_sp_interrupt(&mut self, asserted: bool);
}

/// SP_STATUS read bits.
pub mod status {
    pub const HALT: u32 = 1 << 0;
    pub const BROKE: u32 = 1 << 1;
    pub const DMA_BUSY: u32 = 1 << 2;
    pub const DMA_FULL: u32 = 1 << 3;
    pub const IO_FULL: u32 = 1 << 4;
    pub const SSTEP: u32 = 1 << 5;
    pub const INTR_BREAK: u32 = 1 << 6;
    /// Signal n is at bit `SIG0_SHIFT + n`.
    pub const SIG0_SHIFT: u32 = 7;
}

#[derive(Clone, Copy, Default, Debug)]
struct DmaRegs {
    /// Bit 12 = IMEM, bits 0..11 = byte address (8-aligned).
    mem_addr: u32,
    /// 24-bit, 8-aligned RDRAM address.
    dram_addr: u32,
    len: u32,
    count: u32,
    skip: u32,
    /// true = WR_LEN (SP mem → RDRAM).
    write: bool,
    /// (Pending registers only) MEM_ADDR / DRAM_ADDR were written since
    /// the current transfer started, so they must not be replaced by the
    /// current transfer's continuation address when it completes.
    mem_set: bool,
    dram_set: bool,
}

impl DmaRegs {
    #[inline]
    fn len_reg(&self) -> u32 {
        (self.skip << 20) | (self.count << 12) | self.len
    }
}

pub struct Rsp {
    /// DMEM at 0x0000..0x1000, IMEM at 0x1000..0x2000, big-endian bytes.
    mem: Box<[u8; 0x2000]>,
    /// Address of the next instruction to execute (SP_PC).
    pc: u32,
    /// Address of the instruction after that (branch target when a branch
    /// has just executed).
    next_pc: u32,
    gpr: [u32; 32],
    vu: Vu,

    halted: bool,
    broke: bool,
    sstep: bool,
    intr_break: bool,
    signals: u8,
    semaphore: bool,

    dma_cur: DmaRegs,
    dma_pend: DmaRegs,
    dma_busy: bool,
    dma_full: bool,
    dma_timer: u32,

    /// GPR written by the previous instruction with load latency (0 = none).
    load_reg: u8,
    /// GPR written with load latency by the instruction before that (0 = none).
    load_reg2: u8,
    /// Pending bubble cycles (taken-branch penalty).
    stall: u8,
    /// The previous instruction was a jump or taken branch.
    after_jump: bool,
    /// Total RSP cycles executed while running (statistics/debug).
    cycles: u64,
}

impl Default for Rsp {
    fn default() -> Self {
        Self::new()
    }
}

impl Rsp {
    pub fn new() -> Self {
        Self {
            mem: Box::new([0; 0x2000]),
            pc: 0,
            next_pc: 4,
            gpr: [0; 32],
            vu: Vu::new(),
            halted: true,
            broke: false,
            sstep: false,
            intr_break: false,
            signals: 0,
            semaphore: false,
            dma_cur: DmaRegs::default(),
            dma_pend: DmaRegs::default(),
            dma_busy: false,
            dma_full: false,
            dma_timer: 0,
            load_reg: 0,
            load_reg2: 0,
            stall: 0,
            after_jump: false,
            cycles: 0,
        }
    }

    /// Power-on state: halted, PC = 0.
    pub fn reset(&mut self) {
        let mem = std::mem::replace(&mut self.mem, Box::new([0; 0x2000]));
        *self = Self::new();
        // Keep the allocation; memory contents are cleared.
        self.mem = mem;
        self.mem.fill(0);
    }

    /// Advance by exactly one RSP clock cycle (62.5 MHz). No-op while halted,
    /// except for in-flight DMA progress.
    #[inline(always)]
    pub fn cycle<H: RspHost>(&mut self, host: &mut H) {
        if self.dma_busy {
            self.dma_step(host);
        }
        if self.halted {
            return;
        }
        self.cycles += 1;
        if self.stall > 0 {
            // Branch bubble.
            self.stall -= 1;
            self.load_reg2 = self.load_reg;
            self.load_reg = 0;
            return;
        }
        let instr = self.fetch(self.pc);
        let hazard = (self.load_reg != 0 && reads_gpr(instr, self.load_reg as u32))
            || (self.load_reg2 != 0 && reads_gpr(instr, self.load_reg2 as u32));
        // Age the load-latency history by one cycle.
        self.load_reg2 = self.load_reg;
        self.load_reg = 0;
        if hazard {
            // Load-use interlock: one bubble, re-check next cycle.
            return;
        }
        let delay_slot = self.after_jump;
        self.after_jump = false;
        let cur = self.pc;
        self.pc = self.next_pc;
        self.next_pc = (self.next_pc + 4) & 0xFFC;
        self.execute(instr, cur, host);
        if delay_slot {
            self.stall = 1;
        }
        if self.sstep {
            self.halted = true;
        }
    }

    /// True when `cycle` would do nothing (halted and no DMA in flight).
    #[inline]
    pub fn idle(&self) -> bool {
        self.halted && !self.dma_busy
    }

    /// CPU-side read of SP register `reg` (0..=7 at 0x0404_0000 + reg*4:
    /// MEM_ADDR, DRAM_ADDR, RD_LEN, WR_LEN, STATUS, DMA_FULL, DMA_BUSY, SEMAPHORE).
    pub fn read_reg<H: RspHost>(&mut self, reg: usize, _host: &mut H) -> u32 {
        match reg & 7 {
            0 => self.dma_cur.mem_addr,
            1 => self.dma_cur.dram_addr,
            2 | 3 => self.dma_cur.len_reg(),
            4 => self.status(),
            5 => self.dma_full as u32,
            6 => self.dma_busy as u32,
            _ => {
                let v = self.semaphore as u32;
                self.semaphore = true;
                v
            }
        }
    }

    /// CPU-side write of SP register `reg` (0..=7).
    pub fn write_reg<H: RspHost>(&mut self, reg: usize, value: u32, host: &mut H) {
        match reg & 7 {
            0 => {
                self.dma_pend.mem_addr = value & 0x1FF8;
                self.dma_pend.mem_set = true;
                if !self.dma_busy {
                    self.dma_cur.mem_addr = self.dma_pend.mem_addr;
                }
            }
            1 => {
                self.dma_pend.dram_addr = value & 0xFF_FFF8;
                self.dma_pend.dram_set = true;
                if !self.dma_busy {
                    self.dma_cur.dram_addr = self.dma_pend.dram_addr;
                }
            }
            2 | 3 => {
                self.dma_pend.len = value & 0xFFF;
                self.dma_pend.count = (value >> 12) & 0xFF;
                self.dma_pend.skip = (value >> 20) & 0xFFF;
                self.dma_pend.write = reg & 7 == 3;
                // A write while a request is already queued overwrites it.
                self.dma_full = true;
                self.dma_try_start();
            }
            4 => self.write_status(value, host),
            5 | 6 => {}
            _ => self.semaphore = false,
        }
    }

    /// SP_PC register (0x0408_0000), 12 bits.
    pub fn read_pc(&self) -> u32 {
        self.pc & 0xFFC
    }

    pub fn write_pc(&mut self, value: u32) {
        self.pc = value & 0xFFC;
        self.next_pc = (self.pc + 4) & 0xFFC;
        self.load_reg = 0;
        self.load_reg2 = 0;
        self.stall = 0;
        self.after_jump = false;
    }

    pub fn halted(&self) -> bool {
        self.halted
    }

    /// DMEM (0x0000..0x1000) followed by IMEM (0x1000..0x2000).
    pub fn mem(&self) -> &[u8; 0x2000] {
        &self.mem
    }

    pub fn mem_mut(&mut self) -> &mut [u8; 0x2000] {
        &mut self.mem
    }

    // ------------------------------------------------------- debug access

    pub fn gpr(&self, r: usize) -> u32 {
        self.gpr[r & 31]
    }
    pub fn set_gpr(&mut self, r: usize, v: u32) {
        if r & 31 != 0 {
            self.gpr[r & 31] = v;
        }
    }
    pub fn vu(&self) -> &Vu {
        &self.vu
    }
    pub fn vu_mut(&mut self) -> &mut Vu {
        &mut self.vu
    }
    pub fn dma_busy(&self) -> bool {
        self.dma_busy
    }
    pub fn dma_full(&self) -> bool {
        self.dma_full
    }
    /// RSP cycles spent running (not halted) since reset.
    pub fn cycles_run(&self) -> u64 {
        self.cycles
    }

    // ------------------------------------------------------- SP status

    fn status(&self) -> u32 {
        (self.halted as u32)
            | (self.broke as u32) << 1
            | (self.dma_busy as u32) << 2
            | (self.dma_full as u32) << 3
            | (self.sstep as u32) << 5
            | (self.intr_break as u32) << 6
            | (self.signals as u32) << status::SIG0_SHIFT
    }

    fn write_status<H: RspHost>(&mut self, v: u32, host: &mut H) {
        #[inline(always)]
        fn pair(v: u32, clr: u32) -> Option<bool> {
            let c = v >> clr & 1 != 0;
            let s = v >> (clr + 1) & 1 != 0;
            match (c, s) {
                (true, false) => Some(false),
                (false, true) => Some(true),
                _ => None,
            }
        }
        if let Some(h) = pair(v, 0) {
            self.halted = h;
        }
        if v & (1 << 2) != 0 {
            self.broke = false;
        }
        if let Some(i) = pair(v, 3) {
            host.set_sp_interrupt(i);
        }
        if let Some(s) = pair(v, 5) {
            self.sstep = s;
        }
        if let Some(b) = pair(v, 7) {
            self.intr_break = b;
        }
        for n in 0..8 {
            if let Some(s) = pair(v, 9 + 2 * n) {
                if s {
                    self.signals |= 1 << n;
                } else {
                    self.signals &= !(1 << n);
                }
            }
        }
    }

    // ------------------------------------------------------- DMA

    fn dma_try_start(&mut self) {
        if self.dma_busy || !self.dma_full {
            return;
        }
        self.dma_cur = self.dma_pend;
        self.dma_busy = true;
        self.dma_pend.mem_set = false;
        self.dma_pend.dram_set = false;
        self.dma_full = false;
        self.dma_timer = Self::dma_row_cycles(self.dma_cur.len);
    }

    #[inline]
    fn dma_row_cycles(len: u32) -> u32 {
        ((len | 7) + 1) / 8 + DMA_ROW_OVERHEAD
    }

    fn dma_step<H: RspHost>(&mut self, host: &mut H) {
        self.dma_timer = self.dma_timer.saturating_sub(1);
        if self.dma_timer != 0 {
            return;
        }
        self.dma_row(host);
        if self.dma_cur.count == 0 {
            self.dma_cur.len = 0xFF8;
            self.dma_busy = false;
            // Addresses keep counting: a later request without new address
            // writes continues where this one stopped. Addresses written
            // while this transfer was running belong to the next request
            // and are kept.
            if !self.dma_pend.mem_set {
                self.dma_pend.mem_addr = self.dma_cur.mem_addr;
            }
            if !self.dma_pend.dram_set {
                self.dma_pend.dram_addr = self.dma_cur.dram_addr;
            }
            self.dma_try_start();
        } else {
            self.dma_cur.count -= 1;
            self.dma_timer = Self::dma_row_cycles(self.dma_cur.len);
        }
    }

    /// Transfer one row of the current DMA.
    fn dma_row<H: RspHost>(&mut self, host: &mut H) {
        let d = &mut self.dma_cur;
        let bytes = (d.len | 7) + 1;
        let bank = (d.mem_addr & 0x1000) as usize;
        let mut ma = d.mem_addr & 0xFF8;
        let mut da = d.dram_addr & 0xFF_FFF8;
        let rdram = host.rdram();
        let rlen = rdram.len();
        let mem = &mut self.mem;
        for _ in 0..bytes / 8 {
            let m = bank + ma as usize;
            let r = da as usize;
            if d.write {
                if r + 8 <= rlen {
                    rdram[r..r + 8].copy_from_slice(&mem[m..m + 8]);
                }
            } else if r + 8 <= rlen {
                mem[m..m + 8].copy_from_slice(&rdram[r..r + 8]);
            } else {
                mem[m..m + 8].fill(0);
            }
            ma = (ma + 8) & 0xFFF;
            da = (da + 8) & 0xFF_FFFF;
        }
        d.mem_addr = (bank as u32) | ma;
        d.dram_addr = (da + d.skip) & 0xFF_FFF8;
    }

    // ------------------------------------------------------- scalar core

    #[inline(always)]
    fn fetch(&self, pc: u32) -> u32 {
        let a = 0x1000 + (pc & 0xFFC) as usize;
        u32::from_be_bytes([self.mem[a], self.mem[a + 1], self.mem[a + 2], self.mem[a + 3]])
    }

    #[inline(always)]
    fn rd8(&self, a: u32) -> u32 {
        self.mem[(a & 0xFFF) as usize] as u32
    }
    #[inline(always)]
    fn rd16(&self, a: u32) -> u32 {
        (self.rd8(a) << 8) | self.rd8(a.wrapping_add(1))
    }
    #[inline(always)]
    fn rd32(&self, a: u32) -> u32 {
        let a = a & 0xFFF;
        if a <= 0xFFC {
            let i = a as usize;
            u32::from_be_bytes([self.mem[i], self.mem[i + 1], self.mem[i + 2], self.mem[i + 3]])
        } else {
            (self.rd16(a) << 16) | self.rd16(a + 2)
        }
    }
    #[inline(always)]
    fn wr8(&mut self, a: u32, v: u32) {
        self.mem[(a & 0xFFF) as usize] = v as u8;
    }
    #[inline(always)]
    fn wr16(&mut self, a: u32, v: u32) {
        self.wr8(a, v >> 8);
        self.wr8(a.wrapping_add(1), v);
    }
    #[inline(always)]
    fn wr32(&mut self, a: u32, v: u32) {
        let a = a & 0xFFF;
        if a <= 0xFFC {
            let i = a as usize;
            self.mem[i..i + 4].copy_from_slice(&v.to_be_bytes());
        } else {
            self.wr16(a, v >> 16);
            self.wr16(a + 2, v);
        }
    }

    #[inline(always)]
    fn branch_if(&mut self, cond: bool, cur: u32, instr: u32) {
        if cond {
            self.after_jump = true;
            self.next_pc = (cur + 4).wrapping_add(((instr as i16 as i32) << 2) as u32) & 0xFFC;
        }
    }

    fn cop0_read<H: RspHost>(&mut self, r: usize, host: &mut H) -> u32 {
        if r < 8 {
            self.read_reg(r, host)
        } else {
            host.dpc_read(r - 8)
        }
    }

    fn cop0_write<H: RspHost>(&mut self, r: usize, v: u32, host: &mut H) {
        if r < 8 {
            self.write_reg(r, v, host);
        } else {
            host.dpc_write(r - 8, v);
        }
    }

    #[inline(always)]
    fn execute<H: RspHost>(&mut self, instr: u32, cur: u32, host: &mut H) {
        let rs = ((instr >> 21) & 31) as usize;
        let rt = ((instr >> 16) & 31) as usize;
        let rd = ((instr >> 11) & 31) as usize;
        let sa = (instr >> 6) & 31;
        let imm = instr as i16 as i32 as u32;
        let s = self.gpr[rs];
        let t = self.gpr[rt];
        let link = (cur + 8) & 0xFFC;

        match instr >> 26 {
            0x00 => {
                let v = match instr & 63 {
                    0x00 => t << sa,
                    0x02 => t >> sa,
                    0x03 => ((t as i32) >> sa) as u32,
                    0x04 => t << (s & 31),
                    0x06 => t >> (s & 31),
                    0x07 => ((t as i32) >> (s & 31)) as u32,
                    0x08 => {
                        self.after_jump = true;
                        self.next_pc = s & 0xFFC;
                        return;
                    }
                    0x09 => {
                        self.after_jump = true;
                        self.next_pc = s & 0xFFC;
                        link
                    }
                    0x0D => {
                        // BREAK
                        self.halted = true;
                        self.broke = true;
                        if self.intr_break {
                            host.set_sp_interrupt(true);
                        }
                        return;
                    }
                    0x20 | 0x21 => s.wrapping_add(t),
                    0x22 | 0x23 => s.wrapping_sub(t),
                    0x24 => s & t,
                    0x25 => s | t,
                    0x26 => s ^ t,
                    0x27 => !(s | t),
                    0x2A => ((s as i32) < (t as i32)) as u32,
                    0x2B => (s < t) as u32,
                    _ => return,
                };
                self.gpr[rd] = v;
            }
            0x01 => {
                let cond = match rt & 0x11 {
                    0x00 => (s as i32) < 0,
                    0x01 => (s as i32) >= 0,
                    0x10 => {
                        self.gpr[31] = link;
                        (s as i32) < 0
                    }
                    _ => {
                        self.gpr[31] = link;
                        (s as i32) >= 0
                    }
                };
                self.branch_if(cond, cur, instr);
            }
            0x02 => {
                self.after_jump = true;
                self.next_pc = (instr << 2) & 0xFFC;
            }
            0x03 => {
                self.gpr[31] = link;
                self.after_jump = true;
                self.next_pc = (instr << 2) & 0xFFC;
            }
            0x04 => self.branch_if(s == t, cur, instr),
            0x05 => self.branch_if(s != t, cur, instr),
            0x06 => self.branch_if((s as i32) <= 0, cur, instr),
            0x07 => self.branch_if((s as i32) > 0, cur, instr),
            0x08 | 0x09 => self.gpr[rt] = s.wrapping_add(imm),
            0x0A => self.gpr[rt] = ((s as i32) < (imm as i32)) as u32,
            0x0B => self.gpr[rt] = (s < imm) as u32,
            0x0C => self.gpr[rt] = s & (instr & 0xFFFF),
            0x0D => self.gpr[rt] = s | (instr & 0xFFFF),
            0x0E => self.gpr[rt] = s ^ (instr & 0xFFFF),
            0x0F => self.gpr[rt] = instr << 16,
            0x10 => match rs {
                0x00 => {
                    self.gpr[rt] = self.cop0_read(rd & 15, host);
                    self.load_reg = rt as u8;
                }
                0x04 => self.cop0_write(rd & 15, t, host),
                _ => {}
            },
            0x12 => {
                if instr & (1 << 25) != 0 {
                    self.vu.execute(instr);
                } else {
                    let e = ((instr >> 7) & 15) as usize;
                    match rs {
                        0x00 => {
                            self.gpr[rt] = self.vu.mfc2(rd, e);
                            self.load_reg = rt as u8;
                        }
                        0x02 => {
                            self.gpr[rt] = self.vu.cfc2(rd);
                            self.load_reg = rt as u8;
                        }
                        0x04 => self.vu.mtc2(rd, e, t),
                        0x06 => self.vu.ctc2(rd, t),
                        _ => {}
                    }
                }
            }
            0x20 => {
                self.gpr[rt] = self.rd8(s.wrapping_add(imm)) as i8 as i32 as u32;
                self.load_reg = rt as u8;
            }
            0x21 => {
                self.gpr[rt] = self.rd16(s.wrapping_add(imm)) as i16 as i32 as u32;
                self.load_reg = rt as u8;
            }
            0x23 | 0x27 => {
                self.gpr[rt] = self.rd32(s.wrapping_add(imm));
                self.load_reg = rt as u8;
            }
            0x24 => {
                self.gpr[rt] = self.rd8(s.wrapping_add(imm));
                self.load_reg = rt as u8;
            }
            0x25 => {
                self.gpr[rt] = self.rd16(s.wrapping_add(imm));
                self.load_reg = rt as u8;
            }
            0x28 => self.wr8(s.wrapping_add(imm), t),
            0x29 => self.wr16(s.wrapping_add(imm), t),
            0x2B => self.wr32(s.wrapping_add(imm), t),
            0x32 => self.vu.load(instr, s, &self.mem[..0x1000]),
            0x3A => self.vu.store(instr, s, &mut self.mem[..0x1000]),
            _ => {}
        }
        self.gpr[0] = 0;
    }
}

/// Does `instr` read GPR `r` (r != 0) as a source operand?
#[inline]
fn reads_gpr(instr: u32, r: u32) -> bool {
    let rs = (instr >> 21) & 31;
    let rt = (instr >> 16) & 31;
    let (use_rs, use_rt) = match instr >> 26 {
        0x00 => match instr & 63 {
            0x00 | 0x02 | 0x03 => (false, true),
            0x04 | 0x06 | 0x07 => (true, true),
            0x08 | 0x09 => (true, false),
            0x20..=0x2B => (true, true),
            _ => (false, false),
        },
        0x01 => (true, false),
        0x04 | 0x05 => (true, true),
        0x06 | 0x07 => (true, false),
        0x08..=0x0E => (true, false),
        0x10 => (false, rs == 4),
        0x12 => (false, instr & (1 << 25) == 0 && (rs == 4 || rs == 6)),
        0x20..=0x27 => (true, false),
        0x28 | 0x29 | 0x2B => (true, true),
        0x32 | 0x3A => (true, false),
        _ => (false, false),
    };
    (use_rs && rs == r) || (use_rt && rt == r)
}

#[cfg(test)]
mod tests;
