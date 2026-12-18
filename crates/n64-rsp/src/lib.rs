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

//!
//! # Implementation
//! IMEM is kept predecoded ([`Dec`]: handler pointer, mask of GPRs read for
//! the load-use interlock, raw word). Every IMEM write (SP DMA,
//! [`Rsp::write_mem32`], or anything after [`Rsp::mem_mut`]) resets the
//! affected entries to a placeholder that is decoded when next fetched.
//! [`Rsp::run`] executes a batch of cycles with exactly the same per-cycle
//! semantics as repeated [`Rsp::cycle`] calls. The vector unit's multiply
//! family runs on 8 x 16-bit SIMD lanes (`simd.rs`).

mod perf;
mod seq;
mod simd;
pub mod tables;
pub mod vu;
#[cfg(test)]
mod vu_ref;

pub use vu::{VReg, Vu};

/// RSP clock rate (one [`Rsp::cycle`] call = one period of this clock).
pub const RSP_HZ: u64 = n64_common::RSP_HZ;

/// Fixed per-row DMA latency in RSP cycles (approximation).
pub const DMA_ROW_OVERHEAD: u32 = 4;

/// What the RSP needs from the rest of the system.
pub trait RspHost {
    /// RDRAM size in bytes.
    fn rdram_len(&self) -> usize;
    /// RDRAM bytes [addr, addr + len) (big-endian) read by an SP DMA.
    /// The range is within `rdram_len()`.
    fn rdram_read(&mut self, addr: usize, len: usize) -> &[u8];
    /// RDRAM bytes [addr, addr + len) written by an SP DMA.
    fn rdram_write(&mut self, addr: usize, len: usize) -> &mut [u8];
    /// RDP command registers as seen through COP0 registers 8..=15
    /// (`reg` is 0..=7: START, END, CURRENT, STATUS, CLOCK, BUFBUSY, PIPEBUSY, TMEM).
    fn dpc_read(&mut self, reg: usize) -> u32;
    fn dpc_write(&mut self, reg: usize, value: u32);
    /// Raise (true) or clear (false) the SP interrupt in MI.
    fn set_sp_interrupt(&mut self, asserted: bool);
    /// Called by [`Rsp::run`] at the start of every cycle in which the RSP
    /// is not halted (lets a host keep per-cycle time for `dpc_*`).
    #[inline(always)]
    fn tick(&mut self) {}
    /// `n` calls of [`RspHost::tick`] (used by [`Rsp::run_perf`]).
    #[inline(always)]
    fn tick_n(&mut self, n: u32) {
        for _ in 0..n {
            self.tick();
        }
    }
    /// Polled by [`Rsp::run`] after every cycle in which the RSP was not
    /// halted; returning true ends the batch after that cycle.
    #[inline(always)]
    fn stop(&self) -> bool {
        false
    }
}

/// Instruction handler: (rsp, instruction word, its address, host).
type Handler = fn(&mut Rsp, u32, u32, &mut dyn RspHost);

/// One predecoded IMEM word.
#[derive(Clone, Copy)]
struct Dec {
    handler: Handler,
    /// Bit r set: the instruction reads GPR r (r != 0) as a source operand.
    reads: u32,
    instr: u32,
}

impl Default for Dec {
    fn default() -> Self {
        decode(0)
    }
}

/// Placeholder for an IMEM word that changed since it was last decoded. Its
/// `reads` (every GPR) is never produced by `decode`, so the run loop can
/// recognise it before the load-use check; otherwise `h_lazy` decodes the
/// word and executes it.
const LAZY: Dec = Dec { handler: h_lazy, reads: !1, instr: 0 };

fn h_lazy(r: &mut Rsp, _: u32, cur: u32, host: &mut dyn RspHost) {
    let d = r.decode_word(((cur >> 2) & 0x3FF) as usize);
    (d.handler)(r, d.instr, cur, host);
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

    /// Bit of the GPR written by the previous instruction with load latency
    /// (0 = none; never bit 0).
    load_mask: u32,
    /// Same for the instruction before that.
    load_mask2: u32,
    /// Pending bubble cycles (taken-branch penalty).
    stall: u8,
    /// The previous instruction was a jump or taken branch.
    after_jump: bool,
    /// Total RSP cycles executed while running (statistics/debug).
    cycles: u64,
    /// Predecoded IMEM, one entry per word.
    dec: Box<[Dec; 1024]>,
    /// IMEM may have changed through `mem_mut`: rebuild `dec` before running.
    dec_dirty: bool,
    /// [`Rsp::run_perf`] state: predecoded operations and timing masks per
    /// IMEM word, basic block per start word, and cycles run ahead of the
    /// batches (see `perf.rs`).
    pops: Box<[perf::POp; 1024]>,
    ptim: Box<[perf::Tim; 1024]>,
    pblk: Box<[perf::Blk; 1024]>,
    debt: u32,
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
            load_mask: 0,
            load_mask2: 0,
            stall: 0,
            after_jump: false,
            cycles: 0,
            dec: Box::new([Dec::default(); 1024]),
            dec_dirty: false,
            pops: Box::new([perf::POp::default(); 1024]),
            ptim: Box::new([perf::Tim::default(); 1024]),
            pblk: Box::new([perf::Blk::default(); 1024]),
            debt: 0,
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
    #[inline]
    pub fn cycle<H: RspHost>(&mut self, host: &mut H) {
        self.run(host, 1);
    }

    /// Advance by `n` RSP clock cycles; exactly equivalent to `n` calls of
    /// [`Rsp::cycle`], except that the batch ends early after a running
    /// cycle for which `host.stop()` returns true.
    #[inline]
    pub fn run<H: RspHost>(&mut self, host: &mut H, n: u32) {
        if self.dec_dirty {
            self.redecode_all();
        }
        let mut left = n;
        while left > 0 {
            if self.halted {
                // Nothing but DMA can happen until the CPU restarts the RSP.
                self.cycles += (n - left) as u64;
                self.run_halted(host, left);
                return;
            }
            left -= 1;
            host.tick();
            if self.dma_busy {
                if self.dma_timer > 1 {
                    self.dma_timer -= 1;
                } else {
                    self.dma_step(host);
                }
            }
            if self.stall > 0 {
                // Branch bubble.
                self.stall -= 1;
                self.load_mask2 = self.load_mask;
                self.load_mask = 0;
            } else {
                let word = ((self.pc >> 2) & 0x3FF) as usize;
                let mut d = self.dec[word];
                let lm = self.load_mask | self.load_mask2;
                if d.reads & lm != 0 && d.reads == LAZY.reads {
                    // Not decoded yet (LAZY claims to read every GPR).
                    d = self.decode_word(word);
                }
                let hazard = d.reads & lm != 0;
                // Age the load-latency history by one cycle.
                self.load_mask2 = self.load_mask;
                self.load_mask = 0;
                // Load-use interlock: one bubble, re-check next cycle.
                if !hazard {
                    let delay_slot = self.after_jump;
                    self.after_jump = false;
                    let cur = self.pc;
                    self.pc = self.next_pc;
                    self.next_pc = (self.next_pc + 4) & 0xFFC;
                    (d.handler)(self, d.instr, cur, host);
                    if delay_slot {
                        self.stall = 1;
                    }
                    if self.sstep {
                        self.halted = true;
                    }
                }
            }
            if host.stop() {
                self.cycles += (n - left) as u64;
                return;
            }
        }
        self.cycles += n as u64;
    }

    /// `m` cycles while halted: only DMA progresses.
    #[inline(never)]
    fn run_halted<H: RspHost>(&mut self, host: &mut H, mut m: u32) {
        if host.stop() {
            // (Not reached by n64-core.) Keep the one-cycle granularity.
            host.tick();
            if self.dma_busy {
                self.dma_step(host);
            }
            return;
        }
        while m > 0 && self.dma_busy {
            if self.dma_timer > m {
                self.dma_timer -= m;
                return;
            }
            m -= self.dma_timer;
            self.dma_timer = 1;
            self.dma_step(host);
        }
    }

    /// True when `cycle` would do nothing (halted and no DMA in flight).
    #[inline]
    pub fn idle(&self) -> bool {
        self.halted && !self.dma_busy
    }

    /// CPU-side read of SP register `reg` (0..=7 at 0x0404_0000 + reg*4:
    /// MEM_ADDR, DRAM_ADDR, RD_LEN, WR_LEN, STATUS, DMA_FULL, DMA_BUSY, SEMAPHORE).
    pub fn read_reg<H: RspHost + ?Sized>(&mut self, reg: usize, _host: &mut H) -> u32 {
        match reg & 7 {
            // While a row is being transferred the addresses count along
            // with it (krom's RSP DCT/YUV demo polls MEM_ADDR to wait for
            // the first half of a 4 KiB transfer).
            0 => {
                let a = self.dma_cur.mem_addr;
                (a & 0x1000) | (a.wrapping_add(self.dma_row_progress()) & 0xFFF)
            }
            1 => self.dma_cur.dram_addr.wrapping_add(self.dma_row_progress()) & 0xFF_FFFF,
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
    pub fn write_reg<H: RspHost + ?Sized>(&mut self, reg: usize, value: u32, host: &mut H) {
        match reg & 7 {
            0 => {
                // Written addresses only become readable when a transfer
                // starts with them (krom's DMAAlignment-SP tests).
                self.dma_pend.mem_addr = value & 0x1FF8;
            }
            1 => {
                self.dma_pend.dram_addr = value & 0xFF_FFF8;
            }
            2 | 3 => {
                self.dma_pend.len = value & 0xFFF;
                self.dma_pend.count = (value >> 12) & 0xFF;
                self.dma_pend.skip = (value >> 20) & 0xFFF;
                self.dma_pend.write = reg & 7 == 3;
                // A write while a request is already queued overwrites it.
                self.dma_full = true;
                self.dma_try_start(host);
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
        self.load_mask = 0;
        self.load_mask2 = 0;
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

    /// Mutable DMEM+IMEM. The IMEM decode table is rebuilt before the next
    /// cycle runs; prefer [`Rsp::write_mem32`] for single words.
    pub fn mem_mut(&mut self) -> &mut [u8; 0x2000] {
        self.dec_dirty = true;
        &mut self.mem
    }

    /// Write one big-endian word at byte offset `off` (0..0x2000, word
    /// aligned) of DMEM/IMEM.
    #[inline]
    pub fn write_mem32(&mut self, off: usize, v: u32) {
        let o = off & 0x1FFC;
        self.mem[o..o + 4].copy_from_slice(&v.to_be_bytes());
        if o >= 0x1000 {
            self.redecode(o >> 2 & 0x3FF);
        }
    }

    /// Mark IMEM word `word` as changed: it is decoded again when next
    /// fetched.
    #[inline]
    fn redecode(&mut self, word: usize) {
        self.dec[word & 0x3FF] = LAZY;
        self.perf_invalidate(word & 0x3FF, 1);
    }

    /// Decode IMEM word `word` now.
    #[inline(never)]
    fn decode_word(&mut self, word: usize) -> Dec {
        let a = 0x1000 + (word & 0x3FF) * 4;
        let w = u32::from_be_bytes([self.mem[a], self.mem[a + 1], self.mem[a + 2], self.mem[a + 3]]);
        let d = decode(w);
        self.dec[word & 0x3FF] = d;
        d
    }

    #[cold]
    fn redecode_all(&mut self) {
        self.dec.fill(LAZY);
        self.perf_invalidate(0, 0x400);
        self.dec_dirty = false;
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

    fn write_status<H: RspHost + ?Sized>(&mut self, v: u32, host: &mut H) {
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

    fn dma_try_start<H: RspHost + ?Sized>(&mut self, host: &mut H) {
        if self.dma_busy || !self.dma_full {
            return;
        }
        self.dma_cur = self.dma_pend;
        self.dma_busy = true;
        self.dma_full = false;
        self.dma_timer = Self::dma_row_cycles(self.dma_cur.len);
        self.dma_copy(host);
    }

    /// Bytes of the current row that have been transferred so far. The row
    /// itself is copied in one piece when its time is up; this only serves
    /// the address registers.
    fn dma_row_progress(&self) -> u32 {
        if !self.dma_busy {
            return 0;
        }
        let bytes = (self.dma_cur.len | 7) + 1;
        let elapsed = Self::dma_row_cycles(self.dma_cur.len).saturating_sub(self.dma_timer);
        (elapsed.saturating_sub(DMA_ROW_OVERHEAD) * 8).min(bytes - 8)
    }

    /// The current row's time is up: advance the addresses past it.
    fn dma_row_end(&mut self) {
        let d = &mut self.dma_cur;
        let bytes = (d.len | 7) + 1;
        d.mem_addr = (d.mem_addr & 0x1000) | ((d.mem_addr & 0xFF8) + bytes) & 0xFFF;
        // The skip lies between rows; nothing is added after the last one.
        let skip = if d.count != 0 { d.skip } else { 0 };
        d.dram_addr = ((d.dram_addr & 0xFF_FFF8) + bytes + skip) & 0xFF_FFF8;
    }

    #[inline]
    fn dma_row_cycles(len: u32) -> u32 {
        ((len | 7) + 1) / 8 + DMA_ROW_OVERHEAD
    }

    #[inline(never)]
    fn dma_step<H: RspHost + ?Sized>(&mut self, host: &mut H) {
        self.dma_timer = self.dma_timer.saturating_sub(1);
        if self.dma_timer != 0 {
            return;
        }
        self.dma_row_end();
        if self.dma_cur.count == 0 {
            self.dma_cur.len = 0xFF8;
            self.dma_busy = false;
            // The readable addresses keep their end values, but a later
            // request without new address writes starts again from the
            // addresses that were last written.
            self.dma_try_start(host);
        } else {
            self.dma_cur.count -= 1;
            self.dma_timer = Self::dma_row_cycles(self.dma_cur.len);
            self.dma_copy(host);
        }
    }

    /// Copy the data of the row that starts now. On hardware the bytes
    /// arrive one after another while the row's time passes; here they are
    /// all there at its start, so a program that uses the first part of a
    /// transfer while the rest is still coming (krom's RSP DCT/YUV demo)
    /// finds it. The addresses advance in `dma_row_end`.
    fn dma_copy<H: RspHost + ?Sized>(&mut self, host: &mut H) {
        let d = &mut self.dma_cur;
        let bytes = (d.len | 7) + 1;
        let bank = (d.mem_addr & 0x1000) as usize;
        let mut ma = d.mem_addr & 0xFF8;
        let mut da = d.dram_addr & 0xFF_FFF8;
        let rlen = host.rdram_len();
        let mem = &mut self.mem;
        let n = bytes as usize;
        if da as usize + n <= rlen {
            // Common case: one contiguous RDRAM range.
            let r0 = da as usize;
            if d.write {
                let dst = host.rdram_write(r0, n);
                for k in 0..n / 8 {
                    let m = bank + ((ma as usize + 8 * k) & 0xFFF);
                    dst[8 * k..8 * k + 8].copy_from_slice(&mem[m..m + 8]);
                }
            } else {
                let src = host.rdram_read(r0, n);
                for k in 0..n / 8 {
                    let m = bank + ((ma as usize + 8 * k) & 0xFFF);
                    mem[m..m + 8].copy_from_slice(&src[8 * k..8 * k + 8]);
                }
            }
        } else {
            for _ in 0..bytes / 8 {
                let m = bank + ma as usize;
                let r = da as usize;
                if d.write {
                    if r + 8 <= rlen {
                        host.rdram_write(r, 8).copy_from_slice(&mem[m..m + 8]);
                    }
                } else if r + 8 <= rlen {
                    mem[m..m + 8].copy_from_slice(host.rdram_read(r, 8));
                } else {
                    mem[m..m + 8].fill(0);
                }
                ma = (ma + 8) & 0xFFF;
                da = (da + 8) & 0xFF_FFFF;
            }
        }
        let ma0 = d.mem_addr & 0xFF8;
        let to_imem = bank != 0 && !d.write;
        if to_imem {
            let w0 = (ma0 >> 2) as usize;
            let n = (bytes / 4) as usize;
            for k in 0..n {
                self.dec[(w0 + k) & 0x3FF] = LAZY;
            }
            self.perf_invalidate(w0, n);
        }
    }

    // ------------------------------------------------------- scalar core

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

    fn cop0_read<H: RspHost + ?Sized>(&mut self, r: usize, host: &mut H) -> u32 {
        if r < 8 {
            self.read_reg(r, host)
        } else {
            host.dpc_read(r - 8)
        }
    }

    fn cop0_write<H: RspHost + ?Sized>(&mut self, r: usize, v: u32, host: &mut H) {
        if r < 8 {
            self.write_reg(r, v, host);
        } else {
            host.dpc_write(r - 8, v);
        }
    }
}

// ------------------------------------------------------------ decoding

/// Build the predecoded entry for one instruction word. Instructions whose
/// only effect is writing GPR 0 decode to `h_nop` (they still take part in
/// the load-use interlock through `reads`).
fn decode(instr: u32) -> Dec {
    let reads = reads_mask(instr);
    let rs = (instr >> 21) & 31;
    let rt = (instr >> 16) & 31;
    let rd = (instr >> 11) & 31;
    // Writes `reg` and has no other effect.
    let w = |reg: u32, h: Handler| if reg == 0 { h_nop as Handler } else { h };
    let handler: Handler = match instr >> 26 {
        0x00 => match instr & 63 {
            0x00 => w(rd, h_sll),
            0x02 => w(rd, h_srl),
            0x03 => w(rd, h_sra),
            0x04 => w(rd, h_sllv),
            0x06 => w(rd, h_srlv),
            0x07 => w(rd, h_srav),
            0x08 => h_jr,
            0x09 => h_jalr,
            0x0D => h_break,
            0x20 | 0x21 => w(rd, h_addu),
            0x22 | 0x23 => w(rd, h_subu),
            0x24 => w(rd, h_and),
            0x25 => w(rd, h_or),
            0x26 => w(rd, h_xor),
            0x27 => w(rd, h_nor),
            0x2A => w(rd, h_slt),
            0x2B => w(rd, h_sltu),
            _ => h_nop,
        },
        0x01 => match rt & 0x11 {
            0x00 => h_bltz,
            0x01 => h_bgez,
            0x10 => h_bltzal,
            _ => h_bgezal,
        },
        0x02 => h_j,
        0x03 => h_jal,
        0x04 => h_beq,
        0x05 => h_bne,
        0x06 => h_blez,
        0x07 => h_bgtz,
        0x08 | 0x09 => w(rt, h_addiu),
        0x0A => w(rt, h_slti),
        0x0B => w(rt, h_sltiu),
        0x0C => w(rt, h_andi),
        0x0D => w(rt, h_ori),
        0x0E => w(rt, h_xori),
        0x0F => w(rt, h_lui),
        0x10 => match rs {
            0x00 => h_mfc0,
            0x04 => h_mtc0,
            _ => h_nop,
        },
        0x12 => {
            if instr & (1 << 25) != 0 {
                VU_HANDLERS[vu::shuffle_class(instr >> 21) as usize][(instr & 63) as usize]
            } else {
                match rs {
                    0x00 => w(rt, h_mfc2),
                    0x02 => w(rt, h_cfc2),
                    0x04 => h_mtc2,
                    0x06 => h_ctc2,
                    _ => h_nop,
                }
            }
        }
        0x20 => w(rt, h_lb),
        0x21 => w(rt, h_lh),
        0x23 | 0x27 => w(rt, h_lw),
        0x24 => w(rt, h_lbu),
        0x25 => w(rt, h_lhu),
        0x28 => h_sb,
        0x29 => h_sh,
        0x2B => h_sw,
        0x32 => LWC2_HANDLERS[((instr >> 11) & 31) as usize],
        0x3A => SWC2_HANDLERS[((instr >> 11) & 31) as usize],
        _ => h_nop,
    };
    Dec { handler, reads, instr }
}

// ------------------------------------------------------------ handlers
//
// Each handler implements one instruction exactly as the original
// monolithic `execute` did (source registers are read before any write).

#[inline(always)]
fn f_rs(i: u32) -> usize {
    ((i >> 21) & 31) as usize
}
#[inline(always)]
fn f_rt(i: u32) -> usize {
    ((i >> 16) & 31) as usize
}
#[inline(always)]
fn f_rd(i: u32) -> usize {
    ((i >> 11) & 31) as usize
}
#[inline(always)]
fn f_sa(i: u32) -> u32 {
    (i >> 6) & 31
}
#[inline(always)]
fn f_imm(i: u32) -> u32 {
    i as i16 as i32 as u32
}
#[inline(always)]
fn link(cur: u32) -> u32 {
    (cur + 8) & 0xFFC
}

fn h_nop(_: &mut Rsp, _: u32, _: u32, _: &mut dyn RspHost) {}

/// `gpr[rd] = f(rs value, rt value, instr)`.
macro_rules! alu_rd {
    ($name:ident, |$s:ident, $t:ident, $i:ident| $e:expr) => {
        fn $name(r: &mut Rsp, $i: u32, _: u32, _: &mut dyn RspHost) {
            let $s = r.gpr[f_rs($i)];
            let $t = r.gpr[f_rt($i)];
            r.gpr[f_rd($i)] = $e;
        }
    };
}
/// `gpr[rt] = f(rs value, instr)`.
macro_rules! alu_rt {
    ($name:ident, |$s:ident, $i:ident| $e:expr) => {
        fn $name(r: &mut Rsp, $i: u32, _: u32, _: &mut dyn RspHost) {
            let $s = r.gpr[f_rs($i)];
            r.gpr[f_rt($i)] = $e;
        }
    };
}

alu_rd!(h_sll, |_s, t, i| t << f_sa(i));
alu_rd!(h_srl, |_s, t, i| t >> f_sa(i));
alu_rd!(h_sra, |_s, t, i| ((t as i32) >> f_sa(i)) as u32);
alu_rd!(h_sllv, |s, t, _i| t << (s & 31));
alu_rd!(h_srlv, |s, t, _i| t >> (s & 31));
alu_rd!(h_srav, |s, t, _i| ((t as i32) >> (s & 31)) as u32);
alu_rd!(h_addu, |s, t, _i| s.wrapping_add(t));
alu_rd!(h_subu, |s, t, _i| s.wrapping_sub(t));
alu_rd!(h_and, |s, t, _i| s & t);
alu_rd!(h_or, |s, t, _i| s | t);
alu_rd!(h_xor, |s, t, _i| s ^ t);
alu_rd!(h_nor, |s, t, _i| !(s | t));
alu_rd!(h_slt, |s, t, _i| ((s as i32) < (t as i32)) as u32);
alu_rd!(h_sltu, |s, t, _i| (s < t) as u32);

alu_rt!(h_addiu, |s, i| s.wrapping_add(f_imm(i)));
alu_rt!(h_slti, |s, i| ((s as i32) < (f_imm(i) as i32)) as u32);
alu_rt!(h_sltiu, |s, i| (s < f_imm(i)) as u32);
alu_rt!(h_andi, |s, i| s & (i & 0xFFFF));
alu_rt!(h_ori, |s, i| s | (i & 0xFFFF));
alu_rt!(h_xori, |s, i| s ^ (i & 0xFFFF));
alu_rt!(h_lui, |_s, i| i << 16);

fn h_jr(r: &mut Rsp, i: u32, _: u32, _: &mut dyn RspHost) {
    r.after_jump = true;
    r.next_pc = r.gpr[f_rs(i)] & 0xFFC;
}
fn h_jalr(r: &mut Rsp, i: u32, cur: u32, _: &mut dyn RspHost) {
    let s = r.gpr[f_rs(i)];
    r.after_jump = true;
    r.next_pc = s & 0xFFC;
    r.gpr[f_rd(i)] = link(cur);
    r.gpr[0] = 0;
}
fn h_break(r: &mut Rsp, _: u32, _: u32, host: &mut dyn RspHost) {
    r.halted = true;
    r.broke = true;
    if r.intr_break {
        host.set_sp_interrupt(true);
    }
}
fn h_j(r: &mut Rsp, i: u32, _: u32, _: &mut dyn RspHost) {
    r.after_jump = true;
    r.next_pc = (i << 2) & 0xFFC;
}
fn h_jal(r: &mut Rsp, i: u32, cur: u32, _: &mut dyn RspHost) {
    r.gpr[31] = link(cur);
    r.after_jump = true;
    r.next_pc = (i << 2) & 0xFFC;
}

/// Conditional branch on (rs value, rt value); `$link` also writes RA.
macro_rules! branch {
    ($name:ident, $link:expr, |$s:ident, $t:ident| $c:expr) => {
        fn $name(r: &mut Rsp, i: u32, cur: u32, _: &mut dyn RspHost) {
            let $s = r.gpr[f_rs(i)];
            let $t = r.gpr[f_rt(i)];
            if $link {
                r.gpr[31] = link(cur);
            }
            r.branch_if($c, cur, i);
        }
    };
}
branch!(h_bltz, false, |s, _t| (s as i32) < 0);
branch!(h_bgez, false, |s, _t| (s as i32) >= 0);
branch!(h_bltzal, true, |s, _t| (s as i32) < 0);
branch!(h_bgezal, true, |s, _t| (s as i32) >= 0);
branch!(h_beq, false, |s, t| s == t);
branch!(h_bne, false, |s, t| s != t);
branch!(h_blez, false, |s, _t| (s as i32) <= 0);
branch!(h_bgtz, false, |s, _t| (s as i32) > 0);

fn h_mfc0(r: &mut Rsp, i: u32, _: u32, host: &mut dyn RspHost) {
    let rt = f_rt(i);
    r.gpr[rt] = r.cop0_read(f_rd(i) & 15, host);
    r.load_mask = (1u32 << rt) & !1;
    r.gpr[0] = 0;
}
fn h_mtc0(r: &mut Rsp, i: u32, _: u32, host: &mut dyn RspHost) {
    let t = r.gpr[f_rt(i)];
    r.cop0_write(f_rd(i) & 15, t, host);
}
fn h_mfc2(r: &mut Rsp, i: u32, _: u32, _: &mut dyn RspHost) {
    let rt = f_rt(i);
    r.gpr[rt] = r.vu.mfc2(f_rd(i), ((i >> 7) & 15) as usize);
    r.load_mask = 1u32 << rt;
}
fn h_cfc2(r: &mut Rsp, i: u32, _: u32, _: &mut dyn RspHost) {
    let rt = f_rt(i);
    r.gpr[rt] = r.vu.cfc2(f_rd(i));
    r.load_mask = 1u32 << rt;
}
fn h_mtc2(r: &mut Rsp, i: u32, _: u32, _: &mut dyn RspHost) {
    let t = r.gpr[f_rt(i)];
    r.vu.mtc2(f_rd(i), ((i >> 7) & 15) as usize, t);
}
fn h_ctc2(r: &mut Rsp, i: u32, _: u32, _: &mut dyn RspHost) {
    let t = r.gpr[f_rt(i)];
    r.vu.ctc2(f_rd(i), t);
}

/// Scalar load into rt (rt != 0) with load latency.
macro_rules! load {
    ($name:ident, |$r:ident, $a:ident| $e:expr) => {
        fn $name($r: &mut Rsp, i: u32, _: u32, _: &mut dyn RspHost) {
            let rt = f_rt(i);
            let $a = $r.gpr[f_rs(i)].wrapping_add(f_imm(i));
            $r.gpr[rt] = $e;
            $r.load_mask = 1u32 << rt;
        }
    };
}
load!(h_lb, |r, a| r.rd8(a) as i8 as i32 as u32);
load!(h_lh, |r, a| r.rd16(a) as i16 as i32 as u32);
load!(h_lw, |r, a| r.rd32(a));
load!(h_lbu, |r, a| r.rd8(a));
load!(h_lhu, |r, a| r.rd16(a));

fn h_sb(r: &mut Rsp, i: u32, _: u32, _: &mut dyn RspHost) {
    let (a, t) = (r.gpr[f_rs(i)].wrapping_add(f_imm(i)), r.gpr[f_rt(i)]);
    r.wr8(a, t);
}
fn h_sh(r: &mut Rsp, i: u32, _: u32, _: &mut dyn RspHost) {
    let (a, t) = (r.gpr[f_rs(i)].wrapping_add(f_imm(i)), r.gpr[f_rt(i)]);
    r.wr16(a, t);
}
fn h_sw(r: &mut Rsp, i: u32, _: u32, _: &mut dyn RspHost) {
    let (a, t) = (r.gpr[f_rs(i)].wrapping_add(f_imm(i)), r.gpr[f_rt(i)]);
    r.wr32(a, t);
}

fn h_vu<const F: u32, const SH: u8>(r: &mut Rsp, i: u32, _: u32, _: &mut dyn RspHost) {
    r.vu.execute_op::<F, SH>(i);
}
fn h_lwc2<const OP: u32>(r: &mut Rsp, i: u32, _: u32, _: &mut dyn RspHost) {
    let base = r.gpr[f_rs(i)];
    let dmem: &[u8; 0x1000] = r.mem[..0x1000].try_into().unwrap();
    r.vu.load_op::<OP>(i, base, dmem);
}
fn h_swc2<const OP: u32>(r: &mut Rsp, i: u32, _: u32, _: &mut dyn RspHost) {
    let base = r.gpr[f_rs(i)];
    let dmem: &mut [u8; 0x1000] = (&mut r.mem[..0x1000]).try_into().unwrap();
    r.vu.store_op::<OP>(i, base, dmem);
}

static VU_HANDLERS: [[Handler; 64]; 3] = [arr64!(h_vu, 0), arr64!(h_vu, 1), arr64!(h_vu, 2)];
static LWC2_HANDLERS: [Handler; 64] = arr64!(h_lwc2);
static SWC2_HANDLERS: [Handler; 64] = arr64!(h_swc2);

/// Mask of the GPRs (r != 0) that `instr` reads as source operands.
#[inline]
fn reads_mask(instr: u32) -> u32 {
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
    (((use_rs as u32) << rs) | ((use_rt as u32) << rt)) & !1
}

#[cfg(test)]
mod tests;
