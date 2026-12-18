//! The bus side of the machine: physical memory map, MMIO dispatch, devices.

use crate::ai::Ai;
use crate::cart::Cartridge;
use crate::mi::Mi;
use crate::pi::Pi;
use crate::si::Si;
use crate::vi::Vi;
use n64_common::*;
use n64_rdp::{Rdp, Rdram};
use n64_rsp::{Rsp, RspHost};

pub const EV_VI: usize = 0;
pub const EV_AI: usize = 1;
pub const EV_PI: usize = 2;
pub const EV_SI: usize = 3;
pub const NEVER: u64 = u64::MAX;

const ISV_BASE: u32 = 0x13FF_0000;

pub struct System {
    /// CPU cycles elapsed (incremented after each `cpu.cycle`).
    pub now: u64,
    pub next_event: u64,
    pub ev: [u64; 4],
    /// RDRAM. Every access goes through [`Rdram`], which keeps queued RDP
    /// work (renderer threads) unobservable.
    pub rdram: Rdram,
    pub rsp: Rsp,
    pub rdp: Rdp,
    pub mi: Mi,
    pub vi: Vi,
    pub ai: Ai,
    pub pi: Pi,
    pub si: Si,
    pub ri: [u32; 8],
    pub rdram_regs: [u32; 16],
    pub dps: [u32; 4],
    pub sp_ibist: u32,
    pub cart: Cartridge,
    pub sram: Vec<u8>,
    /// Incremented on every SRAM write (for persisting saves).
    pub sram_gen: u32,
    /// FlashRAM, used instead of SRAM if `has_flash`.
    pub flash: crate::flash::Flash,
    pub has_flash: bool,
    /// ISViewer 64 KiB window at 0x13FF_0000.
    pub isv: Vec<u8>,
    pub debug: Vec<u8>,
    /// `Accuracy::Performance`: the RSP lags behind the CPU; it has run up
    /// to CPU time `rsp_t` with clock phase `rsp_phase`.
    pub lazy_rsp: bool,
    pub rsp_t: u64,
    pub rsp_phase: u32,
}

/// What the RSP sees of the rest of the machine.
///
/// `TIMED = false`: every RSP cycle of a batch happens at CPU time `now`
/// and the batch is never cut short. `TIMED = true` (RSP-only windows):
/// each running RSP cycle first advances `now` along the 2-per-3 clock
/// pattern (`phase` as in `N64::rsp_phase`), and the batch ends after the
/// cycle in which the RSP sets MI dirty.
pub struct Host<'a, const TIMED: bool = false> {
    pub rdram: &'a mut Rdram,
    pub rdp: &'a mut Rdp,
    pub mi: &'a mut Mi,
    /// Current time in CPU cycles (for RDP counters).
    pub now: u64,
    pub phase: u32,
}

/// RCP clock cycles (62.5 MHz) elapsed after `cpu_cycles` CPU cycles (93.75 MHz).
#[inline]
pub fn rcp_time(cpu_cycles: u64) -> u64 {
    cpu_cycles * 2 / 3
}

impl<const TIMED: bool> RspHost for Host<'_, TIMED> {
    #[inline]
    fn rdram_len(&self) -> usize {
        self.rdram.len()
    }
    #[inline]
    fn rdram_read(&mut self, addr: usize, len: usize) -> &[u8] {
        self.rdram.slice(addr, len)
    }
    #[inline]
    fn rdram_write(&mut self, addr: usize, len: usize) -> &mut [u8] {
        self.rdram.slice_mut(addr, len)
    }
    #[inline(always)]
    fn tick(&mut self) {
        if TIMED {
            // The RSP ticks on the CPU cycle where `phase + 2` reaches 3.
            if self.phase == 0 {
                self.now += 2;
                self.phase = 1;
            } else {
                self.now += 1;
                self.phase -= 1;
            }
        }
    }
    #[inline(always)]
    fn tick_n(&mut self, mut n: u32) {
        if TIMED && n != 0 {
            // Same as `n` ticks: from phase 2 one +1 step leads to phase 1;
            // from phase 0/1 the steps alternate +2/+1 or +1/+2.
            if self.phase == 2 {
                self.now += 1;
                self.phase = 1;
                n -= 1;
            }
            self.now += 3 * (n / 2) as u64;
            if n & 1 != 0 {
                self.now += 2 - self.phase as u64;
                self.phase ^= 1;
            }
        }
    }
    #[inline(always)]
    fn stop(&self) -> bool {
        TIMED && self.mi.dirty
    }
    fn dpc_read(&mut self, reg: usize) -> u32 {
        self.rdp.set_time(rcp_time(self.now));
        self.rdp.read_reg(reg)
    }
    fn dpc_write(&mut self, reg: usize, value: u32) {
        self.rdp.set_time(rcp_time(self.now));
        self.rdp.write_reg(reg, value);
        self.mi.dirty = true;
    }
    fn set_sp_interrupt(&mut self, asserted: bool) {
        if asserted {
            self.mi.raise(MI_INTR_SP);
        } else {
            self.mi.lower(MI_INTR_SP);
        }
    }
}

#[inline]
pub fn open_bus(a: u32) -> u32 {
    ((a & 0xFFFF) << 16) | (a.wrapping_add(2) & 0xFFFF)
}

#[inline]
fn be32(b: &[u8], i: usize) -> u32 {
    u32::from_be_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

#[inline]
fn put32(b: &mut [u8], i: usize, v: u32) {
    b[i..i + 4].copy_from_slice(&v.to_be_bytes());
}

/// Regions that behave like plain memory (sub-word accesses are real byte
/// accesses, 64-bit accesses cover both words) as opposed to 32-bit RCP bus
/// targets. SP DMEM/IMEM and PIF RAM sit on the 32-bit RCP bus: 8/16-bit
/// stores write the whole word (the store data in its byte lane, zeroes
/// elsewhere) and 64-bit stores only write the upper word.
fn mem_like(a: u32) -> bool {
    matches!(a, 0x0800_0000..=0x0FFF_FFFF | 0x13FF_0020..=0x13FF_FFFF)
}

impl System {
    pub fn new(cart: Cartridge) -> Self {
        let mut s = Self {
            now: 0,
            next_event: NEVER,
            ev: [NEVER; 4],
            rdram: Rdram::new(RDRAM_SIZE),
            rsp: Rsp::new(),
            rdp: Rdp::new(),
            mi: Mi::new(),
            vi: Vi::new(),
            ai: Ai::new(),
            pi: Pi::new(),
            si: Si::new(),
            ri: [0; 8],
            rdram_regs: [0; 16],
            dps: [0; 4],
            sp_ibist: 0,
            cart,
            sram: vec![0; 0x8000],
            sram_gen: 0,
            flash: crate::flash::Flash::new(),
            has_flash: false,
            isv: vec![0; 0x1_0000],
            debug: Vec::new(),
            lazy_rsp: false,
            rsp_t: 0,
            rsp_phase: 0,
        };
        s.ev[EV_VI] = s.vi.first_event();
        s.reschedule();
        s
    }

    #[inline]
    pub fn reschedule(&mut self) {
        let e = &self.ev;
        self.next_event = e[0].min(e[1]).min(e[2]).min(e[3]);
    }

    /// Handle every event due at `self.now`.
    pub fn service_events(&mut self) {
        let now = self.now;
        while self.ev[EV_VI] <= now {
            self.vi_event();
        }
        if self.ev[EV_AI] <= now {
            self.ai_event();
        }
        if self.ev[EV_PI] <= now {
            self.pi_event();
        }
        if self.ev[EV_SI] <= now {
            self.si_event();
        }
    }

    /// Run the RDP if commands are pending; raise the DP interrupt on SYNC_FULL.
    pub fn run_rdp(&mut self) {
        self.run_rdp_at(self.now);
    }

    fn run_rdp_at(&mut self, t: u64) {
        self.rdp.set_time(rcp_time(t));
        if self.rdp.pending() && self.rdp.run(&mut self.rdram, &self.rsp.mem()[..0x1000]) {
            self.mi.raise(MI_INTR_DP);
        }
    }

    /// `n` RSP clocks, all at CPU time `self.now`.
    #[inline]
    pub fn rsp_run(&mut self, n: u32) {
        let mut host = Host::<false> { rdram: &mut self.rdram, rdp: &mut self.rdp, mi: &mut self.mi, now: self.now, phase: 0 };
        self.rsp.run(&mut host, n);
    }

    /// RSP-only window: `n` RSP clocks following CPU time `now` with
    /// clock phase `phase`, stopping after the clock in which the RSP sets
    /// MI dirty. Returns (CPU time of the last clock run, phase after it);
    /// meaningful only if it stopped early.
    #[inline]
    pub fn rsp_run_timed(&mut self, n: u32, now: u64, phase: u32) -> (u64, u32) {
        let mut host: Host<'_, true> =
            Host { rdram: &mut self.rdram, rdp: &mut self.rdp, mi: &mut self.mi, now, phase };
        if self.lazy_rsp {
            self.rsp.run_perf(&mut host, n);
        } else {
            self.rsp.run(&mut host, n);
        }
        (host.now, host.phase)
    }

    /// Run a lagging RSP up to `now`. RDP commands it submits are executed
    /// at the RSP's own time; interrupts and other changes leave MI dirty.
    pub fn rsp_catch_up(&mut self) {
        let k = self.now - self.rsp_t;
        if k == 0 {
            return;
        }
        let dirty = std::mem::take(&mut self.mi.dirty);
        let mut any = dirty;
        while !self.rsp.idle() {
            let left = (self.rsp_phase as u64 + 2 * (self.now - self.rsp_t)) / 3;
            if left == 0 {
                break;
            }
            let (t, p) = self.rsp_run_timed(left.min(u32::MAX as u64) as u32, self.rsp_t, self.rsp_phase);
            if !self.mi.dirty {
                break;
            }
            any = true;
            self.mi.dirty = false;
            self.run_rdp_at(t);
            self.mi.dirty = false;
            self.rsp_t = t;
            self.rsp_phase = p;
        }
        self.rsp_phase = ((self.rsp_phase as u64 + 2 * (self.now - self.rsp_t)) % 3) as u32;
        self.rsp_t = self.now;
        self.mi.dirty = any;
    }

    /// Before the CPU accesses SP or DPC state.
    #[inline]
    fn sync_rsp(&mut self) {
        if self.lazy_rsp {
            self.rsp_catch_up();
        }
    }

    /// Advance time to `t` and process due events (used by tests).
    #[cfg(test)]
    pub fn service_at(&mut self, t: u64) {
        self.now = t;
        self.service_events();
        self.reschedule();
    }

    fn sp_read(&mut self, reg: usize) -> u32 {
        self.mi.dirty = true;
        let mut host = Host::<false> { rdram: &mut self.rdram, rdp: &mut self.rdp, mi: &mut self.mi, now: self.now, phase: 0 };
        self.rsp.read_reg(reg, &mut host)
    }

    fn sp_write(&mut self, reg: usize, v: u32) {
        self.mi.dirty = true;
        let mut host = Host::<false> { rdram: &mut self.rdram, rdp: &mut self.rdp, mi: &mut self.mi, now: self.now, phase: 0 };
        self.rsp.write_reg(reg, v, &mut host);
    }

    fn read_slow(&mut self, a: u32) -> u32 {
        if a >> 21 == 0x40 >> 1 {
            self.sync_rsp();
        }
        match a >> 20 {
            0x3F => self.rdram_regs[((a >> 2) & 0xF) as usize],
            0x40 => match (a >> 16) & 0xF {
                0..=3 => be32(&self.rsp.mem()[..], (a & 0x1FFF) as usize),
                4 => {
                    if a & 0xFFFF < 0x20 {
                        self.sp_read(((a >> 2) & 7) as usize)
                    } else {
                        0
                    }
                }
                8 => match a & 0xFFFF {
                    0 => self.rsp.read_pc(),
                    4 => self.sp_ibist,
                    _ => 0,
                },
                _ => open_bus(a),
            },
            0x41 => {
                if a & 0xFFFFF < 0x20 {
                    self.rdp.set_time(rcp_time(self.now));
                    self.rdp.read_reg(((a >> 2) & 7) as usize)
                } else {
                    0
                }
            }
            0x42 => self.dps[((a >> 2) & 3) as usize],
            0x43 => self.mi_read(a),
            0x44 => self.vi_read(a),
            0x45 => self.ai_read(a),
            0x46 => self.pi_read(a),
            0x47 => self.ri[((a >> 2) & 7) as usize],
            0x48 => self.si_read(a),
            0x80..=0xFF if self.has_flash => self.flash.read_status(),
            0x80..=0xFF => be32(&self.sram, (a & 0x7FFC) as usize),
            0x100..=0x1FB => self.cart_read32(a),
            0x1FC => {
                let o = a & 0xF_FFFF;
                if (0x7C0..0x800).contains(&o) {
                    be32(&self.si.pif_ram, (o - 0x7C0) as usize)
                } else {
                    0
                }
            }
            _ => open_bus(a),
        }
    }

    fn cart_read32(&mut self, a: u32) -> u32 {
        if (ISV_BASE..ISV_BASE + 0x1_0000).contains(&a) {
            return be32(&self.isv, (a & 0xFFFC) as usize);
        }
        if let Some(v) = self.pi_bus_take_latch() {
            return v;
        }
        let off = (a - 0x1000_0000) as usize;
        if off + 4 <= self.cart.rom.len() {
            be32(&self.cart.rom, off)
        } else {
            open_bus(a)
        }
    }

    fn write_slow(&mut self, a: u32, v: u32) {
        if a >> 21 == 0x40 >> 1 {
            self.sync_rsp();
        }
        match a >> 20 {
            0x3F => {
                // RDRAM register writes go over the same bus and also end repeat mode.
                self.mi.init_mode = false;
                self.rdram_regs[((a >> 2) & 0xF) as usize] = v;
            }
            0x40 => match (a >> 16) & 0xF {
                0..=3 => {
                    let o = (a & 0x1FFF) as usize;
                    self.rsp.write_mem32(o, v);
                }
                4 => {
                    if a & 0xFFFF < 0x20 {
                        self.sp_write(((a >> 2) & 7) as usize, v);
                    }
                }
                8 => match a & 0xFFFF {
                    0 => self.rsp.write_pc(v),
                    4 => self.sp_ibist = v,
                    _ => {}
                },
                _ => {}
            },
            0x41 => {
                if a & 0xFFFFF < 0x20 {
                    self.rdp.set_time(rcp_time(self.now));
                    self.rdp.write_reg(((a >> 2) & 7) as usize, v);
                    self.mi.dirty = true;
                }
            }
            0x42 => self.dps[((a >> 2) & 3) as usize] = v,
            0x43 => self.mi_write(a, v),
            0x44 => self.vi_write(a, v),
            0x45 => self.ai_write(a, v),
            0x46 => self.pi_write(a, v),
            0x47 => self.ri[((a >> 2) & 7) as usize] = v,
            0x48 => self.si_write(a, v),
            0x80..=0xFF if self.has_flash => {
                if a & 0x0FFF_0000 == 0x0801_0000 {
                    self.flash.command(v);
                } else {
                    self.flash.clear_status();
                }
            }
            0x80..=0xFF => {
                put32(&mut self.sram, (a & 0x7FFC) as usize, v);
                self.sram_gen = self.sram_gen.wrapping_add(1);
            }
            0x100..=0x1FB => self.cart_write32(a, v),
            0x1FC => {
                let o = a & 0xF_FFFF;
                if (0x7C0..0x800).contains(&o) {
                    put32(&mut self.si.pif_ram, (o - 0x7C0) as usize, v);
                    if o >= 0x7FC {
                        self.si.pif_control(false);
                    }
                }
            }
            _ => {}
        }
    }

    /// MI repeat mode: a CPU write to RDRAM is repeated over MI_MODE's
    /// init length + 1 bytes, starting at the written byte and ending
    /// relative to the 8-byte aligned address, wrapping within 2 KiB.
    /// `pat` is the 64-bit data bus value (byte i of a doubleword = byte
    /// `i` of `pat`, big-endian). Ends repeat mode.
    #[cold]
    fn rdram_repeat_write(&mut self, a: u32, pat: u64) {
        self.mi.init_mode = false;
        let base = a & !7;
        let end = base + self.mi.init_len + 1;
        for b in a..end {
            let addr = ((base & !0x7FF) | (b & 0x7FF)) as usize;
            if addr < self.rdram.len() {
                self.rdram.write::<1>(addr, [(pat >> (56 - 8 * (b & 7))) as u8]);
            }
        }
    }

    /// Slow path of an 8/16-bit CPU store of `bytes` bytes at `a`. `word`
    /// is the 32-bit value the CPU drives on the bus: the store register
    /// shifted so its low byte/halfword sits in the addressed lane (bits of
    /// the register above it land in the lower-addressed lanes).
    /// Memory-like regions only take the addressed bytes; RDRAM in repeat
    /// mode and the 32-bit RCP/PI targets take the whole word.
    #[cold]
    fn sub_store(&mut self, a: u32, bytes: u32, word: u32) {
        if (a as usize) < RDRAM_SIZE {
            if self.mi.init_mode {
                return self.rdram_repeat_write(a, (word as u64) << 32 | word as u64);
            }
            let sh = 24 - 8 * (a & 3) - 8 * (bytes - 1);
            for i in 0..bytes {
                self.rdram.write::<1>((a + i) as usize, [(word >> (sh + 8 * (bytes - 1 - i))) as u8]);
            }
            return;
        }
        let al = a & !3;
        if mem_like(a) {
            let lane = if bytes == 1 { 0xFFu32 << (24 - 8 * (a & 3)) } else { 0xFFFFu32 << (16 - 8 * (a & 2)) };
            let w = (self.read_slow(al) & !lane) | (word & lane);
            self.write_slow(al, w);
        } else {
            self.write_slow(al, word);
        }
    }

    fn cart_write32(&mut self, a: u32, v: u32) {
        if (ISV_BASE..ISV_BASE + 0x1_0000).contains(&a) {
            let o = (a & 0xFFFC) as usize;
            if o == 0x14 {
                let n = (v as usize).min(0x1_0000 - 0x20);
                self.debug.extend_from_slice(&self.isv[0x20..0x20 + n]);
                put32(&mut self.isv, o, 0);
            } else {
                put32(&mut self.isv, o, v);
            }
            return;
        }
        // PI write quirk: the written value is returned by the next ROM read.
        self.pi_bus_write(v);
    }
}

/// 8/16-bit CPU reads from cartridge ROM space can only reach the first
/// half of every 32-bit word: an access to the second half returns the
/// data 2 bytes further (the first half of the next word).
#[inline]
fn pi_subword_addr(a: u32) -> u32 {
    if (0x1000_0000..0x1FC0_0000).contains(&a) && !(ISV_BASE..ISV_BASE + 0x1_0000).contains(&a) && a & 2 != 0 {
        a + 2
    } else {
        a
    }
}

/// `Accuracy::Performance`: the CPU passes time on lazily (see
/// [`n64_cpu::Cpu::run_perf`]) and stops when MI needs servicing.
impl n64_cpu::PerfBus for System {
    #[inline(always)]
    fn advance(&mut self, cycles: u64) {
        self.now += cycles;
    }
    #[inline(always)]
    fn yield_cpu(&self) -> bool {
        self.mi.dirty
    }
    #[inline]
    fn read_block<const N: usize>(&mut self, a: u32) -> [u8; N] {
        if (a as usize) < RDRAM_SIZE {
            return self.rdram.read(a as usize);
        }
        let mut b = [0u8; N];
        for (i, w) in b.chunks_exact_mut(4).enumerate() {
            w.copy_from_slice(&self.read_u32(a + 4 * i as u32).to_be_bytes());
        }
        b
    }
    #[inline]
    fn write_block<const N: usize>(&mut self, a: u32, data: &[u8; N]) {
        if (a as usize) < RDRAM_SIZE && !self.mi.init_mode {
            return self.rdram.write(a as usize, *data);
        }
        for (i, w) in data.chunks_exact(4).enumerate() {
            self.write_u32(a + 4 * i as u32, u32::from_be_bytes([w[0], w[1], w[2], w[3]]));
        }
    }
}

impl Bus for System {
    #[inline]
    fn read_u8(&mut self, a: u32) -> u8 {
        if (a as usize) < RDRAM_SIZE {
            return self.rdram.read::<1>(a as usize)[0];
        }
        let a = pi_subword_addr(a);
        (self.read_slow(a & !3) >> (24 - 8 * (a & 3))) as u8
    }

    #[inline]
    fn read_u16(&mut self, a: u32) -> u16 {
        if (a as usize) < RDRAM_SIZE {
            return u16::from_be_bytes(self.rdram.read(a as usize));
        }
        let a = pi_subword_addr(a);
        (self.read_slow(a & !3) >> (16 - 8 * (a & 2))) as u16
    }

    #[inline]
    fn read_u32(&mut self, a: u32) -> u32 {
        if (a as usize) < RDRAM_SIZE {
            return u32::from_be_bytes(self.rdram.read(a as usize));
        }
        self.read_slow(a & !3)
    }

    #[inline]
    fn read_u64(&mut self, a: u32) -> u64 {
        if (a as usize) < RDRAM_SIZE {
            return u64::from_be_bytes(self.rdram.read(a as usize));
        }
        let a = a & !3;
        ((self.read_slow(a) as u64) << 32) | self.read_slow(a.wrapping_add(4)) as u64
    }

    #[inline]
    fn write_u8(&mut self, a: u32, v: u8) {
        if (a as usize) < RDRAM_SIZE && !self.mi.init_mode {
            self.rdram.write(a as usize, [v]);
            return;
        }
        self.sub_store(a, 1, (v as u32) << (24 - 8 * (a & 3)));
    }

    #[inline]
    fn write_u16(&mut self, a: u32, v: u16) {
        if (a as usize) < RDRAM_SIZE && !self.mi.init_mode {
            self.rdram.write(a as usize, v.to_be_bytes());
            return;
        }
        self.sub_store(a, 2, (v as u32) << (16 - 8 * (a & 2)));
    }

    #[inline]
    fn store_u8(&mut self, a: u32, reg: u64) {
        if (a as usize) < RDRAM_SIZE && !self.mi.init_mode {
            self.rdram.write(a as usize, [reg as u8]);
            return;
        }
        self.sub_store(a, 1, (reg as u32) << (24 - 8 * (a & 3)));
    }

    #[inline]
    fn store_u16(&mut self, a: u32, reg: u64) {
        if (a as usize) < RDRAM_SIZE && !self.mi.init_mode {
            self.rdram.write(a as usize, (reg as u16).to_be_bytes());
            return;
        }
        self.sub_store(a, 2, (reg as u32) << (16 - 8 * (a & 2)));
    }

    #[inline]
    fn write_u32(&mut self, a: u32, v: u32) {
        if (a as usize) < RDRAM_SIZE {
            if self.mi.init_mode {
                return self.rdram_repeat_write(a, (v as u64) << 32 | v as u64);
            }
            self.rdram.write(a as usize, v.to_be_bytes());
            return;
        }
        self.write_slow(a & !3, v);
    }

    #[inline]
    fn write_u64(&mut self, a: u32, v: u64) {
        if (a as usize) < RDRAM_SIZE {
            if self.mi.init_mode {
                return self.rdram_repeat_write(a, v);
            }
            self.rdram.write(a as usize, v.to_be_bytes());
            return;
        }
        let a = a & !3;
        self.write_slow(a, (v >> 32) as u32);
        if mem_like(a) {
            self.write_slow(a.wrapping_add(4), v as u32);
        }
    }
}
