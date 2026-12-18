//! NEC VR4300 (MIPS III) — cycle-accurate 5-stage pipeline model.
//!
//! Pipeline model
//! --------------
//! Every call to [`Cpu::cycle`] advances the pipeline by one PClock. The five
//! stages are evaluated in reverse order (WB, DC, EX, RF, IC) over explicit
//! inter-stage latches, which gives natural forwarding and lets an exception
//! raised in a later stage squash the younger instructions behind it:
//!
//! * **IC** – virtual→physical translation of the fetch PC (faults are carried
//!   down the pipe and raised precisely when the instruction reaches EX).
//! * **RF** – instruction cache access / bus read of the instruction word.
//! * **EX** – decode and execute. ALU results are committed here; branches
//!   resolve here (the delay slot is in RF at that moment and the target is
//!   fetched by IC in the same cycle, so taken branches cost nothing extra).
//!   Interrupts are sampled here, before the instruction executes.
//! * **DC** – data translation, data-cache timing and the bus access; loads
//!   commit their destination register here.
//! * **WB** – has no observable effect (results are already committed), so it
//!   is not modelled separately.
//!
//! Stalls (load-use interlock, MULT/DIV, FPU latencies, cache misses, external
//! [`Cpu::stall`] requests) freeze the whole pipeline for N cycles while CP0
//! Count keeps running (it increments every 2nd PClock).
//!
//! The I- and D-caches hold real data (write-back D-cache). See `cache.rs`.

use n64_common::Bus;

mod cache;
mod cop0;
mod exec;
mod fast;
mod fpu;
mod mem;
mod perf;
#[cfg(test)]
mod perf_tests;
#[cfg(test)]
mod tests;

pub use cache::{DCACHE_FILL_PENALTY, DCACHE_WRITEBACK_PENALTY, ICACHE_FILL_PENALTY};
pub use cop0::TlbEntry;
pub use perf::PerfBus;

/// CP0 register indices (for [`Cpu::cp0_reg`] / [`Cpu::set_cp0_reg`]).
pub mod cp0 {
    pub const INDEX: usize = 0;
    pub const RANDOM: usize = 1;
    pub const ENTRYLO0: usize = 2;
    pub const ENTRYLO1: usize = 3;
    pub const CONTEXT: usize = 4;
    pub const PAGEMASK: usize = 5;
    pub const WIRED: usize = 6;
    pub const BADVADDR: usize = 8;
    pub const COUNT: usize = 9;
    pub const ENTRYHI: usize = 10;
    pub const COMPARE: usize = 11;
    pub const STATUS: usize = 12;
    pub const CAUSE: usize = 13;
    pub const EPC: usize = 14;
    pub const PRID: usize = 15;
    pub const CONFIG: usize = 16;
    pub const LLADDR: usize = 17;
    pub const WATCHLO: usize = 18;
    pub const WATCHHI: usize = 19;
    pub const XCONTEXT: usize = 20;
    pub const PERR: usize = 26;
    pub const CACHEERR: usize = 27;
    pub const TAGLO: usize = 28;
    pub const TAGHI: usize = 29;
    pub const ERROREPC: usize = 30;
}

/// Stalls longer than this are worth handing to the caller's bulk path
/// (see [`Cpu::cycle`]); shorter ones are cheaper to step.
pub const BULK_STALL_MIN: u32 = 3;

/// Fetch fault codes carried down the pipe.
pub(crate) const FAULT_NONE: u8 = 0;

/// IC → RF latch.
#[derive(Clone, Copy, Default)]
pub(crate) struct IcRf {
    pub valid: bool,
    pub bd: bool,
    pub cached: bool,
    pub fault: u8,
    pub paddr: u32,
    pub pc: u64,
}

/// RF → EX latch.
#[derive(Clone, Copy, Default)]
pub(crate) struct RfEx {
    pub valid: bool,
    pub bd: bool,
    pub fault: u8,
    pub inst: u32,
    pub pc: u64,
}

/// EX → DC latch (memory operation descriptor).
#[derive(Clone, Copy, Default)]
pub(crate) struct ExDc {
    pub valid: bool,
    pub bd: bool,
    pub op: u8,
    pub rt: u8,
    pub pc: u64,
    pub vaddr: u64,
    pub data: u64,
}

pub struct Cpu {
    pub(crate) gpr: [u64; 32],
    pub(crate) hi: u64,
    pub(crate) lo: u64,
    pub(crate) cp0: [u64; 32],
    pub(crate) cp0_latch: u64,
    pub(crate) ll_bit: bool,
    pub(crate) fpr: [u64; 32],
    pub(crate) fcr31: u32,
    pub(crate) cop2_latch: u64,
    pub(crate) tlb: [TlbEntry; 32],
    /// Last matching TLB entry for (fetch, data) — lookup accelerator only.
    pub(crate) tlb_last: [usize; 2],
    pub(crate) itag: [u32; 512],
    pub(crate) dtag: [u32; 512],
    /// I-cache contents (512 lines × 8 words).
    pub(crate) idata: Box<[u32; cache::ICACHE_WORDS]>,
    /// D-cache contents (512 lines × 16 bytes, big-endian).
    pub(crate) ddata: Box<[u8; cache::DCACHE_BYTES]>,
    /// Next fetch address (IC stage PC).
    pub(crate) pc: u64,
    pub(crate) icrf: IcRf,
    pub(crate) rfex: RfEx,
    pub(crate) exdc: ExDc,
    pub(crate) stall: u32,
    /// Count is kept lazily: Count = count_base + cycles / 2 (it ticks on
    /// every even cycle number).
    count_base: u32,
    /// Cycle number at which Count next reaches Compare.
    compare_at: u64,
    /// Total stalled cycles (Random only advances on unstalled ones).
    stalled: u64,
    /// Random is kept lazily: it was `rand_base` when the unstalled-cycle
    /// count was `rand_adv0`.
    rand_base: u64,
    rand_adv0: u64,
    /// Set when a taken branch targets itself (possible idle loop).
    idle_flag: bool,
    pub(crate) irq_lines: u8,
    cycles: u64,
    /// Predecoded I-cache words (see `perf.rs`), parallel to `idata`.
    pub(crate) dec: Box<[perf::Dec; cache::ICACHE_WORDS]>,
    /// `run_perf`: the conditions checked when its inner loop was entered
    /// still hold (cleared by everything that may change them: exceptions,
    /// Count reaching Compare, I-cache fills; COP0 / CACHE instructions
    /// leave the inner loop anyway).
    pub(crate) pf_env: bool,
}

impl Default for Cpu {
    fn default() -> Self {
        Self::new()
    }
}

impl Cpu {
    pub fn new() -> Self {
        let mut cpu = Self {
            gpr: [0; 32],
            hi: 0,
            lo: 0,
            cp0: [0; 32],
            cp0_latch: 0,
            ll_bit: false,
            fpr: [0; 32],
            fcr31: 0,
            cop2_latch: 0,
            tlb: [TlbEntry::default(); 32],
            tlb_last: [0; 2],
            itag: [0; 512],
            dtag: [0; 512],
            idata: vec![0; cache::ICACHE_WORDS].into_boxed_slice().try_into().unwrap(),
            ddata: vec![0; cache::DCACHE_BYTES].into_boxed_slice().try_into().unwrap(),
            pc: 0,
            icrf: IcRf::default(),
            rfex: RfEx::default(),
            exdc: ExDc::default(),
            stall: 0,
            count_base: 0,
            compare_at: 0,
            stalled: 0,
            rand_base: 31,
            rand_adv0: 0,
            idle_flag: false,
            irq_lines: 0,
            cycles: 0,
            dec: vec![perf::Dec::UNDECODED; cache::ICACHE_WORDS].into_boxed_slice().try_into().unwrap(),
            pf_env: false,
        };
        cpu.reset();
        cpu
    }

    /// Cold reset. PC = 0xFFFF_FFFF_BFC0_0000, pipeline empty.
    pub fn reset(&mut self) {
        self.gpr = [0; 32];
        self.hi = 0;
        self.lo = 0;
        self.cp0 = [0; 32];
        self.cp0[cp0::STATUS] = 0x0040_0004; // BEV | ERL
        self.cp0[cp0::PRID] = 0x0B22;
        self.cp0[cp0::CONFIG] = 0x7006_E463;
        self.cp0_latch = 0;
        self.ll_bit = false;
        self.fpr = [0; 32];
        self.fcr31 = 0;
        self.cop2_latch = 0;
        self.tlb = [TlbEntry::default(); 32];
        self.tlb_last = [0; 2];
        self.itag = [0; 512];
        self.dtag = [0; 512];
        self.cycles = 0;
        self.stalled = 0;
        self.rand_base = 31;
        self.rand_adv0 = 0;
        self.count_base = 0;
        self.update_compare_at();
        self.flush(0xFFFF_FFFF_BFC0_0000);
    }

    fn flush(&mut self, pc: u64) {
        self.pc = pc;
        self.idle_flag = false;
        self.icrf = IcRf::default();
        self.rfex = RfEx::default();
        self.exdc = ExDc::default();
        self.stall = 0;
    }

    /// Advance the pipeline by exactly one PClock cycle.
    ///
    /// Returns true when the pipeline is now stalled or has just executed a
    /// branch to itself: a hint for the caller to try the bulk paths
    /// ([`Cpu::skip_stall`], [`Cpu::idle_budget`]).
    #[inline(always)]
    pub fn cycle<B: Bus>(&mut self, bus: &mut B) -> bool {
        self.cycles += 1;
        // Count (lazy, see `count_base`) reaching Compare sets Cause.IP7.
        if self.cycles == self.compare_at {
            self.compare_hit();
        }
        if self.stall != 0 {
            self.stall -= 1;
            self.stalled += 1;
            return false;
        }
        self.advance(bus);
        self.stall > BULK_STALL_MIN || self.idle_flag
    }

    /// Read and clear the self-branch hint (see [`Cpu::cycle`]).
    #[inline]
    pub fn take_idle_flag(&mut self) -> bool {
        core::mem::take(&mut self.idle_flag)
    }

    #[inline(always)]
    fn advance<B: Bus>(&mut self, bus: &mut B) {
        // DC
        if self.exdc.valid {
            let l = self.exdc;
            self.exdc.valid = false;
            self.dc_stage(bus, l);
        }
        // EX
        if self.rfex.valid {
            let l = self.rfex;
            self.rfex.valid = false;
            self.ex_stage(l);
        }
        // RF
        if self.icrf.valid {
            let l = self.icrf;
            self.icrf.valid = false;
            self.rf_stage(bus, l);
        }
        // IC
        self.ic_stage();

        // Load-use interlock: the instruction now in RF→EX needs the result
        // of the load now in EX→DC; the data is only available after DC.
        if self.exdc.valid
            && self.exdc.op != 0
            && self.exdc.op < mem::op::SB
            && self.rfex.valid
            && self.load_use(self.exdc.op, self.exdc.rt as u32, self.rfex.inst)
        {
            self.stall += 1;
        }
    }

    #[inline(always)]
    fn ic_stage(&mut self) {
        let pc = self.pc;
        self.pc = pc.wrapping_add(4);
        self.icrf = self.ic_latch(pc);
    }

    /// IC stage work for a fetch at `pc`: alignment check and translation.
    #[inline(always)]
    pub(crate) fn ic_latch(&mut self, pc: u64) -> IcRf {
        let mut l = IcRf { valid: true, bd: false, cached: false, fault: FAULT_NONE, paddr: 0, pc };
        if pc & 3 != 0 {
            l.fault = cop0::TErr::AddrErr as u8;
        } else {
            match self.translate(pc, false, 0) {
                Ok((pa, c)) => {
                    // Reverse endian: instructions are fetched from the other
                    // half of each doubleword.
                    l.paddr = if self.reverse_endian() { pa ^ 4 } else { pa };
                    l.cached = c;
                }
                Err(e) => l.fault = e as u8,
            }
        }
        l
    }

    #[inline(always)]
    fn rf_stage<B: Bus>(&mut self, bus: &mut B, l: IcRf) {
        let mut out = RfEx { valid: true, bd: l.bd, fault: l.fault, inst: 0, pc: l.pc };
        if l.fault == FAULT_NONE {
            out.inst = if l.cached { self.icache_fetch(bus, l.paddr, l.pc) } else { bus.read_u32(l.paddr) };
        }
        self.rfex = out;
    }

    #[inline(always)]
    fn ex_stage(&mut self, l: RfEx) {
        if l.fault != FAULT_NONE {
            let e = cop0::TErr::from_u8(l.fault);
            self.raise_tlb(e, l.pc, false, l.pc, l.bd);
            return;
        }
        let st = self.cp0[cp0::STATUS];
        if st & 7 == 1 && (st & self.cause_with_lines() & 0xFF00) != 0 {
            self.exception(cop0::EXC_INT, l.pc, l.bd, 0, 0x180);
            return;
        }
        self.execute(l.inst, l.pc, l.bd);
    }

    #[inline]
    pub(crate) fn cause_with_lines(&self) -> u64 {
        self.cp0[cp0::CAUSE] | ((self.irq_lines as u64 & 0x1F) << 10)
    }

    /// External interrupt lines. `line` 0..=4 maps to Cause.IP2..IP6.
    /// Line 0 is the RCP (MI) interrupt. Level-triggered.
    pub fn set_irq(&mut self, line: u8, asserted: bool) {
        if asserted {
            self.irq_lines |= 1 << line;
        } else {
            self.irq_lines &= !(1 << line);
        }
    }

    /// Address of the next instruction to be fetched.
    pub fn pc(&self) -> u64 {
        self.pc
    }

    /// Flush the pipeline and continue fetching at `pc` (used by HLE boot).
    pub fn set_pc(&mut self, pc: u64) {
        self.flush(pc);
    }

    pub fn gpr(&self, index: usize) -> u64 {
        self.gpr[index]
    }

    pub fn set_gpr(&mut self, index: usize, value: u64) {
        if index != 0 {
            self.gpr[index] = value;
        }
    }

    /// Raw CP0 register access (used by HLE boot and debugging).
    /// Cause includes the current external interrupt lines (IP2..IP6).
    pub fn cp0_reg(&self, index: usize) -> u64 {
        match index {
            cp0::CAUSE => self.cause_with_lines(),
            cp0::COUNT => self.count() as u64,
            cp0::RANDOM => self.random(),
            _ => self.cp0[index],
        }
    }

    /// Raw CP0 register write: no write masks or side effects (except that
    /// Cause IP2..IP6 always reflect the external lines).
    pub fn set_cp0_reg(&mut self, index: usize, value: u64) {
        match index {
            cp0::CAUSE => self.cp0[index] = value & !0x7C00,
            cp0::COUNT => self.set_count(value as u32),
            cp0::RANDOM => self.set_random(value),
            cp0::WIRED => {
                // Re-base Random so far under the old Wired value.
                let r = self.random();
                self.set_random(r);
                self.cp0[index] = value;
            }
            cp0::COMPARE => {
                self.cp0[index] = value;
                self.update_compare_at();
            }
            _ => self.cp0[index] = value,
        }
    }

    /// Total PClock cycles executed since reset.
    pub fn cycles(&self) -> u64 {
        self.cycles
    }

    // ----- additional public API -----

    /// Freeze the pipeline for `cycles` additional PClocks (Count keeps
    /// running). Intended for the system crate to charge bus/device latency
    /// (e.g. uncached RDRAM / PI accesses) that the CPU itself doesn't know.
    pub fn stall(&mut self, cycles: u32) {
        self.stall = self.stall.saturating_add(cycles);
    }

    /// Remaining stall cycles before the pipeline advances again.
    pub fn stall_cycles(&self) -> u32 {
        self.stall
    }

    pub fn hi(&self) -> u64 {
        self.hi
    }
    pub fn lo(&self) -> u64 {
        self.lo
    }
    pub fn set_hi(&mut self, v: u64) {
        self.hi = v;
    }
    pub fn set_lo(&mut self, v: u64) {
        self.lo = v;
    }

    /// Raw 64-bit FPR storage (index 0..32, independent of Status.FR).
    pub fn fpr(&self, index: usize) -> u64 {
        self.fpr[index]
    }
    pub fn set_fpr(&mut self, index: usize, value: u64) {
        self.fpr[index] = value;
    }
    pub fn fcr31(&self) -> u32 {
        self.fcr31
    }
    pub fn set_fcr31(&mut self, v: u32) {
        self.fcr31 = v & fpu::FCR31_MASK;
    }

    /// TLB entry (for debuggers).
    pub fn tlb_entry(&self, index: usize) -> TlbEntry {
        self.tlb[index & 31]
    }

    /// Translate a virtual address with the current CP0 state without side
    /// effects on CP0 (debugger / HLE helper). Returns (paddr, cached).
    pub fn translate_debug(&mut self, vaddr: u64) -> Option<(u32, bool)> {
        self.translate(vaddr, false, 1).ok()
    }

    /// PC of the instruction currently in the EX stage input latch, if any.
    pub fn ex_pc(&self) -> Option<u64> {
        if self.rfex.valid {
            Some(self.rfex.pc)
        } else {
            None
        }
    }

    /// True when an interrupt would be taken (IE=1, EXL=0, ERL=0, IP&IM≠0).
    pub fn interrupt_pending(&self) -> bool {
        let st = self.cp0[cp0::STATUS];
        st & 7 == 1 && (st & self.cause_with_lines() & 0xFF00) != 0
    }

    // ----- idle-loop fast-forward -----
    //
    // A `b .` / `j .` with a NOP delay slot, running from the I-cache, is a
    // closed 2-cycle steady state: the only architectural state that changes
    // is Count (and Cause.IP7 when it reaches Compare), Random and the cycle
    // counter, and there are no bus accesses. Such cycles can therefore be
    // accounted for arithmetically, which is exactly equivalent to stepping
    // them one by one as long as no interrupt can be taken and Count does
    // not reach Compare inside the skipped window.

    /// Cheap pre-check: the instruction about to enter EX branches to itself.
    #[inline]
    pub fn idle_loop_hint(&self) -> bool {
        let i = self.rfex.inst;
        self.rfex.valid && (i & 0xFC00_FFFF == 0x1000_FFFF && (i >> 21) & 31 == (i >> 16) & 31 || i >> 26 == 2 && {
            let pc = self.rfex.pc;
            ((pc.wrapping_add(4) & !0x0FFF_FFFF) | ((i as u64 & 0x03FF_FFFF) << 2)) == pc
        })
    }

    /// Number of cycles (even, at most `max`) that can be skipped with
    /// [`Cpu::skip_idle`] from the current state; 0 if the pipeline is not
    /// in the idle-loop steady state (branch in EX, its NOP delay slot in RF).
    pub fn idle_budget(&mut self, max: u64) -> u64 {
        let x = self.rfex.pc;
        if !self.idle_loop_hint()
            || self.stall != 0
            || self.exdc.valid
            || self.rfex.fault != FAULT_NONE
            || self.rfex.bd
            || !self.icrf.valid
            || self.icrf.fault != FAULT_NONE
            || self.icrf.bd
            || !self.icrf.cached
            || self.icrf.pc != x.wrapping_add(4)
            || self.pc != x.wrapping_add(8)
            || x & 0x1C == 0x1C
            || self.interrupt_pending()
        {
            return 0;
        }
        // Both loop words must come from the I-cache (hits) with the same
        // contents the pipeline holds: branch at X, NOP at X+4.
        let Ok((pa, cached)) = self.translate(x, false, 0) else { return 0 };
        if !cached {
            return 0;
        }
        let pa = if self.reverse_endian() { pa ^ 4 } else { pa };
        if self.icrf.paddr != pa.wrapping_add(4) || pa & 0x1C == 0x1C {
            return 0;
        }
        let idx = ((x >> 5) & 511) as usize;
        let tag = self.itag[idx];
        if tag & 1 == 0 || tag & !0xFFF != pa & !0xFFF {
            return 0;
        }
        let w = idx * 8 + ((pa >> 2) & 7) as usize;
        if self.idata[w] != self.rfex.inst || self.idata[w + 1] != 0 {
            return 0;
        }
        // Stop before the cycle at which Count reaches Compare.
        (self.compare_at - self.cycles - 1).min(max) & !1
    }

    /// Fast-forward `k` cycles of the idle loop. `k` must not exceed the
    /// value returned by [`Cpu::idle_budget`] for the current state.
    pub fn skip_idle<B: Bus>(&mut self, bus: &mut B, k: u64) {
        // Count and Random are derived from the cycle counters, so an even
        // number of loop cycles (which returns the pipeline to the same
        // state) only advances the counter.
        self.cycles += k & !1;
        if k & 1 != 0 {
            self.cycle(bus);
        }
    }

    /// Run `k` (<= [`Cpu::stall_cycles`]) stalled cycles at once, exactly as
    /// `k` calls to [`Cpu::cycle`] would.
    pub fn skip_stall(&mut self, k: u64) {
        debug_assert!(k <= self.stall as u64);
        self.cycles += k;
        self.stalled += k;
        self.stall -= k as u32;
        if self.cycles >= self.compare_at {
            self.compare_hit();
        }
    }

    // ----- lazily maintained Count / Random -----

    /// Count reached Compare: set IP7; the next match is 2^32 ticks later.
    #[cold]
    fn compare_hit(&mut self) {
        self.cp0[cp0::CAUSE] |= 0x8000;
        self.pf_env = false;
        self.compare_at += 1 << 33;
    }

    #[inline]
    pub(crate) fn count(&self) -> u32 {
        self.count_base.wrapping_add((self.cycles >> 1) as u32)
    }

    pub(crate) fn set_count(&mut self, v: u32) {
        self.count_base = v.wrapping_sub((self.cycles >> 1) as u32);
        self.update_compare_at();
    }

    /// Recompute the cycle at which Count next becomes equal to Compare.
    /// Count ticks at even cycle numbers; the tick of the current cycle (if
    /// any) has already been compared.
    pub(crate) fn update_compare_at(&mut self) {
        let h_now = self.cycles >> 1;
        let target = (self.cp0[cp0::COMPARE] as u32).wrapping_sub(self.count_base);
        let delta = target.wrapping_sub(h_now as u32);
        let delta = if delta == 0 { 1u64 << 32 } else { delta as u64 };
        self.compare_at = 2 * (h_now + delta);
    }

    /// Unstalled pipeline cycles so far (Random decrements on each).
    #[inline]
    fn adv_cycles(&self) -> u64 {
        self.cycles - self.stalled
    }

    pub(crate) fn random(&self) -> u64 {
        let k = self.adv_cycles() - self.rand_adv0;
        if k == 0 {
            return self.rand_base;
        }
        random_after(self.rand_base as u32, self.cp0[cp0::WIRED] as u32 & 63, k) as u64
    }

    pub(crate) fn set_random(&mut self, v: u64) {
        self.rand_base = v;
        self.rand_adv0 = self.adv_cycles();
    }

    #[inline]
    pub(crate) fn wgpr(&mut self, r: usize, v: u64) {
        self.gpr[r] = v;
        self.gpr[0] = 0;
    }
}

/// CP0 Random after `k` pipeline cycles starting from `r` (it decrements
/// once per cycle and wraps from Wired back to 31).
fn random_after(mut r: u32, wired: u32, mut k: u64) -> u32 {
    if wired <= r && r <= 31 {
        // Common case: r cycles through [wired, 31].
        let d = (r - wired) as u64;
        if k <= d {
            return r - k as u32;
        }
        return 31 - ((k - d - 1) % (32 - wired) as u64) as u32;
    }
    let step = |r: u32| if r == wired { 31 } else { r.wrapping_sub(1) & 63 };
    // r is a 6-bit state of a deterministic map: after 64 steps it is on
    // the map's cycle.
    for _ in 0..64 {
        if k == 0 {
            return r;
        }
        r = step(r);
        k -= 1;
    }
    let mut len = 1u64;
    let mut x = step(r);
    while x != r {
        x = step(x);
        len += 1;
    }
    for _ in 0..k % len {
        r = step(r);
    }
    r
}

#[cfg(test)]
mod random_tests {
    #[test]
    fn random_after_matches_stepping() {
        for wired in 0..64u32 {
            for r0 in 0..70u32 {
                let mut r = r0;
                for k in 0..300u64 {
                    assert_eq!(super::random_after(r0, wired, k), r, "wired {wired} r0 {r0} k {k}");
                    r = if r == wired { 31 } else { r.wrapping_sub(1) & 63 };
                }
            }
        }
    }
}
