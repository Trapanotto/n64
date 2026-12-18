//! Instruction-stepped ("fast") execution mode.
//!
//! [`Cpu::step_instr`] runs one whole instruction (fetch, execute, memory
//! access) and returns its cost in PClocks: one cycle plus the stalls the
//! pipeline model would charge for it (MULT/DIV/FPU latencies, cache fills
//! and write-backs). It uses exactly the same instruction semantics as the
//! pipeline model (`execute`, `dc_stage`, exceptions); only the inter-stage
//! timing is collapsed. The load-use interlock is not modelled.
//!
//! Fast-mode state between instructions: `icrf` describes the next
//! instruction to execute (only `valid`, `pc` and `bd` are used; an invalid
//! latch is a bubble, e.g. after an exception, ERET or a nullified
//! branch-likely delay slot), `pc` is the address of the instruction after
//! it, `rfex` / `exdc` are empty and `stall` is zero.

use crate::{Cpu, IcRf, RfEx, FAULT_NONE};
use n64_common::Bus;

/// `inst` at `pc` is a taken-always branch to itself (`b .` / `j .`).
#[inline]
pub(crate) fn is_self_branch(inst: u32, pc: u64) -> bool {
    inst & 0xFC00_FFFF == 0x1000_FFFF && (inst >> 21) & 31 == (inst >> 16) & 31
        || inst >> 26 == 2 && ((pc.wrapping_add(4) & !0x0FFF_FFFF) | ((inst as u64 & 0x03FF_FFFF) << 2)) == pc
}

impl Cpu {
    /// Execute one instruction (or one bubble cycle) and return the number
    /// of PClocks it took. Count, Random and the cycle counter advance by
    /// that amount. Only valid in fast mode (see [`Cpu::enter_fast`]).
    #[inline(always)]
    pub fn step_instr<B: Bus>(&mut self, bus: &mut B) -> u32 {
        if !self.icrf.valid {
            // Bubble: the next fetch starts at `pc`.
            self.icrf = IcRf { valid: true, bd: false, cached: false, fault: FAULT_NONE, paddr: 0, pc: self.pc };
            self.pc = self.pc.wrapping_add(4);
            return self.account(1, 0);
        }
        let cur = self.icrf.pc;
        let bd = self.icrf.bd;
        let l = self.ic_latch(cur);
        // The following instruction is "in RF" while this one executes, so
        // branches, links and exceptions see the same state as in the
        // pipeline model.
        self.icrf = IcRf { valid: true, bd: false, cached: false, fault: FAULT_NONE, paddr: 0, pc: self.pc };
        self.pc = self.pc.wrapping_add(4);
        let inst = if l.fault != FAULT_NONE {
            0
        } else if l.cached {
            self.icache_fetch(bus, l.paddr, cur)
        } else {
            bus.read_u32(l.paddr)
        };
        self.ex_stage(RfEx { valid: true, bd, fault: l.fault, inst, pc: cur });
        if self.exdc.valid {
            let m = self.exdc;
            self.exdc.valid = false;
            self.dc_stage(bus, m);
        }
        self.rfex.valid = false;
        let stall = self.stall;
        self.stall = 0;
        self.account(1 + stall, stall)
    }

    #[inline(always)]
    fn account(&mut self, cost: u32, stall: u32) -> u32 {
        self.cycles += cost as u64;
        self.stalled += stall as u64;
        if self.cycles >= self.compare_at {
            self.compare_hit();
        }
        cost
    }

    /// Fast mode: after a branch to itself, the number of cycles (even, at
    /// most `max`) the closed `b . / nop` loop can be skipped for with
    /// [`Cpu::skip_fast_idle`]; 0 if not applicable.
    pub fn fast_idle_budget(&mut self, max: u64) -> u64 {
        if !core::mem::take(&mut self.idle_flag) {
            return 0;
        }
        let x = self.pc;
        if !self.icrf.valid || !self.icrf.bd || self.icrf.pc != x.wrapping_add(4) || self.interrupt_pending() {
            return 0;
        }
        match (self.cached_word(x), self.cached_word(x.wrapping_add(4))) {
            (Some(b), Some(0)) if is_self_branch(b, x) => {}
            _ => return 0,
        }
        (self.compare_at - self.cycles - 1).min(max) & !1
    }

    /// Skip `k` (<= [`Cpu::fast_idle_budget`]) cycles of the idle loop.
    pub fn skip_fast_idle(&mut self, k: u64) {
        self.cycles += k;
    }

    /// Instruction word at `va` if it is resident in the I-cache.
    pub(crate) fn cached_word(&mut self, va: u64) -> Option<u32> {
        if va & 3 != 0 {
            return None;
        }
        let (pa, cached) = self.translate(va, false, 0).ok()?;
        if !cached {
            return None;
        }
        let pa = if self.reverse_endian() { pa ^ 4 } else { pa };
        let idx = ((va >> 5) & 511) as usize;
        let tag = self.itag[idx];
        if tag & 1 == 0 || tag & !0xFFF != pa & !0xFFF {
            return None;
        }
        Some(self.idata[idx * 8 + ((pa >> 2) & 7) as usize])
    }

    /// True when no memory access or stall is in flight in the pipeline,
    /// i.e. the pipeline can be handed over to fast mode.
    pub fn pipeline_drained(&self) -> bool {
        !self.exdc.valid && self.stall == 0
    }

    /// Switch from the pipeline model to fast mode. The pipeline must be
    /// drained ([`Cpu::pipeline_drained`]); the instruction about to enter
    /// EX becomes the next instruction to execute.
    pub fn enter_fast(&mut self) {
        debug_assert!(self.pipeline_drained());
        // Between cycles the IC→RF latch is always valid.
        if self.rfex.valid {
            let next = self.icrf.pc;
            self.icrf = IcRf { valid: true, bd: self.rfex.bd, cached: false, fault: FAULT_NONE, paddr: 0, pc: self.rfex.pc };
            self.pc = next;
        } else {
            let bd = self.icrf.bd;
            let pc = self.icrf.pc;
            self.icrf = IcRf { valid: self.icrf.valid, bd, cached: false, fault: FAULT_NONE, paddr: 0, pc };
        }
        self.rfex.valid = false;
        self.idle_flag = false;
    }

    /// Switch from fast mode back to the pipeline model: the next
    /// instruction is placed in the IC→RF latch (fully translated).
    pub fn enter_cycle(&mut self) {
        if self.icrf.valid {
            let bd = self.icrf.bd;
            self.icrf = self.ic_latch(self.icrf.pc);
            self.icrf.bd = bd;
        } else {
            let pc = self.pc;
            self.pc = pc.wrapping_add(4);
            self.icrf = self.ic_latch(pc);
        }
        self.rfex.valid = false;
        self.idle_flag = false;
    }
}
