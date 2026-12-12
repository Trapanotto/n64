//! DC stage: data translation, data-cache timing and bus accesses.

use crate::cop0::*;
use crate::cp0::*;
use crate::{Cpu, ExDc};
use n64_common::Bus;

pub(crate) mod op {
    pub const LB: u8 = 1;
    pub const LBU: u8 = 2;
    pub const LH: u8 = 3;
    pub const LHU: u8 = 4;
    pub const LW: u8 = 5;
    pub const LWU: u8 = 6;
    pub const LD: u8 = 7;
    pub const LWL: u8 = 8;
    pub const LWR: u8 = 9;
    pub const LDL: u8 = 10;
    pub const LDR: u8 = 11;
    pub const LL: u8 = 12;
    pub const LLD: u8 = 13;
    pub const LWC1: u8 = 14;
    pub const LDC1: u8 = 15;
    // Everything from SB on is not a load (for the interlock check).
    pub const SB: u8 = 16;
    pub const SH: u8 = 17;
    pub const SW: u8 = 18;
    pub const SD: u8 = 19;
    pub const SWL: u8 = 20;
    pub const SWR: u8 = 21;
    pub const SDL: u8 = 22;
    pub const SDR: u8 = 23;
    pub const SC: u8 = 24;
    pub const SCD: u8 = 25;
    pub const SWC1: u8 = 26;
    pub const SDC1: u8 = 27;
    pub const CACHE: u8 = 28;
}

impl Cpu {
    /// Data address check + translation + watch + D-cache timing.
    #[inline]
    fn daddr(&mut self, l: &ExDc, align: u64, write: bool) -> Option<u32> {
        let va = l.vaddr;
        if va & align != 0 {
            self.cp0[BADVADDR] = va;
            self.exc(if write { EXC_ADES } else { EXC_ADEL }, l.pc, l.bd);
            return None;
        }
        match self.translate(va, write, 1) {
            Ok((pa, cached)) => {
                let wl = self.cp0[WATCHLO];
                if wl & 3 != 0
                    && self.cp0[WATCHHI] == 0
                    && (pa as u64 & 0xFFFF_FFF8) == (wl & 0xFFFF_FFF8)
                    && ((write && wl & 1 != 0) || (!write && wl & 2 != 0))
                    && self.cp0[STATUS] & ST_EXL == 0
                {
                    self.exc(EXC_WATCH, l.pc, l.bd);
                    return None;
                }
                if cached {
                    self.dcache_access(pa, va, write);
                }
                Some(pa)
            }
            Err(e) => {
                self.raise_tlb(e, va, write, l.pc, l.bd);
                None
            }
        }
    }

    pub(crate) fn dc_stage<B: Bus>(&mut self, bus: &mut B, l: ExDc) {
        use op::*;
        let va = l.vaddr;
        let rt = l.rt as usize;
        match l.op {
            LB => {
                if let Some(p) = self.daddr(&l, 0, false) {
                    let v = bus.read_u8(p) as i8 as u64;
                    self.wgpr(rt, v);
                }
            }
            LBU => {
                if let Some(p) = self.daddr(&l, 0, false) {
                    let v = bus.read_u8(p) as u64;
                    self.wgpr(rt, v);
                }
            }
            LH => {
                if let Some(p) = self.daddr(&l, 1, false) {
                    let v = bus.read_u16(p) as i16 as u64;
                    self.wgpr(rt, v);
                }
            }
            LHU => {
                if let Some(p) = self.daddr(&l, 1, false) {
                    let v = bus.read_u16(p) as u64;
                    self.wgpr(rt, v);
                }
            }
            LW | LL => {
                if let Some(p) = self.daddr(&l, 3, false) {
                    let v = bus.read_u32(p) as i32 as u64;
                    self.wgpr(rt, v);
                    if l.op == LL {
                        self.ll_bit = true;
                        self.cp0[LLADDR] = (p >> 4) as u64;
                    }
                }
            }
            LWU => {
                if let Some(p) = self.daddr(&l, 3, false) {
                    let v = bus.read_u32(p) as u64;
                    self.wgpr(rt, v);
                }
            }
            LD | LLD => {
                if let Some(p) = self.daddr(&l, 7, false) {
                    let v = bus.read_u64(p);
                    self.wgpr(rt, v);
                    if l.op == LLD {
                        self.ll_bit = true;
                        self.cp0[LLADDR] = (p >> 4) as u64;
                    }
                }
            }
            LWL => {
                if let Some(p) = self.daddr(&l, 0, false) {
                    let w = bus.read_u32(p & !3);
                    let sh = 8 * (va as u32 & 3);
                    let old = self.gpr[rt] as u32;
                    let v = (w << sh) | (old & !(u32::MAX << sh));
                    self.wgpr(rt, v as i32 as u64);
                }
            }
            LWR => {
                if let Some(p) = self.daddr(&l, 0, false) {
                    let w = bus.read_u32(p & !3);
                    let sh = 8 * (3 - (va as u32 & 3));
                    let old = self.gpr[rt] as u32;
                    let v = (w >> sh) | (old & !(u32::MAX >> sh));
                    self.wgpr(rt, v as i32 as u64);
                }
            }
            LDL => {
                if let Some(p) = self.daddr(&l, 0, false) {
                    let d = bus.read_u64(p & !7);
                    let sh = 8 * (va as u32 & 7);
                    let old = self.gpr[rt];
                    let v = (d << sh) | (old & !(u64::MAX << sh));
                    self.wgpr(rt, v);
                }
            }
            LDR => {
                if let Some(p) = self.daddr(&l, 0, false) {
                    let d = bus.read_u64(p & !7);
                    let sh = 8 * (7 - (va as u32 & 7));
                    let old = self.gpr[rt];
                    let v = (d >> sh) | (old & !(u64::MAX >> sh));
                    self.wgpr(rt, v);
                }
            }
            LWC1 => {
                if let Some(p) = self.daddr(&l, 3, false) {
                    let v = bus.read_u32(p);
                    self.set_fpr_s(rt, v);
                }
            }
            LDC1 => {
                if let Some(p) = self.daddr(&l, 7, false) {
                    let v = bus.read_u64(p);
                    self.set_fpr_d(rt, v);
                }
            }
            SB => {
                if let Some(p) = self.daddr(&l, 0, true) {
                    bus.write_u8(p, l.data as u8);
                }
            }
            SH => {
                if let Some(p) = self.daddr(&l, 1, true) {
                    bus.write_u16(p, l.data as u16);
                }
            }
            SW | SWC1 => {
                if let Some(p) = self.daddr(&l, 3, true) {
                    bus.write_u32(p, l.data as u32);
                }
            }
            SD | SDC1 => {
                if let Some(p) = self.daddr(&l, 7, true) {
                    bus.write_u64(p, l.data);
                }
            }
            SC => {
                if let Some(p) = self.daddr(&l, 3, true) {
                    if self.ll_bit {
                        bus.write_u32(p, l.data as u32);
                    }
                    self.wgpr(rt, self.ll_bit as u64);
                }
            }
            SCD => {
                if let Some(p) = self.daddr(&l, 7, true) {
                    if self.ll_bit {
                        bus.write_u64(p, l.data);
                    }
                    self.wgpr(rt, self.ll_bit as u64);
                }
            }
            SWL => {
                if let Some(p) = self.daddr(&l, 0, true) {
                    let base = p & !3;
                    let k = p & 3;
                    let w = l.data as u32;
                    if k == 0 {
                        bus.write_u32(base, w);
                    } else {
                        for i in k..4 {
                            bus.write_u8(base + i, (w >> (24 - 8 * (i - k))) as u8);
                        }
                    }
                }
            }
            SWR => {
                if let Some(p) = self.daddr(&l, 0, true) {
                    let base = p & !3;
                    let k = p & 3;
                    let w = l.data as u32;
                    if k == 3 {
                        bus.write_u32(base, w);
                    } else {
                        let sw = w << (8 * (3 - k));
                        for i in 0..=k {
                            bus.write_u8(base + i, (sw >> (24 - 8 * i)) as u8);
                        }
                    }
                }
            }
            SDL => {
                if let Some(p) = self.daddr(&l, 0, true) {
                    let base = p & !7;
                    let k = p & 7;
                    let d = l.data;
                    if k == 0 {
                        bus.write_u64(base, d);
                    } else {
                        for i in k..8 {
                            bus.write_u8(base + i, (d >> (56 - 8 * (i - k))) as u8);
                        }
                    }
                }
            }
            SDR => {
                if let Some(p) = self.daddr(&l, 0, true) {
                    let base = p & !7;
                    let k = p & 7;
                    let d = l.data;
                    if k == 7 {
                        bus.write_u64(base, d);
                    } else {
                        let sd = d << (8 * (7 - k));
                        for i in 0..=k {
                            bus.write_u8(base + i, (sd >> (56 - 8 * i)) as u8);
                        }
                    }
                }
            }
            CACHE => self.cache_op(&l),
            _ => {}
        }
    }

    fn cache_op(&mut self, l: &ExDc) {
        let opc = l.rt as u32;
        let va = l.vaddr;
        // Index operations use the virtual address directly.
        let indexed = opc >> 2 <= 2;
        let pa = if indexed {
            None
        } else {
            match self.translate(va, false, 1) {
                Ok((p, _)) => Some(p),
                Err(e) => {
                    self.raise_tlb(e, va, false, l.pc, l.bd);
                    return;
                }
            }
        };
        self.cache_maintenance(opc, va, pa);
    }
}
