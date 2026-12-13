//! DC stage: data translation, data-cache timing and bus accesses.

use crate::cop0::*;
use crate::cp0::*;
use crate::{Cpu, ExDc};
use n64_common::Bus;

/// Address alignment mask per memory op (see `op`).
const ALIGN: [u8; 32] = {
    use op::*;
    let mut t = [0u8; 32];
    t[LH as usize] = 1;
    t[LHU as usize] = 1;
    t[SH as usize] = 1;
    let w = [LW, LWU, LL, LWC1, SW, SWC1, SC];
    let d = [LD, LLD, LDC1, SD, SDC1, SCD];
    let mut i = 0;
    while i < w.len() {
        t[w[i] as usize] = 3;
        i += 1;
    }
    i = 0;
    while i < d.len() {
        t[d[i] as usize] = 7;
        i += 1;
    }
    t
};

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
    /// Data address check + translation + watch. Returns (paddr, cached).
    #[inline]
    fn daddr(&mut self, l: &ExDc, align: u64, write: bool) -> Option<(u32, bool)> {
        let va = l.vaddr;
        if va & align != 0 {
            self.raise_tlb(TErr::AddrErr, va, write, l.pc, l.bd);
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
                Some((pa, cached))
            }
            Err(e) => {
                self.raise_tlb(e, va, write, l.pc, l.bd);
                None
            }
        }
    }

    #[inline(always)]
    pub(crate) fn dc_stage<B: Bus>(&mut self, bus: &mut B, l: ExDc) {
        use op::*;
        if l.op == CACHE {
            return self.cache_op(bus, &l);
        }
        let align = ALIGN[(l.op & 31) as usize] as u64;
        let write = l.op >= SB;
        let Some((mut p, cached)) = self.daddr(&l, align, write) else { return };
        let mut l = l;
        if self.reverse_endian() {
            // User-mode reverse endianness: the access is made at the address
            // with its low bits flipped according to the access size
            // (exceptions above still report the unmodified address).
            let x = match l.op {
                LB | LBU | SB => 7,
                LH | LHU | SH => 6,
                LW | LWU | LL | LWC1 | SW | SWC1 | SC => 4,
                LD | LLD | LDC1 | SD | SDC1 | SCD => 0,
                _ => 7, // LWL/LWR/LDL/LDR/SWL/SWR/SDL/SDR
            };
            p ^= x;
            l.vaddr ^= x as u64;
        }
        if !cached {
            return self.dc_exec(bus, l, p);
        }
        // Cached: run the access against the (now resident) D-cache line.
        let off = self.dcache_line(bus, p, l.vaddr, write) & !15;
        let mut line = [0u8; 16];
        line.copy_from_slice(&self.ddata[off..off + 16]);
        self.dc_exec(&mut LineBus { line: &mut line }, l, p);
        if write {
            self.ddata[off..off + 16].copy_from_slice(&line);
        }
    }

    /// Perform the memory operation `l` at physical address `p`.
    fn dc_exec<M: Bus>(&mut self, bus: &mut M, l: ExDc, p: u32) {
        use op::*;
        let va = l.vaddr;
        let rt = l.rt as usize;
        match l.op {
            LB => {
                {
                    let v = bus.read_u8(p) as i8 as u64;
                    self.wgpr(rt, v);
                }
            }
            LBU => {
                {
                    let v = bus.read_u8(p) as u64;
                    self.wgpr(rt, v);
                }
            }
            LH => {
                {
                    let v = bus.read_u16(p) as i16 as u64;
                    self.wgpr(rt, v);
                }
            }
            LHU => {
                {
                    let v = bus.read_u16(p) as u64;
                    self.wgpr(rt, v);
                }
            }
            LW | LL => {
                {
                    let v = bus.read_u32(p) as i32 as u64;
                    self.wgpr(rt, v);
                    if l.op == LL {
                        self.ll_bit = true;
                        self.cp0[LLADDR] = (p >> 4) as u64;
                    }
                }
            }
            LWU => {
                {
                    let v = bus.read_u32(p) as u64;
                    self.wgpr(rt, v);
                }
            }
            LD | LLD => {
                {
                    let v = bus.read_u64(p);
                    self.wgpr(rt, v);
                    if l.op == LLD {
                        self.ll_bit = true;
                        self.cp0[LLADDR] = (p >> 4) as u64;
                    }
                }
            }
            LWL => {
                {
                    let w = bus.read_u32(p & !3);
                    let sh = 8 * (va as u32 & 3);
                    let old = self.gpr[rt] as u32;
                    let v = (w << sh) | (old & !(u32::MAX << sh));
                    self.wgpr(rt, v as i32 as u64);
                }
            }
            LWR => {
                {
                    let w = bus.read_u32(p & !3);
                    let sh = 8 * (3 - (va as u32 & 3));
                    // Only a full-word merge (offset 3) sign-extends; partial
                    // merges leave bits 63:32 of rt untouched.
                    let v = if sh == 0 {
                        w as i32 as u64
                    } else {
                        let old = self.gpr[rt];
                        (w >> sh) as u64 | (old & !((u32::MAX >> sh) as u64))
                    };
                    self.wgpr(rt, v);
                }
            }
            LDL => {
                {
                    let d = bus.read_u64(p & !7);
                    let sh = 8 * (va as u32 & 7);
                    let old = self.gpr[rt];
                    let v = (d << sh) | (old & !(u64::MAX << sh));
                    self.wgpr(rt, v);
                }
            }
            LDR => {
                {
                    let d = bus.read_u64(p & !7);
                    let sh = 8 * (7 - (va as u32 & 7));
                    let old = self.gpr[rt];
                    let v = (d >> sh) | (old & !(u64::MAX >> sh));
                    self.wgpr(rt, v);
                }
            }
            LWC1 => {
                {
                    let v = bus.read_u32(p);
                    self.set_fpr_s(rt, v);
                }
            }
            LDC1 => {
                {
                    let v = bus.read_u64(p);
                    self.set_fpr_d(rt, v);
                }
            }
            SB => {
                {
                    bus.store_u8(p, l.data);
                }
            }
            SH => {
                {
                    bus.store_u16(p, l.data);
                }
            }
            SW | SWC1 => {
                {
                    bus.write_u32(p, l.data as u32);
                }
            }
            SD | SDC1 => {
                {
                    bus.write_u64(p, l.data);
                }
            }
            SC => {
                {
                    if self.ll_bit {
                        bus.write_u32(p, l.data as u32);
                    }
                    self.wgpr(rt, self.ll_bit as u64);
                }
            }
            SCD => {
                {
                    if self.ll_bit {
                        bus.write_u64(p, l.data);
                    }
                    self.wgpr(rt, self.ll_bit as u64);
                }
            }
            SWL => {
                {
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
                {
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
                {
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
                {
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
            _ => {}
        }
    }

    fn cache_op<B: Bus>(&mut self, bus: &mut B, l: &ExDc) {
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
        self.cache_maintenance(bus, opc, va, pa);
    }
}

/// One 16-byte D-cache line seen as a bus (addresses are taken modulo 16).
struct LineBus<'a> {
    line: &'a mut [u8],
}

impl LineBus<'_> {
    #[inline]
    fn get<const N: usize>(&self, a: u32) -> [u8; N] {
        let o = (a & 15) as usize;
        let mut b = [0u8; N];
        b.copy_from_slice(&self.line[o..o + N]);
        b
    }
    #[inline]
    fn put(&mut self, a: u32, b: &[u8]) {
        let o = (a & 15) as usize;
        self.line[o..o + b.len()].copy_from_slice(b);
    }
}

impl Bus for LineBus<'_> {
    fn read_u8(&mut self, a: u32) -> u8 {
        self.get::<1>(a)[0]
    }
    fn read_u16(&mut self, a: u32) -> u16 {
        u16::from_be_bytes(self.get(a))
    }
    fn read_u32(&mut self, a: u32) -> u32 {
        u32::from_be_bytes(self.get(a))
    }
    fn read_u64(&mut self, a: u32) -> u64 {
        u64::from_be_bytes(self.get(a))
    }
    fn write_u8(&mut self, a: u32, v: u8) {
        self.put(a, &[v]);
    }
    fn write_u16(&mut self, a: u32, v: u16) {
        self.put(a, &v.to_be_bytes());
    }
    fn write_u32(&mut self, a: u32, v: u32) {
        self.put(a, &v.to_be_bytes());
    }
    fn write_u64(&mut self, a: u32, v: u64) {
        self.put(a, &v.to_be_bytes());
    }
}
