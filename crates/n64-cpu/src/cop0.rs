//! CP0: system control registers, exceptions, TLB and address translation.

use crate::cp0::*;
use crate::Cpu;

pub(crate) const ST_EXL: u64 = 1 << 1;
pub(crate) const ST_ERL: u64 = 1 << 2;
pub(crate) const ST_BEV: u64 = 1 << 22;
pub(crate) const ST_FR: u64 = 1 << 26;

pub(crate) const EXC_INT: u32 = 0;
pub(crate) const EXC_ADEL: u32 = 4;
pub(crate) const EXC_ADES: u32 = 5;
pub(crate) const EXC_SYS: u32 = 8;
pub(crate) const EXC_BP: u32 = 9;
pub(crate) const EXC_RI: u32 = 10;
pub(crate) const EXC_CPU: u32 = 11;
pub(crate) const EXC_OV: u32 = 12;
pub(crate) const EXC_TR: u32 = 13;
pub(crate) const EXC_FPE: u32 = 15;
pub(crate) const EXC_WATCH: u32 = 23;

const STATUS_MASK: u64 = 0xFF57_FFFF;
const CONFIG_MASK: u64 = 0x0F00_800F;
const ENTRYHI_MASK: u64 = 0xC000_00FF_FFFF_E0FF;
const VPN2_64: u64 = 0xC000_00FF_FFFF_E000;
const VPN2_32: u64 = 0xFFFF_E000;

/// Address translation failure kinds (also used as fetch-fault codes).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum TErr {
    AddrErr = 1,
    Miss = 2,
    Invalid = 3,
    Modified = 4,
}

impl TErr {
    #[inline]
    pub(crate) fn from_u8(v: u8) -> TErr {
        match v {
            1 => TErr::AddrErr,
            2 => TErr::Miss,
            3 => TErr::Invalid,
            _ => TErr::Modified,
        }
    }
}

/// One of the 32 joint-TLB entries.
#[derive(Clone, Copy, Debug)]
pub struct TlbEntry {
    /// PageMask (bits 24:13).
    pub mask: u64,
    /// EntryHi: R (63:62), VPN2 (39:13, bits covered by the mask cleared), ASID (7:0).
    pub hi: u64,
    /// EntryLo0/1 without the G bit.
    pub lo0: u64,
    pub lo1: u64,
    pub global: bool,
    cmp64: u64,
    cmp32: u64,
    odd: u64,
}

impl Default for TlbEntry {
    fn default() -> Self {
        Self::make(0, 0, 0, 0)
    }
}

impl TlbEntry {
    fn make(mask: u64, hi: u64, lo0: u64, lo1: u64) -> Self {
        // The TLB stores the mask as 6 bit pairs (bits 24:13); each pair is
        // taken from its upper bit.
        let upper = mask & 0x0155_4000;
        let mask = (upper | (upper >> 1)) & 0x01FF_E000;
        let global = lo0 & lo1 & 1 != 0;
        Self {
            mask,
            hi: hi & ENTRYHI_MASK & !mask,
            lo0: lo0 & 0x03FF_FFFE,
            lo1: lo1 & 0x03FF_FFFE,
            global,
            cmp64: VPN2_64 & !mask,
            cmp32: VPN2_32 & !mask,
            odd: ((mask | 0x1FFF) >> 1) + 1,
        }
    }
    #[inline]
    fn matches(&self, va: u64, asid: u64, is64: bool) -> bool {
        let m = if is64 { self.cmp64 } else { self.cmp32 };
        (va ^ self.hi) & m == 0 && (self.global || (self.hi & 0xFF) == asid)
    }
}

#[inline]
pub(crate) fn sext32(v: u64) -> u64 {
    v as u32 as i32 as i64 as u64
}

impl Cpu {
    /// Returns (ksu: 0 kernel / 1 supervisor / 2 user, 64-bit addressing).
    #[inline]
    pub(crate) fn mode(&self) -> (u32, bool) {
        let st = self.cp0[STATUS] as u32;
        let ksu = if st & 6 != 0 { 0 } else { ((st >> 3) & 3).min(2) };
        let is64 = match ksu {
            0 => st & 0x80 != 0,
            1 => st & 0x40 != 0,
            _ => st & 0x20 != 0,
        };
        (ksu, is64)
    }

    /// Status.RE in effect: reverse endianness applies in user mode only.
    #[inline]
    pub(crate) fn reverse_endian(&self) -> bool {
        self.cp0[STATUS] & (1 << 25) != 0 && self.mode().0 == 2
    }

    /// True if 64-bit integer operations are permitted in the current mode.
    #[inline]
    pub(crate) fn allow64(&self) -> bool {
        let (ksu, is64) = self.mode();
        ksu == 0 || is64
    }

    #[inline]
    pub(crate) fn cp0_usable(&self) -> bool {
        let st = self.cp0[STATUS];
        st & (1 << 28) != 0 || self.mode().0 == 0
    }

    /// Virtual → physical translation. `slot` selects the lookup accelerator
    /// (0 = fetch, 1 = data). Returns (paddr, cacheable).
    #[inline]
    pub(crate) fn translate(&mut self, va: u64, write: bool, slot: usize) -> Result<(u32, bool), TErr> {
        let st = self.cp0[STATUS];
        // Fast path: 32-bit kernel mode, kseg0 / kseg1.
        let kernel32 = st & 0x9E == 0 || (st & 0x86 != 0 && st & 0x80 == 0);
        if kernel32 && va >> 30 == 0x3_FFFF_FFFE {
            let a = va as u32;
            let cached = a < 0xA000_0000 && self.cp0[CONFIG] & 7 != 2;
            return Ok((a & 0x1FFF_FFFF, cached));
        }
        self.translate_slow(va, write, slot)
    }

    fn translate_slow(&mut self, va: u64, write: bool, slot: usize) -> Result<(u32, bool), TErr> {
        let st = self.cp0[STATUS];
        let erl = st & ST_ERL != 0;
        let (ksu, is64) = self.mode();
        if !is64 {
            if va != sext32(va) {
                return Err(TErr::AddrErr);
            }
            let a = va as u32;
            match (a >> 29, ksu) {
                (0..=3, 0) if erl => Ok((a, false)),
                (0..=3, _) => self.tlb_translate(va, write, false, slot),
                (4, 0) => Ok((a & 0x1FFF_FFFF, self.cp0[CONFIG] & 7 != 2)),
                (5, 0) => Ok((a & 0x1FFF_FFFF, false)),
                (6, 0) | (6, 1) | (7, 0) => self.tlb_translate(va, write, false, slot),
                _ => Err(TErr::AddrErr),
            }
        } else {
            match va >> 62 {
                0 => {
                    if va >= 1 << 40 {
                        Err(TErr::AddrErr)
                    } else if ksu == 0 && erl && va < 0x8000_0000 {
                        Ok((va as u32, false))
                    } else {
                        self.tlb_translate(va, write, true, slot)
                    }
                }
                1 => {
                    if ksu <= 1 && (va & 0x3FFF_FFFF_FFFF_FFFF) < 1 << 40 {
                        self.tlb_translate(va, write, true, slot)
                    } else {
                        Err(TErr::AddrErr)
                    }
                }
                2 => {
                    if ksu == 0 && (va >> 32) & 0x07FF_FFFF == 0 {
                        Ok((va as u32, (va >> 59) & 7 != 2))
                    } else {
                        Err(TErr::AddrErr)
                    }
                }
                _ => {
                    if va >= 0xFFFF_FFFF_8000_0000 {
                        let a = va as u32;
                        match (a >> 29, ksu) {
                            (4, 0) => Ok((a & 0x1FFF_FFFF, self.cp0[CONFIG] & 7 != 2)),
                            (5, 0) => Ok((a & 0x1FFF_FFFF, false)),
                            (6, 0) | (6, 1) | (7, 0) => self.tlb_translate(va, write, true, slot),
                            _ => Err(TErr::AddrErr),
                        }
                    } else if ksu == 0 && (va & 0x3FFF_FFFF_FFFF_FFFF) < 0x0000_00FF_8000_0000 {
                        self.tlb_translate(va, write, true, slot)
                    } else {
                        Err(TErr::AddrErr)
                    }
                }
            }
        }
    }

    fn tlb_translate(&mut self, va: u64, write: bool, is64: bool, slot: usize) -> Result<(u32, bool), TErr> {
        let asid = self.cp0[ENTRYHI] & 0xFF;
        let last = self.tlb_last[slot];
        let idx = if self.tlb[last].matches(va, asid, is64) {
            last
        } else {
            match (0..32).find(|&i| self.tlb[i].matches(va, asid, is64)) {
                Some(i) => {
                    self.tlb_last[slot] = i;
                    i
                }
                None => return Err(TErr::Miss),
            }
        };
        let e = &self.tlb[idx];
        let lo = if va & e.odd != 0 { e.lo1 } else { e.lo0 };
        if lo & 2 == 0 {
            return Err(TErr::Invalid);
        }
        if write && lo & 4 == 0 {
            return Err(TErr::Modified);
        }
        let off = e.odd - 1;
        let pa = ((((lo >> 6) & 0xF_FFFF) << 12) & !off) | (va & off);
        Ok((pa as u32, (lo >> 3) & 7 != 2))
    }

    /// Raise an address-error / TLB exception for `va`.
    pub(crate) fn raise_tlb(&mut self, err: TErr, va: u64, write: bool, pc: u64, bd: bool) {
        self.cp0[BADVADDR] = va;
        // Context, XContext and EntryHi.VPN2/R latch the faulting address on
        // address errors as well as on TLB exceptions.
        self.cp0[CONTEXT] = (self.cp0[CONTEXT] & 0xFFFF_FFFF_FF80_0000) | ((va >> 9) & 0x7F_FFF0);
        self.cp0[XCONTEXT] = (self.cp0[XCONTEXT] & 0xFFFF_FFFE_0000_0000)
            | ((va >> 62) << 31)
            | ((va >> 9) & 0x7FFF_FFF0);
        self.cp0[ENTRYHI] = (va & VPN2_64) | (self.cp0[ENTRYHI] & 0xFF);
        if err == TErr::AddrErr {
            self.exception(if write { EXC_ADES } else { EXC_ADEL }, pc, bd, 0, 0x180);
            return;
        }
        let code = match err {
            TErr::Modified => 1,
            _ => {
                if write {
                    3
                } else {
                    2
                }
            }
        };
        let off = if err == TErr::Miss && self.cp0[STATUS] & ST_EXL == 0 {
            if self.mode().1 {
                0x080
            } else {
                0x000
            }
        } else {
            0x180
        };
        self.exception(code, pc, bd, 0, off);
    }

    /// Enter an exception: update EPC/Cause/Status, redirect fetch and squash
    /// the younger instructions in RF and IC.
    pub(crate) fn exception(&mut self, code: u32, pc: u64, bd: bool, ce: u32, off: u64) {
        let st = self.cp0[STATUS];
        let mut cause = self.cp0[CAUSE] & !(0x7C | 0x3000_0000);
        cause |= ((code as u64) << 2) | ((ce as u64) << 28);
        let mut off = off;
        if st & ST_EXL == 0 {
            if bd {
                self.cp0[EPC] = pc.wrapping_sub(4);
                cause |= 1 << 31;
            } else {
                self.cp0[EPC] = pc;
                cause &= !(1 << 31);
            }
        } else {
            off = 0x180;
        }
        self.cp0[CAUSE] = cause;
        self.cp0[STATUS] = st | ST_EXL;
        let base = if st & ST_BEV != 0 { 0xFFFF_FFFF_BFC0_0200 } else { 0xFFFF_FFFF_8000_0000 };
        self.pc = base + off;
        self.rfex.valid = false;
        self.icrf.valid = false;
        self.pf_env = false;
    }

    /// Exception with the general vector.
    #[inline]
    pub(crate) fn exc(&mut self, code: u32, pc: u64, bd: bool) {
        self.exception(code, pc, bd, 0, 0x180);
    }

    pub(crate) fn cp0_read(&self, r: usize) -> u64 {
        match r {
            CAUSE => self.cause_with_lines(),
            COUNT => self.count() as u64,
            RANDOM => self.random(),
            7 | 21..=25 | 31 => self.cp0_latch,
            _ => self.cp0[r],
        }
    }

    pub(crate) fn cp0_write(&mut self, r: usize, v: u64) {
        self.cp0_latch = v;
        match r {
            WIRED => {
                self.cp0[r] = v & 63;
                self.set_random(31);
                return;
            }
            COUNT => return self.set_count(v as u32),
            COMPARE => {
                self.cp0[r] = v as u32 as u64;
                self.cp0[CAUSE] &= !0x8000;
                return self.update_compare_at();
            }
            _ => {}
        }
        let c = &mut self.cp0;
        match r {
            INDEX => c[r] = v & 0x8000_003F,
            ENTRYLO0 | ENTRYLO1 => c[r] = v & 0x3FFF_FFFF,
            CONTEXT => c[r] = (c[r] & 0x7F_FFF0) | (v & 0xFFFF_FFFF_FF80_0000),
            PAGEMASK => c[r] = v & 0x01FF_E000,
            ENTRYHI => c[r] = v & ENTRYHI_MASK,
            STATUS => c[r] = (c[r] & !STATUS_MASK) | (v & STATUS_MASK),
            CAUSE => c[r] = (c[r] & !0x300) | (v & 0x300),
            EPC | ERROREPC => c[r] = v,
            CONFIG => c[r] = (c[r] & !CONFIG_MASK) | (v & CONFIG_MASK),
            LLADDR => c[r] = v as u32 as u64,
            WATCHLO => c[r] = v & 0xFFFF_FFFB,
            WATCHHI => c[r] = v & 0xF,
            XCONTEXT => c[r] = (c[r] & 0x1_FFFF_FFF0) | (v & 0xFFFF_FFFE_0000_0000),
            PERR => c[r] = v & 0xFF,
            TAGLO => c[r] = v & 0x0FFF_FFC0,
            // Random, BadVAddr, PRId, CacheErr, TagHi: read-only;
            // 7, 21-25, 31: reserved (only the latch is updated).
            _ => {}
        }
    }

    /// COP0 instruction in EX.
    pub(crate) fn cop0(&mut self, inst: u32, pc: u64, bd: bool) {
        if !self.cp0_usable() {
            self.exception(EXC_CPU, pc, bd, 0, 0x180);
            return;
        }
        let rs = (inst >> 21) & 31;
        let rt = ((inst >> 16) & 31) as usize;
        let rd = ((inst >> 11) & 31) as usize;
        match rs {
            0 => {
                let v = sext32(self.cp0_read(rd));
                self.wgpr(rt, v);
            }
            1 => {
                if !self.allow64() {
                    return self.exc(EXC_RI, pc, bd);
                }
                let v = self.cp0_read(rd);
                self.wgpr(rt, v);
            }
            4 => self.cp0_write(rd, sext32(self.gpr[rt])),
            5 => {
                if !self.allow64() {
                    return self.exc(EXC_RI, pc, bd);
                }
                self.cp0_write(rd, self.gpr[rt])
            }
            16..=31 => match inst & 63 {
                0x01 => self.tlbr(),
                0x02 => self.tlbw(self.cp0[INDEX] as usize & 31),
                0x06 => self.tlbw(self.random() as usize & 31),
                0x08 => self.tlbp(),
                0x18 => self.eret(),
                // The VR4300 does not raise a Reserved Instruction exception
                // for undefined COP0 function codes: they execute as no-ops
                // (software such as n64-systemtest relies on this to probe
                // for emulator extensions).
                _ => {}
            },
            _ => self.exc(EXC_RI, pc, bd),
        }
    }

    fn tlbr(&mut self) {
        let e = self.tlb[self.cp0[INDEX] as usize & 31];
        let g = e.global as u64;
        self.cp0[PAGEMASK] = e.mask;
        self.cp0[ENTRYHI] = e.hi;
        self.cp0[ENTRYLO0] = e.lo0 | g;
        self.cp0[ENTRYLO1] = e.lo1 | g;
    }

    pub(crate) fn tlbw(&mut self, i: usize) {
        self.tlb[i] = TlbEntry::make(self.cp0[PAGEMASK], self.cp0[ENTRYHI], self.cp0[ENTRYLO0], self.cp0[ENTRYLO1]);
    }

    fn tlbp(&mut self) {
        let hi = self.cp0[ENTRYHI];
        let asid = hi & 0xFF;
        // TLBP always compares the region bits (R) as well.
        match (0..32).find(|&i| self.tlb[i].matches(hi, asid, true)) {
            Some(i) => self.cp0[INDEX] = i as u64,
            None => self.cp0[INDEX] = 0x8000_0000,
        }
    }

    fn eret(&mut self) {
        let st = self.cp0[STATUS];
        if st & ST_ERL != 0 {
            self.pc = self.cp0[ERROREPC];
            self.cp0[STATUS] = st & !ST_ERL;
        } else {
            self.pc = self.cp0[EPC];
            self.cp0[STATUS] = st & !ST_EXL;
        }
        self.ll_bit = false;
        // ERET has no delay slot: discard the instruction already fetched.
        self.icrf.valid = false;
    }
}
