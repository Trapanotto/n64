//! Instruction and data caches.
//!
//! The 16 KiB instruction cache (512 × 32-byte lines) and 8 KiB data cache
//! (512 × 16-byte lines) are direct-mapped, virtually indexed and physically
//! tagged. Both hold real data: cached instruction fetches are served from
//! the I-cache, and the D-cache is write-back / write-allocate, so software
//! that skips writeback/invalidate around DMA or self-modifying code sees
//! stale data exactly as on hardware.
//!
//! Tag format (`itag` / `dtag`): physical address bits 31:12 | DIRTY | VALID.

use crate::cp0::TAGLO;
use crate::Cpu;
use n64_common::Bus;

/// PClocks charged for an instruction-cache line fill (8 words from RDRAM).
pub const ICACHE_FILL_PENALTY: u32 = 48;
/// PClocks charged for a data-cache line fill (4 words from RDRAM).
pub const DCACHE_FILL_PENALTY: u32 = 40;
/// Additional PClocks when a dirty data-cache line must be written back.
pub const DCACHE_WRITEBACK_PENALTY: u32 = 40;

pub(crate) const VALID: u32 = 1;
pub(crate) const DIRTY: u32 = 2;

pub(crate) const ICACHE_WORDS: usize = 512 * 8;
pub(crate) const DCACHE_BYTES: usize = 512 * 16;

#[inline]
pub(crate) fn tag_hit(line: u32, p: u32) -> bool {
    line & VALID != 0 && line & !0xFFF == p & !0xFFF
}

impl Cpu {
    /// Cached instruction fetch: returns the instruction word, filling the
    /// line from the bus on a miss.
    #[inline(always)]
    pub(crate) fn icache_fetch<B: Bus>(&mut self, bus: &mut B, paddr: u32, vaddr: u64) -> u32 {
        let idx = ((vaddr >> 5) & 511) as usize;
        if !tag_hit(self.itag[idx], paddr) {
            self.icache_fill(bus, idx, paddr);
            self.stall += ICACHE_FILL_PENALTY;
        }
        self.idata[idx * 8 + ((paddr >> 2) & 7) as usize]
    }

    pub(crate) fn icache_fill<B: Bus>(&mut self, bus: &mut B, idx: usize, paddr: u32) {
        let base = paddr & !31;
        for i in 0..8 {
            self.idata[idx * 8 + i] = bus.read_u32(base + 4 * i as u32);
        }
        self.itag[idx] = (paddr & !0xFFF) | VALID;
        self.dec[idx * 8..idx * 8 + 8].fill(crate::perf::Dec::UNDECODED);
        self.pf_env = false;
    }

    /// Physical address of the line currently held in a D-cache slot.
    #[inline]
    fn dline_paddr(&self, idx: usize) -> u32 {
        (self.dtag[idx] & !0xFFF) | ((idx as u32) << 4 & 0xFF0)
    }

    fn dcache_writeback<B: Bus>(&mut self, bus: &mut B, idx: usize) {
        let base = self.dline_paddr(idx);
        for i in 0..4 {
            let o = idx * 16 + i * 4;
            let w = u32::from_be_bytes([self.ddata[o], self.ddata[o + 1], self.ddata[o + 2], self.ddata[o + 3]]);
            bus.write_u32(base + 4 * i as u32, w);
        }
        self.dtag[idx] &= !DIRTY;
    }

    /// Make the line for (`paddr`, `vaddr`) resident (writing back a dirty
    /// victim and filling from the bus on a miss). Returns the byte offset of
    /// `paddr` in `ddata`.
    #[inline]
    pub(crate) fn dcache_line<B: Bus>(&mut self, bus: &mut B, paddr: u32, vaddr: u64, write: bool) -> usize {
        let idx = ((vaddr >> 4) & 511) as usize;
        let line = self.dtag[idx];
        if !tag_hit(line, paddr) {
            if line & (VALID | DIRTY) == VALID | DIRTY {
                self.dcache_writeback(bus, idx);
                self.stall += DCACHE_WRITEBACK_PENALTY;
            }
            let base = paddr & !15;
            for i in 0..4 {
                let w = bus.read_u32(base + 4 * i as u32);
                self.ddata[idx * 16 + i * 4..idx * 16 + i * 4 + 4].copy_from_slice(&w.to_be_bytes());
            }
            self.dtag[idx] = (paddr & !0xFFF) | VALID;
            self.stall += DCACHE_FILL_PENALTY;
        }
        if write {
            self.dtag[idx] |= DIRTY;
        }
        idx * 16 + (paddr & 15) as usize
    }

    /// CACHE instruction. `pa` is the translated address for Hit ops.
    pub(crate) fn cache_maintenance<B: Bus>(&mut self, bus: &mut B, opc: u32, va: u64, pa: Option<u32>) {
        let which = opc & 3;
        let kind = opc >> 2;
        if which == 0 {
            let idx = ((va >> 5) & 511) as usize;
            let line = self.itag[idx];
            let hit = |p: u32| tag_hit(line, p);
            match kind {
                0 => self.itag[idx] &= !VALID,
                1 => {
                    // Index Load Tag: PTagLo (27:8) <- tag, PState (7:6) = valid ? 10 : 00.
                    let st = if line & VALID != 0 { 0x80 } else { 0 };
                    self.cp0[TAGLO] = (((line >> 12) << 8) | st) as u64;
                }
                2 => {
                    let t = self.cp0[TAGLO] as u32;
                    let v = if t & 0x80 != 0 { VALID } else { 0 };
                    self.itag[idx] = (((t >> 8) & 0xF_FFFF) << 12) | v;
                }
                4 => {
                    if let Some(p) = pa {
                        if hit(p) {
                            self.itag[idx] &= !VALID;
                        }
                    }
                }
                5 => {
                    if let Some(p) = pa {
                        self.icache_fill(bus, idx, p);
                        self.stall += ICACHE_FILL_PENALTY;
                    }
                }
                6 => {
                    // Hit Write Back: store the line's contents to memory.
                    if let Some(p) = pa {
                        if hit(p) {
                            let base = (line & !0xFFF) | ((idx as u32) << 5 & 0xFE0);
                            for i in 0..8 {
                                bus.write_u32(base + 4 * i as u32, self.idata[idx * 8 + i]);
                            }
                        }
                    }
                }
                _ => {}
            }
        } else if which == 1 {
            let idx = ((va >> 4) & 511) as usize;
            let line = self.dtag[idx];
            let dirty = line & (VALID | DIRTY) == VALID | DIRTY;
            let hit = |p: u32| tag_hit(line, p);
            match kind {
                0 => {
                    if dirty {
                        self.dcache_writeback(bus, idx);
                        self.stall += DCACHE_WRITEBACK_PENALTY;
                    }
                    self.dtag[idx] &= !(VALID | DIRTY);
                }
                1 => {
                    let mut st = 0;
                    if line & VALID != 0 {
                        st |= 0x80;
                    }
                    if line & DIRTY != 0 {
                        st |= 0x40;
                    }
                    self.cp0[TAGLO] = (((line >> 12) << 8) | st) as u64;
                }
                2 => {
                    let t = self.cp0[TAGLO] as u32;
                    let mut v = 0;
                    if t & 0x80 != 0 {
                        v |= VALID;
                    }
                    if t & 0x40 != 0 {
                        v |= DIRTY;
                    }
                    self.dtag[idx] = (((t >> 8) & 0xF_FFFF) << 12) | v;
                }
                3 => {
                    // Create Dirty Exclusive: claim the line without a fill.
                    if let Some(p) = pa {
                        if dirty && !hit(p) {
                            self.dcache_writeback(bus, idx);
                            self.stall += DCACHE_WRITEBACK_PENALTY;
                        }
                        self.dtag[idx] = (p & !0xFFF) | VALID | DIRTY;
                    }
                }
                4 => {
                    if let Some(p) = pa {
                        if hit(p) {
                            self.dtag[idx] &= !(VALID | DIRTY);
                        }
                    }
                }
                5 => {
                    if let Some(p) = pa {
                        if hit(p) {
                            if dirty {
                                self.dcache_writeback(bus, idx);
                                self.stall += DCACHE_WRITEBACK_PENALTY;
                            }
                            self.dtag[idx] &= !(VALID | DIRTY);
                        }
                    }
                }
                6 => {
                    if let Some(p) = pa {
                        if hit(p) && dirty {
                            self.dcache_writeback(bus, idx);
                            self.stall += DCACHE_WRITEBACK_PENALTY;
                        }
                    }
                }
                _ => {}
            }
        }
    }
}
