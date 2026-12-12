//! Timing-only cache model.
//!
//! The 16 KiB instruction cache (512 × 32-byte lines) and 8 KiB data cache
//! (512 × 16-byte lines) are direct-mapped, virtually indexed and physically
//! tagged. Only the tags / valid / dirty bits are modelled: they decide the
//! miss penalties (and the CACHE instruction manipulates them), but data is
//! always read from / written to the bus directly. Software that relies on
//! *stale* cache contents (incoherent DMA without writeback/invalidate) will
//! therefore see coherent memory.
//!
//! TODO: model cache data (write-back D-cache contents, I-cache contents) for
//! exact coherency behaviour.

use crate::cp0::TAGLO;
use crate::Cpu;

/// PClocks charged for an instruction-cache line fill (8 words from RDRAM).
pub const ICACHE_FILL_PENALTY: u32 = 48;
/// PClocks charged for a data-cache line fill (4 words from RDRAM).
pub const DCACHE_FILL_PENALTY: u32 = 40;
/// Additional PClocks when a dirty data-cache line must be written back.
pub const DCACHE_WRITEBACK_PENALTY: u32 = 40;

const VALID: u32 = 1;
const DIRTY: u32 = 2;

impl Cpu {
    #[inline]
    pub(crate) fn icache_fetch(&mut self, paddr: u32, vaddr: u64) {
        let idx = ((vaddr >> 5) & 511) as usize;
        let tag = (paddr & !0xFFF) | VALID;
        if self.itag[idx] != tag {
            self.itag[idx] = tag;
            self.stall += ICACHE_FILL_PENALTY;
        }
    }

    #[inline]
    pub(crate) fn dcache_access(&mut self, paddr: u32, vaddr: u64, write: bool) {
        let idx = ((vaddr >> 4) & 511) as usize;
        let mut line = self.dtag[idx];
        let tag = paddr & !0xFFF;
        if line & VALID == 0 || line & !0xFFF != tag {
            if line & (VALID | DIRTY) == VALID | DIRTY {
                self.stall += DCACHE_WRITEBACK_PENALTY;
            }
            self.stall += DCACHE_FILL_PENALTY;
            line = tag | VALID;
        }
        if write {
            line |= DIRTY;
        }
        self.dtag[idx] = line;
    }

    /// CACHE instruction. `pa` is the translated address for Hit ops.
    pub(crate) fn cache_maintenance(&mut self, opc: u32, va: u64, pa: Option<u32>) {
        let which = opc & 3;
        let kind = opc >> 2;
        if which == 0 {
            let idx = ((va >> 5) & 511) as usize;
            let line = self.itag[idx];
            let hit = |p: u32| line & VALID != 0 && line & !0xFFF == p & !0xFFF;
            match kind {
                0 => self.itag[idx] &= !VALID,
                1 => {
                    // Index Load Tag: PTagLo (27:8) <- tag, PState (7:6).
                    let st = if line & VALID != 0 { 0xC0 } else { 0 };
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
                        self.itag[idx] = (p & !0xFFF) | VALID;
                        self.stall += ICACHE_FILL_PENALTY;
                    }
                }
                _ => {}
            }
        } else if which == 1 {
            let idx = ((va >> 4) & 511) as usize;
            let line = self.dtag[idx];
            let dirty = line & (VALID | DIRTY) == VALID | DIRTY;
            let hit = |p: u32| line & VALID != 0 && line & !0xFFF == p & !0xFFF;
            match kind {
                0 => {
                    if dirty {
                        self.stall += DCACHE_WRITEBACK_PENALTY;
                    }
                    self.dtag[idx] = line & !(VALID | DIRTY);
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
                    if let Some(p) = pa {
                        if dirty && !hit(p) {
                            self.stall += DCACHE_WRITEBACK_PENALTY;
                        }
                        self.dtag[idx] = (p & !0xFFF) | VALID | DIRTY;
                    }
                }
                4 => {
                    if let Some(p) = pa {
                        if hit(p) {
                            self.dtag[idx] = line & !(VALID | DIRTY);
                        }
                    }
                }
                5 => {
                    if let Some(p) = pa {
                        if hit(p) {
                            if dirty {
                                self.stall += DCACHE_WRITEBACK_PENALTY;
                            }
                            self.dtag[idx] = line & !(VALID | DIRTY);
                        }
                    }
                }
                6 => {
                    if let Some(p) = pa {
                        if hit(p) && dirty {
                            self.stall += DCACHE_WRITEBACK_PENALTY;
                            self.dtag[idx] = line & !DIRTY;
                        }
                    }
                }
                _ => {}
            }
        }
    }
}
