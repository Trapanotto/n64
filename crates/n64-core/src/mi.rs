//! MIPS Interface: interrupt controller and mode register.

use crate::sys::System;
use n64_common::*;

pub struct Mi {
    pub intr: u32,
    pub mask: u32,
    /// Set whenever something happened that needs the machine to re-evaluate
    /// IRQ lines / events / pending RDP work (checked once per CPU cycle).
    pub dirty: bool,
    pub(crate) init_len: u32,
    /// Repeat ("init") mode: the next RDRAM write is repeated over init_len + 1 bytes.
    pub(crate) init_mode: bool,
    ebus: bool,
    rdram_reg_mode: bool,
}

impl Mi {
    pub fn new() -> Self {
        Self { intr: 0, mask: 0, dirty: false, init_len: 0, init_mode: false, ebus: false, rdram_reg_mode: false }
    }
    pub fn raise(&mut self, bit: u32) {
        self.intr |= bit;
        self.dirty = true;
    }
    pub fn lower(&mut self, bit: u32) {
        self.intr &= !bit;
        self.dirty = true;
    }
}

impl Default for Mi {
    fn default() -> Self {
        Self::new()
    }
}

impl System {
    pub fn mi_read(&mut self, a: u32) -> u32 {
        let mi = &self.mi;
        match (a >> 2) & 3 {
            0 => mi.init_len | (mi.init_mode as u32) << 7 | (mi.ebus as u32) << 8 | (mi.rdram_reg_mode as u32) << 9,
            1 => 0x0202_0102,
            2 => mi.intr,
            _ => mi.mask,
        }
    }

    pub fn mi_write(&mut self, a: u32, v: u32) {
        let mi = &mut self.mi;
        mi.dirty = true;
        match (a >> 2) & 3 {
            0 => {
                mi.init_len = v & 0x7F;
                if v & (1 << 7) != 0 {
                    mi.init_mode = false;
                }
                if v & (1 << 8) != 0 {
                    mi.init_mode = true;
                }
                if v & (1 << 9) != 0 {
                    mi.ebus = false;
                }
                if v & (1 << 10) != 0 {
                    mi.ebus = true;
                }
                if v & (1 << 11) != 0 {
                    mi.intr &= !MI_INTR_DP;
                }
                if v & (1 << 12) != 0 {
                    mi.rdram_reg_mode = false;
                }
                if v & (1 << 13) != 0 {
                    mi.rdram_reg_mode = true;
                }
            }
            3 => {
                for bit in 0..6 {
                    if v & (1 << (bit * 2)) != 0 {
                        mi.mask &= !(1 << bit);
                    }
                    if v & (2 << (bit * 2)) != 0 {
                        mi.mask |= 1 << bit;
                    }
                }
            }
            _ => {}
        }
    }
}
