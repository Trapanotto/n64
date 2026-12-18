//! Peripheral Interface: cartridge DMA and bus-timing registers.

use crate::sys::{System, EV_PI, NEVER};
use n64_common::*;

pub struct Pi {
    pub dram_addr: u32,
    pub cart_addr: u32,
    pub rd_len: u32,
    pub wr_len: u32,
    pub busy: bool,
    /// Cart address at which the current / last DMA started.
    pub dma_base: u32,
    /// DOM1 LAT, PWD, PGS, RLS, then DOM2 LAT, PWD, PGS, RLS.
    pub dom: [u32; 8],
    /// Value of the last CPU write to the PI bus (cartridge space). It is
    /// returned by the next CPU read from the bus while still valid.
    pub latch: u32,
    pub latched: bool,
    /// The write to the PI bus is in progress (PI_STATUS.IO_BUSY) until this
    /// time; further writes are dropped meanwhile and the latch then decays.
    pub io_busy_until: u64,
}

/// CPU cycles a single-word CPU write keeps the PI bus busy.
pub const PI_WRITE_CYCLES: u64 = 200;

/// Duration in RCP clocks of a PI DMA of `len` bytes at cart address `cart`,
/// with the domain timing registers `dom` = [LAT, PWD, PGS, RLS].
///
/// Model (same as ares, which derives it from hardware-measured traces of
/// rasky's n64_pi_dma_test): the bus transfer is split into PGS pages
/// (2^(PGS+2) bytes); each page costs an address phase of 14 + LAT + 1 clocks
/// (ALE_H/ALE_L ≥ 14 clocks per new address, n64brew), each 16-bit word
/// PWD + 1 + RLS + 1 clocks, and each full 128-byte buffer 28 clocks
/// (partial buffers 1 clock per byte) for the RDRAM write.
///
/// OoT's rspboot checks how many iterations IPL3's RSP semaphore loop ran
/// during IPL3's 1 MiB PI DMA (a ±0.5% window), so this must be close to
/// the hardware.
pub fn pi_dma_rcp_cycles(dom: &[u32], cart: u32, len: u64) -> u64 {
    let (lat, pwd, pgs, rls) = (dom[0] as u64, dom[1] as u64, dom[2] as u64, dom[3] as u64);
    let len = ((len.max(1) - 1) | 1) + 1;
    let shift = pgs + 2;
    let page = 1u64 << shift;
    let mask = page - 1;
    let first = cart as u64;
    let last = first + len - 2;
    let (fp, lp) = (first >> shift, last >> shift);
    let pages = lp - fp + 1;
    let (mut buffers, mut partial) = (0u64, 0u64);
    if fp == lp {
        if len == 128 {
            buffers = 1;
        } else {
            partial = len;
        }
    } else {
        if first & mask == 0 {
            buffers += 1;
        } else {
            partial += page - (first & mask);
        }
        if (last + 2) & mask == 0 {
            buffers += 1;
        } else {
            partial += (last & mask) + 2;
        }
        if fp + 1 < lp {
            buffers += (pages - 2) * page / 128;
        }
    }
    (14 + lat + 1) * pages + (pwd + 1 + rls + 1) * len / 2 + buffers * 28 + partial
}

impl Pi {
    pub fn new() -> Self {
        Self {
            dram_addr: 0,
            cart_addr: 0,
            rd_len: 0,
            wr_len: 0,
            busy: false,
            dma_base: 0,
            dom: [0; 8],
            latch: 0,
            latched: false,
            io_busy_until: 0,
        }
    }
}

impl Default for Pi {
    fn default() -> Self {
        Self::new()
    }
}

impl System {
    /// A CPU write to the PI bus is still in flight.
    pub fn pi_io_busy(&self) -> bool {
        self.pi.latched && self.now < self.pi.io_busy_until
    }

    /// CPU write to cartridge space (other than the ISViewer window): the
    /// first write while the bus is idle is latched; writes while the bus is
    /// busy (another write or a DMA in progress) are dropped.
    pub fn pi_bus_write(&mut self, v: u32) {
        if self.pi.busy || self.pi_io_busy() {
            return;
        }
        self.pi.latch = v;
        self.pi.latched = true;
        self.pi.io_busy_until = self.now + PI_WRITE_CYCLES;
    }

    /// CPU read from cartridge space: returns the latched write value if it
    /// is still pending (and consumes it), otherwise `None`.
    pub fn pi_bus_take_latch(&mut self) -> Option<u32> {
        let live = self.pi_io_busy();
        let latched = self.pi.latched;
        self.pi.latched = false;
        if latched && live {
            Some(self.pi.latch)
        } else {
            None
        }
    }

    pub fn pi_read(&mut self, a: u32) -> u32 {
        let pi = &self.pi;
        match (a >> 2) & 0xF {
            0 => pi.dram_addr,
            1 => pi.cart_addr,
            2 => pi.rd_len,
            3 => pi.wr_len,
            4 => {
                let io_busy = pi.busy || self.pi_io_busy();
                pi.busy as u32 | (io_busy as u32) << 1 | ((self.mi.intr & MI_INTR_PI != 0) as u32) << 3
            }
            i @ 5..=12 => pi.dom[(i - 5) as usize],
            _ => 0,
        }
    }

    pub fn pi_write(&mut self, a: u32, v: u32) {
        self.mi.dirty = true;
        let i = (a >> 2) & 0xF;
        match i {
            0 => self.pi.dram_addr = v & 0xFF_FFFE,
            1 => self.pi.cart_addr = v & !1,
            2 => {
                self.pi.rd_len = v & 0xFF_FFFF;
                self.pi_dma(false);
            }
            3 => {
                self.pi.wr_len = v & 0xFF_FFFF;
                self.pi_dma(true);
            }
            4 => {
                if v & 1 != 0 {
                    self.pi.busy = false;
                    self.ev[EV_PI] = NEVER;
                }
                if v & 2 != 0 {
                    self.mi.lower(MI_INTR_PI);
                }
            }
            5 => self.pi.dom[0] = v & 0xFF,
            6 => self.pi.dom[1] = v & 0xFF,
            7 => self.pi.dom[2] = v & 0xF,
            8 => self.pi.dom[3] = v & 3,
            9 => self.pi.dom[4] = v & 0xFF,
            10 => self.pi.dom[5] = v & 0xFF,
            11 => self.pi.dom[6] = v & 0xF,
            12 => self.pi.dom[7] = v & 3,
            _ => {}
        }
    }

    /// Byte from the cartridge bus (PI DMA source).
    fn cart_byte(&self, addr: u32) -> u8 {
        match addr {
            0x1000_0000..=0x1FBF_FFFF => {
                let off = (addr - 0x1000_0000) as usize;
                match self.cart.rom.get(off) {
                    Some(&b) => b,
                    None => (crate::sys::open_bus(addr & !3) >> (24 - 8 * (addr & 3))) as u8,
                }
            }
            0x0800_0000..=0x0FFF_FFFF if self.has_flash => {
                self.flash.dma_read(self.pi.dma_base, addr.wrapping_sub(self.pi.dma_base))
            }
            0x0800_0000..=0x0FFF_FFFF => self.sram[(addr & 0x7FFF) as usize],
            _ => 0,
        }
    }

    /// Start a DMA. `to_rdram`: cart -> RDRAM (write to PI_WR_LEN); otherwise
    /// RDRAM -> cart (PI_RD_LEN; only SRAM is writable, ROM writes are dropped).
    ///
    /// Data moves instantly at start; only the completion (busy bit + MI PI
    /// interrupt) is delayed, by [`pi_dma_rcp_cycles`] RCP clocks (* 3 / 2
    /// CPU cycles).
    /// Alignment quirks (first-block shortening for unaligned DRAM addresses)
    /// are not modelled; odd lengths are copied exactly and the post-DMA
    /// addresses are rounded up.
    fn pi_dma(&mut self, to_rdram: bool) {
        let len = if to_rdram { self.pi.wr_len } else { self.pi.rd_len } as usize + 1;
        let dram = self.pi.dram_addr as usize;
        let cart = self.pi.cart_addr;
        self.pi.dma_base = cart;
        if to_rdram {
            self.pi_dma_to_rdram(len);
        } else if (0x0800_0000..0x1000_0000).contains(&cart) {
            let n = len.min(self.rdram.len().saturating_sub(dram));
            let src = self.rdram.slice(dram.min(self.rdram.len()), n);
            if self.has_flash {
                self.flash.dma_write(src);
            } else {
            for (i, &b) in src.iter().enumerate() {
                self.sram[((cart as usize) + i) & 0x7FFF] = b;
            }
            self.sram_gen = self.sram_gen.wrapping_add(1);
            }
        }
        if !to_rdram {
            let rounded = ((len + 1) & !1) as u32;
            self.pi.dram_addr = (self.pi.dram_addr + ((rounded + 7) & !7)) & 0xFF_FFFE;
            self.pi.cart_addr = cart.wrapping_add(rounded);
            self.pi.rd_len = 0x7F;
            self.pi.wr_len = 0x7F;
        }
        let d = if cart >= 0x1000_0000 { 0 } else { 4 };
        let rcp = pi_dma_rcp_cycles(&self.pi.dom[d..d + 4], cart, len as u64);
        self.pi.busy = true;
        self.ev[EV_PI] = self.now + (rcp * 3 / 2).max(1);
    }

    /// Cart -> RDRAM DMA as performed by the PI: the transfer is split into
    /// blocks of at most 128 bytes that never cross a 2 KiB RDRAM row; the
    /// cart is read in 16-bit units. Quirks of a misaligned RDRAM address:
    /// the first block is shortened by the misalignment, and its last
    /// `misalign` bytes are dropped; after a block that ended within 8 bytes
    /// of a row end the next block is shortened the same way. Every block
    /// leaves the DRAM address rounded up to 8 bytes.
    fn pi_dma_to_rdram(&mut self, len: usize) {
        let mut length = len as i64;
        let mut dram = self.pi.dram_addr;
        let mut cart = self.pi.cart_addr;
        let mut first = true;
        let mut max_block = 128i64;
        let mut buf = [0u8; 128];
        while length > 0 {
            let misalign = (dram & 7) as i64;
            let dist_end_of_row = 0x800 - (dram & 0x7FF) as i64;
            let block_len = (max_block - misalign).min(dist_end_of_row);
            let cur_len = length.min(block_len);
            let mut i = 0;
            while i < cur_len {
                buf[i as usize] = self.cart_byte(cart);
                buf[i as usize + 1] = self.cart_byte(cart.wrapping_add(1));
                cart = cart.wrapping_add(2);
                length -= 2;
                i += 2;
            }
            let n = (cur_len - misalign).max(0);
            // Short first blocks are written byte by byte, others in 16-bit units.
            let n = if first && cur_len < 127 - misalign { n } else { (n + 1) & !1 };
            let (d0, n) = (dram as usize, n as usize);
            let m = n.min(self.rdram.len().saturating_sub(d0));
            if m > 0 {
                self.rdram.slice_mut(d0, m).copy_from_slice(&buf[..m]);
            }
            dram += n as u32;
            dram = (dram + 7) & !7;
            self.pi.wr_len = if cur_len <= 8 { (127 - misalign) as u32 } else { 127 };
            max_block = if dist_end_of_row < 8 { 128 - misalign } else { 128 };
            first = false;
        }
        self.pi.dram_addr = dram & 0xFF_FFFE;
        self.pi.cart_addr = cart;
        self.pi.rd_len = 0x7F;
    }

    pub fn pi_event(&mut self) {
        self.ev[EV_PI] = NEVER;
        self.pi.busy = false;
        self.mi.raise(MI_INTR_PI);
    }
}

#[cfg(test)]
mod tests {
    use super::pi_dma_rcp_cycles;

    #[test]
    fn pi_dma_duration() {
        // Retail ROM timings: LAT 0x40, PWD 0x12, PGS 7 (512-byte pages), RLS 3.
        let dom = [0x40, 0x12, 7, 3];
        // One 128-byte buffer: address phase + 64 words + 1 buffer.
        assert_eq!(pi_dma_rcp_cycles(&dom, 0x1000_1000, 128), 79 + 64 * 23 + 28);
        // IPL3's 1 MiB boot load.
        // (As in ares, the full first and last pages count one buffer each.)
        assert_eq!(pi_dma_rcp_cycles(&dom, 0x1000_1000, 0x10_0000), 2048 * (79 + 256 * 23) + (2 + 2046 * 4) * 28);
        // Small transfer within a page: partial bytes cost 1 clock each.
        assert_eq!(pi_dma_rcp_cycles(&dom, 0x1000_1000, 8), 79 + 4 * 23 + 8);
        // Unaligned transfer crossing one page boundary.
        assert_eq!(pi_dma_rcp_cycles(&dom, 0x1000_11F0, 0x20), 2 * 79 + 16 * 23 + 0x20);
    }
}
