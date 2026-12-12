//! Peripheral Interface: cartridge DMA and bus-timing registers.

use crate::sys::{System, EV_PI, NEVER};
use n64_common::*;

pub struct Pi {
    pub dram_addr: u32,
    pub cart_addr: u32,
    pub rd_len: u32,
    pub wr_len: u32,
    pub busy: bool,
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

impl Pi {
    pub fn new() -> Self {
        Self {
            dram_addr: 0,
            cart_addr: 0,
            rd_len: 0,
            wr_len: 0,
            busy: false,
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
            0x0800_0000..=0x0FFF_FFFF => self.sram[(addr & 0x7FFF) as usize],
            _ => 0,
        }
    }

    /// Start a DMA. `to_rdram`: cart -> RDRAM (write to PI_WR_LEN); otherwise
    /// RDRAM -> cart (PI_RD_LEN; only SRAM is writable, ROM writes are dropped).
    ///
    /// Data moves instantly at start; only the completion (busy bit + MI PI
    /// interrupt) is delayed. Duration in CPU cycles, from the domain timing
    /// registers: (LAT + 2 + (len / 2) * (PWD + RLS + 2)) RCP clocks * 3 / 2
    /// (about 5-6 MB/s at the default timings). PGS page bursts are ignored.
    /// Alignment quirks (first-block shortening for unaligned DRAM addresses)
    /// are not modelled; odd lengths are copied exactly and the post-DMA
    /// addresses are rounded up.
    fn pi_dma(&mut self, to_rdram: bool) {
        let len = if to_rdram { self.pi.wr_len } else { self.pi.rd_len } as usize + 1;
        let dram = self.pi.dram_addr as usize;
        let cart = self.pi.cart_addr;
        if to_rdram {
            self.pi_dma_to_rdram(len);
        } else if (0x0800_0000..0x1000_0000).contains(&cart) {
            for i in 0..len {
                if let Some(&b) = self.rdram.get(dram + i) {
                    self.sram[((cart as usize) + i) & 0x7FFF] = b;
                }
            }
        } // TODO: FlashRAM writes
        if !to_rdram {
            let rounded = ((len + 1) & !1) as u32;
            self.pi.dram_addr = (self.pi.dram_addr + ((rounded + 7) & !7)) & 0xFF_FFFE;
            self.pi.cart_addr = cart.wrapping_add(rounded);
            self.pi.rd_len = 0x7F;
            self.pi.wr_len = 0x7F;
        }
        let d = if cart >= 0x1000_0000 { 0 } else { 4 };
        let (lat, pwd, rls) = (self.pi.dom[d] as u64, self.pi.dom[d + 1] as u64, self.pi.dom[d + 3] as u64);
        let rcp = lat + 2 + (len as u64 / 2) * (pwd + rls + 2);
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
            for k in 0..n as usize {
                if let Some(d) = self.rdram.get_mut(dram as usize) {
                    *d = buf[k];
                }
                dram += 1;
            }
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
