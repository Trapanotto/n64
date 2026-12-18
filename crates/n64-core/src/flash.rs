//! FlashRAM cartridge save memory (1 Mbit, 128-byte pages), as driven by
//! libultra's flash library through a command register at 0x0801_0000, a
//! status word at 0x0800_0000 and PI DMA.
//!
//! The chip reports the "old" Macronix ID (0x00C2_001E): every version of
//! the library then addresses read DMAs in 16-bit units (page * 64), which
//! is what [`Flash::dma_read`] expects.

/// Size in bytes.
pub const FLASH_SIZE: usize = 0x2_0000;
const PAGE: usize = 128;
/// Silicon ID returned in ID mode (type, then maker/device).
const ID: [u32; 2] = [0x1111_8001, 0x00C2_001E];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// DMA reads return the status word.
    Status,
    /// DMA reads return the silicon ID.
    Id,
    /// DMA reads return memory.
    Read,
    /// DMA writes fill the page buffer.
    Write,
}

#[derive(Clone, Copy)]
enum Erase {
    None,
    Chip,
    /// The 128-page sector containing this page.
    Sector(usize),
}

pub struct Flash {
    pub mem: Vec<u8>,
    /// Incremented whenever `mem` changes (for persisting saves).
    pub gen: u32,
    mode: Mode,
    status: u32,
    erase: Erase,
    buf: [u8; PAGE],
}

impl Flash {
    pub fn new() -> Self {
        Self { mem: vec![0xFF; FLASH_SIZE], gen: 0, mode: Mode::Status, status: ID[0], erase: Erase::None, buf: [0xFF; PAGE] }
    }

    /// CPU read of the status word.
    pub fn read_status(&self) -> u32 {
        self.status
    }

    /// CPU write to the status address: clears the result bits.
    pub fn clear_status(&mut self) {
        self.status = ID[0];
    }

    /// CPU write to the command register.
    pub fn command(&mut self, cmd: u32) {
        match cmd >> 24 {
            0x3C => self.erase = Erase::Chip,
            0x4B => self.erase = Erase::Sector(cmd as usize & 0xFFFF),
            0x78 => {
                match std::mem::replace(&mut self.erase, Erase::None) {
                    Erase::None => {}
                    Erase::Chip => self.mem.fill(0xFF),
                    Erase::Sector(page) => {
                        let start = ((page & !0x7F) * PAGE) % FLASH_SIZE;
                        self.mem[start..start + 128 * PAGE].fill(0xFF);
                    }
                }
                self.gen = self.gen.wrapping_add(1);
                self.mode = Mode::Status;
                self.status = 0x1111_8008; // erase done
            }
            0xB4 => self.mode = Mode::Write,
            0xA5 => {
                // Program the buffered page (flash can only clear bits).
                let start = ((cmd as usize & 0xFFFF) * PAGE) % FLASH_SIZE;
                for (d, s) in self.mem[start..start + PAGE].iter_mut().zip(self.buf) {
                    *d &= s;
                }
                self.gen = self.gen.wrapping_add(1);
                self.mode = Mode::Status;
                self.status = 0x1111_8004; // program done
            }
            0xD2 => self.mode = Mode::Status,
            0xE1 => {
                self.mode = Mode::Id;
                self.status = ID[0];
            }
            0xF0 => {
                self.mode = Mode::Read;
                self.status = 0x1111_8004;
            }
            _ => {}
        }
    }

    /// Byte `i` of a cart -> RDRAM DMA that started at cart address `base`.
    pub fn dma_read(&self, base: u32, i: u32) -> u8 {
        match self.mode {
            Mode::Read => self.mem[((base as usize & 0x1_FFFF) * 2 + i as usize) % FLASH_SIZE],
            Mode::Id => (((ID[0] as u64) << 32 | ID[1] as u64) >> (56 - 8 * (i & 7))) as u8,
            _ => (((self.status as u64) << 32 | ID[1] as u64) >> (56 - 8 * (i & 7))) as u8,
        }
    }

    /// RDRAM -> cart DMA: fills the page buffer in write mode.
    pub fn dma_write(&mut self, data: &[u8]) {
        if self.mode == Mode::Write {
            let n = data.len().min(PAGE);
            self.buf[..n].copy_from_slice(&data[..n]);
        }
    }
}
