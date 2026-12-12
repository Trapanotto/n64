//! Shared contracts between the emulator crates.
//!
//! THIS FILE IS THE FIXED INTERFACE. Component crates must not change it.
//!
//! Conventions used everywhere:
//! - RDRAM, SP DMEM/IMEM and cartridge ROM are byte arrays in **big-endian**
//!   order, exactly as the N64 sees them (ROMs are normalised to .z64 order).
//! - Time base: one unit = one VR4300 PClock cycle (93.75 MHz). The RSP is
//!   clocked at 62.5 MHz, i.e. 2 RSP cycles per 3 CPU cycles.

/// CPU PClock frequency in Hz (NTSC console).
pub const CPU_HZ: u64 = 93_750_000;
/// RSP clock frequency in Hz.
pub const RSP_HZ: u64 = 62_500_000;
/// RDRAM size with Expansion Pak.
pub const RDRAM_SIZE: usize = 8 * 1024 * 1024;

/// MI interrupt bits (MI_INTR / MI_MASK).
pub const MI_INTR_SP: u32 = 1 << 0;
pub const MI_INTR_SI: u32 = 1 << 1;
pub const MI_INTR_AI: u32 = 1 << 2;
pub const MI_INTR_VI: u32 = 1 << 3;
pub const MI_INTR_PI: u32 = 1 << 4;
pub const MI_INTR_DP: u32 = 1 << 5;

/// The VR4300's view of the physical address space (after TLB / segment
/// translation). Addresses are 32-bit physical addresses. Values are
/// big-endian quantities already assembled into host integers.
///
/// Implementations handle N64 bus quirks (e.g. MMIO registers are 32 bits
/// wide; open bus for unmapped regions).
pub trait Bus {
    fn read_u8(&mut self, paddr: u32) -> u8;
    fn read_u16(&mut self, paddr: u32) -> u16;
    fn read_u32(&mut self, paddr: u32) -> u32;
    fn read_u64(&mut self, paddr: u32) -> u64;
    fn write_u8(&mut self, paddr: u32, value: u8);
    fn write_u16(&mut self, paddr: u32, value: u16);
    fn write_u32(&mut self, paddr: u32, value: u32);
    fn write_u64(&mut self, paddr: u32, value: u64);
}

/// Simple flat-RAM bus for unit tests of the component crates.
pub struct TestBus {
    pub mem: Vec<u8>,
}

impl TestBus {
    pub fn new(size: usize) -> Self {
        Self { mem: vec![0; size] }
    }
    fn idx(&self, paddr: u32) -> usize {
        (paddr as usize) % self.mem.len()
    }
}

impl Bus for TestBus {
    fn read_u8(&mut self, paddr: u32) -> u8 {
        let i = self.idx(paddr);
        self.mem[i]
    }
    fn read_u16(&mut self, paddr: u32) -> u16 {
        ((self.read_u8(paddr) as u16) << 8) | self.read_u8(paddr.wrapping_add(1)) as u16
    }
    fn read_u32(&mut self, paddr: u32) -> u32 {
        ((self.read_u16(paddr) as u32) << 16) | self.read_u16(paddr.wrapping_add(2)) as u32
    }
    fn read_u64(&mut self, paddr: u32) -> u64 {
        ((self.read_u32(paddr) as u64) << 32) | self.read_u32(paddr.wrapping_add(4)) as u64
    }
    fn write_u8(&mut self, paddr: u32, value: u8) {
        let i = self.idx(paddr);
        self.mem[i] = value;
    }
    fn write_u16(&mut self, paddr: u32, value: u16) {
        self.write_u8(paddr, (value >> 8) as u8);
        self.write_u8(paddr.wrapping_add(1), value as u8);
    }
    fn write_u32(&mut self, paddr: u32, value: u32) {
        self.write_u16(paddr, (value >> 16) as u16);
        self.write_u16(paddr.wrapping_add(2), value as u16);
    }
    fn write_u64(&mut self, paddr: u32, value: u64) {
        self.write_u32(paddr, (value >> 32) as u32);
        self.write_u32(paddr.wrapping_add(4), value as u32);
    }
}
