//! Cartridge image handling: byte-order normalisation and CIC detection.

/// CIC (copy-protection chip) variants that matter for the HLE boot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cic {
    C6101,
    /// Also used for 7101/7102 and for unknown IPL3s (including homebrew).
    C6102,
    C6103,
    C6105,
    C6106,
}

impl Cic {
    /// Seed byte the PIF hands to IPL3 (s6 and PIF RAM 0x25).
    pub fn seed(self) -> u32 {
        match self {
            Cic::C6101 | Cic::C6102 => 0x3F,
            Cic::C6103 => 0x78,
            Cic::C6105 => 0x91,
            Cic::C6106 => 0x85,
        }
    }
}

pub struct Cartridge {
    /// Big-endian (.z64) image.
    pub rom: Vec<u8>,
    pub cic: Cic,
}

/// Convert a .v64 (byte-swapped) or .n64 (word-swapped) image to .z64 order in place.
/// Images with an unrecognised magic are left untouched (assumed .z64).
pub fn normalise_rom(rom: &mut [u8]) {
    if rom.len() < 4 {
        return;
    }
    match [rom[0], rom[1], rom[2], rom[3]] {
        [0x37, 0x80, 0x40, 0x12] => rom.chunks_exact_mut(2).for_each(|c| c.swap(0, 1)),
        [0x40, 0x12, 0x37, 0x80] => rom.chunks_exact_mut(4).for_each(|c| c.reverse()),
        _ => {}
    }
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
        }
    }
    !crc
}

/// Detect the CIC from the CRC32 of the IPL3 area (ROM bytes 0x40..0x1000).
pub fn detect_cic(rom: &[u8]) -> Cic {
    if rom.len() < 0x1000 {
        return Cic::C6102;
    }
    match crc32(&rom[0x40..0x1000]) {
        0x6170_A4A1 => Cic::C6101,
        0x90BB_6CB5 => Cic::C6102,
        0x0B05_0EE0 => Cic::C6103,
        0x98BC_2C86 => Cic::C6105,
        0xACC8_580A => Cic::C6106,
        _ => Cic::C6102,
    }
}

impl Cartridge {
    pub fn new(mut rom: Vec<u8>) -> Result<Self, String> {
        if rom.len() < 0x1000 {
            return Err("ROM too small".into());
        }
        normalise_rom(&mut rom);
        let cic = detect_cic(&rom);
        Ok(Self { rom, cic })
    }
}
