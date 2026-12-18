//! Serial Interface and PIF: joybus command processing, EEPROM, PIF RAM.

use crate::sys::{System, EV_SI, NEVER};
use n64_common::*;

/// Delay (CPU cycles) between starting a 64-byte SI DMA and its completion
/// interrupt. Approximation of the PIF round trip.
const SI_DMA_CYCLES: u64 = 6000;

#[derive(Clone, Copy, Default)]
pub struct Port {
    pub connected: bool,
    pub buttons: u16,
    pub x: i8,
    pub y: i8,
}

pub struct Si {
    pub dram_addr: u32,
    pub busy: bool,
    pub pif_ram: [u8; 64],
    pub ports: [Port; 4],
    /// EEPROM contents: 2048 bytes; a 4 Kbit part uses the first 512.
    pub eeprom: Vec<u8>,
    /// The cartridge has a 16 Kbit EEPROM (otherwise 4 Kbit).
    pub eeprom_16k: bool,
    /// Controller Pak (32 KiB memory card) in controller 1.
    pub pak: Vec<u8>,
    /// Incremented on every EEPROM or Controller Pak write (for persisting
    /// saves).
    pub save_gen: u32,
}

/// Controller Pak size in bytes.
pub const PAK_SIZE: usize = 0x8000;

/// A freshly formatted, empty Controller Pak.
pub fn formatted_pak() -> Vec<u8> {
    let mut m = vec![0u8; PAK_SIZE];
    // Label area.
    m[0] = 0x81;
    for i in 1..32 {
        m[i] = i as u8;
    }
    // ID block: repaired, random, serial (16 bytes), device id / banks /
    // version, checksum and inverted checksum; stored four times.
    let mut id = [0u8; 32];
    id[..4].fill(0xFF);
    id[4..8].copy_from_slice(&[0x05, 0x1A, 0x5F, 0x13]);
    id[16..26].fill(0xFF);
    id[26] = 0x01; // one bank
    id[27] = 0xFF;
    let sum = id[..28].chunks_exact(2).fold(0u16, |s, w| s.wrapping_add(u16::from_be_bytes([w[0], w[1]])));
    id[28..30].copy_from_slice(&sum.to_be_bytes());
    id[30..32].copy_from_slice(&0xFFF2u16.wrapping_sub(sum).to_be_bytes());
    for o in [0x20, 0x60, 0x80, 0xC0] {
        m[o..o + 32].copy_from_slice(&id);
    }
    // Inode table and its backup: pages 5..127 free (3), checksum in byte 1.
    for t in [0x100, 0x200] {
        for p in 1..128 {
            m[t + 2 * p + 1] = 3;
        }
        m[t + 1] = m[t + 10..t + 256].iter().fold(0u8, |s, &b| s.wrapping_add(b));
    }
    m
}

/// EEPROM size in bytes of the largest (16 Kbit) part.
pub const EEPROM_MAX: usize = 2048;

impl Si {
    pub fn new() -> Self {
        let mut ports = [Port::default(); 4];
        ports[0].connected = true;
        Self { dram_addr: 0, busy: false, pif_ram: [0; 64], ports, eeprom: vec![0; EEPROM_MAX], eeprom_16k: false, pak: formatted_pak(), save_gen: 0 }
    }

    /// Addressable EEPROM bytes of the fitted part.
    fn eeprom_len(&self) -> usize {
        if self.eeprom_16k {
            EEPROM_MAX
        } else {
            512
        }
    }

    /// PIF control byte handling (byte 63 of PIF RAM). `joybus` selects whether
    /// bit 0 (run joybus commands) is honoured, which only happens for SI DMA.
    pub fn pif_control(&mut self, joybus: bool) {
        let c = self.pif_ram[63];
        // Bit 0 (joybus frame present) stays set: the PIF runs the frame on
        // every following read (see `pif_read`). libultra relies on this and
        // writes the controller-read frame only once.
        let _ = joybus;
        if c & 0x02 != 0 {
            // CIC-NUS-6105 challenge: the 30-nibble challenge in bytes
            // 0x30..0x3E is replaced by the CIC's response; the last byte
            // (including this command bit) reads back as 0.
            let mut nib = [0u8; 30];
            for i in 0..15 {
                nib[2 * i] = self.pif_ram[48 + i] >> 4;
                nib[2 * i + 1] = self.pif_ram[48 + i] & 15;
            }
            let rsp = cic_6105_response(&nib);
            for i in 0..15 {
                self.pif_ram[48 + i] = rsp[2 * i] << 4 | rsp[2 * i + 1];
            }
            self.pif_ram[63] = 0;
            return;
        }
        if c & 0x08 != 0 {
            // Terminate boot: nothing to do under HLE.
            self.pif_ram[63] &= !0x08;
        }
        if c & 0x10 != 0 {
            // ROM lockout: nothing to do under HLE.
            self.pif_ram[63] &= !0x10;
        }
        if c & 0x20 != 0 {
            self.pif_ram[63] = (self.pif_ram[63] & !0x20) | 0x80;
        }
        if c & 0x40 != 0 {
            self.pif_ram = [0; 64];
        }
    }

    /// Called before a PIF RAM -> RDRAM DMA: runs the stored joybus frame so
    /// the read returns fresh controller state.
    pub fn pif_read(&mut self) {
        if self.pif_ram[63] & 0x01 != 0 {
            self.joybus();
        }
    }

    fn joybus(&mut self) {
        let mut i = 0usize;
        let mut chan = 0usize;
        while i < 63 {
            let t = self.pif_ram[i];
            match t {
                0x00 => {
                    chan += 1;
                    i += 1;
                    continue;
                }
                0xFE => break,
                0xFD | 0xFF => {
                    i += 1;
                    continue;
                }
                _ => {}
            }
            if i + 1 >= 63 {
                break;
            }
            let tx = (t & 0x3F) as usize;
            let rx = (self.pif_ram[i + 1] & 0x3F) as usize;
            let cmd = i + 2;
            let resp = cmd + tx;
            let end = resp + rx;
            if tx == 0 || end > 63 {
                break;
            }
            self.exec(chan, i, rx, cmd, resp);
            chan += 1;
            i = end;
        }
    }

    fn exec(&mut self, chan: usize, hdr: usize, rx: usize, cmd: usize, resp: usize) {
        let c = self.pif_ram[cmd];
        let mut out = [0u8; 40];
        let n;
        match chan {
            0..=3 => {
                let p = self.ports[chan];
                if !p.connected {
                    self.pif_ram[hdr + 1] |= 0x80;
                    return;
                }
                match c {
                    0x00 | 0xFF => {
                        // Standard pad; controller 1 has a Controller Pak.
                        out[..3].copy_from_slice(&[0x05, 0x00, if chan == 0 { 0x01 } else { 0x02 }]);
                        n = 3;
                    }
                    0x01 => {
                        out[..4].copy_from_slice(&[(p.buttons >> 8) as u8, p.buttons as u8, p.x as u8, p.y as u8]);
                        n = 4;
                    }
                    0x02 if chan == 0 => {
                        // Pak read: 32 bytes at the block address (the low 5
                        // address bits are a checksum) plus the data CRC.
                        // Above the memory (probe / rumble area): zeros.
                        let a = (self.pif_ram[cmd + 1] as usize) << 8 | (self.pif_ram[(cmd + 2).min(62)] as usize & 0xE0);
                        if a < PAK_SIZE {
                            out[..32].copy_from_slice(&self.pak[a..a + 32]);
                        }
                        out[32] = crc8(&out[..32]);
                        n = 33;
                    }
                    0x03 if chan == 0 => {
                        let a = (self.pif_ram[cmd + 1] as usize) << 8 | (self.pif_ram[(cmd + 2).min(62)] as usize & 0xE0);
                        let e = (cmd + 3 + 32).min(resp);
                        let s = (cmd + 3).min(e);
                        if a < PAK_SIZE && e - s == 32 {
                            let mut d = [0u8; 32];
                            d.copy_from_slice(&self.pif_ram[s..e]);
                            // (Games rewrite unchanged data when they
                            // check the pak; that is not a new save.)
                            if self.pak[a..a + 32] != d {
                                self.pak[a..a + 32].copy_from_slice(&d);
                                self.save_gen = self.save_gen.wrapping_add(1);
                            }
                        }
                        out[0] = crc8(&self.pif_ram[s..e]);
                        n = 1;
                    }
                    0x02 => n = 33, // pak read: no pak, zeros (CRC of zeros is 0)
                    0x03 => {
                        // pak write: reply with the inverted data CRC of an absent pak
                        let e = (cmd + 3 + 32).min(resp);
                        out[0] = crc8(&self.pif_ram[(cmd + 3).min(e)..e]) ^ 0xFF;
                        n = 1;
                    }
                    _ => {
                        self.pif_ram[hdr + 1] |= 0x40;
                        return;
                    }
                }
            }
            4 => match c {
                0x00 | 0xFF => {
                    // Device type: 0x0080 = 4 Kbit, 0x00C0 = 16 Kbit EEPROM.
                    out[..3].copy_from_slice(&[0x00, if self.eeprom_16k { 0xC0 } else { 0x80 }, 0x00]);
                    n = 3;
                }
                0x04 => {
                    let b = self.pif_ram[cmd + 1] as usize * 8;
                    if b + 8 <= self.eeprom_len() {
                        out[..8].copy_from_slice(&self.eeprom[b..b + 8]);
                    }
                    n = 8;
                }
                0x05 => {
                    let b = self.pif_ram[cmd + 1] as usize * 8;
                    if b + 8 <= self.eeprom_len() && cmd + 10 <= resp {
                        let (s, e) = (cmd + 2, cmd + 10);
                        self.save_gen = self.save_gen.wrapping_add(1);
                        self.eeprom[b..b + 8].copy_from_slice(&self.pif_ram[s..e]);
                    }
                    out[0] = 0;
                    n = 1;
                }
                _ => {
                    self.pif_ram[hdr + 1] |= 0x40;
                    return;
                }
            },
            _ => {
                self.pif_ram[hdr + 1] |= 0x80;
                return;
            }
        }
        let n = n.min(rx);
        self.pif_ram[resp..resp + n].copy_from_slice(&out[..n]);
        for b in &mut self.pif_ram[resp + n..resp + rx] {
            *b = 0;
        }
    }
}

impl Default for Si {
    fn default() -> Self {
        Self::new()
    }
}

/// Joybus data CRC-8 (polynomial 0x85).
pub fn crc8(data: &[u8]) -> u8 {
    let mut crc = 0u8;
    for i in 0..=data.len() {
        for bit in (0..8).rev() {
            let tap = if crc & 0x80 != 0 { 0x85 } else { 0 };
            crc <<= 1;
            if i < data.len() && (data[i] >> bit) & 1 != 0 {
                crc |= 1;
            }
            crc ^= tap;
        }
    }
    crc
}

impl System {
    pub fn si_read(&mut self, a: u32) -> u32 {
        match (a >> 2) & 7 {
            0 => self.si.dram_addr,
            6 => self.si.busy as u32 | (self.si.busy as u32) << 1 | ((self.mi.intr & MI_INTR_SI != 0) as u32) << 12,
            _ => 0,
        }
    }

    pub fn si_write(&mut self, a: u32, v: u32) {
        self.mi.dirty = true;
        match (a >> 2) & 7 {
            0 => self.si.dram_addr = v & 0xFF_FFFF,
            1 | 4 => {
                let addr = (self.si.dram_addr & 0x7F_FFF8) as usize;
                if addr + 64 <= self.rdram.len() {
                    if (a >> 2) & 7 == 1 {
                        // PIF RAM -> RDRAM
                        self.si.pif_read();
                        self.rdram.slice_mut(addr, 64).copy_from_slice(&self.si.pif_ram);
                    } else {
                        // RDRAM -> PIF RAM, then the PIF acts on it.
                        self.si.pif_ram.copy_from_slice(self.rdram.slice(addr, 64));
                        self.si.pif_control(true);
                    }
                }
                self.si.busy = true;
                self.ev[EV_SI] = self.now + SI_DMA_CYCLES;
            }
            6 => self.mi.lower(MI_INTR_SI),
            _ => {}
        }
    }

    pub fn si_event(&mut self) {
        self.ev[EV_SI] = NEVER;
        self.si.busy = false;
        self.mi.raise(MI_INTR_SI);
    }
}

/// CIC-NUS-6105 challenge/response (PIF command bit 0x02): one response
/// nibble per challenge nibble (n64brew "PIF-NUS", X-Scale's algorithm).
pub(crate) fn cic_6105_response(chl: &[u8; 30]) -> [u8; 30] {
    const LUT0: [u8; 16] = [0x4, 0x7, 0xA, 0x7, 0xE, 0x5, 0xE, 0x1, 0xC, 0xF, 0x8, 0xF, 0x6, 0x3, 0x6, 0x9];
    const LUT1: [u8; 16] = [0x4, 0x1, 0xA, 0x7, 0xE, 0x5, 0xE, 0x1, 0xC, 0x9, 0x8, 0x5, 0x6, 0x3, 0xC, 0x9];
    let mut rsp = [0u8; 30];
    let mut key = 0xBu8;
    let mut alt = false; // using LUT1
    for i in 0..30 {
        let r = key.wrapping_add(5u8.wrapping_mul(chl[i])) & 0xF;
        rsp[i] = r;
        key = if alt { LUT1[r as usize] } else { LUT0[r as usize] };
        let sgn = (r >> 3) & 1;
        let mag = if sgn == 1 { !r } else { r } & 7;
        let mut m = if mag % 3 == 1 { sgn } else { 1 - sgn };
        if alt && (r == 0x1 || r == 0x9) {
            m = 1;
        }
        if alt && (r == 0xB || r == 0xE) {
            m = 0;
        }
        alt = m == 1;
    }
    rsp
}
