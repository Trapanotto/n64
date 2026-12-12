//! System integration: bus / memory map, MI, VI, AI, PI, SI + PIF, RI,
//! cartridge, event timing, and the top-level [`N64`] machine.
//!
//! Time base: one unit = one CPU PClock cycle (93.75 MHz). The RSP runs two
//! cycles per three CPU cycles. Devices are driven by a tiny event scheduler
//! (`System::ev`); the hot loop only compares against the next event time and
//! a `dirty` flag that MMIO accesses set when something needs re-evaluation.

mod ai;
mod boot;
mod cart;
mod mi;
mod pi;
mod si;
mod sys;
mod vi;

pub use cart::{detect_cic, normalise_rom, Cartridge, Cic};

use n64_cpu::Cpu;
use sys::System;

/// Controller button bits for [`N64::set_controller`] (standard N64 layout).
pub mod buttons {
    pub const A: u16 = 0x8000;
    pub const B: u16 = 0x4000;
    pub const Z: u16 = 0x2000;
    pub const START: u16 = 0x1000;
    pub const D_UP: u16 = 0x0800;
    pub const D_DOWN: u16 = 0x0400;
    pub const D_LEFT: u16 = 0x0200;
    pub const D_RIGHT: u16 = 0x0100;
    pub const L: u16 = 0x0020;
    pub const R: u16 = 0x0010;
    pub const C_UP: u16 = 0x0008;
    pub const C_DOWN: u16 = 0x0004;
    pub const C_LEFT: u16 = 0x0002;
    pub const C_RIGHT: u16 = 0x0001;
}

/// Upper bound on cycles `run_frame` will spend waiting for a field to end.
const FRAME_CYCLE_LIMIT: u64 = 8_000_000;

pub struct N64 {
    cpu: Cpu,
    sys: System,
    /// RSP clock phase accumulator (2 RSP cycles per 3 CPU cycles).
    rsp_phase: u32,
    irq: bool,
}

impl N64 {
    /// Create a machine from a cartridge image in any byte order
    /// (.z64 / .v64 / .n64). Performs a high-level PIF/IPL1+2 boot so that
    /// execution starts in the cartridge's IPL3 without needing a PIF ROM.
    pub fn new(rom: Vec<u8>) -> Result<Self, String> {
        let cart = Cartridge::new(rom)?;
        let mut sys = System::new(cart);
        let mut cpu = Cpu::new();
        boot::hle_boot(&mut cpu, &mut sys);
        Ok(Self { cpu, sys, rsp_phase: 0, irq: false })
    }

    /// Run until the current video field completes (one VI vertical
    /// interrupt period, ~1/60 s NTSC), then refresh the output frame.
    pub fn run_frame(&mut self) {
        self.sys.vi.frame_done = false;
        let limit = self.sys.now + FRAME_CYCLE_LIMIT;
        while !self.sys.vi.frame_done && self.sys.now < limit {
            self.step(limit);
        }
    }

    /// Run for exactly `cycles` CPU PClock cycles.
    pub fn run_cycles(&mut self, cycles: u64) {
        let end = self.sys.now + cycles;
        while self.sys.now < end {
            self.step(end);
        }
    }

    /// Run up to the next event / dirty condition (never past `end`), then
    /// service devices and interrupt lines.
    fn step(&mut self, end: u64) {
        let limit = end.min(self.sys.next_event);
        let cpu = &mut self.cpu;
        let sys = &mut self.sys;
        let mut phase = self.rsp_phase;
        while sys.now < limit {
            cpu.cycle(sys);
            sys.now += 1;
            phase += 2;
            if phase >= 3 {
                phase -= 3;
                sys.rsp_cycle();
            }
            if sys.mi.dirty {
                break;
            }
        }
        self.rsp_phase = phase;
        if self.sys.mi.dirty || self.sys.now >= self.sys.next_event {
            self.service();
        }
    }

    fn service(&mut self) {
        let sys = &mut self.sys;
        sys.service_events();
        sys.run_rdp();
        let irq = sys.mi.intr & sys.mi.mask != 0;
        sys.mi.dirty = false;
        sys.reschedule();
        if irq != self.irq {
            self.irq = irq;
            self.cpu.set_irq(0, irq);
        }
    }

    /// Last completed frame as RGBA8888, `frame_width() * frame_height() * 4` bytes.
    pub fn frame_rgba(&self) -> &[u8] {
        &self.sys.vi.frame
    }

    pub fn frame_width(&self) -> u32 {
        self.sys.vi.width
    }

    pub fn frame_height(&self) -> u32 {
        self.sys.vi.height
    }

    /// Drain audio produced since the last call: interleaved stereo i16
    /// (left, right) at [`N64::audio_sample_rate`].
    pub fn take_audio(&mut self) -> Vec<i16> {
        std::mem::take(&mut self.sys.ai.out)
    }

    /// Current AI output rate in Hz (0 if not configured yet).
    pub fn audio_sample_rate(&self) -> u32 {
        self.sys.ai.sample_rate()
    }

    /// Set controller state. `port` 0..=3, `buttons` from [`buttons`],
    /// stick range roughly -80..=80. Calling this marks the port as connected.
    pub fn set_controller(&mut self, port: usize, buttons: u16, stick_x: i8, stick_y: i8) {
        if let Some(p) = self.sys.si.ports.get_mut(port) {
            *p = si::Port { connected: true, buttons, x: stick_x, y: stick_y };
        }
    }

    /// Drain text written by the ROM to the ISViewer debug port
    /// (used by test ROMs such as n64-systemtest).
    pub fn take_debug_output(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.sys.debug)
    }

    pub fn cpu(&self) -> &Cpu {
        &self.cpu
    }

    /// Mark a controller port as unplugged.
    pub fn disconnect_controller(&mut self, port: usize) {
        if let Some(p) = self.sys.si.ports.get_mut(port) {
            p.connected = false;
        }
    }

    /// Contents of the emulated 4 Kbit EEPROM (512 bytes) for persistence.
    pub fn eeprom(&self) -> &[u8] {
        &self.sys.si.eeprom
    }

    /// Restore EEPROM contents (extra bytes ignored, short input zero-padded).
    pub fn load_eeprom(&mut self, data: &[u8]) {
        let e = &mut self.sys.si.eeprom;
        let n = data.len().min(e.len());
        e[..n].copy_from_slice(&data[..n]);
    }

    /// Detected CIC variant.
    pub fn cic(&self) -> Cic {
        self.sys.cart.cic
    }

    /// Total CPU cycles run by this machine.
    pub fn total_cycles(&self) -> u64 {
        self.sys.now
    }

    /// Read RDRAM (debugging).
    pub fn rdram(&self) -> &[u8] {
        &self.sys.rdram
    }
}

#[cfg(test)]
mod tests;
