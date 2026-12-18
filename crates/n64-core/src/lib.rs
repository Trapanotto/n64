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
mod flash;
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

/// CPU timing model, selectable at run time with [`N64::set_accuracy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Accuracy {
    /// Cycle-accurate 5-stage pipeline: every bus access, interrupt and
    /// Count tick happens on its exact PClock.
    #[default]
    Cycle,
    /// Instruction-stepped CPU with cycle counting: each instruction runs
    /// as a whole and time advances by its cost. Devices may observe the
    /// CPU a few cycles late (an instruction can overshoot an event).
    Fast,
    /// Like `Fast`, but the RSP runs in batches behind the CPU (see
    /// [`PERF_QUANTUM`]): it catches up whenever the CPU accesses SP or DPC
    /// registers or SP memory, before every device event, and at the latest
    /// after one quantum. The CPU therefore sees RSP interrupts and SP DMA
    /// results up to a quantum late. Still fully deterministic.
    Performance,
}

/// Longest time (CPU cycles) the RSP lags behind the CPU in
/// [`Accuracy::Performance`].
pub const PERF_QUANTUM: u64 = 1000;

pub struct N64 {
    cpu: Cpu,
    sys: System,
    /// RSP clock phase accumulator (2 RSP cycles per 3 CPU cycles).
    rsp_phase: u32,
    accuracy: Accuracy,
    irq: bool,
}

impl N64 {
    /// Create a machine from a cartridge image in any byte order
    /// (.z64 / .v64 / .n64). Performs a high-level PIF/IPL1+2 boot so that
    /// execution starts in the cartridge's IPL3 without needing a PIF ROM.
    pub fn new(rom: Vec<u8>) -> Result<Self, String> {
        let cart = Cartridge::new(rom)?;
        let eeprom_16k = cart.eeprom_16k();
        let has_flash = cart.has_flash();
        let mut sys = System::new(cart);
        sys.has_flash = has_flash;
        sys.si.eeprom_16k = eeprom_16k;
        let mut cpu = Cpu::new();
        boot::hle_boot(&mut cpu, &mut sys);
        Ok(Self { cpu, sys, rsp_phase: 0, accuracy: Accuracy::Cycle, irq: false })
    }

    /// Run until the current video field completes (one VI vertical
    /// interrupt period, ~1/60 s NTSC), then refresh the output frame.
    pub fn run_frame(&mut self) {
        self.sys.vi.frame_done = false;
        let limit = self.sys.now + FRAME_CYCLE_LIMIT;
        while !self.sys.vi.frame_done && self.sys.now < limit {
            self.step_any(limit);
        }
    }

    /// Run for exactly `cycles` CPU PClock cycles.
    pub fn run_cycles(&mut self, cycles: u64) {
        let end = self.sys.now + cycles;
        while self.sys.now < end {
            self.step_any(end);
        }
    }

    #[inline]
    fn step_any(&mut self, end: u64) {
        match self.accuracy {
            Accuracy::Cycle => self.step(end),
            Accuracy::Fast => self.step_fast(end),
            Accuracy::Performance => self.step_perf(end),
        }
    }

    /// Current CPU timing model.
    pub fn accuracy(&self) -> Accuracy {
        self.accuracy
    }

    /// Switch the CPU timing model. Can be called at any time between
    /// `run_*` calls: the pipeline is first stepped (cycle-accurately) until
    /// no memory access or stall is in flight, then handed over at an
    /// instruction boundary.
    pub fn set_accuracy(&mut self, accuracy: Accuracy) {
        if accuracy == self.accuracy {
            return;
        }
        // (Between `run_*` calls the RSP has always caught up.)
        self.sys.lazy_rsp = accuracy == Accuracy::Performance;
        self.sys.rsp_t = self.sys.now;
        match accuracy {
            Accuracy::Fast | Accuracy::Performance if self.accuracy != Accuracy::Cycle => {}
            Accuracy::Fast | Accuracy::Performance => {
                while !self.cpu.pipeline_drained() {
                    let end = self.sys.now + 1;
                    self.step(end);
                }
                self.cpu.enter_fast();
            }
            Accuracy::Cycle => self.cpu.enter_cycle(),
        }
        self.accuracy = accuracy;
    }

    /// Fast mode counterpart of `step`: whole instructions, time advanced by
    /// their cost (possibly overshooting `limit` / the next event a little).
    fn step_fast(&mut self, end: u64) {
        let limit = end.min(self.sys.next_event);
        let cpu = &mut self.cpu;
        let sys = &mut self.sys;
        let mut phase = self.rsp_phase;
        while sys.now < limit {
            let c = cpu.step_instr(sys) as u64;
            sys.now += c;
            // 2 RSP cycles per 3 CPU cycles, remainder carried in `phase`.
            let t = phase as u64 + 2 * c;
            phase = (t % 3) as u32;
            if t >= 3 && !sys.rsp.idle() {
                sys.rsp_run((t / 3) as u32);
            }
            if sys.mi.dirty {
                break;
            }
            let k = cpu.fast_idle_budget(limit.saturating_sub(sys.now));
            if k != 0 {
                // (If the RSP ends the window on an odd cycle the loop is
                // left half a period off: a 1-cycle inaccuracy.)
                let done = rsp_only(sys, &mut phase, k);
                cpu.skip_fast_idle(done);
                sys.now += done;
                if sys.mi.dirty {
                    break;
                }
            }
        }
        self.rsp_phase = phase;
        if self.sys.mi.dirty || self.sys.now >= self.sys.next_event {
            self.service();
        }
    }

    /// `step_fast` with the RSP running in batches (`Accuracy::Performance`).
    fn step_perf(&mut self, end: u64) {
        let limit = end.min(self.sys.next_event);
        let cpu = &mut self.cpu;
        let sys = &mut self.sys;
        sys.rsp_t = sys.now;
        sys.rsp_phase = self.rsp_phase;
        while sys.now < limit {
            let qend = limit.min(sys.now + PERF_QUANTUM);
            while sys.now < qend {
                // Advances `sys.now` (see `PerfBus for System`).
                cpu.run_perf(sys, qend - sys.now);
                if sys.mi.dirty {
                    break;
                }
                let k = cpu.fast_idle_budget(limit.saturating_sub(sys.now));
                if k != 0 {
                    sys.rsp_catch_up();
                    if sys.mi.dirty {
                        break;
                    }
                    // The CPU only waits: run the RSP until it does something.
                    let mut phase = sys.rsp_phase;
                    let done = rsp_only(sys, &mut phase, k);
                    cpu.skip_fast_idle(done);
                    sys.now += done;
                    sys.rsp_phase = phase;
                    sys.rsp_t = sys.now;
                    if sys.mi.dirty {
                        break;
                    }
                }
            }
            sys.rsp_catch_up();
            if sys.mi.dirty {
                break;
            }
        }
        self.rsp_phase = sys.rsp_phase;
        if self.sys.mi.dirty || self.sys.now >= self.sys.next_event {
            self.service();
        }
    }

    /// Run up to the next event / dirty condition (never past `end`), then
    /// service devices and interrupt lines.
    fn step(&mut self, end: u64) {
        let limit = end.min(self.sys.next_event);
        let cpu = &mut self.cpu;
        let sys = &mut self.sys;
        let mut phase = self.rsp_phase;
        'outer: while sys.now < limit {
            // Bulk paths. CPU cycles that cannot touch the bus or observe
            // anything outside the CPU (pipeline stalls, a closed idle
            // loop) are accounted for arithmetically; only the RSP is
            // stepped through them, and it ends the window early by setting
            // MI dirty (interrupt / RDP access) exactly as it would in the
            // cycle-by-cycle loop. These are entered at the start of a
            // window and whenever `Cpu::cycle` flags a stall / self-branch.
            let stall = cpu.stall_cycles();
            if stall > n64_cpu::BULK_STALL_MIN {
                let k = (stall as u64).min(limit - sys.now);
                let done = rsp_only(sys, &mut phase, k);
                cpu.skip_stall(done);
                sys.now += done;
                if sys.mi.dirty {
                    break;
                }
                continue;
            }
            if cpu.take_idle_flag() {
                // A branch to itself just executed: run its delay slot
                // normally, after which the branch is about to enter EX
                // again and the idle-loop steady state can be checked.
                let special = cycle_once(cpu, sys, &mut phase);
                if sys.mi.dirty {
                    break;
                }
                if special || sys.now >= limit {
                    continue;
                }
                let k = cpu.idle_budget(limit - sys.now);
                if k != 0 {
                    let done = rsp_only(sys, &mut phase, k);
                    cpu.skip_idle(sys, done);
                    sys.now += done;
                    if sys.mi.dirty {
                        break;
                    }
                }
                continue;
            }
            while sys.now < limit {
                let special = cycle_once(cpu, sys, &mut phase);
                if sys.mi.dirty {
                    break 'outer;
                }
                if special {
                    continue 'outer;
                }
            }
        }
        self.rsp_phase = phase;
        if self.sys.mi.dirty || self.sys.now >= self.sys.next_event {
            self.service();
        }
    }

    #[inline(never)]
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

    /// Contents of the emulated EEPROM for persistence: 2048 bytes, of
    /// which a 4 Kbit part uses the first 512.
    pub fn eeprom(&self) -> &[u8] {
        &self.sys.si.eeprom
    }

    /// The cartridge is treated as having a 16 Kbit EEPROM (else 4 Kbit).
    pub fn eeprom_16k(&self) -> bool {
        self.sys.si.eeprom_16k
    }

    /// The cartridge is treated as saving to FlashRAM (else SRAM).
    pub fn has_flash(&self) -> bool {
        self.sys.has_flash
    }

    /// Changes whenever the game writes to its save memory (EEPROM, SRAM,
    /// FlashRAM or Controller Pak).
    pub fn save_generation(&self) -> u32 {
        self.sys.si.save_gen.wrapping_add(self.sys.sram_gen).wrapping_add(self.sys.flash.gen)
    }

    /// All save memory as one blob: EEPROM (2048 bytes), SRAM (32 KiB),
    /// FlashRAM (128 KiB), Controller Pak (32 KiB). Feed it back with
    /// [`N64::load_save`].
    pub fn save_data(&self) -> Vec<u8> {
        let s = &self.sys;
        [&s.si.eeprom[..], &s.sram, &s.flash.mem, &s.si.pak].concat()
    }

    /// Restore a blob from [`N64::save_data`]. Call right after creating the
    /// machine. Blobs of earlier versions (EEPROM and SRAM only) are
    /// accepted too. Returns false (and changes nothing) if the size is wrong.
    pub fn load_save(&mut self, data: &[u8]) -> bool {
        let s = &mut self.sys;
        let (e, r) = (s.si.eeprom.len(), s.sram.len());
        let full = e + r + s.flash.mem.len() + s.si.pak.len();
        if data.len() != e + r && data.len() != full {
            return false;
        }
        s.si.eeprom.copy_from_slice(&data[..e]);
        s.sram.copy_from_slice(&data[e..e + r]);
        if data.len() == full {
            let f = e + r + s.flash.mem.len();
            s.flash.mem.copy_from_slice(&data[e + r..f]);
            s.si.pak.copy_from_slice(&data[f..]);
        }
        true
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

    /// Read RDRAM (debugging; waits for queued RDP work).
    pub fn rdram(&mut self) -> &[u8] {
        self.sys.rdram.bytes()
    }

    /// Render RDP output on `n` worker threads (0 = inline on the calling
    /// thread, the default). Emulation results are identical for every
    /// setting; only the wall-clock speed changes. Can be called at any time
    /// between `run_*` calls. Returns the number of threads now in use
    /// (0 where threads are unavailable, e.g. single-threaded WebAssembly).
    pub fn set_rdp_threads(&mut self, n: usize) -> usize {
        let sys = &mut self.sys;
        sys.rdp.set_threads(&mut sys.rdram, n)
    }

    /// Number of RDP renderer threads (0 = inline).
    pub fn rdp_threads(&self) -> usize {
        self.sys.rdp.threads()
    }
}

/// One ordinary machine cycle: CPU, then the RSP on 2 of every 3 cycles.
#[inline(always)]
fn cycle_once(cpu: &mut Cpu, sys: &mut System, phase: &mut u32) -> bool {
    let special = cpu.cycle(sys);
    sys.now += 1;
    *phase += 2;
    if *phase >= 3 {
        *phase -= 3;
        if !sys.rsp.idle() {
            sys.rsp_run(1);
        }
    }
    special
}

/// Step only the RSP through the next `k` CPU cycles, during which the CPU
/// is known not to interact with the rest of the machine. Stops after the
/// cycle in which the RSP sets MI dirty. Returns the number of cycles run.
#[inline(never)]
fn rsp_only(sys: &mut System, phase: &mut u32, k: u64) -> u64 {
    // The RSP ticks on CPU cycles where `phase + 2` reaches 3: on the next
    // cycle if phase >= 1 (phase -= 1), otherwise on the one after (phase
    // goes 0 -> 2 -> 1); `(phase + 2k) / 3` ticks fit in the window. Once
    // idle, nothing can wake the RSP up within the window.
    let ticks = (*phase as u64 + 2 * k) / 3;
    if ticks != 0 && !sys.rsp.idle() {
        let mut left = ticks;
        let mut ph = *phase;
        let mut base = sys.now;
        while left != 0 {
            let n = left.min(u32::MAX as u64);
            left -= n;
            let (t, p) = sys.rsp_run_timed(n as u32, base, ph);
            if sys.mi.dirty {
                // Stopped after the tick at CPU time `t`.
                *phase = p;
                return t - sys.now;
            }
            base = t;
            ph = p;
            if sys.rsp.idle() {
                break;
            }
        }
    }
    *phase = ((*phase as u64 + 2 * k) % 3) as u32;
    k
}

#[cfg(test)]
mod tests;
