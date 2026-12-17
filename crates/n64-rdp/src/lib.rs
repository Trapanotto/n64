//! Reality Display Processor — pixel-accurate software LLE renderer plus the
//! DP command (DPC) register block.
//!
//! Module layout:
//! - `lib.rs`    DPC registers, command FIFO, counters and the work model
//! - `front.rs`  front-end state: work per command, RDRAM ranges touched
//! - `render.rs` renderer state and command execution
//! - `raster.rs` triangle edge walker, rectangles, span setup, fill/copy spans
//! - `pixel.rs`  colour combiner, alpha/coverage, Z buffer, blender, FB I/O
//! - `tmem.rs`   TMEM loads (block/tile/TLUT) and texel fetch / filtering
//! - `tables.rs` dither matrices, Z compression, reciprocal table
//! - `mem.rs`    RDRAM shared with renderer threads, hazard tracking
//! - `pool.rs`   renderer worker threads (scanline split), `sync.rs` waits
//!
//! Commands are executed "at submission" ([`Rdp::run`]): every value the
//! rest of the machine can observe (registers, counters, RDRAM) is the same
//! whether the renderer runs inline or on worker threads
//! ([`Rdp::set_threads`]).

mod front;
mod mem;
mod pixel;
#[cfg(mt)]
mod pool;
mod raster;
mod render;
#[cfg(mt)]
mod sync;
mod tables;
mod tmem;
#[cfg(test)]
mod tests;

pub use mem::Rdram;
#[cfg(all(mt, target_arch = "wasm32"))]
pub use pool::worker_main;

use front::Front;
use mem::Mem;
use render::Renderer;


/// MI interrupt bit raised by [`Rdp::run`] returning true.
pub const MI_INTR: u32 = n64_common::MI_INTR_DP;

/// DPC register indices.
pub const DPC_START: usize = 0;
pub const DPC_END: usize = 1;
pub const DPC_CURRENT: usize = 2;
pub const DPC_STATUS: usize = 3;
pub const DPC_CLOCK: usize = 4;
pub const DPC_BUFBUSY: usize = 5;
pub const DPC_PIPEBUSY: usize = 6;
pub const DPC_TMEM: usize = 7;

/// DPC_STATUS read bits.
pub const STATUS_XBUS_DMEM_DMA: u32 = 1 << 0;
pub const STATUS_FREEZE: u32 = 1 << 1;
pub const STATUS_FLUSH: u32 = 1 << 2;
pub const STATUS_START_GCLK: u32 = 1 << 3;
pub const STATUS_TMEM_BUSY: u32 = 1 << 4;
pub const STATUS_PIPE_BUSY: u32 = 1 << 5;
pub const STATUS_CMD_BUSY: u32 = 1 << 6;
pub const STATUS_CBUF_READY: u32 = 1 << 7;
pub const STATUS_DMA_BUSY: u32 = 1 << 8;
pub const STATUS_END_VALID: u32 = 1 << 9;
pub const STATUS_START_VALID: u32 = 1 << 10;

/// DPC_STATUS write bits.
pub const WSTATUS_CLR_XBUS: u32 = 1 << 0;
pub const WSTATUS_SET_XBUS: u32 = 1 << 1;
pub const WSTATUS_CLR_FREEZE: u32 = 1 << 2;
pub const WSTATUS_SET_FREEZE: u32 = 1 << 3;
pub const WSTATUS_CLR_FLUSH: u32 = 1 << 4;
pub const WSTATUS_SET_FLUSH: u32 = 1 << 5;
pub const WSTATUS_CLR_TMEM_CTR: u32 = 1 << 6;
pub const WSTATUS_CLR_PIPE_CTR: u32 = 1 << 7;
pub const WSTATUS_CLR_CMD_CTR: u32 = 1 << 8;
pub const WSTATUS_CLR_CLOCK_CTR: u32 = 1 << 9;

// Combiner input slots (index into `Rdp::inp`). RGB muxes use channels 0..3,
// alpha muxes use channel 3.
pub(crate) const S_COMB: u8 = 0;
pub(crate) const S_TEX0: u8 = 1;
pub(crate) const S_TEX1: u8 = 2;
pub(crate) const S_PRIM: u8 = 3;
pub(crate) const S_SHADE: u8 = 4;
pub(crate) const S_ENV: u8 = 5;
pub(crate) const S_ONE: u8 = 6;
pub(crate) const S_ZERO: u8 = 7;
pub(crate) const S_NOISE: u8 = 8;
pub(crate) const S_KCEN: u8 = 9;
pub(crate) const S_KSCALE: u8 = 10;
pub(crate) const S_K4: u8 = 11;
pub(crate) const S_K5: u8 = 12;
pub(crate) const S_COMB_A: u8 = 13;
pub(crate) const S_TEX0_A: u8 = 14;
pub(crate) const S_TEX1_A: u8 = 15;
pub(crate) const S_PRIM_A: u8 = 16;
pub(crate) const S_SHADE_A: u8 = 17;
pub(crate) const S_ENV_A: u8 = 18;
pub(crate) const S_LOD: u8 = 19;
pub(crate) const S_PLOD: u8 = 20;
pub(crate) const NSLOTS: usize = 21;

pub(crate) const RGB_SUB_A: [u8; 16] = [
    S_COMB, S_TEX0, S_TEX1, S_PRIM, S_SHADE, S_ENV, S_ONE, S_NOISE, S_ZERO, S_ZERO, S_ZERO, S_ZERO,
    S_ZERO, S_ZERO, S_ZERO, S_ZERO,
];
pub(crate) const RGB_SUB_B: [u8; 16] = [
    S_COMB, S_TEX0, S_TEX1, S_PRIM, S_SHADE, S_ENV, S_KCEN, S_K4, S_ZERO, S_ZERO, S_ZERO, S_ZERO,
    S_ZERO, S_ZERO, S_ZERO, S_ZERO,
];
pub(crate) const RGB_MUL: [u8; 32] = [
    S_COMB, S_TEX0, S_TEX1, S_PRIM, S_SHADE, S_ENV, S_KSCALE, S_COMB_A, S_TEX0_A, S_TEX1_A,
    S_PRIM_A, S_SHADE_A, S_ENV_A, S_LOD, S_PLOD, S_K5, S_ZERO, S_ZERO, S_ZERO, S_ZERO, S_ZERO,
    S_ZERO, S_ZERO, S_ZERO, S_ZERO, S_ZERO, S_ZERO, S_ZERO, S_ZERO, S_ZERO, S_ZERO, S_ZERO,
];
pub(crate) const RGB_ADD: [u8; 8] = [S_COMB, S_TEX0, S_TEX1, S_PRIM, S_SHADE, S_ENV, S_ONE, S_ZERO];
pub(crate) const ALPHA_ABD: [u8; 8] = [S_COMB, S_TEX0, S_TEX1, S_PRIM, S_SHADE, S_ENV, S_ONE, S_ZERO];
pub(crate) const ALPHA_MUL: [u8; 8] = [S_LOD, S_TEX0, S_TEX1, S_PRIM, S_SHADE, S_ENV, S_PLOD, S_ZERO];

/// Per-tile descriptor (Set Tile / Set Tile Size).
#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct Tile {
    pub fmt: u8,
    pub size: u8,
    pub line: u16,
    pub tmem: u16,
    pub palette: u8,
    pub ct: bool,
    pub mt: bool,
    pub mask_t: u8,
    pub shift_t: u8,
    pub cs: bool,
    pub ms: bool,
    pub mask_s: u8,
    pub shift_s: u8,
    pub sl: u16,
    pub tl: u16,
    pub sh: u16,
    pub th: u16,
}

/// Decoded Set Other Modes.
#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct Modes {
    pub cycle_type: u8,
    pub persp: bool,
    pub detail: bool,
    pub sharpen: bool,
    pub lod_en: bool,
    pub en_tlut: bool,
    pub tlut_ia: bool,
    pub bilerp_sample: bool,
    pub mid_texel: bool,
    pub bi_lerp0: bool,
    pub bi_lerp1: bool,
    pub convert_one: bool,
    pub key_en: bool,
    pub rgb_dither: u8,
    pub alpha_dither: u8,
    pub m1a: [u8; 2],
    pub m1b: [u8; 2],
    pub m2a: [u8; 2],
    pub m2b: [u8; 2],
    pub force_blend: bool,
    pub alpha_cvg_sel: bool,
    pub cvg_x_alpha: bool,
    pub z_mode: u8,
    pub cvg_dest: u8,
    pub color_on_cvg: bool,
    pub image_read: bool,
    pub z_update: bool,
    pub z_compare: bool,
    pub aa: bool,
    pub z_prim: bool,
    pub dither_alpha: bool,
    pub alpha_compare: bool,
    /// Derived: blender reads memory colour.
    pub needs_mem_color: bool,
}

/// Decoded Set Combine Mode: slot indices per cycle.
#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct Combine {
    pub rgb_a: [u8; 2],
    pub rgb_b: [u8; 2],
    pub rgb_c: [u8; 2],
    pub rgb_d: [u8; 2],
    pub a_a: [u8; 2],
    pub a_b: [u8; 2],
    pub a_c: [u8; 2],
    pub a_d: [u8; 2],
    pub uses_tex: bool,
    pub uses_noise: bool,
    pub uses_lod: bool,
}

#[derive(Clone, Copy, Default, Debug)]
#[allow(dead_code)]
pub(crate) struct Image {
    pub fmt: u8,
    pub size: u8,
    pub width: u32,
    pub addr: u32,
}

#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct Scissor {
    pub xh: i32,
    pub yh: i32,
    pub xl: i32,
    pub yl: i32,
    pub field: bool,
    pub odd: bool,
}

/// Per-primitive state used by the span renderer.
#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct PrimState {
    /// Per-pixel x step of R,G,B,A,S,T,W,Z (s15.16).
    pub dx: [i32; 8],
    /// Per-line y step (used for LOD).
    pub dy: [i32; 8],
    pub tile: u8,
    pub max_level: u8,
    pub dzpix: u32,
    /// Rectangles never use perspective division.
    pub rect: bool,
}


pub struct Rdp {
    // DPC registers
    start: u32,
    end: u32,
    current: u32,
    status: u32,
    /// DPC_CLOCK: counts RCP clock cycles in [clk_t0, clk_end), starting
    /// from clk_base (see `clock_value`).
    clk_base: u32,
    clk_t0: u64,
    clk_end: u64,
    /// Current time in RCP clock cycles, supplied by the owner (`set_time`).
    now: u64,
    /// RCP time at which the work submitted so far is modelled to be done.
    busy_until: u64,
    bufbusy: u32,
    pipebusy: u32,
    tmem_ctr: u32,
    cmd: [u64; 32],
    cmd_n: usize,
    cmd_len: usize,
    /// Work estimate of the commands executed by the current `run` call
    /// (folded into CLOCK).
    work: u32,
    /// State needed for the work model and the memory ranges.
    front: Front,
    /// Inline renderer (stale while a worker pool renders).
    rend: Box<Renderer>,
    #[cfg(mt)]
    pool: Option<pool::Pool>,
}

impl Default for Rdp {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
pub(crate) fn sext(v: u64, bits: u32) -> i32 {
    ((v << (64 - bits)) as i64 >> (64 - bits)) as i32
}

/// Length in 64-bit words of the command with opcode `op`.
pub fn command_length(op: u32) -> usize {
    match op & 0x3F {
        0x08 => 4,
        0x09 => 6,
        0x0A => 12,
        0x0B => 14,
        0x0C => 12,
        0x0D => 14,
        0x0E => 20,
        0x0F => 22,
        0x24 | 0x25 => 2,
        _ => 1,
    }
}

impl Rdp {
    pub fn new() -> Self {
        Self {
            start: 0,
            end: 0,
            current: 0,
            status: STATUS_CBUF_READY,
            clk_base: 0,
            clk_t0: 0,
            clk_end: 0,
            now: 0,
            busy_until: 0,
            bufbusy: 0,
            pipebusy: 0,
            tmem_ctr: 0,
            cmd: [0; 32],
            cmd_n: 0,
            cmd_len: 1,
            work: 0,
            front: Front::new(),
            rend: Box::new(Renderer::new()),
            #[cfg(mt)]
            pool: None,
        }
    }

    /// Back to the power-on state (renderer threads are stopped).
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Render on `n` worker threads (0 = inline, on the caller's thread).
    /// Can be changed at any time; `ram` must be the RDRAM passed to
    /// [`Rdp::run`]. Returns the number of threads in use (always 0 where
    /// threads are unavailable).
    pub fn set_threads(&mut self, ram: &mut Rdram, n: usize) -> usize {
        #[cfg(mt)]
        {
            if self.threads() == n {
                return n;
            }
            if let Some(p) = self.pool.take() {
                *self.rend = p.shutdown(ram);
            }
            if n > 0 {
                self.pool = Some(pool::Pool::new(ram, &self.rend, n as u32));
            }
            self.threads()
        }
        #[cfg(not(mt))]
        {
            let _ = (ram, n);
            0
        }
    }

    /// Number of renderer worker threads (0 = inline).
    pub fn threads(&self) -> usize {
        #[cfg(mt)]
        {
            self.pool.as_ref().map_or(0, |p| p.threads() as usize)
        }
        #[cfg(not(mt))]
        {
            0
        }
    }

    /// Read DPC register `reg` (0..=7: START, END, CURRENT, STATUS, CLOCK,
    /// BUFBUSY, PIPEBUSY, TMEM). Used by both the CPU bus and RSP COP0.
    pub fn read_reg(&mut self, reg: usize) -> u32 {
        match reg & 7 {
            DPC_START => self.start,
            DPC_END => self.end,
            DPC_CURRENT => self.current,
            DPC_STATUS => self.status,
            DPC_CLOCK => self.clock_value(),
            DPC_BUFBUSY => self.bufbusy,
            DPC_PIPEBUSY => self.pipebusy,
            _ => self.tmem_ctr,
        }
    }

    /// Write DPC register `reg`. A write to END makes commands pending; they
    /// are executed by the next call to [`Rdp::run`].
    pub fn write_reg(&mut self, reg: usize, value: u32) {
        match reg & 7 {
            DPC_START => {
                // A new START is latched only if no START is already waiting.
                if self.status & STATUS_START_VALID == 0 {
                    self.start = value & 0x00FF_FFF8;
                    self.status |= STATUS_START_VALID;
                }
            }
            DPC_END => {
                self.end = value & 0x00FF_FFF8;
                if self.status & STATUS_START_VALID != 0 {
                    self.current = self.start;
                    self.status &= !STATUS_START_VALID;
                }
                // Writing END starts (or extends) a transfer: the pipeline
                // counts as busy with its clock running until SYNC_FULL, even
                // if the buffer is empty. Commands are consumed synchronously
                // by `run`, so there is never a second buffer waiting
                // (END_VALID stays clear).
                self.status |= STATUS_START_GCLK | STATUS_PIPE_BUSY;
                self.start_clock();
            }
            DPC_STATUS => self.write_status(value),
            _ => {}
        }
    }

    fn write_status(&mut self, v: u32) {
        if v & WSTATUS_CLR_XBUS != 0 {
            self.status &= !STATUS_XBUS_DMEM_DMA;
        }
        if v & WSTATUS_SET_XBUS != 0 {
            self.status |= STATUS_XBUS_DMEM_DMA;
        }
        if v & WSTATUS_CLR_FREEZE != 0 {
            self.status &= !STATUS_FREEZE;
        }
        if v & WSTATUS_SET_FREEZE != 0 {
            self.status |= STATUS_FREEZE;
        }
        if v & WSTATUS_CLR_FLUSH != 0 {
            self.status &= !STATUS_FLUSH;
        }
        if v & WSTATUS_SET_FLUSH != 0 {
            self.status |= STATUS_FLUSH;
        }
        if v & WSTATUS_CLR_TMEM_CTR != 0 {
            self.tmem_ctr = 0;
        }
        if v & WSTATUS_CLR_PIPE_CTR != 0 {
            self.pipebusy = 0;
        }
        if v & WSTATUS_CLR_CMD_CTR != 0 {
            self.bufbusy = 0;
        }
        if v & WSTATUS_CLR_CLOCK_CTR != 0 {
            self.clk_base = 0;
            self.clk_t0 = self.now;
        }
    }

    /// Set the current time in RCP clock cycles (62.5 MHz; 2 per 3 CPU
    /// cycles). Call before register accesses and `run` so that DPC_CLOCK
    /// can count real time. Time must not go backwards.
    #[inline]
    pub fn set_time(&mut self, rcp_cycles: u64) {
        self.now = rcp_cycles;
    }

    /// DPC_CLOCK at the current time: a 24-bit count of RCP cycles during
    /// which the RDP clock ran (from the END write that started a transfer
    /// until the modelled completion of the following SYNC_FULL).
    fn clock_value(&self) -> u32 {
        let t = self.now.min(self.clk_end);
        (self.clk_base as u64).wrapping_add(t.saturating_sub(self.clk_t0)) as u32 & 0xFF_FFFF
    }

    fn start_clock(&mut self) {
        if self.now >= self.clk_end {
            self.clk_base = self.clock_value();
            self.clk_t0 = self.now;
        }
        self.clk_end = u64::MAX;
    }

    fn stop_clock(&mut self) {
        if self.clk_end == u64::MAX {
            let done = self.busy_until.max(self.now) + self.work as u64;
            self.clk_end = done.max(self.clk_t0);
        }
    }

    /// True if there are unprocessed commands between CURRENT and END.
    pub fn pending(&self) -> bool {
        self.status & STATUS_FREEZE == 0 && self.current != self.end
    }

    /// TMEM (4 KiB, byte addressed) for debugging; waits for queued work.
    pub fn tmem(&mut self, ram: &mut Rdram) -> Vec<u8> {
        ram.join();
        #[cfg(mt)]
        if let Some(p) = &self.pool {
            return p.tmem();
        }
        self.rend.tmem.clone()
    }

    fn fetch_word(&self, ram: &mut Rdram, sp_dmem: &[u8], addr: u32) -> u64 {
        let mut b = [0u8; 8];
        if self.status & STATUS_XBUS_DMEM_DMA != 0 {
            for (i, x) in b.iter_mut().enumerate() {
                *x = *sp_dmem.get(((addr as usize) + i) & 0xFFF).unwrap_or(&0);
            }
        } else {
            let a = (addr & 0x00FF_FFF8) as usize;
            if a + 8 <= ram.len() {
                b = ram.read::<8>(a);
            }
        }
        u64::from_be_bytes(b)
    }

    /// Process pending commands. Commands are read from `ram`, or from
    /// `sp_dmem` (4 KiB) when STATUS.XBUS_DMEM_DMA is set. Rendering writes
    /// into `ram`. Returns true if a DP interrupt (SYNC_FULL) must be raised.
    pub fn run(&mut self, ram: &mut Rdram, sp_dmem: &[u8]) -> bool {
        if self.status & STATUS_FREEZE != 0 {
            return false;
        }
        let mut irq = false;
        if self.current < self.end {
            self.status |= STATUS_START_GCLK | STATUS_CMD_BUSY | STATUS_PIPE_BUSY;
            self.start_clock();
        }
        self.work = 0;
        while self.current < self.end {
            let w = self.fetch_word(ram, sp_dmem, self.current);
            self.current += 8;
            self.bufbusy = (self.bufbusy + 1) & 0xFF_FFFF;
            if self.cmd_n == 0 {
                self.cmd_len = command_length((w >> 56) as u32);
            }
            self.cmd[self.cmd_n] = w;
            self.cmd_n += 1;
            if self.cmd_n >= self.cmd_len {
                self.cmd_n = 0;
                let cmd = self.cmd;
                if self.execute(ram, &cmd[..self.cmd_len]) {
                    irq = true;
                }
            }
        }
        #[cfg(mt)]
        if let Some(p) = &self.pool {
            p.publish();
        }
        if self.current > self.end {
            self.current = self.end;
        }
        self.status &= !STATUS_END_VALID;
        if self.cmd_n == 0 {
            self.status &= !STATUS_CMD_BUSY;
        }
        let w = self.work;
        self.busy_until = self.busy_until.max(self.now) + w as u64;
        self.pipebusy = (self.pipebusy.wrapping_add(w)) & 0xFF_FFFF;
        irq
    }

    /// Execute one command "at submission": counters, status and work model
    /// here, rendering inline or queued for the workers.
    fn execute(&mut self, ram: &mut Rdram, c: &[u64]) -> bool {
        let op = ((c[0] >> 56) & 0x3F) as u8;
        let st = self.front.step(c);
        self.work = self.work.wrapping_add(st.work);
        self.tmem_ctr = (self.tmem_ctr + st.tmem) & 0xFF_FFFF;
        let mut irq = false;
        match op {
            0x26 => self.status &= !STATUS_TMEM_BUSY, // sync load
            0x29 => {
                // The pipeline (and its clock) stops once the work queued so
                // far would have drained.
                self.stop_clock();
                self.status &= !(STATUS_PIPE_BUSY | STATUS_START_GCLK | STATUS_TMEM_BUSY);
                irq = true;
            }
            0x30 | 0x33 | 0x34 => self.status |= STATUS_TMEM_BUSY,
            _ => {}
        }
        #[cfg(mt)]
        if let Some(p) = &mut self.pool {
            p.submit(ram, c, &st.access);
            return irq;
        }
        // SAFETY: without a pool no other thread accesses RDRAM, and the
        // view does not outlive this call.
        let m = unsafe { Mem::new(ram.buf()) };
        self.rend.execute(&m, c, false);
        irq
    }
}
