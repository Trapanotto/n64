//! Reality Display Processor — pixel-accurate software LLE renderer plus the
//! DP command (DPC) register block.
//!
//! The public signatures of [`Rdp::new`], [`Rdp::reset`], [`Rdp::read_reg`],
//! [`Rdp::write_reg`], [`Rdp::pending`] and [`Rdp::run`] are the fixed
//! contract used by `n64-core`.
//!
//! Module layout:
//! - `lib.rs`    DPC registers, command FIFO, command decoding / state setters
//! - `raster.rs` triangle edge walker, rectangles, span setup, fill/copy spans
//! - `pixel.rs`  colour combiner, alpha/coverage, Z buffer, blender, FB I/O
//! - `tmem.rs`   TMEM loads (block/tile/TLUT) and texel fetch / filtering
//! - `tables.rs` dither matrices, Z compression, reciprocal table

mod pixel;
mod raster;
mod tables;
mod tmem;
#[cfg(test)]
mod tests;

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

const RGB_SUB_A: [u8; 16] = [
    S_COMB, S_TEX0, S_TEX1, S_PRIM, S_SHADE, S_ENV, S_ONE, S_NOISE, S_ZERO, S_ZERO, S_ZERO, S_ZERO,
    S_ZERO, S_ZERO, S_ZERO, S_ZERO,
];
const RGB_SUB_B: [u8; 16] = [
    S_COMB, S_TEX0, S_TEX1, S_PRIM, S_SHADE, S_ENV, S_KCEN, S_K4, S_ZERO, S_ZERO, S_ZERO, S_ZERO,
    S_ZERO, S_ZERO, S_ZERO, S_ZERO,
];
const RGB_MUL: [u8; 32] = [
    S_COMB, S_TEX0, S_TEX1, S_PRIM, S_SHADE, S_ENV, S_KSCALE, S_COMB_A, S_TEX0_A, S_TEX1_A,
    S_PRIM_A, S_SHADE_A, S_ENV_A, S_LOD, S_PLOD, S_K5, S_ZERO, S_ZERO, S_ZERO, S_ZERO, S_ZERO,
    S_ZERO, S_ZERO, S_ZERO, S_ZERO, S_ZERO, S_ZERO, S_ZERO, S_ZERO, S_ZERO, S_ZERO, S_ZERO,
];
const RGB_ADD: [u8; 8] = [S_COMB, S_TEX0, S_TEX1, S_PRIM, S_SHADE, S_ENV, S_ONE, S_ZERO];
const ALPHA_ABD: [u8; 8] = [S_COMB, S_TEX0, S_TEX1, S_PRIM, S_SHADE, S_ENV, S_ONE, S_ZERO];
const ALPHA_MUL: [u8; 8] = [S_LOD, S_TEX0, S_TEX1, S_PRIM, S_SHADE, S_ENV, S_PLOD, S_ZERO];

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
    /// Work estimate accumulated during rendering (folded into CLOCK).
    pub(crate) work: u32,

    // Rendering state
    pub(crate) tiles: [Tile; 8],
    pub(crate) om: Modes,
    pub(crate) cc: Combine,
    pub(crate) inp: [[i32; 4]; NSLOTS],
    pub(crate) fill_color: u32,
    pub(crate) fog: [i32; 4],
    pub(crate) blend_color: [i32; 4],
    pub(crate) prim_lod_min: i32,
    pub(crate) prim_z: u32,
    pub(crate) prim_dz: u32,
    pub(crate) key_width: [i32; 3],
    pub(crate) key_center: [i32; 3],
    pub(crate) key_scale: [i32; 3],
    pub(crate) k: [i32; 6],
    pub(crate) scissor: Scissor,
    pub(crate) color_img: Image,
    pub(crate) z_addr: u32,
    pub(crate) tex_img: Image,
    pub(crate) prim: PrimState,
    pub(crate) tmem: Vec<u8>,
    pub(crate) hidden: Vec<u8>,
    pub(crate) rng: u32,
    /// Derived from the combine mode and cycle type: whether the combiner
    /// reads texel 0 / texel 1 (see `derive_flags`).
    pub(crate) need_tex0: bool,
    pub(crate) need_tex1: bool,
    /// The combiner output depends only on per-primitive constants.
    pub(crate) comb_const: bool,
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
        let mut inp = [[0i32; 4]; NSLOTS];
        inp[S_ONE as usize] = [256; 4];
        let mut r = Self {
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
            tiles: [Tile::default(); 8],
            om: Modes::default(),
            cc: Combine::default(),
            inp,
            fill_color: 0,
            fog: [0; 4],
            blend_color: [0; 4],
            prim_lod_min: 0,
            prim_z: 0,
            prim_dz: 0,
            key_width: [0; 3],
            key_center: [0; 3],
            key_scale: [0; 3],
            k: [0; 6],
            scissor: Scissor::default(),
            color_img: Image::default(),
            z_addr: 0,
            tex_img: Image::default(),
            prim: PrimState::default(),
            tmem: vec![0; 4096],
            hidden: Vec::new(),
            rng: 0x2545_F491,
            need_tex0: false,
            need_tex1: false,
            comb_const: false,
        };
        r.set_other_modes(0);
        r.set_combine(0);
        r
    }

    pub fn reset(&mut self) {
        *self = Self::new();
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

    /// True if there are unprocessed commands between CURRENT and END.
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

    pub fn pending(&self) -> bool {
        self.status & STATUS_FREEZE == 0 && self.current != self.end
    }

    /// The two hidden bits of every 16-bit RDRAM word (one byte per 16-bit
    /// word, values 0..=3), indexed by `byte_address >> 1`. Sized from the
    /// RDRAM slice passed to [`Rdp::run`]; empty before the first `run`.
    pub fn hidden_bits(&self) -> &[u8] {
        &self.hidden
    }

    /// Mutable access to the hidden bits (for an RDRAM owner that wants to
    /// clear them, e.g. on CPU writes).
    pub fn hidden_bits_mut(&mut self) -> &mut [u8] {
        &mut self.hidden
    }

    /// Read-only view of TMEM (4 KiB, byte addressed) for debugging.
    pub fn tmem(&self) -> &[u8] {
        &self.tmem
    }

    fn fetch_word(&self, rdram: &[u8], sp_dmem: &[u8], addr: u32) -> u64 {
        let mut b = [0u8; 8];
        if self.status & STATUS_XBUS_DMEM_DMA != 0 {
            for (i, x) in b.iter_mut().enumerate() {
                *x = *sp_dmem.get(((addr as usize) + i) & 0xFFF).unwrap_or(&0);
            }
        } else {
            let a = (addr & 0x00FF_FFF8) as usize;
            if let Some(s) = rdram.get(a..a + 8) {
                b.copy_from_slice(s);
            }
        }
        u64::from_be_bytes(b)
    }

    /// Process pending commands. Commands are read from `rdram`, or from
    /// `sp_dmem` (4 KiB) when STATUS.XBUS_DMEM_DMA is set. Rendering writes
    /// into `rdram`. Returns true if a DP interrupt (SYNC_FULL) must be raised.
    pub fn run(&mut self, rdram: &mut [u8], sp_dmem: &[u8]) -> bool {
        if self.hidden.len() != rdram.len() / 2 {
            self.hidden = vec![0; rdram.len() / 2];
        }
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
            let w = self.fetch_word(rdram, sp_dmem, self.current);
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
                if self.execute(rdram, &cmd[..self.cmd_len]) {
                    irq = true;
                }
            }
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

    fn execute(&mut self, rdram: &mut [u8], c: &[u64]) -> bool {
        let w = c[0];
        let op = ((w >> 56) & 0x3F) as u8;
        self.work = self.work.wrapping_add(1);
        match op {
            0x08..=0x0F => self.triangle(rdram, c, op),
            0x24 | 0x25 => self.tex_rect(rdram, w, c[1], op == 0x25),
            0x26 => self.status &= !STATUS_TMEM_BUSY, // sync load
            0x27 | 0x28 => {}                         // sync pipe / tile
            0x29 => {
                // The pipeline (and its clock) stops once the work queued so
                // far would have drained.
                self.stop_clock();
                self.status &= !(STATUS_PIPE_BUSY | STATUS_START_GCLK | STATUS_TMEM_BUSY);
                return true;
            }
            0x2A => {
                self.key_width[1] = ((w >> 44) & 0xFFF) as i32;
                self.key_width[2] = ((w >> 32) & 0xFFF) as i32;
                self.key_center[1] = ((w >> 24) & 0xFF) as i32;
                self.key_scale[1] = ((w >> 16) & 0xFF) as i32;
                self.key_center[2] = ((w >> 8) & 0xFF) as i32;
                self.key_scale[2] = (w & 0xFF) as i32;
                self.update_key_slots();
            }
            0x2B => {
                self.key_width[0] = ((w >> 16) & 0xFFF) as i32;
                self.key_center[0] = ((w >> 8) & 0xFF) as i32;
                self.key_scale[0] = (w & 0xFF) as i32;
                self.update_key_slots();
            }
            0x2C => {
                for i in 0..6 {
                    self.k[i] = sext(w >> (45 - 9 * i as u32), 9);
                }
                self.inp[S_K4 as usize] = [self.k[4]; 4];
                self.inp[S_K5 as usize] = [self.k[5]; 4];
            }
            0x2D => {
                self.scissor = Scissor {
                    xh: ((w >> 44) & 0xFFF) as i32,
                    yh: ((w >> 32) & 0xFFF) as i32,
                    field: (w >> 25) & 1 != 0,
                    odd: (w >> 24) & 1 != 0,
                    xl: ((w >> 12) & 0xFFF) as i32,
                    yl: (w & 0xFFF) as i32,
                };
            }
            0x2E => {
                self.prim_z = ((w >> 16) & 0x7FFF) as u32;
                self.prim_dz = (w & 0xFFFF) as u32;
            }
            0x2F => self.set_other_modes(w),
            0x30 => {
                self.status |= STATUS_TMEM_BUSY;
                self.load_tlut(rdram, w);
            }
            0x32 => {
                let t = &mut self.tiles[((w >> 24) & 7) as usize];
                t.sl = ((w >> 44) & 0xFFF) as u16;
                t.tl = ((w >> 32) & 0xFFF) as u16;
                t.sh = ((w >> 12) & 0xFFF) as u16;
                t.th = (w & 0xFFF) as u16;
            }
            0x33 => {
                self.status |= STATUS_TMEM_BUSY;
                self.load_block(rdram, w);
            }
            0x34 => {
                self.status |= STATUS_TMEM_BUSY;
                self.load_tile(rdram, w);
            }
            0x35 => {
                let t = &mut self.tiles[((w >> 24) & 7) as usize];
                t.fmt = ((w >> 53) & 7) as u8;
                t.size = ((w >> 51) & 3) as u8;
                t.line = ((w >> 41) & 0x1FF) as u16;
                t.tmem = ((w >> 32) & 0x1FF) as u16;
                t.palette = ((w >> 20) & 0xF) as u8;
                t.ct = (w >> 19) & 1 != 0;
                t.mt = (w >> 18) & 1 != 0;
                t.mask_t = ((w >> 14) & 0xF) as u8;
                t.shift_t = ((w >> 10) & 0xF) as u8;
                t.cs = (w >> 9) & 1 != 0;
                t.ms = (w >> 8) & 1 != 0;
                t.mask_s = ((w >> 4) & 0xF) as u8;
                t.shift_s = (w & 0xF) as u8;
            }
            0x36 => self.fill_rect(rdram, w),
            0x37 => self.fill_color = w as u32,
            0x38 => self.fog = unpack_rgba(w as u32),
            0x39 => self.blend_color = unpack_rgba(w as u32),
            0x3A => {
                self.prim_lod_min = ((w >> 40) & 0x1F) as i32;
                let f = ((w >> 32) & 0xFF) as i32;
                self.inp[S_PLOD as usize] = [f; 4];
                let c = unpack_rgba(w as u32);
                self.inp[S_PRIM as usize] = c;
                self.inp[S_PRIM_A as usize] = [c[3]; 4];
            }
            0x3B => {
                let c = unpack_rgba(w as u32);
                self.inp[S_ENV as usize] = c;
                self.inp[S_ENV_A as usize] = [c[3]; 4];
            }
            0x3C => self.set_combine(w),
            0x3D => self.tex_img = parse_image(w),
            0x3E => self.z_addr = (w & 0x3FF_FFFF) as u32,
            0x3F => self.color_img = parse_image(w),
            _ => {} // no-op
        }
        false
    }

    fn update_key_slots(&mut self) {
        let c = self.key_center;
        let s = self.key_scale;
        self.inp[S_KCEN as usize] = [c[0], c[1], c[2], 0];
        self.inp[S_KSCALE as usize] = [s[0], s[1], s[2], 0];
    }

    pub(crate) fn set_other_modes(&mut self, w: u64) {
        let b = |n: u32| (w >> n) & 1 != 0;
        let f = |n: u32| ((w >> n) & 3) as u8;
        let m = Modes {
            cycle_type: f(52),
            persp: b(51),
            detail: b(50),
            sharpen: b(49),
            lod_en: b(48),
            en_tlut: b(47),
            tlut_ia: b(46),
            bilerp_sample: b(45),
            mid_texel: b(44),
            bi_lerp0: b(43),
            bi_lerp1: b(42),
            convert_one: b(41),
            key_en: b(40),
            rgb_dither: f(38),
            alpha_dither: f(36),
            m1a: [f(30), f(28)],
            m1b: [f(26), f(24)],
            m2a: [f(22), f(20)],
            m2b: [f(18), f(16)],
            force_blend: b(14),
            alpha_cvg_sel: b(13),
            cvg_x_alpha: b(12),
            z_mode: f(10),
            cvg_dest: f(8),
            color_on_cvg: b(7),
            image_read: b(6),
            z_update: b(5),
            z_compare: b(4),
            aa: b(3),
            z_prim: b(2),
            dither_alpha: b(1),
            alpha_compare: b(0),
            needs_mem_color: false,
        };
        let mut m = m;
        let cycles = if m.cycle_type == 1 { 2 } else { 1 };
        m.needs_mem_color = (0..cycles).any(|c| m.m1a[c] == 1 || m.m2a[c] == 1);
        self.om = m;
        self.derive_flags();
    }

    /// Recompute flags derived from the combine and other modes.
    fn derive_flags(&mut self) {
        let cc = &self.cc;
        let reads = |c: usize, x: u8, xa: u8| {
            [cc.rgb_a[c], cc.rgb_b[c], cc.rgb_c[c], cc.rgb_d[c], cc.a_a[c], cc.a_b[c], cc.a_c[c], cc.a_d[c]]
                .iter()
                .any(|&s| s == x || s == xa)
        };
        if self.om.cycle_type == 1 {
            // Cycle 0: TEXEL0 = texel 0, TEXEL1 = texel 1; cycle 1 swaps them.
            let t1 = reads(0, S_TEX1, S_TEX1_A) || reads(1, S_TEX0, S_TEX0_A);
            let t0 = reads(0, S_TEX0, S_TEX0_A) || reads(1, S_TEX1, S_TEX1_A) || (t1 && self.om.convert_one);
            self.need_tex0 = t0;
            self.need_tex1 = t1;
        } else {
            // One cycle: only the second cycle's combiner runs, both texel
            // inputs read texel 0.
            self.need_tex0 = reads(1, S_TEX0, S_TEX0_A) || reads(1, S_TEX1, S_TEX1_A);
            self.need_tex1 = false;
        }
        // Constant inputs: set only by commands, never per pixel.
        let konst = |s: u8| {
            matches!(s, S_PRIM | S_ENV | S_ONE | S_ZERO | S_KCEN | S_KSCALE | S_K4 | S_K5 | S_PRIM_A | S_ENV_A | S_PLOD)
        };
        let cyc_const = |c: usize, comb_ok: bool| {
            [cc.rgb_a[c], cc.rgb_b[c], cc.rgb_c[c], cc.rgb_d[c], cc.a_a[c], cc.a_b[c], cc.a_c[c], cc.a_d[c]]
                .iter()
                .all(|&s| konst(s) || (comb_ok && (s == S_COMB || s == S_COMB_A)))
        };
        self.comb_const = if self.om.cycle_type == 1 {
            // Cycle 1 may read cycle 0's (then constant) output.
            cyc_const(0, false) && cyc_const(1, true)
        } else {
            cyc_const(1, false)
        };
    }

    pub(crate) fn set_combine(&mut self, w: u64) {
        let g = |sh: u32, bits: u32| ((w >> sh) & ((1 << bits) - 1)) as usize;
        let mut c = Combine {
            rgb_a: [RGB_SUB_A[g(52, 4)], RGB_SUB_A[g(37, 4)]],
            rgb_c: [RGB_MUL[g(47, 5)], RGB_MUL[g(32, 5)]],
            a_a: [ALPHA_ABD[g(44, 3)], ALPHA_ABD[g(21, 3)]],
            a_c: [ALPHA_MUL[g(41, 3)], ALPHA_MUL[g(18, 3)]],
            rgb_b: [RGB_SUB_B[g(28, 4)], RGB_SUB_B[g(24, 4)]],
            rgb_d: [RGB_ADD[g(15, 3)], RGB_ADD[g(6, 3)]],
            a_b: [ALPHA_ABD[g(12, 3)], ALPHA_ABD[g(3, 3)]],
            a_d: [ALPHA_ABD[g(9, 3)], ALPHA_ABD[g(0, 3)]],
            uses_tex: false,
            uses_noise: false,
            uses_lod: false,
        };
        let all = [
            c.rgb_a[0], c.rgb_a[1], c.rgb_b[0], c.rgb_b[1], c.rgb_c[0], c.rgb_c[1], c.rgb_d[0],
            c.rgb_d[1], c.a_a[0], c.a_a[1], c.a_b[0], c.a_b[1], c.a_c[0], c.a_c[1], c.a_d[0],
            c.a_d[1],
        ];
        c.uses_tex = all
            .iter()
            .any(|&s| matches!(s, S_TEX0 | S_TEX1 | S_TEX0_A | S_TEX1_A | S_LOD));
        c.uses_noise = all.contains(&S_NOISE);
        c.uses_lod = all.contains(&S_LOD);
        self.cc = c;
        self.derive_flags();
    }

    #[inline]
    pub(crate) fn rand(&mut self) -> u32 {
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng = x;
        x
    }
}

fn unpack_rgba(c: u32) -> [i32; 4] {
    [(c >> 24) as i32, ((c >> 16) & 0xFF) as i32, ((c >> 8) & 0xFF) as i32, (c & 0xFF) as i32]
}

fn parse_image(w: u64) -> Image {
    Image {
        fmt: ((w >> 53) & 7) as u8,
        size: ((w >> 51) & 3) as u8,
        width: ((w >> 32) & 0x3FF) as u32 + 1,
        addr: (w & 0x3FF_FFFF) as u32,
    }
}

// ---------------------------------------------------------------------------
// RDRAM helpers (all accesses are bounds checked; out-of-range reads give 0
// and out-of-range writes are dropped).

#[inline]
pub(crate) fn rd8(m: &[u8], a: u32) -> u8 {
    *m.get((a & 0x00FF_FFFF) as usize).unwrap_or(&0)
}
#[inline]
pub(crate) fn rd16(m: &[u8], a: u32) -> u16 {
    let a = (a & 0x00FF_FFFE) as usize;
    match m.get(a..a + 2) {
        Some(s) => u16::from_be_bytes([s[0], s[1]]),
        None => 0,
    }
}
#[inline]
pub(crate) fn rd32(m: &[u8], a: u32) -> u32 {
    let a = (a & 0x00FF_FFFC) as usize;
    match m.get(a..a + 4) {
        Some(s) => u32::from_be_bytes([s[0], s[1], s[2], s[3]]),
        None => 0,
    }
}
#[inline]
pub(crate) fn wr8(m: &mut [u8], a: u32, v: u8) {
    if let Some(x) = m.get_mut((a & 0x00FF_FFFF) as usize) {
        *x = v;
    }
}
#[inline]
pub(crate) fn wr32(m: &mut [u8], a: u32, v: u32) {
    let a = (a & 0x00FF_FFFC) as usize;
    if let Some(s) = m.get_mut(a..a + 4) {
        s.copy_from_slice(&v.to_be_bytes());
    }
}
