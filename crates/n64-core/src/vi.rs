//! Video Interface: registers, line/field timing, and frame conversion.

use crate::sys::{System, EV_VI};
use n64_common::*;

pub const VI_HZ: u64 = 48_681_812;
const DEFAULT_LINE_CLOCKS: u32 = 3094;
const DEFAULT_VSYNC: u32 = 525;

pub struct Vi {
    /// CTRL, ORIGIN, WIDTH, V_INTR, V_CURRENT, BURST, V_SYNC, H_SYNC,
    /// H_SYNC_LEAP, H_VIDEO, V_VIDEO, V_BURST, X_SCALE, Y_SCALE.
    pub regs: [u32; 16],
    /// Register snapshot taken at the start of the current field (what the
    /// field being scanned out is built from).
    pub latched: [u32; 16],
    /// Even half-line counter (V_CURRENT without the field bit).
    pub half: u32,
    pub field: u32,
    /// Time of the next line tick, 48.16 fixed point CPU cycles.
    pub next_fp: u64,
    pub frame: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub frame_done: bool,
    /// `latched` holds the registers sampled for the current field.
    pub latch_valid: bool,
}

fn line_fp(line_clocks: u32) -> u64 {
    ((line_clocks as u64 * CPU_HZ) << 16) / VI_HZ
}

impl Vi {
    pub fn new() -> Self {
        Self {
            regs: [0; 16],
            latched: [0; 16],
            half: 0,
            field: 0,
            next_fp: line_fp(DEFAULT_LINE_CLOCKS),
            frame: vec![0; 320 * 240 * 4],
            width: 320,
            height: 240,
            frame_done: false,
            latch_valid: false,
        }
        .with_black()
    }

    fn with_black(mut self) -> Self {
        for p in self.frame.chunks_exact_mut(4) {
            p[3] = 255;
        }
        self
    }

    fn line_clocks(&self) -> u32 {
        let l = self.regs[7] & 0xFFF;
        if l == 0 {
            DEFAULT_LINE_CLOCKS
        } else {
            l + 1
        }
    }

    fn vsync(&self) -> u32 {
        let v = self.regs[6] & 0x3FF;
        if v < 2 {
            DEFAULT_VSYNC
        } else {
            v
        }
    }

    pub fn current(&self) -> u32 {
        if self.regs[0] & 0x40 != 0 {
            self.half | self.field
        } else {
            self.half
        }
    }

    pub fn first_event(&self) -> u64 {
        self.next_fp >> 16
    }

    /// Convert the latched field to RGBA8888.
    /// TODO: anti-aliasing / divot filters, gamma, dither, sub-pixel offsets.
    fn render(&mut self, ram: &mut n64_rdp::Rdram) {
        let r = self.latched;
        let ty = r[0] & 3;
        let (hs, he) = ((r[9] >> 16) & 0x3FF, r[9] & 0x3FF);
        let (vs, ve) = ((r[10] >> 16) & 0x3FF, r[10] & 0x3FF);
        let (xs, ys) = (r[12] & 0xFFF, r[13] & 0xFFF);
        let hv = he.saturating_sub(hs);
        let vv = ve.saturating_sub(vs);
        // The picture is the part of the TV window that H_VIDEO / V_VIDEO
        // enable. The window is 640 pixels by 240 lines per field on NTSC
        // (H 108..748, V 34..514 half-lines) and 640 by 288 on PAL
        // (H 128..768, V 44..620); the frame is that window in framebuffer
        // pixels. libultra's NTSC modes start at half-line 37 and end at
        // 511: 237 lines, one line down, the rest of the window is black.
        // Y_SCALE already spans the whole source image (0x800 for 480i), so
        // interlace must not double the height again.
        let pal = (r[6] & 0x3FF) > 550;
        let (h0, v0, vlines) = if pal { (128i32, 44i32, 288u32) } else { (108, 34, 240) };
        let aw = ((hv * xs) >> 10) as i32;
        let ah = (((vv >> 1) * ys) >> 10) as i32;
        let x0 = ((hs as i32 - h0) * xs as i32) >> 10;
        let y0 = (((vs as i32 - v0) >> 1) * ys as i32) >> 10;
        let mut w = (640 * xs) >> 10;
        let mut h = (vlines * ys) >> 10;
        let valid = aw >= 1 && ah >= 1 && w >= 1 && h >= 1;
        if !valid {
            w = 320;
            h = 240;
        }
        let w = w.min(640);
        let h = h.min(576);
        if w != self.width || h != self.height {
            self.width = w;
            self.height = h;
            self.frame.resize((w * h * 4) as usize, 0);
        }
        let bpp = match ty {
            3 => 4usize,
            2 => 2,
            _ => 0,
        };
        if bpp == 0 || !valid {
            for p in self.frame.chunks_exact_mut(4) {
                p.copy_from_slice(&[0, 0, 0, 255]);
            }
            return;
        }
        let stride = if r[2] & 0xFFF != 0 { (r[2] & 0xFFF) as usize } else { w as usize };
        let origin = (r[1] & 0xFFFFFF) as usize;
        // Only the bytes actually shown are borrowed (and waited for, if
        // the RDP still has to render into them).
        let len = ram.len();
        let lo = origin.min(len);
        let hi = (origin + ((ah as usize - 1) * stride + aw as usize) * bpp).min(len).max(lo);
        let rdram = ram.slice(lo, hi - lo);
        let mut o = 0usize;
        for fy in 0..h as i32 {
            let sy = fy - y0;
            let row = origin.wrapping_add((sy.max(0) as usize) * stride * bpp);
            for fx in 0..w as i32 {
                let sx = fx - x0;
                let px = &mut self.frame[o..o + 4];
                o += 4;
                if sy < 0 || sy >= ah || sx < 0 || sx >= aw {
                    px.copy_from_slice(&[0, 0, 0, 255]);
                    continue;
                }
                let a = row + sx as usize * bpp;
                if a + bpp > len {
                    px.copy_from_slice(&[0, 0, 0, 255]);
                    continue;
                }
                let a = a - lo;
                if bpp == 2 {
                    let p = ((rdram[a] as u32) << 8) | rdram[a + 1] as u32;
                    let (cr, cg, cb) = ((p >> 11) & 31, (p >> 6) & 31, (p >> 1) & 31);
                    px[0] = ((cr << 3) | (cr >> 2)) as u8;
                    px[1] = ((cg << 3) | (cg >> 2)) as u8;
                    px[2] = ((cb << 3) | (cb >> 2)) as u8;
                    px[3] = 255;
                } else {
                    px[0] = rdram[a];
                    px[1] = rdram[a + 1];
                    px[2] = rdram[a + 2];
                    px[3] = 255;
                }
            }
        }
    }
}

impl Default for Vi {
    fn default() -> Self {
        Self::new()
    }
}

impl System {
    pub fn vi_read(&mut self, a: u32) -> u32 {
        let i = ((a >> 2) & 0xF) as usize;
        match i {
            4 => self.vi.current(),
            0..=13 => self.vi.regs[i],
            _ => 0,
        }
    }

    pub fn vi_write(&mut self, a: u32, v: u32) {
        let i = ((a >> 2) & 0xF) as usize;
        self.mi.dirty = true;
        let vi = &mut self.vi;
        match i {
            0 => vi.regs[0] = v & 0xFFFF,
            1 => vi.regs[1] = v & 0xFF_FFFF,
            2 => vi.regs[2] = v & 0xFFF,
            3 => vi.regs[3] = v & 0x3FF,
            4 => self.mi.lower(MI_INTR_VI),
            5 => vi.regs[5] = v,
            6 => vi.regs[6] = v & 0x3FF,
            7 => vi.regs[7] = v & 0x1F_0FFF,
            8 => vi.regs[8] = v & 0x0FFF_0FFF,
            9 | 10 => vi.regs[i] = v & 0x03FF_03FF,
            11 => vi.regs[11] = v,
            12 | 13 => vi.regs[i] = v & 0x0FFF_0FFF,
            _ => {}
        }
    }

    /// One scanline elapsed.
    pub fn vi_event(&mut self) {
        let vi = &mut self.vi;
        vi.half += 2;
        if vi.half >= vi.vsync() {
            vi.half = 0;
            if vi.regs[0] & 0x40 != 0 {
                vi.field ^= 1;
            } else {
                vi.field = 0;
            }
            // End of field: build the frame from the registers latched when
            // this field's active video began.
            if !vi.latch_valid {
                vi.latched = vi.regs;
            }
            vi.render(&mut self.rdram);
            vi.latch_valid = false;
            vi.frame_done = true;
        }
        // The VI samples ORIGIN etc. as active video starts. Games swap
        // buffers in their vertical-interrupt handler just before that, so
        // latching any earlier would show the buffer still being drawn.
        if !vi.latch_valid && vi.half >= ((vi.regs[10] >> 16) & 0x3FE) {
            vi.latched = vi.regs;
            vi.latch_valid = true;
        }
        let hit = (vi.half & !1) == (vi.regs[3] & 0x3FE);
        vi.next_fp += line_fp(vi.line_clocks());
        self.ev[EV_VI] = vi.next_fp >> 16;
        if hit {
            self.mi.raise(MI_INTR_VI);
        }
    }
}
