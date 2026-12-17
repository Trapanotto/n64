//! Front-end view of the command stream: the subset of RDP state that
//! determines the work model (DPC_CLOCK / PIPEBUSY / TMEM counters) and
//! which RDRAM bytes a command reads and writes. It walks primitive edges
//! with the same code as the renderer (`raster.rs`) but never touches
//! pixels, so it can run on the main thread while renderers lag behind.

#![cfg_attr(not(mt), allow(dead_code))]

use crate::raster::{walk_rect, walk_tri, TriGeom};
use crate::render::{parse_combine, parse_image, parse_modes, parse_scissor};
use crate::*;

/// RDRAM bytes [lo, hi) (24-bit masked addresses).
pub(crate) type Range = (u64, u64);

/// Everything (used when an access range wraps around the 24-bit space).
const ALL: Range = (0, 1 << 24);

#[derive(Clone, Copy, Debug)]
pub(crate) struct PrimAccess {
    /// Colour image bytes read and/or written.
    pub color: Option<Range>,
    /// Z image bytes; written if `z_write`, otherwise only read.
    pub z: Option<Range>,
    pub z_write: bool,
    /// Scanline ownership does not imply address ownership for this
    /// primitive (pixels beyond the image width, wrapped addresses).
    pub spill: bool,
    /// The combiner reads the previous pixel's COMBINED output.
    pub carry: bool,
    /// Colour image address, width, size and Z address used.
    pub key: (u32, u32, u8, u32),
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Access {
    None,
    /// A TMEM load reading these bytes.
    Load(Range),
    Prim(PrimAccess),
}

pub(crate) struct Step {
    /// Work units (RCP cycles) added by the command, including the
    /// command's own unit.
    pub work: u32,
    /// TMEM counter increment.
    pub tmem: u32,
    pub access: Access,
}

#[derive(Clone)]
pub(crate) struct Front {
    om: Modes,
    cc: Combine,
    scissor: Scissor,
    color_img: Image,
    z_addr: u32,
    tex_img: Image,
}

/// Work units of a Fill-mode span.
#[inline]
fn fill_work(y: i32, px0: i32, px1: i32) -> u32 {
    if px1 < px0 || y < 0 || px0 < 0 {
        0
    } else {
        ((px1 - px0 + 1) as u32).div_ceil(4)
    }
}

/// Bounding box of the drawn spans of a primitive.
struct Bbox {
    ly0: i32,
    ly1: i32,
    px0: i32,
    px1: i32,
}

impl Bbox {
    fn new() -> Self {
        Self { ly0: i32::MAX, ly1: i32::MIN, px0: i32::MAX, px1: i32::MIN }
    }
    #[inline(always)]
    fn add(&mut self, y: i32, px0: i32, px1: i32) {
        if px0 <= px1 {
            self.ly0 = self.ly0.min(y);
            self.ly1 = self.ly1.max(y);
            self.px0 = self.px0.min(px0);
            self.px1 = self.px1.max(px1);
        }
    }
    fn empty(&self) -> bool {
        self.ly0 > self.ly1
    }
}

/// Bytes of an image at `base` with `bytes` per pixel and `width` pixels per
/// row covering pixel indices [ly0 * width + px0, ly1 * width + px1]
/// (widened to 4-byte alignment), and whether the range wraps.
fn img_range(base: u32, bytes: u64, width: u32, b: &Bbox) -> (Range, bool) {
    let w = width as u64;
    let lo = base as u64 + (b.ly0 as u64 * w + b.px0 as u64) * bytes;
    let hi = base as u64 + (b.ly1 as u64 * w + b.px1 as u64 + 1) * bytes;
    let (lo, hi) = (lo & !3, (hi + 3) & !3);
    if lo >> 24 != (hi - 1) >> 24 {
        return (ALL, true);
    }
    ((lo & 0xFF_FFFF, ((hi - 1) & 0xFF_FFFF) + 1), false)
}

/// Bytes [base + off, base + off + len) as a masked range.
fn lin_range(base: u32, off: u64, len: u64) -> Range {
    if len == 0 {
        return (0, 0);
    }
    let lo = (base as u64 + off) & !3;
    let hi = (base as u64 + off + len + 3) & !3;
    if lo >> 24 != (hi - 1) >> 24 {
        return ALL;
    }
    (lo & 0xFF_FFFF, ((hi - 1) & 0xFF_FFFF) + 1)
}

impl Front {
    pub(crate) fn new() -> Self {
        Self {
            om: parse_modes(0),
            cc: parse_combine(0),
            scissor: Scissor::default(),
            color_img: Image::default(),
            z_addr: 0,
            tex_img: Image::default(),
        }
    }

    /// Update the tracked state for command `c` and report its work and
    /// memory accesses.
    pub(crate) fn step(&mut self, c: &[u64]) -> Step {
        let w = c[0];
        let op = ((w >> 56) & 0x3F) as u8;
        let mut st = Step { work: 1, tmem: 0, access: Access::None };
        match op {
            0x08..=0x0F => self.triangle(c, &mut st),
            0x24 | 0x25 => {
                let xl = ((w >> 44) & 0xFFF) as i32;
                let yl = ((w >> 32) & 0xFFF) as i32;
                let xh = ((w >> 12) & 0xFFF) as i32;
                let yh = (w & 0xFFF) as i32;
                self.rect(xh, yh, xl, yl, true, &mut st);
            }
            0x36 => {
                let xl = ((w >> 44) & 0xFFF) as i32;
                let yl = ((w >> 32) & 0xFFF) as i32;
                let xh = ((w >> 12) & 0xFFF) as i32;
                let yh = (w & 0xFFF) as i32;
                self.rect(xh, yh, xl, yl, false, &mut st);
            }
            0x2D => self.scissor = parse_scissor(w),
            0x2F => self.om = parse_modes(w),
            0x30 => self.load_tlut(w, &mut st),
            0x33 => self.load_block(w, &mut st),
            0x34 => self.load_tile(w, &mut st),
            0x3C => self.cc = parse_combine(w),
            0x3D => self.tex_img = parse_image(w),
            0x3E => self.z_addr = (w & 0x3FF_FFFF) as u32,
            0x3F => self.color_img = parse_image(w),
            _ => {}
        }
        st
    }

    fn triangle(&self, c: &[u64], st: &mut Step) {
        let g = TriGeom::new(c);
        let ct = self.om.cycle_type;
        let cost = if ct == 1 { 2 } else { 1 };
        let mut bb = Bbox::new();
        let mut work = 0u32;
        walk_tri(&g, &self.scissor, |_| true, |line, e| {
            let (minl, maxr, _, _) = e.bounds();
            let px0 = minl >> 2;
            let px1 = (maxr - 1) >> 2;
            match ct {
                3 => {
                    work = work.wrapping_add(fill_work(line, px0, px1));
                    if fill_work(line, px0, px1) != 0 {
                        bb.add(line, px0, px1);
                    }
                }
                2 => bb.add(line, px0.max(0), px1),
                _ => {
                    work = work.wrapping_add(((px1 - px0 + 1).max(0) as u32) * cost);
                    bb.add(line, px0, px1);
                }
            }
        });
        st.work = st.work.wrapping_add(work);
        st.access = self.prim_access(&bb);
    }

    fn rect(&self, xh: i32, yh: i32, xl: i32, yl: i32, tex: bool, st: &mut Step) {
        let ct = self.om.cycle_type;
        let cost = if ct == 1 { 2 } else { 1 };
        let mut bb = Bbox::new();
        let mut work = 0u32;
        walk_rect(&self.scissor, ct, xh, yh, xl, yl, |_| true, |line, px0, px1, _| match ct {
            3 => {
                let fw = fill_work(line, px0, px1);
                work = work.wrapping_add(fw);
                if fw != 0 {
                    bb.add(line, px0, px1);
                }
            }
            2 => {
                if tex {
                    work = work.wrapping_add(((px1 - px0 + 1).max(0) as u32).div_ceil(4));
                    bb.add(line, px0.max(0), px1);
                }
            }
            _ => {
                work = work.wrapping_add(((px1 - px0 + 1).max(0) as u32) * cost);
                bb.add(line, px0, px1);
            }
        });
        st.work = st.work.wrapping_add(work);
        st.access = self.prim_access(&bb);
    }

    /// Memory touched by a primitive whose drawn spans have bounding box `bb`.
    fn prim_access(&self, bb: &Bbox) -> Access {
        if bb.empty() || bb.ly0 < 0 {
            // (Lines are never negative: the scissor clamps them.)
            return Access::None;
        }
        let om = &self.om;
        let img = &self.color_img;
        let fill_copy = om.cycle_type >= 2;
        let bytes = match img.size {
            1 => 1,
            2 => 2,
            3 => 4,
            _ => 0,
        };
        let mut spill = bb.px1 as u32 >= img.width;
        let color = if bytes != 0 {
            let (r, wrap) = img_range(img.addr, bytes, img.width, bb);
            spill |= wrap;
            Some(r)
        } else {
            None
        };
        let (z, z_write) = if !fill_copy && (om.z_compare || om.z_update) {
            let (r, wrap) = img_range(self.z_addr, 2, img.width, bb);
            spill |= wrap;
            (Some(r), om.z_update)
        } else {
            (None, false)
        };
        let cc = &self.cc;
        let reads_comb = |c: usize| {
            [cc.rgb_a[c], cc.rgb_b[c], cc.rgb_c[c], cc.rgb_d[c], cc.a_a[c], cc.a_b[c], cc.a_c[c], cc.a_d[c]]
                .iter()
                .any(|&s| s == S_COMB || s == S_COMB_A)
        };
        let carry = match om.cycle_type {
            0 => reads_comb(1),
            1 => reads_comb(0),
            _ => false,
        };
        Access::Prim(PrimAccess {
            color,
            z,
            z_write,
            spill,
            carry,
            key: (img.addr, img.width, img.size, self.z_addr),
        })
    }

    fn load_tile(&self, w: u64, st: &mut Step) {
        let sl = ((w >> 44) & 0xFFF) as u32;
        let tl = ((w >> 32) & 0xFFF) as u32;
        let sh = ((w >> 12) & 0xFFF) as u32;
        let th = (w & 0xFFF) as u32;
        let (s0, s1, t0, t1) = (sl >> 2, sh >> 2, tl >> 2, th >> 2);
        if s1 < s0 || t1 < t0 {
            return;
        }
        let n = s1 - s0 + 1;
        st.tmem = n * (t1 - t0 + 1);
        st.work = st.work.wrapping_add(n * (t1 - t0 + 1) / 4);
        let img = &self.tex_img;
        let wd = img.width as u64;
        let (first, last) = (t0 as u64 * wd + s0 as u64, t1 as u64 * wd + s0 as u64);
        let r = match img.size {
            0 => lin_range(img.addr, first / 2, last / 2 - first / 2 + n.div_ceil(2) as u64),
            1 => lin_range(img.addr, first, last - first + n as u64),
            2 => lin_range(img.addr, first * 2, (last - first + n as u64) * 2),
            _ => lin_range(img.addr, first * 4, (last - first + n as u64) * 4),
        };
        st.access = Access::Load(r);
    }

    fn load_block(&self, w: u64, st: &mut Step) {
        let sl = ((w >> 44) & 0xFFF) as u32;
        let tl = ((w >> 32) & 0xFFF) as u32;
        let sh = ((w >> 12) & 0xFFF) as u32;
        if sh < sl {
            return;
        }
        let n = (sh - sl + 1).min(4096);
        st.tmem = n;
        st.work = st.work.wrapping_add(n / 4);
        let img = &self.tex_img;
        let first = tl.wrapping_mul(img.width).wrapping_add(sl);
        let r = if img.size == 3 {
            lin_range(img.addr, first.wrapping_mul(4) as u64, n.min(1024) as u64 * 4)
        } else {
            let bits = [4u32, 8, 16][img.size as usize];
            let words = ((n * bits).div_ceil(64)).min(512);
            lin_range(img.addr, (first.wrapping_mul(bits) / 8) as u64, words as u64 * 8)
        };
        st.access = Access::Load(r);
    }

    fn load_tlut(&self, w: u64, st: &mut Step) {
        let sl = ((w >> 44) & 0xFFF) as u32;
        let tl = ((w >> 32) & 0xFFF) as u32;
        let sh = ((w >> 12) & 0xFFF) as u32;
        let (s0, s1) = (sl >> 2, sh >> 2);
        if s1 < s0 {
            return;
        }
        let count = (s1 - s0 + 1).min(256);
        st.tmem = count;
        let img = &self.tex_img;
        let off = (tl >> 2).wrapping_mul(img.width).wrapping_add(s0).wrapping_mul(2);
        st.access = Access::Load(lin_range(img.addr, off as u64, count as u64 * 2));
    }
}
