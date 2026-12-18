//! TMEM: loads (Load Block / Load Tile / Load TLUT) and texel fetch,
//! tile coordinate processing and texture filtering.
//!
//! TMEM is kept as 4 KiB of big-endian bytes. Rows with odd T are stored
//! with their 32-bit words swapped (byte address XOR 4), both on load and on
//! fetch. 32-bit texels are split: R,G in the low half and B,A at +0x800.
//! TLUT entries live in the high half, each entry replicated four times
//! (one per bank), so entry `i` is read at byte 0x800 + i * 8.

use crate::mem::Mem;
use crate::render::Renderer;
use crate::Tile;

// Texel decode kinds (tile size / format / TLUT combinations).
const K4_TLUT: u8 = 0;
const K4_IA: u8 = 1;
const K4_CI: u8 = 2;
const K4_I: u8 = 3;
const K8_TLUT: u8 = 4;
const K8_IA: u8 = 5;
const K8_I: u8 = 6;
const K16_YUV: u8 = 7;
const K16_TLUT: u8 = 8;
const K16_IA: u8 = 9;
const K16_RGBA: u8 = 10;
const K32: u8 = 11;

#[inline]
fn expand5(v: u32) -> i32 {
    ((v << 3) | (v >> 2)) as i32
}

#[inline(always)]
pub(crate) fn rgba16(v: u32) -> [i32; 4] {
    [
        expand5((v >> 11) & 31),
        expand5((v >> 6) & 31),
        expand5((v >> 1) & 31),
        if v & 1 != 0 { 255 } else { 0 },
    ]
}

#[inline(always)]
fn ia16(v: u32) -> [i32; 4] {
    let i = ((v >> 8) & 0xFF) as i32;
    [i, i, i, (v & 0xFF) as i32]
}

/// Tile coordinate processing for one axis: shift, subtract tile origin,
/// clamp, mirror and mask. Returns (integer, integer + 1, 5-bit fraction).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn tile_coord(
    v: i32,
    shift: u8,
    lo: u16,
    hi: u16,
    clamp_en: bool,
    mask: u8,
    mirror: bool,
    copy: bool,
) -> (i32, i32, i32) {
    // The coordinate is a signed 16-bit value before and after the shift.
    let mut v = v as i16 as i32;
    if shift < 11 {
        v >>= shift;
    } else {
        v = v.wrapping_shl(16 - shift as u32) as i16 as i32;
    }
    // "At or past the high edge" is decided on the shifted coordinate, before
    // the tile origin is subtracted, and wins over the negative test. The
    // clamp value is the 10-bit difference of the edges, so a tile whose
    // high edge lies below its low edge clamps to a large value that the
    // mask then wraps (krom's TexturesMaskShiftMirror "flipped" cases).
    let at_max = (v >> 3) >= hi as i32;
    v = v.wrapping_sub((lo as i32) << 3);
    let mut i = v >> 5;
    let mut f = v & 31;
    if !copy && (clamp_en || mask == 0) {
        if at_max {
            i = ((hi as i32 >> 2) - (lo as i32 >> 2)) & 0x3FF;
            f = 0;
        } else if v < 0 {
            i = 0;
            f = 0;
        }
    }
    let mut i1 = i.wrapping_add(1);
    if mask != 0 {
        let m = mask.min(10) as u32;
        let mk = (1i32 << m) - 1;
        if mirror {
            if (i >> m) & 1 != 0 {
                i = !i;
            }
            if (i1 >> m) & 1 != 0 {
                i1 = !i1;
            }
        }
        i &= mk;
        i1 &= mk;
    }
    (i, i1, f)
}

impl Renderer {
    #[inline(always)]
    pub(crate) fn tm16(&self, a: u32) -> u32 {
        let a = (a & 0xFFE) as usize;
        ((self.tmem[a] as u32) << 8) | self.tmem[a + 1] as u32
    }

    #[inline(always)]
    pub(crate) fn tlut_raw(&self, idx: u32) -> u32 {
        self.tm16(0x800 + (idx & 0xFF) * 8)
    }

    #[inline(always)]
    fn tlut(&self, idx: u32) -> [i32; 4] {
        let v = self.tlut_raw(idx);
        if self.om.tlut_ia {
            ia16(v)
        } else {
            rgba16(v)
        }
    }

    // ------------------------------------------------------------------
    // Loads

    fn tile_index(w: u64) -> usize {
        ((w >> 24) & 7) as usize
    }

    pub(crate) fn load_tile(&mut self, m: &Mem, w: u64) {
        let ti = Self::tile_index(w);
        let sl = ((w >> 44) & 0xFFF) as u16;
        let tl = ((w >> 32) & 0xFFF) as u16;
        let sh = ((w >> 12) & 0xFFF) as u16;
        let th = (w & 0xFFF) as u16;
        {
            let t = &mut self.tiles[ti];
            t.sl = sl;
            t.tl = tl;
            t.sh = sh;
            t.th = th;
        }
        let (s0, s1, t0, t1) = ((sl >> 2) as u32, (sh >> 2) as u32, (tl >> 2) as u32, (th >> 2) as u32);
        if s1 < s0 || t1 < t0 {
            return;
        }
        let img = self.tex_img;
        let tile = self.tiles[ti];
        let tb = tile.tmem as u32 * 8;
        let line = tile.line as u32 * 8;
        let width = img.width;
        let n = s1 - s0 + 1;
        for t in t0..=t1 {
            let row = t - t0;
            let swap = if row & 1 != 0 { 4 } else { 0 };
            let drow = tb.wrapping_add(row.wrapping_mul(line));
            let srow = t.wrapping_mul(width);
            match img.size {
                0 => {
                    // 4-bit: copy whole bytes (s0 is expected to be even).
                    let bytes = n.div_ceil(2);
                    let src = img.addr.wrapping_add(srow.wrapping_add(s0) / 2);
                    for i in 0..bytes {
                        let a = ((drow + i) ^ swap) & 0xFFF;
                        self.tmem[a as usize] = m.rd8(src.wrapping_add(i));
                    }
                }
                1 => {
                    let src = img.addr.wrapping_add(srow.wrapping_add(s0));
                    for i in 0..n {
                        let a = ((drow + i) ^ swap) & 0xFFF;
                        self.tmem[a as usize] = m.rd8(src.wrapping_add(i));
                    }
                }
                2 => {
                    let src = img.addr.wrapping_add(srow.wrapping_add(s0).wrapping_mul(2));
                    for i in 0..n {
                        let v = m.rd16(src.wrapping_add(i * 2));
                        let a = (((drow + i * 2) ^ swap) & 0xFFE) as usize;
                        self.tmem[a] = (v >> 8) as u8;
                        self.tmem[a + 1] = v as u8;
                    }
                }
                _ => {
                    let src = img.addr.wrapping_add(srow.wrapping_add(s0).wrapping_mul(4));
                    for i in 0..n {
                        let v = m.rd32(src.wrapping_add(i * 4));
                        let a = (((drow + i * 2) ^ swap) & 0x7FE) as usize;
                        self.tmem[a] = (v >> 24) as u8;
                        self.tmem[a + 1] = (v >> 16) as u8;
                        self.tmem[a | 0x800] = (v >> 8) as u8;
                        self.tmem[(a | 0x800) + 1] = v as u8;
                    }
                }
            }
        }
    }

    pub(crate) fn load_block(&mut self, m: &Mem, w: u64) {
        let ti = Self::tile_index(w);
        let sl = ((w >> 44) & 0xFFF) as u32;
        let tl = ((w >> 32) & 0xFFF) as u32;
        let sh = ((w >> 12) & 0xFFF) as u32;
        let dxt = (w & 0xFFF) as u32;
        {
            let t = &mut self.tiles[ti];
            t.sl = sl as u16;
            t.tl = tl as u16;
            t.sh = sh as u16;
            t.th = dxt as u16;
        }
        if sh < sl {
            return;
        }
        let n = (sh - sl + 1).min(4096);
        let img = self.tex_img;
        let tb = self.tiles[ti].tmem as u32 * 8;
        let first = tl.wrapping_mul(img.width).wrapping_add(sl);
        if img.size == 3 {
            let src = img.addr.wrapping_add(first.wrapping_mul(4));
            for j in 0..n.min(1024) {
                let t = (j / 2).wrapping_mul(dxt);
                let swap = if t & 0x800 != 0 { 4 } else { 0 };
                let v = m.rd32(src.wrapping_add(j * 4));
                let a = (((tb + j * 2) ^ swap) & 0x7FE) as usize;
                self.tmem[a] = (v >> 24) as u8;
                self.tmem[a + 1] = (v >> 16) as u8;
                self.tmem[a | 0x800] = (v >> 8) as u8;
                self.tmem[(a | 0x800) + 1] = v as u8;
            }
            return;
        }
        let bits = [4u32, 8, 16][img.size as usize];
        let src = img.addr.wrapping_add(first.wrapping_mul(bits) / 8);
        let words = ((n * bits).div_ceil(64)).min(512);
        let mut t = 0u32;
        for wi in 0..words {
            let swap = if t & 0x800 != 0 { 4 } else { 0 };
            for b in 0..8 {
                let a = ((tb + wi * 8 + b) ^ swap) & 0xFFF;
                self.tmem[a as usize] = m.rd8(src.wrapping_add(wi * 8 + b));
            }
            t = t.wrapping_add(dxt);
        }
    }

    pub(crate) fn load_tlut(&mut self, m: &Mem, w: u64) {
        let ti = Self::tile_index(w);
        let sl = ((w >> 44) & 0xFFF) as u16;
        let tl = ((w >> 32) & 0xFFF) as u16;
        let sh = ((w >> 12) & 0xFFF) as u16;
        let th = (w & 0xFFF) as u16;
        {
            let t = &mut self.tiles[ti];
            t.sl = sl;
            t.tl = tl;
            t.sh = sh;
            t.th = th;
        }
        let (s0, s1) = ((sl >> 2) as u32, (sh >> 2) as u32);
        if s1 < s0 {
            return;
        }
        let count = (s1 - s0 + 1).min(256);
        let img = self.tex_img;
        let src = img
            .addr
            .wrapping_add(((tl >> 2) as u32).wrapping_mul(img.width).wrapping_add(s0).wrapping_mul(2));
        let tb16 = self.tiles[ti].tmem as u32 * 4;
        for i in 0..count {
            let v = m.rd16(src.wrapping_add(i * 2));
            for k in 0..4 {
                let a = (((tb16 + i * 4 + k) & 0x7FF) * 2) as usize;
                self.tmem[a] = (v >> 8) as u8;
                self.tmem[a + 1] = v as u8;
            }
        }
    }

    // ------------------------------------------------------------------
    // Fetch

    /// Texel decode kind of `tile` under the current other modes (see
    /// [`Rdp::texel`]).
    #[inline]
    fn tex_kind(&self, tile: &Tile) -> u8 {
        let tlut = self.om.en_tlut;
        match tile.size {
            0 => {
                if tlut {
                    K4_TLUT
                } else {
                    match tile.fmt {
                        3 => K4_IA,
                        2 => K4_CI,
                        _ => K4_I,
                    }
                }
            }
            1 => {
                if tlut {
                    K8_TLUT
                } else if tile.fmt == 3 {
                    K8_IA
                } else {
                    K8_I
                }
            }
            2 => {
                if tile.fmt == 1 {
                    K16_YUV
                } else if tlut {
                    K16_TLUT
                } else if matches!(tile.fmt, 3 | 4) {
                    K16_IA
                } else {
                    K16_RGBA
                }
            }
            _ => K32,
        }
    }

    /// Texel row base: (TMEM byte address of row `t`, word swap for odd rows).
    #[inline(always)]
    fn tex_row(tile: &Tile, t: i32) -> (u32, u32) {
        let tb = (tile.tmem as u32 * 8).wrapping_add((t as u32).wrapping_mul(tile.line as u32 * 8));
        (tb, if t & 1 != 0 { 4 } else { 0 })
    }

    /// Fetch and decode one texel of kind `K` at column `s` of the row
    /// `(tb, swap)` from [`Rdp::tex_row`].
    #[inline(always)]
    fn texel<const K: u8>(&self, palette: u8, tb: u32, swap: u32, s: i32) -> [i32; 4] {
        let s = s as u32;
        let tm = &self.tmem;
        match K {
            K4_TLUT | K4_IA | K4_CI | K4_I => {
                let amask = if K == K4_TLUT { 0x7FF } else { 0xFFF };
                let a = (tb.wrapping_add(s >> 1) ^ swap) & amask;
                let b = tm[a as usize] as u32;
                let nib = if s & 1 == 0 { b >> 4 } else { b & 0xF };
                match K {
                    K4_TLUT => self.tlut(((palette as u32) << 4) | nib),
                    K4_IA => {
                        let i = nib >> 1;
                        let i8 = ((i << 5) | (i << 2) | (i >> 1)) as i32;
                        [i8, i8, i8, if nib & 1 != 0 { 255 } else { 0 }]
                    }
                    K4_CI => [(((palette as u32) << 4) | nib) as i32; 4],
                    _ => [(nib * 17) as i32; 4],
                }
            }
            K8_TLUT | K8_IA | K8_I => {
                let amask = if K == K8_TLUT { 0x7FF } else { 0xFFF };
                let a = (tb.wrapping_add(s) ^ swap) & amask;
                let b = tm[a as usize] as u32;
                match K {
                    K8_TLUT => self.tlut(b),
                    K8_IA => {
                        let i = ((b >> 4) * 17) as i32;
                        [i, i, i, ((b & 0xF) * 17) as i32]
                    }
                    _ => [b as i32; 4],
                }
            }
            K16_YUV => {
                // YUV16: texel pairs stored as U Y0 V Y1.
                let a = ((tb.wrapping_add((s & !1).wrapping_mul(2)) ^ swap) & 0xFFC) as usize;
                let u = tm[a] as i32 - 128;
                let v = tm[a + 2] as i32 - 128;
                let y = tm[a + 1 + ((s & 1) as usize) * 2] as i32;
                [u, v, y, y]
            }
            K16_TLUT | K16_IA | K16_RGBA => {
                let amask = if K == K16_TLUT { 0x7FF } else { 0xFFF };
                let a = (tb.wrapping_add(s.wrapping_mul(2)) ^ swap) & amask;
                let v = self.tm16(a);
                match K {
                    K16_TLUT => self.tlut(v >> 8),
                    K16_IA => ia16(v),
                    _ => rgba16(v),
                }
            }
            _ => {
                let a = (tb.wrapping_add(s.wrapping_mul(2)) ^ swap) & 0x7FE;
                let rg = self.tm16(a);
                let ba = self.tm16(a | 0x800);
                [(rg >> 8) as i32, (rg & 0xFF) as i32, (ba >> 8) as i32, (ba & 0xFF) as i32]
            }
        }
    }

    /// Raw texel for Copy mode: returns (value, is_32bit). 4/8-bit texels
    /// go through the TLUT when enabled (yielding a raw 16-bit entry).
    #[inline(always)]
    pub(crate) fn fetch_copy(&self, ti: usize, s: i32, t: i32) -> (u32, bool) {
        let tile = &self.tiles[ti];
        let tb = (tile.tmem as u32 * 8).wrapping_add((t as u32).wrapping_mul(tile.line as u32 * 8));
        let swap = if t & 1 != 0 { 4 } else { 0 };
        let s = s as u32;
        let tlut = self.om.en_tlut;
        match tile.size {
            0 => {
                let a = (tb.wrapping_add(s >> 1) ^ swap) & 0xFFF;
                let b = self.tmem[a as usize] as u32;
                let nib = if s & 1 == 0 { b >> 4 } else { b & 0xF };
                if tlut {
                    (self.tlut_raw(((tile.palette as u32) << 4) | nib), false)
                } else {
                    let b = nib * 17;
                    ((b << 8) | b, false)
                }
            }
            1 => {
                let a = (tb.wrapping_add(s) ^ swap) & 0xFFF;
                let b = self.tmem[a as usize] as u32;
                if tlut {
                    (self.tlut_raw(b), false)
                } else {
                    ((b << 8) | b, false)
                }
            }
            2 => (self.tm16((tb.wrapping_add(s.wrapping_mul(2)) ^ swap) & 0xFFF), false),
            _ => {
                let a = (tb.wrapping_add(s.wrapping_mul(2)) ^ swap) & 0x7FE;
                ((self.tm16(a) << 16) | self.tm16(a | 0x800), true)
            }
        }
    }

    /// YUV -> RGB style conversion with K0..K3 (the texture filter's
    /// "convert" path). Input r,g are signed (U,V), b is Y.
    #[inline]
    pub(crate) fn convert(&self, c: [i32; 4]) -> [i32; 4] {
        let k = &self.k;
        let (u, v, y) = (c[0], c[1], c[2]);
        [
            (y + ((k[0] * v + 0x40) >> 7)).clamp(0, 255),
            (y + ((k[1] * u + k[2] * v + 0x40) >> 7)).clamp(0, 255),
            (y + ((k[3] * u + 0x40) >> 7)).clamp(0, 255),
            y.clamp(0, 255),
        ]
    }

    /// Sample tile `ti` at s10.5 coordinates (s, t). `filter` selects the
    /// texture-filter path (bilerp) versus the colour-convert path.
    pub(crate) fn sample(&self, ti: u8, s: i32, t: i32, filter: bool) -> [i32; 4] {
        let tile = &self.tiles[(ti & 7) as usize];
        let (s0, s1, sf) =
            tile_coord(s, tile.shift_s, tile.sl, tile.sh, tile.cs, tile.mask_s, tile.ms, false);
        let (t0, t1, tf) =
            tile_coord(t, tile.shift_t, tile.tl, tile.th, tile.ct, tile.mask_t, tile.mt, false);
        let c = (s0, s1, sf, t0, t1, tf);
        match self.tex_kind(tile) {
            K4_TLUT => self.sample_k::<K4_TLUT>(tile, c, filter),
            K4_IA => self.sample_k::<K4_IA>(tile, c, filter),
            K4_CI => self.sample_k::<K4_CI>(tile, c, filter),
            K4_I => self.sample_k::<K4_I>(tile, c, filter),
            K8_TLUT => self.sample_k::<K8_TLUT>(tile, c, filter),
            K8_IA => self.sample_k::<K8_IA>(tile, c, filter),
            K8_I => self.sample_k::<K8_I>(tile, c, filter),
            K16_YUV => self.sample_k::<K16_YUV>(tile, c, filter),
            K16_TLUT => self.sample_k::<K16_TLUT>(tile, c, filter),
            K16_IA => self.sample_k::<K16_IA>(tile, c, filter),
            K16_RGBA => self.sample_k::<K16_RGBA>(tile, c, filter),
            _ => self.sample_k::<K32>(tile, c, filter),
        }
    }

    #[inline(always)]
    fn sample_k<const K: u8>(&self, tile: &Tile, c: (i32, i32, i32, i32, i32, i32), filter: bool) -> [i32; 4] {
        let (s0, s1, sf, t0, t1, tf) = c;
        let p = tile.palette;
        let (rb0, sw0) = Self::tex_row(tile, t0);
        if !filter {
            return self.convert(self.texel::<K>(p, rb0, sw0, s0));
        }
        let c0 = self.texel::<K>(p, rb0, sw0, s0);
        if !self.om.bilerp_sample || (sf == 0 && tf == 0) {
            return c0;
        }
        let (rb1, sw1) = Self::tex_row(tile, t1);
        let c1 = self.texel::<K>(p, rb0, sw0, s1);
        let c2 = self.texel::<K>(p, rb1, sw1, s0);
        let mut out = [0i32; 4];
        if self.om.mid_texel && sf == 16 && tf == 16 {
            let c3 = self.texel::<K>(p, rb1, sw1, s1);
            for i in 0..4 {
                out[i] = (c0[i] + c1[i] + c2[i] + c3[i] + 2) >> 2;
            }
        } else if sf + tf >= 32 {
            let c3 = self.texel::<K>(p, rb1, sw1, s1);
            let (is, it) = (32 - sf, 32 - tf);
            for i in 0..4 {
                out[i] = c3[i] + ((is * (c2[i] - c3[i]) + it * (c1[i] - c3[i]) + 16) >> 5);
            }
        } else {
            for i in 0..4 {
                out[i] = c0[i] + ((sf * (c1[i] - c0[i]) + tf * (c2[i] - c0[i]) + 16) >> 5);
            }
        }
        out
    }
}
