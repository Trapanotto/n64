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

    /// Palette entry `idx`, read from its copy `copy` (0..=3). Every entry
    /// is four 16-bit words wide; LoadTLUT writes the colour to all four,
    /// but the texture filter reads a different copy for each of its
    /// texels, which shows when the palette got there some other way.
    #[inline(always)]
    fn tlut(&self, idx: u32, copy: u32) -> [i32; 4] {
        let v = self.tm16(0x800 + (idx & 0xFF) * 8 + (copy & 3) * 2);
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
            if tile.fmt == 1 {
                // YUV tile: the bytes at even offsets (U, V) go to the lower
                // half of TMEM, the ones at odd offsets (Y) to the upper
                // half, so a row of 8 texels is one 64-bit word in each.
                let bits = 4u32 << img.size;
                let bytes = (n * bits).div_ceil(8);
                let src = img.addr.wrapping_add(srow.wrapping_add(s0).wrapping_mul(bits) / 8);
                for j in 0..bytes {
                    let a = (((drow + j / 2) ^ swap) & 0x7FF) as usize;
                    let v = m.rd8(src.wrapping_add(j));
                    self.tmem[if j & 1 == 0 { a } else { a | 0x800 }] = v;
                }
                continue;
            }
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
        if self.tiles[ti].fmt == 1 {
            // YUV tile: split as in load_tile.
            let bits = 4u32 << img.size;
            let src = img.addr.wrapping_add(first.wrapping_mul(bits) / 8);
            let words = ((n * bits).div_ceil(64)).min(1024);
            let mut t = 0u32;
            for wi in 0..words {
                let swap = if t & 0x800 != 0 { 4 } else { 0 };
                for b in 0..8 {
                    let a = (((tb + wi * 4 + b / 2) ^ swap) & 0x7FF) as usize;
                    let v = m.rd8(src.wrapping_add(wi * 8 + b));
                    self.tmem[if b & 1 == 0 { a } else { a | 0x800 }] = v;
                }
                t = t.wrapping_add(dxt);
            }
            return;
        }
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

    /// YUV texel: Y is one byte per texel in the upper half of TMEM, U and
    /// V one 16-bit word per texel pair in the lower half (see the YUV
    /// split in the loaders). `sc` is the column the chroma pair is taken
    /// from; the filter's right-hand texels take it one column further.
    #[inline(always)]
    fn texel_yuv(&self, tb: u32, swap: u32, s: i32, sc: i32) -> [i32; 4] {
        let tm = &self.tmem;
        let ya = (tb.wrapping_add(s as u32) ^ swap) & 0x7FF;
        let ca = ((tb.wrapping_add(sc as u32) & !1) ^ swap) & 0x7FE;
        let y = tm[(ya | 0x800) as usize] as i32;
        let u = tm[ca as usize] as i32 - 128;
        let v = tm[ca as usize + 1] as i32 - 128;
        [u, v, y, y]
    }

    /// Fetch and decode one texel of kind `K` at column `s` of the row
    /// `(tb, swap)` from [`Rdp::tex_row`].
    #[inline(always)]
    fn texel<const K: u8>(&self, palette: u8, tb: u32, swap: u32, s: i32, copy: u32) -> [i32; 4] {
        let s = s as u32;
        let tm = &self.tmem;
        match K {
            K4_TLUT | K4_IA | K4_CI | K4_I => {
                let amask = if K == K4_TLUT { 0x7FF } else { 0xFFF };
                let a = (tb.wrapping_add(s >> 1) ^ swap) & amask;
                let b = tm[a as usize] as u32;
                let nib = if s & 1 == 0 { b >> 4 } else { b & 0xF };
                match K {
                    K4_TLUT => self.tlut(((palette as u32) << 4) | nib, copy),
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
                    K8_TLUT => self.tlut(b, copy),
                    K8_IA => {
                        let i = ((b >> 4) * 17) as i32;
                        [i, i, i, ((b & 0xF) * 17) as i32]
                    }
                    _ => [b as i32; 4],
                }
            }
            K16_YUV => self.texel_yuv(tb, swap, s as i32, s as i32),
            K16_TLUT | K16_IA | K16_RGBA => {
                let amask = if K == K16_TLUT { 0x7FF } else { 0xFFF };
                let a = (tb.wrapping_add(s.wrapping_mul(2)) ^ swap) & amask;
                let v = self.tm16(a);
                match K {
                    K16_TLUT => self.tlut(v >> 8, copy),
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
        // The coefficients act as 2k+1 over 256; the results are 9-bit
        // values in the combiner's range (-128..=383), not clamped here.
        let k = |i: usize| self.k[i] * 2 + 1;
        let (u, v, y) = (c[0], c[1], c[2]);
        let nine = |v: i32| {
            let v = v & 0x1FF;
            if v >= 0x180 { v - 0x200 } else { v }
        };
        [
            nine(y + ((k(0) * v + 0x80) >> 8)),
            nine(y + ((k(1) * u + k(2) * v + 0x80) >> 8)),
            nine(y + ((k(3) * u + 0x80) >> 8)),
            nine(y),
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
        if K == K16_YUV {
            return self.sample_yuv(tile, c, filter);
        }
        let (s0, s1, sf, t0, t1, tf) = c;
        let p = tile.palette;
        let (rb0, sw0) = Self::tex_row(tile, t0);
        // The four-texel path is taken for 2x2 sampling and whenever the
        // palette is on; with point sampling all four are the same texel.
        let quad = self.om.bilerp_sample || self.om.en_tlut;
        let upper = quad && sf + tf >= 32;
        let (s1, t1) = if self.om.bilerp_sample { (s1, t1) } else { (s0, t0) };
        if !filter {
            // Without the filter the upper triangle takes the far texel.
            return if upper {
                let (rb1, sw1) = Self::tex_row(tile, t1);
                self.convert(self.texel::<K>(p, rb1, sw1, s1, 0))
            } else {
                self.convert(self.texel::<K>(p, rb0, sw0, s0, 0))
            };
        }
        // Texel n reads palette copy n, in reverse order in the upper
        // triangle.
        let x = if upper { 3 } else { 0 };
        if !quad || (sf == 0 && tf == 0) {
            return self.texel::<K>(p, rb0, sw0, s0, 0);
        }
        let c0 = self.texel::<K>(p, rb0, sw0, s0, x);
        let (rb1, sw1) = Self::tex_row(tile, t1);
        let c1 = self.texel::<K>(p, rb0, sw0, s1, 1 ^ x);
        let c2 = self.texel::<K>(p, rb1, sw1, s0, 2 ^ x);
        let mut out = [0i32; 4];
        if self.om.mid_texel && sf == 16 && tf == 16 {
            let c3 = self.texel::<K>(p, rb1, sw1, s1, 3 ^ x);
            for i in 0..4 {
                out[i] = (c0[i] + c1[i] + c2[i] + c3[i] + 2) >> 2;
            }
        } else if sf + tf >= 32 {
            let c3 = self.texel::<K>(p, rb1, sw1, s1, 3 ^ x);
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

    /// YUV tiles. Chroma has half the horizontal resolution, so U and V
    /// are filtered with their own fraction and triangle choice.
    fn sample_yuv(&self, tile: &Tile, c: (i32, i32, i32, i32, i32, i32), filter: bool) -> [i32; 4] {
        let (s0, s1, sf, t0, t1, tf) = c;
        let (rb0, sw0) = Self::tex_row(tile, t0);
        if !self.om.bilerp_sample {
            let q = self.texel_yuv(rb0, sw0, s0, s0);
            return if filter { q } else { self.convert(q) };
        }
        let sd = s1 - s0;
        let (rb1, sw1) = Self::tex_row(tile, t1);
        let q0 = self.texel_yuv(rb0, sw0, s0, s0);
        let q1 = self.texel_yuv(rb0, sw0, s1, s1 + sd);
        let q2 = self.texel_yuv(rb1, sw1, s0, s0);
        let q3 = self.texel_yuv(rb1, sw1, s1, s1 + sd);
        let sfc = (sf >> 1) | ((s0 & 1) << 4);
        let upper = sf + tf >= 32;
        let upper_c = sfc + tf >= 32;
        if !filter {
            let y = if upper { q3[2] } else { q0[2] };
            let uv = if upper_c { q3 } else { q0 };
            return self.convert([uv[0], uv[1], y, y]);
        }
        let mid = self.om.mid_texel && tf == 16;
        let mix = |i: usize, f: i32, up: bool| -> i32 {
            if mid && f == 16 {
                (q0[i] + q1[i] + q2[i] + q3[i] + 2) >> 2
            } else if up {
                q3[i] + (((32 - f) * (q2[i] - q3[i]) + (32 - tf) * (q1[i] - q3[i]) + 16) >> 5)
            } else {
                q0[i] + ((f * (q1[i] - q0[i]) + tf * (q2[i] - q0[i]) + 16) >> 5)
            }
        };
        [mix(0, sfc, upper_c), mix(1, sfc, upper_c), mix(2, sf, upper), mix(3, sf, upper)]
    }
}
