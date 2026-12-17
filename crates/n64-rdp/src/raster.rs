//! Rasteriser: triangle edge walker, rectangles, span iteration with
//! per-pixel coverage masks, and the Fill / Copy fast paths.
//!
//! Coordinates: Y edges are s11.2 (quarter-pixel sub-scanlines), X edges and
//! slopes s15.16. Each scanline is walked as 4 sub-scanlines; the edge X on a
//! sub-scanline is truncated to quarter pixels and clipped to the scissor.
//! Coverage uses 8 sample points per pixel arranged as a checkerboard on the
//! 4x4 sub-pixel grid: x offsets {0, 2}/4 on even sub-scanlines and {1, 3}/4
//! on odd ones.

use crate::mem::Mem;
use crate::render::Renderer;
use crate::{sext, PrimState, Scissor};

/// Attribute indices.
pub(crate) const A_S: usize = 4;
pub(crate) const A_T: usize = 5;
pub(crate) const A_W: usize = 6;
pub(crate) const A_Z: usize = 7;

/// Sub-scanline edges of one scanline: left/right in quarter pixels.
#[derive(Clone, Copy, Default)]
pub(crate) struct LineEdges {
    pub l: [i32; 4],
    pub r: [i32; 4],
    pub valid: u8,
}

impl LineEdges {
    #[inline]
    pub(crate) fn bounds(&self) -> (i32, i32, i32, i32) {
        // (min left, max right, max left, min right) over valid sub-lines
        let (mut minl, mut maxr, mut maxl, mut minr) = (i32::MAX, i32::MIN, i32::MIN, i32::MAX);
        for s in 0..4 {
            if self.valid & (1 << s) != 0 {
                minl = minl.min(self.l[s]);
                maxr = maxr.max(self.r[s]);
                maxl = maxl.max(self.l[s]);
                minr = minr.min(self.r[s]);
            }
        }
        (minl, maxr, maxl, minr)
    }

    #[inline]
    fn mask(&self, px: i32) -> u8 {
        let mut m = 0u8;
        for s in 0..4 {
            if self.valid & (1 << s) == 0 {
                continue;
            }
            let base = px * 4 + (s as i32 & 1);
            let (l, r) = (self.l[s], self.r[s]);
            if base >= l && base < r {
                m |= 1 << (s * 2);
            }
            if base + 2 >= l && base + 2 < r {
                m |= 1 << (s * 2 + 1);
            }
        }
        m
    }
}

/// Edge parameters of a triangle command.
pub(crate) struct TriGeom {
    flip: bool,
    yl: i32,
    ym: i32,
    yh: i32,
    xl: i64,
    xh: i64,
    xm: i64,
    step_h: i64,
    step_m: i64,
    step_l: i64,
}

impl TriGeom {
    pub(crate) fn new(c: &[u64]) -> Self {
        let w0 = c[0];
        Self {
            flip: (w0 >> 55) & 1 != 0,
            yl: sext(w0 >> 32, 14),
            ym: sext(w0 >> 16, 14),
            yh: sext(w0, 14),
            xl: (c[1] >> 32) as i32 as i64,
            xh: (c[2] >> 32) as i32 as i64,
            xm: (c[3] >> 32) as i32 as i64,
            step_l: ((c[1] as i32) >> 2) as i64,
            step_h: ((c[2] as i32) >> 2) as i64,
            step_m: ((c[3] as i32) >> 2) as i64,
        }
    }
}

#[inline(always)]
fn field_skip(sc: &Scissor, line: i32) -> bool {
    sc.field && ((line & 1) != 0) != sc.odd
}

/// Walk the scanlines of a triangle: calls `f(line, edges)` for every
/// scanline (in increasing order) that `own` accepts and that has a covered
/// sub-scanline. Shared by the renderer and the front end's work model.
#[inline(always)]
pub(crate) fn walk_tri(g: &TriGeom, sc: &Scissor, own: impl Fn(i32) -> bool, mut f: impl FnMut(i32, &LineEdges)) {
    let ystart = g.yh & !3;
    let ytop = g.yh.max(sc.yh);
    let ybot = g.yl.min(sc.yl);
    if ytop >= ybot || sc.xh >= sc.xl {
        return;
    }
    for line in (ytop >> 2)..=((ybot - 1) >> 2) {
        if field_skip(sc, line) || !own(line) {
            continue;
        }
        let mut e = LineEdges::default();
        for s in 0..4 {
            let k = line * 4 + s as i32;
            if k < ytop || k >= ybot {
                continue;
            }
            let xmaj = g.xh + g.step_h * (k - ystart) as i64;
            let xmin = if k < g.ym {
                g.xm + g.step_m * (k - ystart) as i64
            } else {
                g.xl + g.step_l * (k - g.ym) as i64
            };
            let (l, r) = if g.flip { (xmaj, xmin) } else { (xmin, xmaj) };
            let lq = (l >> 14).clamp(sc.xh as i64, sc.xl as i64) as i32;
            let rq = (r >> 14).clamp(sc.xh as i64, sc.xl as i64) as i32;
            if lq < rq {
                e.l[s] = lq;
                e.r[s] = rq;
                e.valid |= 1 << s;
            }
        }
        if e.valid == 0 {
            continue;
        }
        f(line, &e);
    }
}

/// Walk the scanlines of a rectangle (coordinates in quarter pixels):
/// calls `f(line, px0, px1, edges)` for every scanline `own` accepts.
/// In Fill / Copy mode (`cycle_type >= 2`) the edges are unused.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn walk_rect(
    sc: &Scissor,
    cycle_type: u8,
    xh: i32,
    yh: i32,
    xl: i32,
    yl: i32,
    own: impl Fn(i32) -> bool,
    mut f: impl FnMut(i32, i32, i32, &LineEdges),
) {
    if cycle_type >= 2 {
        // Fill / Copy: bottom-right inclusive, whole pixels.
        let px0 = (xh >> 2).max((sc.xh + 3) >> 2);
        let px1 = (xl >> 2).min((sc.xl - 1) >> 2);
        let ly0 = (yh >> 2).max((sc.yh + 3) >> 2);
        let ly1 = (yl >> 2).min((sc.yl - 1) >> 2);
        if px0 > px1 || ly0 > ly1 {
            return;
        }
        let e = LineEdges::default();
        for line in ly0..=ly1 {
            if field_skip(sc, line) || !own(line) {
                continue;
            }
            f(line, px0, px1, &e);
        }
        return;
    }
    let ytop = yh.max(sc.yh);
    let ybot = yl.min(sc.yl);
    let lq = xh.max(sc.xh);
    let rq = xl.min(sc.xl);
    if ytop >= ybot || lq >= rq {
        return;
    }
    for line in (ytop >> 2)..=((ybot - 1) >> 2) {
        if field_skip(sc, line) || !own(line) {
            continue;
        }
        let mut e = LineEdges::default();
        for s in 0..4 {
            let k = line * 4 + s as i32;
            if k >= ytop && k < ybot {
                e.l[s] = lq;
                e.r[s] = rq;
                e.valid |= 1 << s;
            }
        }
        f(line, lq >> 2, (rq - 1) >> 2, &e);
    }
}

impl Renderer {
    /// Triangle commands 0x08..=0x0F.
    pub(crate) fn triangle(&mut self, m: &Mem, c: &[u64], op: u8) {
        let shade = op & 4 != 0;
        let tex = op & 2 != 0;
        let zb = op & 1 != 0;
        let w0 = c[0];
        let max_level = ((w0 >> 51) & 7) as u8;
        let tile = ((w0 >> 48) & 7) as u8;
        let g = TriGeom::new(c);

        let mut a0 = [0i32; 8];
        let mut dx = [0i32; 8];
        let mut de = [0i32; 8];
        let mut dy = [0i32; 8];
        let mut idx = 4;
        let join = |hi: u64, lo: u64, sh: u32| -> i32 {
            ((((hi >> sh) & 0xFFFF) << 16) | ((lo >> sh) & 0xFFFF)) as u32 as i32
        };
        if shade {
            let s = &c[idx..idx + 8];
            for ch in 0..4 {
                let sh = 48 - 16 * ch as u32;
                a0[ch] = join(s[0], s[2], sh);
                dx[ch] = join(s[1], s[3], sh);
                de[ch] = join(s[4], s[6], sh);
                dy[ch] = join(s[5], s[7], sh);
            }
            idx += 8;
        }
        if tex {
            let s = &c[idx..idx + 8];
            for ch in 0..3 {
                let sh = 48 - 16 * ch as u32;
                a0[A_S + ch] = join(s[0], s[2], sh);
                dx[A_S + ch] = join(s[1], s[3], sh);
                de[A_S + ch] = join(s[4], s[6], sh);
                dy[A_S + ch] = join(s[5], s[7], sh);
            }
            idx += 8;
        }
        let mut dzpix = 0;
        if zb {
            a0[A_Z] = (c[idx] >> 32) as i32;
            dx[A_Z] = c[idx] as i32;
            de[A_Z] = (c[idx + 1] >> 32) as i32;
            dy[A_Z] = c[idx + 1] as i32;
            dzpix = ((dx[A_Z].unsigned_abs() as u64 + dy[A_Z].unsigned_abs() as u64) >> 16).min(0xFFFF)
                as u32;
        }
        self.prim = PrimState { dx, dy, tile, max_level, dzpix, rect: false };

        let sc = self.scissor;
        let ystart = g.yh & !3;
        let fill_or_copy = self.om.cycle_type >= 2;
        let (bk, bi) = (self.band_k, self.band_i);
        let own = move |line: i32| bk == 1 || (line as u32) % bk == bi;
        walk_tri(&g, &sc, own, |line, e| {
            let (minl, maxr, _, _) = e.bounds();
            let px0 = minl >> 2;
            let px1 = (maxr - 1) >> 2;
            // Attributes at the first pixel of the span: value on the major
            // edge at the top of this scanline, stepped along X to px0.
            let ly = (line - (ystart >> 2)) as i64;
            let xmaj_line = g.xh + g.step_h * (line * 4 - ystart) as i64;
            let off = ((px0 as i64) << 16) - xmaj_line;
            let mut a = [0i32; 8];
            for i in 0..8 {
                a[i] = (a0[i] as i64).wrapping_add((de[i] as i64).wrapping_mul(ly)).wrapping_add((dx[i] as i64).wrapping_mul(off) >> 16) as i32;
            }
            if fill_or_copy {
                if self.om.cycle_type == 3 {
                    self.fill_span(m, line, px0, px1);
                } else {
                    self.copy_span_tri(m, line, px0, px1, &a);
                }
            } else {
                self.render_span(m, line, px0, px1, e, &mut a);
            }
        });
    }

    /// Walk one span in 1/2-cycle mode.
    fn render_span(&mut self, m: &Mem, y: i32, px0: i32, px1: i32, e: &LineEdges, a: &mut [i32; 8]) {
        // Dispatch to a loop specialised on the main per-mode switches.
        let cconst = self.span_const_comb();
        let k = cconst.unwrap_or([0; 4]);
        let drawn = match (self.om.cycle_type == 1, cconst.is_some(), self.om.z_compare) {
            (false, false, false) => self.span_loop::<false, false, false>(m, y, px0, px1, e, a, k),
            (false, false, true) => self.span_loop::<false, false, true>(m, y, px0, px1, e, a, k),
            (false, true, false) => self.span_loop::<false, true, false>(m, y, px0, px1, e, a, k),
            (false, true, true) => self.span_loop::<false, true, true>(m, y, px0, px1, e, a, k),
            (true, false, false) => self.span_loop::<true, false, false>(m, y, px0, px1, e, a, k),
            (true, false, true) => self.span_loop::<true, false, true>(m, y, px0, px1, e, a, k),
            (true, true, false) => self.span_loop::<true, true, false>(m, y, px0, px1, e, a, k),
            (true, true, true) => self.span_loop::<true, true, true>(m, y, px0, px1, e, a, k),
        };
        if drawn {
            // The COMBINED slot now holds this line's last pixel.
            self.comb_stamp = (self.prim_seq << 12) | (y as u64 & 0xFFF);
        }
    }

    /// Span loop for `pixel` with TWO = 2-cycle mode, CC = constant
    /// combiner output `cconst`, ZC = Z compare enabled. Returns whether any
    /// pixel was processed.
    #[allow(clippy::too_many_arguments)]
    fn span_loop<const TWO: bool, const CC: bool, const ZC: bool>(
        &mut self,
        mem: &Mem,
        y: i32,
        px0: i32,
        px1: i32,
        e: &LineEdges,
        a: &mut [i32; 8],
        cconst: [i32; 4],
    ) -> bool {
        let (_, _, maxl, minr) = e.bounds();
        let all = e.valid == 0xF;
        let dx = self.prim.dx;
        let mut drawn = false;
        for px in px0..=px1 {
            let m = if all && px * 4 >= maxl && px * 4 + 4 <= minr { 0xFF } else { e.mask(px) };
            if m != 0 {
                drawn = true;
                self.pixel::<TWO, CC, ZC>(mem, px, y, m, a, cconst);
            }
            for i in 0..8 {
                a[i] = a[i].wrapping_add(dx[i]);
            }
        }
        drawn
    }

    /// Fill Rectangle (0x36).
    pub(crate) fn fill_rect(&mut self, m: &Mem, w: u64) {
        let xl = ((w >> 44) & 0xFFF) as i32;
        let yl = ((w >> 32) & 0xFFF) as i32;
        let xh = ((w >> 12) & 0xFFF) as i32;
        let yh = (w & 0xFFF) as i32;
        let mut p = PrimState { rect: true, ..Default::default() };
        p.dzpix = 0;
        self.prim = p;
        self.rect(m, xh, yh, xl, yl, [0; 8], None);
    }

    /// Texture Rectangle (0x24) and Texture Rectangle Flip (0x25).
    pub(crate) fn tex_rect(&mut self, m: &Mem, w0: u64, w1: u64, flip: bool) {
        let xl = ((w0 >> 44) & 0xFFF) as i32;
        let yl = ((w0 >> 32) & 0xFFF) as i32;
        let tile = ((w0 >> 24) & 7) as u8;
        let xh = ((w0 >> 12) & 0xFFF) as i32;
        let yh = (w0 & 0xFFF) as i32;
        let s = (w1 >> 48) as i16 as i32;
        let t = (w1 >> 32) as i16 as i32;
        let dsdx = (w1 >> 16) as i16 as i32;
        let dtdy = w1 as i16 as i32;
        // Represent S/T as s15.16 values whose integer part is s10.5; the
        // s5.10 slopes become << 11 in that representation.
        let copy = self.om.cycle_type == 2;
        let xstep_s = if copy { dsdx << 9 } else { dsdx << 11 };
        let mut p = PrimState { rect: true, tile, ..Default::default() };
        if flip {
            p.dy[A_S] = dsdx << 11;
            p.dx[A_T] = if copy { dtdy << 9 } else { dtdy << 11 };
        } else {
            p.dx[A_S] = xstep_s;
            p.dy[A_T] = dtdy << 11;
        }
        self.prim = p;
        let mut a = [0i32; 8];
        a[A_S] = s << 16;
        a[A_T] = t << 16;
        self.rect(m, xh, yh, xl, yl, a, Some(tile));
    }

    /// Common rectangle rasterisation. `a` holds attributes at the pixel
    /// (xh >> 2, yh >> 2); steps come from `self.prim`.
    #[allow(clippy::too_many_arguments)]
    fn rect(&mut self, m: &Mem, xh: i32, yh: i32, xl: i32, yl: i32, a: [i32; 8], tex_tile: Option<u8>) {
        let sc = self.scissor;
        let x0 = xh >> 2;
        let y0 = yh >> 2;
        let dx = self.prim.dx;
        let dy = self.prim.dy;
        let at = |px: i32, line: i32| -> [i32; 8] {
            let mut r = [0i32; 8];
            for i in 0..8 {
                r[i] = (a[i] as i64 + dx[i] as i64 * (px - x0) as i64 + dy[i] as i64 * (line - y0) as i64) as i32;
            }
            r
        };
        let (bk, bi) = (self.band_k, self.band_i);
        let own = move |line: i32| bk == 1 || (line as u32) % bk == bi;
        let ct = self.om.cycle_type;
        walk_rect(&sc, ct, xh, yh, xl, yl, own, |line, px0, px1, e| {
            if ct == 3 {
                self.fill_span(m, line, px0, px1);
            } else if ct == 2 {
                if let Some(tile) = tex_tile {
                    let start = at(px0, line);
                    self.copy_span(m, line, px0, px1, start, tile);
                }
            } else {
                let mut start = at(px0, line);
                self.render_span(m, line, px0, px1, e, &mut start);
            }
        });
    }

    /// Fill mode span: writes the fill colour directly.
    pub(crate) fn fill_span(&mut self, m: &Mem, y: i32, px0: i32, px1: i32) {
        if px1 < px0 || y < 0 || px0 < 0 {
            return;
        }
        let img = self.color_img;
        let row = (y as u32).wrapping_mul(img.width);
        let fc = self.fill_color;
        match img.size {
            2 => {
                // Fast path: the span maps to one contiguous in-range run of
                // RDRAM (no address wrap-around).
                let first = row.wrapping_add(px0 as u32);
                let last = row.wrapping_add(px1 as u32);
                let a0 = img.addr as u64 + first as u64 * 2;
                let a1 = img.addr as u64 + last as u64 * 2;
                if first <= last && a1 < 1 << 32 && a0 >> 24 == a1 >> 24 {
                    let start = (a0 as u32 & 0x00FF_FFFE) as usize;
                    let n = (px1 - px0 + 1) as usize;
                    #[cfg(feature = "audit")]
                    m.audit(start as u32, n as u32 * 2, true);
                    if let Some((dst, hid)) = m.span16(start, n) {
                        let hi = (fc >> 16) as u16;
                        let lo = fc as u16;
                        for (k, (d, h)) in dst.chunks_exact_mut(2).zip(hid.iter_mut()).enumerate() {
                            let v = if (start + k * 2) & 2 == 0 { hi } else { lo };
                            d.copy_from_slice(&v.to_be_bytes());
                            *h = if v & 1 != 0 { 3 } else { 0 };
                        }
                        return;
                    }
                }
                for x in px0..=px1 {
                    let addr = img.addr.wrapping_add(row.wrapping_add(x as u32) * 2) & 0x00FF_FFFE;
                    let v = if addr & 2 == 0 { fc >> 16 } else { fc & 0xFFFF } as u16;
                    m.put16h(addr as usize, v, if v & 1 != 0 { 3 } else { 0 });
                }
            }
            3 => {
                for x in px0..=px1 {
                    let addr = img.addr.wrapping_add(row.wrapping_add(x as u32) * 4);
                    m.wr32(addr, fc);
                }
            }
            1 => {
                for x in px0..=px1 {
                    let addr = img.addr.wrapping_add(row.wrapping_add(x as u32));
                    let v = (fc >> (24 - 8 * (addr & 3))) as u8;
                    m.wr8(addr, v);
                }
            }
            _ => {}
        }
    }

    /// Copy mode span for rectangles. `a` = attributes at px0.
    fn copy_span(&mut self, m: &Mem, y: i32, px0: i32, px1: i32, a: [i32; 8], tile: u8) {
        let dxs = self.prim.dx[A_S];
        let dxt = self.prim.dx[A_T];
        let (mut s, mut t) = (a[A_S], a[A_T]);
        for x in px0..=px1 {
            self.copy_pixel(m, x, y, s >> 16, t >> 16, tile);
            s = s.wrapping_add(dxs);
            t = t.wrapping_add(dxt);
        }
    }

    /// Copy mode span for triangles (non-perspective S/T).
    fn copy_span_tri(&mut self, m: &Mem, y: i32, px0: i32, px1: i32, a: &[i32; 8]) {
        let tile = self.prim.tile;
        let mut a = *a;
        let dx = self.prim.dx;
        for x in px0..=px1 {
            self.copy_pixel(m, x, y, a[A_S] >> 16, a[A_T] >> 16, tile);
            a[A_S] = a[A_S].wrapping_add(dx[A_S]);
            a[A_T] = a[A_T].wrapping_add(dx[A_T]);
        }
    }

    /// Copy one texel (s, t in s10.5) to the framebuffer.
    #[inline(always)]
    fn copy_pixel(&mut self, m: &Mem, x: i32, y: i32, s: i32, t: i32, tile: u8) {
        if x < 0 || y < 0 {
            return;
        }
        let ti = (tile & 7) as usize;
        let tl = self.tiles[ti];
        let (si, _, _) = crate::tmem::tile_coord(s, tl.shift_s, tl.sl, tl.sh, tl.cs, tl.mask_s, tl.ms, true);
        let (tti, _, _) = crate::tmem::tile_coord(t, tl.shift_t, tl.tl, tl.th, tl.ct, tl.mask_t, tl.mt, true);
        let (v, is32) = self.fetch_copy(ti, si, tti);
        let img = self.color_img;
        let idx = (y as u32).wrapping_mul(img.width).wrapping_add(x as u32);
        match img.size {
            2 => {
                let v16 = if is32 {
                    // RGBA8888 -> 5551
                    ((v >> 16) & 0xF800) | ((v >> 13) & 0x07C0) | ((v >> 10) & 0x3E) | ((v >> 7) & 1)
                } else {
                    v & 0xFFFF
                } as u16;
                if self.om.alpha_compare && v16 & 1 == 0 {
                    return;
                }
                let addr = img.addr.wrapping_add(idx * 2) & 0x00FF_FFFE;
                m.put16h(addr as usize, v16, if v16 & 1 != 0 { 3 } else { 0 });
            }
            1 => {
                let b = if is32 { v >> 24 } else { v >> 8 } as u8;
                m.wr8(img.addr.wrapping_add(idx), b);
            }
            3 => {
                let v32 = if is32 {
                    v
                } else {
                    let c = crate::tmem::rgba16(v);
                    ((c[0] as u32) << 24) | ((c[1] as u32) << 16) | ((c[2] as u32) << 8) | c[3] as u32
                };
                if self.om.alpha_compare && v32 & 0xFF == 0 {
                    return;
                }
                m.wr32(img.addr.wrapping_add(idx * 4), v32);
            }
            _ => {}
        }
    }
}
