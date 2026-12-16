//! Per-pixel pipeline for 1-cycle and 2-cycle modes: texture sampling and
//! LOD, colour combiner, chroma key, alpha / coverage handling, alpha
//! compare, Z buffer, blender, dither and framebuffer read/write.

use crate::raster::{A_S, A_T, A_W, A_Z};
use crate::tables::{dz_compress, persp_divide, z_compress, z_decompress, BAYER, MAGIC_SQUARE};
use crate::*;

/// Shade attribute (s15.16) to 0..255 with the 9-bit overflow clamp.
#[inline]
pub(crate) fn clamp_shade(v: i32) -> i32 {
    let x = (v >> 16) & 0x1FF;
    if x & 0x100 != 0 {
        if x & 0x80 != 0 {
            0
        } else {
            255
        }
    } else {
        x
    }
}

/// Combiner 9-bit result: 0x000..0x17F positive, 0x180..0x1FF negative.
#[inline]
fn sext9(v: i32) -> i32 {
    let v = v & 0x1FF;
    if v >= 0x180 {
        v - 0x200
    } else {
        v
    }
}

/// Memory colour read from a 16-bit framebuffer: 5-bit channels are
/// widened with zero low bits (no replication), so re-dithering an
/// unchanged memory colour is stable.
#[inline]
fn expand5(v: u32) -> i32 {
    (v << 3) as i32
}

/// floor(2^32 / d) + 1 for d in 1..=63 (index 0 unused): for 0 <= n < 2^24,
/// (n * BLEND_RECIP[d]) >> 32 == n / d.
static BLEND_RECIP: [u64; 64] = {
    let mut t = [0u64; 64];
    let mut d = 1;
    while d < 64 {
        t[d] = (1u64 << 32) / d as u64 + 1;
        d += 1;
    }
    t
};

/// `num / den` (truncating, as i32 division) for the blender.
#[inline(always)]
fn blend_div(num: i32, recip: u64, den: i32) -> i32 {
    if (num as u32) < 1 << 24 {
        ((num as u64 * recip) >> 32) as i32
    } else {
        num / den
    }
}

impl Rdp {
    #[inline]
    fn texcoord(&self, s: i32, t: i32, w: i32) -> (i32, i32) {
        if self.om.persp && !self.prim.rect {
            persp_divide(s, t, w)
        } else {
            ((s >> 16) as i16 as i32, (t >> 16) as i16 as i32)
        }
    }

    /// LOD computation (approximation of the hardware): the level of detail
    /// is the largest texel step between this pixel and its +x / +y
    /// neighbours. Returns (tile for texel 0, tile for texel 1, lod_frac).
    fn lod(&self, a: &[i32; 8], s: i32, t: i32) -> (u8, u8, i32) {
        let p = &self.prim;
        let (sx, tx) = self.texcoord(
            a[A_S].wrapping_add(p.dx[A_S]),
            a[A_T].wrapping_add(p.dx[A_T]),
            a[A_W].wrapping_add(p.dx[A_W]),
        );
        let (sy, ty) = self.texcoord(
            a[A_S].wrapping_add(p.dy[A_S]),
            a[A_T].wrapping_add(p.dy[A_T]),
            a[A_W].wrapping_add(p.dy[A_W]),
        );
        let mut lod = (sx - s).abs().max((tx - t).abs()).max((sy - s).abs()).max((ty - t).abs());
        lod = lod.min(0x7FFF);
        let om = &self.om;
        if (om.sharpen || om.detail) && lod < self.prim_lod_min {
            lod = self.prim_lod_min;
        }
        let magnify = lod < 32;
        let lvl = if magnify { 0 } else { 31 - ((lod >> 5) as u32).leading_zeros() as i32 };
        let max_level = p.max_level as i32;
        // "Distant" (at or beyond the last level) wins over magnification:
        // with max_level 0 every LOD is distant and lod_frac reads 0xFF.
        let distant = lvl >= max_level;
        let (l_tile, frac) = if distant {
            (max_level, 0xFF)
        } else if magnify {
            let f = (lod << 3) & 0xFF;
            if om.sharpen {
                (0, f | 0x100)
            } else if om.detail {
                (0, f)
            } else {
                (0, 0)
            }
        } else {
            (lvl, ((lod << 3) >> lvl) & 0xFF)
        };
        let base = p.tile as i32;
        let (t0, mut t1) = if om.detail {
            if magnify {
                (base, base + 1)
            } else {
                (base + l_tile + 1, base + l_tile + 2)
            }
        } else {
            (base + l_tile, base + l_tile + 1)
        };
        if distant {
            t1 = t0;
        }
        ((t0 & 7) as u8, (t1 & 7) as u8, sext9(frac))
    }

    #[inline(always)]
    fn combine(&self, c: usize) -> [i32; 4] {
        let cc = &self.cc;
        let inp = &self.inp;
        let mut out = [0i32; 4];
        let (sa, sb, sm, sd) =
            (cc.rgb_a[c] as usize, cc.rgb_b[c] as usize, cc.rgb_c[c] as usize, cc.rgb_d[c] as usize);
        for ch in 0..3 {
            let a = inp[sa][ch];
            let b = inp[sb][ch];
            let m = inp[sm][ch];
            let d = inp[sd][ch];
            out[ch] = sext9(((a - b) * m + (d << 8) + 0x80) >> 8);
        }
        let a = inp[cc.a_a[c] as usize][3];
        let b = inp[cc.a_b[c] as usize][3];
        let m = inp[cc.a_c[c] as usize][3];
        let d = inp[cc.a_d[c] as usize][3];
        out[3] = sext9(((a - b) * m + (d << 8) + 0x80) >> 8);
        out
    }

    /// Chroma key (approximation): per channel the distance from the key
    /// centre, scaled by the key scale, is compared against the key width;
    /// the resulting alpha is 0 inside the key window.
    #[inline]
    fn key_alpha(&self, c: &[i32; 4]) -> i32 {
        let mut k = i32::MIN;
        for ch in 0..3 {
            let d = (c[ch] - self.key_center[ch]).abs();
            k = k.max(((d * self.key_scale[ch]) >> 4) - self.key_width[ch]);
        }
        k.clamp(0, 255)
    }

    #[inline(always)]
    fn set_tex(&mut self, slot: u8, aslot: u8, c: [i32; 4]) {
        self.inp[slot as usize] = c;
        self.inp[aslot as usize] = [c[3]; 4];
    }

    #[inline(always)]
    fn blend_src(&self, sel: u8, pix: &[i32; 3], mem: &[i32; 3]) -> [i32; 3] {
        match sel {
            0 => *pix,
            1 => *mem,
            2 => [self.blend_color[0], self.blend_color[1], self.blend_color[2]],
            _ => [self.fog[0], self.fog[1], self.fog[2]],
        }
    }

    /// One blender cycle. `shift_only`: always blend and normalise by >> 5
    /// (2-cycle first cycle). Otherwise the result is the P input unless
    /// `blend_en`, and divides by (a + b) unless force-blend is set.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn blend(&self, cyc: usize, pix: &[i32; 3], pa: i32, sa: i32, mem: &[i32; 3], mem_a: i32, shift_only: bool, blend_en: bool) -> [i32; 3] {
        let om = &self.om;
        let p = self.blend_src(om.m1a[cyc], pix, mem);
        if !shift_only && !blend_en {
            return p;
        }
        let a = (match om.m1b[cyc] {
            0 => pa,
            1 => self.fog[3],
            2 => sa,
            _ => 0,
        } >> 3)
            & 0x1F;
        let m = self.blend_src(om.m2a[cyc], pix, mem);
        let b = match om.m2b[cyc] {
            0 => 31 - a,
            1 => (mem_a >> 3) & 0x1F,
            2 => 31,
            _ => 0,
        };
        let mut out = [0i32; 3];
        let div = !shift_only && !om.force_blend;
        // den is 1..=63; num / den via an exact reciprocal multiply.
        let recip = BLEND_RECIP[(a + b + 1) as usize & 63];
        for i in 0..3 {
            let num = p[i] * a + m[i] * (b + 1);
            out[i] = if div { blend_div(num, recip, a + b + 1) } else { num >> 5 }.clamp(0, 255);
        }
        out
    }

    /// Read memory colour and coverage at framebuffer pixel index `idx`.
    #[inline(always)]
    fn fb_read(&self, rdram: &[u8], idx: u32) -> ([i32; 3], i32) {
        let img = &self.color_img;
        let om = &self.om;
        match img.size {
            2 => {
                let addr = img.addr.wrapping_add(idx.wrapping_mul(2)) & 0x00FF_FFFE;
                let c = rd16(rdram, addr) as u32;
                let col = if om.needs_mem_color {
                    [expand5(c >> 11), expand5((c >> 6) & 31), expand5((c >> 1) & 31)]
                } else {
                    [0; 3]
                };
                let cvg = if om.image_read {
                    let h = *self.hidden.get((addr >> 1) as usize).unwrap_or(&0) as u32;
                    (((c & 1) << 2) | h) as i32
                } else {
                    7
                };
                (col, cvg)
            }
            3 => {
                let c = rd32(rdram, img.addr.wrapping_add(idx.wrapping_mul(4)));
                let col = [(c >> 24) as i32, ((c >> 16) & 0xFF) as i32, ((c >> 8) & 0xFF) as i32];
                let cvg = if om.image_read { ((c >> 5) & 7) as i32 } else { 7 };
                (col, cvg)
            }
            1 => {
                let b = rd8(rdram, img.addr.wrapping_add(idx)) as i32;
                ([b, b, b], 7)
            }
            _ => ([0; 3], 7),
        }
    }

    #[inline(always)]
    fn fb_write(&mut self, rdram: &mut [u8], idx: u32, x: i32, y: i32, c: [i32; 3], cvg: i32, color: bool) {
        let img = self.color_img;
        match img.size {
            2 => {
                let addr = img.addr.wrapping_add(idx.wrapping_mul(2)) & 0x00FF_FFFE;
                let mut c = c;
                let d = match self.om.rgb_dither {
                    0 => MAGIC_SQUARE[(y & 3) as usize][(x & 3) as usize] as i32,
                    1 => BAYER[(y & 3) as usize][(x & 3) as usize] as i32,
                    2 => (self.rand() & 7) as i32,
                    _ => 8,
                };
                if d < 8 {
                    for v in c.iter_mut() {
                        if (*v & 7) > d && *v < 0xF8 {
                            *v += 8;
                        }
                    }
                }
                let cb = ((cvg >> 2) & 1) as u16;
                let i = addr as usize;
                if let Some(s) = rdram.get_mut(i..i + 2) {
                    let v = if color {
                        (((c[0] as u16) >> 3) << 11) | (((c[1] as u16) >> 3) << 6) | (((c[2] as u16) >> 3) << 1) | cb
                    } else {
                        (u16::from_be_bytes([s[0], s[1]]) & !1) | cb
                    };
                    s.copy_from_slice(&v.to_be_bytes());
                    if let Some(h) = self.hidden.get_mut(i >> 1) {
                        *h = (cvg & 3) as u8;
                    }
                }
            }
            3 => {
                let addr = img.addr.wrapping_add(idx.wrapping_mul(4));
                if color {
                    let v = ((c[0] as u32) << 24) | ((c[1] as u32) << 16) | ((c[2] as u32) << 8) | (((cvg & 7) as u32) << 5);
                    wr32(rdram, addr, v);
                } else {
                    wr8(rdram, addr.wrapping_add(3), ((cvg & 7) << 5) as u8);
                }
            }
            1 => {
                if color {
                    wr8(rdram, img.addr.wrapping_add(idx), c[0] as u8);
                }
            }
            _ => {}
        }
    }

    /// Combiner output for the current span if it does not vary per pixel
    /// (see `Rdp::comb_const`): computed exactly as `shade_tex_combine`
    /// would, without disturbing the COMBINED slot (which carries the
    /// previous pixel's output).
    pub(crate) fn span_const_comb(&mut self) -> Option<[i32; 4]> {
        if !self.comb_const {
            return None;
        }
        let saved = (self.inp[S_COMB as usize], self.inp[S_COMB_A as usize]);
        let c = if self.om.cycle_type == 1 {
            let c0 = self.combine(0);
            self.inp[S_COMB as usize] = c0;
            self.inp[S_COMB_A as usize] = [c0[3]; 4];
            self.combine(1)
        } else {
            self.combine(1)
        };
        (self.inp[S_COMB as usize], self.inp[S_COMB_A as usize]) = saved;
        Some(c)
    }

    /// Shade, texturing and colour combiner for one pixel (the general
    /// path). Returns the unclamped combiner output.
    #[inline(always)]
    fn shade_tex_combine(&mut self, a: &[i32; 8], two: bool) -> [i32; 4] {
        let shade = [clamp_shade(a[0]), clamp_shade(a[1]), clamp_shade(a[2]), clamp_shade(a[3])];
        self.inp[S_SHADE as usize] = shade;
        self.inp[S_SHADE_A as usize] = [shade[3]; 4];

        // Texturing
        let mut tex0 = [0i32; 4];
        let mut tex1 = [0i32; 4];
        if self.cc.uses_tex {
            let (s, t) = self.texcoord(a[A_S], a[A_T], a[A_W]);
            // LOD_FRACTION is computed whenever LOD is enabled or the
            // combiner reads it; tile selection only changes with lod_en.
            let (t0, t1) = if self.om.lod_en || self.cc.uses_lod {
                let (t0, t1, lf) = self.lod(a, s, t);
                self.inp[S_LOD as usize] = [lf; 4];
                if self.om.lod_en {
                    (t0, t1)
                } else {
                    (self.prim.tile, (self.prim.tile + 1) & 7)
                }
            } else {
                (self.prim.tile, (self.prim.tile + 1) & 7)
            };
            // Sampling is pure: texels the combiner never reads are skipped
            // (their slots are still written, with unused values).
            if self.need_tex0 {
                tex0 = self.sample(t0, s, t, self.om.bi_lerp0);
            }
            tex1 = if two {
                if !self.need_tex1 {
                    [0; 4]
                } else if self.om.convert_one {
                    self.convert(tex0)
                } else {
                    self.sample(t1, s, t, self.om.bi_lerp1)
                }
            } else {
                tex0
            };
        }
        self.noise();

        // Colour combiner
        if two {
            self.set_tex(S_TEX0, S_TEX0_A, tex0);
            self.set_tex(S_TEX1, S_TEX1_A, tex1);
            let c0 = self.combine(0);
            self.inp[S_COMB as usize] = c0;
            self.inp[S_COMB_A as usize] = [c0[3]; 4];
            // In the second cycle TEXEL0 reads texel 1 and TEXEL1 reads the
            // next pixel's texel 0 (approximated by this pixel's texel 0).
            self.set_tex(S_TEX0, S_TEX0_A, tex1);
            self.set_tex(S_TEX1, S_TEX1_A, tex0);
            self.combine(1)
        } else {
            self.set_tex(S_TEX0, S_TEX0_A, tex0);
            self.set_tex(S_TEX1, S_TEX1_A, tex0);
            self.combine(1)
        }
    }

    #[inline(always)]
    fn noise(&mut self) {
        if self.cc.uses_noise {
            let n = (((self.rand() & 7) << 6) | 0x20) as i32;
            self.inp[S_NOISE as usize] = [n; 4];
        }
    }

    /// Process one pixel with coverage `mask` and interpolated attributes.
    /// TWO = 2-cycle mode; CC = the combiner output is the span constant
    /// `cconst`; ZC = om.z_compare.
    #[inline(always)]
    pub(crate) fn pixel<const TWO: bool, const CC: bool, const ZC: bool>(
        &mut self,
        rdram: &mut [u8],
        x: i32,
        y: i32,
        mask: u8,
        a: &[i32; 8],
        cconst: [i32; 4],
    ) {
        let two = TWO;
        let comb = if CC {
            self.noise();
            cconst
        } else {
            self.shade_tex_combine(a, two)
        };
        let comb = [comb[0].clamp(0, 255), comb[1].clamp(0, 255), comb[2].clamp(0, 255), comb[3].clamp(0, 255)];
        self.inp[S_COMB as usize] = comb;
        self.inp[S_COMB_A as usize] = [comb[3]; 4];

        // Alpha and coverage
        let om = self.om;
        let mut alpha = comb[3];
        if om.key_en {
            alpha = self.key_alpha(&comb);
        }
        let mut cvg = mask.count_ones() as i32;
        let adith = match om.alpha_dither {
            0 => MAGIC_SQUARE[(y & 3) as usize][(x & 3) as usize] as i32,
            1 => 7 - MAGIC_SQUARE[(y & 3) as usize][(x & 3) as usize] as i32,
            2 => (self.rand() & 7) as i32,
            _ => 4,
        };
        let mut pix_alpha = alpha;
        if om.cvg_x_alpha {
            let tmp = (alpha * cvg + adith) >> 3;
            cvg = (tmp >> 5) & 0xF;
            if om.alpha_cvg_sel {
                pix_alpha = tmp.min(255);
            }
        } else if om.alpha_cvg_sel {
            pix_alpha = (cvg << 5).min(255);
        }
        if om.alpha_compare {
            let th = if om.dither_alpha { (self.rand() & 0xFF) as i32 } else { self.blend_color[3] };
            if alpha < th {
                return;
            }
        }
        // Write gate: with anti-aliasing the pixel is only written (colour
        // and Z) if its coverage, after coverage x alpha, is non-zero; without
        // anti-aliasing only if the pixel's first sample point (sub-scanline
        // 0, x offset 0) is covered.
        if if om.aa { cvg == 0 } else { mask & 1 == 0 } {
            return;
        }

        // Memory
        let img = self.color_img;
        let idx = (y as u32).wrapping_mul(img.width).wrapping_add(x as u32);
        let (mem, memcvg) = if om.needs_mem_color || om.image_read {
            self.fb_read(rdram, idx)
        } else {
            ([0; 3], 7)
        };

        // Z buffer
        let (sz, dz) = if om.z_prim {
            (self.prim_z << 3, self.prim_dz)
        } else {
            ((a[A_Z] >> 13).clamp(0, 0x3FFFF) as u32, self.prim.dzpix)
        };
        let dz_enc = dz_compress(dz);
        let zaddr = self.z_addr.wrapping_add(idx.wrapping_mul(2)) & 0x00FF_FFFE;
        let overflow;
        let blend_en;
        if ZC {
            let zw = rd16(rdram, zaddr) as u32;
            let zh = *self.hidden.get((zaddr >> 1) as usize).unwrap_or(&0) as u32;
            let oz = z_decompress(zw >> 2);
            let dzmem = 1u32 << (((zw & 3) << 2) | zh);
            let dzmax = (dzmem.max(1 << dz_enc)) << 3;
            let max = (zw >> 2) == 0x3FFF;
            let infront = sz < oz;
            let farther = sz + dzmax >= oz;
            let nearer = sz <= oz + dzmax;
            overflow = ((memcvg + cvg) & 8) != 0;
            blend_en = om.force_blend || (!overflow && om.aa && farther);
            let pass = match om.z_mode {
                0 => max || if overflow { infront } else { nearer },
                1 => {
                    if infront && farther && overflow {
                        let scale = (((oz - sz) << 3) / dzmax.max(1)) as i32;
                        cvg = ((cvg * scale) >> 3).clamp(1, 8);
                        true
                    } else {
                        max || if overflow { infront } else { nearer }
                    }
                }
                2 => max || infront,
                _ => farther && nearer && !max,
            };
            if !pass {
                return;
            }
        } else {
            overflow = ((memcvg + cvg) & 8) != 0;
            blend_en = om.force_blend || (!overflow && om.aa);
        }

        // Blender
        let sa = clamp_shade(a[3]);
        let pix = [comb[0], comb[1], comb[2]];
        let mem_a = memcvg << 5;
        let out = if two {
            let b0 = self.blend(0, &pix, pix_alpha, sa, &mem, mem_a, true, true);
            self.blend(1, &b0, pix_alpha, sa, &mem, mem_a, false, blend_en)
        } else {
            self.blend(0, &pix, pix_alpha, sa, &mem, mem_a, false, blend_en)
        };

        // Coverage destination
        let fcvg = match om.cvg_dest {
            0 => {
                let v = if blend_en { cvg + memcvg } else { cvg - 1 };
                if v & 8 != 0 {
                    7
                } else {
                    v & 7
                }
            }
            1 => (cvg + memcvg) & 7,
            2 => 7,
            _ => memcvg,
        };
        let color_write = !(om.color_on_cvg && !overflow);
        self.fb_write(rdram, idx, x, y, out, fcvg, color_write);

        if om.z_update {
            let zv = ((z_compress(sz) << 2) | (dz_enc >> 2)) as u16;
            let i = zaddr as usize;
            if let Some(s) = rdram.get_mut(i..i + 2) {
                s.copy_from_slice(&zv.to_be_bytes());
                if let Some(h) = self.hidden.get_mut(i >> 1) {
                    *h = (dz_enc & 3) as u8;
                }
            }
        }
    }
}

#[cfg(test)]
mod blend_div_tests {
    #[test]
    fn reciprocal_division_is_exact() {
        for d in 1..64i32 {
            let r = super::BLEND_RECIP[d as usize];
            for n in (0..1 << 16).chain([(1 << 24) - 1, (1 << 24) - 64, -1, -500, i32::MAX, i32::MIN]) {
                assert_eq!(super::blend_div(n, r, d), n / d, "{n} / {d}");
            }
        }
    }
}
