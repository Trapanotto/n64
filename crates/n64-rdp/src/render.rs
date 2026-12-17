//! Renderer state and command execution (everything that produces pixels or
//! fills TMEM). The DPC registers, counters and the work model live in the
//! front end (`lib.rs`, `front.rs`); a renderer only executes commands
//! against RDRAM, either inline or on a worker thread (`pool.rs`).

#![cfg_attr(not(mt), allow(dead_code))]

use crate::mem::Mem;
use crate::*;

/// Combiner input slot values carried from the last drawn pixel, with the
/// time stamp of that pixel (see [`Renderer::comb_stamp`]).
#[derive(Clone, Copy, Default)]
pub(crate) struct CombPub {
    pub stamp: u64,
    pub comb: [i32; 4],
    pub comb_a: [i32; 4],
}

#[derive(Clone)]
pub(crate) struct Renderer {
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
    pub(crate) rng: u32,
    /// Primitive counter (seeds the per-pixel noise generator).
    pub(crate) prim_id: u32,
    /// Derived: some per-pixel step draws random numbers (see `pixel_seed`).
    pub(crate) uses_rng: bool,
    /// Derived from the combine mode and cycle type: whether the combiner
    /// reads texel 0 / texel 1 (see `derive_flags`).
    pub(crate) need_tex0: bool,
    pub(crate) need_tex1: bool,
    /// The combiner output depends only on per-primitive constants.
    pub(crate) comb_const: bool,

    /// Scanline ownership: this renderer draws line `y` iff
    /// `y % band_k == band_i`.
    pub(crate) band_k: u32,
    pub(crate) band_i: u32,
    /// Primitives executed so far (64-bit, never wraps in practice).
    pub(crate) prim_seq: u64,
    /// Stamp (`prim_seq << 12 | line + 1`) of the last pixel whose output
    /// went into the COMBINED slot; 0 if none.
    pub(crate) comb_stamp: u64,

    /// Debug builds with the `audit` feature check every memory access of a
    /// command against the ranges the front end reported for it.
    #[cfg(feature = "audit")]
    pub(crate) audit: crate::front::Front,
    #[cfg(feature = "audit")]
    pub(crate) allowed: [(u64, u64, bool); 3],
}

impl Renderer {
    pub(crate) fn new() -> Self {
        let mut inp = [[0i32; 4]; NSLOTS];
        inp[S_ONE as usize] = [256; 4];
        let mut r = Self {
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
            rng: 0x2545_F491,
            prim_id: 0,
            uses_rng: false,
            need_tex0: false,
            need_tex1: false,
            comb_const: false,
            band_k: 1,
            band_i: 0,
            prim_seq: 0,
            comb_stamp: 0,
            #[cfg(feature = "audit")]
            audit: crate::front::Front::new(),
            #[cfg(feature = "audit")]
            allowed: [(0, 0, false); 3],
        };
        r.om = parse_modes(0);
        r.cc = parse_combine(0);
        r.derive_flags();
        r
    }

    /// Current COMBINED slot contents with their stamp.
    pub(crate) fn comb_pub(&self) -> CombPub {
        CombPub { stamp: self.comb_stamp, comb: self.inp[S_COMB as usize], comb_a: self.inp[S_COMB_A as usize] }
    }

    /// Take over the COMBINED slot contents of another renderer.
    pub(crate) fn adopt_comb(&mut self, p: &CombPub) {
        self.comb_stamp = p.stamp;
        self.inp[S_COMB as usize] = p.comb;
        self.inp[S_COMB_A as usize] = p.comb_a;
    }

    /// Execute one command. `solo`: the command is a primitive that only
    /// band 0 draws, on all scanlines (other renderers just count it).
    pub(crate) fn execute(&mut self, m: &Mem, c: &[u64], solo: bool) {
        let w = c[0];
        let op = ((w >> 56) & 0x3F) as u8;
        #[cfg(feature = "audit")]
        let audited = {
            self.audit_begin(c);
            m.with_audit(&self.allowed)
        };
        #[cfg(feature = "audit")]
        let m = &audited;
        if matches!(op, 0x08..=0x0F | 0x24 | 0x25 | 0x36) {
            self.prim_id = self.prim_id.wrapping_add(1);
            self.prim_seq += 1;
            if solo {
                if self.band_i != 0 {
                    return;
                }
                let band = self.band_k;
                self.band_k = 1;
                self.prim(m, c, op);
                self.band_k = band;
            } else {
                self.prim(m, c, op);
            }
            return;
        }
        match op {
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
            0x2D => self.scissor = parse_scissor(w),
            0x2E => {
                self.prim_z = ((w >> 16) & 0x7FFF) as u32;
                self.prim_dz = (w & 0xFFFF) as u32;
            }
            0x2F => {
                self.om = parse_modes(w);
                self.derive_flags();
            }
            0x30 => self.load_tlut(m, w),
            0x32 => {
                let t = &mut self.tiles[((w >> 24) & 7) as usize];
                t.sl = ((w >> 44) & 0xFFF) as u16;
                t.tl = ((w >> 32) & 0xFFF) as u16;
                t.sh = ((w >> 12) & 0xFFF) as u16;
                t.th = (w & 0xFFF) as u16;
            }
            0x33 => self.load_block(m, w),
            0x34 => self.load_tile(m, w),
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
            0x3C => {
                self.cc = parse_combine(w);
                self.derive_flags();
            }
            0x3D => self.tex_img = parse_image(w),
            0x3E => self.z_addr = (w & 0x3FF_FFFF) as u32,
            0x3F => self.color_img = parse_image(w),
            _ => {} // syncs, no-ops
        }
    }

    #[inline(always)]
    fn prim(&mut self, m: &Mem, c: &[u64], op: u8) {
        match op {
            0x24 | 0x25 => self.tex_rect(m, c[0], c[1], op == 0x25),
            0x36 => self.fill_rect(m, c[0]),
            _ => self.triangle(m, c, op),
        }
    }

    fn update_key_slots(&mut self) {
        let c = self.key_center;
        let s = self.key_scale;
        self.inp[S_KCEN as usize] = [c[0], c[1], c[2], 0];
        self.inp[S_KSCALE as usize] = [s[0], s[1], s[2], 0];
    }

    /// Recompute flags derived from the combine and other modes.
    pub(crate) fn derive_flags(&mut self) {
        let om = &self.om;
        self.uses_rng = self.cc.uses_noise
            || om.rgb_dither == 2
            || om.alpha_dither == 2
            || (om.alpha_compare && om.dither_alpha);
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

    /// Seed the noise generator for pixel (x, y) of the current primitive.
    /// Random values depend only on the pixel, the primitive and the order
    /// of draws within the pixel, never on which other pixels were drawn
    /// before (so any subset of scanlines can be rendered independently).
    #[inline]
    pub(crate) fn pixel_seed(&mut self, x: i32, y: i32) {
        let mut h = (x as u32 & 0xFFF) | ((y as u32 & 0xFFF) << 12) ^ self.prim_id.wrapping_mul(0x9E37_79B9);
        h ^= h >> 16;
        h = h.wrapping_mul(0x85EB_CA6B);
        h ^= h >> 13;
        h = h.wrapping_mul(0xC2B2_AE35);
        h ^= h >> 16;
        self.rng = h | 1;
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

    #[cfg(feature = "audit")]
    fn audit_begin(&mut self, c: &[u64]) {
        let st = self.audit.step(c);
        self.allowed = [(0, 0, false); 3];
        match st.access {
            crate::front::Access::None => {}
            crate::front::Access::Load(r) => self.allowed[0] = (r.0, r.1, false),
            crate::front::Access::Prim(p) => {
                if let Some(r) = p.color {
                    self.allowed[0] = (r.0, r.1, true);
                }
                if let Some(r) = p.z {
                    self.allowed[1] = (r.0, r.1, p.z_write);
                }
            }
        }
    }
}

/// Decode Set Other Modes.
pub(crate) fn parse_modes(w: u64) -> Modes {
    let b = |n: u32| (w >> n) & 1 != 0;
    let f = |n: u32| ((w >> n) & 3) as u8;
    let mut m = Modes {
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
    let cycles = if m.cycle_type == 1 { 2 } else { 1 };
    m.needs_mem_color = (0..cycles).any(|c| m.m1a[c] == 1 || m.m2a[c] == 1);
    m
}

/// Decode Set Combine Mode.
pub(crate) fn parse_combine(w: u64) -> Combine {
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
        c.rgb_a[0], c.rgb_a[1], c.rgb_b[0], c.rgb_b[1], c.rgb_c[0], c.rgb_c[1], c.rgb_d[0], c.rgb_d[1],
        c.a_a[0], c.a_a[1], c.a_b[0], c.a_b[1], c.a_c[0], c.a_c[1], c.a_d[0], c.a_d[1],
    ];
    c.uses_tex = all.iter().any(|&s| matches!(s, S_TEX0 | S_TEX1 | S_TEX0_A | S_TEX1_A | S_LOD));
    c.uses_noise = all.contains(&S_NOISE);
    c.uses_lod = all.contains(&S_LOD);
    c
}

pub(crate) fn parse_scissor(w: u64) -> Scissor {
    Scissor {
        xh: ((w >> 44) & 0xFFF) as i32,
        yh: ((w >> 32) & 0xFFF) as i32,
        field: (w >> 25) & 1 != 0,
        odd: (w >> 24) & 1 != 0,
        xl: ((w >> 12) & 0xFFF) as i32,
        yl: (w & 0xFFF) as i32,
    }
}

pub(crate) fn unpack_rgba(c: u32) -> [i32; 4] {
    [(c >> 24) as i32, ((c >> 16) & 0xFF) as i32, ((c >> 8) & 0xFF) as i32, (c & 0xFF) as i32]
}

pub(crate) fn parse_image(w: u64) -> Image {
    Image {
        fmt: ((w >> 53) & 7) as u8,
        size: ((w >> 51) & 3) as u8,
        width: ((w >> 32) & 0x3FF) as u32 + 1,
        addr: (w & 0x3FF_FFFF) as u32,
    }
}
