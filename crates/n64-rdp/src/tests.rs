use crate::*;

const RAM: usize = 1 << 20;
const CMD: u32 = 0x1000;
const FB: u32 = 0x10000;
const ZB: u32 = 0x40000;
const TEX: u32 = 0x80000;
const W: u32 = 64;

// ---- command builders ----------------------------------------------------

fn color_image(size: u64, width: u64, addr: u32) -> u64 {
    (0x3F << 56) | (size << 51) | ((width - 1) << 32) | addr as u64
}
fn tex_image(fmt: u64, size: u64, width: u64, addr: u32) -> u64 {
    (0x3D << 56) | (fmt << 53) | (size << 51) | ((width - 1) << 32) | addr as u64
}
fn mask_image(addr: u32) -> u64 {
    (0x3E << 56) | addr as u64
}
fn scissor(xh: u64, yh: u64, xl: u64, yl: u64) -> u64 {
    (0x2D << 56) | (xh << 44) | (yh << 32) | (xl << 12) | yl
}
fn fill_color(c: u32) -> u64 {
    (0x37 << 56) | c as u64
}
fn prim_color(c: u32) -> u64 {
    (0x3A << 56) | c as u64
}
fn fill_rect(xh: u64, yh: u64, xl: u64, yl: u64) -> u64 {
    (0x36 << 56) | (xl << 44) | (yl << 32) | (xh << 12) | yh
}
const SYNC_FULL: u64 = 0x29 << 56;

/// Other modes from (cycle type, high flags, low word).
fn other_modes(cycle: u64, hi: u64, lo: u64) -> u64 {
    (0x2F << 56) | (cycle << 52) | hi | lo
}
// hi flags
const BI_LERP: u64 = (1 << 43) | (1 << 42);
const EN_TLUT: u64 = 1 << 47;
const NO_DITHER: u64 = (3 << 38) | (3 << 36);
// lo flags
const FORCE_BLEND: u64 = 1 << 14;
const IMAGE_READ: u64 = 1 << 6;
const Z_UPDATE: u64 = 1 << 5;
const Z_COMPARE: u64 = 1 << 4;
fn blend_mux(m1a: u64, m1b: u64, m2a: u64, m2b: u64) -> u64 {
    (m1a << 30) | (m1b << 26) | (m2a << 22) | (m2b << 18)
}

/// Combine mode with the same equation in both cycles:
/// rgb (a - b) * c + d, alpha (aa - ab) * ac + ad.
fn combine(a: u64, b: u64, c: u64, d: u64, aa: u64, ab: u64, ac: u64, ad: u64) -> u64 {
    (0x3C << 56)
        | (a << 52)
        | (c << 47)
        | (aa << 44)
        | (ac << 41)
        | (a << 37)
        | (c << 32)
        | (b << 28)
        | (b << 24)
        | (aa << 21)
        | (ac << 18)
        | (d << 15)
        | (ab << 12)
        | (ad << 9)
        | (d << 6)
        | (ab << 3)
        | ad
}
/// Combiner output = input `d` (rgb) and `ad` (alpha).
fn combine_pass(d: u64, ad: u64) -> u64 {
    combine(8, 8, 16, d, 7, 7, 7, ad)
}

fn set_tile(fmt: u64, size: u64, line: u64, tmem: u64, tile: u64) -> u64 {
    (0x35 << 56) | (fmt << 53) | (size << 51) | (line << 41) | (tmem << 32) | (tile << 24)
}
fn load_tile(tile: u64, sl: u64, tl: u64, sh: u64, th: u64) -> u64 {
    (0x34 << 56) | (sl << 44) | (tl << 32) | (tile << 24) | (sh << 12) | th
}
fn load_tlut(tile: u64, n: u64) -> u64 {
    (0x30 << 56) | (tile << 24) | (((n - 1) << 2) << 12)
}
fn tex_rect(tile: u64, xh: u64, yh: u64, xl: u64, yl: u64, s: i16, t: i16, dsdx: i16, dtdy: i16) -> [u64; 2] {
    [
        (0x24 << 56) | (xl << 44) | (yl << 32) | (tile << 24) | (xh << 12) | yh,
        ((s as u16 as u64) << 48) | ((t as u16 as u64) << 32) | ((dsdx as u16 as u64) << 16) | dtdy as u16 as u64,
    ]
}

/// Edge words for a triangle (y in quarter pixels, x in s15.16).
#[allow(clippy::too_many_arguments)]
fn tri_edges(op: u64, lft: bool, yl: i32, ym: i32, yh: i32, xl: i32, dxl: i32, xh: i32, dxh: i32, xm: i32, dxm: i32) -> Vec<u64> {
    vec![
        (op << 56)
            | ((lft as u64) << 55)
            | (((yl as u64) & 0x3FFF) << 32)
            | (((ym as u64) & 0x3FFF) << 16)
            | ((yh as u64) & 0x3FFF),
        ((xl as u32 as u64) << 32) | dxl as u32 as u64,
        ((xh as u32 as u64) << 32) | dxh as u32 as u64,
        ((xm as u32 as u64) << 32) | dxm as u32 as u64,
    ]
}

/// A "triangle" covering the axis-aligned box [x0, x1) x [y0, y1) pixels.
fn box_tri(op: u64, x0: i32, y0: i32, x1: i32, y1: i32) -> Vec<u64> {
    tri_edges(op, true, y1 * 4, y1 * 4, y0 * 4, x1 << 16, 0, x0 << 16, 0, x1 << 16, 0)
}

/// Shade block: per channel (value, dx, de, dy) as s15.16.
fn shade_block(v: [[i32; 4]; 4]) -> Vec<u64> {
    // v[ch] = [value, dx, de, dy]
    let pack = |f: &dyn Fn(i32) -> u64, k: usize| -> u64 {
        (f(v[0][k]) << 48) | (f(v[1][k]) << 32) | (f(v[2][k]) << 16) | f(v[3][k])
    };
    let hi = |x: i32| ((x as u32) >> 16) as u64;
    let lo = |x: i32| ((x as u32) & 0xFFFF) as u64;
    vec![pack(&hi, 0), pack(&hi, 1), pack(&lo, 0), pack(&lo, 1), pack(&hi, 2), pack(&hi, 3), pack(&lo, 2), pack(&lo, 3)]
}

fn z_block(z: i32, dzdx: i32, dzde: i32, dzdy: i32) -> Vec<u64> {
    vec![((z as u32 as u64) << 32) | dzdx as u32 as u64, ((dzde as u32 as u64) << 32) | dzdy as u32 as u64]
}

// ---- harness -------------------------------------------------------------

struct H {
    rdp: Rdp,
    ram: Rdram,
    dmem: Vec<u8>,
}

impl H {
    fn new() -> Self {
        Self { rdp: Rdp::new(), ram: Rdram::new(RAM), dmem: vec![0; 4096] }
    }
    /// Write commands at CMD and run them. Returns the interrupt flag.
    fn exec(&mut self, cmds: &[u64]) -> bool {
        for (i, c) in cmds.iter().enumerate() {
            let a = CMD as usize + i * 8;
            self.ram.bytes_mut()[a..a + 8].copy_from_slice(&c.to_be_bytes());
        }
        self.rdp.write_reg(DPC_START, CMD);
        self.rdp.write_reg(DPC_END, CMD + cmds.len() as u32 * 8);
        assert!(self.rdp.pending());
        let irq = self.rdp.run(&mut self.ram, &self.dmem);
        assert!(!self.rdp.pending());
        irq
    }
    fn px16(&mut self, x: u32, y: u32) -> u16 {
        let a = (FB + (y * W + x) * 2) as usize;
        let r = self.ram.bytes();
        u16::from_be_bytes([r[a], r[a + 1]])
    }
    fn px32(&mut self, x: u32, y: u32) -> u32 {
        let a = (FB + (y * W + x) * 4) as usize;
        let r = self.ram.bytes();
        u32::from_be_bytes([r[a], r[a + 1], r[a + 2], r[a + 3]])
    }
    fn hidden16(&mut self, x: u32, y: u32) -> u8 {
        self.ram.hidden_bits()[((FB + (y * W + x) * 2) >> 1) as usize]
    }
    fn put16(&mut self, addr: u32, v: u16) {
        self.ram.bytes_mut()[addr as usize..addr as usize + 2].copy_from_slice(&v.to_be_bytes());
    }
}

fn setup16() -> Vec<u64> {
    vec![color_image(2, W as u64, FB), scissor(0, 0, W as u64 * 4, W as u64 * 4)]
}

// ---- tests ---------------------------------------------------------------

#[test]
fn command_lengths() {
    let expect = [(0x08, 4), (0x09, 6), (0x0A, 12), (0x0B, 14), (0x0C, 12), (0x0D, 14), (0x0E, 20), (0x0F, 22), (0x24, 2), (0x25, 2)];
    for (op, n) in expect {
        assert_eq!(command_length(op), n);
    }
    for op in 0..64u32 {
        if !(0x08..=0x0F).contains(&op) && op != 0x24 && op != 0x25 {
            assert_eq!(command_length(op), 1);
        }
    }
}

#[test]
fn fill_rect_16bit_inclusive_and_scissor() {
    let mut h = H::new();
    let mut c = setup16();
    c.extend([other_modes(3, 0, 0), fill_color(0xF801_F801), fill_rect(2 << 2, 3 << 2, 5 << 2, 6 << 2)]);
    h.exec(&c);
    for y in 0..10 {
        for x in 0..10 {
            let inside = (2..=5).contains(&x) && (3..=6).contains(&y);
            assert_eq!(h.px16(x, y), if inside { 0xF801 } else { 0 }, "({x},{y})");
            assert_eq!(h.hidden16(x, y), if inside { 3 } else { 0 });
        }
    }
    // Scissor clips the inclusive rectangle.
    let mut h = H::new();
    let c = vec![
        color_image(2, W as u64, FB),
        scissor(1 << 2, 1 << 2, 4 << 2, 3 << 2),
        other_modes(3, 0, 0),
        fill_color(0x1234_5678),
        fill_rect(0, 0, 20 << 2, 20 << 2),
    ];
    h.exec(&c);
    for y in 0..6 {
        for x in 0..6 {
            let inside = (1..4).contains(&x) && (1..3).contains(&y);
            let expect = if !inside { 0 } else if x & 1 == 0 { 0x1234 } else { 0x5678 };
            assert_eq!(h.px16(x, y), expect, "({x},{y})");
        }
    }
}

#[test]
fn fill_rect_32bit() {
    let mut h = H::new();
    let c = vec![
        color_image(3, W as u64, FB),
        scissor(0, 0, 256, 256),
        other_modes(3, 0, 0),
        fill_color(0x1122_3344),
        fill_rect(0, 0, 3 << 2, 1 << 2),
    ];
    h.exec(&c);
    for y in 0..3 {
        for x in 0..5 {
            let inside = x <= 3 && y <= 1;
            assert_eq!(h.px32(x, y), if inside { 0x1122_3344 } else { 0 }, "({x},{y})");
        }
    }
}

fn flat_modes() -> Vec<u64> {
    vec![other_modes(0, NO_DITHER | BI_LERP, blend_mux(0, 0, 0, 0)), combine_pass(3, 3), prim_color(0xF800_00FF)]
}

#[test]
fn flat_triangle_pixel_set_and_coverage() {
    // Right triangle: left edge x = 0, right edge x = y, y in [0, 8). The
    // diagonal pixels (x == y) only have samples on sub-scanlines 2..3.
    for aa in [false, true] {
        let mut h = H::new();
        let mut c = setup16();
        let lo = blend_mux(0, 0, 0, 0) | if aa { 1 << 3 } else { 0 };
        c.extend([other_modes(0, NO_DITHER | BI_LERP, lo), combine_pass(3, 3), prim_color(0xF800_00FF)]);
        c.extend(tri_edges(0x08, true, 32, 32, 0, 8 << 16, 0, 0, 0, 0, 1 << 16));
        h.exec(&c);
        for y in 0..10u32 {
            for x in 0..10u32 {
                // Without AA a pixel is written only if its first sample
                // (sub-scanline 0, x offset 0) is covered; with AA any
                // coverage writes it.
                let drawn = y < 8 && (x < y || (aa && x == y));
                let v = h.px16(x, y);
                assert_eq!(v != 0, drawn, "aa={aa} ({x},{y}) = {v:04x}");
                if drawn {
                    assert_eq!(v >> 1, 0xF800 >> 1);
                    // Stored coverage (clamp mode, no blend) = popcount - 1.
                    let cvg = (((v & 1) << 2) as u8) | h.hidden16(x, y);
                    let expect = if x == y { 1 } else { 7 };
                    assert_eq!(cvg, expect, "cvg at ({x},{y})");
                }
            }
        }
    }
}

/// Regression (Mario Kart 64 billboards): with AA + coverage x alpha +
/// alpha_cvg_select (TEX_EDGE render mode) texels with alpha 0 reduce the
/// coverage to 0, and such pixels must write neither colour nor Z.
#[test]
fn zero_coverage_after_cvg_times_alpha_is_not_written() {
    let mut h = H::new();
    // CI8 texture, 2x1: index 0 -> transparent black, index 1 -> opaque red.
    h.put16(TEX + 0x100, 0x0000);
    h.put16(TEX + 0x102, 0xF801);
    h.ram.bytes_mut()[TEX as usize] = 0;
    h.ram.bytes_mut()[TEX as usize + 1] = 1;
    let mut c = vec![
        color_image(2, W as u64, ZB),
        scissor(0, 0, 256, 256),
        other_modes(3, 0, 0),
        fill_color(0xFFFC_FFFC),
        fill_rect(0, 0, 7 << 2, 7 << 2),
        color_image(2, W as u64, FB),
        fill_color(0x07C1_07C1),
        fill_rect(0, 0, 7 << 2, 7 << 2),
        mask_image(ZB),
        tex_image(0, 2, 1, TEX + 0x100),
        set_tile(0, 2, 0, 0x100, 7),
        load_tlut(7, 2),
        tex_image(2, 1, 8, TEX),
        set_tile(2, 1, 1, 0, 0),
        load_tile(0, 0, 0, 7 << 2, 0),
        // G_RM_AA_ZB_TEX_EDGE-like: AA, IM_RD, Z cmp/upd, CVG_X_ALPHA, ALPHA_CVG_SEL,
        // blender P=pixel A=pixel alpha M=memory B=memory alpha.
        other_modes(
            0,
            NO_DITHER | BI_LERP | EN_TLUT,
            blend_mux(0, 0, 1, 1) | (1 << 13) | (1 << 12) | (1 << 3) | IMAGE_READ | Z_COMPARE | Z_UPDATE,
        ),
        combine_pass(1, 1),
    ];
    // Texel s = x (point sampled, s clamped to the 2-texel tile).
    c.push((0x32 << 56) | (1 << 2 << 12));
    c.extend(tex_rect(0, 0, 0, 2 << 2, 1 << 2, 0, 0, 1 << 10, 1 << 10));
    h.exec(&c);
    assert_eq!(h.px16(0, 0), 0x07C1, "alpha-0 texel must not be written");
    assert_eq!(h.px16(1, 0) >> 1, 0xF801 >> 1, "opaque texel is written");
    let mut z = |x: u32| {
        let a = (ZB + x * 2) as usize;
        u16::from_be_bytes([h.ram.bytes_mut()[a], h.ram.bytes_mut()[a + 1]])
    };
    assert_eq!(z(0), 0xFFFC, "Z not updated for the rejected pixel");
    assert_ne!(z(1), 0xFFFC);
}

#[test]
fn triangle_coverage_mask_partial_edges() {
    // A box with a fractional right edge at x = 3.5: pixel 3 gets half the
    // samples (x offsets 0 and 1 of 4 on alternate sub-lines => 4 of 8).
    let mut h = H::new();
    let mut c = setup16();
    c.extend(flat_modes());
    c.extend(tri_edges(0x08, true, 8, 8, 0, 0x38000, 0, 0, 0, 0x38000, 0));
    h.exec(&c);
    let cvg = |h: &mut H, x| (((h.px16(x, 0) & 1) << 2) as u8) | h.hidden16(x, 0);
    assert_eq!(cvg(&mut h, 0), 7);
    assert_eq!(cvg(&mut h, 2), 7);
    assert_eq!(cvg(&mut h, 3), 3); // 4 samples -> stored 3
    assert_eq!(h.px16(4, 0), 0);
}

#[test]
fn shaded_triangle_interpolation() {
    let mut h = H::new();
    let c0 = vec![
        color_image(3, W as u64, FB),
        scissor(0, 0, 256, 256),
        other_modes(0, NO_DITHER | BI_LERP, blend_mux(0, 0, 0, 0)),
        combine_pass(4, 4),
    ];
    let mut c = c0.clone();
    let mut tri = box_tri(0x0C, 0, 0, 8, 8);
    // R = 16 + 8x + 4y, G = 200 - 10x, B = 3y, A = 255
    tri.extend(shade_block([
        [16 << 16, 8 << 16, 4 << 16, 4 << 16],
        [200 << 16, -10 << 16, 0, 0],
        [0, 0, 3 << 16, 3 << 16],
        [255 << 16, 0, 0, 0],
    ]));
    c.extend(tri);
    h.exec(&c);
    for y in 0..8u32 {
        for x in 0..8u32 {
            let p = h.px32(x, y);
            let (r, g, b) = (p >> 24, (p >> 16) & 0xFF, (p >> 8) & 0xFF);
            assert_eq!(r, 16 + 8 * x + 4 * y, "r at ({x},{y})");
            assert_eq!(g, 200 - 10 * x, "g at ({x},{y})");
            assert_eq!(b, 3 * y, "b at ({x},{y})");
            assert_eq!(p & 0xFF, 7 << 5);
        }
    }
    assert_eq!(h.px32(8, 0), 0);
    assert_eq!(h.px32(0, 8), 0);
}

fn rgba16_texture(h: &mut H) -> [u16; 16] {
    let mut t = [0u16; 16];
    for (i, v) in t.iter_mut().enumerate() {
        let r = (i as u16 * 2) & 31;
        let g = (31 - i as u16) & 31;
        let b = (i as u16 * 7) & 31;
        *v = (r << 11) | (g << 6) | (b << 1) | 1;
        h.put16(TEX + i as u32 * 2, *v);
    }
    t
}

#[test]
fn texrect_copy_mode_rgba16() {
    let mut h = H::new();
    let tex = rgba16_texture(&mut h);
    let mut c = setup16();
    c.extend([
        tex_image(0, 2, 4, TEX),
        set_tile(0, 2, 1, 0, 0),
        load_tile(0, 0, 0, 3 << 2, 3 << 2),
        other_modes(2, 0, 0),
    ]);
    c.extend(tex_rect(0, 10 << 2, 10 << 2, 13 << 2, 13 << 2, 0, 0, 4 << 10, 1 << 10));
    h.exec(&c);
    for j in 0..4 {
        for i in 0..4 {
            assert_eq!(h.px16(10 + i, 10 + j), tex[(j * 4 + i) as usize], "({i},{j})");
        }
    }
    assert_eq!(h.px16(14, 10), 0);
    assert_eq!(h.px16(10, 14), 0);
}

#[test]
fn texrect_1cycle_rgba16() {
    let mut h = H::new();
    let tex = rgba16_texture(&mut h);
    let mut c = setup16();
    c.extend([
        tex_image(0, 2, 4, TEX),
        set_tile(0, 2, 1, 0, 0),
        load_tile(0, 0, 0, 3 << 2, 3 << 2),
        other_modes(0, NO_DITHER | BI_LERP, blend_mux(0, 0, 0, 0)),
        combine_pass(1, 1),
    ]);
    // 1-cycle: exclusive bottom-right.
    c.extend(tex_rect(0, 20 << 2, 4 << 2, 24 << 2, 8 << 2, 0, 0, 1 << 10, 1 << 10));
    h.exec(&c);
    for j in 0..4 {
        for i in 0..4 {
            // Full coverage -> stored alpha bit 1.
            assert_eq!(h.px16(20 + i, 4 + j), tex[(j * 4 + i) as usize], "({i},{j})");
        }
    }
    assert_eq!(h.px16(24, 4), 0);
    assert_eq!(h.px16(20, 8), 0);
}

#[test]
fn texrect_1cycle_ci8_tlut() {
    let mut h = H::new();
    // Palette of 8 entries at TEX + 0x100, CI8 4x4 texture at TEX.
    let pal: Vec<u16> = (0..8u16).map(|i| ((i * 4) << 11) | ((31 - i) << 6) | (i << 1) | 1).collect();
    for (i, p) in pal.iter().enumerate() {
        h.put16(TEX + 0x100 + i as u32 * 2, *p);
    }
    for i in 0..16u32 {
        h.ram.bytes_mut()[(TEX + i) as usize] = ((i * 3) % 8) as u8;
    }
    let mut c = setup16();
    c.extend([
        tex_image(0, 2, 1, TEX + 0x100),
        set_tile(0, 2, 0, 0x100, 7),
        load_tlut(7, 8),
        tex_image(2, 1, 4, TEX),
        set_tile(2, 1, 1, 0, 0),
        load_tile(0, 0, 0, 3 << 2, 3 << 2),
        other_modes(0, NO_DITHER | BI_LERP | EN_TLUT, blend_mux(0, 0, 0, 0)),
        combine_pass(1, 1),
    ]);
    c.extend(tex_rect(0, 0, 0, 4 << 2, 4 << 2, 0, 0, 1 << 10, 1 << 10));
    h.exec(&c);
    for j in 0..4u32 {
        for i in 0..4u32 {
            let ci = ((j * 4 + i) * 3) % 8;
            assert_eq!(h.px16(i, j), pal[ci as usize], "({i},{j})");
        }
    }
}

#[test]
fn texrect_bilinear_midpoint() {
    // 2x1 I8 texture (0, 200); bilinear at s = 0.5 gives 100.
    let mut h = H::new();
    h.ram.bytes_mut()[TEX as usize] = 0;
    h.ram.bytes_mut()[TEX as usize + 1] = 200;
    let c = vec![
        color_image(3, W as u64, FB),
        scissor(0, 0, 256, 256),
        tex_image(4, 1, 8, TEX),
        set_tile(4, 1, 1, 0, 0),
        load_tile(0, 0, 0, 7 << 2, 0),
        other_modes(0, NO_DITHER | BI_LERP | (1 << 45), blend_mux(0, 0, 0, 0)),
        combine_pass(1, 1),
    ];
    let mut c = c;
    // s = 0.5 (16 in 10.5), dsdx = 0 => every pixel samples between texels.
    c.extend(tex_rect(0, 0, 0, 2 << 2, 1 << 2, 16, 0, 0, 0));
    h.exec(&c);
    assert_eq!(h.px32(0, 0) >> 24, 100);
}

#[test]
fn zbuffer_rejection() {
    let mut h = H::new();
    // Clear Z to max via fill mode.
    let mut c = vec![
        color_image(2, W as u64, ZB),
        scissor(0, 0, 256, 256),
        other_modes(3, 0, 0),
        fill_color(0xFFFC_FFFC),
        fill_rect(0, 0, 15 << 2, 15 << 2),
        color_image(2, W as u64, FB),
        mask_image(ZB),
        other_modes(0, NO_DITHER | BI_LERP, blend_mux(0, 0, 0, 0) | Z_COMPARE | Z_UPDATE),
        combine_pass(3, 3),
        prim_color(0xF800_00FF), // red
    ];
    let mut near = box_tri(0x09, 0, 0, 8, 8);
    near.extend(z_block(0x100 << 16, 0, 0, 0));
    c.extend(near);
    c.push(prim_color(0x0000_F8FF)); // blue, farther: rejected
    let mut far = box_tri(0x09, 4, 4, 12, 12);
    far.extend(z_block(0x200 << 16, 0, 0, 0));
    c.extend(far);
    c.push(prim_color(0x00F8_00FF)); // green, nearer: accepted
    let mut nearer = box_tri(0x09, 6, 6, 10, 10);
    nearer.extend(z_block(0x80 << 16, 0, 0, 0));
    c.extend(nearer);
    h.exec(&c);
    let red = 0xF801;
    let blue = 0x003F;
    let green = 0x07C1;
    assert_eq!(h.px16(1, 1), red);
    assert_eq!(h.px16(5, 5), red); // blue rejected
    assert_eq!(h.px16(10, 10), blue); // blue where Z was clear
    assert_eq!(h.px16(11, 4), blue);
    assert_eq!(h.px16(7, 7), green);
    assert_eq!(h.px16(9, 9), green);
    // Z buffer holds the compressed nearest depth.
    let mut z = |x: u32, y: u32| {
        let a = (ZB + (y * W + x) * 2) as usize;
        u16::from_be_bytes([h.ram.bytes_mut()[a], h.ram.bytes_mut()[a + 1]]) >> 2
    };
    assert_eq!(z(1, 1) as u32, crate::tables::z_compress(0x100 << 3));
    assert_eq!(z(7, 7) as u32, crate::tables::z_compress(0x80 << 3));
}

#[test]
fn alpha_blend() {
    let mut h = H::new();
    let mut c = vec![
        color_image(3, W as u64, FB),
        scissor(0, 0, 256, 256),
        other_modes(3, 0, 0),
        fill_color(0x00FF_00E0),
        fill_rect(0, 0, 7 << 2, 7 << 2),
        other_modes(0, NO_DITHER | BI_LERP, blend_mux(0, 0, 1, 0) | FORCE_BLEND | IMAGE_READ),
        combine_pass(3, 3),
        prim_color(0xFF00_0080),
    ];
    c.extend(box_tri(0x08, 0, 0, 4, 4));
    h.exec(&c);
    let p = h.px32(1, 1);
    assert_eq!(p >> 24, 127, "{p:08x}");
    assert_eq!((p >> 16) & 0xFF, 127);
    assert_eq!((p >> 8) & 0xFF, 0);
    // Outside the triangle untouched.
    assert_eq!(h.px32(5, 5), 0x00FF_00E0);
}

fn combine2(c0: [u64; 8], c1: [u64; 8]) -> u64 {
    let [a0, b0, m0, d0, aa0, ab0, ac0, ad0] = c0;
    let [a1, b1, m1, d1, aa1, ab1, ac1, ad1] = c1;
    (0x3C << 56)
        | (a0 << 52)
        | (m0 << 47)
        | (aa0 << 44)
        | (ac0 << 41)
        | (a1 << 37)
        | (m1 << 32)
        | (b0 << 28)
        | (b1 << 24)
        | (aa1 << 21)
        | (ac1 << 18)
        | (d0 << 15)
        | (ab0 << 12)
        | (ad0 << 9)
        | (d1 << 6)
        | (ab1 << 3)
        | ad1
}

#[test]
fn two_cycle_combiner_chain() {
    // Cycle 0: PRIM * SHADE ; cycle 1: ENV * SHADE_ALPHA + COMBINED.
    let mut h = H::new();
    let cc = combine2([3, 8, 4, 7, 7, 7, 7, 6], [5, 8, 11, 0, 7, 7, 7, 0]);
    let mut c = vec![
        color_image(3, W as u64, FB),
        scissor(0, 0, 256, 256),
        other_modes(1, NO_DITHER | BI_LERP, 0),
        cc,
        prim_color(0x8040_20FF),
        (0x3B << 56) | 0x1010_1000,
    ];
    let mut tri = box_tri(0x0C, 0, 0, 2, 2);
    tri.extend(shade_block([[128 << 16, 0, 0, 0], [255 << 16, 0, 0, 0], [0, 0, 0, 0], [255 << 16, 0, 0, 0]]));
    c.extend(tri);
    h.exec(&c);
    let p = h.px32(0, 0);
    assert_eq!(p >> 24, 80, "{p:08x}");
    assert_eq!((p >> 16) & 0xFF, 80);
    assert_eq!((p >> 8) & 0xFF, 16);
}

#[test]
fn command_split_across_end_writes() {
    let mut h = H::new();
    let mut c = setup16();
    c.extend(flat_modes());
    c.extend(box_tri(0x08, 0, 0, 4, 4));
    for (i, w) in c.iter().enumerate() {
        let a = CMD as usize + i * 8;
        h.ram.bytes_mut()[a..a + 8].copy_from_slice(&w.to_be_bytes());
    }
    let split = c.len() - 2; // two words of the triangle missing
    h.rdp.write_reg(DPC_START, CMD);
    h.rdp.write_reg(DPC_END, CMD + split as u32 * 8);
    h.rdp.run(&mut h.ram, &h.dmem);
    assert_eq!(h.px16(1, 1), 0, "incomplete triangle must not draw");
    assert_eq!(h.rdp.read_reg(DPC_CURRENT), CMD + split as u32 * 8);
    assert!(h.rdp.read_reg(DPC_STATUS) & STATUS_CMD_BUSY != 0);
    assert!(!h.rdp.pending());
    h.rdp.write_reg(DPC_END, CMD + c.len() as u32 * 8);
    assert!(h.rdp.pending());
    h.rdp.run(&mut h.ram, &h.dmem);
    assert_eq!(h.px16(1, 1), 0xF801);
    assert!(h.rdp.read_reg(DPC_STATUS) & STATUS_CMD_BUSY == 0);
}

#[test]
fn xbus_dmem_commands() {
    let mut h = H::new();
    let mut c = setup16();
    c.extend([other_modes(3, 0, 0), fill_color(0xAAAB_AAAB), fill_rect(0, 0, 1 << 2, 0), SYNC_FULL]);
    // Place commands at DMEM 0xFF0 so they wrap around (0xFFF masking).
    let base = 0xFF0u32;
    for (i, w) in c.iter().enumerate() {
        for (j, b) in w.to_be_bytes().iter().enumerate() {
            h.dmem[(base as usize + i * 8 + j) & 0xFFF] = *b;
        }
    }
    h.rdp.write_reg(DPC_STATUS, WSTATUS_SET_XBUS);
    assert!(h.rdp.read_reg(DPC_STATUS) & STATUS_XBUS_DMEM_DMA != 0);
    h.rdp.write_reg(DPC_START, base);
    h.rdp.write_reg(DPC_END, base + c.len() as u32 * 8);
    let irq = h.rdp.run(&mut h.ram, &h.dmem);
    assert!(irq);
    assert_eq!(h.px16(0, 0), 0xAAAB);
    assert_eq!(h.px16(1, 0), 0xAAAB);
    assert_eq!(h.px16(2, 0), 0);
    h.rdp.write_reg(DPC_STATUS, WSTATUS_CLR_XBUS);
    assert!(h.rdp.read_reg(DPC_STATUS) & STATUS_XBUS_DMEM_DMA == 0);
}

#[test]
fn sync_full_interrupt_and_busy_bits() {
    let mut h = H::new();
    let mut c = setup16();
    c.extend([other_modes(3, 0, 0), fill_color(0), fill_rect(0, 0, 4, 4)]);
    let irq = h.exec(&c);
    assert!(!irq);
    let st = h.rdp.read_reg(DPC_STATUS);
    assert!(st & STATUS_PIPE_BUSY != 0 && st & STATUS_START_GCLK != 0);
    let irq = h.exec(&[0x27 << 56, SYNC_FULL]);
    assert!(irq);
    let st = h.rdp.read_reg(DPC_STATUS);
    assert_eq!(st & (STATUS_PIPE_BUSY | STATUS_START_GCLK | STATUS_CMD_BUSY | STATUS_TMEM_BUSY), 0);
    assert!(st & STATUS_CBUF_READY != 0);
}

#[test]
fn dpc_status_and_registers() {
    let mut h = H::new();
    let r = &mut h.rdp;
    r.write_reg(DPC_START, 0x8012_345F);
    assert_eq!(r.read_reg(DPC_START), 0x12_3458);
    assert!(r.read_reg(DPC_STATUS) & STATUS_START_VALID != 0);
    // Second START write while START_VALID is ignored.
    r.write_reg(DPC_START, 0x100);
    assert_eq!(r.read_reg(DPC_START), 0x12_3458);
    r.write_reg(DPC_END, 0x12_3468);
    assert_eq!(r.read_reg(DPC_END), 0x12_3468);
    assert_eq!(r.read_reg(DPC_CURRENT), 0x12_3458);
    let st = r.read_reg(DPC_STATUS);
    assert!(st & STATUS_START_VALID == 0 && st & STATUS_END_VALID == 0);
    assert!(st & STATUS_PIPE_BUSY != 0 && st & STATUS_START_GCLK != 0);

    // Freeze holds processing.
    let mut h = H::new();
    let mut c = setup16();
    c.extend([other_modes(3, 0, 0), fill_color(0xFFFF_FFFF), fill_rect(0, 0, 0, 0)]);
    for (i, w) in c.iter().enumerate() {
        let a = CMD as usize + i * 8;
        h.ram.bytes_mut()[a..a + 8].copy_from_slice(&w.to_be_bytes());
    }
    h.rdp.write_reg(DPC_STATUS, WSTATUS_SET_FREEZE | WSTATUS_SET_FLUSH);
    let st = h.rdp.read_reg(DPC_STATUS);
    assert!(st & STATUS_FREEZE != 0 && st & STATUS_FLUSH != 0);
    h.rdp.write_reg(DPC_START, CMD);
    h.rdp.write_reg(DPC_END, CMD + c.len() as u32 * 8);
    assert!(!h.rdp.pending());
    assert!(!h.rdp.run(&mut h.ram, &h.dmem));
    assert_eq!(h.px16(0, 0), 0);
    assert_eq!(h.rdp.read_reg(DPC_CURRENT), CMD);
    h.rdp.write_reg(DPC_STATUS, WSTATUS_CLR_FREEZE | WSTATUS_CLR_FLUSH);
    assert!(h.rdp.pending());
    h.rdp.run(&mut h.ram, &h.dmem);
    assert_eq!(h.px16(0, 0), 0xFFFF);
    assert_eq!(h.rdp.read_reg(DPC_CURRENT), CMD + c.len() as u32 * 8);
    let st = h.rdp.read_reg(DPC_STATUS);
    assert!(st & (STATUS_FREEZE | STATUS_FLUSH | STATUS_END_VALID) == 0);

    // Counters advance and clear.
    h.rdp.set_time(1_000_000);
    assert!(h.rdp.read_reg(DPC_CLOCK) > 0);
    assert!(h.rdp.read_reg(DPC_BUFBUSY) > 0);
    h.rdp.write_reg(DPC_STATUS, WSTATUS_CLR_CLOCK_CTR | WSTATUS_CLR_CMD_CTR | WSTATUS_CLR_PIPE_CTR | WSTATUS_CLR_TMEM_CTR);
    for reg in [DPC_CLOCK, DPC_BUFBUSY, DPC_PIPEBUSY, DPC_TMEM] {
        assert_eq!(h.rdp.read_reg(reg), 0);
    }
}

#[test]
fn dpc_clock_counts_rcp_time_while_busy() {
    let mut h = H::new();
    // Idle at power-on: the clock does not run.
    h.rdp.set_time(500);
    assert_eq!(h.rdp.read_reg(DPC_CLOCK), 0);
    // Submitting work at t=1000 starts it; SYNC_FULL stops it at the
    // modelled completion time.
    h.rdp.set_time(1000);
    let mut c = setup16();
    c.extend([other_modes(3, 0, 0), fill_color(0), fill_rect(0, 0, 64 << 2, 64 << 2), SYNC_FULL]);
    h.exec(&c);
    assert_eq!(h.rdp.read_reg(DPC_CLOCK), 0);
    h.rdp.set_time(1001);
    assert_eq!(h.rdp.read_reg(DPC_CLOCK), 1);
    h.rdp.set_time(50_000_000);
    let total = h.rdp.read_reg(DPC_CLOCK);
    assert!(total > 1 && total < 1_000_000, "{total}");
    h.rdp.set_time(60_000_000);
    assert_eq!(h.rdp.read_reg(DPC_CLOCK), total);
    // A new submission resumes counting from the stopped value.
    h.exec(&[SYNC_FULL]);
    h.rdp.set_time(60_000_000 + 1);
    assert_eq!(h.rdp.read_reg(DPC_CLOCK), total + 1);
    // CLR_CLOCK_CTR resets it.
    h.rdp.set_time(70_000_000);
    h.rdp.write_reg(DPC_STATUS, WSTATUS_CLR_CLOCK_CTR);
    assert_eq!(h.rdp.read_reg(DPC_CLOCK), 0);
    h.rdp.set_time(80_000_000);
    assert_eq!(h.rdp.read_reg(DPC_CLOCK), 0);
}

#[test]
fn malformed_commands_do_not_panic() {
    // Random garbage command stream with absurd addresses / coordinates.
    let mut h = H::new();
    let mut x: u64 = 0x1234_5678_9ABC_DEF1;
    let mut cmds = setup16();
    for _ in 0..3000 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        cmds.push(x);
    }
    h.exec(&cmds);
    // Small RDRAM slice with images pointing out of range.
    let mut rdp = Rdp::new();
    let mut ram = Rdram::new(0x2000);
    let c = [
        color_image(2, 1024, 0xFF_FFF0),
        scissor(0, 0, 4095, 4095),
        other_modes(3, 0, 0),
        fill_rect(0, 0, 4095, 4095),
        other_modes(1, 0xFFFF_0000_0000, 0xFFFF_FFFF),
        fill_rect(0, 0, 4095, 40),
    ];
    for (i, w) in c.iter().enumerate() {
        ram.bytes_mut()[i * 8..i * 8 + 8].copy_from_slice(&w.to_be_bytes());
    }
    rdp.write_reg(DPC_START, 0);
    rdp.write_reg(DPC_END, c.len() as u32 * 8);
    rdp.run(&mut ram, &[]);
    assert_eq!(ram.hidden_bits().len(), 0x1000);
}

#[test]
fn fuzz_render_paths_do_not_panic() {
    for seed in 1..40u64 {
        let mut h = H::new();
        let mut x: u64 = 0x9E37_79B9_7F4A_7C15 ^ seed.wrapping_mul(0x1234_5678_9ABC);
        let mut cmds = setup16();
        cmds.push(mask_image(ZB));
        for _ in 0..1500 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let mut w = x;
            let op = (w >> 56) & 0x3F;
            match op {
                0x2D => w = scissor(0, 0, 256, 256),
                0x3F => w = color_image(2 + (x & 1), W as u64, FB),
                0x3D => w = (w & !0x3FF_FFFF) | TEX as u64,
                _ => {}
            }
            // Bias towards rendering commands.
            if x & 3 == 0 {
                w = (w & !(0x3F << 56)) | ((0x08 + (x >> 8 & 7)) << 56);
            }
            cmds.push(w);
        }
        h.exec(&cmds);
    }
}

/// Regression (Peter Lemon Cycle1TextureRectangle*): the combiner computes
/// alpha = TEX0_ALPHA * LOD_FRACTION with tex_lod_en off. LOD_FRACTION must
/// still be computed and, with max_level 0, reads 0xFF (distant), including
/// for magnified (DsDx = 0.5) rectangles. Previously it stayed 0, so the
/// force-blended texture was invisible.
#[test]
fn texrect_1cycle_alpha_times_lod_fraction() {
    for (dsdx, scale) in [(1i16 << 10, 1u32), (0x200, 2)] {
        let mut h = H::new();
        let tex = rgba16_texture(&mut h); // all texels opaque
        h.put16(TEX + 2, 0x0000); // texel (1,0) fully transparent
        let mut c = setup16();
        c.extend([
            other_modes(3, 0, 0),
            fill_color(0xFF01_FF01),
            fill_rect(0, 0, 63 << 2, 63 << 2),
            // SAMPLE_TYPE | BI_LERP_0 | ALPHA_DITHER_SEL_NO_DITHER | B_M2A_0_1
            // | FORCE_BLEND | IMAGE_READ_EN (RGB dither off here for exact values)
            other_modes(0, (1 << 45) | (1 << 43) | NO_DITHER, blend_mux(0, 0, 1, 0) | FORCE_BLEND | IMAGE_READ),
            // Cycle 1: RGB (ONE - 0) * TEX0 + 0 ; alpha (TEX0 - 0) * LOD_FRAC + 0
            combine2([0, 0, 0, 0, 0, 0, 0, 0], [6, 15, 1, 7, 1, 7, 0, 7]),
            tex_image(0, 2, 4, TEX),
            set_tile(0, 2, 1, 0, 0),
            load_tile(0, 0, 0, 3 << 2, 3 << 2),
        ]);
        let n = 4 * scale as u64;
        c.extend(tex_rect(0, 8 << 2, 8 << 2, (8 + n) << 2, (8 + n) << 2, 0, 0, dsdx, dsdx));
        h.exec(&c);
        for j in 0..4u32 {
            for i in 0..4u32 {
                // Sample the top-left output pixel of each texel (frac = 0).
                let got = h.px16(8 + i * scale, 8 + j * scale);
                if (i, j) == (1, 0) {
                    assert_eq!(got >> 1, 0xFF01 >> 1, "scale {scale}: transparent texel shows background");
                } else {
                    // Opaque texel: a = 31, so (P*31 + M*1) >> 5 may be 1 LSB off.
                    let want = tex[(j * 4 + i) as usize];
                    for sh in [11, 6, 1] {
                        let (g, w) = ((got >> sh) & 31, (want >> sh) & 31);
                        assert!(g.abs_diff(w) <= 1, "scale {scale} texel ({i},{j}): {got:04x} vs {want:04x}");
                    }
                }
            }
        }
    }
}

// ---- renderer threads ------------------------------------------------------

/// Run `cmds` (split into `chunks` submissions) with `threads` renderer
/// threads; returns RDRAM, hidden bits and all DPC registers.
fn run_threaded(cmds: &[u64], threads: usize, chunks: usize) -> (Vec<u8>, Vec<u8>, Vec<u32>) {
    let mut h = H::new();
    assert_eq!(h.rdp.set_threads(&mut h.ram, threads), threads);
    for (i, w) in cmds.iter().enumerate() {
        let a = CMD as usize + i * 8;
        h.ram.write(a, w.to_be_bytes());
    }
    h.rdp.write_reg(DPC_START, CMD);
    let mut regs = Vec::new();
    for k in 1..=chunks {
        let n = cmds.len() * k / chunks;
        h.rdp.set_time(k as u64 * 1000);
        h.rdp.write_reg(DPC_END, CMD + n as u32 * 8);
        h.rdp.run(&mut h.ram, &h.dmem);
        regs.extend((0..8).map(|r| h.rdp.read_reg(r)));
    }
    h.rdp.set_time(1 << 30);
    regs.extend((0..8).map(|r| h.rdp.read_reg(r)));
    let ram = h.ram.bytes().to_vec();
    let hid = h.ram.hidden_bits().to_vec();
    // Switching back to inline rendering keeps the state.
    h.rdp.set_threads(&mut h.ram, 0);
    (ram, hid, regs)
}

/// Random command streams (including render-to-texture, Z/colour aliasing,
/// pixels beyond the image width and COMBINED carry) give identical memory,
/// hidden bits and registers with any number of renderer threads.
#[test]
fn threads_match_inline_rendering() {
    for seed in 1..25u64 {
        let mut x: u64 = 0xD1B5_4A32_D192_ED03 ^ seed.wrapping_mul(0x9E37_79B9);
        let mut cmds = setup16();
        cmds.push(mask_image(ZB));
        for _ in 0..1200 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let mut w = x;
            let op = (w >> 56) & 0x3F;
            let addr = [FB, ZB, TEX, FB + 0x800][(x >> 20 & 3) as usize];
            match op {
                0x2D => w = scissor(0, 0, [256, 300, 64][(x >> 9) as usize % 3], 256),
                0x3F => w = color_image(1 + (x & 3) % 3, [W as u64, 32][(x >> 5 & 1) as usize], addr),
                0x3D => w = (w & !0x3FF_FFFF) | addr as u64,
                0x3E => w = mask_image([ZB, FB][(x >> 7 & 1) as usize]),
                _ => {}
            }
            if x & 3 == 0 {
                w = (w & !(0x3F << 56)) | ((0x08 + (x >> 8 & 7)) << 56);
            }
            cmds.push(w);
        }
        let base = run_threaded(&cmds, 0, 1);
        for (threads, chunks) in [(1, 3), (2, 1), (3, 7), (4, 2)] {
            let r = run_threaded(&cmds, threads, chunks);
            let inline = run_threaded(&cmds, 0, chunks);
            assert!(inline.0 == base.0 && inline.1 == base.1);
            assert!(r.0 == base.0, "seed {seed}: RDRAM differs with {threads} threads");
            assert!(r.1 == base.1, "seed {seed}: hidden bits differ with {threads} threads");
            assert_eq!(r.2, inline.2, "seed {seed}: registers");
        }
    }
}

/// Keeps the workers busy: `n` 2-cycle rectangles over the colour image.
fn busy_work(n: usize) -> Vec<u64> {
    let mut c = vec![other_modes(1, 0, 0), combine_pass(4, 4)];
    for _ in 0..n {
        c.push(fill_rect(0, 0, 63 << 2, 63 << 2));
    }
    c
}

/// The CPU reads the framebuffer right after the commands drawing it were
/// submitted: it must see the rendered pixels.
#[test]
fn hazard_cpu_reads_framebuffer_after_submission() {
    for threads in [1, 3] {
        let mut h = H::new();
        h.rdp.set_threads(&mut h.ram, threads);
        let mut c = setup16();
        c.extend(busy_work(200));
        c.extend([other_modes(3, 0, 0), fill_color(0x1235_1235), fill_rect(0, 0, 63 << 2, 63 << 2)]);
        h.exec(&c);
        // Read exactly like the CPU bus does (no full join).
        let last = (FB + (63 * W + 63) * 2) as usize;
        assert_eq!(h.ram.read::<2>(last), [0x12, 0x35]);
        assert_eq!(h.ram.read::<2>(FB as usize), [0x12, 0x35]);
    }
}

/// The CPU overwrites a texture right after a load from it was submitted:
/// the load must still see the old texels.
#[test]
fn hazard_cpu_overwrites_texture_after_submission() {
    for threads in [1, 3] {
        let mut h = H::new();
        let tex = rgba16_texture(&mut h);
        h.rdp.set_threads(&mut h.ram, threads);
        let mut c = setup16();
        c.extend(busy_work(200));
        c.extend([
            tex_image(0, 2, 4, TEX),
            set_tile(0, 2, 1, 0, 0),
            load_tile(0, 0, 0, 3 << 2, 3 << 2),
            other_modes(2, 0, 0),
        ]);
        c.extend(tex_rect(0, 10 << 2, 10 << 2, 13 << 2, 13 << 2, 0, 0, 4 << 10, 1 << 10));
        h.exec(&c);
        for i in 0..16 {
            h.ram.write(TEX as usize + i * 2, [0xAB, 0xCD]);
        }
        for j in 0..4 {
            for i in 0..4 {
                assert_eq!(h.px16(10 + i, 10 + j), tex[(j * 4 + i) as usize], "({i},{j})");
            }
        }
    }
}

/// A texture is loaded from a framebuffer rendered just before (by other
/// workers' scanlines) and drawn into a second image.
#[test]
fn hazard_texture_load_from_rendered_framebuffer() {
    let mut c = setup16();
    c.extend(busy_work(50));
    c.extend([
        color_image(2, 16, TEX),
        scissor(0, 0, 16 << 2, 16 << 2),
        other_modes(3, 0, 0),
    ]);
    for y in 0..16u64 {
        c.push(fill_color(0x0801_0801 * (y as u32 + 1)));
        c.push(fill_rect(0, y << 2, 15 << 2, y << 2));
    }
    c.extend([
        color_image(2, W as u64, FB),
        scissor(0, 0, W as u64 * 4, W as u64 * 4),
        tex_image(0, 2, 16, TEX),
        set_tile(0, 2, 4, 0, 0),
        load_tile(0, 0, 0, 15 << 2, 15 << 2),
        other_modes(2, 0, 0),
    ]);
    c.extend(tex_rect(0, 20 << 2, 20 << 2, 35 << 2, 35 << 2, 0, 0, 4 << 10, 1 << 10));
    let base = run_threaded(&c, 0, 1);
    for y in 0..16usize {
        let a = (FB as usize) + ((20 + y) * W as usize + 20) * 2;
        assert_eq!(u16::from_be_bytes([base.0[a], base.0[a + 1]]), 0x0801u16.wrapping_mul(y as u16 + 1));
    }
    for threads in [1, 2, 4] {
        assert!(run_threaded(&c, threads, 1).0 == base.0, "{threads} threads");
    }
}
