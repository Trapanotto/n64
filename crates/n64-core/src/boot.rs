//! High-level emulation of the PIF boot ROM (IPL1/IPL2): leaves the machine in
//! the state IPL3 expects.

use crate::cart::Cic;
use crate::sys::System;
use n64_cpu::Cpu;

const K1: u64 = 0xFFFF_FFFF_0000_0000;

fn sx(v: u32) -> u64 {
    v as i32 as i64 as u64
}

pub fn hle_boot(cpu: &mut Cpu, sys: &mut System) {
    let cic = sys.cart.cic;

    // IPL2 copies the first 4 KiB of the cartridge to SP DMEM.
    let n = sys.cart.rom.len().min(0x1000);
    sys.rsp.mem_mut()[..n].copy_from_slice(&sys.cart.rom[..n]);
    if cic == Cic::C6105 {
        // IPL3 6105 reads this stub from IMEM.
        const IMEM: [u32; 8] =
            [0x3C0D_BFC0, 0x8DA8_07FC, 0x25AD_07C0, 0x3108_0080, 0x5500_FFFC, 0x3C0D_BFC0, 0x8DA8_0024, 0x3C0B_B000];
        for (i, w) in IMEM.iter().enumerate() {
            sys.rsp.mem_mut()[0x1000 + i * 4..0x1004 + i * 4].copy_from_slice(&w.to_be_bytes());
        }
    }

    // PI domain 1 timing comes from the ROM header's first word.
    let h = u32::from_be_bytes([sys.cart.rom[0], sys.cart.rom[1], sys.cart.rom[2], sys.cart.rom[3]]);
    let dom = [h & 0xFF, (h >> 8) & 0xFF, (h >> 16) & 0xF, (h >> 20) & 3];
    sys.pi.dom[..4].copy_from_slice(&dom);
    sys.pi.dom[4..].copy_from_slice(&dom);

    // RI / RDRAM registers as IPL2 leaves them.
    sys.ri = [0x0E, 0x40, 0, 0x14, 0x0006_3634, 0, 0, 0];
    sys.rdram_regs = [0xB419_0010, 0, 0x230B_0223, 0x0, 0x0, 0, 0, 0, 0, 0x0500_0000, 0, 0, 0, 0, 0, 0];
    sys.vi.regs[3] = 0x3FF; // V_INTR power-on value

    // PIF RAM: CIC seed word where IPL3 looks for it (0x1FC0_07E4).
    let seed = cic.seed();
    sys.si.pif_ram[0x24..0x28].copy_from_slice(&[0x00, 0x00, seed as u8, 0x3F]);

    // CPU state.
    cpu.set_pc(0xFFFF_FFFF_A400_0040);
    let g: [(usize, u64); 31] = [
        (1, 1),
        (2, 0x0EBD_A536),
        (3, 0x0EBD_A536),
        (4, 0xA536),
        (5, 0xFFFF_FFFF_C0F1_D859),
        (6, 0xFFFF_FFFF_A400_1F0C),
        (7, 0xFFFF_FFFF_A400_1F08),
        (8, 0xC0),
        (9, 0),
        (10, 0x40),
        (11, 0xFFFF_FFFF_A400_0040),
        (12, 0xFFFF_FFFF_ED10_D0B3),
        (13, 0x1402_A4CC),
        (14, 0x2449_A366),
        (15, 0x3103_E121),
        (16, 0),
        (17, 0),
        (18, 0),
        (19, 0),                                   // s3: cartridge
        (20, 1),                                   // s4: NTSC
        (21, 0),                                   // s5: cold reset
        (22, seed as u64),                         // s6: CIC seed
        (23, 0),                                   // s7
        (24, 3),
        (25, 0xFFFF_FFFF_9DEB_B54F),
        (26, 0),
        (27, 0),
        (28, 0),
        (29, 0xFFFF_FFFF_A400_1FF0),
        (30, 0),
        (31, 0xFFFF_FFFF_A400_1550),
    ];
    for (i, v) in g {
        cpu.set_gpr(i, v);
    }
    cpu.set_gpr(11, K1 | 0xA400_0040);
    cpu.set_cp0_reg(4, 0x007F_FFF0); // Context
    cpu.set_cp0_reg(8, u64::MAX); // BadVAddr
    cpu.set_cp0_reg(9, 0x5000); // Count (after IPL2)
    cpu.set_cp0_reg(12, sx(0x3400_0000)); // Status
    cpu.set_cp0_reg(13, 0x5C); // Cause
    cpu.set_cp0_reg(14, u64::MAX); // EPC
    cpu.set_cp0_reg(15, 0x0B22); // PRId
    cpu.set_cp0_reg(16, 0x7006_E463); // Config
    cpu.set_cp0_reg(20, 0xFFFF_FFFF_FFFF_FFF0); // XContext
    cpu.set_cp0_reg(30, u64::MAX); // ErrorEPC
    cpu.set_cp0_reg(1, 0x1F); // Random
}
