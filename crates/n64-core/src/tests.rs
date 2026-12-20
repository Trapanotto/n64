use super::*;
use crate::sys::open_bus;
use crate::cart::Cartridge;
use n64_common::*;

fn test_rom(len: usize) -> Vec<u8> {
    let mut r: Vec<u8> = (0..len).map(|i| (i as u32).wrapping_mul(31).wrapping_add(7) as u8).collect();
    r[..4].copy_from_slice(&[0x80, 0x37, 0x12, 0x40]);
    r
}

fn sys() -> System {
    System::new(Cartridge::new(test_rom(0x2000)).unwrap())
}

#[test]
fn rom_byte_orders_normalise() {
    let z = test_rom(0x1100);
    let mut v = z.clone();
    v.chunks_exact_mut(2).for_each(|c| c.swap(0, 1));
    let mut n = z.clone();
    n.chunks_exact_mut(4).for_each(|c| c.reverse());
    assert_eq!(&v[..4], &[0x37, 0x80, 0x40, 0x12]);
    assert_eq!(&n[..4], &[0x40, 0x12, 0x37, 0x80]);
    assert_eq!(Cartridge::new(v).unwrap().rom, z);
    assert_eq!(Cartridge::new(n).unwrap().rom, z);
    assert_eq!(Cartridge::new(z.clone()).unwrap().rom, z);
    assert_eq!(Cartridge::new(z).unwrap().cic, Cic::C6102);
    assert!(Cartridge::new(vec![0; 16]).is_err());
}

#[test]
fn bus_rdram_and_mirrors() {
    let mut s = sys();
    s.write_u32(0x100, 0x1122_3344);
    assert_eq!(s.read_u8(0x101), 0x22);
    assert_eq!(s.read_u16(0x102), 0x3344);
    s.write_u64(0x200, 0x0102_0304_0506_0708);
    assert_eq!(s.read_u32(0x204), 0x0506_0708);
    assert_eq!(s.read_u64(0x200), 0x0102_0304_0506_0708);
    // SP DMEM, mirrored every 0x2000 through 0x0403_FFFF.
    s.write_u32(0x0400_0010, 0xCAFE_BABE);
    assert_eq!(s.read_u32(0x0400_0010), 0xCAFE_BABE);
    assert_eq!(s.read_u32(0x0400_2010), 0xCAFE_BABE);
    assert_eq!(s.read_u32(0x0403_E010), 0xCAFE_BABE);
    // 8/16-bit stores to SP memory write the whole word (zero-filled);
    // 64-bit stores only the upper word.
    s.write_u8(0x0400_0013, 0x55);
    assert_eq!(s.read_u32(0x0400_0010), 0x0000_0055);
    s.write_u32(0x0400_0014, 0x1111_1111);
    s.write_u64(0x0400_0010, 0xAAAA_AAAA_BBBB_BBBB);
    assert_eq!(s.read_u32(0x0400_0010), 0xAAAA_AAAA);
    assert_eq!(s.read_u32(0x0400_0014), 0x1111_1111);
    // IMEM
    s.write_u16(0x0400_1000, 0xBEEF);
    assert_eq!(s.rsp.mem()[0x1000], 0xBE);
    assert_eq!(s.read_u32(0x0400_1000), 0xBEEF_0000);
    // MI version, open bus, ROM, PIF
    assert_eq!(s.read_u32(0x0430_0004), 0x0202_0102);
    assert_eq!(s.read_u32(0x0490_0004), open_bus(0x0490_0004));
    assert_eq!(s.read_u32(0x1000_0000), 0x8037_1240);
    assert_eq!(s.read_u32(0x1000_2000), open_bus(0x1000_2000)); // beyond the image
    assert_eq!(s.read_u32(0x1FC0_0000), 0);
    s.write_u32(0x1FC0_07C0, 0x1234_5678);
    assert_eq!(s.read_u8(0x1FC0_07C1), 0x34);
    assert_eq!(s.si.pif_ram[0], 0x12);
    s.write_u16(0x1FC0_07C0, 0x31E2);
    assert_eq!(s.read_u32(0x1FC0_07C0), 0x31E2_0000);
}

#[test]
fn mmio_subword_and_64bit_writes() {
    let mut s = sys();
    // Byte write lands in its lane of the 32-bit register: low byte = set SP mask.
    s.write_u8(0x0430_000F, 0x02);
    assert_eq!(s.read_u32(0x0430_000C), 1);
    // Halfword in the upper lane (bit 17 = set SI mask... bits 16..31 -> shifted 16).
    s.write_u16(0x0430_000C, 0x0000);
    assert_eq!(s.mi.mask, 1);
    // 64-bit write uses only the upper word.
    s.write_u64(0x0430_000C, (0x0000_0008u64 << 32) | 0x0000_0002); // set SI via upper word? 0x8 = set SI
    assert_eq!(s.mi.mask, 1 | 2);
}

#[test]
fn mi_mask_and_interrupts() {
    let mut s = sys();
    s.write_u32(0x0430_000C, 0xAAA); // set all six
    assert_eq!(s.mi.mask, 0x3F);
    s.write_u32(0x0430_000C, 0x004); // clear SI (bit 1 of mask)
    assert_eq!(s.mi.mask, 0x3F & !2);
    s.mi.raise(MI_INTR_DP | MI_INTR_VI);
    assert_eq!(s.read_u32(0x0430_0008), MI_INTR_DP | MI_INTR_VI);
    s.write_u32(0x0430_0000, 1 << 11); // clear DP
    assert_eq!(s.mi.intr, MI_INTR_VI);
    s.write_u32(0x0430_0000, 0x40 | (1 << 8)); // init length 0x40 + init mode
    assert_eq!(s.read_u32(0x0430_0000), 0x40 | 0x80);
}

#[test]
fn pi_dma_and_interrupt_timing() {
    let mut s = sys();
    s.service_at(1000);
    s.write_u32(0x0460_0000, 0x1000); // DRAM
    s.write_u32(0x0460_0004, 0x1000_0100); // CART
    s.write_u32(0x0460_000C, 0x3F); // WR_LEN: cart -> RDRAM, 64 bytes
    let rom = s.cart.rom.clone();
    assert_eq!(&s.rdram.bytes_mut()[0x1000..0x1040], &rom[0x100..0x140]);
    assert_eq!(s.read_u32(0x0460_0010) & 1, 1, "busy");
    assert_eq!(s.mi.intr & MI_INTR_PI, 0);
    let due = s.ev[crate::sys::EV_PI];
    assert!(due > 1000 + 64, "completion delayed (got {due})");
    s.service_at(due - 1);
    assert_eq!(s.mi.intr & MI_INTR_PI, 0);
    s.service_at(due);
    assert_ne!(s.mi.intr & MI_INTR_PI, 0);
    assert_eq!(s.read_u32(0x0460_0010), 8, "interrupt flag, not busy");
    assert_eq!(s.read_u32(0x0460_0000), 0x1040);
    assert_eq!(s.read_u32(0x0460_0004), 0x1000_0140);
    s.write_u32(0x0460_0010, 2); // clear interrupt
    assert_eq!(s.mi.intr & MI_INTR_PI, 0);
}

#[test]
fn pi_dma_misaligned_dram_drops_tail_of_first_block() {
    let mut s = sys();
    s.rdram.bytes_mut()[0x1000..0x1200].fill(0xAA);
    s.write_u32(0x0460_0000, 0x1016); // DRAM, misaligned by 6
    s.write_u32(0x0460_0004, 0x1000_0000);
    s.write_u32(0x0460_000C, 200 - 1);
    let rom = s.cart.rom.clone();
    // First block: 122 bytes read, only 116 written; the next block resumes
    // at the following 8-byte boundary with the next cart byte.
    assert_eq!(&s.rdram.bytes_mut()[0x1016..0x1016 + 116], &rom[..116]);
    assert!(s.rdram.bytes_mut()[0x1016 + 116..0x1016 + 122].iter().all(|&b| b == 0xAA));
    assert_eq!(&s.rdram.bytes_mut()[0x1016 + 122..0x1016 + 200], &rom[122..200]);
    assert_eq!(s.rdram.bytes_mut()[0x1016 + 200], 0xAA);
    assert_eq!(s.read_u32(0x0460_0004), 0x1000_0000 + 200);
    assert_eq!(s.read_u32(0x0460_0000), 0x1016 + 202);
}

fn joy_block(s: &mut System, block: &[u8]) -> [u8; 64] {
    let mut b = [0u8; 64];
    b[..block.len()].copy_from_slice(block);
    b[63] = 1;
    s.rdram.bytes_mut()[0x2000..0x2040].copy_from_slice(&b);
    s.write_u32(0x0480_0000, 0x2000);
    s.write_u32(0x0480_0010, 0); // PIF_ADDR_WR64B
    s.write_u32(0x0480_0000, 0x3000);
    s.write_u32(0x0480_0004, 0); // PIF_ADDR_RD64B
    let mut out = [0u8; 64];
    out.copy_from_slice(&s.rdram.bytes_mut()[0x3000..0x3040]);
    out
}

#[test]
fn si_joybus_controller() {
    let mut s = sys();
    s.si.ports[0] = crate::si::Port { connected: true, buttons: buttons::A | buttons::C_LEFT, x: -5, y: 20 };
    // status, then read buttons on port 0; port 1 absent
    let r = joy_block(
        &mut s,
        &[
            0xFF, 0x01, 0x03, 0x00, 0xFF, 0xFF, 0xFF, // info on channel 0
            0xFF, 0x01, 0x04, 0x01, 0xFF, 0xFF, 0xFF, 0xFF, // buttons on channel 1 (absent)
            0xFE,
        ],
    );
    assert_eq!(&r[4..7], &[0x05, 0x00, 0x01]);
    assert_ne!(r[9] & 0x80, 0, "absent controller flags error");
    let r = joy_block(&mut s, &[0xFF, 0x01, 0x04, 0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFE]);
    assert_eq!(&r[4..8], &[0x80, 0x02, (-5i8) as u8, 20]);
    // The frame stays armed: a later read without a new write returns the
    // current controller state (libultra writes the read frame only once).
    assert_eq!(r[63] & 1, 1);
    s.si.ports[0].buttons = buttons::START;
    s.write_u32(0x0480_0000, 0x1000);
    s.write_u32(0x0480_0004, 0);
    assert_eq!(&s.rdram.bytes_mut()[0x1004..0x1006], &[0x10, 0x00]);
    // SI interrupt after a delay
    let due = s.ev[crate::sys::EV_SI];
    assert_eq!(s.read_u32(0x0480_0018) & 1, 1);
    s.service_at(due);
    assert_ne!(s.mi.intr & MI_INTR_SI, 0);
    assert_ne!(s.read_u32(0x0480_0018) & (1 << 12), 0);
    s.write_u32(0x0480_0018, 0);
    assert_eq!(s.mi.intr & MI_INTR_SI, 0);
}

#[test]
fn si_eeprom_roundtrip() {
    let mut s = sys();
    // skip 4 controller channels, then EEPROM write (tx 10, rx 1)
    let mut blk = vec![0u8, 0, 0, 0, 10, 1, 0x05, 3, 1, 2, 3, 4, 5, 6, 7, 8, 0xFF, 0xFE];
    joy_block(&mut s, &blk);
    assert_eq!(&s.si.eeprom[24..32], &[1, 2, 3, 4, 5, 6, 7, 8]);
    blk = vec![0, 0, 0, 0, 2, 8, 0x04, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xFE];
    let r = joy_block(&mut s, &blk);
    assert_eq!(&r[8..16], &[1, 2, 3, 4, 5, 6, 7, 8]);
    let r = joy_block(&mut s, &[0, 0, 0, 0, 1, 3, 0x00, 0, 0, 0, 0xFE]);
    assert_eq!(&r[7..10], &[0x00, 0x80, 0x00]);
}

#[test]
fn pif_control_byte() {
    let mut s = sys();
    s.write_u32(0x1FC0_07FC, 0x20);
    assert_eq!(s.si.pif_ram[63], 0x80);
    s.write_u32(0x1FC0_07C0, 0xFFFF_FFFF);
    s.write_u32(0x1FC0_07FC, 0x40);
    assert_eq!(s.si.pif_ram[0], 0);
}

#[test]
fn vi_line_timing_and_interrupt() {
    let mut s = sys();
    s.write_u32(0x0440_000C, 2); // V_INTR = 2
    let line = s.ev[crate::sys::EV_VI];
    // 3094 VI clocks per line at 48.68 MHz in CPU cycles
    assert!((5950..5970).contains(&line), "line = {line}");
    assert_eq!(s.read_u32(0x0440_0010), 0);
    s.service_at(line - 1);
    assert_eq!(s.read_u32(0x0440_0010), 0);
    s.service_at(line);
    assert_eq!(s.read_u32(0x0440_0010), 2);
    assert_ne!(s.mi.intr & MI_INTR_VI, 0);
    s.write_u32(0x0440_0010, 0); // clears the interrupt
    assert_eq!(s.mi.intr & MI_INTR_VI, 0);
    // a whole default field is ~1/60 s
    s.vi.frame_done = false;
    s.service_at(1_562_500 + 20_000);
    assert!(s.vi.frame_done);
}

#[test]
fn vi_configured_line_length_and_field_bit() {
    let mut s = sys();
    s.write_u32(0x0440_0000, 0x40 | 3); // serrate + 32bpp
    s.write_u32(0x0440_0018, 0x20D);
    s.write_u32(0x0440_001C, 0x0C15);
    let mut fields = 0;
    let mut t = 0u64;
    while fields < 2 {
        t = s.ev[crate::sys::EV_VI];
        s.service_at(t);
        if s.vi.half == 0 {
            fields += 1;
        }
    }
    assert_eq!(s.vi.field, 0);
    assert_eq!(s.read_u32(0x0440_0010), 0);
    // two fields of 525 half-lines at 3094 clocks per line
    let expect = 2.0 * 525.0 / 2.0 * 3094.0 * 93_750_000.0 / 48_681_812.0;
    assert!((t as f64 - expect).abs() < 6000.0, "t={t} expect={expect}");
}

#[test]
fn vi_frame_conversion() {
    let mut s = sys();
    s.write_u32(0x0440_0000, 2); // 16-bit
    s.write_u32(0x0440_0004, 0);
    s.write_u32(0x0440_0008, 320);
    s.write_u32(0x0440_0024, 0x006C_02EC);
    s.write_u32(0x0440_0028, 0x0025_01FF);
    s.write_u32(0x0440_0030, 0x200);
    s.write_u32(0x0440_0034, 0x400);
    s.rdram.bytes_mut()[0] = 0xF8;
    s.rdram.bytes_mut()[1] = 0x01; // pure red, 5551
    s.service_at(4_000_000);
    assert_eq!((s.vi.width, s.vi.height), (320, 240));
    // V start 0x25 is one line below the top of the NTSC window (0x22):
    // the first line is black, the framebuffer starts on the second, and
    // only 237 of its lines are shown.
    assert_eq!(&s.vi.frame[..4], &[0, 0, 0, 255]);
    assert_eq!(&s.vi.frame[320 * 4..320 * 4 + 4], &[255, 0, 0, 255]);
    assert_eq!(&s.vi.frame[238 * 320 * 4..238 * 320 * 4 + 4], &[0, 0, 0, 255]);
    assert_eq!(s.vi.frame.len(), 320 * 240 * 4);
    s.write_u32(0x0440_0000, 0); // blank
    s.service_at(8_000_000);
    assert_eq!(&s.vi.frame[..4], &[0, 0, 0, 255]);
}

#[test]
fn ai_fifo_and_audio() {
    let mut s = sys();
    s.service_at(100);
    for i in 0..16usize {
        s.rdram.bytes_mut()[0x4000 + i * 2..0x4002 + i * 2].copy_from_slice(&((i as i16) * 100).to_be_bytes());
    }
    s.write_u32(0x0450_0010, 1000); // DACRATE -> VI/1001 Hz
    assert_eq!(s.ai.sample_rate(), (48_681_812u64 / 1001) as u32);
    s.write_u32(0x0450_0000, 0x4000);
    s.write_u32(0x0450_0004, 32); // 8 stereo frames
    assert_eq!(s.ai.out.len(), 0, "nothing plays until DMA enabled");
    s.write_u32(0x0450_0008, 1);
    assert_eq!(s.read_u32(0x0450_000C) >> 30 & 1, 1);
    assert_eq!(s.read_u32(0x0450_000C) >> 31, 0);
    s.write_u32(0x0450_0000, 0x4000);
    s.write_u32(0x0450_0004, 32);
    assert_eq!(s.read_u32(0x0450_000C) >> 31, 1, "full");
    s.write_u32(0x0450_0000, 0x4000);
    s.write_u32(0x0450_0004, 32); // dropped: FIFO full
    assert_eq!(s.ai.out.len(), 16);
    assert_eq!(&s.ai.out[..4], &[0, 100, 200, 300]);
    let dur = (32 / 4) * 1001 * 93_750_000u64 / 48_681_812;
    assert_eq!(s.ev[crate::sys::EV_AI], 100 + dur);
    let rem = s.read_u32(0x0450_0004);
    assert_eq!(rem, 32);
    s.service_at(100 + dur);
    assert_ne!(s.mi.intr & MI_INTR_AI, 0);
    assert_eq!(s.read_u32(0x0450_000C) >> 31, 0, "second buffer started");
    assert_eq!(s.ai.out.len(), 32);
    s.service_at(100 + 2 * dur);
    assert_eq!(s.read_u32(0x0450_000C) >> 30 & 1, 0, "idle");
    s.write_u32(0x0450_000C, 0);
    assert_eq!(s.mi.intr & MI_INTR_AI, 0);
}

#[test]
fn isviewer_debug_output() {
    let mut s = sys();
    s.write_u32(0x13FF_0000, 0x4953_3634);
    assert_eq!(s.read_u32(0x13FF_0000), 0x4953_3634);
    s.write_u32(0x13FF_0020, 0x4865_6C6C);
    s.write_u8(0x13FF_0024, b'o');
    s.write_u32(0x13FF_0014, 5);
    assert_eq!(s.debug, b"Hello");
    assert_eq!(s.read_u32(0x13FF_0014), 0);
}

#[test]
fn cart_write_latch_and_sram() {
    let mut s = sys();
    s.write_u32(0x1000_0100, 0xA5A5_5A5A);
    assert_eq!(s.read_u32(0x1000_0000), 0xA5A5_5A5A);
    assert_eq!(s.read_u32(0x1000_0000), 0x8037_1240);
    // Only the first write while the bus is busy counts; IO_BUSY reflects it.
    s.write_u32(0x1000_0000, 0xBADC_0FFE);
    s.write_u32(0x1000_0004, 0x000D_ECAF);
    assert_eq!(s.read_u32(0x0460_0010) & 2, 2, "IO busy after write");
    assert_eq!(s.read_u8(0x1000_0000), 0xBA);
    assert_eq!(s.read_u32(0x0460_0010) & 2, 0, "read ends the write");
    // The latched value decays once the write has completed.
    s.write_u16(0x1000_0000, 0xBADC);
    s.service_at(s.now + crate::pi::PI_WRITE_CYCLES);
    assert_eq!(s.read_u32(0x1000_0000), 0x8037_1240);
    s.write_u32(0x0800_0004, 0x0102_0304);
    s.write_u8(0x0800_0005, 0xFF);
    assert_eq!(s.read_u32(0x0800_0004), 0x01FF_0304);
}

#[test]
fn cart_subword_reads_skip_second_half_of_word() {
    let mut s = sys();
    let w0 = s.read_u32(0x1000_0000);
    let w1 = s.read_u32(0x1000_0004);
    assert_eq!(s.read_u16(0x1000_0000), (w0 >> 16) as u16);
    assert_eq!(s.read_u16(0x1000_0002), (w1 >> 16) as u16);
    assert_eq!(s.read_u8(0x1000_0001), (w0 >> 16) as u8);
    assert_eq!(s.read_u8(0x1000_0002), (w1 >> 24) as u8);
    assert_eq!(s.read_u8(0x1000_0003), (w1 >> 16) as u8);
}

#[test]
fn n64_new_boots_hle_state() {
    let n = N64::new(test_rom(0x2000)).unwrap();
    assert_eq!(n.sys.rsp.mem()[..4], [0x80, 0x37, 0x12, 0x40]);
    assert_eq!(n.sys.si.pif_ram[0x24..0x28], [0, 0, 0x3F, 0x3F]);
    assert_eq!(n.sys.pi.dom[0], 0x40);
    assert_eq!(n.sys.pi.dom[1], 0x12);
    assert_eq!(n.sys.pi.dom[3], 3);
    assert_eq!(n.frame_width(), 320);
    assert!(N64::new(vec![0; 10]).is_err());
}

#[test]
fn run_frame_completes_a_field() {
    let mut n = N64::new(test_rom(0x2000)).unwrap();
    n.run_frame();
    let c = n.total_cycles();
    assert!((1_500_000..1_650_000).contains(&c), "field took {c} cycles");
    assert_eq!(n.frame_rgba().len() as u32, n.frame_width() * n.frame_height() * 4);
    n.run_cycles(1000);
    assert_eq!(n.total_cycles(), c + 1000);
}

/// Needs the real CPU core: hand-assembled program at ROM 0x40 (runs at
/// 0xA400_0040 out of DMEM) that stores a word to RDRAM and prints via ISViewer.
#[test]
#[ignore = "requires the real VR4300 core (n64-cpu is a stub)"]
fn smoke_synthetic_rom() {
    let mut rom = test_rom(0x1000);
    let prog: [u32; 13] = [
        0x3C08_A000, // lui   t0, 0xA000
        0x3508_1000, // ori   t0, t0, 0x1000
        0x3C09_DEAD, // lui   t1, 0xDEAD
        0x3529_BEEF, // ori   t1, t1, 0xBEEF
        0xAD09_0000, // sw    t1, 0(t0)
        0x3C0A_B3FF, // lui   t2, 0xB3FF
        0x3C0B_4849, // lui   t3, 0x4849
        0xAD4B_0020, // sw    t3, 0x20(t2)
        0x340C_0002, // ori   t4, zero, 2
        0xAD4C_0014, // sw    t4, 0x14(t2)
        0x1000_FFFF, // b     .
        0x0000_0000, // nop
        0x0000_0000,
    ];
    for (i, w) in prog.iter().enumerate() {
        rom[0x40 + i * 4..0x44 + i * 4].copy_from_slice(&w.to_be_bytes());
    }
    let mut n = N64::new(rom).unwrap();
    n.run_cycles(10_000);
    assert_eq!(&n.rdram()[0x1000..0x1004], &[0xDE, 0xAD, 0xBE, 0xEF]);
    assert_eq!(n.take_debug_output(), b"HI");
}

#[test]
fn mi_repeat_mode_repeats_next_rdram_write() {
    let mut s = sys();
    s.rdram.bytes_mut()[0x1000..0x1100].fill(0xFF);
    s.write_u32(0x0430_0000, 0x100 | (10 - 1)); // repeat mode, 10 bytes
    assert_eq!(s.read_u32(0x0430_0000) & 0x80, 0x80);
    s.write_u32(0x1004, 0x1234_5678);
    // Bytes 4..10 relative to the aligned doubleword, word pattern repeated.
    assert_eq!(&s.rdram.bytes_mut()[0x1000..0x100C], &[0xFF, 0xFF, 0xFF, 0xFF, 0x12, 0x34, 0x56, 0x78, 0x12, 0x34, 0xFF, 0xFF]);
    assert_eq!(s.read_u32(0x0430_0000) & 0x80, 0, "one-shot");
    s.write_u32(0x1004, 0);
    assert_eq!(s.read_u32(0x1008), 0x1234_FFFF);
    // Wraps within a 2 KiB block.
    s.write_u32(0x0430_0000, 0x100 | 15);
    s.write_u64(0x17F8, 0);
    assert_eq!(s.read_u64(0x17F8), 0);
    assert_eq!(s.read_u64(0x1000), 0);
    assert_eq!(s.read_u64(0x1800), 0);
}

#[test]
fn subword_stores_drive_whole_register_onto_32bit_targets() {
    let mut s = sys();
    let r = 0x1234_5678u64;
    // SP memory / PIF RAM: the whole shifted register lands in the word.
    s.store_u8(0x0400_0005, r);
    assert_eq!(s.read_u32(0x0400_0004), 0x5678_0000);
    s.store_u8(0x0400_000F, r);
    assert_eq!(s.read_u32(0x0400_000C), 0x1234_5678);
    s.store_u16(0x1FC0_07C2, r);
    assert_eq!(s.read_u32(0x1FC0_07C0), 0x1234_5678);
    s.store_u8(0x1FC0_07C2, r);
    assert_eq!(s.read_u32(0x1FC0_07C0), 0x3456_7800);
    // Cartridge space latches the bus word.
    s.store_u8(0x1000_0001, r);
    assert_eq!(s.read_u32(0x1000_0000), 0x5678_0000);
    // RDRAM normally takes only the addressed byte...
    s.write_u32(0x2000, 0xFFFF_FFFF);
    s.store_u8(0x2001, r);
    assert_eq!(s.read_u32(0x2000), 0xFF78_FFFF);
    // ...but in repeat mode the whole bus word is repeated.
    s.write_u32(0x0430_0000, 0x100 | 7);
    s.store_u8(0x2001, r);
    assert_eq!(s.read_u32(0x2000), 0xFF78_0000);
    assert_eq!(s.read_u32(0x2004), 0x5678_0000);
}

/// Program at ROM 0x40 (runs from DMEM at 0xA400_0040): a summing loop with a
/// branch-likely, a store/load round trip, MULT/MFLO, then `b .`.
fn accuracy_test_rom() -> Vec<u8> {
    let mut r = test_rom(0x2000);
    let prog: [u32; 13] = [
        0x2408_0064, // addiu t0, zero, 100
        0x2409_0000, // addiu t1, zero, 0
        0x0128_4821, // loop: addu t1, t1, t0
        0x2508_FFFF, // addiu t0, t0, -1
        0x5500_FFFD, // bnel  t0, zero, loop
        0x254A_0001, // addiu t2, t2, 1 (delay slot, only when taken)
        0x3C0B_A400, // lui   t3, 0xA400
        0xAD69_0100, // sw    t1, 0x100(t3)
        0x8D6C_0100, // lw    t4, 0x100(t3)
        0x018C_0018, // mult  t4, t4
        0x0000_6812, // mflo  t5
        0x1000_FFFF, // b .
        0x0000_0000, // nop
    ];
    for (i, w) in prog.iter().enumerate() {
        r[0x40 + 4 * i..0x44 + 4 * i].copy_from_slice(&w.to_be_bytes());
    }
    r
}

fn accuracy_results(n: &N64) -> [u64; 4] {
    let c = n.cpu();
    [c.gpr(9), c.gpr(10), c.gpr(12), c.gpr(13)]
}

#[test]
fn fast_mode_matches_cycle_mode() {
    let mut cyc = N64::new(accuracy_test_rom()).unwrap();
    let t2 = cyc.cpu().gpr(10);
    cyc.run_cycles(20_000);
    let expect = [5050, t2 + 99, 5050, 5050 * 5050];
    assert_eq!(accuracy_results(&cyc), expect);

    let mut fast = N64::new(accuracy_test_rom()).unwrap();
    fast.set_accuracy(Accuracy::Fast);
    assert_eq!(fast.accuracy(), Accuracy::Fast);
    fast.run_cycles(20_000);
    assert_eq!(accuracy_results(&fast), expect);
    assert!(fast.total_cycles() >= 20_000);

    // Switching back and forth at arbitrary points.
    let mut sw = N64::new(accuracy_test_rom()).unwrap();
    for i in 0..400 {
        let a = if i % 2 == 0 { Accuracy::Fast } else { Accuracy::Cycle };
        sw.set_accuracy(a);
        sw.run_cycles(1 + i % 7);
    }
    sw.set_accuracy(Accuracy::Cycle);
    sw.run_cycles(20_000);
    assert_eq!(accuracy_results(&sw), expect);
}

#[test]
fn pif_cic_6105_challenge() {
    // All-zero challenge, worked by hand through the algorithm: key 0xB
    // gives 0xB, then LUT1 → 0xF, LUT0 → 0x9, then 0xF/0x9 alternate.
    let mut s = sys();
    s.write_u32(0x1FC0_07FC, 0x02);
    assert_eq!(s.si.pif_ram[48..52], [0xBF, 0x9F, 0x9F, 0x9F]);
    assert_eq!(s.si.pif_ram[62], 0x9F);
    assert_eq!(s.si.pif_ram[63], 0);
    // Non-trivial challenge: first nibble 1 → (0xB + 5) & 0xF = 0.
    let mut c = [0u8; 30];
    c[0] = 1;
    let r = crate::si::cic_6105_response(&c);
    assert_eq!(r[0], 0x0);
    // mag 0 with sgn 0 → stays on LUT0: key = LUT0[0] = 4.
    assert_eq!(r[1], 0x4);
}

#[test]
fn si_eeprom_16k_size_and_type() {
    // Block 200 is beyond a 4 Kbit part (64 blocks) but valid for 16 Kbit.
    let wr = vec![0u8, 0, 0, 0, 10, 1, 0x05, 200, 9, 8, 7, 6, 5, 4, 3, 2, 0xFF, 0xFE];
    let rd = vec![0u8, 0, 0, 0, 2, 8, 0x04, 200, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xFE];
    let st = [0u8, 0, 0, 0, 1, 3, 0x00, 0, 0, 0, 0xFE];
    let mut s = sys();
    joy_block(&mut s, &wr);
    assert_eq!(s.si.save_gen, 0);
    assert!(s.si.eeprom.iter().all(|&b| b == 0));
    assert_eq!(&joy_block(&mut s, &st)[7..9], &[0x00, 0x80]);
    s.si.eeprom_16k = true;
    joy_block(&mut s, &wr);
    assert_eq!(s.si.save_gen, 1);
    assert_eq!(&s.si.eeprom[1600..1608], &[9, 8, 7, 6, 5, 4, 3, 2]);
    assert_eq!(&joy_block(&mut s, &rd)[8..16], &[9, 8, 7, 6, 5, 4, 3, 2]);
    assert_eq!(&joy_block(&mut s, &st)[7..9], &[0x00, 0xC0]);
}

#[test]
fn eeprom_16k_detected_by_game_id() {
    let mut rom = vec![0u8; 0x1000];
    rom[0x3B..0x3F].copy_from_slice(b"NFUE");
    assert!(crate::Cartridge::new(rom.clone()).unwrap().eeprom_16k());
    rom[0x3B..0x3F].copy_from_slice(b"CZLE");
    assert!(!crate::Cartridge::new(rom).unwrap().eeprom_16k());
}

#[test]
fn controller_pak_read_write() {
    let mut s = sys();
    // Controller 1 reports a pak, controller 2 does not.
    s.si.ports[1].connected = true;
    let r = joy_block(&mut s, &[1, 3, 0x00, 0, 0, 0, 1, 3, 0x00, 0, 0, 0, 0xFE]);
    assert_eq!((&r[3..6], &r[9..12]), (&[0x05, 0x00, 0x01][..], &[0x05, 0x00, 0x02][..]));
    // The fresh pak is formatted: ID block checksums and inode checksum.
    let pak = crate::si::formatted_pak();
    assert_eq!(&pak[0x3C..0x40], &[0x66, 0x25, 0x99, 0xCD]);
    assert_eq!(&pak[0x100..0x104], &[0x00, 0x71, 0x00, 0x03]);
    // Write 32 bytes to block 0x0400, read them back with the data CRC.
    let data: Vec<u8> = (0..32).map(|i| i * 7 + 1).collect();
    let mut w = vec![35u8, 1, 0x03, 0x04, 0x00];
    w.extend_from_slice(&data);
    w.extend_from_slice(&[0xFF, 0xFE]);
    let r = joy_block(&mut s, &w);
    assert_eq!(r[37], crate::si::crc8(&data));
    assert_eq!(s.si.save_gen, 1);
    assert_eq!(&s.si.pak[0x400..0x420], &data[..]);
    let mut rd = vec![3u8, 33, 0x02, 0x04, 0x00];
    rd.extend_from_slice(&[0xFF; 33]);
    rd.push(0xFE);
    let r = joy_block(&mut s, &rd);
    assert_eq!(&r[5..37], &data[..]);
    assert_eq!(r[37], crate::si::crc8(&data));
}

#[test]
fn flashram_erase_program_read() {
    let mut s = sys();
    s.has_flash = true;
    let dma = |s: &mut System, cart: u32, dram: u32, len: u32, to_rdram: bool| {
        s.write_u32(0x0460_0000, dram);
        s.write_u32(0x0460_0004, cart);
        s.write_u32(if to_rdram { 0x0460_000C } else { 0x0460_0008 }, len - 1);
        s.service_at(s.now + 1_000_000);
    };
    // Silicon ID.
    s.write_u32(0x0801_0000, 0xE100_0000);
    dma(&mut s, 0x0800_0000, 0x1000, 8, true);
    assert_eq!(&s.rdram.bytes_mut()[0x1000..0x1008], &[0x11, 0x11, 0x80, 0x01, 0x00, 0xC2, 0x00, 0x1E]);
    // Program page 5: fill the buffer by DMA, then program.
    let page: Vec<u8> = (0..128u32).map(|i| (i * 3 + 5) as u8).collect();
    s.rdram.bytes_mut()[0x2000..0x2080].copy_from_slice(&page);
    s.write_u32(0x0801_0000, 0xB400_0000);
    dma(&mut s, 0x0800_0000, 0x2000, 128, false);
    s.write_u32(0x0801_0000, 0xA500_0005);
    assert_eq!(s.read_u32(0x0800_0000), 0x1111_8004);
    assert_eq!(s.flash.gen, 1);
    s.write_u32(0x0800_0000, 0);
    assert_eq!(s.read_u32(0x0800_0000), 0x1111_8001);
    // Read it back: the DMA address counts 16-bit units (page * 64).
    s.write_u32(0x0801_0000, 0xF000_0000);
    dma(&mut s, 0x0800_0000 + 5 * 64, 0x3000, 128, true);
    assert_eq!(&s.rdram.bytes_mut()[0x3000..0x3080], &page[..]);
    // Sector erase: the whole 128-page sector becomes 0xFF again.
    s.write_u32(0x0801_0000, 0x4B00_0005);
    s.write_u32(0x0801_0000, 0x7800_0000);
    assert_eq!(s.read_u32(0x0800_0000), 0x1111_8008);
    assert!(s.flash.mem.iter().all(|&b| b == 0xFF));
    // A machine round-trips all four memories through the save blob.
    assert_eq!(s.flash.mem.len() + s.si.pak.len() + s.sram.len() + s.si.eeprom.len(), 198_656);
}
