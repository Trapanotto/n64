//! Headless N64 runner: loads a ROM, runs a number of frames, relays ISViewer
//! debug output, and can write PNG screenshots. Std only.

use std::fs;
use std::io::{self, Write};
use std::process::ExitCode;
use std::time::Instant;

use n64_core::{Accuracy, N64};

/// NTSC N64 PClock frequency in Hz.
const PCLOCK_HZ: f64 = 93_750_000.0;
const DEFAULT_FRAMES: u64 = 600;

struct Args {
    rom: String,
    frames: u64,
    screenshot: Option<String>,
    screenshot_every: Option<u64>,
    until_text: Option<String>,
    quiet: bool,
    fast: bool,
    performance: bool,
    /// Save memory file: loaded at start if present, written at the end.
    save: Option<String>,
    /// Scripted controller-1 input: (first frame, buttons, frames held).
    presses: Vec<(u64, u16, u64)>,
    /// Write "frame cycles hash" for every frame to this file.
    frame_hashes: Option<String>,
    /// Frame numbers at which to print the speed since the previous mark.
    marks: Vec<u64>,
    /// RDP renderer worker threads (0 = inline).
    rdp_threads: usize,
}

fn usage() -> &'static str {
    "usage: n64-cli <rom> [--frames N] [--screenshot out.png] [--screenshot-every K] [--until-text STR] [--quiet] [--fast | --performance] [--save FILE] [--press FRAME:BUTTONS[:HOLD]]... [--frame-hashes FILE] [--marks F1,F2,...] [--rdp-threads N]"
}

fn parse_args(argv: &[String]) -> Result<Args, String> {
    let mut rom = None;
    let mut args = Args {
        rom: String::new(),
        frames: DEFAULT_FRAMES,
        screenshot: None,
        screenshot_every: None,
        until_text: None,
        quiet: false,
        fast: false,
        performance: false,
        save: None,
        presses: Vec::new(),
        frame_hashes: None,
        marks: Vec::new(),
        rdp_threads: 0,
    };
    let mut i = 0;
    while i < argv.len() {
        let a = argv[i].as_str();
        let mut value = |name: &str| -> Result<String, String> {
            i += 1;
            argv.get(i).cloned().ok_or_else(|| format!("{name} requires a value"))
        };
        match a {
            "--frames" => {
                let v = value("--frames")?;
                args.frames = v.parse().map_err(|_| format!("invalid --frames value: {v}"))?;
            }
            "--screenshot" => args.screenshot = Some(value("--screenshot")?),
            "--screenshot-every" => {
                let v = value("--screenshot-every")?;
                let k: u64 = v.parse().map_err(|_| format!("invalid --screenshot-every value: {v}"))?;
                if k == 0 {
                    return Err("--screenshot-every must be >= 1".into());
                }
                args.screenshot_every = Some(k);
            }
            "--until-text" => args.until_text = Some(value("--until-text")?),
            "--quiet" => args.quiet = true,
            "--fast" => args.fast = true,
            "--performance" => args.performance = true,
            "--save" => args.save = Some(value("--save")?),
            "--press" => {
                let v = value("--press")?;
                args.presses.push(parse_press(&v)?);
            }
            "--rdp-threads" => {
                let v = value("--rdp-threads")?;
                args.rdp_threads = v.parse().map_err(|_| format!("invalid --rdp-threads value: {v}"))?;
            }
            "--frame-hashes" => args.frame_hashes = Some(value("--frame-hashes")?),
            "--marks" => {
                let v = value("--marks")?;
                for m in v.split(',') {
                    args.marks.push(m.parse().map_err(|_| format!("invalid --marks value: {v}"))?);
                }
            }
            "-h" | "--help" => return Err(String::new()),
            s if s.starts_with("--") => return Err(format!("unknown option: {s}")),
            s => {
                if rom.is_some() {
                    return Err(format!("unexpected argument: {s}"));
                }
                rom = Some(s.to_string());
            }
        }
        i += 1;
    }
    args.rom = rom.ok_or("missing ROM path")?;
    Ok(args)
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let args = match parse_args(&argv) {
        Ok(a) => a,
        Err(e) => {
            if !e.is_empty() {
                eprintln!("n64-cli: {e}");
            }
            eprintln!("{}", usage());
            return ExitCode::from(2);
        }
    };

    let rom = match fs::read(&args.rom) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("n64-cli: cannot read {}: {e}", args.rom);
            return ExitCode::from(2);
        }
    };
    let mut n64 = match N64::new(rom) {
        Ok(n) => n,
        Err(e) => {
            eprintln!("n64-cli: cannot load ROM: {e}");
            return ExitCode::from(2);
        }
    };
    if args.performance {
        n64.set_accuracy(Accuracy::Performance);
    } else if args.fast {
        n64.set_accuracy(Accuracy::Fast);
    }
    n64.set_rdp_threads(args.rdp_threads);
    if let Some(path) = &args.save {
        if let Ok(data) = fs::read(path) {
            if !n64.load_save(&data) {
                eprintln!("n64-cli: {path} is not a save file of this emulator");
                return ExitCode::from(2);
            }
        }
    }

    let start = Instant::now();
    let mut accumulated: Vec<u8> = Vec::new();
    let mut frames_run: u64 = 0;
    let mut stdout = io::stdout();

    let mut hashes = String::new();
    let (mut mark_t, mut mark_c) = (start, 0u64);
    let mut pad: u16 = 0;
    for _ in 0..args.frames {
        let want = args.presses.iter().filter(|p| (p.0..p.0 + p.2).contains(&frames_run)).fold(0, |b, p| b | p.1);
        if want != pad {
            pad = want;
            n64.set_controller(0, pad, 0, 0);
        }
        n64.run_frame();
        frames_run += 1;
        if args.frame_hashes.is_some() {
            let h = fnv1a(n64.frame_rgba()) ^ ((n64.frame_width() as u64) << 48 | (n64.frame_height() as u64) << 32);
            hashes.push_str(&format!("{frames_run} {} {h:016x}\n", n64.total_cycles()));
        }
        if args.marks.contains(&frames_run) {
            let now = Instant::now();
            let c = n64.total_cycles();
            let dt = now.duration_since(mark_t).as_secs_f64();
            eprintln!("n64-cli: mark {frames_run}: {:.3}s {:.2}%", dt, (c - mark_c) as f64 / dt / PCLOCK_HZ * 100.0);
            (mark_t, mark_c) = (now, c);
        }

        let out = n64.take_debug_output();
        if !out.is_empty() {
            if !args.quiet {
                let _ = stdout.write_all(String::from_utf8_lossy(&out).as_bytes());
                let _ = stdout.flush();
            }
            accumulated.extend_from_slice(&out);
        }

        if let Some(k) = args.screenshot_every {
            if frames_run % k == 0 {
                let path = numbered_path(args.screenshot.as_deref().unwrap_or("frame.png"), frames_run);
                if let Err(e) = write_frame_png(&n64, &path) {
                    eprintln!("n64-cli: {e}");
                }
            }
        }

        if let Some(needle) = &args.until_text {
            if contains_bytes(&accumulated, needle.as_bytes()) {
                break;
            }
        }
    }

    if let Some(path) = &args.frame_hashes {
        if let Err(e) = fs::write(path, &hashes) {
            eprintln!("n64-cli: cannot write {path}: {e}");
            return ExitCode::from(2);
        }
    }

    if let Some(path) = &args.screenshot {
        if let Err(e) = write_frame_png(&n64, path) {
            eprintln!("n64-cli: {e}");
            return ExitCode::from(2);
        }
    }

    if let Some(path) = &args.save {
        if let Err(e) = fs::write(path, n64.save_data()) {
            eprintln!("n64-cli: cannot write {path}: {e}");
            return ExitCode::from(2);
        }
        eprintln!("n64-cli: save generation {}", n64.save_generation());
    }

    let elapsed = start.elapsed().as_secs_f64();
    let cycles = n64.cpu().cycles();
    let speed_pct = if elapsed > 0.0 {
        (cycles as f64 / elapsed) / PCLOCK_HZ * 100.0
    } else {
        0.0
    };
    eprintln!(
        "n64-cli: frames={frames_run} cycles={cycles} wall={elapsed:.3}s speed={speed_pct:.2}% of 93.75 MHz"
    );

    let cpu = n64.cpu();
    eprintln!(
        "n64-cli: pc={:016X} status={:08X} cause={:08X} epc={:016X} badvaddr={:016X} ra={:016X} r30={:016X}",
        cpu.pc(),
        cpu.cp0_reg(12) as u32,
        cpu.cp0_reg(13) as u32,
        cpu.cp0_reg(14),
        cpu.cp0_reg(8),
        cpu.gpr(31),
        cpu.gpr(30)
    );

    let text = String::from_utf8_lossy(&accumulated);
    if let Some(failed) = systemtest_failures(&text) {
        if failed > 0 {
            eprintln!("n64-cli: n64-systemtest reported {failed} failed test(s)");
            return ExitCode::from(1);
        }
    }
    ExitCode::SUCCESS
}

/// 64-bit FNV-1a.
fn fnv1a(data: &[u8]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &b in data {
        h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

fn contains_bytes(hay: &[u8], needle: &[u8]) -> bool {
    needle.is_empty() || hay.windows(needle.len()).any(|w| w == needle)
}

/// `out.png` + frame 123 -> `out_000123.png`.
fn numbered_path(base: &str, frame: u64) -> String {
    let stem = base.strip_suffix(".png").unwrap_or(base);
    format!("{stem}_{frame:06}.png")
}

fn write_frame_png(n64: &N64, path: &str) -> Result<(), String> {
    let png = encode_png(n64.frame_width(), n64.frame_height(), n64.frame_rgba());
    fs::write(path, png).map_err(|e| format!("cannot write {path}: {e}"))
}

/// Parses n64-systemtest's final summary line, e.g. `Done! Tests: 262. Failed: 0`.
/// Returns the failure count if such a line is present.
fn systemtest_failures(text: &str) -> Option<u64> {
    for line in text.lines() {
        let line = line.trim();
        if let Some(idx) = line.find("Done! Tests:") {
            let rest = &line[idx..];
            if let Some(fidx) = rest.find("Failed:") {
                let num: String = rest[fidx + "Failed:".len()..]
                    .trim_start()
                    .chars()
                    .take_while(|c| c.is_ascii_digit())
                    .collect();
                if let Ok(n) = num.parse() {
                    return Some(n);
                }
            }
        }
        // Newer versions: `Finished in 5.38s. Base: Failed 151 of 3721 tests (...)`.
        if let Some(idx) = line.find("Finished in") {
            if let Some(fidx) = line[idx..].find("Failed ") {
                let num: String = line[idx + fidx + "Failed ".len()..]
                    .chars()
                    .take_while(|c| c.is_ascii_digit())
                    .collect();
                if let Ok(n) = num.parse() {
                    return Some(n);
                }
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// PNG encoding (8-bit RGBA, stored deflate blocks)
// ---------------------------------------------------------------------------

fn crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let (mut a, mut b) = (1u32, 0u32);
    for chunk in data.chunks(5552) {
        for &x in chunk {
            a += x as u32;
            b += a;
        }
        a %= MOD;
        b %= MOD;
    }
    (b << 16) | a
}

fn push_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let crc = crc32(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

/// Wraps `raw` in a zlib stream made of stored (uncompressed) deflate blocks.
fn zlib_stored(raw: &[u8]) -> Vec<u8> {
    const MAX_BLOCK: usize = 65535;
    let mut out = vec![0x78, 0x01]; // CMF/FLG: deflate, 32K window, no dict, check ok
    let mut blocks = raw.chunks(MAX_BLOCK).peekable();
    if blocks.peek().is_none() {
        // Empty payload: one final empty stored block.
        out.extend_from_slice(&[0x01, 0x00, 0x00, 0xFF, 0xFF]);
    }
    while let Some(block) = blocks.next() {
        let last = blocks.peek().is_none();
        out.push(if last { 0x01 } else { 0x00 });
        let len = block.len() as u16;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(block);
    }
    out.extend_from_slice(&adler32(raw).to_be_bytes());
    out
}

/// Encodes RGBA8888 pixels (`width * height * 4` bytes) as a PNG file.
fn encode_png(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let stride = w * 4;

    // Scanlines, each prefixed with filter type 0 (None).
    let mut raw = Vec::with_capacity(h * (stride + 1));
    for y in 0..h {
        raw.push(0);
        let start = y * stride;
        match rgba.get(start..start + stride) {
            Some(row) => raw.extend_from_slice(row),
            None => raw.resize(raw.len() + stride, 0),
        }
    }

    let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]); // bit depth 8, RGBA, deflate, adaptive filter, no interlace
    push_chunk(&mut out, b"IHDR", &ihdr);
    push_chunk(&mut out, b"IDAT", &zlib_stored(&raw));
    push_chunk(&mut out, b"IEND", &[]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_press_values() {
        use n64_core::buttons::*;
        assert_eq!(parse_press("2500:START"), Ok((2500, START, 5)));
        assert_eq!(parse_press("10:a+b:30"), Ok((10, A | B, 30)));
        assert_eq!(parse_press("0:0x8000:1"), Ok((0, 0x8000, 1)));
        assert_eq!(parse_press("7:DU+CR"), Ok((7, D_UP | C_RIGHT, 5)));
        for bad in ["", "x:A", "5", "5:Q", "5:A:0", "5:A:1:2", "5:0xZZ"] {
            assert!(parse_press(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn crc32_of_iend() {
        assert_eq!(crc32(b"IEND"), 0xAE42_6082);
    }

    #[test]
    fn adler32_of_wikipedia() {
        assert_eq!(adler32(b"Wikipedia"), 0x11E6_0398);
    }

    #[test]
    fn png_has_signature_and_iend() {
        let px = vec![0xFFu8; 2 * 3 * 4];
        let png = encode_png(2, 3, &px);
        assert_eq!(&png[..8], &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        assert_eq!(&png[png.len() - 8..png.len() - 4], b"IEND");
        assert_eq!(&png[png.len() - 4..], &0xAE42_6082u32.to_be_bytes());
    }

    #[test]
    fn numbered_paths() {
        assert_eq!(numbered_path("out.png", 123), "out_000123.png");
    }

    #[test]
    fn systemtest_summary_parsing() {
        assert_eq!(systemtest_failures("noise\nDone! Tests: 262. Failed: 0\n"), Some(0));
        assert_eq!(systemtest_failures("Done! Tests: 262. Failed: 3"), Some(3));
        assert_eq!(systemtest_failures("nothing here"), None);
        assert_eq!(
            systemtest_failures("Finished in 5.38s. Base: Failed 151 of 3721 tests (95% success rate)"),
            Some(151)
        );
    }
}

/// `FRAME:BUTTONS[:HOLD]`: hold BUTTONS on controller 1 from frame FRAME
/// (0-based, applied before that frame runs) for HOLD frames (default 5).
/// BUTTONS: `+`-separated names (A B Z START L R DU DD DL DR CU CD CL CR)
/// or a hex mask such as `0x1000`.
fn parse_press(s: &str) -> Result<(u64, u16, u64), String> {
    use n64_core::buttons::*;
    let bad = || format!("invalid --press value: {s} (expected FRAME:BUTTONS[:HOLD])");
    let mut it = s.split(':');
    let frame: u64 = it.next().and_then(|v| v.parse().ok()).ok_or_else(bad)?;
    let spec = it.next().ok_or_else(bad)?;
    let hold: u64 = match it.next() {
        Some(v) => v.parse().map_err(|_| bad())?,
        None => 5,
    };
    if it.next().is_some() || hold == 0 {
        return Err(bad());
    }
    let mut mask = 0u16;
    for name in spec.split('+') {
        mask |= match name.to_ascii_uppercase().as_str() {
            "A" => A,
            "B" => B,
            "Z" => Z,
            "START" | "S" => START,
            "L" => L,
            "R" => R,
            "DU" => D_UP,
            "DD" => D_DOWN,
            "DL" => D_LEFT,
            "DR" => D_RIGHT,
            "CU" => C_UP,
            "CD" => C_DOWN,
            "CL" => C_LEFT,
            "CR" => C_RIGHT,
            h if h.starts_with("0X") => u16::from_str_radix(&h[2..], 16).map_err(|_| bad())?,
            _ => return Err(bad()),
        };
    }
    Ok((frame, mask, hold))
}
