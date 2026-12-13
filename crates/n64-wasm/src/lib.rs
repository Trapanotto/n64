//! Raw C-ABI WebAssembly exports for the N64 core (no wasm-bindgen).
//!
//! The browser side (`web/emu-worker.js`) owns one machine at a time. All
//! state lives in a single global `Global` value; wasm is single-threaded so
//! the accessor below is only ever used from the one JS thread.

use std::alloc::{alloc, dealloc, Layout};
use std::ptr::addr_of_mut;

use n64_core::{Accuracy, N64};

struct Global {
    machine: Option<N64>,
    error: Vec<u8>,
    audio: Vec<i16>,
    debug: Vec<u8>,
    /// Fast (instruction-stepped) CPU mode, applied to every loaded machine.
    fast: bool,
}

static mut GLOBAL: Global = Global {
    machine: None,
    error: Vec::new(),
    audio: Vec::new(),
    debug: Vec::new(),
    fast: false,
};

#[allow(clippy::mut_from_ref)]
fn global() -> &'static mut Global {
    // SAFETY: wasm32-unknown-unknown is single-threaded and no export holds a
    // reference into GLOBAL across another export call.
    unsafe { &mut *addr_of_mut!(GLOBAL) }
}

fn machine() -> Option<&'static mut N64> {
    global().machine.as_mut()
}

// ---------------------------------------------------------------- memory ---

/// Allocate `len` bytes for JS to write into. Release with `n64_free`.
#[no_mangle]
pub extern "C" fn n64_alloc(len: usize) -> *mut u8 {
    let layout = Layout::from_size_align(len.max(1), 1).expect("bad layout");
    // SAFETY: layout has non-zero size.
    unsafe { alloc(layout) }
}

/// Free a buffer previously returned by `n64_alloc` with the same `len`.
#[no_mangle]
pub extern "C" fn n64_free(ptr: *mut u8, len: usize) {
    if ptr.is_null() {
        return;
    }
    let layout = Layout::from_size_align(len.max(1), 1).expect("bad layout");
    // SAFETY: caller contract: ptr/len came from n64_alloc.
    unsafe { dealloc(ptr, layout) }
}

// ------------------------------------------------------------------ ROM ---

/// Load a ROM image (copied out of `ptr..ptr+len`). Returns 0 on success,
/// -1 for invalid arguments, -2 if the core rejected the image.
#[no_mangle]
pub extern "C" fn n64_load_rom(ptr: *const u8, len: usize) -> i32 {
    let g = global();
    if ptr.is_null() {
        set_error(g, "null ROM pointer");
        return -1;
    }
    // SAFETY: caller passes a valid buffer of `len` bytes (from n64_alloc).
    let rom = unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec();
    match N64::new(rom) {
        Ok(mut n64) => {
            n64.set_accuracy(accuracy(g.fast));
            g.machine = Some(n64);
            g.error.clear();
            g.audio.clear();
            g.debug.clear();
            0
        }
        Err(msg) => {
            g.machine = None;
            set_error(g, &msg);
            -2
        }
    }
}

fn set_error(g: &mut Global, msg: &str) {
    g.error = msg.as_bytes().to_vec();
}

fn accuracy(fast: bool) -> Accuracy {
    if fast {
        Accuracy::Fast
    } else {
        Accuracy::Cycle
    }
}

/// Select the CPU timing model: non-zero = fast (instruction-stepped),
/// 0 = cycle-accurate pipeline. Applies to the current machine (at the
/// next instruction boundary) and to machines loaded later.
#[no_mangle]
pub extern "C" fn n64_set_fast(on: i32) {
    let g = global();
    g.fast = on != 0;
    if let Some(m) = g.machine.as_mut() {
        m.set_accuracy(accuracy(g.fast));
    }
}

#[no_mangle]
pub extern "C" fn n64_error_ptr() -> *const u8 {
    global().error.as_ptr()
}

#[no_mangle]
pub extern "C" fn n64_error_len() -> usize {
    global().error.len()
}

// ---------------------------------------------------------------- frames ---

/// Advance emulation by one video frame. No-op without a loaded ROM.
#[no_mangle]
pub extern "C" fn n64_run_frame() {
    if let Some(m) = machine() {
        m.run_frame();
    }
}

/// Pointer to the last completed frame (RGBA8888). Valid until the next
/// `n64_load_rom` call; re-read after every `n64_run_frame` (memory may grow).
#[no_mangle]
pub extern "C" fn n64_frame_ptr() -> *const u8 {
    match machine() {
        Some(m) => m.frame_rgba().as_ptr(),
        None => std::ptr::null(),
    }
}

#[no_mangle]
pub extern "C" fn n64_frame_width() -> u32 {
    machine().map_or(0, |m| m.frame_width())
}

#[no_mangle]
pub extern "C" fn n64_frame_height() -> u32 {
    machine().map_or(0, |m| m.frame_height())
}

// ----------------------------------------------------------------- input ---

/// Set controller `port` (0..=3). `buttons` uses the `n64_core::buttons`
/// bits; sticks are clamped to -128..=127 (the core expects roughly ±80).
#[no_mangle]
pub extern "C" fn n64_set_controller(port: u32, buttons: u32, stick_x: i32, stick_y: i32) {
    if let Some(m) = machine() {
        let sx = stick_x.clamp(-128, 127) as i8;
        let sy = stick_y.clamp(-128, 127) as i8;
        m.set_controller(port as usize, buttons as u16, sx, sy);
    }
}

// ----------------------------------------------------------------- audio ---

/// Drain pending audio into the internal buffer. Returns the number of i16
/// values (interleaved stereo L/R). Read them via `n64_audio_ptr`.
#[no_mangle]
pub extern "C" fn n64_audio_fetch() -> usize {
    let g = global();
    g.audio.clear();
    if let Some(m) = g.machine.as_mut() {
        g.audio = m.take_audio();
    }
    g.audio.len()
}

#[no_mangle]
pub extern "C" fn n64_audio_ptr() -> *const i16 {
    global().audio.as_ptr()
}

/// AI output sample rate in Hz (0 if not configured).
#[no_mangle]
pub extern "C" fn n64_audio_rate() -> u32 {
    machine().map_or(0, |m| m.audio_sample_rate())
}

// ----------------------------------------------------------------- debug ---

/// Drain ISViewer debug text into the internal buffer. Returns its byte length.
#[no_mangle]
pub extern "C" fn n64_debug_fetch() -> usize {
    let g = global();
    g.debug.clear();
    if let Some(m) = g.machine.as_mut() {
        g.debug = m.take_debug_output();
    }
    g.debug.len()
}

#[no_mangle]
pub extern "C" fn n64_debug_ptr() -> *const u8 {
    global().debug.as_ptr()
}

/// Total CPU PClock cycles since reset (0 without a ROM).
#[no_mangle]
pub extern "C" fn n64_cycles() -> f64 {
    machine().map_or(0.0, |m| m.cpu().cycles() as f64)
}
