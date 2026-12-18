//! Raw C-ABI WebAssembly exports for the N64 core (no wasm-bindgen).
//!
//! The browser side (`web/emu-worker.js`) owns one machine at a time. All
//! state lives in a single global `Global` value, only ever used from the
//! one JS thread that runs the machine.
//!
//! Threaded build (`n64_wasm_mt.wasm`, shared memory): RDP renderer worker
//! instances share this module's memory and only ever call
//! `n64_rdp_worker`, which never touches `GLOBAL` and never allocates.

use std::alloc::{alloc, dealloc, Layout};
use std::ptr::addr_of_mut;

use n64_core::{Accuracy, N64};

struct Global {
    machine: Option<N64>,
    error: Vec<u8>,
    audio: Vec<i16>,
    debug: Vec<u8>,
    save: Vec<u8>,
    /// Timing model, applied to every loaded machine.
    accuracy: Accuracy,
    /// RDP renderer threads, applied to every loaded machine.
    rdp_threads: usize,
}

static mut GLOBAL: Global = Global {
    machine: None,
    error: Vec::new(),
    audio: Vec::new(),
    debug: Vec::new(),
    save: Vec::new(),
    accuracy: Accuracy::Cycle,
    rdp_threads: 0,
};

#[allow(clippy::mut_from_ref)]
fn global() -> &'static mut Global {
    // SAFETY: only the thread running the machine calls the exports that
    // use GLOBAL (RDP workers only call `n64_rdp_worker`), and no export
    // holds a reference into GLOBAL across another export call.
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
    // Stop the old machine (and its renderer threads) first.
    g.machine = None;
    match N64::new(rom) {
        Ok(mut n64) => {
            n64.set_accuracy(g.accuracy);
            n64.set_rdp_threads(g.rdp_threads);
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

/// Select the timing model: 0 = cycle-accurate pipeline, 1 = fast
/// (instruction-stepped), 2 = performance (approximate timing). Applies to the current machine (at the
/// next instruction boundary) and to machines loaded later.
#[no_mangle]
pub extern "C" fn n64_set_accuracy(mode: i32) {
    let g = global();
    g.accuracy = match mode {
        0 => Accuracy::Cycle,
        1 => Accuracy::Fast,
        _ => Accuracy::Performance,
    };
    if let Some(m) = g.machine.as_mut() {
        m.set_accuracy(g.accuracy);
    }
}

/// Render the RDP on `n` worker threads (0 = inline). Only the threaded
/// build supports n > 0, and the JS side must have started `n` workers
/// calling `n64_rdp_worker`. Applies to the current machine and to machines
/// loaded later. Returns the number of threads now in use.
#[no_mangle]
pub extern "C" fn n64_set_rdp_threads(n: u32) -> u32 {
    let g = global();
    g.rdp_threads = n as usize;
    match g.machine.as_mut() {
        Some(m) => m.set_rdp_threads(n as usize) as u32,
        None => {
            if cfg!(feature = "threads") {
                n
            } else {
                0
            }
        }
    }
}

/// Body of RDP renderer worker `i` (threaded build only; never returns).
/// The calling instance must use its own stack (`__stack_pointer`).
#[cfg(all(feature = "threads", target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn n64_rdp_worker(i: u32) {
    n64_rdp::worker_main(i)
}

/// Changes whenever the game writes to its save memory.
#[no_mangle]
pub extern "C" fn n64_save_generation() -> u32 {
    global().machine.as_ref().map_or(0, |m| m.save_generation())
}

/// Copy the save memory (EEPROM + SRAM) into an internal buffer and return
/// its length; read it at `n64_save_ptr`.
#[no_mangle]
pub extern "C" fn n64_save_fetch() -> usize {
    let g = global();
    g.save = g.machine.as_ref().map_or(Vec::new(), |m| m.save_data());
    g.save.len()
}

#[no_mangle]
pub extern "C" fn n64_save_ptr() -> *const u8 {
    global().save.as_ptr()
}

/// Restore save memory fetched earlier with `n64_save_fetch`. Call right
/// after `n64_load_rom`. Returns 0 on success.
#[no_mangle]
pub extern "C" fn n64_save_load(ptr: *const u8, len: usize) -> i32 {
    if ptr.is_null() {
        return -1;
    }
    // SAFETY: caller passes a valid buffer of `len` bytes (from n64_alloc).
    let data = unsafe { std::slice::from_raw_parts(ptr, len) };
    match global().machine.as_mut() {
        Some(m) => {
            if m.load_save(data) {
                0
            } else {
                -1
            }
        }
        None => -1,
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
