//! Blocking wait / wake on an atomic word ("futex"), used by the renderer
//! thread pool. Native: a mutex + condition variable per signal. Threaded
//! WebAssembly: JavaScript's `Atomics.wait` / `Atomics.notify`, imported as
//! `env.n64_atomic_wait` / `env.n64_atomic_notify` (the corresponding wasm
//! instructions are not available from stable Rust).
//!
//! A [`Signal`] is always used with the same atomic word. `wait(word, v)`
//! blocks while `word == v` (it may return spuriously); `wake(word)` must be
//! called after every change of `word` that a waiter could be waiting for.

use std::sync::atomic::{AtomicU32, Ordering::SeqCst};

/// Spin iterations before blocking.
const SPIN: u32 = 2000;

pub(crate) struct Signal {
    sleepers: AtomicU32,
    #[cfg(not(target_arch = "wasm32"))]
    m: std::sync::Mutex<()>,
    #[cfg(not(target_arch = "wasm32"))]
    cv: std::sync::Condvar,
}

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "env")]
extern "C" {
    /// `Atomics.wait(i32[ptr >> 2], expected)`.
    fn n64_atomic_wait(ptr: *const AtomicU32, expected: u32);
    /// `Atomics.notify(i32[ptr >> 2])` (all waiters).
    fn n64_atomic_notify(ptr: *const AtomicU32);
}

impl Signal {
    pub(crate) const fn new() -> Self {
        Self {
            sleepers: AtomicU32::new(0),
            #[cfg(not(target_arch = "wasm32"))]
            m: std::sync::Mutex::new(()),
            #[cfg(not(target_arch = "wasm32"))]
            cv: std::sync::Condvar::new(),
        }
    }

    /// Block while `word == v` (may return early).
    pub(crate) fn wait(&self, word: &AtomicU32, v: u32) {
        self.sleepers.fetch_add(1, SeqCst);
        #[cfg(not(target_arch = "wasm32"))]
        {
            // The waker changes `word` before it reads `sleepers` and takes
            // the mutex to notify, so either we see the new value here or
            // the notification reaches us inside `cv.wait`.
            let g = self.m.lock().unwrap_or_else(|e| e.into_inner());
            if word.load(SeqCst) == v {
                drop(self.cv.wait(g).unwrap_or_else(|e| e.into_inner()));
            }
        }
        #[cfg(target_arch = "wasm32")]
        if word.load(SeqCst) == v {
            // SAFETY: `word` is a live, aligned atomic in shared memory.
            unsafe { n64_atomic_wait(word, v) };
        }
        self.sleepers.fetch_sub(1, SeqCst);
    }

    /// Wake all waiters (call after changing `word`).
    #[inline]
    pub(crate) fn wake(&self, word: &AtomicU32) {
        if self.sleepers.load(SeqCst) != 0 {
            self.wake_slow(word);
        }
    }

    #[cold]
    fn wake_slow(&self, word: &AtomicU32) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = word;
            let _g = self.m.lock().unwrap_or_else(|e| e.into_inner());
            self.cv.notify_all();
        }
        // SAFETY: `word` is a live, aligned atomic in shared memory.
        #[cfg(target_arch = "wasm32")]
        unsafe {
            n64_atomic_notify(word)
        };
    }

    /// Return once `done(word)` holds: spin briefly, then block.
    #[inline]
    pub(crate) fn wait_until(&self, word: &AtomicU32, mut done: impl FnMut(u32) -> bool) {
        for _ in 0..SPIN {
            if done(word.load(SeqCst)) {
                return;
            }
            std::hint::spin_loop();
        }
        loop {
            let v = word.load(SeqCst);
            if done(v) {
                return;
            }
            self.wait(word, v);
        }
    }
}
