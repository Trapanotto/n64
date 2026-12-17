//! Renderer worker threads.
//!
//! The main thread (the emulated machine) keeps fetching and accounting RDP
//! commands exactly as before; instead of rendering them it appends a copy
//! to a ring buffer. `K` workers each keep a full copy of the renderer state
//! and execute *every* command (state changes, TMEM loads), but draw only
//! their own scanlines (`y % K == i`, angrylion-plus style). Each worker
//! publishes its ring position after every entry.
//!
//! # Why this is exact and race free
//!
//! * **Main thread vs. workers**: the front end reports the RDRAM bytes every
//!   queued command reads or writes; [`Rdram`] makes conflicting main-thread
//!   accesses wait until the workers caught up (see `mem.rs`).
//! * **Worker vs. worker**: a run of entries between two barriers is a
//!   *segment*. Within a split segment all primitives use the same colour
//!   image (address, width, size) and Z address, no pixel lies beyond the
//!   image width, and the colour and Z pages touched in the segment are
//!   disjoint. Then the bytes of scanline `y` are touched only by the owner
//!   of `y`, in command order. TMEM loads are executed by every worker, so a
//!   load must not read pages written earlier in the segment and a primitive
//!   must not write pages read by a load earlier in the segment. Primitives
//!   that cannot be split (pixels beyond the image width, wrapped addresses,
//!   colour/Z overlap, COMBINED carried from the previous pixel) are drawn
//!   by worker 0 alone ("solo"), and a segment is either all solo or all
//!   split. Whenever a command would break these rules the main thread
//!   inserts a barrier first.
//! * **State carried from pixel to pixel**: noise is a hash of the pixel
//!   position and primitive counter (`Renderer::pixel_seed`). The COMBINED
//!   slot (the last drawn pixel's combiner output) is only read by "carry"
//!   primitives, which are solo: worker 0 then adopts the most recent value
//!   among its own and those the other workers published at the last
//!   barrier (stamped with primitive counter and scanline). Other workers
//!   never draw in a solo segment, so the value published at the barrier is
//!   still their latest.
//! * Workers never allocate, lock or format; they only use atomics and the
//!   wait/wake primitive of `sync.rs` (needed for threaded WebAssembly,
//!   whose standard library is not thread safe).

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU32, Ordering::*};
use std::sync::Arc;

use crate::front::{Access, Range};
use crate::mem::{Joiner, Mem, Rdram};
use crate::render::{CombPub, Renderer};
use crate::sync::Signal;

/// Ring size in 64-bit words (power of two).
const RING: u32 = 1 << 16;
/// Publish to the workers early once this many words are staged.
const PUBLISH_CHUNK: u32 = 2048;

// Entry header: payload length (bits 0..8), kind (bits 8..16), flags.
const K_CMD: u64 = 0;
const K_BARRIER: u64 = 1;
const K_QUIT: u64 = 2;
const F_SOLO: u64 = 1 << 16;
const F_ADOPT: u64 = 1 << 17;

/// Page bitmaps over the 24-bit RDP address space.
const SEG_SHIFT: u32 = 12;
const SEG_WORDS: usize = (1 << (24 - SEG_SHIFT)) / 64;

#[repr(align(64))]
struct Padded(AtomicU32);

pub(crate) struct Shared {
    k: u32,
    ring: Box<[UnsafeCell<u64>]>,
    mem: Mem,
    /// Keeps RDRAM alive while workers may use `mem`.
    _buf: Arc<crate::mem::RamBuf>,
    /// Entries written by the main thread (main thread only).
    staged: AtomicU32,
    /// Entries visible to the workers.
    write_pos: AtomicU32,
    /// Per worker: entries completed.
    pos: Box<[Padded]>,
    barrier: AtomicU32,
    main_waiting: AtomicU32,
    progress: AtomicU32,
    exited: AtomicU32,
    sig_cmd: Signal,
    sig_main: Signal,
    sig_bar: Signal,
    rends: Box<[UnsafeCell<Renderer>]>,
    /// Per worker: COMBINED slot published at even / odd barriers.
    pubs: Box<[UnsafeCell<[CombPub; 2]>]>,
}

// SAFETY: the UnsafeCells are partitioned between threads by the protocol
// documented above: ring words are written by the main thread before being
// published (release) and read by workers after observing the publication
// (acquire), and only overwritten after every worker has passed them;
// renderer `i` and `pubs[i]` are written only by worker `i` (renderers are
// read by the main thread only while all workers are idle or gone, and
// `pubs` by worker 0 under the barrier rule in the module docs).
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

impl Shared {
    fn publish(&self) {
        let s = self.staged.load(Relaxed);
        if self.write_pos.load(Relaxed) != s {
            self.write_pos.store(s, SeqCst);
            self.sig_cmd.wake(&self.write_pos);
        }
    }

    fn min_pos(&self, staged: u32) -> u32 {
        // Oldest position (positions are at most RING behind `staged`).
        let mut lag = 0;
        for p in self.pos.iter() {
            lag = lag.max(staged.wrapping_sub(p.0.load(SeqCst)));
        }
        staged.wrapping_sub(lag)
    }

    /// Wait (as the main thread) until `done()` holds; workers wake us
    /// after every entry while `main_waiting` is set.
    fn main_wait(&self, mut done: impl FnMut() -> bool) {
        if done() {
            return;
        }
        self.publish();
        self.main_waiting.store(1, SeqCst);
        self.sig_main.wait_until(&self.progress, |_| done());
        self.main_waiting.store(0, SeqCst);
    }
}

impl Joiner for Shared {
    fn join(&self) {
        let s = self.staged.load(Relaxed);
        self.main_wait(|| self.pos.iter().all(|p| p.0.load(SeqCst) == s));
    }

    fn idle(&self) -> bool {
        let s = self.staged.load(Relaxed);
        self.pos.iter().all(|p| p.0.load(SeqCst) == s)
    }
}

/// Worker `i`: execute entries until a quit entry.
fn worker_run(sh: &Shared, i: usize) {
    // SAFETY: renderer `i` belongs to this worker while it runs.
    let r = unsafe { &mut *sh.rends[i].get() };
    let mask = RING - 1;
    let mut pos = 0u32;
    let mut bar_base = 0u32;
    let mut nbar = 0u32;
    let mut cmd = [0u64; 32];
    loop {
        sh.sig_cmd.wait_until(&sh.write_pos, |v| v != pos);
        let wp = sh.write_pos.load(Acquire);
        while pos != wp {
            // SAFETY: published entries are not modified until every worker
            // has moved past them.
            let h = unsafe { *sh.ring[(pos & mask) as usize].get() };
            let len = (h & 0xFF) as usize;
            match (h >> 8) & 0xFF {
                K_CMD => {
                    for (j, c) in cmd.iter_mut().enumerate().take(len) {
                        // SAFETY: as above.
                        *c = unsafe { *sh.ring[(pos.wrapping_add(1 + j as u32) & mask) as usize].get() };
                    }
                    if h & F_ADOPT != 0 && i == 0 {
                        adopt(sh, r, nbar);
                    }
                    r.execute(&sh.mem, &cmd[..len], h & F_SOLO != 0);
                }
                K_BARRIER => {
                    // SAFETY: pubs[i] slot `nbar & 1` is only read by worker 0
                    // after this barrier and before the next one (see docs).
                    unsafe { (*sh.pubs[i].get())[(nbar & 1) as usize] = r.comb_pub() };
                    let k = sh.k;
                    let n = sh.barrier.fetch_add(1, SeqCst).wrapping_add(1);
                    if n.wrapping_sub(bar_base) >= k {
                        sh.sig_bar.wake(&sh.barrier);
                    } else {
                        sh.sig_bar.wait_until(&sh.barrier, |v| v.wrapping_sub(bar_base) >= k);
                    }
                    bar_base = bar_base.wrapping_add(k);
                    nbar = nbar.wrapping_add(1);
                }
                _ => {
                    // Quit.
                    sh.pos[i].0.store(pos.wrapping_add(1), SeqCst);
                    return;
                }
            }
            pos = pos.wrapping_add(1 + len as u32);
            sh.pos[i].0.store(pos, SeqCst);
            if sh.main_waiting.load(SeqCst) != 0 {
                sh.progress.fetch_add(1, SeqCst);
                sh.sig_main.wake(&sh.progress);
            }
        }
    }
}

/// Worker 0, before a carry primitive: take over the COMBINED slot of the
/// most recently drawn pixel.
fn adopt(sh: &Shared, r: &mut Renderer, nbar: u32) {
    let slot = (nbar.wrapping_sub(1) & 1) as usize;
    let mut best = r.comb_pub();
    for j in 1..sh.k as usize {
        // SAFETY: published at the last barrier, not rewritten before the
        // next one (which worker 0 has not reached).
        let p = unsafe { (*sh.pubs[j].get())[slot] };
        if p.stamp > best.stamp {
            best = p;
        }
    }
    r.adopt_comb(&best);
}

#[derive(PartialEq, Eq, Clone, Copy)]
enum SegMode {
    Empty,
    Split((u32, u32, u8, u32)),
    Solo,
}

/// Main-thread bookkeeping of the current segment (see module docs).
struct Seg {
    mode: SegMode,
    /// Pages read by loads, written, colour pages, Z pages.
    r: Box<[u64]>,
    w: Box<[u64]>,
    c: Box<[u64]>,
    z: Box<[u64]>,
}

fn pages(r: Range) -> (usize, usize) {
    ((r.0 >> SEG_SHIFT) as usize, ((r.1 - 1) >> SEG_SHIFT) as usize)
}

fn hits(bits: &[u64], r: Option<Range>) -> bool {
    match r {
        Some(r) if r.1 > r.0 => {
            let (p0, p1) = pages(r);
            (p0..=p1).any(|p| bits[p >> 6] >> (p & 63) & 1 != 0)
        }
        _ => false,
    }
}

fn set(bits: &mut [u64], r: Option<Range>) {
    if let Some(r) = r {
        if r.1 > r.0 {
            let (p0, p1) = pages(r);
            for p in p0..=p1 {
                bits[p >> 6] |= 1 << (p & 63);
            }
        }
    }
}

fn overlap(a: Option<Range>, b: Option<Range>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) if a.1 > a.0 && b.1 > b.0 => {
            let (a0, a1) = pages(a);
            let (b0, b1) = pages(b);
            a0 <= b1 && b0 <= a1
        }
        _ => false,
    }
}

pub(crate) struct Pool {
    sh: Arc<Shared>,
    k: u32,
    /// Cached lower bound of the slowest worker's position.
    min_pos: u32,
    seg: Seg,
    #[cfg(not(target_arch = "wasm32"))]
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl Pool {
    /// Start `k` workers whose renderers continue from `rend`.
    pub(crate) fn new(ram: &mut Rdram, rend: &Renderer, k: u32) -> Self {
        let mut rends = Vec::with_capacity(k as usize);
        for i in 0..k {
            let mut r = rend.clone();
            r.band_k = k;
            r.band_i = i;
            rends.push(UnsafeCell::new(r));
        }
        let p0 = rend.comb_pub();
        let buf = ram.buf().clone();
        // SAFETY: workers use the view under the protocol of this module;
        // `_buf` keeps the memory alive.
        let mem = unsafe { Mem::new(&buf) };
        let sh = Arc::new(Shared {
            k,
            ring: (0..RING).map(|_| UnsafeCell::new(0)).collect(),
            mem,
            _buf: buf,
            staged: AtomicU32::new(0),
            write_pos: AtomicU32::new(0),
            pos: (0..k).map(|_| Padded(AtomicU32::new(0))).collect(),
            barrier: AtomicU32::new(0),
            main_waiting: AtomicU32::new(0),
            progress: AtomicU32::new(0),
            exited: AtomicU32::new(0),
            sig_cmd: Signal::new(),
            sig_main: Signal::new(),
            sig_bar: Signal::new(),
            rends: rends.into_boxed_slice(),
            pubs: (0..k).map(|_| UnsafeCell::new([p0; 2])).collect(),
        });
        let seg = Seg {
            mode: SegMode::Empty,
            r: vec![0; SEG_WORDS].into_boxed_slice(),
            w: vec![0; SEG_WORDS].into_boxed_slice(),
            c: vec![0; SEG_WORDS].into_boxed_slice(),
            z: vec![0; SEG_WORDS].into_boxed_slice(),
        };
        #[cfg(not(target_arch = "wasm32"))]
        let threads = (0..k as usize)
            .map(|i| {
                let s = sh.clone();
                std::thread::Builder::new()
                    .name(format!("rdp-{i}"))
                    .spawn(move || worker_run(&s, i))
                    .expect("cannot spawn RDP worker thread")
            })
            .collect();
        #[cfg(target_arch = "wasm32")]
        wasm::attach(&sh);
        ram.set_joiner(Some(sh.clone() as Arc<dyn Joiner>));
        Self {
            sh,
            k,
            min_pos: 0,
            seg,
            #[cfg(not(target_arch = "wasm32"))]
            threads,
        }
    }

    /// Worker 0's TMEM (the caller has joined).
    pub(crate) fn tmem(&self) -> Vec<u8> {
        // SAFETY: all workers are idle after a join, and stay idle while the
        // caller holds the RDP.
        unsafe { (*self.sh.rends[0].get()).tmem.clone() }
    }

    pub(crate) fn threads(&self) -> u32 {
        self.k
    }

    /// Make staged entries visible to the workers.
    pub(crate) fn publish(&self) {
        self.sh.publish();
    }

    fn push(&mut self, hdr: u64, payload: &[u64]) {
        let sh = &*self.sh;
        let need = 1 + payload.len() as u32;
        let s = sh.staged.load(Relaxed);
        if s.wrapping_add(need).wrapping_sub(self.min_pos) > RING {
            self.min_pos = sh.min_pos(s);
            if s.wrapping_add(need).wrapping_sub(self.min_pos) > RING {
                sh.main_wait(|| s.wrapping_add(need).wrapping_sub(sh.min_pos(s)) <= RING);
                self.min_pos = sh.min_pos(s);
            }
        }
        let mask = RING - 1;
        // SAFETY: these words are past every worker's position (checked
        // above) and not yet published, so no worker reads them.
        unsafe {
            *sh.ring[(s & mask) as usize].get() = hdr | payload.len() as u64;
            for (j, &w) in payload.iter().enumerate() {
                *sh.ring[(s.wrapping_add(1 + j as u32) & mask) as usize].get() = w;
            }
        }
        let s = s.wrapping_add(need);
        sh.staged.store(s, Relaxed);
        if s.wrapping_sub(sh.write_pos.load(Relaxed)) >= PUBLISH_CHUNK {
            sh.publish();
        }
    }

    fn barrier(&mut self) {
        self.push(K_BARRIER << 8, &[]);
        let s = &mut self.seg;
        s.mode = SegMode::Empty;
        s.r.fill(0);
        s.w.fill(0);
        s.c.fill(0);
        s.z.fill(0);
    }

    /// Queue command `c` whose memory accesses are `acc`.
    pub(crate) fn submit(&mut self, ram: &mut Rdram, c: &[u64], acc: &Access) {
        let mut hdr = K_CMD << 8;
        match *acc {
            Access::None => {}
            Access::Load(r) => {
                ram.mark(r.0, r.1, false);
                if self.k > 1 {
                    if hits(&self.seg.w, Some(r)) {
                        self.barrier();
                    }
                    set(&mut self.seg.r, Some(r));
                }
            }
            Access::Prim(p) => {
                if let Some(r) = p.color {
                    ram.mark(r.0, r.1, true);
                }
                if let Some(r) = p.z {
                    ram.mark(r.0, r.1, p.z_write);
                }
                if self.k > 1 {
                    let zw = if p.z_write { p.z } else { None };
                    let writes_loaded = |s: &Seg| hits(&s.r, p.color) || hits(&s.r, zw);
                    let solo = p.spill || p.carry || overlap(p.color, p.z);
                    if solo {
                        if matches!(self.seg.mode, SegMode::Split(_)) || writes_loaded(&self.seg) {
                            self.barrier();
                        }
                        self.seg.mode = SegMode::Solo;
                        hdr |= F_SOLO;
                        if p.carry {
                            hdr |= F_ADOPT;
                        }
                    } else {
                        let s = &self.seg;
                        let need = match s.mode {
                            SegMode::Empty => false,
                            SegMode::Solo => true,
                            SegMode::Split(k) => k != p.key,
                        } || writes_loaded(s)
                            || hits(&s.z, p.color)
                            || hits(&s.c, p.z);
                        if need {
                            self.barrier();
                        }
                        self.seg.mode = SegMode::Split(p.key);
                        set(&mut self.seg.c, p.color);
                        set(&mut self.seg.z, p.z);
                    }
                    set(&mut self.seg.w, p.color);
                    set(&mut self.seg.w, zw);
                }
            }
        }
        self.push(hdr, c);
    }

    /// Stop the workers (after they executed everything queued) and return
    /// the renderer state to continue inline.
    pub(crate) fn shutdown(mut self, ram: &mut Rdram) -> Renderer {
        ram.set_joiner(None);
        self.stop();
        let sh = &*self.sh;
        // SAFETY: all workers have exited.
        let rends: Vec<&Renderer> = sh.rends.iter().map(|r| unsafe { &*r.get() }).collect();
        let mut out = rends[0].clone();
        let best = rends.iter().map(|r| r.comb_pub()).max_by_key(|p| p.stamp).unwrap_or_default();
        out.adopt_comb(&best);
        out.band_k = 1;
        out.band_i = 0;
        out
    }

    fn stop(&mut self) {
        if self.sh.exited.load(SeqCst) == self.k {
            return;
        }
        self.push(K_QUIT << 8, &[]);
        let sh = &*self.sh;
        sh.publish();
        #[cfg(not(target_arch = "wasm32"))]
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
        #[cfg(target_arch = "wasm32")]
        {
            wasm::detach(self.k);
        }
        sh.exited.store(self.k, SeqCst);
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(target_arch = "wasm32")]
mod wasm {
    //! Threaded WebAssembly: the JavaScript side starts worker instances
    //! sharing this module's memory, each of which calls [`worker_main`]
    //! (never returns). A pool attaches to them through `JOB`.
    use super::*;
    use std::sync::atomic::AtomicPtr;

    static JOB: AtomicPtr<Shared> = AtomicPtr::new(std::ptr::null_mut());
    static JOB_GEN: AtomicU32 = AtomicU32::new(0);
    static JOB_SIG: Signal = Signal::new();
    /// Workers that left the current job. Static (not in `Shared`): a worker
    /// must not touch `Shared` after announcing its exit, because the main
    /// thread frees it as soon as the last one has.
    static EXITED: AtomicU32 = AtomicU32::new(0);
    static EXIT_SIG: Signal = Signal::new();

    fn sig() -> &'static Signal {
        &JOB_SIG
    }

    pub(super) fn attach(sh: &Arc<Shared>) {
        EXITED.store(0, SeqCst);
        JOB.store(Arc::as_ptr(sh) as *mut Shared, SeqCst);
        JOB_GEN.fetch_add(1, SeqCst);
        sig().wake(&JOB_GEN);
    }

    /// Wait until all `k` workers have left the job (a quit entry has been
    /// published); afterwards the job may be freed.
    pub(super) fn detach(k: u32) {
        EXIT_SIG.wait_until(&EXITED, |n| n == k);
        JOB.store(std::ptr::null_mut(), SeqCst);
    }

    /// Body of worker instance `i`.
    pub fn worker_main(i: u32) -> ! {
        let mut seen = 0;
        loop {
            sig().wait_until(&JOB_GEN, |g| g != seen);
            seen = JOB_GEN.load(SeqCst);
            let p = JOB.load(SeqCst);
            if p.is_null() {
                continue;
            }
            // SAFETY: the pool keeps the Shared alive until every one of its
            // workers has incremented `EXITED`, after which they do not touch
            // it again (JS starts exactly as many workers as the pool uses).
            let sh = unsafe { &*p };
            if i < sh.k {
                worker_run(sh, i as usize);
                EXITED.fetch_add(1, SeqCst);
                EXIT_SIG.wake(&EXITED);
            }
        }
    }
}

#[cfg(target_arch = "wasm32")]
pub use wasm::worker_main;
