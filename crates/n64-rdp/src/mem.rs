//! RDRAM shared between the emulated machine (main thread) and the RDP
//! renderer threads, and the hazard tracking that keeps the threaded
//! renderer exact.
//!
//! # Model
//!
//! The RDP is specified to execute each command *at submission* (when the
//! main thread fetches it in [`crate::Rdp::run`]). With worker threads the
//! commands are only queued then and rendered later. To make that
//! unobservable, every RDRAM access of the main thread goes through
//! [`Rdram`], which knows (at page granularity) which bytes queued commands
//! will still read (texture / TLUT loads, Z compare) or write (colour and Z
//! images). An access that conflicts with queued work (a read of a page with
//! pending writes, a write to a page with pending reads or writes) first
//! waits until the workers have executed everything queued so far
//! ("join"). With no work pending the check is a single flag test.
//!
//! # Unsafe core
//!
//! The memory lives in one heap allocation ([`RamBuf`]) referenced by raw
//! pointer, never by a long-lived `&mut [u8]`. Two kinds of code touch it:
//!
//! * the main thread, only through the methods of [`Rdram`]: each one first
//!   performs the hazard check for exactly the bytes it accesses and then
//!   creates a reference to those bytes only (or reads/writes them through
//!   the raw pointer);
//! * renderers, only through [`Mem`], while executing a queued command. The
//!   queue protocol in `pool.rs` guarantees that a renderer only touches
//!   bytes that (a) the main thread was told about when the command was
//!   queued (so main-thread accesses to them join first) and (b) no other
//!   renderer accesses concurrently, unless both only read (barriers).
//!
//! So no byte is ever accessed by two threads concurrently with one of them
//! writing, and no reference covers bytes another thread may write while
//! the reference lives. The hidden (9th) bits are only accessed by
//! renderers (and by the main thread after a full join).

#![cfg_attr(not(mt), allow(dead_code))]

use std::sync::Arc;

/// Hazard tracking granularity (bytes).
pub(crate) const PAGE_SHIFT: u32 = 12;

/// Owner of the RDRAM bytes and the RDP's hidden bits.
pub(crate) struct RamBuf {
    ram: *mut u8,
    len: usize,
    hid: *mut u8,
    hid_len: usize,
}

// SAFETY: the buffer is plain bytes; concurrent access is governed by the
// protocol described in the module documentation.
unsafe impl Send for RamBuf {}
unsafe impl Sync for RamBuf {}

impl RamBuf {
    fn new(len: usize) -> Self {
        let ram = Box::into_raw(vec![0u8; len].into_boxed_slice()) as *mut u8;
        let hid_len = len / 2;
        let hid = Box::into_raw(vec![0u8; hid_len].into_boxed_slice()) as *mut u8;
        Self { ram, len, hid, hid_len }
    }
}

impl Drop for RamBuf {
    fn drop(&mut self) {
        // SAFETY: both pointers came from `Box::into_raw` of boxed slices of
        // exactly these lengths; the last owner (Arc) is being dropped, so no
        // worker can still use them (workers hold an Arc while alive).
        unsafe {
            drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(self.ram, self.len)));
            drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(self.hid, self.hid_len)));
        }
    }
}

/// A renderer's view of RDRAM and the hidden bits. All accesses are bounds
/// checked; addresses are masked to 24 bits as on the RDP's memory port
/// (out-of-range reads give 0, out-of-range writes are dropped).
#[derive(Clone, Copy)]
pub(crate) struct Mem {
    ram: *mut u8,
    len: usize,
    hid: *mut u8,
    hid_len: usize,
    /// `audit` feature: allowed (lo, hi, write) ranges of the command
    /// being executed (null: no checks).
    #[cfg(feature = "audit")]
    aud: *const [(u64, u64, bool); 3],
}

// SAFETY: see the module documentation; a `Mem` is handed to a worker
// together with the queue protocol that makes its accesses race free.
unsafe impl Send for Mem {}
unsafe impl Sync for Mem {}

impl Mem {
    /// # Safety
    /// The caller must only use the view under the access protocol described
    /// in the module documentation, and keep the buffer alive meanwhile.
    pub(crate) unsafe fn new(b: &RamBuf) -> Self {
        Self {
            ram: b.ram,
            len: b.len,
            hid: b.hid,
            hid_len: b.hid_len,
            #[cfg(feature = "audit")]
            aud: std::ptr::null(),
        }
    }

    /// Copy that checks accesses against `*aud` (which must outlive it).
    #[cfg(feature = "audit")]
    pub(crate) fn with_audit(&self, aud: *const [(u64, u64, bool); 3]) -> Self {
        Self { aud, ..*self }
    }

    /// `audit` feature: panic if `n` bytes at index `i` are outside the
    /// ranges reported for the current command.
    #[cfg(feature = "audit")]
    pub(crate) fn audit(&self, i: u32, n: u32, write: bool) {
        if self.aud.is_null() || i as usize >= self.len {
            return;
        }
        // SAFETY: see `with_audit`.
        let allowed = unsafe { &*self.aud };
        let (a, b) = (i as u64, i as u64 + n as u64);
        let ok = allowed.iter().any(|&(lo, hi, w)| a >= lo && b <= hi && (w || !write));
        assert!(ok, "RDP audit: {} of {n} bytes at {a:#x} outside {allowed:x?}", if write { "write" } else { "read" });
    }

    #[inline(always)]
    fn chk(&self, _i: usize, _n: u32, _write: bool) {
        #[cfg(feature = "audit")]
        self.audit(_i as u32, _n, _write);
    }

    #[inline(always)]
    pub(crate) fn rd8(&self, a: u32) -> u8 {
        let i = (a & 0x00FF_FFFF) as usize;
        self.chk(i, 1, false);
        if i < self.len {
            // SAFETY: in bounds; access protocol (module docs).
            unsafe { *self.ram.add(i) }
        } else {
            0
        }
    }

    #[inline(always)]
    pub(crate) fn rd16(&self, a: u32) -> u16 {
        let i = (a & 0x00FF_FFFE) as usize;
        self.chk(i, 2, false);
        if i + 2 <= self.len {
            // SAFETY: in bounds; access protocol (module docs).
            unsafe { u16::from_be_bytes(std::ptr::read_unaligned(self.ram.add(i) as *const [u8; 2])) }
        } else {
            0
        }
    }

    #[inline(always)]
    pub(crate) fn rd32(&self, a: u32) -> u32 {
        let i = (a & 0x00FF_FFFC) as usize;
        self.chk(i, 4, false);
        if i + 4 <= self.len {
            // SAFETY: in bounds; access protocol (module docs).
            unsafe { u32::from_be_bytes(std::ptr::read_unaligned(self.ram.add(i) as *const [u8; 4])) }
        } else {
            0
        }
    }

    #[inline(always)]
    pub(crate) fn wr8(&self, a: u32, v: u8) {
        let i = (a & 0x00FF_FFFF) as usize;
        self.chk(i, 1, true);
        if i < self.len {
            // SAFETY: in bounds; access protocol (module docs).
            unsafe { *self.ram.add(i) = v }
        }
    }

    #[inline(always)]
    pub(crate) fn wr32(&self, a: u32, v: u32) {
        let i = (a & 0x00FF_FFFC) as usize;
        self.chk(i, 4, true);
        if i + 4 <= self.len {
            // SAFETY: in bounds; access protocol (module docs).
            unsafe { std::ptr::write_unaligned(self.ram.add(i) as *mut [u8; 4], v.to_be_bytes()) }
        }
    }

    /// 16-bit read at byte index `i` (already masked) if in range.
    #[inline(always)]
    pub(crate) fn get16(&self, i: usize) -> Option<u16> {
        self.chk(i, 2, false);
        if i + 2 <= self.len {
            // SAFETY: in bounds; access protocol (module docs).
            Some(unsafe { u16::from_be_bytes(std::ptr::read_unaligned(self.ram.add(i) as *const [u8; 2])) })
        } else {
            None
        }
    }

    /// 16-bit write at byte index `i` (already masked) plus its hidden bits
    /// `h`, if in range (the hidden bits only if the RDRAM write happened).
    #[inline(always)]
    pub(crate) fn put16h(&self, i: usize, v: u16, h: u8) {
        self.chk(i, 2, true);
        if i + 2 <= self.len {
            // SAFETY: in bounds; access protocol (module docs).
            unsafe { std::ptr::write_unaligned(self.ram.add(i) as *mut [u8; 2], v.to_be_bytes()) }
            self.hid_set(i >> 1, h);
        }
    }

    #[inline(always)]
    pub(crate) fn hid_get(&self, i: usize) -> u8 {
        self.chk(i * 2, 2, false);
        if i < self.hid_len {
            // SAFETY: in bounds; access protocol (module docs).
            unsafe { *self.hid.add(i) }
        } else {
            0
        }
    }

    #[inline(always)]
    pub(crate) fn hid_set(&self, i: usize, v: u8) {
        if i < self.hid_len {
            // SAFETY: in bounds; access protocol (module docs).
            unsafe { *self.hid.add(i) = v }
        }
    }

    /// `n` RDRAM bytes at `start` and their `n / 2` hidden-bit entries as
    /// slices, if both are fully in range. The references must not outlive
    /// the command being executed (access protocol, module docs).
    #[inline(always)]
    #[allow(clippy::mut_from_ref)]
    pub(crate) fn span16(&self, start: usize, n: usize) -> Option<(&mut [u8], &mut [u8])> {
        if start + n * 2 <= self.len && (start >> 1) + n <= self.hid_len {
            // SAFETY: in bounds; the bytes belong to the current command of
            // this renderer exclusively (access protocol, module docs).
            unsafe {
                Some((
                    std::slice::from_raw_parts_mut(self.ram.add(start), n * 2),
                    std::slice::from_raw_parts_mut(self.hid.add(start >> 1), n),
                ))
            }
        } else {
            None
        }
    }
}

/// Lets [`Rdram`] wait for queued RDP work (implemented by the worker pool).
pub(crate) trait Joiner: Send + Sync {
    /// Publish everything queued and return once all of it has executed.
    fn join(&self);
    /// True if everything queued so far has executed (no waiting).
    fn idle(&self) -> bool;
}

/// RDRAM (and the RDP hidden bits) as seen by the main thread.
pub struct Rdram {
    buf: Arc<RamBuf>,
    ram: *mut u8,
    len: usize,
    /// Pages with pending RDP reads / writes (bit per page).
    pend_r: Box<[u64]>,
    pend_w: Box<[u64]>,
    /// Some bit in `pend_r` / `pend_w` is set.
    active: bool,
    joiner: Option<Arc<dyn Joiner>>,
}

// SAFETY: `Rdram` is owned and used by one thread at a time (the machine's
// thread); the raw pointer refers to `buf`, which is Send + Sync.
unsafe impl Send for Rdram {}

impl Rdram {
    pub fn new(len: usize) -> Self {
        let buf = Arc::new(RamBuf::new(len));
        let pages = (len + (1 << PAGE_SHIFT) - 1) >> PAGE_SHIFT;
        let words = pages.div_ceil(64).max(1);
        Self {
            ram: buf.ram,
            len,
            buf,
            pend_r: vec![0; words].into_boxed_slice(),
            pend_w: vec![0; words].into_boxed_slice(),
            active: false,
            joiner: None,
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub(crate) fn buf(&self) -> &Arc<RamBuf> {
        &self.buf
    }

    pub(crate) fn set_joiner(&mut self, j: Option<Arc<dyn Joiner>>) {
        if j.is_none() {
            self.join();
        }
        self.joiner = j;
    }

    /// Wait until all queued RDP work has executed.
    pub fn join(&mut self) {
        if let Some(j) = &self.joiner {
            j.join();
        }
        self.clear();
    }

    fn clear(&mut self) {
        if self.active {
            self.pend_r.fill(0);
            self.pend_w.fill(0);
            self.active = false;
        }
    }

    /// Page bit range test.
    #[inline]
    fn any(bits: &[u64], a: usize, n: usize) -> bool {
        let p0 = a >> PAGE_SHIFT;
        let p1 = (a + n.max(1) - 1) >> PAGE_SHIFT;
        (p0..=p1).any(|p| bits.get(p >> 6).is_some_and(|w| w >> (p & 63) & 1 != 0))
    }

    fn set(bits: &mut [u64], a: u64, b: u64) {
        // [a, b) in bytes, already clipped to the buffer.
        let p0 = (a >> PAGE_SHIFT) as usize;
        let p1 = ((b - 1) >> PAGE_SHIFT) as usize;
        for p in p0..=p1 {
            if let Some(w) = bits.get_mut(p >> 6) {
                *w |= 1 << (p & 63);
            }
        }
    }

    /// Mark bytes [a, b) as read (`write` false) or written by queued work.
    pub(crate) fn mark(&mut self, a: u64, b: u64, write: bool) {
        let b = b.min(self.len as u64);
        if a >= b {
            return;
        }
        Self::set(if write { &mut self.pend_w } else { &mut self.pend_r }, a, b);
        self.active = true;
    }

    #[cold]
    #[inline(never)]
    fn check_slow(&mut self, a: usize, n: usize, write: bool) {
        let hit = Self::any(&self.pend_w, a, n) || (write && Self::any(&self.pend_r, a, n));
        if hit {
            // Nothing to wait for if the workers already caught up.
            if !self.joiner.as_ref().is_some_and(|j| j.idle()) {
                if let Some(j) = &self.joiner {
                    j.join();
                }
            }
            self.clear();
        }
    }

    /// Hazard check before the main thread reads (`write` false) or writes
    /// bytes [a, a + n).
    #[inline(always)]
    fn check(&mut self, a: usize, n: usize, write: bool) {
        if self.active {
            self.check_slow(a, n, write);
        }
    }

    /// Read `N` bytes at `a` (panics if out of range).
    #[inline(always)]
    pub fn read<const N: usize>(&mut self, a: usize) -> [u8; N] {
        assert!(a <= self.len && N <= self.len - a, "RDRAM read out of range");
        self.check(a, N, false);
        // SAFETY: in bounds; no queued work writes these bytes (check).
        unsafe { std::ptr::read_unaligned(self.ram.add(a) as *const [u8; N]) }
    }

    /// Write `N` bytes at `a` (panics if out of range).
    #[inline(always)]
    pub fn write<const N: usize>(&mut self, a: usize, v: [u8; N]) {
        assert!(a <= self.len && N <= self.len - a, "RDRAM write out of range");
        self.check(a, N, true);
        // SAFETY: in bounds; no queued work accesses these bytes (check).
        unsafe { std::ptr::write_unaligned(self.ram.add(a) as *mut [u8; N], v) }
    }

    /// Bytes [a, a + n) for reading (panics if out of range).
    pub fn slice(&mut self, a: usize, n: usize) -> &[u8] {
        assert!(a <= self.len && n <= self.len - a, "RDRAM range out of bounds");
        self.check(a, n, false);
        // SAFETY: in bounds; no queued work writes these bytes while the
        // borrow of `self` lives (queuing work needs `&mut Rdram`).
        unsafe { std::slice::from_raw_parts(self.ram.add(a), n) }
    }

    /// Bytes [a, a + n) for writing (panics if out of range).
    pub fn slice_mut(&mut self, a: usize, n: usize) -> &mut [u8] {
        assert!(a <= self.len && n <= self.len - a, "RDRAM range out of bounds");
        self.check(a, n, true);
        // SAFETY: in bounds; no queued work accesses these bytes while the
        // borrow of `self` lives (queuing work needs `&mut Rdram`).
        unsafe { std::slice::from_raw_parts_mut(self.ram.add(a), n) }
    }

    /// All of RDRAM (waits for all queued RDP work).
    pub fn bytes(&mut self) -> &[u8] {
        let n = self.len;
        self.join();
        self.slice(0, n)
    }

    /// All of RDRAM, writable (waits for all queued RDP work).
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        let n = self.len;
        self.join();
        self.slice_mut(0, n)
    }

    /// The two hidden bits of every 16-bit RDRAM word (one byte per 16-bit
    /// word, values 0..=3), indexed by `byte_address >> 1` (waits for all
    /// queued RDP work).
    pub fn hidden_bits(&mut self) -> &[u8] {
        self.join();
        // SAFETY: after a join no worker accesses the buffer until more work
        // is queued, which needs `&mut self`.
        unsafe { std::slice::from_raw_parts(self.buf.hid, self.buf.hid_len) }
    }
}
