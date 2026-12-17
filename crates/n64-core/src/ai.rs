//! Audio Interface: double-buffered DMA FIFO and sample capture.

use crate::sys::{System, EV_AI, NEVER};
use crate::vi::VI_HZ;
use n64_common::*;

const MAX_BUFFERED: usize = 1 << 21;

pub struct Ai {
    pub dram_addr: u32,
    pub len: u32,
    pub enabled: bool,
    pub dacrate: u32,
    pub bitrate: u32,
    fifo: [(u32, u32); 2],
    count: u8,
    playing: bool,
    cur_len: u32,
    cur_end: u64,
    cur_dur: u64,
    /// Interleaved stereo samples awaiting `take_audio`.
    pub out: Vec<i16>,
}

impl Ai {
    pub fn new() -> Self {
        Self {
            dram_addr: 0,
            len: 0,
            enabled: false,
            dacrate: 0,
            bitrate: 0,
            fifo: [(0, 0); 2],
            count: 0,
            playing: false,
            cur_len: 0,
            cur_end: 0,
            cur_dur: 1,
            out: Vec::new(),
        }
    }

    pub fn sample_rate(&self) -> u32 {
        if self.dacrate == 0 {
            0
        } else {
            (VI_HZ / (self.dacrate as u64 + 1)) as u32
        }
    }
}

impl Default for Ai {
    fn default() -> Self {
        Self::new()
    }
}

impl System {
    pub fn ai_read(&mut self, a: u32) -> u32 {
        let ai = &self.ai;
        match (a >> 2) & 7 {
            3 => {
                let mut s = 0x0110_0000;
                if ai.count > 0 {
                    s |= 1 << 30;
                }
                if ai.count == 2 {
                    s |= 1 << 31 | 1;
                }
                s
            }
            _ => {
                // Every register other than STATUS reads back the remaining length.
                if ai.playing {
                    let left = ai.cur_end.saturating_sub(self.now);
                    ((ai.cur_len as u64 * left / ai.cur_dur.max(1)) as u32) & !7
                } else {
                    0
                }
            }
        }
    }

    pub fn ai_write(&mut self, a: u32, v: u32) {
        self.mi.dirty = true;
        match (a >> 2) & 7 {
            0 => self.ai.dram_addr = v & 0xFF_FFF8,
            1 => {
                let len = v & 0x3_FFF8;
                self.ai.len = len;
                if len != 0 && self.ai.count < 2 {
                    let n = self.ai.count as usize;
                    self.ai.fifo[n] = (self.ai.dram_addr, len);
                    self.ai.count += 1;
                    self.ai_try_start();
                }
            }
            2 => {
                self.ai.enabled = v & 1 != 0;
                self.ai_try_start();
            }
            3 => self.mi.lower(MI_INTR_AI),
            4 => self.ai.dacrate = v & 0x3FFF,
            5 => self.ai.bitrate = v & 0xF,
            _ => {}
        }
    }

    /// Begin playing the head of the FIFO if idle and DMA is enabled.
    /// (Disabling DMA while a buffer plays does not pause it: TODO.)
    fn ai_try_start(&mut self) {
        let ai = &mut self.ai;
        if ai.playing || ai.count == 0 || !ai.enabled {
            return;
        }
        let (addr, len) = ai.fifo[0];
        // One stereo frame (4 bytes) every (DACRATE+1) VI clocks.
        let dur = (len as u64 / 4) * (ai.dacrate as u64 + 1) * CPU_HZ / VI_HZ;
        ai.cur_dur = dur.max(1);
        ai.cur_len = len;
        ai.cur_end = self.now + ai.cur_dur;
        ai.playing = true;
        self.ev[EV_AI] = ai.cur_end;
        // Capture samples (big-endian stereo i16) at buffer start.
        if ai.out.len() > MAX_BUFFERED {
            ai.out.clear();
        }
        let start = (addr as usize) & 0x7F_FFFF;
        let end = (start + len as usize).min(self.rdram.len());
        let s0 = start.min(end);
        for c in self.rdram.slice(s0, end - s0).chunks_exact(2) {
            ai.out.push(i16::from_be_bytes([c[0], c[1]]));
        }
    }

    pub fn ai_event(&mut self) {
        self.ev[EV_AI] = NEVER;
        let ai = &mut self.ai;
        if !ai.playing {
            return;
        }
        ai.playing = false;
        ai.fifo[0] = ai.fifo[1];
        ai.count -= 1;
        self.mi.raise(MI_INTR_AI);
        self.ai_try_start();
    }
}
