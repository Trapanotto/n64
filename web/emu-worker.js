// Emulation worker: owns the wasm instance and paces the frame loop to 60 Hz.
// Messages in:  load {rom}, reset, pause, resume, mode {mode}, input {port, buttons, stickX, stickY}
// Messages out: ready {threads}, fatal, error {message}, loaded, frame {width, height, buffer},
//               audio {rate, buffer}, debug {text}, stats {fps, speed, width, height}
//
// When the page is cross-origin isolated (SharedArrayBuffer available), the
// threaded build pkg/n64_wasm_mt.wasm runs with RDP renderer workers
// (rdp-worker.js) on shared memory; otherwise, or if anything about that
// fails, the single-threaded pkg/n64_wasm.wasm. Both give identical output.
// Views of shared memory cannot be decoded or transferred: copy them first.

import { threadedImports } from './wasm-env.js';

const FRAME_MS = 1000 / 60;
const CPU_HZ = 93.75e6;     // VR4300 PClock
const MAX_CATCHUP = 2;      // frames per tick; beyond this, drop backlog
const STATS_MS = 500;

/** @type {WebAssembly.Exports | null} */
let ex = null;
/** @type {WebAssembly.Memory | null} */
let memory = null;
let rdpThreads = 0;
let romCopy = null;          // Uint8Array, kept so reset can reload it
let loaded = false;
let paused = false;
let mode = 1;               // 0 cycle-accurate, 1 fast, 2 performance (set by the page)
let loopActive = false;
let timer = 0;
let acc = 0;
let lastTick = 0;
let frames = 0;
let statsT0 = 0;
let statsCycles0 = 0;
let width = 0;
let height = 0;

const inputs = [0, 1, 2, 3].map(() => ({ buttons: 0, sx: 0, sy: 0 }));
const debugDecoder = new TextDecoder('utf-8', { fatal: false });

const post = (msg, transfer) => self.postMessage(msg, transfer ?? []);

async function compileWasm(url) {
  if (WebAssembly.compileStreaming) {
    try {
      return await WebAssembly.compileStreaming(fetch(url));
    } catch (err) {
      // Typically a wrong Content-Type; fall back to the buffer path below.
      console.warn('compileStreaming failed, falling back:', err);
    }
  }
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status} für ${url}`);
  return WebAssembly.compile(await resp.arrayBuffer());
}

async function loadSingle() {
  const module = await compileWasm(new URL('pkg/n64_wasm.wasm', import.meta.url));
  const instance = await WebAssembly.instantiate(module, {});
  ex = instance.exports;
  memory = ex.memory;
  rdpThreads = 0;
}

const WORKER_STACK = 1 << 20;
const WORKER_TIMEOUT_MS = 10_000;

/** Renderer threads: about half the cores, at most 4 (measured best), at least 1. */
function threadCount() {
  const cores = navigator.hardwareConcurrency || 2;
  return Math.max(1, Math.min(4, Math.floor(cores / 2)));
}

async function loadThreaded() {
  const module = await compileWasm(new URL('pkg/n64_wasm_mt.wasm', import.meta.url));
  const mem = new WebAssembly.Memory({ initial: 64, maximum: 16384, shared: true });
  const instance = await WebAssembly.instantiate(module, threadedImports(mem));
  const x = instance.exports;
  const k = threadCount();
  const workers = [];
  try {
    const started = [];
    for (let i = 0; i < k; i++) {
      const base = x.n64_alloc(WORKER_STACK);
      if (!base) throw new Error('kein Speicher für Worker-Stack');
      const w = new Worker(new URL('rdp-worker.js', import.meta.url), { type: 'module' });
      workers.push(w);
      started.push(new Promise((resolve, reject) => {
        const t = setTimeout(() => reject(new Error('RDP-Worker antwortet nicht')), WORKER_TIMEOUT_MS);
        w.onmessage = ({ data }) => {
          clearTimeout(t);
          if (data && data.ok) resolve(); else reject(new Error(data && data.message || 'RDP-Worker-Fehler'));
        };
        w.onerror = (e) => { clearTimeout(t); reject(new Error(e.message || 'RDP-Worker-Fehler')); };
      }));
      w.postMessage({ module, memory: mem, index: i, stackTop: (base + WORKER_STACK) & ~15 });
    }
    await Promise.all(started);
    const n = x.n64_set_rdp_threads(k);
    if (n !== k) throw new Error(`${n} statt ${k} RDP-Threads`);
  } catch (err) {
    for (const w of workers) w.terminate();
    throw err;
  }
  ex = x;
  memory = mem;
  rdpThreads = k;
}

async function loadWasm() {
  if (self.crossOriginIsolated && typeof SharedArrayBuffer === 'function') {
    try {
      await loadThreaded();
      return;
    } catch (err) {
      console.warn('Threaded build unavailable, using the single-threaded one:', err);
    }
  }
  await loadSingle();
}

const ready = loadWasm().then(
  () => post({ type: 'ready', threads: rdpThreads }),
  (err) => post({ type: 'fatal', message: `WebAssembly konnte nicht geladen werden: ${err.message}` }),
);

/** Copy of wasm memory bytes (never a view: memory may be shared). */
function copyOut(ptr, len) {
  return new Uint8Array(memory.buffer, ptr, len).slice();
}

function utf8(ptr, len) {
  return new TextDecoder().decode(copyOut(ptr, len));
}

function loadRom(bytes) {
  const p = ex.n64_alloc(bytes.length);
  new Uint8Array(memory.buffer, p, bytes.length).set(bytes);
  const rc = ex.n64_load_rom(p, bytes.length);
  ex.n64_free(p, bytes.length);
  if (rc !== 0) {
    const len = ex.n64_error_len();
    const detail = len ? utf8(ex.n64_error_ptr(), len) : 'unbekannter Fehler';
    post({ type: 'error', message: `ROM konnte nicht geladen werden: ${detail}` });
    return false;
  }
  return true;
}

function applyInput(port) {
  const i = inputs[port];
  ex.n64_set_controller(port, i.buttons, i.sx, i.sy);
}

function start(bytes) {
  stopLoop();
  loaded = false;
  ex.n64_set_accuracy(mode);
  if (!loadRom(bytes)) return;
  loaded = true;
  frames = 0;
  statsT0 = performance.now();
  statsCycles0 = ex.n64_cycles();
  for (let p = 0; p < inputs.length; p++) applyInput(p);
  post({ type: 'loaded' });
  if (!paused) startLoop();
}

function startLoop() {
  if (loopActive || paused || !loaded) return;
  loopActive = true;
  lastTick = performance.now();
  acc = 0;
  timer = setTimeout(tick, 0);
}

function stopLoop() {
  loopActive = false;
  if (timer) clearTimeout(timer);
  timer = 0;
}

function runOneFrame() {
  ex.n64_run_frame();
  frames++;

  const w = ex.n64_frame_width();
  const h = ex.n64_frame_height();
  const ptr = ex.n64_frame_ptr();
  const len = w * h * 4;
  if (ptr && len) {
    width = w;
    height = h;
    // Copied out of wasm memory so the buffer can be transferred.
    const copy = copyOut(ptr, len).buffer;
    post({ type: 'frame', width: w, height: h, buffer: copy }, [copy]);
  }

  const nAudio = ex.n64_audio_fetch();
  if (nAudio > 0) {
    const samples = new Int16Array(memory.buffer, ex.n64_audio_ptr(), nAudio).slice().buffer;
    post({ type: 'audio', rate: ex.n64_audio_rate(), buffer: samples }, [samples]);
  }

  const nDebug = ex.n64_debug_fetch();
  if (nDebug > 0) {
    const text = debugDecoder.decode(copyOut(ex.n64_debug_ptr(), nDebug));
    post({ type: 'debug', text });
  }
}

function maybeStats(now) {
  const dt = now - statsT0;
  if (dt < STATS_MS) return;
  const seconds = dt / 1000;
  const cycles = ex.n64_cycles();
  const speed = ((cycles - statsCycles0) / seconds / CPU_HZ) * 100;
  post({ type: 'stats', fps: frames / seconds, speed, width, height });
  frames = 0;
  statsT0 = now;
  statsCycles0 = cycles;
}

function tick() {
  timer = 0;
  if (!loopActive) return;

  const now = performance.now();
  acc += now - lastTick;
  lastTick = now;

  let n = 0;
  while (acc >= FRAME_MS && n < MAX_CATCHUP) {
    runOneFrame();
    acc -= FRAME_MS;
    n++;
  }
  // Never carry more than MAX_CATCHUP frames of backlog: a slow machine
  // runs below 100 % speed instead of freezing or spiralling.
  if (acc > FRAME_MS * MAX_CATCHUP) acc = FRAME_MS * MAX_CATCHUP;

  maybeStats(now);
  timer = setTimeout(tick, 1);
}

self.onmessage = async (e) => {
  await ready;
  if (!ex) return;
  const msg = e.data;
  switch (msg.type) {
    case 'load':
      romCopy = new Uint8Array(msg.rom);
      start(romCopy);
      break;
    case 'reset':
      if (romCopy) start(romCopy);
      break;
    case 'pause':
      paused = true;
      stopLoop();
      post({ type: 'stats', fps: 0, speed: 0, width, height });
      break;
    case 'resume':
      paused = false;
      startLoop();
      break;
    case 'mode':
      mode = msg.mode | 0;
      ex.n64_set_accuracy(mode);
      break;
    case 'input': {
      const port = msg.port | 0;
      if (port < 0 || port > 3) break;
      inputs[port] = { buttons: msg.buttons >>> 0, sx: msg.stickX | 0, sy: msg.stickY | 0 };
      if (loaded) applyInput(port);
      break;
    }
    default:
      console.warn('emu-worker: unknown message', msg);
  }
};
