// Emulation worker: owns the wasm instance and paces the frame loop to 60 Hz.
// Messages in:  load {rom}, reset, pause, resume, fast {on}, input {port, buttons, stickX, stickY}
// Messages out: ready, fatal, error {message}, loaded, frame {width, height, buffer},
//               audio {rate, buffer}, debug {text}, stats {fps, speed, width, height}

const FRAME_MS = 1000 / 60;
const CPU_HZ = 93.75e6;     // VR4300 PClock
const MAX_CATCHUP = 2;      // frames per tick; beyond this, drop backlog
const STATS_MS = 500;

/** @type {WebAssembly.Exports | null} */
let ex = null;
let romCopy = null;          // Uint8Array, kept so reset can reload it
let loaded = false;
let paused = false;
let fast = true;            // instruction-stepped CPU (set by the page)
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

async function loadWasm(url) {
  if (WebAssembly.instantiateStreaming) {
    try {
      const { instance } = await WebAssembly.instantiateStreaming(fetch(url), {});
      return instance;
    } catch (err) {
      // Typically a wrong Content-Type; fall back to the buffer path below.
      console.warn('instantiateStreaming failed, falling back:', err);
    }
  }
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status} für ${url}`);
  const { instance } = await WebAssembly.instantiate(await resp.arrayBuffer(), {});
  return instance;
}

const ready = loadWasm(new URL('pkg/n64_wasm.wasm', import.meta.url)).then(
  (instance) => {
    ex = instance.exports;
    post({ type: 'ready' });
  },
  (err) => post({ type: 'fatal', message: `WebAssembly konnte nicht geladen werden: ${err.message}` }),
);

function utf8(ptr, len) {
  return new TextDecoder().decode(new Uint8Array(ex.memory.buffer, ptr, len));
}

function loadRom(bytes) {
  const p = ex.n64_alloc(bytes.length);
  new Uint8Array(ex.memory.buffer, p, bytes.length).set(bytes);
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
  ex.n64_set_fast(fast ? 1 : 0);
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
    // slice() copies out of wasm memory so the buffer can be transferred.
    const copy = new Uint8Array(ex.memory.buffer, ptr, len).slice().buffer;
    post({ type: 'frame', width: w, height: h, buffer: copy }, [copy]);
  }

  const nAudio = ex.n64_audio_fetch();
  if (nAudio > 0) {
    const samples = new Int16Array(ex.memory.buffer, ex.n64_audio_ptr(), nAudio).slice().buffer;
    post({ type: 'audio', rate: ex.n64_audio_rate(), buffer: samples }, [samples]);
  }

  const nDebug = ex.n64_debug_fetch();
  if (nDebug > 0) {
    const text = debugDecoder.decode(new Uint8Array(ex.memory.buffer, ex.n64_debug_ptr(), nDebug));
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
    case 'fast':
      fast = !!msg.on;
      ex.n64_set_fast(fast ? 1 : 0);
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
