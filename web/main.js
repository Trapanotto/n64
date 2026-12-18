// UI wiring: canvas, controls, keyboard/gamepad input, audio queue, debug log.

// Button bits, mirrors n64_core::buttons.
const BTN = {
  A: 0x8000, B: 0x4000, Z: 0x2000, START: 0x1000,
  D_UP: 0x0800, D_DOWN: 0x0400, D_LEFT: 0x0200, D_RIGHT: 0x0100,
  L: 0x0020, R: 0x0010,
  C_UP: 0x0008, C_DOWN: 0x0004, C_LEFT: 0x0002, C_RIGHT: 0x0001,
};

const STICK_MAX = 80;
const PAD_DEADZONE = 0.15;
const AUDIO_MAX_AHEAD = 0.2;          // seconds
const DEBUG_MAX_CHARS = 200_000;
const ROM_EXTENSIONS = ['z64', 'n64', 'v64'];

// Keyboard: letters are matched on e.key (lower case), so labels match the layout.
const KEY_BUTTONS = {
  x: BTN.A, c: BTN.B, z: BTN.Z, Enter: BTN.START,
  a: BTN.L, s: BTN.R,
  i: BTN.C_UP, j: BTN.C_LEFT, k: BTN.C_DOWN, l: BTN.C_RIGHT,
  t: BTN.D_UP, f: BTN.D_LEFT, g: BTN.D_DOWN, h: BTN.D_RIGHT,
};
const KEY_STICK = {
  ArrowUp: [0, STICK_MAX], ArrowDown: [0, -STICK_MAX],
  ArrowLeft: [-STICK_MAX, 0], ArrowRight: [STICK_MAX, 0],
};

// Standard Gamepad mapping indices.
const PAD_BUTTONS = {
  0: BTN.A, 1: BTN.B, 2: BTN.B,
  4: BTN.L, 5: BTN.R, 6: BTN.Z, 7: BTN.Z,
  9: BTN.START,
  12: BTN.D_UP, 13: BTN.D_DOWN, 14: BTN.D_LEFT, 15: BTN.D_RIGHT,
};

const $ = (id) => document.getElementById(id);
const canvas = $('screen');
const ctx = canvas.getContext('2d');
const fileInput = $('file');
const pauseBtn = $('pause');
const resetBtn = $('reset');
const modeSelect = $('mode');
const msgEl = $('msg');
const romNameEl = $('rom-name');
const statFps = $('stat-fps');
const statSpeed = $('stat-speed');
const statRes = $('stat-res');
const statThreads = $('stat-threads');
const debugBox = $('debug');
const dropOverlay = $('drop-overlay');

// ------------------------------------------------ cross-origin isolation ---
// The threaded build needs SharedArrayBuffer, i.e. a cross-origin isolated
// page. Hosts without COOP/COEP headers (GitHub Pages) get them from our
// service worker (sw.js); it only takes effect after one reload. Anything
// failing here just leaves the single-threaded build in use.
const COI_RELOAD_KEY = 'n64-coi-reload';

function ensureIsolation() {
  if (window.crossOriginIsolated) {
    sessionStorage.removeItem(COI_RELOAD_KEY);
    return;
  }
  if (!window.isSecureContext || !('serviceWorker' in navigator)) return;
  navigator.serviceWorker.register('sw.js').then(() => {
    // Already controlled but still not isolated: the headers do not help
    // here (e.g. unsupported browser); do not reload again.
    if (navigator.serviceWorker.controller) return;
    return navigator.serviceWorker.ready.then(() => {
      if (sessionStorage.getItem(COI_RELOAD_KEY)) return;
      sessionStorage.setItem(COI_RELOAD_KEY, '1');
      window.location.reload();
    });
  }).catch((err) => console.warn('Service worker unavailable:', err));
}

try {
  ensureIsolation();
} catch (err) {
  console.warn('Cross-origin isolation check failed:', err);
}

const worker = new Worker('emu-worker.js', { type: 'module' });

let paused = false;
let romName = '';
let pendingName = '';

// ------------------------------------------------------------- messages ---

function setMsg(text) {
  msgEl.textContent = text;
}

worker.onmessage = ({ data: msg }) => {
  switch (msg.type) {
    case 'ready':
      setMsg('Bereit. ROM auswählen oder hierher ziehen.');
      statThreads.textContent = msg.threads ? String(msg.threads) : 'aus';
      statThreads.title = msg.threads
        ? `RDP rendert auf ${msg.threads} Worker-Threads`
        : 'RDP rendert im Emulations-Thread (keine Threads verfügbar)';
      break;
    case 'fatal':
    case 'error':
      setMsg(msg.message);
      break;
    case 'loaded':
      romName = pendingName;
      romNameEl.textContent = romName;
      setMsg(msg.save ? `Läuft: ${romName} (Spielstand geladen)` : `Läuft: ${romName}`);
      break;
    case 'saved':
      setMsg(`Läuft: ${romName} (Spielstand gespeichert)`);
      break;
    case 'frame':
      drawFrame(msg);
      break;
    case 'audio':
      queueAudio(msg);
      break;
    case 'debug':
      appendDebug(msg.text);
      break;
    case 'stats':
      statFps.textContent = msg.fps.toFixed(1);
      statSpeed.textContent = `${msg.speed.toFixed(1)} %`;
      if (msg.width && msg.height) statRes.textContent = `${msg.width} x ${msg.height}`;
      break;
    default:
      console.warn('main: unknown worker message', msg);
  }
};

worker.onerror = (e) => setMsg(`Worker-Fehler: ${e.message || 'unbekannt'}`);

// --------------------------------------------------------------- video ---

function drawFrame({ width, height, buffer }) {
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  ctx.putImageData(new ImageData(new Uint8ClampedArray(buffer), width, height), 0, 0);
}

// --------------------------------------------------------------- audio ---

let audio = null;
let audioNext = 0;

function ensureAudio() {
  if (!audio) {
    try {
      audio = new AudioContext();
    } catch (err) {
      console.warn('AudioContext unavailable:', err);
      return null;
    }
  }
  if (audio.state === 'suspended' && !paused) audio.resume();
  return audio;
}

function queueAudio({ rate, buffer }) {
  if (!audio || !rate || audio.state !== 'running') return;
  const s = new Int16Array(buffer);
  const frames = s.length >> 1;
  if (frames === 0) return;

  let ab;
  try {
    ab = audio.createBuffer(2, frames, rate);
  } catch (err) {
    console.warn('unsupported audio rate', rate, err);
    return;
  }
  const left = ab.getChannelData(0);
  const right = ab.getChannelData(1);
  for (let i = 0, j = 0; i < frames; i++, j += 2) {
    left[i] = s[j] / 32768;
    right[i] = s[j + 1] / 32768;
  }

  const now = audio.currentTime;
  if (audioNext < now) audioNext = now + 0.01; // underrun: restart queue
  if (audioNext - now > AUDIO_MAX_AHEAD) return; // too far ahead: drop

  const src = audio.createBufferSource();
  src.buffer = ab;
  src.connect(audio.destination);
  src.start(audioNext);
  audioNext += ab.duration;
}

// --------------------------------------------------------------- debug ---

let debugText = '';

function appendDebug(text) {
  debugText += text;
  if (debugText.length > DEBUG_MAX_CHARS) debugText = debugText.slice(-DEBUG_MAX_CHARS);
  const atBottom = debugBox.scrollTop + debugBox.clientHeight >= debugBox.scrollHeight - 40;
  debugBox.textContent = debugText;
  if (atBottom) debugBox.scrollTop = debugBox.scrollHeight;
}

$('debug-clear').addEventListener('click', () => {
  debugText = '';
  debugBox.textContent = '';
});

// ------------------------------------------------------------- controls ---

function loadFile(file) {
  const ext = file.name.split('.').pop().toLowerCase();
  if (!ROM_EXTENSIONS.includes(ext)) {
    setMsg(`Nicht unterstützt: .${ext} (erwartet .z64, .n64 oder .v64)`);
    return;
  }
  ensureAudio();
  pendingName = file.name;
  setMsg(`Lade ${file.name} ...`);
  file.arrayBuffer().then((buf) => {
    worker.postMessage({ type: 'load', rom: buf }, [buf]);
  }, (err) => setMsg(`Datei konnte nicht gelesen werden: ${err.message}`));
}

fileInput.addEventListener('change', () => {
  if (fileInput.files[0]) loadFile(fileInput.files[0]);
  fileInput.value = '';
});

function setPaused(value) {
  paused = value;
  pauseBtn.textContent = paused ? 'Fortsetzen' : 'Pause';
  worker.postMessage({ type: paused ? 'pause' : 'resume' });
  if (audio) {
    if (paused) audio.suspend();
    else {
      audioNext = 0;
      audio.resume();
    }
  }
}

pauseBtn.addEventListener('click', () => {
  ensureAudio();
  setPaused(!paused);
});

resetBtn.addEventListener('click', () => {
  ensureAudio();
  worker.postMessage({ type: 'reset' });
  setMsg('Zurücksetzen ...');
});

// Audio needs a user gesture: create the AudioContext on the first one.
for (const ev of ['pointerdown', 'keydown']) {
  window.addEventListener(ev, ensureAudio, { once: true });
}

// --------------------------------------------------------- drag & drop ---

let dragDepth = 0;
window.addEventListener('dragenter', (e) => {
  e.preventDefault();
  dragDepth++;
  dropOverlay.hidden = false;
});
window.addEventListener('dragleave', () => {
  dragDepth = Math.max(0, dragDepth - 1);
  if (dragDepth === 0) dropOverlay.hidden = true;
});
window.addEventListener('dragover', (e) => {
  e.preventDefault();
  e.dataTransfer.dropEffect = 'copy';
});
window.addEventListener('drop', (e) => {
  e.preventDefault();
  dragDepth = 0;
  dropOverlay.hidden = true;
  const file = e.dataTransfer.files[0];
  if (file) loadFile(file);
});

// ---------------------------------------------------------------- input ---

const keys = new Set();
let lastSent = '';

function normKey(key) {
  return key.length === 1 ? key.toLowerCase() : key;
}

function isTyping(target) {
  if (!(target instanceof HTMLElement)) return false;
  if (target.isContentEditable || target.tagName === 'TEXTAREA' || target.tagName === 'SELECT') return true;
  // Only text-like inputs swallow keys; the file picker and checkboxes keep
  // focus after a click and must not block the controller.
  if (target.tagName === 'INPUT') {
    return !['file', 'checkbox', 'radio', 'button', 'submit', 'range'].includes(target.type);
  }
  return false;
}

// Controls keep keyboard focus after a click; Enter/Space would then trigger
// them again instead of reaching the game. Hand focus back to the page.
document.addEventListener('change', (e) => {
  if (e.target instanceof HTMLInputElement && !isTyping(e.target)) e.target.blur();
});
document.addEventListener('click', (e) => {
  const el = e.target instanceof Element ? e.target.closest('button') : null;
  if (el) el.blur();
});

window.addEventListener('keydown', (e) => {
  if (isTyping(e.target)) return;
  const k = normKey(e.key);
  if (k in KEY_BUTTONS || k in KEY_STICK) {
    e.preventDefault();
    if (!e.repeat) keys.add(k);
    updateInput();
  }
});

window.addEventListener('keyup', (e) => {
  const k = normKey(e.key);
  if (keys.delete(k)) {
    e.preventDefault();
    updateInput();
  }
});

window.addEventListener('blur', () => {
  keys.clear();
  updateInput();
});

function firstGamepad() {
  const pads = navigator.getGamepads ? navigator.getGamepads() : [];
  for (const pad of pads) {
    if (pad && pad.connected) return pad;
  }
  return null;
}

// Map an axis to -80..80 with a radial-free dead zone.
function scaleAxis(v) {
  const a = Math.abs(v);
  if (a < PAD_DEADZONE) return 0;
  const scaled = Math.min(1, (a - PAD_DEADZONE) / (1 - PAD_DEADZONE));
  return Math.round(Math.sign(v) * scaled * STICK_MAX);
}

function readInput() {
  let buttons = 0;
  let sx = 0;
  let sy = 0;

  for (const k of keys) {
    if (k in KEY_BUTTONS) buttons |= KEY_BUTTONS[k];
    if (k in KEY_STICK) {
      sx += KEY_STICK[k][0];
      sy += KEY_STICK[k][1];
    }
  }

  const pad = firstGamepad();
  if (pad) {
    for (const [idx, bit] of Object.entries(PAD_BUTTONS)) {
      if (pad.buttons[idx] && pad.buttons[idx].pressed) buttons |= bit;
    }
    // Right stick as C-buttons.
    if (pad.axes.length >= 4) {
      if (pad.axes[3] < -0.6) buttons |= BTN.C_UP;
      if (pad.axes[3] > 0.6) buttons |= BTN.C_DOWN;
      if (pad.axes[2] < -0.6) buttons |= BTN.C_LEFT;
      if (pad.axes[2] > 0.6) buttons |= BTN.C_RIGHT;
    }
    sx += scaleAxis(pad.axes[0] ?? 0);
    sy += -scaleAxis(pad.axes[1] ?? 0); // gamepad up is negative, N64 up is positive
  }

  sx = Math.max(-STICK_MAX, Math.min(STICK_MAX, sx));
  sy = Math.max(-STICK_MAX, Math.min(STICK_MAX, sy));
  return { buttons, sx, sy };
}

// Sends to the worker only when the state changes.
function updateInput() {
  const { buttons, sx, sy } = readInput();
  const key = `${buttons}:${sx}:${sy}`;
  if (key === lastSent) return;
  lastSent = key;
  worker.postMessage({ type: 'input', port: 0, buttons, stickX: sx, stickY: sy });
}

// Gamepads have no events we rely on; poll once per display frame.
function inputLoop() {
  updateInput();
  requestAnimationFrame(inputLoop);
}
requestAnimationFrame(inputLoop);
window.addEventListener('gamepadconnected', () => setMsg('Gamepad verbunden.'));
window.addEventListener('gamepaddisconnected', () => setMsg('Gamepad getrennt.'));

// ----------------------------------------------------------------- init ---

canvas.width = 320;
canvas.height = 240;

// ------------------------------------------------------- timing model ---

// 0 = cycle-accurate, 1 = fast (instruction-stepped, default), 2 = performance
// (approximate timing). Remembered between visits.
const MODE_KEY = 'n64.mode';

function storedMode() {
  try {
    const m = localStorage.getItem(MODE_KEY);
    if (m === '0' || m === '1' || m === '2') return m;
    // Setting of earlier versions (a checkbox).
    return localStorage.getItem('n64.fastMode') === '0' ? '0' : '1';
  } catch {
    return '1';
  }
}

function applyMode() {
  worker.postMessage({ type: 'mode', mode: Number(modeSelect.value) });
}

modeSelect.value = storedMode();
modeSelect.addEventListener('change', () => {
  try {
    localStorage.setItem(MODE_KEY, modeSelect.value);
  } catch {
    // Storage unavailable (private mode): the setting just isn't kept.
  }
  applyMode();
  modeSelect.blur(); // give the keyboard back to the game
});
applyMode();
