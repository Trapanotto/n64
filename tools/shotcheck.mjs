// Screenshot checker for test ROM output (zero dependencies).
//   node tools/shotcheck.mjs passfail <shot.png>...      count PASS/FAIL boxes (Peter Lemon tests)
//   node tools/shotcheck.mjs diff <shot.png> <ref.png>   compare against a reference image
import { readFileSync } from 'node:fs';
import { inflateSync } from 'node:zlib';

function decodePng(path) {
  const b = readFileSync(path);
  let p = 8, w = 0, h = 0, depth = 0, ctype = 0, plte = null;
  const idat = [];
  while (p < b.length) {
    const len = b.readUInt32BE(p), type = b.toString('latin1', p + 4, p + 8), d = b.subarray(p + 8, p + 8 + len);
    if (type === 'IHDR') { w = d.readUInt32BE(0); h = d.readUInt32BE(4); depth = d[8]; ctype = d[9]; if (d[12]) throw new Error('interlaced PNG'); }
    else if (type === 'PLTE') plte = d;
    else if (type === 'IDAT') idat.push(d);
    p += len + 12;
  }
  if (depth !== 8 && ctype !== 3) throw new Error(`unsupported depth ${depth}`);
  const ch = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 }[ctype];
  const raw = inflateSync(Buffer.concat(idat));
  const bitsPerPx = ch * depth, bpp = Math.max(1, bitsPerPx >> 3), stride = (w * bitsPerPx + 7) >> 3;
  const out = new Uint8Array(w * h * 4), prev = new Uint8Array(stride), cur = new Uint8Array(stride);
  for (let y = 0; y < h; y++) {
    const f = raw[y * (stride + 1)], row = raw.subarray(y * (stride + 1) + 1, (y + 1) * (stride + 1));
    for (let i = 0; i < stride; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0, u = prev[i], c = i >= bpp ? prev[i - bpp] : 0;
      let v = row[i];
      if (f === 1) v += a; else if (f === 2) v += u; else if (f === 3) v += (a + u) >> 1;
      else if (f === 4) { const q = a + u - c, pa = Math.abs(q - a), pb = Math.abs(q - u), pc = Math.abs(q - c); v += pa <= pb && pa <= pc ? a : pb <= pc ? u : c; }
      cur[i] = v;
    }
    for (let x = 0; x < w; x++) {
      const o = (y * w + x) * 4;
      if (ctype === 3) {
        const idx = depth === 8 ? cur[x] : (cur[(x * depth) >> 3] >> (8 - depth - ((x * depth) & 7))) & ((1 << depth) - 1);
        out[o] = plte[idx * 3]; out[o + 1] = plte[idx * 3 + 1]; out[o + 2] = plte[idx * 3 + 2];
      } else if (ctype === 0 || ctype === 4) { out[o] = out[o + 1] = out[o + 2] = cur[x * ch]; }
      else { out[o] = cur[x * ch]; out[o + 1] = cur[x * ch + 1]; out[o + 2] = cur[x * ch + 2]; }
      out[o + 3] = 255;
    }
    prev.set(cur);
  }
  return { w, h, px: out };
}

// Count connected runs of green (PASS) / red (FAIL) label rows in the result column.
function passFail(path) {
  const { w, h, px } = decodePng(path);
  const x0 = Math.floor(w * 0.8);
  let pass = 0, fail = 0, inG = false, inR = false;
  for (let y = Math.floor(h * 0.04); y < h; y++) {
    let g = 0, r = 0;
    for (let x = x0; x < w; x++) {
      const o = (y * w + x) * 4;
      if (px[o + 1] > 120 && px[o] < 90 && px[o + 2] < 90) g++;
      if (px[o] > 180 && px[o + 1] < 90 && px[o + 2] < 90) r++;
    }
    const isG = g > 8, isR = r > 8;
    if (isG && !inG) pass++;
    if (isR && !inR) fail++;
    inG = isG; inR = isR;
  }
  return { pass, fail };
}

function diff(a, b) {
  const A = decodePng(a), B = decodePng(b);
  if (A.w !== B.w || A.h !== B.h) return `size mismatch ${A.w}x${A.h} vs ${B.w}x${B.h}`;
  let exact = 0, close = 0, maxd = 0;
  const n = A.w * A.h;
  for (let i = 0; i < n; i++) {
    let d = 0;
    for (let c = 0; c < 3; c++) d = Math.max(d, Math.abs(A.px[i * 4 + c] - B.px[i * 4 + c]));
    if (d === 0) exact++;
    if (d <= 8) close++;
    maxd = Math.max(maxd, d);
  }
  return `exact ${(exact / n * 100).toFixed(2)}%  within8 ${(close / n * 100).toFixed(2)}%  maxdiff ${maxd}`;
}

const [mode, ...args] = process.argv.slice(2);
if (mode === 'passfail') {
  for (const f of args) { const r = passFail(f); console.log(`${r.fail ? 'FAIL' : r.pass ? 'ok  ' : '??  '} pass=${r.pass} fail=${r.fail}  ${f}`); }
} else if (mode === 'diff') {
  console.log(diff(args[0], args[1]));
} else {
  console.error('usage: shotcheck.mjs passfail <png>... | diff <png> <ref.png>');
  process.exit(2);
}
