// Runs every ROM of Peter Lemon's (krom) N64 test collection and compares the
// screenshot with the reference PNG that lies next to the ROM.
//
//   git clone https://github.com/PeterLemon/N64 tests/roms/src/krom   (stays local, ignored by git)
//   cargo build --release -p n64-cli
//   node tools/krom-run.mjs            (env: EXE, MODE=--fast|--performance|"", FRAMES, COMPARE_ONLY=1)
//   node tools/krom-passfail.mjs       (PASS/FAIL colour check of the text tests)
//
// A reference that differs only by a few lines of picture position counts as
// "near"/"differ" here; the references were made with other VI settings.
import fs from 'fs'; import path from 'path'; import zlib from 'zlib'; import { execFile } from 'child_process';
const ROOT = 'tests/roms/src/krom', OUT = 'target/krom/out', EXE = process.env.EXE || 'target/release/n64-cli.exe';
const FRAMES = process.env.FRAMES || '150', MODE = process.env.MODE ?? '--fast';
fs.mkdirSync(OUT, { recursive: true });
function png(file) {
  const b = fs.readFileSync(file); let p = 8, w, h, bd, ct, il, pal, idat = [];
  while (p < b.length) { const len = b.readUInt32BE(p), t = b.toString('latin1', p + 4, p + 8), d = b.subarray(p + 8, p + 8 + len); p += 12 + len;
    if (t === 'IHDR') { w = d.readUInt32BE(0); h = d.readUInt32BE(4); bd = d[8]; ct = d[9]; il = d[12]; } else if (t === 'PLTE') pal = d; else if (t === 'IDAT') idat.push(d); }
  if (bd !== 8 || il) throw new Error(`unsupported png bd=${bd} il=${il}`);
  const ch = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 }[ct], raw = zlib.inflateSync(Buffer.concat(idat)), st = w * ch, px = Buffer.alloc(w * h * 3); let prev = Buffer.alloc(st);
  for (let y = 0; y < h; y++) { const f = raw[y * (st + 1)], l = Buffer.from(raw.subarray(y * (st + 1) + 1, (y + 1) * (st + 1)));
    for (let i = 0; i < st; i++) { const a = i >= ch ? l[i - ch] : 0, u = prev[i], c = i >= ch ? prev[i - ch] : 0; let v = 0;
      if (f === 1) v = a; else if (f === 2) v = u; else if (f === 3) v = (a + u) >> 1; else if (f === 4) { const q = a + u - c, pa = Math.abs(q - a), pb = Math.abs(q - u), pc = Math.abs(q - c); v = pa <= pb && pa <= pc ? a : pb <= pc ? u : c; }
      l[i] = (l[i] + v) & 255; }
    for (let x = 0; x < w; x++) { const o = (y * w + x) * 3; if (ct === 3) { px[o] = pal[l[x] * 3]; px[o + 1] = pal[l[x] * 3 + 1]; px[o + 2] = pal[l[x] * 3 + 2]; } else if (ch < 3) px[o] = px[o + 1] = px[o + 2] = l[x * ch]; else { px[o] = l[x * ch]; px[o + 1] = l[x * ch + 1]; px[o + 2] = l[x * ch + 2]; } }
    prev = l; }
  return { w, h, px };
}
function compare(a, r) { let best = null; for (let dy = -4; dy <= 4; dy++) for (let dx = -4; dx <= 4; dx++) { const c = compare1(a, r, dx, dy); if (!best || c.bad < best.bad || (c.bad === best.bad && c.mean < best.mean)) best = { ...c, dx, dy }; if (best.bad === 0 && best.mean < 1) return best; } return best; }
function compare1(a, r, dx, dy) { // a = ours, r = reference; sample reference at our resolution
  let bad = 0, sum = 0; const n = a.w * a.h;
  for (let y = 0; y < a.h; y++) for (let x = 0; x < a.w; x++) { const ry = Math.max(0, Math.min(r.h - 1, Math.floor((y + .5) * r.h / a.h) + dy)), rx = Math.max(0, Math.min(r.w - 1, Math.floor((x + .5) * r.w / a.w) + dx)); const o = (y * a.w + x) * 3, q = (ry * r.w + rx) * 3;
    const d = Math.max(Math.abs(a.px[o] - r.px[q]), Math.abs(a.px[o + 1] - r.px[q + 1]), Math.abs(a.px[o + 2] - r.px[q + 2])); sum += d; if (d > 24) bad++; }
  return { bad: bad / n, mean: sum / n };
}
const roms = []; (function walk(d) { for (const e of fs.readdirSync(d, { withFileTypes: true })) { if (e.name === '.git') continue; const p = path.join(d, e.name); if (e.isDirectory()) walk(p); else if (/\.n64$/i.test(e.name)) roms.push(p); } })(ROOT);
roms.sort(); const res = []; let i = 0;
async function worker() { while (i < roms.length) { const rom = roms[i++], rel = path.relative(ROOT, rom).replace(/\\/g, '/'), out = path.join(OUT, rel.replace(/[\/]/g, '__').replace(/\.n64$/i, '.png'));
    const args = [rom, '--quiet', '--frames', FRAMES, '--screenshot', out]; if (MODE) args.push(MODE);
    const r = { rel }; if (!process.env.COMPARE_ONLY) await new Promise(done => execFile(EXE, args, { timeout: 120000 }, (err, so, se) => { r.err = err ? String(err.message).split('\n')[0].slice(0, 80) : ''; r.log = (se || '').split('\n').filter(l => /panic|error/i.test(l)).join(' | ').slice(0, 200); done(); }));
    const dir = path.dirname(rom), base = path.basename(rom).replace(/\.n64$/i, ''); let ref = path.join(dir, base + '.png'); if (!fs.existsSync(ref)) { const ps = fs.readdirSync(dir).filter(f => /\.png$/i.test(f)); ref = ps.length === 1 ? path.join(dir, ps[0]) : ''; }
    try { const a = png(out); r.size = `${a.w}x${a.h}`; let s = 0; for (const v of a.px) s += v; r.black = s === 0; if (ref) { const b = png(ref); r.ref = `${b.w}x${b.h}`; Object.assign(r, compare(a, b)); } } catch (e) { r.err = r.err || String(e.message); }
    res.push(r); } }
await Promise.all(Array.from({ length: 6 }, worker));
res.sort((a, b) => a.rel.localeCompare(b.rel)); fs.writeFileSync('target/krom/result' + (MODE || '-cycle') + '.json', JSON.stringify(res, null, 1));
const cat = r => r.err ? 'error' : r.ref === undefined ? (r.black ? 'noref-black' : 'noref') : r.bad === 0 && r.mean < 4 ? 'match' : r.bad < 0.01 ? 'near' : r.black ? 'black' : 'differ';
const by = {}; for (const r of res) (by[cat(r)] ??= []).push(r); for (const k in by) console.log(k, by[k].length);
for (const k of ['error', 'black', 'differ', 'noref-black']) for (const r of by[k] || []) console.log(k.padEnd(8), r.rel, r.size || '', r.ref || '', r.bad !== undefined ? `shift=${r.dx},${r.dy} bad=${(r.bad * 100).toFixed(1)}% mean=${r.mean.toFixed(1)}` : '', r.err, r.log);
