// For PASS/FAIL text tests: compare the amount of red and green text with the reference.
import fs from 'fs'; import zlib from 'zlib'; import path from 'path';
const src = fs.readFileSync(new URL('./krom-run.mjs', import.meta.url), 'utf8'); const pngSrc = src.slice(src.indexOf('function png'), src.indexOf('function compare(')); const png = new Function('fs', 'zlib', pngSrc + '; return png;')(fs, zlib);
const res = JSON.parse(fs.readFileSync('target/krom/result--fast.json')); const ROOT = 'tests/roms/src/krom';
const count = (im) => { let r = 0, g = 0; for (let i = 0; i < im.px.length; i += 3) { const [a, b, c] = [im.px[i], im.px[i + 1], im.px[i + 2]]; if (a > 160 && b < 90 && c < 90) r++; else if (b > 120 && a < 90 && c < 90) g++; } const n = im.w * im.h; return [r / n * 1e4, g / n * 1e4]; };
let ok = 0; const bad = [];
for (const x of res) { if (!/^(CPUTest|RSPTest|RDRAMTest|RCP)/.test(x.rel) || !x.ref) continue;
  const rom = path.join(ROOT, x.rel), dir = path.dirname(rom), base = path.basename(rom).replace(/\.n64$/i, ''); let ref = path.join(dir, base + '.png'); if (!fs.existsSync(ref)) ref = path.join(dir, fs.readdirSync(dir).find(f => /\.png$/i.test(f)));
  const a = count(png(path.join('target/krom/out', x.rel.replace(/\//g, '__').replace(/\.n64$/i, '.png')))), b = count(png(ref));
  const d = Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]); if (d < 3 + 0.04 * (b[0] + b[1])) ok++; else bad.push(`${x.rel}  red ${a[0].toFixed(0)} vs ref ${b[0].toFixed(0)}, green ${a[1].toFixed(0)} vs ref ${b[1].toFixed(0)}`); }
console.log('text tests with same red/green amount as reference:', ok); console.log(bad.join('\n'));
