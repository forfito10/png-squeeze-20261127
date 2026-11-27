// Sextant Squeeze: lossless PNG re-sizer for 1280x720 RGBA screenshots.
// Reads /input/<id>/image.png (stored PNG, colour type 6, rows unfiltered), writes the
// smallest lossless PNG it finds to /output/<id>/image.png. Deterministic: the search is
// bounded by a fixed work budget (deflate calls), never by the clock.
//
// Candidates per instance:
//   - colour-type reductions: palette (<=256 colours, with tRNS), grey, RGB (opaque alpha),
//     grey+alpha, RGBA — each exact (transparent pixels keep their colour via full RGBA
//     verification).
//   - per-row filter selection: libpng minimum-sum-of-abs heuristic over all 5 filters,
//     plus global all-none / all-sub / all-up / all-paeth.
//   - zlib level 9, memLevel 9, strategies 0/1/2/3 (capped by the work budget).
// The winner is inflated and compared pixel-exactly before it is written.

import { deflateSync, inflateSync, constants as zc } from 'node:zlib';
import { mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const FILTER_NONE = 0, FILTER_SUB = 1, FILTER_UP = 2, FILTER_AVG = 3, FILTER_PAETH = 4;

function crc32(buf: Uint8Array): number {
  let c = ~0;
  for (let i = 0; i < buf.length; i++) {
    c ^= buf[i];
    for (let k = 0; k < 8; k++) c = (c >>> 1) ^ (0xEDB88320 & -(c & 1));
  }
  return ~c >>> 0;
}

function chunk(type: string, data: Uint8Array): Uint8Array {
  const out = new Uint8Array(12 + data.length);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, data.length);
  for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
  out.set(data, 8);
  dv.setUint32(8 + data.length, crc32(out.subarray(4, 8 + data.length)));
  return out;
}

function readPng(path: string): { w: number; h: number; rgba: Uint8Array } {
  const f = readFileSync(path);
  if (f.readUInt32BE(0) !== 0x89504e47) throw new Error('not png');
  let p = 8, w = 0, h = 0, depth = 0, ctype = 0;
  const idats: Buffer[] = [];
  let plte: Uint8Array | null = null, trns: Uint8Array | null = null;
  while (p < f.length) {
    const len = f.readUInt32BE(p);
    const type = f.toString('ascii', p + 4, p + 8);
    const data = f.subarray(p + 8, p + 8 + len);
    if (type === 'IHDR') {
      w = data.readUInt32BE(0); h = data.readUInt32BE(4);
      depth = data[8]; ctype = data[9];
      if (depth !== 8 || data[12] !== 0) throw new Error('unsupported png');
    } else if (type === 'PLTE') plte = data;
    else if (type === 'tRNS') trns = data;
    else if (type === 'IDAT') idats.push(data);
    p += 12 + len;
    if (type === 'IEND') break;
  }
  const raw = inflateSync(Buffer.concat(idats));
  const bpp = ctype === 6 ? 4 : ctype === 2 ? 3 : ctype === 4 ? 2 : ctype === 0 ? 1 : 3;
  const stride = w * bpp;
  const rgba = new Uint8Array(w * h * 4);
  const prev = new Uint8Array(stride);
  const cur = new Uint8Array(stride);
  let q = 0;
  const paeth = (a: number, b: number, c: number) => {
    const s = a + b - c, pa = Math.abs(s - a), pb = Math.abs(s - b), pc = Math.abs(s - c);
    return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
  };
  for (let y = 0; y < h; y++) {
    const ft = raw[q++]; cur.set(raw.subarray(q, q + stride), 0); q += stride;
    for (let x = 0; x < stride; x++) {
      const a = x >= bpp ? cur[x - bpp] : 0, b = prev[x], c = x >= bpp ? prev[x - bpp] : 0;
      let v = cur[x];
      if (ft === FILTER_SUB) v += a;
      else if (ft === FILTER_UP) v += b;
      else if (ft === FILTER_AVG) v += (a + b) >> 1;
      else if (ft === FILTER_PAETH) v += paeth(a, b, c);
      cur[x] = v & 255;
    }
    const o = y * w * 4;
    for (let x = 0; x < w; x++) {
      if (ctype === 6) { rgba[o + 4 * x] = cur[4 * x]; rgba[o + 4 * x + 1] = cur[4 * x + 1]; rgba[o + 4 * x + 2] = cur[4 * x + 2]; rgba[o + 4 * x + 3] = cur[4 * x + 3]; }
      else if (ctype === 2) { rgba[o + 4 * x] = cur[3 * x]; rgba[o + 4 * x + 1] = cur[3 * x + 1]; rgba[o + 4 * x + 2] = cur[3 * x + 2]; rgba[o + 4 * x + 3] = 255; }
      else if (ctype === 0) { rgba[o + 4 * x] = rgba[o + 4 * x + 1] = rgba[o + 4 * x + 2] = cur[x]; rgba[o + 4 * x + 3] = 255; }
      else if (ctype === 4) { rgba[o + 4 * x] = rgba[o + 4 * x + 1] = rgba[o + 4 * x + 2] = cur[2 * x]; rgba[o + 4 * x + 3] = cur[2 * x + 1]; }
      else { const i2 = cur[x] * 3; rgba[o + 4 * x] = plte![i2]; rgba[o + 4 * x + 1] = plte![i2 + 1]; rgba[o + 4 * x + 2] = plte![i2 + 2]; rgba[o + 4 * x + 3] = trns && trns.length > cur[x] ? trns[cur[x]] : 255; }
    }
    prev.set(cur);
  }
  return { w, h, rgba };
}

// Per-channel byte planes of the chosen colour layout, ready for filtering.
// kind: 'rgba' | 'rgb' | 'ga' | 'grey' | 'pal'
function packPixels(rgba: Uint8Array, w: number, h: number, kind: string, palette: Map<number, number> | null): Uint8Array {
  const n = w * h;
  if (kind === 'rgba') {
    const o = new Uint8Array(n * 4);
    o.set(rgba); return o;
  }
  if (kind === 'rgb') {
    const o = new Uint8Array(n * 3);
    for (let i = 0; i < n; i++) { o[3 * i] = rgba[4 * i]; o[3 * i + 1] = rgba[4 * i + 1]; o[3 * i + 2] = rgba[4 * i + 2]; }
    return o;
  }
  if (kind === 'ga') {
    const o = new Uint8Array(n * 2);
    for (let i = 0; i < n; i++) { o[2 * i] = rgba[4 * i]; o[2 * i + 1] = rgba[4 * i + 3]; }
    return o;
  }
  if (kind === 'grey') {
    const o = new Uint8Array(n);
    for (let i = 0; i < n; i++) o[i] = rgba[4 * i];
    return o;
  }
  const o = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const px = (rgba[4 * i] << 24 | rgba[4 * i + 1] << 16 | rgba[4 * i + 2] << 8 | rgba[4 * i + 3]) >>> 0;
    o[i] = palette!.get(px)!;
  }
  return o;
}

function filterScanlines(px: Uint8Array, w: number, h: number, bpp: number, mode: string): Uint8Array {
  const stride = w * bpp;
  const out = new Uint8Array(h * (stride + 1));
  const prev = new Uint8Array(stride);
  const cur = new Uint8Array(stride);
  const paeth = (a: number, b: number, c: number) => {
    const s = a + b - c, pa = Math.abs(s - a), pb = Math.abs(s - b), pc = Math.abs(s - c);
    return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
  };
  for (let y = 0; h > y; y++) {
    const ro = y * (stride + 1);
    cur.set(px.subarray(y * stride, (y + 1) * stride));
    let ft = FILTER_NONE;
    if (mode === 'minsum') {
      // libpng-style heuristic, all five filters in one pass: pick the filter whose
      // filtered bytes have the smallest sum of absolute signed values
      const cand = [new Uint8Array(stride), new Uint8Array(stride), new Uint8Array(stride), new Uint8Array(stride), new Uint8Array(stride)];
      const sums = [0, 0, 0, 0, 0];
      for (let x = 0; x < stride; x++) {
        const a = x >= bpp ? cur[x - bpp] : 0, b = prev[x], c = x >= bpp ? prev[x - bpp] : 0;
        const v = cur[x];
        const f0 = v, f1 = v - a, f2 = v - b, f3 = v - ((a + b) >> 1), f4 = v - paeth(a, b, c);
        cand[0][x] = f0 & 255; cand[1][x] = f1 & 255; cand[2][x] = f2 & 255; cand[3][x] = f3 & 255; cand[4][x] = f4 & 255;
        sums[0] += (f0 & 255) < 128 ? f0 & 255 : 256 - (f0 & 255);
        sums[1] += (f1 & 255) < 128 ? f1 & 255 : 256 - (f1 & 255);
        sums[2] += (f2 & 255) < 128 ? f2 & 255 : 256 - (f2 & 255);
        sums[3] += (f3 & 255) < 128 ? f3 & 255 : 256 - (f3 & 255);
        sums[4] += (f4 & 255) < 128 ? f4 & 255 : 256 - (f4 & 255);
      }
      let best = Infinity;
      for (let f = 0; f < 5; f++) if (sums[f] < best) { best = sums[f]; ft = f; }
      out[ro] = ft;
      out.set(cand[ft], ro + 1);
      prev.set(cur);
      continue;
    } else if (mode === 'all-sub') ft = FILTER_SUB;
    else if (mode === 'all-up') ft = FILTER_UP;
    else if (mode === 'all-avg') ft = FILTER_AVG;
    else if (mode === 'all-paeth') ft = FILTER_PAETH;
    out[ro] = ft;
    for (let x = 0; x < stride; x++) {
      const a = x >= bpp ? cur[x - bpp] : 0, b = prev[x], c = x >= bpp ? prev[x - bpp] : 0;
      let v = cur[x];
      if (ft === FILTER_SUB) v -= a;
      else if (ft === FILTER_UP) v -= b;
      else if (ft === FILTER_AVG) v -= (a + b) >> 1;
      else if (ft === FILTER_PAETH) v -= paeth(a, b, c);
      out[ro + 1 + x] = v & 255;
    }
    prev.set(cur);
  }
  return out;
}

function buildPng(w: number, h: number, kind: string, scan: Uint8Array, plte: Uint8Array | null, trns: Uint8Array | null, strategy: number): Uint8Array {
  const ihdr = new Uint8Array(13);
  const dv = new DataView(ihdr.buffer);
  dv.setUint32(0, w); dv.setUint32(4, h);
  ihdr[8] = 8;
  ihdr[9] = kind === 'rgba' ? 6 : kind === 'rgb' ? 2 : kind === 'ga' ? 4 : kind === 'grey' ? 0 : 3;
  ihdr[10] = 0; ihdr[11] = 0; ihdr[12] = 0;
  const z = deflateSync(Buffer.from(scan), { level: 9, memLevel: 9, strategy });
  const parts: Uint8Array[] = [];
  const sig = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  parts.push(sig, chunk('IHDR', ihdr));
  if (plte) parts.push(chunk('PLTE', plte));
  if (trns && trns.length) parts.push(chunk('tRNS', trns));
  // split IDAT into 64 KiB chunks
  for (let p = 0; p < z.length; p += 65536) parts.push(chunk('IDAT', z.subarray(p, Math.min(z.length, p + 65536))));
  if (z.length === 0) parts.push(chunk('IDAT', new Uint8Array(0)));
  parts.push(chunk('IEND', new Uint8Array(0)));
  let total = 0;
  for (const q of parts) total += q.length;
  const out = new Uint8Array(total);
  let p = 0;
  for (const q of parts) { out.set(q, p); p += q.length; }
  return out;
}

function decodeEquals(png: Uint8Array, w: number, h: number, rgba: Uint8Array): boolean {
  try {
    // reuse readPng by writing to a temp buffer in memory: decode via our own parser
    let p = 8; const idats: Buffer[] = []; let ctype = 0; let plte: Uint8Array | null = null; let trns: Uint8Array | null = null;
    const f = Buffer.from(png);
    while (p < f.length) {
      const len = f.readUInt32BE(p); const type = f.toString('ascii', p + 4, p + 8);
      const data = f.subarray(p + 8, p + 8 + len);
      if (type === 'IHDR') { ctype = data[9]; if (data.readUInt32BE(0) !== w || data.readUInt32BE(4) !== h || data[8] !== 8 || data[12] !== 0) return false; }
      else if (type === 'PLTE') plte = data;
      else if (type === 'tRNS') trns = data;
      else if (type === 'IDAT') idats.push(data);
      p += 12 + len;
      if (type === 'IEND') break;
    }
    const raw = inflateSync(Buffer.concat(idats));
    const bpp = ctype === 6 ? 4 : ctype === 2 ? 3 : ctype === 4 ? 2 : ctype === 0 ? 1 : 3;
    const stride = w * bpp;
    if (raw.length !== h * (stride + 1)) return false;
    const prev = new Uint8Array(stride); const cur = new Uint8Array(stride);
    const paeth = (a: number, b: number, c: number) => {
      const s = a + b - c, pa = Math.abs(s - a), pb = Math.abs(s - b), pc = Math.abs(s - c);
      return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
    };
    let q = 0;
    for (let y = 0; y < h; y++) {
      const ft = raw[q++]; cur.set(raw.subarray(q, q + stride), 0); q += stride;
      for (let x = 0; x < stride; x++) {
        const a = x >= bpp ? cur[x - bpp] : 0, b = prev[x], c = x >= bpp ? prev[x - bpp] : 0;
        let v = cur[x];
        if (ft === FILTER_SUB) v += a; else if (ft === FILTER_UP) v += b;
        else if (ft === FILTER_AVG) v += (a + b) >> 1; else if (ft === FILTER_PAETH) v += paeth(a, b, c);
        cur[x] = v & 255;
      }
      const o = y * w * 4;
      for (let x = 0; x < w; x++) {
        let r: number, g: number, b2: number, al: number;
        if (ctype === 6) { r = cur[4 * x]; g = cur[4 * x + 1]; b2 = cur[4 * x + 2]; al = cur[4 * x + 3]; }
        else if (ctype === 2) { r = cur[3 * x]; g = cur[3 * x + 1]; b2 = cur[3 * x + 2]; al = 255; }
        else if (ctype === 0) { r = g = b2 = cur[x]; al = 255; }
        else if (ctype === 4) { r = g = b2 = cur[2 * x]; al = cur[2 * x + 1]; }
        else { const i2 = cur[x] * 3; r = plte![i2]; g = plte![i2 + 1]; b2 = plte![i2 + 2]; al = trns && trns.length > cur[x] ? trns[cur[x]] : 255; }
        if (rgba[o + 4 * x] !== r || rgba[o + 4 * x + 1] !== g || rgba[o + 4 * x + 2] !== b2 || rgba[o + 4 * x + 3] !== al) return false;
      }
      prev.set(cur);
    }
    return true;
  } catch { return false; }
}

const STRATS = [zc.Z_DEFAULT_STRATEGY, zc.Z_FILTERED, zc.Z_RLE, zc.Z_HUFFMAN_ONLY];
const WORK_CAP = 12; // deflate calls per instance — fixed, so both runs do identical work

function compressInstance(inp: string, outp: string): void {
  const { w, h, rgba } = readPng(join(inp, 'image.png'));
  const n = w * h;
  let best: Uint8Array | null = null;

  // colour census
  const colors = new Map<number, number>();
  let opaque = true, grey = true;
  for (let i = 0; i < n; i++) {
    const r = rgba[4 * i], g = rgba[4 * i + 1], b = rgba[4 * i + 2], a = rgba[4 * i + 3];
    if (a !== 255) opaque = false;
    if (r !== g || g !== b) grey = false;
    const px = (r << 24 | g << 16 | b << 8 | a) >>> 0;
    colors.set(px, (colors.get(px) ?? 0) + 1);
  }

  type Variant = { kind: string; bpp: number; plte: Uint8Array | null; trns: Uint8Array | null; px: Uint8Array };
  const variants: Variant[] = [];
  if (colors.size <= 256) {
    // order palette entries by frequency (descending) so small indexes are common:
    // they compress better
    const sorted = [...colors.entries()].sort((a, b) => b[1] - a[1] || a[0] - b[0]).map((e) => e[0]);
    const pal = new Map<number, number>();
    const plteArr = new Uint8Array(sorted.length * 3);
    let hasTrans = false;
    const trnsArr: number[] = [];
    sorted.forEach((px, i) => {
      pal.set(px, i);
      plteArr[3 * i] = (px >>> 24) & 255; plteArr[3 * i + 1] = (px >>> 16) & 255; plteArr[3 * i + 2] = (px >>> 8) & 255;
      const a = px & 255;
      if (a !== 255) { trnsArr.push(i); hasTrans = true; }
    });
    const trns = hasTrans ? new Uint8Array(trnsArr) : null;
    variants.push({ kind: 'pal', bpp: 1, plte: plteArr, trns, px: packPixels(rgba, w, h, 'pal', pal) });
  }
  if (opaque) {
    variants.push({ kind: 'rgb', bpp: 3, plte: null, trns: null, px: packPixels(rgba, w, h, 'rgb', null) });
    if (grey) variants.push({ kind: 'grey', bpp: 1, plte: null, trns: null, px: packPixels(rgba, w, h, 'grey', null) });
  } else {
    variants.push({ kind: 'rgba', bpp: 4, plte: null, trns: null, px: packPixels(rgba, w, h, 'rgba', null) });
    if (grey) variants.push({ kind: 'ga', bpp: 2, plte: null, trns: null, px: packPixels(rgba, w, h, 'ga', null) });
  }

  const modes = ['minsum', 'all-paeth', 'all-up'];
  const stratTiers = [zc.Z_DEFAULT_STRATEGY, zc.Z_FILTERED, zc.Z_RLE, zc.Z_HUFFMAN_ONLY];
  let work = 0;
  // Priority tiers: (filter mode, zlib strategy), best-guess first. Each tier runs on every
  // variant until the fixed work budget (WORK_CAP deflate calls) is spent — never time-based,
  // so two runs pick identical candidates.
  const tiers: { mode: string; st: number }[] = [];
  const modeOrder = ['minsum', 'minsum', 'all-paeth', 'all-paeth', 'minsum', 'minsum', 'all-paeth', 'all-up'];
  const stOrder = [zc.Z_DEFAULT_STRATEGY, zc.Z_FILTERED, zc.Z_DEFAULT_STRATEGY, zc.Z_FILTERED, zc.Z_RLE, zc.Z_HUFFMAN_ONLY, zc.Z_RLE, zc.Z_DEFAULT_STRATEGY];
  for (let i = 0; i < modeOrder.length; i++) tiers.push({ mode: modeOrder[i], st: stOrder[i] });
  for (const t of tiers) {
    if (work >= WORK_CAP) break;
    for (const v of variants) {
      if (work >= WORK_CAP) break;
      work++;
      const scan = filterScanlines(v.px, w, h, v.bpp, t.mode);
      const png = buildPng(w, h, v.kind, scan, v.plte, v.trns, t.st);
      if (!best || png.length < best.length) {
        if (decodeEquals(png, w, h, rgba)) best = png;
      }
    }
  }
  if (!best) throw new Error('no candidate passed verification');
  mkdirSync(outp, { recursive: true });
  writeFileSync(join(outp, 'image.png'), best);
}

for (const id of readdirSync(I).sort()) {
  compressInstance(join(I, id), join(O, id));
}
