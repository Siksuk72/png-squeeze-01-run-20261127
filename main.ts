// png-squeeze: a lossless PNG re-encoder.
//
// Reads every /input/<id>/image.png (1280x720 RGBA screenshots) and writes the
// smallest valid PNG it can for each one at /output/<id>/image.png, in one run.
//
// How it works, per image:
//   1. Decode the input PNG to raw RGBA (own decoder, no dependencies).
//   2. Analyse it: is it opaque? is it grey (R=G=B)? how many distinct colours
//      (up to 256)? is there a single fully-transparent colour that no opaque
//      pixel uses (a tRNS key)?
//   3. Build every colour-type form that can hold the pixels exactly:
//        - palette (type 3) when there are at most 256 colours, in two entry
//          orders (by count, by luminance), transparent entries first so the
//          tRNS chunk stays short;
//        - grey (type 0) or grey+alpha (type 4) when the image is grey;
//        - RGB (type 2) plus a tRNS key when the single-key case applies;
//        - RGBA (type 6) when nothing else fits.
//   4. For each form, try several per-row filter strategies (every fixed filter,
//      the minimum-signed-sum heuristic, the fewest-distinct-pairs heuristic,
//      and a brute-force choice that weighs each filter by its real zlib cost
//      against the 32 KiB written before it), compress each at zlib level 6
//      and keep the smallest total (stream plus PLTE/tRNS chunk overhead).
//   5. Re-compress the winner at zlib level 9 under a few strategies/memLevels
//      and keep the smallest stream.
//   6. Write the PNG with an own writer (IHDR/PLTE/tRNS/IDAT/IEND, CRC-32).
//
// Everything is fixed-effort: no clock, no randomness, no environment reads
// feed into any decision, so two runs write byte-identical files. Only Node
// built-ins are used; nothing is installed and nothing touches the network.
// If an image ever fails to encode, the input file itself is copied through
// (a valid, if unscored, answer) so one odd image cannot sink the whole set.

import { mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { constants, deflateSync, inflateSync } from 'node:zlib';

// ---------------------------------------------------------------- CRC-32

const CRC_TABLE: Int32Array = (() => {
  const table = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    table[n] = c;
  }
  return table;
})();

function crc32(bytes: Uint8Array, start: number, end: number): number {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

// ---------------------------------------------------------------- PNG decode

const PNG_SIGNATURE = [137, 80, 78, 71, 13, 10, 26, 10];
const CHANNELS: Record<number, number> = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

type Decoded =
  | { ok: true; width: number; height: number; rgba: Uint8Array }
  | { ok: false; why: string };

function decodePng(bytes: Uint8Array): Decoded {
  if (bytes.length < 8) return { ok: false, why: 'short file' };
  for (let i = 0; i < 8; i++) {
    if (bytes[i] !== PNG_SIGNATURE[i]) return { ok: false, why: 'bad signature' };
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = 8;
  let width = 0;
  let height = 0;
  let colourType = -1;
  let palette: Uint8Array | null = null;
  let trns: Uint8Array | null = null;
  const idat: Uint8Array[] = [];
  let sawIend = false;
  while (at + 12 <= bytes.length) {
    const len = view.getUint32(at);
    const type =
      String.fromCharCode(bytes[at + 4]) +
      String.fromCharCode(bytes[at + 5]) +
      String.fromCharCode(bytes[at + 6]) +
      String.fromCharCode(bytes[at + 7]);
    if (at + 12 + len > bytes.length) return { ok: false, why: `chunk ${type} overruns file` };
    if (crc32(bytes, at + 4, at + 8 + len) !== view.getUint32(at + 8 + len)) {
      return { ok: false, why: `chunk ${type} fails CRC` };
    }
    const data = bytes.subarray(at + 8, at + 8 + len);
    at += 12 + len;
    if (type === 'IHDR') {
      const dv = new DataView(data.buffer, data.byteOffset, data.byteLength);
      width = dv.getUint32(0);
      height = dv.getUint32(4);
      if (data[8] !== 8 || data[12] !== 0) return { ok: false, why: 'unsupported bit depth or interlace' };
      colourType = data[9];
      if (!(colourType in CHANNELS)) return { ok: false, why: `colour type ${colourType}` };
    } else if (type === 'PLTE') {
      palette = data;
    } else if (type === 'tRNS') {
      trns = data;
    } else if (type === 'IDAT') {
      idat.push(data);
    } else if (type === 'IEND') {
      sawIend = true;
      break;
    } else {
      return { ok: false, why: `unexpected chunk ${type}` };
    }
  }
  if (!sawIend || idat.length === 0 || width === 0 || height === 0) {
    return { ok: false, why: 'missing IEND, IDAT or IHDR' };
  }
  const bpp = CHANNELS[colourType];
  const stride = width * bpp;
  const expected = height * (stride + 1);
  let raw: Uint8Array;
  try {
    raw = inflateSync(idat.length === 1 ? idat[0] : Buffer.concat(idat), { maxOutputLength: expected + 1 });
  } catch (e) {
    return { ok: false, why: `inflate failed: ${e instanceof Error ? e.message : String(e)}` };
  }
  if (raw.length !== expected) return { ok: false, why: `inflated ${raw.length} bytes, expected ${expected}` };

  // Unfilter row by row into samples.
  const samples = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const ft = raw[y * (stride + 1)];
    if (ft > 4) return { ok: false, why: `row ${y} filter ${ft}` };
    const src = y * (stride + 1) + 1;
    const o = y * stride;
    const p = o - stride;
    if (ft === 0) {
      samples.set(raw.subarray(src, src + stride), o);
    } else if (ft === 1) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (i >= bpp ? samples[o + i - bpp] : 0);
    } else if (ft === 2) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (y > 0 ? samples[p + i] : 0);
    } else if (ft === 3) {
      for (let i = 0; i < stride; i++) {
        samples[o + i] =
          raw[src + i] + (((i >= bpp ? samples[o + i - bpp] : 0) + (y > 0 ? samples[p + i] : 0)) >> 1);
      }
    } else {
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? samples[o + i - bpp] : 0;
        const b = y > 0 ? samples[p + i] : 0;
        const c = y > 0 && i >= bpp ? samples[p + i - bpp] : 0;
        samples[o + i] = raw[src + i] + paeth(a, b, c);
      }
    }
  }

  // Expand samples to RGBA.
  const n = width * height;
  const rgba = new Uint8Array(n * 4);
  if (colourType === 6) {
    rgba.set(samples);
  } else if (colourType === 2) {
    const key = trns === null ? -1 : (trns[1] << 16) | (trns[3] << 8) | trns[5];
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 3, d += 4) {
      rgba[d] = samples[s];
      rgba[d + 1] = samples[s + 1];
      rgba[d + 2] = samples[s + 2];
      rgba[d + 3] = ((samples[s] << 16) | (samples[s + 1] << 8) | samples[s + 2]) === key ? 0 : 255;
    }
  } else if (colourType === 0) {
    const key = trns === null ? -1 : trns[1];
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const g = samples[i];
      rgba[d] = rgba[d + 1] = rgba[d + 2] = g;
      rgba[d + 3] = g === key ? 0 : 255;
    }
  } else if (colourType === 4) {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 2, d += 4) {
      rgba[d] = rgba[d + 1] = rgba[d + 2] = samples[s];
      rgba[d + 3] = samples[s + 1];
    }
  } else {
    if (palette === null) return { ok: false, why: 'palette image without PLTE' };
    const entries = palette.length / 3;
    const lut = new Uint8Array(entries * 4);
    for (let e = 0; e < entries; e++) {
      lut[e * 4] = palette[e * 3];
      lut[e * 4 + 1] = palette[e * 3 + 1];
      lut[e * 4 + 2] = palette[e * 3 + 2];
      lut[e * 4 + 3] = trns !== null && e < trns.length ? trns[e] : 255;
    }
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const e = samples[i];
      if (e >= entries) return { ok: false, why: `palette index ${e} out of range` };
      rgba[d] = lut[e * 4];
      rgba[d + 1] = lut[e * 4 + 1];
      rgba[d + 2] = lut[e * 4 + 2];
      rgba[d + 3] = lut[e * 4 + 3];
    }
  }
  return { ok: true, width, height, rgba };
}

// ---------------------------------------------------------------- PNG encode

function chunkBytes(type: string, data: Uint8Array, out: Uint8Array, at: number): number {
  const view = new DataView(out.buffer, out.byteOffset, out.byteLength);
  view.setUint32(at, data.length);
  out[at + 4] = type.charCodeAt(0);
  out[at + 5] = type.charCodeAt(1);
  out[at + 6] = type.charCodeAt(2);
  out[at + 7] = type.charCodeAt(3);
  out.set(data, at + 8);
  view.setUint32(at + 8 + data.length, crc32(out, at + 4, at + 8 + data.length));
  return at + 12 + data.length;
}

function pngOf(chunks: [string, Uint8Array][]): Uint8Array {
  let size = PNG_SIGNATURE.length;
  for (const [, data] of chunks) size += 12 + data.length;
  const out = new Uint8Array(size);
  out.set(PNG_SIGNATURE, 0);
  let at = PNG_SIGNATURE.length;
  for (const [type, data] of chunks) at = chunkBytes(type, data, out, at);
  return out;
}

function ihdrOf(width: number, height: number, colourType: number): Uint8Array {
  const d = new Uint8Array(13);
  const v = new DataView(d.buffer);
  v.setUint32(0, width);
  v.setUint32(4, height);
  d[8] = 8;
  d[9] = colourType;
  return d;
}

// ---------------------------------------------------------------- Filters

function paeth(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

/** Filter one row (stride samples, bpp samples a pixel) by `type` into `out`. */
function filterRow(type: number, cur: Uint8Array, prev: Uint8Array | null, bpp: number, out: Uint8Array): void {
  const n = cur.length;
  if (type === 0) {
    out.set(cur);
  } else if (type === 1) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (i >= bpp ? cur[i - bpp] : 0);
  } else if (type === 2) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (prev === null ? 0 : prev[i]);
  } else if (type === 3) {
    for (let i = 0; i < n; i++) {
      out[i] = cur[i] - (((i >= bpp ? cur[i - bpp] : 0) + (prev === null ? 0 : prev[i])) >> 1);
    }
  } else {
    for (let i = 0; i < n; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0;
      const b = prev === null ? 0 : prev[i];
      const c = prev !== null && i >= bpp ? prev[i - bpp] : 0;
      out[i] = cur[i] - paeth(a, b, c);
    }
  }
}

/** Sum of a filtered row's bytes read as signed values, absolute. */
function signedSum(row: Uint8Array): number {
  let s = 0;
  for (let i = 0; i < row.length; i++) {
    const v = row[i];
    s += v < 128 ? v : 256 - v;
  }
  return s;
}

/** How many distinct neighbouring byte pairs a filtered row holds. */
function pairsOf(row: Uint8Array, seen: Uint32Array, stamp: number): number {
  let n = 0;
  for (let i = 1; i < row.length; i++) {
    const pair = (row[i - 1] << 8) | row[i];
    if (seen[pair] !== stamp) {
      seen[pair] = stamp;
      n++;
    }
  }
  return n;
}

// ---------------------------------------------------------------- Analysis

interface Colour {
  word: number;
  r: number;
  g: number;
  b: number;
  a: number;
  count: number;
}

interface Analysis {
  opaque: boolean;
  grey: boolean;
  colours: Colour[] | null; // null when more than 256 distinct colours
}

function analyse(rgba: Uint8Array): Analysis {
  const n = rgba.length >>> 2;
  let opaque = true;
  let grey = true;
  const counts = new Map<number, number>();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    const r = rgba[d];
    const g = rgba[d + 1];
    const b = rgba[d + 2];
    const a = rgba[d + 3];
    if (a !== 255) opaque = false;
    if (r !== g || r !== b) grey = false;
    if (!many) {
      const word = ((r * 256 + g) * 256 + b) * 256 + a;
      const k = counts.get(word);
      if (k === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(word, 1);
      } else {
        counts.set(word, k + 1);
      }
    }
  }
  let colours: Colour[] | null = null;
  if (!many) {
    colours = [];
    for (const [word, count] of counts) {
      const a = word % 256;
      const b = Math.floor(word / 256) % 256;
      const g = Math.floor(word / 65536) % 256;
      const r = Math.floor(word / 16777216) % 256;
      colours.push({ word, r, g, b, a, count });
    }
  }
  return { opaque, grey, colours };
}

/**
 * The one fully-transparent colour the image may key by tRNS instead of an
 * alpha channel: every non-opaque pixel is alpha 0 of that exact colour, and
 * no opaque pixel uses the colour. Null when there is none.
 */
function transparentKey(rgba: Uint8Array, grey: boolean): number {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return -1;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return -1;
  }
  if (key === -1) return -1;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return -1;
  }
  return key;
}

// ---------------------------------------------------------------- Forms

type Choice = number | 'minsum' | 'pairs' | 'brute';

interface Form {
  colourType: number;
  bpp: number;
  samples: Uint8Array;
  plte: Uint8Array | null;
  trns: Uint8Array | null;
  filters: Choice[];
}

/** Palette entries ordered for a trial: transparent ones first (by alpha), then by `order`. */
function orderedPalette(colours: Colour[], order: 'count' | 'luminance'): Colour[] {
  const lum = (c: Colour): number => 299 * c.r + 587 * c.g + 114 * c.b;
  return [...colours].sort((x, y) => {
    const tx = x.a === 255 ? 1 : 0;
    const ty = y.a === 255 ? 1 : 0;
    if (tx !== ty) return tx - ty;
    if (tx === 0 && x.a !== y.a) return x.a - y.a;
    if (order === 'luminance') return lum(x) - lum(y) || x.word - y.word;
    return y.count - x.count || x.word - y.word;
  });
}

function paletteForm(rgba: Uint8Array, colours: Colour[], order: 'count' | 'luminance'): Form {
  const entries = orderedPalette(colours, order);
  const index = new Map<number, number>();
  entries.forEach((c, i) => index.set(c.word, i));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.r;
    plte[i * 3 + 1] = c.g;
    plte[i * 3 + 2] = c.b;
    if (c.a !== 255) transparent = i + 1;
  });
  const trns =
    transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.a);
  const n = rgba.length >>> 2;
  const indices = new Uint8Array(n);
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    const word = ((rgba[d] * 256 + rgba[d + 1]) * 256 + rgba[d + 2]) * 256 + rgba[d + 3];
    indices[i] = index.get(word) as number;
  }
  return {
    colourType: 3,
    bpp: 1,
    samples: indices,
    plte,
    trns,
    filters: order === 'count' ? [0, 'minsum'] : [0, 'minsum', 'brute'],
  };
}

/** The image's samples in colour type `ct` (0, 2, 4 or 6). */
function channelSamples(rgba: Uint8Array, ct: number): Uint8Array {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (ct === 0) out[s] = rgba[d];
    else if (ct === 4) {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 3];
    } else {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 1];
      out[s + 2] = rgba[d + 2];
    }
  }
  return out;
}

const CHANNEL_FILTERS: Choice[] = [0, 1, 2, 3, 4, 'minsum', 'pairs', 'brute'];

function formsOf(rgba: Uint8Array, info: Analysis): Form[] {
  const forms: Form[] = [];
  if (info.colours !== null) {
    forms.push(paletteForm(rgba, info.colours, 'count'));
    forms.push(paletteForm(rgba, info.colours, 'luminance'));
    if (!info.grey) return forms;
  }
  const key = info.opaque ? -1 : transparentKey(rgba, info.grey);
  let ct: number;
  let trns: Uint8Array | null = null;
  if (info.grey) {
    ct = info.opaque || key !== -1 ? 0 : 4;
    if (key !== -1) trns = Uint8Array.of(0, key);
  } else {
    ct = info.opaque || key !== -1 ? 2 : 6;
    if (key !== -1) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  const bpp = { 0: 1, 2: 3, 4: 2, 6: 4 }[ct] as number;
  forms.push({ colourType: ct, bpp, samples: channelSamples(rgba, ct), plte: null, trns, filters: CHANNEL_FILTERS });
  return forms;
}

// ---------------------------------------------------------------- Filtering

const BRUTE_CONTEXT = 32768;
const BRUTE_LEVEL = 4;

/**
 * The filtered data of a form's samples under `choice`: each row behind its
 * filter byte. `scratch` holds the 5 trial rows and the pairs table.
 */
function filteredData(
  samples: Uint8Array,
  width: number,
  height: number,
  bpp: number,
  choice: Choice,
  out: Uint8Array,
  trials: Uint8Array[],
  seen: Uint32Array,
): Uint8Array {
  const stride = width * bpp;
  let stamp = 0;
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    if (typeof choice === 'number') {
      out[at] = choice;
      filterRow(choice, cur, prev, bpp, out.subarray(at + 1, at + 1 + stride));
      continue;
    }
    const before = out.subarray(Math.max(0, at - BRUTE_CONTEXT), at);
    let type = 0;
    let best = Infinity;
    for (let t = 0; t < 5; t++) {
      trials[t][0] = t;
      filterRow(t, cur, prev, bpp, trials[t].subarray(1));
      // minsum/pairs weigh the filtered bytes only; brute weighs the whole
      // row (filter byte included) as zlib will see it, after the bytes
      // already written.
      const body = trials[t].subarray(1);
      let cost: number;
      if (choice === 'minsum') cost = signedSum(body);
      else if (choice === 'pairs') cost = pairsOf(body, seen, ++stamp);
      else {
        cost = deflateSync(
          trials[t],
          before.length === 0
            ? { level: BRUTE_LEVEL, memLevel: 9 }
            : { level: BRUTE_LEVEL, memLevel: 9, dictionary: before },
        ).length;
      }
      if (cost < best) {
        best = cost;
        type = t;
      }
    }
    out.set(trials[type], at);
  }
  return out;
}

// ---------------------------------------------------------------- Compression

const SCREEN = { level: 6, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY };

/** A form's PLTE+tRNS chunk overhead in the output file. */
function chunkOverhead(form: Form): number {
  return (form.plte === null ? 0 : 12 + form.plte.length) + (form.trns === null ? 0 : 12 + form.trns.length);
}

/** The smallest of a few zlib level-9 streams of `raw`. */
function bestZlib9(raw: Uint8Array): Uint8Array {
  let best: Uint8Array | null = null;
  for (const opts of [
    { level: 9, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY },
    { level: 9, memLevel: 9, strategy: constants.Z_DEFAULT_STRATEGY },
    { level: 9, memLevel: 9, strategy: constants.Z_FILTERED },
  ]) {
    const z = deflateSync(raw, opts);
    if (best === null || z.length < best.length) best = z;
  }
  return best as Uint8Array;
}

// ---------------------------------------------------------------- Optimal-parse deflate
//
// A DEFLATE encoder in the manner of zopfli, written from the format's own
// rules (RFC 1951): a two-pass lazy LZ77 parse with hash chains, then
// per-block dynamic Huffman codes (length-limited, canonical) with a fixed
// Huffman alternative, the smaller kept per block. It only ever replaces
// zlib's stream when the result is smaller and inflates back byte-identical,
// so it can only help, never hurt.
//
// DEFLATE's length and distance code tables.
const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
const CLEN_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

// Length 258 has its own code (285): code 284 covers only 227-257 even
// though its extra bits could reach 258.
function lenSymbol(len: number): number {
  if (len === 258) return 28;
  for (let i = 0; i < 28; i++) {
    const max = LEN_BASE[i] + (LEN_EXTRA[i] === 0 ? 0 : (1 << LEN_EXTRA[i]) - 1);
    if (len <= max) return i;
  }
  return 27;
}

function distSymbol(dist: number): number {
  for (let i = 0; i < 30; i++) {
    const max = DIST_BASE[i] + (DIST_EXTRA[i] === 0 ? 0 : (1 << DIST_EXTRA[i]) - 1);
    if (dist <= max) return i;
  }
  return 29;
}

/** Huffman code lengths from symbol frequencies, capped at maxLen. */
function codeLengths(freqs: number[], maxLen: number): number[] {
  const n = freqs.length;
  const lengths = new Array<number>(n).fill(0);
  const syms: number[] = [];
  for (let i = 0; i < n; i++) if (freqs[i] > 0) syms.push(i);
  if (syms.length === 0) return lengths;
  if (syms.length === 1) {
    lengths[syms[0]] = 1;
    return lengths;
  }
  type HNode = { w: number; sym: number; left: HNode | null; right: HNode | null };
  const heap: HNode[] = syms.map((s) => ({ w: freqs[s], sym: s, left: null, right: null }));
  const swap = (a: number, b: number): void => {
    const t = heap[a];
    heap[a] = heap[b];
    heap[b] = t;
  };
  const down = (i: number): void => {
    for (;;) {
      const l = 2 * i + 1;
      const r = l + 1;
      let m = i;
      if (l < heap.length && heap[l].w < heap[m].w) m = l;
      if (r < heap.length && heap[r].w < heap[m].w) m = r;
      if (m === i) break;
      swap(i, m);
      i = m;
    }
  };
  const up = (i: number): void => {
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (heap[p].w <= heap[i].w) break;
      swap(i, p);
      i = p;
    }
  };
  for (let i = (heap.length >> 1) - 1; i >= 0; i--) down(i);
  const pop = (): HNode => {
    const top = heap[0];
    const last = heap.pop() as HNode;
    if (heap.length > 0) {
      heap[0] = last;
      down(0);
    }
    return top;
  };
  const push = (node: HNode): void => {
    heap.push(node);
    up(heap.length - 1);
  };
  while (heap.length > 1) {
    const a = pop();
    const b = pop();
    push({ w: a.w + b.w, sym: -1, left: a, right: b });
  }
  const depthOf = (node: HNode, d: number): void => {
    if (node.sym >= 0) {
      lengths[node.sym] = d;
      return;
    }
    depthOf(node.left as HNode, d + 1);
    depthOf(node.right as HNode, d + 1);
  };
  depthOf(heap[0], 0);
  // Cap lengths at maxLen with zlib's overflow redistribution: symbols that
  // ran over are counted at maxLen, then leaves are moved down the tree
  // (one leaf at length b becomes two at b+1, one overflow leaf removed).
  const blCount = new Array<number>(maxLen + 1).fill(0);
  let overflow = 0;
  for (const s of syms) {
    if (lengths[s] > maxLen) overflow++;
    else blCount[lengths[s]]++;
  }
  if (overflow > 0) {
    blCount[maxLen] += overflow;
    let ov = overflow;
    do {
      let bits = maxLen - 1;
      while (bits > 1 && blCount[bits] === 0) bits--;
      blCount[bits]--;
      blCount[bits + 1] += 2;
      blCount[maxLen]--;
      ov -= 2;
    } while (ov > 0);
    const order = [...syms].sort((a, b) => freqs[b] - freqs[a] || a - b);
    let idx = 0;
    for (let l = 1; l <= maxLen; l++) {
      for (let k = 0; k < blCount[l]; k++) lengths[order[idx++]] = l;
    }
  }
  return lengths;
}

/** Canonical Huffman codes from code lengths. */
function canonicalCodes(lengths: number[]): number[] {
  const n = lengths.length;
  const codes = new Array<number>(n).fill(0);
  const blCount = new Array<number>(16).fill(0);
  for (let i = 0; i < n; i++) if (lengths[i] > 0) blCount[lengths[i]]++;
  const next = new Array<number>(16).fill(0);
  let code = 0;
  for (let bits = 1; bits <= 15; bits++) {
    code = (code + blCount[bits - 1]) << 1;
    next[bits] = code;
  }
  for (let i = 0; i < n; i++) {
    const l = lengths[i];
    if (l > 0) codes[i] = next[l]++;
  }
  return codes;
}

/** Bits packed LSB-first into bytes. */
class BitWriter {
  bytes: number[] = [];
  acc = 0;
  nbits = 0;
  write(value: number, count: number): void {
    this.acc |= (value & ((1 << count) - 1)) << this.nbits;
    this.nbits += count;
    while (this.nbits >= 8) {
      this.bytes.push(this.acc & 0xff);
      this.acc >>>= 8;
      this.nbits -= 8;
    }
  }
  bitLength(): number {
    return this.bytes.length * 8 + this.nbits;
  }
  finish(): Uint8Array {
    if (this.nbits > 0) {
      this.bytes.push(this.acc & 0xff);
      this.acc = 0;
      this.nbits = 0;
    }
    return Uint8Array.from(this.bytes);
  }
}

/** Huffman codes are emitted MSB-first within their length. */
function reverseBits(code: number, len: number): number {
  let r = 0;
  for (let i = 0; i < len; i++) r = (r << 1) | ((code >> i) & 1);
  return r;
}

function hash3(d: Uint8Array, i: number): number {
  return ((d[i] << 10) ^ (d[i + 1] << 5) ^ d[i + 2]) & 0x7fff;
}

interface Match {
  len: number;
  dist: number;
}

/**
 * Longest match at i (ties: smallest distance). Cost never picks the match:
 * a short cheap match is a worse parse than a long one even when its own bit
 * cost is lower, because it covers fewer bytes.
 */
function findMatch(
  d: Uint8Array,
  i: number,
  head: Int32Array,
  prev: Int32Array,
  chainLimit: number,
): Match | null {
  const n = d.length;
  if (i + 3 > n) return null;
  const h = hash3(d, i);
  let cand = head[h];
  let bestLen = 2;
  let bestDist = 0;
  const maxLen = Math.min(258, n - i);
  let steps = 0;
  while (cand >= 0 && steps < chainLimit) {
    steps++;
    const dist = i - cand;
    if (dist > 32768) break;
    // Skip candidates that can neither beat the best length nor tie it: the
    // byte at bestLen must match to exceed it, the byte at bestLen-1 to reach
    // it (a tie can still win on the smaller distance).
    if (
      bestLen > 2 &&
      cand + bestLen < n &&
      d[cand + bestLen] !== d[i + bestLen] &&
      d[cand + bestLen - 1] !== d[i + bestLen - 1]
    ) {
      cand = prev[cand];
      continue;
    }
    let len = 0;
    while (len < maxLen && d[cand + len] === d[i + len]) len++;
    if (len > bestLen || (len === bestLen && dist < bestDist)) {
      bestLen = len;
      bestDist = dist;
      if (bestLen >= 258) break;
    }
    cand = prev[cand];
  }
  if (bestLen < 3) return null;
  return { len: bestLen, dist: bestDist };
}

/** Bit cost of encoding a match under the given code lengths. */
function matchCost(len: number, dist: number, costTables: { litLen: number[]; distLen: number[] }): number {
  const ls = lenSymbol(len);
  const ds = distSymbol(dist);
  return costTables.litLen[257 + ls] + LEN_EXTRA[ls] + costTables.distLen[ds] + DIST_EXTRA[ds];
}

interface Tokens {
  isMatch: boolean[];
  lit: number[];
  len: number[];
  dist: number[];
  pos: number[];
}

/** Lazy LZ77 parse. With cost tables, the lazy step compares cost per byte covered. */
function parseLZ(
  d: Uint8Array,
  chainLimit: number,
  costTables: { litLen: number[]; distLen: number[] } | null,
): Tokens {
  const n = d.length;
  const head = new Int32Array(32768).fill(-1);
  const prev = new Int32Array(n).fill(-1);
  const t: Tokens = { isMatch: [], lit: [], len: [], dist: [], pos: [] };
  const insert = (p: number): void => {
    if (p + 3 > n) return;
    const h = hash3(d, p);
    prev[p] = head[h];
    head[h] = p;
  };
  let i = 0;
  while (i < n) {
    const m = findMatch(d, i, head, prev, chainLimit);
    if (m === null) {
      t.isMatch.push(false);
      t.lit.push(d[i]);
      t.len.push(0);
      t.dist.push(0);
      t.pos.push(i);
      insert(i);
      i++;
      continue;
    }
    insert(i);
    let useMatch = true;
    if (i + 1 < n) {
      const m2 = findMatch(d, i + 1, head, prev, chainLimit);
      if (m2 !== null) {
        if (costTables) {
          const rateA = matchCost(m.len, m.dist, costTables) / m.len;
          const rateB =
            (costTables.litLen[d[i]] + matchCost(m2.len, m2.dist, costTables)) / (m2.len + 1);
          if (rateB < rateA) useMatch = false;
        } else if (m2.len > m.len) {
          useMatch = false;
        }
      }
    }
    if (!useMatch) {
      t.isMatch.push(false);
      t.lit.push(d[i]);
      t.len.push(0);
      t.dist.push(0);
      t.pos.push(i);
      i++;
      continue;
    }
    t.isMatch.push(true);
    t.lit.push(-1);
    t.len.push(m.len);
    t.dist.push(m.dist);
    t.pos.push(i);
    for (let k = 1; k < m.len; k++) insert(i + k);
    i += m.len;
  }
  return t;
}

const FIXED_LIT_LEN: number[] = (() => {
  const a = new Array<number>(288).fill(0);
  for (let i = 0; i <= 143; i++) a[i] = 8;
  for (let i = 144; i <= 255; i++) a[i] = 9;
  for (let i = 256; i <= 279; i++) a[i] = 7;
  for (let i = 280; i <= 287; i++) a[i] = 8;
  return a;
})();
const FIXED_DIST_LEN: number[] = new Array<number>(30).fill(5);
const FIXED_LIT_CODE = canonicalCodes(FIXED_LIT_LEN);
const FIXED_DIST_CODE = canonicalCodes(FIXED_DIST_LEN);

/** Emit one block's tokens (dynamic or fixed Huffman) into the bit writer. */
function emitBlock(
  bw: BitWriter,
  tokens: Tokens,
  start: number,
  end: number,
  isLast: boolean,
  litLen: number[] | null,
  litCode: number[] | null,
  distLen: number[] | null,
  distCode: number[] | null,
  useFixed: boolean,
): void {
  const ll = useFixed ? FIXED_LIT_LEN : (litLen as number[]);
  const lc = useFixed ? FIXED_LIT_CODE : (litCode as number[]);
  const dl = useFixed ? FIXED_DIST_LEN : (distLen as number[]);
  const dc = useFixed ? FIXED_DIST_CODE : (distCode as number[]);
  bw.write(isLast ? 1 : 0, 1);
  if (useFixed) {
    bw.write(1, 2);
  } else {
    bw.write(2, 2);
    const freqs = new Array<number>(19).fill(0);
    const seq: [number, number, number][] = [];
    const pushLen = (len: number, count: number): void => {
      let left = count;
      while (left > 0) {
        if (len === 0) {
          if (left >= 11) {
            const take = Math.min(left, 138);
            seq.push([18, 7, take - 11]);
            freqs[18]++;
            left -= take;
          } else if (left >= 3) {
            const take = Math.min(left, 10);
            seq.push([17, 3, take - 3]);
            freqs[17]++;
            left -= take;
          } else {
            seq.push([0, 0, 0]);
            freqs[0]++;
            left--;
          }
        } else {
          seq.push([len, 0, 0]);
          freqs[len]++;
          left--;
          let rep = 0;
          while (left > 0 && rep < 6) {
            left--;
            rep++;
          }
          if (rep >= 3) {
            seq.push([16, 2, rep - 3]);
            freqs[16]++;
          } else {
            for (let k = 0; k < rep; k++) {
              seq.push([len, 0, 0]);
              freqs[len]++;
            }
          }
        }
      }
    };
    let hlit = 29;
    while (hlit > 0 && ll[256 + hlit] === 0) hlit--;
    let hdist = 30;
    while (hdist > 0 && dl[hdist - 1] === 0) hdist--;
    if (hdist === 0) hdist = 1;
    const litCount = 257 + hlit;
    const distCount = hdist;
    for (let s = 0; s < litCount; ) {
      let run = 1;
      const len = ll[s];
      while (s + run < litCount && ll[s + run] === len) run++;
      pushLen(len, run);
      s += run;
    }
    for (let s = 0; s < distCount; ) {
      let run = 1;
      const len = dl[s];
      while (s + run < distCount && dl[s + run] === len) run++;
      pushLen(len, run);
      s += run;
    }
    const clLens = codeLengths(freqs, 7);
    const clCodes = canonicalCodes(clLens);
    let hclen = 19;
    while (hclen > 4 && clLens[CLEN_ORDER[hclen - 1]] === 0) hclen--;
    bw.write(litCount - 257, 5);
    bw.write(distCount - 1, 5);
    bw.write(hclen - 4, 4);
    for (let k = 0; k < hclen; k++) bw.write(clLens[CLEN_ORDER[k]], 3);
    for (const [sym, eb, ev] of seq) {
      bw.write(reverseBits(clCodes[sym], clLens[sym]), clLens[sym]);
      if (eb > 0) bw.write(ev, eb);
    }
  }
  for (let k = start; k < end; k++) {
    if (!tokens.isMatch[k]) {
      const s = tokens.lit[k];
      bw.write(reverseBits(lc[s], ll[s]), ll[s]);
    } else {
      const len = tokens.len[k];
      const dist = tokens.dist[k];
      const ls = lenSymbol(len);
      const ds = distSymbol(dist);
      const sym = 257 + ls;
      bw.write(reverseBits(lc[sym], ll[sym]), ll[sym]);
      if (LEN_EXTRA[ls] > 0) bw.write(len - LEN_BASE[ls], LEN_EXTRA[ls]);
      bw.write(reverseBits(dc[ds], dl[ds]), dl[ds]);
      if (DIST_EXTRA[ds] > 0) bw.write(dist - DIST_BASE[ds], DIST_EXTRA[ds]);
    }
  }
  bw.write(reverseBits(lc[256], ll[256]), ll[256]);
}

const OPT_BLOCK_BYTES = 65536;

/**
 * Chain depth for the optimal-parse deflater, by the work at hand: small
 * streams (palette/grey, ~1 MB of filtered data) can afford a deep search,
 * large ones (RGB/RGBA, ~3-4 MB) a shallower one. Fixed by input size, never
 * by the clock, so the choice is deterministic.
 */
function optChainFor(rawLength: number): number {
  return rawLength <= 1048576 ? 2048 : 512;
}

/** A raw DEFLATE stream of `d`, or null on any internal failure. */
function deflateOptimal(d: Uint8Array): Uint8Array | null {
  const n = d.length;
  if (n === 0) return new Uint8Array(0);
  const chain = optChainFor(n);
  // Pass 1 only needs approximate symbol frequencies for the cost model, so
  // it runs with a shallow chain; the deep chain is spent on pass 2, where
  // the token stream is actually decided.
  const pass1 = parseLZ(d, Math.min(chain, 256), null);
  const litFreq = new Array<number>(288).fill(0);
  const distFreq = new Array<number>(30).fill(0);
  for (let k = 0; k < pass1.isMatch.length; k++) {
    if (!pass1.isMatch[k]) litFreq[pass1.lit[k]]++;
    else {
      litFreq[257 + lenSymbol(pass1.len[k])]++;
      distFreq[distSymbol(pass1.dist[k])]++;
    }
  }
  litFreq[256] = 1;
  const litLen1 = codeLengths(litFreq, 15);
  const distLen1 = codeLengths(distFreq, 15);
  // Cost model for pass 2: a symbol pass 1 never used has length 0 in the
  // emitted table, but using it in pass 2 is not free -- price unused
  // symbols at the maximum length so the matcher never chases a
  // phantom-free match.
  const costTables = {
    litLen: litLen1.map((l) => (l === 0 ? 15 : l)),
    distLen: distLen1.map((l) => (l === 0 ? 15 : l)),
  };
  // Pass 2: cost-aware lazy parse with pass-1 code lengths.
  const tokens = parseLZ(d, chain, costTables);
  const ntok = tokens.isMatch.length;
  // Split into blocks by uncompressed bytes.
  const blocks: [number, number][] = [];
  let start = 0;
  let startPos = 0;
  for (let k = 0; k < ntok; k++) {
    const pos = tokens.pos[k];
    const size = tokens.isMatch[k] ? tokens.len[k] : 1;
    if (pos + size - startPos >= OPT_BLOCK_BYTES && k > start) {
      blocks.push([start, k]);
      start = k;
      startPos = pos;
    }
  }
  blocks.push([start, ntok]);
  const bw = new BitWriter();
  for (let b = 0; b < blocks.length; b++) {
    const [s, e] = blocks[b];
    const isLast = b === blocks.length - 1;
    const lf = new Array<number>(288).fill(0);
    const df = new Array<number>(30).fill(0);
    for (let k = s; k < e; k++) {
      if (!tokens.isMatch[k]) lf[tokens.lit[k]]++;
      else {
        lf[257 + lenSymbol(tokens.len[k])]++;
        df[distSymbol(tokens.dist[k])]++;
      }
    }
    lf[256] = 1;
    const ll = codeLengths(lf, 15);
    const dl = codeLengths(df, 15);
    if (df.every((v) => v === 0)) dl[0] = 1; // no matches: dummy 1-bit distance code
    // Emit both candidates into scratch writers, keep the smaller bit count,
    // then re-emit the winner into the shared writer (blocks are bit-packed
    // continuously, so a scratch byte array must never be spliced in).
    const bwDyn = new BitWriter();
    emitBlock(bwDyn, tokens, s, e, isLast, ll, canonicalCodes(ll), dl, canonicalCodes(dl), false);
    const bwFix = new BitWriter();
    emitBlock(bwFix, tokens, s, e, isLast, null, null, null, null, true);
    const useFixed = bwFix.bitLength() <= bwDyn.bitLength();
    emitBlock(bw, tokens, s, e, isLast, ll, canonicalCodes(ll), dl, canonicalCodes(dl), useFixed);
  }
  return bw.finish();
}

/** Adler-32 of bytes (zlib's checksum). */
function adler32(bytes: Uint8Array): number {
  let a = 1;
  let b = 0;
  for (let i = 0; i < bytes.length; ) {
    const end = Math.min(bytes.length, i + 5552);
    for (; i < end; i++) {
      a += bytes[i];
      b += a;
    }
    a %= 65521;
    b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

/** A raw DEFLATE stream wrapped as a zlib stream. */
function zlibWrap(raw: Uint8Array, data: Uint8Array): Uint8Array {
  const out = new Uint8Array(2 + raw.length + 4);
  out[0] = 0x78;
  out[1] = 0x9c;
  out.set(raw, 2);
  new DataView(out.buffer).setUint32(2 + raw.length, adler32(data));
  return out;
}

/** The smallest valid zlib stream of `raw`: zlib level 9, or the optimal-parse
 *  deflater when it is smaller and inflates back byte-identical. */
function bestDeflate(raw: Uint8Array): Uint8Array {
  const z = bestZlib9(raw);
  try {
    const custom = deflateOptimal(raw);
    if (custom !== null && custom.length + 6 < z.length) {
      const wrapped = zlibWrap(custom, raw);
      if (wrapped.length < z.length) {
        const back = inflateSync(wrapped);
        if (back.length === raw.length) {
          let same = true;
          for (let i = 0; i < raw.length; i++) {
            if (back[i] !== raw[i]) {
              same = false;
              break;
            }
          }
          if (same) return wrapped;
        }
      }
    }
  } catch {
    // Any failure in the optimal path falls back to zlib's stream.
  }
  return z;
}

/** Encode one RGBA image as the smallest PNG this program can write. */
function encode(rgba: Uint8Array, width: number, height: number): Uint8Array {
  const info = analyse(rgba);
  const forms = formsOf(rgba, info);
  let bestForm: Form | null = null;
  let bestData: Uint8Array | null = null;
  let bestBytes = Infinity;
  for (const form of forms) {
    const size = height * (width * form.bpp + 1);
    const overhead = chunkOverhead(form);
    const out = new Uint8Array(size);
    const trials = Array.from({ length: 5 }, () => new Uint8Array(width * form.bpp + 1));
    const seen = new Uint32Array(65536);
    for (const choice of form.filters) {
      const data = filteredData(form.samples, width, height, form.bpp, choice, out, trials, seen);
      const bytes = deflateSync(data, SCREEN).length + overhead;
      if (bytes < bestBytes) {
        bestBytes = bytes;
        bestForm = form;
        bestData = data.slice();
      }
    }
  }
  const form = bestForm as Form;
  const zlib = bestDeflate(bestData as Uint8Array);
  const chunks: [string, Uint8Array][] = [['IHDR', ihdrOf(width, height, form.colourType)]];
  if (form.plte !== null) chunks.push(['PLTE', form.plte]);
  if (form.trns !== null) chunks.push(['tRNS', form.trns]);
  chunks.push(['IDAT', zlib]);
  chunks.push(['IEND', new Uint8Array(0)]);
  return pngOf(chunks);
}

// ---------------------------------------------------------------- Main

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(INPUT_DIR).sort()) {
  const inPath = join(INPUT_DIR, id, 'image.png');
  let stat;
  try {
    stat = statSync(inPath);
  } catch {
    continue;
  }
  if (!stat.isFile()) continue;
  const input = new Uint8Array(readFileSync(inPath));
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  const outPath = join(OUTPUT_DIR, id, 'image.png');
  try {
    const decoded = decodePng(input);
    if (!decoded.ok) throw new Error(decoded.why);
    writeFileSync(outPath, encode(decoded.rgba, decoded.width, decoded.height));
  } catch {
    // Never let one odd image sink the set: the input itself is a valid answer.
    writeFileSync(outPath, input);
  }
}
