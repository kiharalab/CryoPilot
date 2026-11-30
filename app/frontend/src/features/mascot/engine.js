// The CryoPilot mascot engine. This file is generated from the mascot's source, which the Kihara lab keeps with its
// branding files outside this repository. Change it there and regenerate; do not edit this copy.
// CryoPilot mascot.
// A hexagonal-mesh EM grid in a hexagonal frame (the shape of one cell, point up, with soft corners).
// Its lit cells draw the Purdue P or a small face, and every change happens cell by cell:
// cells shrink, pop, brighten, or change colour in place.
//
//   import { mount } from './cryopilot-mascot.js';
//   const m = mount(canvas, { state: 'logo', theme: 'dark' });
//   m.set('thinking');            // logo | idle | thinking | happy | sad
//
// Cells use doubled coordinates (c, r): x = c / 2 cells, y = r rows, and c + r is even.
// A shape can move by (dc, dr) only when dc + dr is even. Mirroring is c -> -c.

const SQ3 = Math.sqrt(3);
export const S = 512; // design box
const C = S / 2;
const R_FRAME = S / 2 - 2; // the frame's corner radius (centre to a point of the hexagon)
const ROUND = 60; // how far each corner is rounded off
const RIM = S * 0.015;
const R_MESH = R_FRAME - RIM - 6; // the mesh is clipped to this smaller hexagon
const PITCH = 23.2; // cell width
export const RC = R_FRAME / PITCH; // frame radius, in cells

export const STATES = ['logo', 'idle', 'thinking', 'happy', 'sad'];

export const THEMES = {
  dark: { disc: '#0E0E10', rim: '#CFB991', dim: '#CFB991', dimA: 0.075, p: '#CFB991', hi: '#FFF6DF', blush: '#FF9C8C', ice: '#8FD8F0', spark: '#FFF6DF' },
  light: { disc: '#FBFAF6', rim: '#111111', dim: '#8E6F3E', dimA: 0.14, p: '#111111', hi: '#8E6F3E', blush: '#E58A7A', ice: '#3FA9C9', spark: '#B8974A' },
  gold: { disc: '#CFB991', rim: '#0E0E10', dim: '#000000', dimA: 0.09, p: '#0E0E10', hi: '#6B5A35', blush: '#B4523C', ice: '#1F7896', spark: '#FFF6DF' },
};

// ---------------------------------------------------------------- lattice

const K = (c, r) => c + ',' + r;

// The frame outline: six corners, clockwise from the top point. Each is { s, p, e }: the curve
// starts at s, bends round the corner point p, and ends at e.
function outline(R, round) {
  const V = [];
  for (let k = 0; k < 6; k++) { const a = ((-90 + 60 * k) * Math.PI) / 180; V.push([C + R * Math.cos(a), C + R * Math.sin(a)]); }
  return V.map((p, k) => {
    const toward = (q) => { const L = Math.hypot(q[0] - p[0], q[1] - p[1]); return [p[0] + ((q[0] - p[0]) * round) / L, p[1] + ((q[1] - p[1]) * round) / L]; };
    return { s: toward(V[(k + 5) % 6]), p, e: toward(V[(k + 1) % 6]) };
  });
}
const xy = ([x, y]) => x.toFixed(1) + ' ' + y.toFixed(1);
const outlinePath = (R, round) => outline(R, round).map((c, k) => (k ? 'L' : 'M') + xy(c.s) + 'Q' + xy(c.p) + ' ' + xy(c.e)).join('') + 'Z';
function outlinePoly(R, round, n = 10) {
  const pts = [];
  for (const c of outline(R, round)) for (let i = 0; i <= n; i++) { const t = i / n, u = 1 - t; pts.push([u * u * c.s[0] + 2 * u * t * c.p[0] + t * t * c.e[0], u * u * c.s[1] + 2 * u * t * c.p[1] + t * t * c.e[1]]); }
  return pts;
}
function inPoly(poly, x, y) {
  let on = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i], [xj, yj] = poly[j];
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) on = !on;
  }
  return on;
}
const MESH_ROUND = Math.max(4, ROUND - RIM);

// Every cell that shows inside the frame. x, y: centre in cells; d: distance from the centre;
// whole: the full cell is inside (cells at the edge are cut by the frame, so nothing is lit there);
// ring: a whole cell next to the edge.
export const CELLS = [];
{
  const clip = outlinePoly(R_MESH, MESH_ROUND), a = PITCH / SQ3;
  const corners = (x, y, k) => Array.from({ length: 6 }, (_, i) => { const an = ((30 + 60 * i) * Math.PI) / 180; return [C + x * PITCH + a * k * Math.cos(an), C + y * PITCH + a * k * Math.sin(an)]; });
  for (let r = -15; r <= 15; r++) {
    for (let c = -24; c <= 24; c++) {
      if ((c + r) & 1) continue;
      const x = c / 2, y = (r * SQ3) / 2, inside = corners(x, y, 1).map(([px, py]) => inPoly(clip, px, py));
      if (!inside.some(Boolean)) continue;
      // edge: distance from the centre measured toward the nearest side of the frame, in cells
      CELLS.push({ c, r, x, y, d: Math.hypot(x, y), edge: Math.max(Math.abs(x), Math.abs(x) / 2 + (Math.abs(y) * SQ3) / 2), ang: Math.atan2(y, x), k: K(c, r), whole: inside.every(Boolean) });
    }
  }
  const far = Math.max(...CELLS.filter((q) => q.whole).map((q) => q.edge));
  for (const q of CELLS) q.ring = q.whole && q.edge > far - 0.8;
}
export const CELL = new Map(CELLS.map((q) => [q.k, q]));

function hash(c, r, n) {
  let h = (Math.imul(c, 374761393) + Math.imul(r, 668265263) + Math.imul(n, 1274126177)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

// ---------------------------------------------------------------- shapes

// The Purdue P, sampled from the Motion P on 8 rows of cells (the fit with the best overlap).
const P_ORIGIN = [-14, -3]; // the weight of the letter sits just left of the frame's centre
const P_ROWS = [
  ' . . # # # # # # # # # # # ',
  '. . # # # # # # # # # # # #',
  ' . . . # # # . . . . # # # ',
  '. . . # # # # # # # # # # .',
  ' . . # # # # # # # # # # . ',
  '. . # # # # . . . . . . . .',
  ' # # # # # # . . . . . . . ',
  '# # # # # # # . . . . . . .',
];
export const P_CELLS = [];
P_ROWS.forEach((row, j) => {
  for (let i = 0; i < row.length; i++) if (row[i] === '#') P_CELLS.push([P_ORIGIN[0] + i, P_ORIGIN[1] + j]);
});

const EYE = 9; // eye centres sit at c = ±EYE, between two cells (c + r is odd)
const EYE_ROW = -2;
const row = (c, r, n) => Array.from({ length: n }, (_, i) => [c - (n - 1) + 2 * i, r]);

// An open eye is a tall capsule: rows of 2, 3, 2, 3, 2 cells.
function eyeCells(c, r, shape, blink) {
  const closed = row(c, r + 1, 3);
  if (blink > 0.6) return closed;
  if (shape === 'arch') return blink > 0.25 ? closed : [[c - 3, r], ...row(c, r - 1, 3), [c + 3, r]];
  const low = [...row(c, r, 2), ...closed, ...row(c, r + 2, 2)];
  if (blink > 0.25 || shape === 'squint') return low;
  if (shape === 'sadL') return [[c, r - 1], [c + 2, r - 1], ...low]; // the top slopes down and out
  if (shape === 'sadR') return [[c - 2, r - 1], [c, r - 1], ...low];
  return [...row(c, r - 2, 2), ...row(c, r - 1, 3), ...low];
}

// Eyebrows, relative to the eye centre.
const BROWS = {
  sadL: [[-3, -2], [-2, -3], [0, -3], [1, -4]],
  sadR: [[3, -2], [2, -3], [0, -3], [-1, -4]],
  low: [[-3, -2], [-1, -2], [1, -2], [3, -2]],
  raised: [[-3, -4], [-2, -5], [0, -5], [1, -4]],
};

const MOUTHS = {
  smile: [[-3, 3], [3, 3], [-2, 4], [0, 4], [2, 4]],
  grin: [[-5, 3], [-3, 3], [-1, 3], [1, 3], [3, 3], [5, 3], [-4, 4], [-2, 4], [0, 4], [2, 4], [4, 4], [-1, 5], [1, 5]],
  frown: [[-2, 4], [0, 4], [2, 4], [-3, 5], [3, 5]],
  small: [[-2, 4], [0, 4], [2, 4]],
  none: [],
};

// ---------------------------------------------------------------- frames

class Frame {
  constructor() { this.cells = new Map(); this.bg = 1; }
  put(c, r, o) {
    const k = K(c, r), old = this.cells.get(k);
    const lv = o && o.lv !== undefined ? o.lv : 1;
    if (old && old.lv >= lv) return;
    this.cells.set(k, { lv, sc: (o && o.sc) || 1, key: (o && o.key) || 'p', hi: (o && o.hi) || 0 });
  }
  all(list, dc, dr, o) { for (const [c, r] of list) this.put(c + dc, r + dr, o); }
}

const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a)); return t * t * (3 - 2 * t); };
const bell = (x) => (x <= 0 || x >= 1 ? 0 : Math.sin(Math.PI * x));
const mod = (x, m) => ((x % m) + m) % m;
const blinkAt = (t, t0, dur = 0.2) => bell((t - t0) / dur);
const backOut = (x) => { const s = 2.2, u = x - 1; return u * u * ((s + 1) * u + s) + 1; };

function drawFace(f, o) {
  const { dc = 0, dr = 0, blink = 0, shapeL = 'round', shapeR = 'round', mouth = 'smile', glint = 1, eyeDc = 0, browL, browR, browRd = [0, 0] } = o;
  for (const side of [-1, 1]) {
    const c = side * EYE + dc + eyeDc, r = EYE_ROW + dr, shape = side < 0 ? shapeL : shapeR;
    const b = (side < 0 ? o.blinkL : o.blinkR) ?? blink; // a wink closes one eye
    f.all(eyeCells(c, r, shape, b), 0, 0);
    if (glint && shape === 'round' && b <= 0.25) f.cells.get(K(c + glint, r - 2)).hi = 0.9;
    const brow = side < 0 ? browL : browR, [bc, br] = side < 0 ? [0, 0] : browRd;
    if (brow) f.all(BROWS[brow], c + bc, r + br);
  }
  f.all(MOUTHS[mouth], dc, dr);
}

// Each scene is a pure function of its local time t (seconds) and returns a Frame.
// mods.blink (0..1) forces the eyes closed; transitions use it.
export const LOOP = { logo: 6, idle: 9.6, thinking: 4.8, happy: 4.8, sad: 4.8 };

const SCENES = {
  logo(t) {
    const f = new Frame();
    // a glint crosses the P once per loop; t = 0 is the plain mark
    const s = (mod(t, LOOP.logo) - 3.2) / 0.9, pos = -1.35 + 2.7 * s;
    for (const [c, r] of P_CELLS) {
      const x = c / 2, y = (r * SQ3) / 2;
      const hi = s > 0 && s < 1 ? clamp(1 - Math.abs((x * 0.9 - y * 0.44) / RC - pos) / 0.2) : 0;
      f.put(c, r, { hi: hi * 0.9, sc: 1 + 0.1 * hi });
    }
    return f;
  },

  // mods.pose holds the plain face (no scheduled blinks or glances); mods.wink (0..1) closes the right eye.
  idle(t, mods = {}) {
    const f = new Frame(), u = mod(t, LOOP.idle);
    const sched = mods.pose ? 0 : Math.max(blinkAt(u, 1.3), blinkAt(u, 4.5), blinkAt(u, 4.85), blinkAt(u, 7.4));
    const blink = Math.max(mods.blink || 0, sched);
    // a glance to each side; the eyes move one cell
    const eyeDc = mods.pose ? 0 : u > 2.6 && u < 3.5 ? 2 : u > 6.2 && u < 7.1 ? -2 : 0;
    drawFace(f, { blink, blinkR: Math.max(blink, mods.wink || 0), eyeDc, glint: eyeDc < 0 ? -1 : 1 });
    return f;
  },

  thinking(t, mods = {}) {
    const f = new Frame(), u = mod(t, LOOP.thinking);
    const blink = Math.max(mods.blink || 0, blinkAt(u, 3.5));
    // one eye squints under a low brow; the other brow lifts, then gives a small double bob
    const v = mod(t, 2.4), bob = (v > 1.2 && v < 1.36) || (v > 1.52 && v < 1.68);
    const browRd = t < 0.2 ? [1, 1] : bob ? [-1, -1] : [0, 0];
    drawFace(f, { blink, shapeL: 'squint', browL: 'low', browR: 'raised', browRd, mouth: 'none' });
    // the mouth is three dots that light in turn
    [-4, 0, 4].forEach((c, i) => {
      const w = bell(mod(t - i * 0.22, 1.2) / 0.55), on = smooth(0, 0.25, t - 0.15 * i);
      f.put(c, 4, { lv: on * (0.35 + 0.65 * w), sc: 0.8 + 0.32 * w, hi: 0.5 * w });
    });
    // a comet runs round the edge of the frame
    const head = (t / 2.4) * 2 * Math.PI - Math.PI / 2;
    for (const cell of CELLS) {
      if (!cell.ring) continue;
      const lag = mod(head - cell.ang, 2 * Math.PI);
      const lv = Math.pow(clamp(1 - lag / 2.2), 2) * 0.7 * smooth(0, 0.5, t);
      if (lv > 0.02) f.put(cell.c, cell.r, { lv, sc: 0.8 + 0.25 * lv, hi: lv > 0.55 ? 0.5 : 0 });
    }
    return f;
  },

  happy(t, mods = {}) {
    const f = new Frame();
    // a little side-to-side hop, one row up each time
    const h = mod(t, 2.4), dc = h > 0.1 && h < 0.42 ? 1 : h > 1.3 && h < 1.62 ? -1 : 0, dr = dc ? -1 : 0;
    drawFace(f, { dc, dr, blink: mods.blink || 0, shapeL: 'arch', shapeR: 'arch', mouth: 'grin' });
    const glow = 0.5 + 0.5 * Math.sin((t / 1.2) * 2 * Math.PI);
    for (const side of [-1, 1]) for (const c of [8, 10]) f.put(side * c + dc, 2 + dr, { key: 'blush', sc: 0.92 + 0.12 * glow });
    // sparkles twinkle across the mesh
    const slot = 0.4, n = Math.floor(t / slot), q = t / slot - n;
    for (const cell of CELLS) {
      if (!cell.whole || f.cells.has(cell.k) || (Math.abs(cell.x) < 7.4 && cell.y > -5 && cell.y < 5.4)) continue;
      for (const [m, qq] of [[n, q], [n - 1, q + 1]]) {
        if (hash(cell.c, cell.r, mod(m, 12)) < 0.045) { const w = bell(qq / 2); f.put(cell.c, cell.r, { key: 'spark', lv: w, sc: 0.4 + 0.6 * w }); }
      }
      // a ring of sparkles bursts out on entry
      const ring = 2.5 + t * 15;
      if (t < 0.6 && Math.abs(cell.d - ring) < 0.7 && hash(cell.c, cell.r, 99) < 0.3) f.put(cell.c, cell.r, { key: 'spark', lv: 1 - t / 0.6, sc: 0.9 });
    }
    return f;
  },

  sad(t, mods = {}) {
    const f = new Frame(), u = mod(t, LOOP.sad);
    f.bg = 1 - 0.3 * smooth(0, 0.8, t);
    // the face sinks two rows
    const [dc, dr] = t < 0.15 ? [0, 0] : t < 0.38 ? [-1, 1] : [0, 2];
    const blink = Math.max(mods.blink || 0, blinkAt(u, 3.9, 0.5));
    const sniff = t > 1 && mod(t, 2.4) > 2.15;
    drawFace(f, { dc, dr, blink, shapeL: 'sadL', shapeR: 'sadR', browL: 'sadL', browR: 'sadR', mouth: sniff ? 'small' : 'frown' });
    // a tear swells under the left eye, then falls
    const path = [[-9, 3], [-10, 4], [-9, 5], [-10, 6], [-9, 7]];
    const v = mod(t - 0.9, 2.4);
    if (t > 0.9) {
      if (v < 0.6) f.put(path[0][0], path[0][1], { key: 'ice', lv: 0.5 + 0.5 * (v / 0.6), sc: 0.45 + 0.6 * (v / 0.6) });
      else {
        const i = 1 + Math.floor((v - 0.6) / 0.1);
        if (i < path.length) {
          f.put(path[i][0], path[i][1], { key: 'ice' });
          f.put(path[i - 1][0], path[i - 1][1], { key: 'ice', lv: 0.35, sc: 0.7 });
        } else if (i < path.length + 2) {
          const [c, r] = path[path.length - 1], w = 1 - (i - path.length + mod((v - 0.6) / 0.1, 1)) / 2;
          f.put(c - 2, r, { key: 'ice', lv: 0.5 * w, sc: 0.6 }); f.put(c + 2, r, { key: 'ice', lv: 0.5 * w, sc: 0.6 });
        }
      }
    }
    return f;
  },
};

export function frameAt(state, t, mods) { return SCENES[state](t, mods); }

// ---------------------------------------------------------------- transitions

// A transition gives every cell a time to switch off (the old picture) and a time to
// switch on (the new one). Cells shrink out and pop in, and a faint wave crosses the mesh.
const W = 0.16;
const PATTERN = {
  out: (cell) => cell.d / RC,
  in: (cell) => 1 - cell.d / RC,
  up: (cell) => 0.5 - cell.y / (2 * RC),
  down: (cell) => 0.5 + cell.y / (2 * RC),
  slant: (cell) => 0.5 + (cell.x * 0.9 - cell.y * 0.44) / (2 * RC),
  spiral: (cell) => mod(cell.ang + Math.PI / 2, 2 * Math.PI) / (2 * Math.PI) * 0.75 + (cell.d / RC) * 0.25,
};
const INTO = { idle: 'out', thinking: 'spiral', happy: 'up', sad: 'down' };

function styleFor(from, to) {
  if (from === 'logo') // the P folds into the centre, the face blooms out and then opens its eyes
    return { dur: 1.05, off: (c) => PATTERN.in(c) * 0.36, on: (c) => 0.48 + PATTERN.out(c) * 0.34, blinkB: (p) => 1 - smooth(0.84, 1, p), wave: 0.2 };
  if (to === 'logo') // the face closes its eyes and the P sweeps in along its slant
    return { dur: 0.95, off: (c) => 0.14 + PATTERN.slant(c) * 0.62, blinkA: (p) => smooth(0, 0.14, p), wave: 0.2 };
  if (from === null) return { dur: 0.5, off: (c) => PATTERN.out(c) * 0.8, wave: 0.14 };
  // face to face: blink, change behind closed eyes, open
  return { dur: 0.6, off: (c) => 0.3 + PATTERN[INTO[to]](c) * 0.26, blinkA: (p) => smooth(0, 0.26, p), blinkB: (p) => 1 - smooth(0.74, 1, p), wave: 0.14 };
}

function compose(fa, fb, st, p) {
  const out = new Frame();
  out.bg = fa.bg + (fb.bg - fa.bg) * smooth(0, 1, p);
  for (const cell of CELLS) {
    const a = fa.cells.get(cell.k), b = fb.cells.get(cell.k);
    const tOff = st.off(cell), tOn = st.on ? st.on(cell) : tOff + W / 2;
    const same = !st.on && ((!a && !b) || (a && b && a.key === b.key));
    if (same) {
      if (a) out.cells.set(cell.k, p < tOn ? a : b);
      else { const w = bell((p - tOff) / W); if (w > 0.02) out.cells.set(cell.k, { lv: st.wave * w, sc: 1, key: 'p', hi: 0 }); }
      continue;
    }
    if (p < tOff) { if (a) out.cells.set(cell.k, a); }
    else if (p < tOff + W / 2) { if (a) out.cells.set(cell.k, { ...a, sc: a.sc * (1 - (p - tOff) / (W / 2)) }); }
    else if (p < tOn) { /* empty between the two waves */ }
    else if (p < tOn + W / 2) { const q = (p - tOn) / (W / 2); if (b) out.cells.set(cell.k, { ...b, sc: b.sc * backOut(q), hi: Math.max(b.hi, 1 - q) }); }
    else if (b) out.cells.set(cell.k, b);
    if (!out.cells.has(cell.k)) { const w = Math.max(bell((p - tOff) / W), bell((p - tOn) / W)); if (w > 0.02) out.cells.set(cell.k, { lv: st.wave * w, sc: 1, key: 'p', hi: 0 }); }
  }
  return out;
}

export class Mascot {
  constructor(state = 'logo') { this.state = state; this.t = 0; this.tr = null; }

  /** Change state. A change that arrives mid-transition starts from what is on screen. */
  set(state, { immediate = false } = {}) {
    if (!SCENES[state]) throw new Error('unknown state: ' + state);
    if (state === this.state && !this.tr) return;
    if (immediate) { this.state = state; this.t = 0; this.tr = null; return; }
    if (this.tr) { const frozen = this.frame(); this.tr = { from: null, fromFrame: frozen, to: state, p: 0, st: styleFor(null, state) }; }
    else this.tr = { from: this.state, to: state, p: 0, st: styleFor(this.state, state) };
    this.state = state;
  }

  step(dt) {
    if (this.tr) {
      this.tr.p += dt / this.tr.st.dur;
      if (this.tr.from) this.tr.tA = (this.tr.tA === undefined ? this.t : this.tr.tA) + dt;
      if (this.tr.p >= 1) { this.t = (this.tr.p - 1) * this.tr.st.dur; this.tr = null; }
    } else this.t += dt;
  }

  /** The frame on screen now. mods are passed to the scene (see the scenes for what each accepts). */
  frame(mods = {}) {
    const tr = this.tr;
    if (!tr) return SCENES[this.state](this.t, mods);
    const st = tr.st, p = tr.p;
    const fa = tr.fromFrame || SCENES[tr.from](tr.tA === undefined ? this.t : tr.tA, { blink: st.blinkA ? st.blinkA(p) : 0 });
    const fb = SCENES[tr.to](0, { ...mods, blink: st.blinkB ? st.blinkB(p) : 0 });
    return compose(fa, fb, st, p);
  }
}

// ---------------------------------------------------------------- drawing

function rgb(hex) { const n = parseInt(hex.slice(1), 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; }
function mix(a, b, k) { const x = rgb(a), y = rgb(b); return '#' + x.map((v, i) => Math.round(v + (y[i] - v) * k).toString(16).padStart(2, '0')).join(''); }
const theme = (t) => (typeof t === 'string' ? THEMES[t] : t) || THEMES.dark;

function hexPoints(x, y, a) {
  const pts = [];
  for (let k = 0; k < 6; k++) { const an = ((30 + 60 * k) * Math.PI) / 180; pts.push([x + a * Math.cos(an), y + a * Math.sin(an)]); }
  return pts;
}
const cellXY = (cell) => [C + cell.x * PITCH, C + cell.y * PITCH];

/**
 * SVG markup for one frame, in a 512 box.
 * opts: theme, gap (0.16, around empty mesh cells), litGap (0.03, around lit cells: they nearly touch, so the
 * picture reads as one solid shape when small), faint (true: draw the empty mesh), rim (width, 512 units), wrap (true), id.
 * For a staged reveal: disc (0..1 opacity of the frame's fill), rimDraw (0..1 of the rim drawn, from the top point),
 * cellAlpha(cell) (0..1 per empty mesh cell).
 */
export function renderSVG(frame, opts = {}) {
  const T = theme(opts.theme), gap = opts.gap ?? 0.16, litGap = opts.litGap ?? 0.03, rim = opts.rim ?? RIM, id = opts.id || 'cp-mesh';
  const a0 = (PITCH / SQ3) * (1 - gap), aL = (PITCH / SQ3) * (1 - litGap);
  const d = (x, y, a) => 'M' + hexPoints(x, y, a).map(([px, py]) => px.toFixed(1) + ' ' + py.toFixed(1)).join('L') + 'Z';
  let dim = '', dimEach = '', lit = '';
  const solid = new Map();
  for (const cell of CELLS) {
    const [x, y] = cellXY(cell), o = frame.cells.get(cell.k);
    if (!o || o.lv < 0.999 || o.sc < 0.999) {
      if (opts.cellAlpha) { const al = opts.cellAlpha(cell) * T.dimA * frame.bg; if (al > 0.003) dimEach += `<path d="${d(x, y, a0)}" fill="${T.dim}" fill-opacity="${al.toFixed(3)}"/>`; }
      else dim += d(x, y, a0);
    }
    if (!o || o.lv <= 0.01) continue;
    const col = o.hi > 0.01 ? mix(T[o.key], T.hi, o.hi) : T[o.key];
    if (o.lv > 0.999 && Math.abs(o.sc - 1) < 0.001) solid.set(col, (solid.get(col) || '') + d(x, y, aL));
    else lit += `<path d="${d(x, y, aL * o.sc)}" fill="${col}"${o.lv < 0.999 ? ` fill-opacity="${o.lv.toFixed(3)}"` : ''}/>`;
  }
  const rimDraw = opts.rimDraw ?? 1;
  let body = `<clipPath id="${id}"><path d="${outlinePath(R_MESH, MESH_ROUND)}"/></clipPath>` +
    `<path d="${outlinePath(R_FRAME, ROUND)}" fill="${T.disc}"${opts.disc !== undefined ? ` fill-opacity="${opts.disc.toFixed(3)}"` : ''}/>`;
  if (rimDraw > 0.001) body += `<path d="${outlinePath(R_FRAME - rim / 2, ROUND - rim / 3)}" fill="none" stroke="${T.rim}" stroke-width="${rim.toFixed(1)}" stroke-linejoin="round"` +
    (rimDraw < 0.999 ? ` pathLength="1" stroke-dasharray="${rimDraw.toFixed(4)} 1"` : '') + '/>';
  body += `<g clip-path="url(#${id})">`;
  if (opts.cellAlpha) body += dimEach;
  else if (opts.faint !== false) body += `<path d="${dim}" fill="${T.dim}" fill-opacity="${(T.dimA * frame.bg).toFixed(3)}"/>`;
  for (const [col, path] of solid) body += `<path d="${path}" fill="${col}"/>`;
  body += lit + '</g>';
  if (opts.wrap === false) return body;
  const size = opts.size || S;
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${S} ${S}" width="${size}" height="${size}" role="img" aria-label="CryoPilot"><title>CryoPilot</title>${body}</svg>`;
}

/** Draw one frame on a 2D canvas context, scaled to `size` CSS pixels. opts: theme, size, gap, litGap, rim, faint (as renderSVG). */
export function drawCanvas(ctx, frame, opts = {}) {
  const T = theme(opts.theme), size = opts.size || S, k = size / S, gap = opts.gap ?? 0.16, litGap = opts.litGap ?? 0.03, rim = opts.rim ?? RIM;
  const a0 = (PITCH / SQ3) * (1 - gap), aL = (PITCH / SQ3) * (1 - litGap);
  const hex = (x, y, a) => { hexPoints(x, y, a).forEach(([px, py], i) => (i ? ctx.lineTo(px, py) : ctx.moveTo(px, py))); ctx.closePath(); };
  const frameShape = (R, round) => { ctx.beginPath(); outline(R, round).forEach((c, i) => { ctx[i ? 'lineTo' : 'moveTo'](c.s[0], c.s[1]); ctx.quadraticCurveTo(c.p[0], c.p[1], c.e[0], c.e[1]); }); ctx.closePath(); };
  ctx.save();
  ctx.scale(k, k);
  ctx.clearRect(0, 0, S, S);
  frameShape(R_FRAME, ROUND); ctx.fillStyle = T.disc; ctx.fill();
  frameShape(R_FRAME - rim / 2, ROUND - rim / 3); ctx.lineWidth = rim; ctx.lineJoin = 'round'; ctx.strokeStyle = T.rim; ctx.stroke();
  frameShape(R_MESH, MESH_ROUND); ctx.clip();
  if (opts.faint !== false) {
    ctx.beginPath();
    for (const cell of CELLS) {
      const o = frame.cells.get(cell.k);
      if (!o || o.lv < 0.999 || o.sc < 0.999) { const [x, y] = cellXY(cell); hex(x, y, a0); }
    }
    ctx.globalAlpha = T.dimA * frame.bg; ctx.fillStyle = T.dim; ctx.fill();
  }
  for (const cell of CELLS) {
    const o = frame.cells.get(cell.k);
    if (!o || o.lv <= 0.01) continue;
    const [x, y] = cellXY(cell);
    ctx.beginPath(); hex(x, y, aL * o.sc);
    ctx.globalAlpha = Math.min(1, o.lv);
    ctx.fillStyle = o.hi > 0.01 ? mix(T[o.key], T.hi, o.hi) : T[o.key];
    ctx.fill();
  }
  ctx.restore();
}

/**
 * Run the mascot on a <canvas>. Returns { set(state), state, setTheme(theme), destroy() }.
 * opts: state, theme, size (CSS pixels; default: the canvas width), fps (frames drawn per second, default 60),
 * and the drawing options of drawCanvas (gap, litGap, rim, faint).
 * The mascot draws only while its canvas is on screen and the page is visible.
 * With prefers-reduced-motion it shows still poses and changes state at once.
 */
export function mount(canvas, opts = {}) {
  const m = new Mascot(opts.state || 'logo');
  let th = opts.theme || 'dark', raf = 0, last = 0, drawn = 0, dead = false, seen = true;
  const still = typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;
  const ctx = canvas.getContext('2d'), every = 1000 / (opts.fps || 60) - 2;
  const look = { gap: opts.gap, litGap: opts.litGap, rim: opts.rim, faint: opts.faint };
  function draw() {
    const size = opts.size || canvas.clientWidth || 160, dpr = globalThis.devicePixelRatio || 1;
    if (canvas.width !== Math.round(size * dpr)) { canvas.width = canvas.height = Math.round(size * dpr); }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    drawCanvas(ctx, still ? frameAt(m.state, 0) : m.frame(), { ...look, theme: th, size });
  }
  function tick(now) {
    if (dead) return;
    raf = requestAnimationFrame(tick);
    if (!seen) { last = 0; return; } // time does not pass while the mascot is off screen
    if (now - drawn < every) return;
    m.step(Math.min(0.1, (now - (last || now)) / 1000)); last = now; drawn = now;
    draw();
  }
  let watch = null;
  if (!still && typeof IntersectionObserver === 'function') {
    watch = new IntersectionObserver((entries) => { seen = entries[entries.length - 1].isIntersecting; });
    watch.observe(canvas);
  }
  if (still) draw(); else raf = requestAnimationFrame(tick);
  return {
    get state() { return m.state; },
    set(state) { m.set(state, { immediate: still }); if (still) draw(); },
    setTheme(t) { th = t; if (still) draw(); },
    destroy() { dead = true; cancelAnimationFrame(raf); if (watch) watch.disconnect(); },
  };
}
