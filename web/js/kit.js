/* ── COSINE · kit ────────────────────────────────────────────────────────
   Shared helpers so every module draws, measures and formats the same way.
   Colour interpolation happens in OKLab — sRGB lerps go muddy through the
   midpoint, and a similarity ramp that goes muddy is a ramp that lies.
   ───────────────────────────────────────────────────────────────────────── */

/* ── colour ───────────────────────────────────────────────────────────── */

const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);

function srgbToLinear(c) {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}
function linearToSrgb(c) {
  return c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
}

function parseHex(hex) {
  let h = String(hex).trim().replace('#', '');
  if (h.length === 3) h = h[0] + h[0] + h[1] + h[1] + h[2] + h[2];
  const n = parseInt(h, 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

function toHex(r, g, b) {
  const c = (v) => Math.round(clamp01(v) * 255).toString(16).padStart(2, '0');
  return '#' + c(r) + c(g) + c(b);
}

function hexToOklab(hex) {
  const [r8, g8, b8] = parseHex(hex);
  const r = srgbToLinear(r8), g = srgbToLinear(g8), b = srgbToLinear(b8);
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [
    0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
  ];
}

function oklabToHex(L, A, B) {
  const l_ = L + 0.3963377774 * A + 0.2158037573 * B;
  const m_ = L - 0.1055613458 * A - 0.0638541728 * B;
  const s_ = L - 0.0894841775 * A - 1.2914855480 * B;
  const l = l_ * l_ * l_, m = m_ * m_ * m_, s = s_ * s_ * s_;
  return toHex(
    linearToSrgb( 4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s),
    linearToSrgb(-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s),
    linearToSrgb(-0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s),
  );
}

const _mixCache = new Map();

/** Perceptual blend of two hexes. t = 0 → a, t = 1 → b. */
export function mix(a, b, t) {
  const k = a + '|' + b + '|' + Math.round(clamp01(t) * 255);
  const hit = _mixCache.get(k);
  if (hit) return hit;
  const A = hexToOklab(a), B = hexToOklab(b), u = clamp01(t);
  const out = oklabToHex(
    A[0] + (B[0] - A[0]) * u,
    A[1] + (B[1] - A[1]) * u,
    A[2] + (B[2] - A[2]) * u,
  );
  _mixCache.set(k, out);
  return out;
}

/** Hex + alpha → rgba() string. */
export function alpha(hex, a) {
  const [r, g, b] = parseHex(hex);
  return `rgba(${Math.round(r * 255)},${Math.round(g * 255)},${Math.round(b * 255)},${a})`;
}

/* ── live palette ─────────────────────────────────────────────────────── */

const VARS = {
  bg: '--bg', surface: '--surface', surface2: '--surface-2',
  ink: '--ink', ink2: '--ink-2', muted: '--muted',
  grid: '--grid', axis: '--axis', border: '--border',
  a: '--series-a', b: '--series-b', probe: '--series-probe',
  posHi: '--div-pos', midGray: '--div-mid', negHi: '--div-neg',
  good: '--good', warn: '--warn', crit: '--crit',
};

let _pal = null;
let _palTheme = null;

/**
 * The current theme's colours, read live from CSS custom properties.
 * Call this INSIDE draw() — never cache it at module scope, or a theme flip
 * leaves you painting yesterday's hexes.
 */
export function palette() {
  const theme = document.documentElement.dataset.theme || 'dark';
  if (_pal && _palTheme === theme) return _pal;
  const cs = getComputedStyle(document.documentElement);
  const p = {};
  for (const [key, v] of Object.entries(VARS)) p[key] = cs.getPropertyValue(v).trim();
  p.seq = [];
  for (let i = 1; i <= 8; i++) p.seq.push(cs.getPropertyValue(`--seq-${i}`).trim());
  _pal = p;
  _palTheme = theme;
  return p;
}

/** Invalidate the palette cache. main.js calls this on a theme flip. */
export function refreshPalette() { _pal = null; _palTheme = null; }

/** Sequential ramp, t ∈ [0,1]. 0 recedes toward the surface, 1 is full magnitude. */
export function seqBlue(t) {
  const seq = palette().seq;
  const u = clamp01(t) * (seq.length - 1);
  const i = Math.min(seq.length - 2, Math.floor(u));
  return mix(seq[i], seq[i + 1], u - i);
}

/** Diverging ramp, t ∈ [−1,1]. +1 blue, 0 neutral, −1 red. */
export function diverging(t) {
  const p = palette();
  const u = t < -1 ? -1 : t > 1 ? 1 : t;
  return u >= 0 ? mix(p.midGray, p.posHi, u) : mix(p.midGray, p.negHi, -u);
}

/* ── canvas ───────────────────────────────────────────────────────────── */

/**
 * Size a canvas to its CSS box × devicePixelRatio, reset the transform to CSS
 * pixels, and clear it. Call at the top of every draw().
 * @returns {{ctx: CanvasRenderingContext2D, w: number, h: number, dpr: number}}
 */
export function fitCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.round(rect.width));
  const h = Math.max(1, Math.round(rect.height));
  if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
    canvas.width = w * dpr;
    canvas.height = h * dpr;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h, dpr };
}

/** Pointer position in CSS pixels relative to an element. */
export function localPoint(elem, ev) {
  const r = elem.getBoundingClientRect();
  return { x: ev.clientX - r.left, y: ev.clientY - r.top };
}

/** rAF-debounced ResizeObserver. Returns an unsubscribe function. */
export function onResize(target, fn) {
  let frame = 0;
  const ro = new ResizeObserver(() => {
    if (frame) return;
    frame = requestAnimationFrame(() => { frame = 0; fn(); });
  });
  ro.observe(target);
  return () => { if (frame) cancelAnimationFrame(frame); ro.disconnect(); };
}

export function prefersReducedMotion() {
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}

/**
 * rAF tween. fn(t) with t eased 0→1, then fn(1) once. Returns a cancel fn.
 * Collapses to a single fn(1) when the user asked for reduced motion.
 */
export function tween(ms, fn) {
  if (prefersReducedMotion() || ms <= 0) { fn(1); return () => {}; }
  const start = performance.now();
  let id = 0, dead = false;
  const step = (now) => {
    if (dead) return;
    const raw = Math.min(1, (now - start) / ms);
    fn(raw < 1 ? 1 - Math.pow(1 - raw, 3) : 1);
    if (raw < 1) id = requestAnimationFrame(step);
  };
  id = requestAnimationFrame(step);
  return () => { dead = true; cancelAnimationFrame(id); };
}

/* ── tooltip ──────────────────────────────────────────────────────────── */

const tipEl = () => document.getElementById('tooltip');

export const tooltip = {
  /** Show at viewport coordinates, flipping to stay on screen. */
  show(x, y, html) {
    const t = tipEl();
    if (!t) return;
    t.innerHTML = html;
    t.dataset.open = 'true';
    t.setAttribute('aria-hidden', 'false');
    const r = t.getBoundingClientRect();
    const pad = 12;
    let left = x + pad;
    let top = y + pad;
    if (left + r.width > window.innerWidth - 8) left = x - r.width - pad;
    if (top + r.height > window.innerHeight - 8) top = y - r.height - pad;
    t.style.left = Math.max(8, left) + 'px';
    t.style.top = Math.max(8, top) + 'px';
  },
  hide() {
    const t = tipEl();
    if (!t) return;
    t.dataset.open = 'false';
    t.setAttribute('aria-hidden', 'true');
  },
};

/* ── formatting ───────────────────────────────────────────────────────── */

const MINUS = '−'; // U+2212, the real minus sign — not a hyphen

export const fmt = {
  n(v, d = 3) {
    if (v === null || v === undefined || Number.isNaN(v)) return '—';
    return Number(v).toFixed(d);
  },
  signed(v, d = 3) {
    if (v === null || v === undefined || Number.isNaN(v)) return '—';
    const s = Math.abs(Number(v)).toFixed(d);
    return (v < 0 ? MINUS : '+') + s;
  },
  deg(v, d = 1) {
    if (v === null || v === undefined || Number.isNaN(v)) return '—';
    return Number(v).toFixed(d) + '°';
  },
  pct(v, d = 1) {
    if (v === null || v === undefined || Number.isNaN(v)) return '—';
    return (Number(v) * 100).toFixed(d) + '%';
  },
  int(v) { return String(Math.round(Number(v))); },
  minus: MINUS,
  /** Truncate a word for an axis label, with a real ellipsis. */
  trunc(s, n = 14) {
    const str = String(s);
    return str.length <= n ? str : str.slice(0, n - 1) + '…';
  },
};

export function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
  ));
}

/* ── DOM ──────────────────────────────────────────────────────────────── */

/**
 * el('div', { class: 'card', text: 'hi', onclick: fn }, child, child)
 * Props: class, text, html, style (object), data (object), on* (listener),
 * anything else becomes an attribute.
 */
export function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'class') node.className = v;
    else if (k === 'text') node.textContent = v;
    else if (k === 'html') node.innerHTML = v;
    else if (k === 'style' && typeof v === 'object') Object.assign(node.style, v);
    else if (k === 'data' && typeof v === 'object') Object.assign(node.dataset, v);
    else if (k.startsWith('on') && typeof v === 'function') node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? '' : v);
  }
  for (const c of children.flat(Infinity)) {
    if (c === null || c === undefined || c === false) continue;
    node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return node;
}

/** Replace an element's children in one shot. */
export function fill(node, ...children) {
  node.replaceChildren(...children.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false));
  return node;
}

/* ── math bits (rendering only — real linear algebra lives in NumPy) ──── */

export const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
export const lerp = (a, b, t) => a + (b - a) * t;
