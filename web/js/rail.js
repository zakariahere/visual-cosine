/* ── COSINE · rail ───────────────────────────────────────────────────────
   The signature element. One strip, every dimension of the vector at once:
   384 cells, flush edge to edge, three of them lit because those three are
   the ones you're currently looking at. The other 381 are still there — that
   is the whole argument of the instrument.

   Rows: A · B (when set) · the elementwise product from state.pair.products.
   Cell = a signed bar off a hairline zero baseline, filled with diverging().
   Band above the cells = the lit axis markers (raw) or the PC1 loading
   profile (pca), so you can see what the current view actually leans on.
   ───────────────────────────────────────────────────────────────────────── */

import { state, on, actions } from './store.js';
import {
  palette, fitCanvas, onResize, localPoint, tooltip, fmt, el, fill,
  diverging, tween, escapeHtml, clamp,
} from './kit.js';

const SLOTS = ['X', 'Y', 'Z'];

const BAND_H  = 26;   // lit markers (raw) / loading profile (pca)
const CAP_H   = 15;   // caption line above each strip
const ROW_GAP = 12;
const RULER_H = 18;   // dimension ruler along the bottom

const pad3 = (i) => String(i).padStart(3, '0');

/** Largest |value| in a row, never zero (it is a divisor). */
function maxAbs(arr) {
  let m = 0;
  for (let i = 0; i < arr.length; i++) {
    const v = Math.abs(arr[i]);
    if (v > m) m = v;
  }
  return m > 0 ? m : 1;
}

/**
 * Cell edges for n cells across w px: every cell is floor(w/n) wide and the
 * remainder is spread evenly (Bresenham), so the strip is flush at both ends.
 * Under 1px per cell the canvas keeps its 384px min-width and the rail scrolls.
 */
function buildEdges(w, n) {
  const edges = new Int32Array(n + 1);
  const base = Math.max(1, Math.floor(w / n));
  const rem = Math.max(0, w - base * n);
  let acc = 0;
  let err = 0;
  for (let i = 0; i < n; i++) {
    edges[i] = acc;
    let cw = base;
    err += rem;
    if (err >= n) { err -= n; cw += 1; }
    acc += cw;
  }
  edges[n] = acc;
  return edges;
}

/** Which cell covers x. −1 outside the strip. */
function cellAt(edges, x) {
  const n = edges.length - 1;
  if (!(x >= edges[0]) || x >= edges[n]) return -1;
  let lo = 0;
  let hi = n - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (x < edges[mid]) hi = mid - 1;
    else if (x >= edges[mid + 1]) lo = mid + 1;
    else return mid;
  }
  return -1;
}

export function mount(root) {
  /* ── DOM ──────────────────────────────────────────────────────────── */

  const hint = el('p', { class: 'card__hint num' });
  const nextLetter = el('b', { class: 'rail__slot', text: SLOTS[0] });
  const nextEl = el('p', { class: 'rail__next' },
    el('span', { text: 'next click sets ' }), nextLetter);

  const head = el('div', { class: 'card__head' },
    el('h2', { class: 'card__title', text: 'The rail' }),
    hint,
    nextEl,
  );

  const canvas = el('canvas', {
    class: 'rail__canvas',
    tabindex: '0',
    'aria-label': 'Dimension rail. Arrow keys move the cursor along the dimensions, Enter sets the next axis.',
    'aria-describedby': 'rail-readout',
    data: { rows: '1' },
  });
  const scroll = el('div', { class: 'rail__scroll' }, canvas);
  const readout = el('p', { class: 'rail__readout', id: 'rail-readout' });
  const emptyBox = el('p', { class: 'empty' });
  const body = el('div', { class: 'card__body rail__body' }, scroll, readout, emptyBox);

  fill(root, head, body);

  /* ── local state ──────────────────────────────────────────────────── */

  const off = document.createElement('canvas');   // static layer, blitted per paint

  let nextSlot = 0;          // the slot the next click will set: X → Y → Z
  let rows = [];             // [{ key, role, word, values, max, tail }]
  let edges = null;
  let geom = null;
  let anim = 1;              // 0→1 bar growth on a data change
  let cancelAnim = () => {};
  let hoverIdx = -1;
  let cursorIdx = -1;        // keyboard cursor
  let lastTip = '';
  let lastSig = '';
  let lastW = -1, lastH = -1, lastDpr = -1, lastN = -1;
  let staticDirty = true;
  let frame = 0;
  let fontCache = null;

  const dimCount = () => Math.max(1, state.dim || 384);

  function fonts() {
    if (fontCache) return fontCache;
    const cs = getComputedStyle(document.documentElement);
    fontCache = {
      word: cs.getPropertyValue('--font-word').trim() || 'serif',
      num: cs.getPropertyValue('--font-num').trim() || 'monospace',
      ui: cs.getPropertyValue('--font-ui').trim() || 'sans-serif',
    };
    return fontCache;
  }

  const valueAt = (r, i) => (i < r.values.length ? r.values[i] : 0);

  /* ── model ────────────────────────────────────────────────────────── */

  function buildRows() {
    const out = [];
    const { a, b } = state.selection;
    const A = a !== null && a !== undefined ? state.items[a] : null;
    const B = b !== null && b !== undefined ? state.items[b] : null;

    if (A && Array.isArray(A.vector)) {
      const m = maxAbs(A.vector);
      out.push({
        key: 'a', role: 'A', word: A.text, values: A.vector, max: m,
        tail: { label: 'max |a|', value: fmt.n(m, 4) },
      });
    }
    if (B && Array.isArray(B.vector)) {
      const m = maxAbs(B.vector);
      out.push({
        key: 'b', role: 'B', word: B.text, values: B.vector, max: m,
        tail: { label: 'max |b|', value: fmt.n(m, 4) },
      });
    }
    const pair = state.pair;
    if (A && B && pair && Array.isArray(pair.products)) {
      const m = Number(pair.maxAbsProduct) > 0 ? Number(pair.maxAbsProduct) : maxAbs(pair.products);
      out.push({
        key: 'p', role: null, word: null, values: pair.products, max: m,
        tail: { label: 'sums to', value: fmt.signed(pair.dot, 4) },
      });
    }
    return out;
  }

  function signature() {
    const { a, b } = state.selection;
    return `${a}|${b}|${state.pair ? state.pair.dot : 'x'}|${state.items.length}`;
  }

  /* ── geometry ─────────────────────────────────────────────────────── */

  function computeGeom(w, h, nRows) {
    const usable = h - BAND_H - RULER_H - ROW_GAP * (nRows - 1);
    const block = Math.max(26, Math.floor(usable / nRows));
    const bands = [];
    let y = BAND_H;
    for (let i = 0; i < nRows; i++) {
      const stripH = Math.max(10, block - CAP_H);
      bands.push({
        capBase: y + CAP_H - 4,
        y0: y + CAP_H,
        h: stripH,
        mid: Math.round(y + CAP_H + stripH / 2),
      });
      y += block + ROW_GAP;
    }
    return { w, h, bands, rulerTop: h - RULER_H };
  }

  /* ── painting ─────────────────────────────────────────────────────── */

  function drawLoadingBand(g, w, p, F, n) {
    if (state.projection.method !== 'pca') return;
    const L = state.loadings && state.loadings[0];
    if (!L || !L.length) return;

    let m = 0;
    for (let i = 0; i < n && i < L.length; i++) {
      const v = Math.abs(L[i]);
      if (v > m) m = v;
    }
    if (!(m > 0)) return;

    const bot = BAND_H - 3;
    const top = 3;
    const hh = bot - top;

    g.beginPath();
    g.moveTo(edges[0], bot);
    for (let i = 0; i < n; i++) {
      const v = i < L.length ? Math.abs(L[i]) / m : 0;
      const y = bot - v * hh;
      g.lineTo(edges[i], y);
      g.lineTo(edges[i + 1], y);
    }
    g.lineTo(edges[n], bot);
    g.closePath();
    g.globalAlpha = 0.20;
    g.fillStyle = p.ink;
    g.fill();
    g.globalAlpha = 0.30;
    g.strokeStyle = p.ink;
    g.lineWidth = 1;
    g.stroke();
    g.globalAlpha = 1;

    if (w < 260) return;
    const label = state.axisLabels[0] || 'PC1';
    g.textBaseline = 'alphabetic';
    g.font = `500 10px ${F.num}`;
    const lw = g.measureText(label).width;
    g.font = `500 10px ${F.ui}`;
    const tail = ' weight per dimension';
    const tw = g.measureText(tail).width;

    g.fillStyle = p.surface;
    g.fillRect(0, 0, lw + tw + 10, 14);
    g.font = `500 10px ${F.num}`;
    g.fillStyle = p.ink2;
    g.fillText(label, 0, 11);
    g.font = `500 10px ${F.ui}`;
    g.fillStyle = p.muted;
    g.fillText(tail, lw, 11);
  }

  function drawRow(g, w, p, F, r, band, n) {
    const half = band.h / 2 - 1;

    // faint full-cell wash — the strip stays a continuous band even where the
    // magnitudes are tiny
    g.globalAlpha = 0.13;
    for (let i = 0; i < n; i++) {
      const t = clamp(valueAt(r, i) / r.max, -1, 1);
      g.fillStyle = diverging(t);
      g.fillRect(edges[i], band.y0, edges[i + 1] - edges[i], band.h);
    }
    g.globalAlpha = 1;

    // signed bars off the zero baseline
    for (let i = 0; i < n; i++) {
      const t = clamp(valueAt(r, i) / r.max, -1, 1);
      const bh = Math.max(1, Math.abs(t) * half) * anim;
      if (bh <= 0) continue;
      g.fillStyle = diverging(t);
      const x = edges[i];
      const cw = edges[i + 1] - x;
      if (t >= 0) g.fillRect(x, band.mid - bh, cw, bh);
      else g.fillRect(x, band.mid, cw, bh);
    }

    // the hairline zero
    g.globalAlpha = 0.9;
    g.fillStyle = p.axis;
    g.fillRect(0, band.mid, w, 1);
    g.globalAlpha = 1;

    /* caption */
    const cy = band.capBase - 4;
    if (r.key === 'p') {
      g.beginPath(); g.arc(5, cy, 4, Math.PI / 2, Math.PI * 1.5); g.fillStyle = p.a; g.fill();
      g.beginPath(); g.arc(5, cy, 4, Math.PI * 1.5, Math.PI / 2); g.fillStyle = p.b; g.fill();
    } else {
      g.beginPath(); g.arc(5, cy, 4, 0, Math.PI * 2);
      g.fillStyle = r.key === 'a' ? p.a : p.b;
      g.fill();
    }

    g.textAlign = 'left';
    g.textBaseline = 'alphabetic';
    let x = 15;
    if (r.key === 'p') {
      g.font = `500 11px ${F.num}`;
      g.fillStyle = p.ink2;
      g.fillText('a × b', x, band.capBase);
      x += g.measureText('a × b').width + 8;
      g.font = `500 10px ${F.ui}`;
      g.fillStyle = p.muted;
      g.fillText('elementwise product', x, band.capBase);
    } else {
      g.font = `700 11px ${F.ui}`;
      g.fillStyle = r.key === 'a' ? p.a : p.b;
      g.fillText(r.role, x, band.capBase);
      x += g.measureText(r.role).width + 7;
      g.font = `500 13px ${F.word}`;
      g.fillStyle = p.ink;
      g.fillText(fmt.trunc(r.word, 28), x, band.capBase);
    }

    // right-hand tail: the honest scale for this row
    g.textAlign = 'right';
    g.font = `500 11px ${F.num}`;
    g.fillStyle = p.ink2;
    g.fillText(r.tail.value, w, band.capBase);
    const vw = g.measureText(r.tail.value).width;
    g.font = `500 10px ${F.ui}`;
    g.fillStyle = p.muted;
    g.fillText(r.tail.label, w - vw - 6, band.capBase);
    g.textAlign = 'left';
  }

  function drawLit(g, w, p, F, n) {
    if (state.projection.method !== 'raw') return;
    const axes = state.projection.axes || [];
    const marks = [];

    for (let k = 0; k < 3; k++) {
      const d = Number(axes[k]);
      if (!Number.isFinite(d) || d < 0 || d >= n) continue;
      const x0 = edges[d];
      const cw = Math.max(1, edges[d + 1] - x0);

      g.globalAlpha = 0.16;
      g.fillStyle = p.ink;
      g.fillRect(x0, BAND_H, cw, geom.rulerTop - BAND_H);
      g.globalAlpha = 1;

      const cx = x0 + cw / 2;
      g.fillStyle = p.ink;
      g.fillRect(Math.round(cx) - 1, BAND_H - 11, 2, 11);
      marks.push({ k, d, cx });
    }
    if (!marks.length) return;

    // labels: desired centre = the cell, pushed apart when they collide
    for (const m of marks) {
      g.font = `700 10px ${F.ui}`;
      m.slotW = g.measureText(SLOTS[m.k]).width;
      g.font = `500 11px ${F.num}`;
      m.total = m.slotW + 5 + g.measureText(pad3(m.d)).width;
    }
    marks.sort((u, v) => u.cx - v.cx);

    let prev = -8;
    for (const m of marks) {
      m.left = Math.max(prev + 8, m.cx - m.total / 2);
      prev = m.left + m.total;
    }
    let limit = w;
    for (let i = marks.length - 1; i >= 0; i--) {
      if (marks[i].left + marks[i].total > limit) marks[i].left = limit - marks[i].total;
      limit = marks[i].left - 8;
    }
    if (marks[0].left < 0) marks[0].left = 0;

    const base = BAND_H - 14;
    for (const m of marks) {
      const mid = m.left + m.total / 2;
      if (Math.abs(mid - m.cx) > 3) {
        g.globalAlpha = 0.5;
        g.strokeStyle = p.axis;
        g.lineWidth = 1;
        g.beginPath();
        g.moveTo(mid, base + 2);
        g.lineTo(m.cx, BAND_H - 11);
        g.stroke();
        g.globalAlpha = 1;
      }
      g.textAlign = 'left';
      g.font = `700 10px ${F.ui}`;
      g.fillStyle = p.muted;
      g.fillText(SLOTS[m.k], m.left, base);
      g.font = `500 11px ${F.num}`;
      g.fillStyle = p.ink;
      g.fillText(pad3(m.d), m.left + m.slotW + 5, base);
    }
  }

  function drawRuler(g, w, p, F, n) {
    const top = geom.rulerTop;
    g.fillStyle = p.axis;
    for (let d = 0; d < n; d += 32) {
      const cx = (edges[d] + edges[d + 1]) / 2;
      g.fillRect(Math.round(cx), top, 1, 4);
    }
    g.font = `400 10px ${F.num}`;
    g.fillStyle = p.muted;
    g.textBaseline = 'top';
    const ticks = [];
    for (let d = 0; d < n - 32; d += 64) ticks.push(d);
    ticks.push(n - 1);
    for (const d of ticks) {
      const cx = (edges[d] + edges[d + 1]) / 2;
      if (d === 0) g.textAlign = 'left';
      else if (d === n - 1) g.textAlign = 'right';
      else g.textAlign = 'center';
      g.fillText(String(d), d === 0 ? 0 : d === n - 1 ? w : cx, top + 6);
    }
    g.textAlign = 'left';
    g.textBaseline = 'alphabetic';
  }

  function renderStatic(w, h, dpr) {
    const dw = Math.max(1, Math.round(w * dpr));
    const dh = Math.max(1, Math.round(h * dpr));
    if (off.width !== dw) off.width = dw;
    if (off.height !== dh) off.height = dh;

    const g = off.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);

    const p = palette();
    const F = fonts();
    const n = dimCount();

    drawLoadingBand(g, w, p, F, n);
    for (let i = 0; i < rows.length; i++) drawRow(g, w, p, F, rows[i], geom.bands[i], n);
    drawLit(g, w, p, F, n);
    drawRuler(g, w, p, F, n);
  }

  function drawCursor(ctx, w, idx, strong) {
    const p = palette();
    const F = fonts();
    const x = edges[idx];
    const cw = Math.max(1, edges[idx + 1] - x);
    const top = BAND_H;
    const bottom = geom.rulerTop;

    ctx.globalAlpha = strong ? 0.26 : 0.18;
    ctx.fillStyle = p.ink;
    ctx.fillRect(x, top, cw, bottom - top);
    ctx.globalAlpha = 1;

    ctx.strokeStyle = p.ink;
    ctx.lineWidth = 1;
    ctx.strokeRect(x - 0.5, top - 0.5, cw + 1, bottom - top + 1);

    // the readout chip, hard against the ruler
    const label = pad3(idx);
    ctx.font = `500 10px ${F.num}`;
    const tw = ctx.measureText(label).width;
    const bw = tw + 10;
    const bx = clamp(x + cw / 2 - bw / 2, 0, Math.max(0, w - bw));
    ctx.fillStyle = p.ink;
    ctx.fillRect(bx, bottom + 1, bw, 14);
    ctx.fillStyle = p.surface;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillText(label, bx + bw / 2, bottom + 3);
    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';
  }

  function paint() {
    const { ctx, w, h, dpr } = fitCanvas(canvas);
    if (!rows.length) return;
    const n = dimCount();

    if (w !== lastW || n !== lastN) {
      edges = buildEdges(w, n);
      lastW = w;
      lastN = n;
      staticDirty = true;
    }
    if (h !== lastH || dpr !== lastDpr) {
      lastH = h;
      lastDpr = dpr;
      staticDirty = true;
    }
    geom = computeGeom(w, h, rows.length);
    if (!edges) edges = buildEdges(w, n);

    if (staticDirty) {
      renderStatic(w, h, dpr);
      staticDirty = false;
    }
    ctx.drawImage(off, 0, 0, w, h);

    // the pointer is the more recent input, so it wins the highlight
    if (hoverIdx >= 0) drawCursor(ctx, w, hoverIdx, false);
    else if (cursorIdx >= 0) drawCursor(ctx, w, cursorIdx, true);
  }

  function schedule() {
    if (frame) return;
    frame = requestAnimationFrame(() => { frame = 0; paint(); });
  }

  function repaintAll() {
    staticDirty = true;
    schedule();
  }

  /* ── readout + tooltip ────────────────────────────────────────────── */

  function tipHtml(i) {
    const lines = rows.map((r) => {
      const dt = r.word !== null
        ? `<dt class="tt-word">${escapeHtml(fmt.trunc(r.word, 22))}</dt>`
        : '<dt class="num">a × b</dt>';
      return `${dt}<dd>${fmt.signed(valueAt(r, i), 4)}</dd>`;
    }).join('');
    const axes = state.projection.axes || [];
    const lit = state.projection.method === 'raw' ? axes.indexOf(i) : -1;
    return `<div><span class="tt-key">dimension</span> <span class="tt-num">${pad3(i)}</span></div>`
      + `<dl>${lines}</dl>`
      + (lit >= 0 ? `<div class="tt-key">currently axis <span class="tt-num">${SLOTS[lit]}</span></div>` : '')
      + `<div class="tt-key">click sets axis <span class="tt-num">${SLOTS[nextSlot]}</span></div>`;
  }

  function showReadout(i) {
    const parts = [
      el('span', { class: 'rail__k', text: 'dim' }),
      el('span', { class: 'num rail__v', text: pad3(i) }),
    ];
    for (const r of rows) {
      parts.push(r.word !== null
        ? el('span', { class: 'word rail__w', text: fmt.trunc(r.word, 18) })
        : el('span', { class: 'num rail__k', text: 'a × b' }));
      parts.push(el('span', { class: 'num rail__v', text: fmt.signed(valueAt(r, i), 4) }));
    }
    fill(readout, parts);
  }

  function resetReadout() {
    const pca = state.projection.method === 'pca';
    fill(readout,
      el('span', { class: 'rail__k', text: rows.length ? 'Hover a cell for its numbers · click sets axis ' : 'Click a cell to set axis ' }),
      el('span', { class: 'rail__slot', text: SLOTS[nextSlot] }),
      el('span', { class: 'rail__k', text: pca ? ' and switches the view to raw dims' : '' }),
    );
  }

  function updateHeader() {
    hint.textContent = `${dimCount()} dimensions · showing 3`;
    nextLetter.textContent = SLOTS[nextSlot];
    if (hoverIdx < 0 && cursorIdx < 0) resetReadout();
  }

  /* ── interaction ──────────────────────────────────────────────────── */

  function commit(i) {
    const slot = nextSlot;
    nextSlot = (nextSlot + 1) % 3;
    updateHeader();
    if (hoverIdx >= 0) {
      lastTip = tipHtml(hoverIdx);
    }
    try {
      const r = actions.setAxis(slot, i);
      if (r && typeof r.catch === 'function') r.catch(() => {});
    } catch { /* the store reports its own failures on the status line */ }
  }

  canvas.addEventListener('pointermove', (ev) => {
    if (!rows.length || !edges) return;
    const { x } = localPoint(canvas, ev);
    const i = cellAt(edges, x);
    if (i !== hoverIdx) {
      hoverIdx = i;
      lastTip = i >= 0 ? tipHtml(i) : '';
      if (i >= 0) showReadout(i);
      else if (cursorIdx >= 0) showReadout(cursorIdx);
      else resetReadout();
      schedule();
    }
    if (i >= 0) tooltip.show(ev.clientX, ev.clientY, lastTip);
    else tooltip.hide();
  });

  canvas.addEventListener('pointerleave', () => {
    if (hoverIdx === -1) return;
    hoverIdx = -1;
    tooltip.hide();
    if (cursorIdx >= 0) showReadout(cursorIdx);
    else resetReadout();
    schedule();
  });

  canvas.addEventListener('pointerdown', () => { cursorIdx = -1; });

  canvas.addEventListener('click', (ev) => {
    if (!rows.length || !edges) return;
    const { x } = localPoint(canvas, ev);
    const i = cellAt(edges, x);
    if (i >= 0) commit(i);
  });

  const MOVES = new Set(['ArrowLeft', 'ArrowRight', 'PageUp', 'PageDown', 'Home', 'End']);

  function defaultCursor() {
    const axes = state.projection.axes || [];
    const d = Number(axes[0]);
    return Number.isFinite(d) && d >= 0 && d < dimCount() ? d : 0;
  }

  function moveCursor(next) {
    const n = dimCount();
    cursorIdx = clamp(Math.round(next), 0, n - 1);
    showReadout(cursorIdx);
    if (edges) {
      const left = edges[cursorIdx];
      const right = edges[cursorIdx + 1];
      if (left < scroll.scrollLeft) scroll.scrollLeft = Math.max(0, left - 8);
      else if (right > scroll.scrollLeft + scroll.clientWidth) {
        scroll.scrollLeft = right - scroll.clientWidth + 8;
      }
      const box = canvas.getBoundingClientRect();
      tooltip.show(box.left + (left + right) / 2, box.top + BAND_H, tipHtml(cursorIdx));
    }
    schedule();
  }

  canvas.addEventListener('keydown', (ev) => {
    if (!rows.length) return;
    const n = dimCount();
    if (cursorIdx < 0 && MOVES.has(ev.key)) {
      moveCursor(defaultCursor());
      ev.preventDefault();
      return;
    }
    const cur = cursorIdx < 0 ? defaultCursor() : cursorIdx;
    let handled = true;
    switch (ev.key) {
      case 'ArrowRight': moveCursor(cur + (ev.shiftKey ? 8 : 1)); break;
      case 'ArrowLeft':  moveCursor(cur - (ev.shiftKey ? 8 : 1)); break;
      case 'PageDown':   moveCursor(cur + 32); break;
      case 'PageUp':     moveCursor(cur - 32); break;
      case 'Home':       moveCursor(0); break;
      case 'End':        moveCursor(n - 1); break;
      case 'Enter':
      case ' ':
        if (cursorIdx < 0) { moveCursor(cur); break; }
        commit(cursorIdx);
        if (edges) {
          const box = canvas.getBoundingClientRect();
          tooltip.show(
            box.left + (edges[cursorIdx] + edges[cursorIdx + 1]) / 2,
            box.top + BAND_H,
            tipHtml(cursorIdx),
          );
        }
        break;
      case 'Escape':
        cursorIdx = -1;
        tooltip.hide();
        if (hoverIdx < 0) resetReadout();
        schedule();
        break;
      default: handled = false;
    }
    if (handled) ev.preventDefault();
  });

  canvas.addEventListener('focus', () => {
    if (!rows.length || cursorIdx >= 0) return;
    if (canvas.matches(':focus-visible')) {
      cursorIdx = defaultCursor();
      showReadout(cursorIdx);
      schedule();
    }
  });

  canvas.addEventListener('blur', () => {
    if (cursorIdx < 0) return;
    cursorIdx = -1;
    tooltip.hide();
    if (hoverIdx < 0) resetReadout();
    schedule();
  });

  /* ── refresh ──────────────────────────────────────────────────────── */

  function refresh(force) {
    rows = buildRows();
    const sig = signature();
    const changed = force || sig !== lastSig;
    lastSig = sig;

    const has = rows.length > 0;
    scroll.hidden = !has;
    readout.hidden = !has;
    emptyBox.hidden = has;

    if (!has) {
      cancelAnim();
      hoverIdx = -1;
      cursorIdx = -1;
      tooltip.hide();
      if (state.items.length) {
        fill(emptyBox,
          'Select a word to see its ',
          el('b', { class: 'num', text: String(dimCount()) }),
          ' numbers.');
      } else {
        fill(emptyBox,
          'Nothing embedded yet. Add a few words on the left, then pick one — every ',
          el('b', { class: 'num', text: String(dimCount()) }),
          ' of its dimensions shows up here at once.');
      }
      updateHeader();
      return;
    }

    canvas.dataset.rows = String(rows.length);
    updateHeader();
    if (hoverIdx >= 0) showReadout(hoverIdx);
    else if (cursorIdx >= 0) showReadout(cursorIdx);

    staticDirty = true;
    cancelAnim();
    if (changed) {
      anim = 0;
      cancelAnim = tween(240, (t) => {
        anim = t;
        staticDirty = true;
        paint();
      });
    } else {
      anim = 1;
      schedule();
    }
  }

  /* ── wiring ───────────────────────────────────────────────────────── */

  on('lexicon', () => refresh(true));
  on('selection', () => refresh(false));
  on('pair', () => refresh(false));
  on('projection', () => { updateHeader(); repaintAll(); });
  on('theme', () => { repaintAll(); });

  onResize(canvas, () => { staticDirty = true; paint(); });

  if (document.fonts && document.fonts.ready) {
    document.fonts.ready.then(() => { fontCache = null; repaintAll(); }).catch(() => {});
  }

  refresh(true);
}
