/* ── COSINE · dotlab ─────────────────────────────────────────────────────
   The payoff panel. 384 multiplications, one number.

   Three stacked blocks, all reading the same `state.pair`:
     1. readout   — the cosine as a hero number, its definition row, a verdict
     2. angle dial — the same number as geometry: two rays, one swept arc
     3. ledger    — every product as a bar, the cumulative sum drawn over them,
                    ending exactly on the number in block 1.
   The sort toggle is the argument: order the bars by contribution and the
   cumsum goes concave — you can see how few dimensions did the work.
   ───────────────────────────────────────────────────────────────────────── */

import { state, on, actions } from './store.js';
import {
  palette, fitCanvas, onResize, tooltip, fmt, el, fill, escapeHtml,
  alpha, mix, clamp, lerp, tween, prefersReducedMotion,
} from './kit.js';

const BY_DIM = 'dimension';
const BY_CONTRIB = 'contribution';
const MS = 240;

/* ── small helpers ────────────────────────────────────────────────────── */

let _fonts = null;
/** Font stacks read from the tokens, so canvas type matches DOM type. */
function fonts() {
  if (_fonts) return _fonts;
  const cs = getComputedStyle(document.documentElement);
  const pick = (v, fb) => cs.getPropertyValue(v).trim() || fb;
  _fonts = {
    word: pick('--font-word', 'Georgia, serif'),
    num: pick('--font-num', 'ui-monospace, monospace'),
    ui: pick('--font-ui', 'system-ui, sans-serif'),
  };
  return _fonts;
}

/** Plain-language reading of the angle — the bands are fixed by the spec. */
function band(deg) {
  if (!Number.isFinite(deg)) return '';
  if (deg < 25) return 'nearly the same direction';
  if (deg < 60) return 'clearly related';
  if (deg < 85) return 'loosely related';
  if (deg < 95) return 'essentially unrelated — orthogonal';
  return 'pointing apart';
}

const numSpan = (text) => el('span', { class: 'num', text });
const crisp = (v) => Math.round(v) + 0.5;

/** Order the dimensions, then run the sum along that order. */
function buildView(pair, mode) {
  const prod = pair.products || [];
  const n = prod.length;
  let order = new Array(n);
  for (let i = 0; i < n; i++) order[i] = i;
  if (mode === BY_CONTRIB) order.sort((x, y) => prod[y] - prod[x] || x - y);

  const pos = new Int32Array(n);
  const cum = new Float64Array(n);
  let run = 0;
  for (let k = 0; k < n; k++) {
    const d = order[k];
    pos[d] = k;
    run += prod[d];
    cum[k] = run;
  }
  // Float32 came from NumPy; land the line on the number the readout shows.
  if (n) cum[n - 1] = pair.dot;

  let lo = 0;
  let hi = 0;
  for (let k = 0; k < n; k++) {
    if (cum[k] < lo) lo = cum[k];
    if (cum[k] > hi) hi = cum[k];
  }
  return { order, pos, cum, n, lo, hi };
}

/** Counts + "how few dimensions" statistic. Cheap reads of fetched arrays. */
function buildStats(pair) {
  const prod = pair.products || [];
  const n = prod.length;
  let nPos = 0;
  let nNeg = 0;
  const positives = [];
  for (let i = 0; i < n; i++) {
    const v = prod[i];
    if (v > 0) { nPos++; positives.push(v); } else if (v < 0) nNeg++;
  }
  positives.sort((x, y) => y - x);
  const posSum = Number.isFinite(pair.posSum) ? pair.posSum : positives.reduce((a, b) => a + b, 0);
  const target = 0.5 * posSum;
  let run = 0;
  let halfK = 0;
  for (const v of positives) {
    if (run >= target) break;
    run += v;
    halfK++;
  }
  return { n, nPos, nNeg, halfK: posSum > 0 ? halfK : 0 };
}

/* ── module ───────────────────────────────────────────────────────────── */

export function mount(root) {
  /* local state — nothing leaks to the window */
  let sortMode = BY_DIM;
  let view = null;
  let prevView = null;
  let morph = 1;      // 0 → 1 while the bars slide between two orders
  let reveal = 1;     // 0 → 1 while the cumulative sum assembles left→right
  let dialDeg = 0;    // animated θ
  let hoverPos = -1;  // position in the current order, not a dimension index
  let stats = null;
  let pairKey = '';   // which selection the numbers on screen belong to
  let cancelMorph = null;
  let cancelReveal = null;
  let cancelDial = null;

  /* ── DOM ────────────────────────────────────────────────────────────── */

  const hint = el('p', { class: 'card__hint', text: `${state.dim} terms` });
  const head = el('div', { class: 'card__head' },
    el('h2', { class: 'card__title', text: 'Dot product' }),
    hint);

  const pendingBox = el('div', { class: 'dl-pending' });
  const emptyBox = el('div', { class: 'dl-empty' },
    el('p', { class: 'empty' },
      'Pick two words — click them in ', el('b', { text: 'the space' }),
      ', or in ', el('b', { text: 'the matrix' }), '.'),
    pendingBox);

  /* 1 · readout */
  const chipA = el('span', { class: 'chip chip--a dl-chip' });
  const chipB = el('span', { class: 'chip chip--b dl-chip' });
  const clearBtn = el('button', {
    class: 'btn btn--ghost btn--sm dl-clear', type: 'button', text: 'Clear pair',
    onclick: () => actions.clearSelection(),
  });
  const wordsRow = el('div', { class: 'dl-words' },
    chipA, el('span', { class: 'num dl-vs', text: '·' }), chipB, clearBtn);

  const heroVal = el('div', { class: 'num dl-hero__val', text: '—' });
  const hero = el('div', { class: 'dl-hero' },
    el('span', { class: 'label', text: 'cosine' }), heroVal);

  const ddDot = el('dd', { class: 'num', text: '—' });
  const ddNormA = el('dd', { class: 'num', text: '—' });
  const ddNormB = el('dd', { class: 'num', text: '—' });
  const ddTheta = el('dd', { class: 'num', text: '—' });
  const def = (term, dd) => el('div', { class: 'dl-def' },
    el('dt', { class: 'num', text: term }), dd);
  const defs = el('dl', { class: 'dl-defs' },
    def('a·b', ddDot), def('‖a‖', ddNormA), def('‖b‖', ddNormB), def('θ', ddTheta));

  const verdict = el('p', { class: 'dl-verdict' });

  const readout = el('section', { class: 'dl-block' },
    wordsRow,
    el('div', { class: 'dl-readout' }, hero, defs),
    verdict);

  /* 2 · angle dial */
  const dialHint = el('span', { class: 'num dl-hint', text: '—' });
  const dialCanvas = el('canvas', {
    class: 'dl-dial', role: 'img',
    'aria-label': 'Angle dial — waiting for a pair.',
  });
  const dialBlock = el('section', { class: 'dl-block' },
    el('div', { class: 'dl-head' },
      el('span', { class: 'label', text: 'angle' }), dialHint),
    dialCanvas);

  /* 3 · ledger */
  const segDim = el('button', {
    class: 'seg__opt', type: 'button', 'aria-pressed': 'true', text: 'by dimension',
    onclick: () => setSort(BY_DIM),
  });
  const segContrib = el('button', {
    class: 'seg__opt', type: 'button', 'aria-pressed': 'false', text: 'by contribution',
    onclick: () => setSort(BY_CONTRIB),
  });
  const seg = el('div', { class: 'seg dl-seg', role: 'group', 'aria-label': 'Ledger order' },
    segDim, segContrib);

  const ledgerHint = el('span', { class: 'num dl-hint', text: `${state.dim} × a[i]·b[i]` });
  const ledgerCanvas = el('canvas', {
    class: 'dl-ledger', tabindex: '0', role: 'img',
    'aria-label': 'Contribution ledger — waiting for a pair.',
  });
  const caption = el('p', { class: 'dl-caption' });
  const live = el('p', { class: 'sr-only', 'aria-live': 'polite' });

  const listPos = el('ol', { class: 'dl-list' });
  const listNeg = el('ol', { class: 'dl-list' });
  const sumPos = el('span', { class: 'num dl-sum', text: '—' });
  const sumNeg = el('span', { class: 'num dl-sum', text: '—' });
  const tops = el('div', { class: 'dl-tops' },
    el('div', { class: 'dl-top dl-top--pos' },
      el('div', { class: 'dl-top__head' },
        el('span', { class: 'label' }, 'top ', el('span', { class: 'num', text: '8' }), ' adds'), sumPos),
      listPos),
    el('div', { class: 'dl-top dl-top--neg' },
      el('div', { class: 'dl-top__head' },
        el('span', { class: 'label' }, 'top ', el('span', { class: 'num', text: '8' }), ' subtracts'), sumNeg),
      listNeg));

  const ledgerBlock = el('section', { class: 'dl-block' },
    el('div', { class: 'dl-head' },
      el('span', { class: 'label', text: 'ledger' }), ledgerHint, seg),
    ledgerCanvas, caption, live, tops);

  const content = el('div', { class: 'dl-content' }, readout, dialBlock, ledgerBlock);
  const wrap = el('div', { class: 'dotlab' }, emptyBox, content);
  fill(root, head, el('div', { class: 'card__body' }, wrap));

  /* ── the two words, whatever the state ──────────────────────────────── */

  function pairWords() {
    const { a, b } = state.selection;
    const ia = a !== null && a !== undefined ? state.items[a] : null;
    const ib = b !== null && b !== undefined ? state.items[b] : null;
    return {
      a: ia ? ia.text : 'a',
      b: ib ? ib.text : 'b',
      va: ia ? ia.vector : null,
      vb: ib ? ib.vector : null,
    };
  }

  /* ── angle dial ─────────────────────────────────────────────────────── */

  function drawDial() {
    const { ctx, w, h } = fitCanvas(dialCanvas);
    const p = state.pair;
    if (!p || w < 60 || h < 60) return;

    const pal = palette();
    const f = fonts();
    const wd = pairWords();
    const rad = (dialDeg * Math.PI) / 180;

    const ox = w / 2;
    const oy = h - 22;
    const R = Math.min(w * 0.5 - 56, oy - 40);
    if (R < 26) return;

    /* reference semicircle */
    ctx.lineWidth = 1;
    ctx.strokeStyle = pal.grid;
    ctx.beginPath();
    ctx.arc(ox, oy, R, Math.PI, 0);
    ctx.stroke();

    /* the 90° reference — the orthogonal line every cosine is measured against */
    ctx.save();
    ctx.setLineDash([3, 4]);
    ctx.strokeStyle = pal.axis;
    ctx.beginPath();
    ctx.moveTo(crisp(ox), oy);
    ctx.lineTo(crisp(ox), oy - R - 6);
    ctx.stroke();
    ctx.restore();

    ctx.textBaseline = 'alphabetic';
    ctx.textAlign = 'right';
    ctx.fillStyle = pal.muted;
    ctx.font = `500 10px ${f.ui}`;
    ctx.fillText('orthogonal', ox - 7, oy - R - 20);
    ctx.font = `500 10px ${f.num}`;
    ctx.fillText('90°', ox - 7, oy - R - 8);

    /* the swept angle */
    const rSweep = R * 0.52;
    ctx.beginPath();
    ctx.moveTo(ox, oy);
    ctx.arc(ox, oy, rSweep, 0, -rad, true);
    ctx.closePath();
    ctx.fillStyle = alpha(mix(pal.a, pal.b, 0.5), 0.18);
    ctx.fill();
    ctx.beginPath();
    ctx.arc(ox, oy, rSweep, 0, -rad, true);
    ctx.strokeStyle = alpha(pal.ink, 0.32);
    ctx.lineWidth = 1;
    ctx.stroke();

    /* the two rays */
    const ray = (ang, colour, word) => {
      const dx = Math.cos(ang);
      const dy = -Math.sin(ang);
      ctx.strokeStyle = colour;
      ctx.lineWidth = 2.5;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(ox, oy);
      ctx.lineTo(ox + dx * R, oy + dy * R);
      ctx.stroke();
      ctx.fillStyle = colour;
      ctx.beginPath();
      ctx.arc(ox + dx * R, oy + dy * R, 3.5, 0, Math.PI * 2);
      ctx.fill();

      const align = dx > 0.15 ? 'left' : dx < -0.15 ? 'right' : 'left';
      const lx = ox + dx * (R + 10) + (align === 'left' ? 4 : -4);
      const ly = clamp(oy + dy * (R + 10), 12, h - 4);
      ctx.font = `500 13px ${f.word}`;
      ctx.fillStyle = pal.ink;
      ctx.textBaseline = 'middle';
      const text = fmt.trunc(word, 12);
      const tw = ctx.measureText(text).width;
      let x = lx;
      if (align === 'left') x = Math.min(x, w - 4 - tw);
      else x = Math.max(x, 4 + tw);
      ctx.textAlign = align;
      ctx.fillText(text, x, ly);
    };
    ray(0, pal.a, wd.a);
    ray(rad, pal.b, wd.b);

    /* θ, on the bisector */
    const mid = rad / 2;
    const lr = (rSweep + R) / 2;
    ctx.font = `600 12px ${f.num}`;
    ctx.fillStyle = pal.ink;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    const tx = clamp(ox + Math.cos(mid) * lr, 24, w - 24);
    const ty = clamp(oy - Math.sin(mid) * lr, 12, oy - 6);
    ctx.fillText(fmt.deg(dialDeg), tx, ty);

    /* origin */
    ctx.fillStyle = pal.ink2;
    ctx.beginPath();
    ctx.arc(ox, oy, 2.5, 0, Math.PI * 2);
    ctx.fill();
  }

  /* ── ledger ─────────────────────────────────────────────────────────── */

  function geom(w, h) {
    const x0 = 12;
    const x1 = Math.max(x0 + 20, w - 66);
    const top = 12;
    const bot = h - 16;
    return { x0, x1, top, bot, y0: (top + bot) / 2, plotW: x1 - x0 };
  }

  function drawLedger() {
    const { ctx, w, h } = fitCanvas(ledgerCanvas);
    const p = state.pair;
    if (!p || !view || !view.n || w < 80 || h < 60) return;

    const pal = palette();
    const f = fonts();
    const g = geom(w, h);
    const n = view.n;
    const bw = g.plotW / n;
    const barW = Math.max(1, bw * 0.86);
    const half = Math.min(g.y0 - g.top, g.bot - g.y0) - 3;
    const maxAbs = p.maxAbsProduct > 0 ? p.maxAbsProduct : 1;

    /* the cumulative sum gets its own scale, anchored on the same zero */
    const morphing = morph < 1 && prevView;
    const hi = morphing ? Math.max(view.hi, prevView.hi) : view.hi;
    const lo = morphing ? Math.min(view.lo, prevView.lo) : view.lo;
    let cs = Infinity;
    if (hi > 1e-9) cs = Math.min(cs, (g.y0 - g.top - 10) / hi);
    if (lo < -1e-9) cs = Math.min(cs, (g.bot - g.y0 - 10) / -lo);
    if (!Number.isFinite(cs)) cs = 0;
    const yCum = (v) => g.y0 - v * cs;

    /* baseline + the level the line has to land on */
    ctx.save();
    ctx.setLineDash([2, 4]);
    ctx.lineWidth = 1;
    ctx.strokeStyle = alpha(pal.ink, 0.22);
    ctx.beginPath();
    ctx.moveTo(g.x0, crisp(yCum(p.dot)));
    ctx.lineTo(g.x1, crisp(yCum(p.dot)));
    ctx.stroke();
    ctx.restore();

    ctx.lineWidth = 1;
    ctx.strokeStyle = pal.axis;
    ctx.beginPath();
    ctx.moveTo(g.x0, crisp(g.y0));
    ctx.lineTo(g.x1, crisp(g.y0));
    ctx.stroke();

    ctx.font = `500 10px ${f.num}`;
    ctx.fillStyle = pal.muted;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillText('0', g.x0 - 3, g.y0);

    /* The bars and the running sum share this baseline but NOT a scale: a bar is
       one a[i]·b[i], the line is the sum of all of them, and they differ by ~20×.
       Left implicit that is a dual-axis chart — the single largest contribution
       would draw taller than the total it is 5% of. So both scales are stated. */
    ctx.save();
    ctx.textAlign = 'left';
    ctx.fillText(`bar ±${fmt.n(maxAbs, 4)}`, g.x0 + 1, g.top + 5);
    /* And if a dimension no longer gets its own pixel, say so rather than let
       the strip read as a faithful bar-per-dimension chart. */
    if (bw < 1) {
      ctx.textAlign = 'right';
      ctx.fillText(`${(1 / bw).toFixed(1)} dims/px`, g.x1, g.top + 5);
    }
    ctx.restore();

    /* bars + the points of the cumulative line */
    const prod = p.products;
    const pts = new Array(n);
    let sign = 0;
    for (let k = 0; k < n; k++) {
      const d = view.order[k];
      const kx = morphing ? lerp(prevView.pos[d], k, morph) : k;
      const x = g.x0 + (kx + 0.5) * bw;
      const v = prod[d];
      const s = v >= 0 ? 1 : -1;
      if (s !== sign) { ctx.fillStyle = s > 0 ? pal.posHi : pal.negHi; sign = s; }
      const len = Math.max(0.75, Math.abs(v / maxAbs) * half);
      ctx.fillRect(x - barW / 2, s > 0 ? g.y0 - len : g.y0, barW, len);

      const cv = morphing
        ? lerp(prevView.cum[prevView.pos[d]], view.cum[k], morph)
        : view.cum[k];
      pts[k] = { x, y: yCum(cv), v: cv, d };
    }

    const line = morphing ? [...pts].sort((m, q) => m.x - q.x) : pts;
    const cut = Math.max(1, Math.min(n, Math.round(reveal * n)));

    /* the running sum, over the bars: a halo keeps it legible on top of them */
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(g.x0, g.y0);
    for (let k = 0; k < cut; k++) ctx.lineTo(line[k].x, line[k].y);
    ctx.strokeStyle = alpha(pal.surface, 0.72);
    ctx.lineWidth = 5;
    ctx.stroke();
    ctx.strokeStyle = pal.ink;
    ctx.lineWidth = 2;
    ctx.stroke();

    /* where it lands, labelled directly */
    const end = line[cut - 1];
    const labelY = clamp(end.y, g.top + 9, g.bot - 12);
    ctx.save();
    ctx.setLineDash([2, 3]);
    ctx.lineWidth = 1;
    ctx.strokeStyle = alpha(pal.ink, 0.35);
    ctx.beginPath();
    ctx.moveTo(end.x, end.y);
    ctx.lineTo(g.x1 + 5, labelY);
    ctx.stroke();
    ctx.restore();

    ctx.fillStyle = pal.ink;
    ctx.beginPath();
    ctx.arc(end.x, end.y, 3, 0, Math.PI * 2);
    ctx.fill();

    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';
    ctx.font = `600 12px ${f.num}`;
    ctx.fillText(fmt.n(end.v, 4), g.x1 + 8, labelY + 1);
    ctx.font = `500 10px ${f.num}`;
    ctx.fillStyle = pal.muted;
    ctx.fillText('a·b', g.x1 + 8, labelY + 13);

    /* hover / keyboard cursor */
    if (hoverPos >= 0 && hoverPos < n) {
      const hp = pts[hoverPos];
      ctx.save();
      ctx.strokeStyle = alpha(pal.ink, 0.28);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(crisp(hp.x), g.top);
      ctx.lineTo(crisp(hp.x), g.bot);
      ctx.stroke();
      ctx.restore();

      const v = prod[hp.d];
      const len = Math.max(0.75, Math.abs(v / maxAbs) * half);
      ctx.fillStyle = pal.ink;
      ctx.fillRect(hp.x - Math.max(1, barW) / 2, v >= 0 ? g.y0 - len : g.y0, Math.max(1.5, barW), len);
      ctx.beginPath();
      ctx.arc(hp.x, hp.y, 3.5, 0, Math.PI * 2);
      ctx.strokeStyle = pal.ink;
      ctx.lineWidth = 2;
      ctx.stroke();
    }
  }

  const redraw = () => { drawDial(); drawLedger(); };

  /* ── tooltips ───────────────────────────────────────────────────────── */

  function tipHtml(k) {
    const p = state.pair;
    const d = view.order[k];
    const wd = pairWords();
    const av = wd.va ? wd.va[d] : undefined;
    const bv = wd.vb ? wd.vb[d] : undefined;
    return `<div><span class="tt-key">dimension</span> <span class="tt-num">${d}</span></div>
<dl>
<dt><span class="tt-word">${escapeHtml(fmt.trunc(wd.a, 16))}</span></dt><dd>${fmt.signed(av, 4)}</dd>
<dt><span class="tt-word">${escapeHtml(fmt.trunc(wd.b, 16))}</span></dt><dd>${fmt.signed(bv, 4)}</dd>
<dt>product</dt><dd>${fmt.signed(p.products[d], 4)}</dd>
<dt>running total</dt><dd>${fmt.n(view.cum[k], 4)}</dd>
</dl>`;
  }

  function showTip(k, x, y) {
    if (!state.pair || !view || k < 0 || k >= view.n) return;
    tooltip.show(x, y, tipHtml(k));
  }

  function setHoverPos(k) {
    if (hoverPos === k) return;
    hoverPos = k;
    drawLedger();
  }

  function posFromEvent(ev) {
    if (!view || !view.n) return -1;
    const r = ledgerCanvas.getBoundingClientRect();
    const g = geom(r.width, r.height);
    const x = ev.clientX - r.left;
    if (x < g.x0 - 3 || x > g.x1 + 3) return -1;
    return clamp(Math.floor(((x - g.x0) / g.plotW) * view.n), 0, view.n - 1);
  }

  ledgerCanvas.addEventListener('pointermove', (ev) => {
    const k = posFromEvent(ev);
    setHoverPos(k);
    if (k < 0) tooltip.hide();
    else showTip(k, ev.clientX, ev.clientY);
  });
  ledgerCanvas.addEventListener('pointerleave', () => {
    setHoverPos(-1);
    tooltip.hide();
  });

  function announce(k) {
    if (!state.pair || !view) return;
    const d = view.order[k];
    const wd = pairWords();
    const av = wd.va ? wd.va[d] : undefined;
    const bv = wd.vb ? wd.vb[d] : undefined;
    live.textContent = `Dimension ${d}. ${wd.a} ${fmt.signed(av, 4)}, ${wd.b} ${fmt.signed(bv, 4)}, `
      + `product ${fmt.signed(state.pair.products[d], 4)}, running total ${fmt.n(view.cum[k], 4)}.`;
  }

  function tipAtBar(k) {
    const r = ledgerCanvas.getBoundingClientRect();
    const g = geom(r.width, r.height);
    const x = r.left + g.x0 + ((k + 0.5) / view.n) * g.plotW;
    showTip(k, x, r.top + g.y0);
  }

  ledgerCanvas.addEventListener('keydown', (ev) => {
    if (!state.pair || !view || !view.n) return;
    const n = view.n;
    const step = ev.shiftKey ? 10 : 1;
    let k = hoverPos;
    if (ev.key === 'ArrowRight') k = k < 0 ? 0 : Math.min(n - 1, k + step);
    else if (ev.key === 'ArrowLeft') k = k < 0 ? n - 1 : Math.max(0, k - step);
    else if (ev.key === 'Home') k = 0;
    else if (ev.key === 'End') k = n - 1;
    else if (ev.key === 'Escape') { setHoverPos(-1); tooltip.hide(); live.textContent = ''; return; }
    else return;
    ev.preventDefault();
    setHoverPos(k);
    announce(k);
    tipAtBar(k);
  });
  ledgerCanvas.addEventListener('blur', () => { setHoverPos(-1); tooltip.hide(); });

  /* ── top-8 lists ────────────────────────────────────────────────────── */

  function topRow(row) {
    const p = state.pair;
    const maxAbs = p.maxAbsProduct > 0 ? p.maxAbsProduct : 1;
    const pct = clamp(Math.abs(row.product) / maxAbs, 0, 1) * 100;
    return el('li', {
      class: 'dl-row',
      onpointermove: (ev) => {
        if (!view) return;
        setHoverPos(view.pos[row.i]);
        showTip(view.pos[row.i], ev.clientX, ev.clientY);
      },
      onpointerleave: () => { setHoverPos(-1); tooltip.hide(); },
    },
      el('span', { class: 'num dl-row__i', text: String(row.i) }),
      el('span', { class: 'dl-mini' },
        el('i', { class: 'dl-mini__fill', style: { width: `${pct.toFixed(1)}%` } })),
      el('span', { class: 'num dl-row__v', text: fmt.signed(row.product, 4) }));
  }

  function renderTops(p) {
    const top = Array.isArray(p.top) ? p.top : [];
    const bottom = Array.isArray(p.bottom) ? p.bottom : [];
    fill(listPos, top.map(topRow));
    fill(listNeg, bottom.map(topRow));
    sumPos.textContent = fmt.signed(top.reduce((a, r) => a + r.product, 0), 3);
    sumNeg.textContent = fmt.signed(bottom.reduce((a, r) => a + r.product, 0), 3);
  }

  /* ── caption + aria ─────────────────────────────────────────────────── */

  function renderCaption() {
    const p = state.pair;
    if (!p || !stats) return;
    const bits = [
      numSpan(String(stats.n)), ' dimensions · ',
      numSpan(String(stats.nPos)), ' add ', numSpan(fmt.signed(p.posSum, 3)), ' · ',
      numSpan(String(stats.nNeg)), ' subtract ', numSpan(fmt.signed(p.negSum, 3)), ' · net ',
      numSpan(fmt.n(p.dot, 4)),
    ];
    if (sortMode === BY_CONTRIB && stats.halfK > 0) {
      bits.push('. Half of everything added comes from ', numSpan(String(stats.halfK)),
        ' of ', numSpan(String(stats.n)), ' dimensions.');
    }
    bits.push(' Bars are one product each, at most ', numSpan(fmt.signed(p.maxAbsProduct, 4)),
      '; the line is their running total. Same baseline, different scales.');
    fill(caption, bits);

    ledgerCanvas.setAttribute('aria-label',
      `Contribution ledger: ${stats.n} products ordered ${sortMode === BY_DIM ? 'by dimension' : 'by contribution'}, `
      + `summing to ${fmt.n(p.dot, 4)}. Arrow keys read one dimension at a time.`);
  }

  /* ── sort toggle ────────────────────────────────────────────────────── */

  function setSort(mode) {
    if (sortMode === mode) return;
    sortMode = mode;
    segDim.setAttribute('aria-pressed', String(mode === BY_DIM));
    segContrib.setAttribute('aria-pressed', String(mode === BY_CONTRIB));
    if (!state.pair) return;

    prevView = view;
    view = buildView(state.pair, sortMode);
    hoverPos = -1;
    tooltip.hide();
    live.textContent = '';
    renderCaption();

    if (cancelMorph) cancelMorph();
    if (prefersReducedMotion()) {
      morph = 1;
      prevView = null;
      drawLedger();
      return;
    }
    morph = 0;
    cancelMorph = tween(MS, (t) => {
      morph = t;
      if (t >= 1) prevView = null;
      drawLedger();
    });
  }

  /* ── update ─────────────────────────────────────────────────────────── */

  function stopAnimations() {
    if (cancelMorph) { cancelMorph(); cancelMorph = null; }
    if (cancelReveal) { cancelReveal(); cancelReveal = null; }
    if (cancelDial) { cancelDial(); cancelDial = null; }
  }

  function renderPending() {
    const { a, b } = state.selection;
    const one = a !== null && b === null ? a : b !== null && a === null ? b : null;
    if (one === null || !state.items[one]) { fill(pendingBox); return; }
    fill(pendingBox,
      el('span', { class: `chip ${a !== null ? 'chip--a' : 'chip--b'} dl-chip`, text: state.items[one].text }),
      el('span', { class: 'dl-pending__msg', text: 'is waiting for a partner.' }));
  }

  /** Both slots filled, both still in the lexicon. */
  function complete() {
    const { a, b } = state.selection;
    return a !== null && b !== null && a !== b && !!state.items[a] && !!state.items[b];
  }

  function update() {
    const p = state.pair;

    if (!p || !p.products || !complete()) {
      stopAnimations();
      view = null;
      prevView = null;
      stats = null;
      hoverPos = -1;
      morph = 1;
      reveal = 1;
      tooltip.hide();
      live.textContent = '';
      content.hidden = true;
      delete content.dataset.stale;
      emptyBox.hidden = false;
      pairKey = '';
      hint.textContent = `${state.dim} terms`;
      dialCanvas.setAttribute('aria-label', 'Angle dial — waiting for a pair.');
      ledgerCanvas.setAttribute('aria-label', 'Contribution ledger — waiting for a pair.');
      renderPending();
      return;
    }

    const wd = pairWords();
    emptyBox.hidden = true;
    content.hidden = false;
    delete content.dataset.stale;
    pairKey = `${state.selection.a}:${state.selection.b}`;
    fill(pendingBox);

    /* readout */
    chipA.textContent = wd.a;
    chipB.textContent = wd.b;
    heroVal.textContent = fmt.n(p.cosine, 4);
    ddDot.textContent = fmt.n(p.dot, 4);
    ddNormA.textContent = fmt.n(p.normA, 3);
    ddNormB.textContent = fmt.n(p.normB, 3);
    ddTheta.textContent = fmt.deg(p.angleDeg);
    fill(verdict, numSpan(fmt.deg(p.angleDeg)), ' — ', band(p.angleDeg));

    hint.textContent = `${p.products.length} terms → 1 number`;
    ledgerHint.textContent = `${p.products.length} × a[i]·b[i]`;
    dialHint.textContent = fmt.deg(p.angleDeg);
    dialCanvas.setAttribute('aria-label',
      `Angle between ${wd.a} and ${wd.b}: ${fmt.deg(p.angleDeg)} — ${band(p.angleDeg)}.`);

    /* ledger data */
    stopAnimations();
    prevView = null;
    morph = 1;
    hoverPos = -1;
    view = buildView(p, sortMode);
    stats = buildStats(p);
    renderCaption();
    renderTops(p);

    /* motion: the angle opens, the sum assembles left to right */
    const target = Number.isFinite(p.angleDeg) ? p.angleDeg : 0;
    const from = dialDeg;
    cancelDial = tween(MS, (t) => { dialDeg = lerp(from, target, t); drawDial(); });
    reveal = 0;
    cancelReveal = tween(MS, (t) => { reveal = t; drawLedger(); });
  }

  /* ── wiring ─────────────────────────────────────────────────────────── */

  /* A re-pick emits 'selection' before /api/pair answers. Rather than flash the
     empty state, hold the old ledger and mark it stale for those few ms. */
  function onSelection() {
    if (state.pair && complete() && pairKey && `${state.selection.a}:${state.selection.b}` !== pairKey) {
      content.dataset.stale = 'true';
      return;
    }
    update();
  }

  on('pair', update);
  on('selection', onSelection);
  on('lexicon', update);
  on('theme', redraw);
  onResize(root, redraw);

  update();
}
