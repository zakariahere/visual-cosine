/* ── COSINE · matrix ─────────────────────────────────────────────────────
   Every pair at once. An n×n heatmap of state.similarity.cosine, drawn by
   hand on a 2D canvas: cells inset by 1px so a 2px --surface gutter runs
   between them, words along the top at −45° and down the left, right-aligned.
   The diagonal is drawn and then left alone — it is always 1.000 and it says
   nothing.

   Two scales. `signed` maps the diverging ramp over [−1, 1], so orthogonal
   lands on neutral gray and the picture is honest about how much of the ramp
   a real lexicon actually uses. `range` maps it over the off-diagonal
   [min, max], which is a lie about absolute magnitude and the only way to see
   structure inside a tight cluster. The active domain is always on screen.

   This module also owns the table view — the accessibility relief for the
   whole instrument. Same numbers, no colour required.
   ───────────────────────────────────────────────────────────────────────── */

import { state, on, actions } from './store.js';
import {
  palette, fitCanvas, onResize, localPoint, tooltip, fmt, clamp, lerp, tween,
  diverging, mix, alpha, el, fill, escapeHtml,
} from './kit.js';

/* ── constants ────────────────────────────────────────────────────────── */

const MIN_CELL = 10;    // below this the labels turn to mush
const MAX_CELL = 40;    // above this a 2-word matrix looks like a flag
const MAX_PLOT_H = 520; // keeps a small n compact; MIN_CELL still wins at n = 60
const CELL_GAP = 2;     // the --surface gutter, per the brief
const BOTTOM_PAD = 6;
const LABEL_GAP = 8;
const MAX_CHARS = 14;
const TWEEN_MS = 240;   // --t-med; tween() collapses this under reduced motion

/* ── small helpers ────────────────────────────────────────────────────── */

/** Live font stacks, so the canvas never hard-codes a family. */
function fonts() {
  const cs = getComputedStyle(document.documentElement);
  return {
    word: cs.getPropertyValue('--font-word').trim() || 'Georgia, serif',
    num: cs.getPropertyValue('--font-num').trim() || 'monospace',
  };
}

/** A number for display: real U+2212 minus, no signed zero. */
function numStr(v, d = 3) {
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  const eps = Math.pow(10, -d) / 2;
  const x = Math.abs(v) < eps ? 0 : Number(v);
  return fmt.n(x, d).replace('-', fmt.minus);
}

/** Display only — the real geometry is computed in NumPy. */
function angleOf(cos) {
  return (Math.acos(clamp(cos, -1, 1)) * 180) / Math.PI;
}

export function mount(root) {
  /* ── local state ────────────────────────────────────────────────────── */

  let geo = null;           // laid-out geometry, recomputed on width/n change
  let hoverCell = null;     // { i, j } under the pointer
  let cursor = null;        // { i, j } keyboard cursor
  let focused = false;
  let tableOpen = false;
  let lastWidth = -1;
  let lastScale = state.matrixScale;
  let drawDomain = [-1, 1]; // the domain actually being painted (it tweens)
  let cancelTween = null;

  let tableCells = [];      // [i][j] → <td>
  let colHeads = [];
  let rowHeads = [];
  let markedCells = [];
  let markedHeads = [];

  /* ── DOM ────────────────────────────────────────────────────────────── */

  const hint = el('p', { class: 'card__hint num' });
  const head = el('div', { class: 'card__head' },
    el('h2', { class: 'card__title', text: 'Similarity matrix' }),
    hint,
  );

  const segSigned = el('button', {
    class: 'seg__opt', type: 'button', 'aria-pressed': 'true',
    onclick: () => actions.setMatrixScale('signed'),
  }, 'signed');

  const segRange = el('button', {
    class: 'seg__opt', type: 'button', 'aria-pressed': 'false',
    onclick: () => actions.setMatrixScale('range'),
  }, 'range');

  const seg = el('div', { class: 'seg', role: 'group', 'aria-label': 'Colour scale' },
    segSigned, segRange);

  const domainLine = el('p', { class: 'mx__domain num' });

  const legendCanvas = el('canvas', {
    class: 'mx__legend', role: 'img',
    'aria-label': 'Colour legend for the heatmap.',
  });

  const tableBtn = el('button', {
    class: 'btn btn--ghost btn--sm mx__toggle', type: 'button',
    'aria-expanded': 'false', 'aria-controls': 'mx-table',
    onclick: toggleTable,
  }, 'Table view');

  const bar = el('div', { class: 'mx__bar' }, seg, domainLine, legendCanvas, tableBtn);

  const canvas = el('canvas', {
    class: 'mx__canvas', tabindex: '0', role: 'img',
    'aria-label': 'Similarity heatmap.', 'aria-describedby': 'mx-help',
  });
  const plot = el('div', { class: 'mx__plot' }, canvas);

  const readout = el('p', { class: 'mx__readout' });
  const tableWrap = el('div', {
    class: 'mx__table', id: 'mx-table', role: 'region',
    'aria-label': 'Similarity table', tabindex: '0', hidden: true,
  });
  const emptyBox = el('div', { class: 'mx__empty' });

  const live = el('p', { class: 'sr-only', role: 'status', 'aria-live': 'polite' });
  const help = el('p', {
    class: 'sr-only', id: 'mx-help',
    text: 'Heatmap of cosine similarity. Arrow keys move a cell cursor, '
        + 'Enter selects that pair as A and B, Escape clears the selection. '
        + 'The table view button swaps this heatmap for the same numbers as a table.',
  });

  const body = el('div', { class: 'card__body' },
    el('div', { class: 'mx' }, bar, plot, readout, tableWrap, emptyBox, live, help));

  fill(root, head, body);

  /* ── data guards ────────────────────────────────────────────────────── */

  const count = () => state.items.length;

  /** True only when the similarity payload matches the lexicon on screen. */
  function ready() {
    const n = count();
    const s = state.similarity;
    return n >= 2 && !!s && Array.isArray(s.cosine)
      && s.cosine.length === n && Array.isArray(s.cosine[0]) && s.cosine[0].length === n;
  }

  /** Cheap local scan — a fallback if the payload omits min/max. */
  function offDiagonalRange(cos) {
    let lo = Infinity;
    let hi = -Infinity;
    for (let i = 0; i < cos.length; i++) {
      for (let j = 0; j < cos.length; j++) {
        if (i === j) continue;
        const v = cos[i][j];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
    }
    return Number.isFinite(lo) ? [lo, hi] : [-1, 1];
  }

  /** The domain the active scale claims. */
  function targetDomain() {
    const s = state.similarity;
    if (state.matrixScale === 'range' && ready()) {
      let lo = s.min;
      let hi = s.max;
      if (!Number.isFinite(lo) || !Number.isFinite(hi) || hi < lo) {
        [lo, hi] = offDiagonalRange(s.cosine);
      }
      return [lo, hi];
    }
    return [-1, 1];
  }

  /** value → t ∈ [−1,1] for diverging(). */
  function mapT(v, lo, hi) {
    const span = hi - lo;
    if (!(span > 1e-9)) return 0;
    return clamp(((v - lo) / span) * 2 - 1, -1, 1);
  }

  /* ── layout ─────────────────────────────────────────────────────────── */

  const fontFor = (cell) => clamp(Math.round(cell * 0.66), 7, 13);

  function fitText(ctx, raw, maxW) {
    const s = fmt.trunc(String(raw), MAX_CHARS);
    if (ctx.measureText(s).width <= maxW) return s;
    let base = s.endsWith('…') ? s.slice(0, -1) : s;
    while (base.length > 1 && ctx.measureText(base + '…').width > maxW) base = base.slice(0, -1);
    return base + '…';
  }

  function computeGeo(ctx, availW, raws, wordStack) {
    const n = raws.length;
    const budget = clamp(availW * 0.26, 52, 96);
    let cell = clamp(Math.floor((availW - 120 - 76) / n), MIN_CELL, MAX_CELL);
    let out = null;

    for (let pass = 0; pass < 2; pass++) {
      const fontPx = fontFor(cell);
      ctx.font = `500 ${fontPx}px ${wordStack}`;
      const shown = raws.map((s) => fitText(ctx, s, budget));
      let maxW = 0;
      for (const s of shown) maxW = Math.max(maxW, ctx.measureText(s).width);

      const leftPad = Math.ceil(maxW) + LABEL_GAP + 2;
      const diag = Math.ceil(maxW * Math.SQRT1_2);
      const topPad = diag + LABEL_GAP + 4;
      const rightPad = diag + 6;

      const byW = Math.floor((availW - leftPad - rightPad) / n);
      const byH = Math.floor((MAX_PLOT_H - topPad - BOTTOM_PAD) / n);
      let c = Math.min(byW, byH, MAX_CELL);
      let scroll = false;
      if (c < MIN_CELL) { c = MIN_CELL; scroll = leftPad + n * c + rightPad > availW; }

      const blockW = leftPad + n * c + rightPad;
      out = {
        n, cell: c, fontPx, shown, leftPad, topPad, rightPad, scroll, blockW,
        width: scroll ? blockW : availW,
        height: topPad + n * c + BOTTOM_PAD,
        originX: scroll ? 0 : Math.max(0, Math.round((availW - blockW) / 2)),
      };
      if (c === cell) break;
      cell = c;
    }
    return out;
  }

  function layout() {
    if (!ready()) { geo = null; return; }
    const availW = Math.max(200, Math.floor(plot.clientWidth) || 200);
    const ctx = canvas.getContext('2d');
    geo = computeGeo(ctx, availW, state.items.map((it) => it.text), fonts().word);
    plot.style.setProperty('--mx-h', geo.height + 'px');
    plot.style.setProperty('--mx-w', geo.scroll ? geo.width + 'px' : '100%');
    plot.classList.toggle('is-scroll', geo.scroll);
    lastWidth = availW;
  }

  function cellAt(x, y) {
    if (!geo || !ready()) return null;
    const n = count();
    const j = Math.floor((x - geo.originX - geo.leftPad) / geo.cell);
    const i = Math.floor((y - geo.topPad) / geo.cell);
    if (i < 0 || j < 0 || i >= n || j >= n) return null;
    return { i, j };
  }

  /* ── the heatmap ────────────────────────────────────────────────────── */

  function draw() {
    if (plot.hidden || !ready()) return;
    if (!geo) layout();
    if (!geo || geo.n !== count()) return;

    const { ctx, w } = fitCanvas(canvas);
    const p = palette();
    const f = fonts();
    const n = count();
    const cos = state.similarity.cosine;
    const [lo, hi] = drawDomain;
    const c = geo.cell;
    const x0 = geo.originX + geo.leftPad;
    const y0 = geo.topPad;
    const { a, b } = state.selection;
    const cross = hoverCell ? null
      : (state.hover !== null && state.hover !== undefined && state.hover < n ? state.hover : null);

    /* the plate the gutters are cut out of */
    ctx.fillStyle = p.surface;
    ctx.fillRect(x0, y0, n * c, n * c);

    /* role bands — faint, and always backed by a coloured word label */
    const band = (idx, colour) => {
      ctx.fillStyle = colour;
      ctx.fillRect(0, y0 + idx * c, w, c);
      ctx.fillRect(x0 + idx * c, 0, c, geo.height);
    };
    if (a !== null && a < n) band(a, alpha(p.a, 0.12));
    if (b !== null && b < n) band(b, alpha(p.b, 0.12));
    if (cross !== null) band(cross, alpha(p.ink, 0.05));

    /* hover cross */
    if (hoverCell) {
      ctx.fillStyle = alpha(p.ink, 0.07);
      ctx.fillRect(0, y0 + hoverCell.i * c, w, c);
      ctx.fillRect(x0 + hoverCell.j * c, 0, c, geo.height);
    }

    /* cells */
    const inset = CELL_GAP / 2;
    for (let i = 0; i < n; i++) {
      const yy = y0 + i * c;
      for (let j = 0; j < n; j++) {
        const xx = x0 + j * c;
        if (i === j) {
          ctx.strokeStyle = p.grid;
          ctx.lineWidth = 1;
          ctx.strokeRect(xx + inset + 0.5, yy + inset + 0.5, c - CELL_GAP - 1, c - CELL_GAP - 1);
          continue;
        }
        ctx.fillStyle = diverging(mapT(cos[i][j], lo, hi));
        ctx.fillRect(xx + inset, yy + inset, c - CELL_GAP, c - CELL_GAP);
      }
    }

    /* the current pair — a 2px ink ring on both mirrored cells */
    if (a !== null && b !== null && a !== b && a < n && b < n) {
      ctx.strokeStyle = p.ink;
      ctx.lineWidth = 2;
      for (const [i, j] of [[a, b], [b, a]]) {
        ctx.strokeRect(x0 + j * c + inset, y0 + i * c + inset, c - CELL_GAP, c - CELL_GAP);
      }
    }

    /* hovered cell */
    if (hoverCell && hoverCell.i !== hoverCell.j) {
      ctx.strokeStyle = alpha(p.ink, 0.85);
      ctx.lineWidth = 1;
      ctx.strokeRect(x0 + hoverCell.j * c + 1.5, y0 + hoverCell.i * c + 1.5, c - 3, c - 3);
    }

    /* keyboard cursor */
    if (focused && cursor) {
      ctx.save();
      ctx.strokeStyle = p.a;
      ctx.lineWidth = 2;
      ctx.setLineDash([3, 2]);
      ctx.strokeRect(x0 + cursor.j * c + inset, y0 + cursor.i * c + inset, c - CELL_GAP, c - CELL_GAP);
      ctx.restore();
    }

    /* labels — words, so: the serif */
    const labelColour = (idx) => {
      if (idx === a) return p.a;
      if (idx === b) return p.b;
      if (hoverCell && (idx === hoverCell.i || idx === hoverCell.j)) return p.ink;
      if (cross !== null && idx === cross) return p.ink;
      if (focused && cursor && (idx === cursor.i || idx === cursor.j)) return p.ink;
      return p.ink2;
    };

    ctx.font = `500 ${geo.fontPx}px ${f.word}`;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'right';
    for (let i = 0; i < n; i++) {
      ctx.fillStyle = labelColour(i);
      ctx.fillText(geo.shown[i], x0 - LABEL_GAP, y0 + i * c + c / 2);
    }

    ctx.textAlign = 'left';
    for (let j = 0; j < n; j++) {
      ctx.save();
      ctx.translate(x0 + j * c + c / 2, y0 - LABEL_GAP);
      ctx.rotate(-Math.PI / 4);
      ctx.fillStyle = labelColour(j);
      ctx.fillText(geo.shown[j], 0, 0);
      ctx.restore();
    }
  }

  /* ── legend ─────────────────────────────────────────────────────────── */

  function drawLegend() {
    if (bar.hidden) return;
    const { ctx, w } = fitCanvas(legendCanvas);
    const p = palette();
    const f = fonts();
    const [lo, hi] = drawDomain;
    const barY = 1;
    const barH = 11;

    for (let x = 0; x < w; x++) {
      ctx.fillStyle = diverging((x / Math.max(1, w - 1)) * 2 - 1);
      ctx.fillRect(x, barY, 1, barH);
    }
    ctx.strokeStyle = p.axis;
    ctx.lineWidth = 1;
    ctx.strokeRect(0.5, barY + 0.5, w - 1, barH - 1);

    const ticks = [[0, lo, 'left'], [0.5, (lo + hi) / 2, 'center'], [1, hi, 'right']];
    ctx.font = `500 9px ${f.num}`;
    ctx.textBaseline = 'top';
    for (const [u, v, align] of ticks) {
      const x = clamp(u * w, 0.5, w - 0.5);
      ctx.strokeStyle = p.axis;
      ctx.beginPath();
      ctx.moveTo(Math.round(x) + 0.5, barY + barH);
      ctx.lineTo(Math.round(x) + 0.5, barY + barH + 3);
      ctx.stroke();
      ctx.fillStyle = p.muted;
      ctx.textAlign = align;
      ctx.fillText(numStr(v), clamp(u * w, 0, w), barY + barH + 4, w / 2.6);
    }
    legendCanvas.setAttribute('aria-label',
      `Colour legend: red at ${numStr(lo)}, neutral in the middle, blue at ${numStr(hi)}.`);
  }

  /* ── readout under the plot ─────────────────────────────────────────── */

  function pairBits(i, j, tag) {
    const cos = state.similarity.cosine[i][j];
    const dot = state.similarity.dot && state.similarity.dot[i] ? state.similarity.dot[i][j] : null;
    return [
      tag ? el('span', { class: 'mx__tag', text: tag }) : null,
      el('span', { class: 'word', text: state.items[i].text }),
      el('span', { class: 'mx__x', text: '×' }),
      el('span', { class: 'word', text: state.items[j].text }),
      el('span', { class: 'mx__k', text: 'cos' }),
      el('span', { class: 'num mx__v', text: numStr(cos) }),
      el('span', { class: 'mx__k', text: 'dot' }),
      el('span', { class: 'num mx__v', text: numStr(dot) }),
      el('span', { class: 'mx__k', text: 'angle' }),
      el('span', { class: 'num mx__v', text: fmt.deg(angleOf(cos)) }),
    ];
  }

  function updateReadout() {
    if (!ready()) { fill(readout); return; }
    const n = count();
    const { a, b } = state.selection;
    let cellRef = null;
    let tag = null;

    if (hoverCell) cellRef = hoverCell;
    else if (focused && cursor) cellRef = cursor;
    else if (a !== null && b !== null && a !== b && a < n && b < n) { cellRef = { i: a, j: b }; tag = 'A · B'; }

    if (!cellRef) {
      fill(readout, el('span', { class: 'mx__hint', text: 'Hover a cell for the numbers. Click one to set A and B.' }));
      return;
    }
    if (cellRef.i === cellRef.j) {
      fill(readout,
        el('span', { class: 'word', text: state.items[cellRef.i].text }),
        el('span', { class: 'mx__hint', text: 'with itself — the diagonal is always' }),
        el('span', { class: 'num mx__v', text: '1.000' }));
      return;
    }
    fill(readout, pairBits(cellRef.i, cellRef.j, tag));
  }

  function announce() {
    if (!ready() || !cursor) return;
    const { i, j } = cursor;
    const wi = state.items[i].text;
    if (i === j) { live.textContent = `${wi} with itself, 1.000.`; return; }
    const cos = state.similarity.cosine[i][j];
    live.textContent = `${wi} and ${state.items[j].text}, cosine ${numStr(cos)}, `
      + `${fmt.deg(angleOf(cos))}. Row ${i + 1}, column ${j + 1}.`;
  }

  /* ── tooltip ────────────────────────────────────────────────────────── */

  function showTip(clientX, clientY, hit) {
    const { i, j } = hit;
    const wi = escapeHtml(state.items[i].text);
    if (i === j) {
      tooltip.show(clientX, clientY,
        `<div class="tt-word">${wi}</div>`
        + '<div class="tt-key">with itself — the diagonal is always '
        + '<span class="tt-num">1.000</span></div>');
      return;
    }
    const cos = state.similarity.cosine[i][j];
    const dot = state.similarity.dot && state.similarity.dot[i] ? state.similarity.dot[i][j] : null;
    tooltip.show(clientX, clientY,
      `<div class="tt-word">${wi} <span class="tt-key">×</span> ${escapeHtml(state.items[j].text)}</div>`
      + '<dl>'
      + `<dt>cosine</dt><dd>${numStr(cos)}</dd>`
      + `<dt>dot</dt><dd>${numStr(dot)}</dd>`
      + `<dt>angle</dt><dd>${fmt.deg(angleOf(cos))}</dd>`
      + '</dl>');
  }

  /* ── the table view ─────────────────────────────────────────────────── */

  function caption(n, lo, hi) {
    return el('caption', { class: 'mx-t__cap' },
      el('span', { class: 'mx-t__capin' },
        'Cosine similarity for every pair of ',
        el('span', { class: 'num', text: String(n) }),
        ' embedded words. Rows and columns list the same words in the same order, so the '
        + 'table is symmetric; the diagonal is a word with itself and is always ',
        el('span', { class: 'num', text: '1.000' }),
        '. Cell tint follows the ',
        state.matrixScale === 'signed' ? 'signed' : 'range',
        ' scale over the domain ',
        el('span', { class: 'num', text: numStr(lo) }),
        ' to ',
        el('span', { class: 'num', text: numStr(hi) }),
        ' — the number in the cell is the value either way. Click a cell to select that pair.'));
  }

  function buildTable() {
    markedCells = [];
    markedHeads = [];
    tableCells = [];
    colHeads = [];
    rowHeads = [];
    if (!ready()) { fill(tableWrap); return; }

    const n = count();
    const p = palette();
    const [lo, hi] = targetDomain();
    const cos = state.similarity.cosine;
    const words = state.items.map((it) => it.text);

    const headRow = el('tr', {},
      el('td', { class: 'mx-t__corner' }, el('span', { class: 'sr-only', text: 'Word' })));
    for (let j = 0; j < n; j++) {
      const th = el('th', { scope: 'col', class: 'mx-t__h mx-t__h--col word', text: words[j] });
      colHeads.push(th);
      headRow.append(th);
    }

    const tbody = el('tbody');
    for (let i = 0; i < n; i++) {
      const th = el('th', { scope: 'row', class: 'mx-t__h mx-t__h--row word', text: words[i] });
      rowHeads.push(th);
      const tr = el('tr', {}, th);
      const row = [];
      for (let j = 0; j < n; j++) {
        let td;
        if (i === j) {
          td = el('td', { class: 'num mx-t__diag', text: '1.000' });
        } else {
          const v = cos[i][j];
          // The value is a real <button>, not a clickable <td>. Opening the
          // table hides the canvas that owns the arrow-key cursor, so without
          // this the caption's "click a cell to select that pair" is an
          // instruction a keyboard user cannot follow — in the very view that
          // exists as this app's accessibility relief.
          td = el('td', {
            class: 'num mx-t__cell',
            data: { i: String(i), j: String(j) },
            style: { background: mix(p.surface, diverging(mapT(v, lo, hi)), 0.62) },
          }, el('button', {
            class: 'num mx-t__pick', type: 'button',
            'aria-label': `${words[i]} × ${words[j]}, cosine ${numStr(v)} — select this pair`,
            text: numStr(v),
          }));
        }
        row.push(td);
        tr.append(td);
      }
      tableCells.push(row);
      tbody.append(tr);
    }

    fill(tableWrap, el('table', { class: 'mx-t' },
      caption(n, lo, hi), el('thead', {}, headRow), tbody));
    applySelectionToTable();
  }

  function applySelectionToTable() {
    if (!tableCells.length) return;
    for (const td of markedCells) {
      td.classList.remove('is-pair');
      td.removeAttribute('aria-label');
    }
    markedCells = [];
    for (const th of markedHeads) {
      th.classList.remove('is-a', 'is-b');
      const badge = th.querySelector('.mx-t__slot');
      if (badge) badge.remove();
    }
    markedHeads = [];

    const n = count();
    const { a, b } = state.selection;
    const mark = (idx, cls, letter) => {
      for (const list of [colHeads, rowHeads]) {
        const th = list[idx];
        if (!th) continue;
        th.classList.add(cls);
        th.append(el('span', { class: 'mx-t__slot', text: letter }));
        markedHeads.push(th);
      }
    };
    if (a !== null && a < n) mark(a, 'is-a', 'A');
    if (b !== null && b < n) mark(b, 'is-b', 'B');

    if (a !== null && b !== null && a !== b && a < n && b < n) {
      for (const [i, j] of [[a, b], [b, a]]) {
        const td = tableCells[i] && tableCells[i][j];
        if (!td) continue;
        td.classList.add('is-pair');
        td.setAttribute('aria-label', `${td.textContent}, the selected pair`);
        markedCells.push(td);
      }
    }
  }

  function toggleTable() {
    tableOpen = !tableOpen;
    tableBtn.setAttribute('aria-expanded', String(tableOpen));
    tableBtn.textContent = tableOpen ? 'Hide the table' : 'Table view';
    render();
    if (tableOpen) tableWrap.focus();
  }

  /* ── interaction ────────────────────────────────────────────────────── */

  function selectPair(i, j) {
    if (i === j) return;
    // One cell names a pair, so set both slots in one action. Two sequential
    // select() calls emit a transient a === b (which reads downstream as "no
    // pair" and blanks the ledger) and put two /api/pair requests in flight
    // that can resolve out of order.
    actions.selectPair(i, j);
  }

  function clearHover() {
    tooltip.hide();
    if (!hoverCell) return;
    hoverCell = null;
    draw();
    updateReadout();
  }

  canvas.addEventListener('pointermove', (ev) => {
    if (!ready() || !geo) return;
    const { x, y } = localPoint(canvas, ev);
    const hit = cellAt(x, y);
    if (!hit) { clearHover(); return; }
    if (!hoverCell || hoverCell.i !== hit.i || hoverCell.j !== hit.j) {
      hoverCell = hit;
      draw();
      updateReadout();
    }
    showTip(ev.clientX, ev.clientY, hit);
  });

  canvas.addEventListener('pointerleave', clearHover);
  canvas.addEventListener('pointercancel', clearHover);

  canvas.addEventListener('click', (ev) => {
    if (!ready() || !geo) return;
    const { x, y } = localPoint(canvas, ev);
    const hit = cellAt(x, y);
    if (!hit || hit.i === hit.j) return;
    cursor = { i: hit.i, j: hit.j };
    selectPair(hit.i, hit.j);
  });

  canvas.addEventListener('focus', () => {
    focused = true;
    if (!cursor && ready()) cursor = { i: 0, j: Math.min(1, count() - 1) };
    draw();
    updateReadout();
    announce();
  });

  canvas.addEventListener('blur', () => {
    focused = false;
    draw();
    updateReadout();
  });

  canvas.addEventListener('keydown', (ev) => {
    if (!ready()) return;
    const n = count();
    if (!cursor) cursor = { i: 0, j: Math.min(1, n - 1) };
    let handled = true;
    switch (ev.key) {
      case 'ArrowRight': cursor.j = Math.min(n - 1, cursor.j + 1); break;
      case 'ArrowLeft': cursor.j = Math.max(0, cursor.j - 1); break;
      case 'ArrowDown': cursor.i = Math.min(n - 1, cursor.i + 1); break;
      case 'ArrowUp': cursor.i = Math.max(0, cursor.i - 1); break;
      case 'Home': cursor.j = 0; break;
      case 'End': cursor.j = n - 1; break;
      case 'Enter':
      case ' ': selectPair(cursor.i, cursor.j); break;
      case 'Escape': actions.clearSelection(); break;
      default: handled = false;
    }
    if (!handled) return;
    ev.preventDefault();
    draw();
    updateReadout();
    announce();
  });

  tableWrap.addEventListener('click', (ev) => {
    const td = ev.target instanceof Element ? ev.target.closest('td[data-i]') : null;
    if (!td) return;
    selectPair(Number(td.dataset.i), Number(td.dataset.j));
  });

  /* ── render ─────────────────────────────────────────────────────────── */

  function updateControls() {
    const signed = state.matrixScale !== 'range';
    segSigned.setAttribute('aria-pressed', String(signed));
    segRange.setAttribute('aria-pressed', String(!signed));
    const [lo, hi] = targetDomain();
    domainLine.textContent = `domain ${numStr(lo)} … ${numStr(hi)}`;
    canvas.setAttribute('aria-label',
      `Similarity heatmap, ${count()} words by ${count()} words, `
      + `${state.matrixScale} scale over ${numStr(lo)} to ${numStr(hi)}.`);
  }

  function retarget(animate) {
    if (cancelTween) { cancelTween(); cancelTween = null; }
    const to = targetDomain();
    const from = drawDomain.slice();
    if (!animate) {
      drawDomain = to;
      draw();
      drawLegend();
      return;
    }
    cancelTween = tween(TWEEN_MS, (t) => {
      drawDomain = [lerp(from[0], to[0], t), lerp(from[1], to[1], t)];
      draw();
      drawLegend();
    });
  }

  function renderEmpty() {
    if (count() < 2) {
      fill(emptyBox, el('p', { class: 'empty' },
        'Embed at least ', el('b', { text: 'two words' }), ' to compare them. ',
        'The matrix is every pair at once.'));
    } else {
      fill(emptyBox, el('p', { class: 'empty' },
        'Measuring every pair — one round trip to NumPy.'));
    }
  }

  function render() {
    const ok = ready();
    bar.hidden = !ok;
    plot.hidden = !ok || tableOpen;
    readout.hidden = !ok || tableOpen;
    tableWrap.hidden = !ok || !tableOpen;
    emptyBox.hidden = ok;
    tableBtn.disabled = !ok;

    if (!ok) {
      hint.textContent = '';
      geo = null;
      tooltip.hide();
      fill(tableWrap);
      renderEmpty();
      return;
    }

    const n = count();
    hint.textContent = `${n}×${n} · ${(n * (n - 1)) / 2} pairs`;
    updateControls();
    drawLegend();
    if (tableOpen) {
      buildTable();
    } else {
      fill(tableWrap);
      layout();
      draw();
    }
    updateReadout();
  }

  /* ── wiring ─────────────────────────────────────────────────────────── */

  on('lexicon', () => {
    hoverCell = null;
    cursor = null;
    geo = null;
    tooltip.hide();
    render();
  });

  on('similarity', () => {
    drawDomain = targetDomain();
    lastScale = state.matrixScale;
    render();
  });

  on('selection', () => {
    if (tableOpen) applySelectionToTable();
    else draw();
    updateReadout();
  });

  on('hover', () => {
    if (!tableOpen && !hoverCell) draw();
  });

  on('view', () => {
    if (!ready()) return;
    updateControls();
    if (state.matrixScale === lastScale) return;
    lastScale = state.matrixScale;
    if (tableOpen) {
      // nothing is being painted, so snap the domain instead of tweening it
      drawDomain = targetDomain();
      buildTable();
      drawLegend();
    } else {
      retarget(true);   // the tween repaints the cells and the legend together
    }
  });

  on('theme', () => {
    if (tableOpen) buildTable();
    else draw();
    drawLegend();
  });

  onResize(plot, () => {
    if (!ready() || plot.hidden) return;
    const w = Math.max(200, Math.floor(plot.clientWidth) || 200);
    if (Math.abs(w - lastWidth) < 1) { draw(); return; }
    layout();
    draw();
  });

  if (document.fonts && document.fonts.ready) {
    document.fonts.ready.then(() => {
      if (!ready() || plot.hidden) return;
      layout();
      draw();
      drawLegend();
    }).catch(() => {});
  }

  render();
}
