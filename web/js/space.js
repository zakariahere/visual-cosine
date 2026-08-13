/* ── COSINE · space ──────────────────────────────────────────────────────
   The hero. A hand-rolled 3D scatter on a 2D canvas: yaw/pitch rotation of
   state.coords, a weak perspective divide, then a screen transform framed by
   state.scale. ~60 points, so every one of them can afford to be drawn
   carefully — depth-sorted back to front, faded with distance, standing on a
   ground grid with three labelled axes out of the origin.

   The caption under the canvas is the thesis of the whole app: you are looking
   at three numbers out of 384, and the view never lets you forget it.
   ───────────────────────────────────────────────────────────────────────── */

import { state, on, actions } from './store.js';
import {
  palette, fitCanvas, onResize, localPoint, tooltip, fmt, clamp, lerp,
  seqBlue, alpha, prefersReducedMotion, tween, el, escapeHtml,
} from './kit.js';

/* ── constants ────────────────────────────────────────────────────────── */

const HOME = { yaw: -0.62, pitch: 0.36, zoom: 1 };
const CAM = 3.6;          // camera distance, in normalised units
const GROUND = -1.05;     // the XZ plane the grid sits on (just under the data)
const AXIS_LEN = 1.12;    // 1.0 === state.scale, so the tips mean something
const R_POINT = 8;        // the spec's floor
const R_ROLE = 11;
const LABEL_H = 16;
const PITCH_LIMIT = 1.36;
const ZOOM_MIN = 0.4;
const ZOOM_MAX = 4;
const MOVE_MS = 240;

/* ── small pure helpers ───────────────────────────────────────────────── */

const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

let _fonts = null;
function fonts() {
  if (_fonts) return _fonts;
  _fonts = {
    word: cssVar('--font-word') || 'Georgia, serif',
    num: cssVar('--font-num') || 'monospace',
    ui: cssVar('--font-ui') || 'system-ui, sans-serif',
  };
  return _fonts;
}

/** Rotation (yaw about Y, then pitch about X) + weak perspective + screen fit. */
function makeCam(view, w, h) {
  const cy = Math.cos(view.yaw), sy = Math.sin(view.yaw);
  const cp = Math.cos(view.pitch), sp = Math.sin(view.pitch);
  const R = Math.min(w, h) * 0.29 * view.zoom;
  // the origin rides a little high so the ground plane below it stays balanced
  const ox = w / 2, oy = h * 0.47;
  return (x, y, z) => {
    const x1 = x * cy + z * sy;
    const z1 = -x * sy + z * cy;
    const y2 = y * cp - z1 * sp;
    const z2 = y * sp + z1 * cp;
    const k = CAM / Math.max(0.4, CAM - z2);
    return { x: ox + x1 * k * R, y: oy - y2 * k * R, z: z2, k };
  };
}

/** 0 = deepest, 1 = nearest. Drives size and fade. */
const depthT = (z) => clamp((z + 1.5) / 3, 0, 1);

const overlaps = (r, s) => !(r.x + r.w < s.x || s.x + s.w < r.x || r.y + r.h < s.y || s.y + s.h < r.y);

function labelWidth(ctx, F, badge, text) {
  let out = 0;
  if (badge) {
    ctx.font = `700 10px ${F.ui}`;
    out += ctx.measureText(badge).width + 6;
  }
  ctx.font = `500 13px ${F.word}`;
  return out + ctx.measureText(text).width;
}

function drawLabel(ctx, F, rect, badge, text, badgeCol, textCol, halo) {
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'left';
  ctx.lineJoin = 'round';
  ctx.miterLimit = 2;
  const cy = rect.y + rect.h / 2;
  let x = rect.x;
  if (badge) {
    ctx.font = `700 10px ${F.ui}`;
    ctx.lineWidth = 3.5;
    ctx.strokeStyle = halo;
    ctx.strokeText(badge, x, cy);
    ctx.fillStyle = badgeCol;
    ctx.fillText(badge, x, cy);
    x += ctx.measureText(badge).width + 6;
  }
  ctx.font = `500 13px ${F.word}`;
  ctx.lineWidth = 3.5;
  ctx.strokeStyle = halo;
  ctx.strokeText(text, x, cy);
  ctx.fillStyle = textCol;
  ctx.fillText(text, x, cy);
}

/** Try right, left, above, below. Returns a rect, or null when nothing fits. */
function placeLabel(px, py, r, wpx, w, h, taken, force) {
  const gap = r + 7;
  const tries = [
    { x: px + gap, y: py - LABEL_H / 2 },
    { x: px - gap - wpx, y: py - LABEL_H / 2 },
    { x: px - wpx / 2, y: py - r - 6 - LABEL_H },
    { x: px - wpx / 2, y: py + r + 6 },
  ];
  for (const t of tries) {
    const rect = { x: t.x, y: t.y, w: wpx, h: LABEL_H };
    if (rect.x < 4 || rect.x + rect.w > w - 4 || rect.y < 2 || rect.y + rect.h > h - 2) continue;
    if (taken.some((s) => overlaps(rect, s))) continue;
    return rect;
  }
  if (!force) return null;
  const rect = { x: px + gap, y: py - LABEL_H / 2, w: wpx, h: LABEL_H };
  rect.x = clamp(rect.x, 4, Math.max(4, w - 4 - wpx));
  rect.y = clamp(rect.y, 2, Math.max(2, h - 2 - LABEL_H));
  return rect;
}

function setText(node, str) {
  if (node && node.textContent !== str) node.textContent = str;
}
function setAttr(node, name, value) {
  if (node && node.getAttribute(name) !== value) node.setAttribute(name, value);
}

/* ── mount ────────────────────────────────────────────────────────────── */

export function mount(root) {
  /* ── DOM ────────────────────────────────────────────────────────────── */

  const hint = el('p', { class: 'card__hint', id: 'space-readout' });
  const resetBtn = el('button', {
    class: 'btn btn--ghost btn--sm space__reset', type: 'button', text: 'Reset view',
    title: 'Reset the orbit (r)',
  });

  const head = el('div', { class: 'card__head' },
    el('h2', { class: 'card__title', text: 'The projection' }),
    resetBtn,
    hint,
  );

  const canvas = el('canvas', {
    class: 'space__canvas',
    tabindex: '0',
    role: 'application',
    'aria-describedby': 'space-help',
    'aria-label': 'Projection',
  });

  const overlay = el('div', { class: 'space__overlay' });

  const legendWord = el('span', { class: 'word space__legend-word' });
  const legendLo = el('span', { class: 'num' });
  const legendHi = el('span', { class: 'num' });
  const legend = el('div', { class: 'space__legend', hidden: true },
    el('span', { class: 'space__legend-key' }, 'cos to ', legendWord),
    legendLo,
    el('i', { class: 'space__ramp', 'aria-hidden': 'true' }),
    legendHi,
  );

  const stage = el('div', { class: 'space__stage' }, canvas, overlay, legend);

  const capAxes = el('span', { class: 'space__cap-axes' });
  const capFact = el('span', { class: 'space__cap-fact' });
  const caption = el('p', { class: 'space__caption num' }, capAxes, el('span', { class: 'space__cap-dash', text: '—' }), capFact);

  const keys = el('p', { class: 'space__keys' },
    'Drag to orbit · click the view, then wheel to zoom · click a point to pick it · double-click empty space to clear · ',
    el('kbd', { class: 'num', text: 'r' }), ' resets',
  );

  const help = el('p', {
    class: 'sr-only', id: 'space-help',
    text: 'Interactive projection. Arrow keys orbit the view, plus and minus zoom, '
        + 'r resets, Enter picks the point under the pointer. '
        + 'A table of the same similarities is available under the similarity matrix.',
  });

  const body = el('div', { class: 'card__body space__body' }, stage, el('div', { class: 'space__foot' }, caption, keys), help);

  root.replaceChildren(head, body);

  /* ── local view state ───────────────────────────────────────────────── */

  let view = { ...HOME };
  let shown = { pts: [], probe: null };   // normalised coords, tweened
  let hits = [];                          // front-to-back, for hit testing
  let hoverProbe = false;
  let frame = 0;
  let cancelMove = () => {};
  let cancelOrbit = () => {};

  /* ── frame data ─────────────────────────────────────────────────────── */

  function targetFrame() {
    const s = Math.abs(state.scale) > 1e-9 ? Math.abs(state.scale) : 1;
    const n = state.items.length;
    // Between an embed and its projection the two arrays disagree — draw the
    // empty stage rather than hanging the wrong word on the right point.
    const pts = (state.coords.length === n)
      ? state.coords.map((c) => [(c[0] || 0) / s, (c[1] || 0) / s, (c[2] || 0) / s])
      : [];
    const pc = state.probe && state.probe.coords;
    const probe = (pts.length && Array.isArray(pc))
      ? [(pc[0] || 0) / s, (pc[1] || 0) / s, (pc[2] || 0) / s]
      : null;
    return { pts, probe };
  }

  function retarget(animate) {
    cancelMove();
    const to = targetFrame();
    const from = shown;
    const morphable = from.pts.length === to.pts.length && !!from.probe === !!to.probe;
    if (!animate || !morphable || prefersReducedMotion()) {
      shown = to;
      schedule();
      return;
    }
    cancelMove = tween(MOVE_MS, (t) => {
      const pts = to.pts.map((q, i) => {
        const a = from.pts[i];
        return [lerp(a[0], q[0], t), lerp(a[1], q[1], t), lerp(a[2], q[2], t)];
      });
      const probe = (to.probe && from.probe)
        ? [lerp(from.probe[0], to.probe[0], t), lerp(from.probe[1], to.probe[1], t), lerp(from.probe[2], to.probe[2], t)]
        : to.probe;
      shown = { pts, probe };
      render();
    });
  }

  /* ── colour-by-similarity domain ────────────────────────────────────── */

  function simDomain() {
    if (state.colorBy !== 'similarity') return null;
    const a = state.selection.a;
    const sim = state.similarity;
    if (a === null || !sim || !sim.cosine || !sim.cosine[a]) return null;
    const row = sim.cosine[a];
    const n = Math.min(row.length, state.items.length);
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < n; i++) {
      if (i === a || i === state.selection.b) continue;
      const v = row[i];
      if (!Number.isFinite(v)) continue;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) return null;
    // A domain that has collapsed says nothing — fall back to the full range.
    if (hi - lo < 0.02) return { a, lo: 0, hi: 1 };
    return { a, lo, hi };
  }

  /* ── caption / chrome ───────────────────────────────────────────────── */

  function axisLabels() {
    const l = Array.isArray(state.axisLabels) && state.axisLabels.length ? state.axisLabels : ['x', 'y', 'z'];
    return [l[0] || 'x', l[1] || 'y', l[2] || 'z'];
  }

  function captionParts() {
    const dim = state.dim || 384;
    const axes = axisLabels().join(' · ');
    if (!state.items.length) return { axes, fact: `3 of ${dim} dimensions · nothing embedded yet` };
    if (state.projection.method === 'pca' && state.totalExplained !== null && state.totalExplained !== undefined) {
      return { axes, fact: `${fmt.pct(state.totalExplained)} of the variance in ${dim} dimensions` };
    }
    return { axes, fact: `3 of ${dim} dimensions` };
  }

  function syncChrome(dom) {
    const n = shown.pts.length;
    const cap = captionParts();
    setText(capAxes, cap.axes);
    setText(capFact, cap.fact);

    const yawDeg = (((view.yaw * 180 / Math.PI) % 360) + 360) % 360;
    setText(hint, `${n} ${n === 1 ? 'point' : 'points'} · yaw ${fmt.deg(yawDeg, 0)}`
      + ` · pitch ${fmt.signed(view.pitch * 180 / Math.PI, 0)}° · ${view.zoom.toFixed(1)}×`);

    // empty / pending states
    const noWords = state.items.length === 0;
    const pending = !noWords && n === 0;
    if (noWords) {
      if (overlay.dataset.mode !== 'empty') {
        overlay.dataset.mode = 'empty';
        overlay.replaceChildren(el('p', { class: 'empty' },
          'Nothing has landed yet. Embed a few words — ',
          el('b', { text: 'obviously related, plus one that isn’t' }),
          ' — and watch three of their ',
          el('span', { class: 'num', text: String(state.dim || 384) }),
          ' dimensions.',
        ));
      }
      overlay.hidden = false;
    } else if (pending) {
      if (overlay.dataset.mode !== 'pending') {
        overlay.dataset.mode = 'pending';
        overlay.replaceChildren(el('p', { class: 'space__pending num', text: 'projecting…' }));
      }
      overlay.hidden = false;
    } else if (!overlay.hidden) {
      overlay.hidden = true;
      overlay.dataset.mode = '';
    }

    // similarity ramp legend
    if (dom) {
      const aWord = state.items[dom.a] ? state.items[dom.a].text : '';
      setText(legendWord, fmt.trunc(aWord, 16));
      setText(legendLo, fmt.n(dom.lo, 3));
      setText(legendHi, fmt.n(dom.hi, 3));
      legend.hidden = false;
    } else if (!legend.hidden) {
      legend.hidden = true;
    }

    // an honest label for anyone who cannot see the canvas
    const { a, b } = state.selection;
    const bits = [`Orbitable projection of ${n} ${n === 1 ? 'word' : 'words'}.`,
      `Axes ${axisLabels().join(', ')} — ${cap.fact}.`];
    if (a !== null && state.items[a]) bits.push(`A is ${state.items[a].text}.`);
    if (b !== null && state.items[b]) bits.push(`B is ${state.items[b].text}.`);
    if (state.probe) bits.push(`Probe ${state.probe.label}.`);
    setAttr(canvas, 'aria-label', bits.join(' '));
  }

  /* ── drawing ────────────────────────────────────────────────────────── */

  function strokeDepthLine(ctx, cam, hex, from, to, segs, base) {
    for (let s = 0; s < segs; s++) {
      const u0 = s / segs, u1 = (s + 1) / segs;
      const p0 = cam(lerp(from[0], to[0], u0), lerp(from[1], to[1], u0), lerp(from[2], to[2], u0));
      const p1 = cam(lerp(from[0], to[0], u1), lerp(from[1], to[1], u1), lerp(from[2], to[2], u1));
      const t = depthT((p0.z + p1.z) / 2);
      ctx.strokeStyle = alpha(hex, base * (0.3 + 0.7 * t));
      ctx.beginPath();
      ctx.moveTo(p0.x, p0.y);
      ctx.lineTo(p1.x, p1.y);
      ctx.stroke();
    }
  }

  function drawGround(ctx, cam, p) {
    const N = 8;
    ctx.lineWidth = 1;
    for (let i = 0; i <= N; i++) {
      const t = -1 + (2 * i) / N;
      const edge = i === 0 || i === N;
      const hex = edge ? p.axis : p.grid;
      const base = edge ? 0.95 : 0.85;
      strokeDepthLine(ctx, cam, hex, [t, GROUND, -1], [t, GROUND, 1], 6, base);
      strokeDepthLine(ctx, cam, hex, [-1, GROUND, t], [1, GROUND, t], 6, base);
    }
  }

  function drawAxes(ctx, cam, p, taken, w, h) {
    const F = fonts();
    const labs = axisLabels();
    const dirs = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    const o = cam(0, 0, 0);

    ctx.lineWidth = 1.25;
    for (let k = 0; k < 3; k++) {
      const d = dirs[k];
      const neg = [-d[0] * AXIS_LEN, -d[1] * AXIS_LEN, -d[2] * AXIS_LEN];
      const pos = [d[0] * AXIS_LEN, d[1] * AXIS_LEN, d[2] * AXIS_LEN];
      strokeDepthLine(ctx, cam, p.axis, neg, [0, 0, 0], 4, 0.55);
      strokeDepthLine(ctx, cam, p.axis, [0, 0, 0], pos, 4, 1);

      const tip = cam(pos[0], pos[1], pos[2]);
      ctx.fillStyle = alpha(p.axis, 0.9);
      ctx.beginPath();
      ctx.arc(tip.x, tip.y, 2.5, 0, Math.PI * 2);
      ctx.fill();

      ctx.font = `500 11px ${F.num}`;
      const tw = ctx.measureText(labs[k]).width;
      const away = Math.hypot(tip.x - o.x, tip.y - o.y) || 1;
      const ux = (tip.x - o.x) / away, uy = (tip.y - o.y) / away;
      const lx = clamp(tip.x + ux * 12 - tw / 2, 4, Math.max(4, w - 4 - tw));
      const ly = clamp(tip.y + uy * 12 - LABEL_H / 2, 2, Math.max(2, h - 2 - LABEL_H));
      const rect = { x: lx, y: ly, w: tw, h: LABEL_H };

      ctx.textBaseline = 'middle';
      ctx.textAlign = 'left';
      ctx.lineJoin = 'round';
      ctx.lineWidth = 3.5;
      ctx.strokeStyle = alpha(p.surface, 0.9);
      ctx.strokeText(labs[k], rect.x, rect.y + LABEL_H / 2);
      ctx.fillStyle = p.muted;
      ctx.fillText(labs[k], rect.x, rect.y + LABEL_H / 2);
      ctx.lineWidth = 1.25;
      taken.push(rect);
    }

    ctx.fillStyle = alpha(p.axis, 0.95);
    ctx.beginPath();
    ctx.arc(o.x, o.y, 2, 0, Math.PI * 2);
    ctx.fill();
  }

  function render() {
    const { ctx, w, h } = fitCanvas(canvas);
    const p = palette();
    const F = fonts();
    const cam = makeCam(view, w, h);
    const dom = simDomain();
    const halo = alpha(p.surface, 0.9);
    const { a, b } = state.selection;

    ctx.font = `500 12px ${F.ui}`;

    // ── the marks, projected ──────────────────────────────────────────
    const marks = [];
    for (let i = 0; i < shown.pts.length; i++) {
      const item = state.items[i];
      if (!item) continue;
      const q = shown.pts[i];
      const s = cam(q[0], q[1], q[2]);
      const role = i === a ? 'a' : i === b ? 'b' : null;
      marks.push({
        kind: 'item', i, role, x: s.x, y: s.y, z: s.z, gx: q[0], gz: q[2],
        text: item.text, hovered: state.hover === i,
      });
    }
    if (shown.probe && state.probe) {
      const q = shown.probe;
      const s = cam(q[0], q[1], q[2]);
      marks.push({
        kind: 'probe', i: -1, role: 'probe', x: s.x, y: s.y, z: s.z, gx: q[0], gz: q[2],
        text: state.probe.label, hovered: hoverProbe,
      });
    }
    marks.sort((u, v) => u.z - v.z);

    // ── the stage ─────────────────────────────────────────────────────
    drawGround(ctx, cam, p);

    // drop lines: only for the marks that matter, or depth reads as noise
    ctx.setLineDash([2, 3]);
    ctx.lineWidth = 1;
    for (const m of marks) {
      if (!m.role && !m.hovered) continue;
      const foot = cam(m.gx, GROUND, m.gz);
      const hex = m.role === 'a' ? p.a : m.role === 'b' ? p.b : m.role === 'probe' ? p.probe : p.ink2;
      ctx.strokeStyle = alpha(hex, 0.35);
      ctx.beginPath();
      ctx.moveTo(m.x, m.y);
      ctx.lineTo(foot.x, foot.y);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.strokeStyle = alpha(hex, 0.5);
      ctx.beginPath();
      ctx.ellipse(foot.x, foot.y, 4, 1.8, 0, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([2, 3]);
    }
    ctx.setLineDash([]);

    const taken = [];
    drawAxes(ctx, cam, p, taken, w, h);

    // ── points, back to front ─────────────────────────────────────────
    for (const m of marks) {
      const t = depthT(m.z);
      let r = (m.role ? R_ROLE : R_POINT) + 2.6 * t;
      if (m.hovered) r += 2;
      m.r = r;

      let hex, fillAlpha;
      if (m.role === 'a') { hex = p.a; fillAlpha = 1; }
      else if (m.role === 'b') { hex = p.b; fillAlpha = 1; }
      else if (m.role === 'probe') { hex = p.probe; fillAlpha = 1; }
      else if (dom && Number.isFinite(state.similarity.cosine[dom.a][m.i])) {
        const c = state.similarity.cosine[dom.a][m.i];
        hex = seqBlue((c - dom.lo) / (dom.hi - dom.lo));
        fillAlpha = 0.9;
      } else {
        hex = p.ink2;
        fillAlpha = 0.5;
      }

      // an opaque ring first — it is what keeps 60 overlapping discs legible
      ctx.globalAlpha = 1;
      ctx.beginPath();
      ctx.arc(m.x, m.y, r, 0, Math.PI * 2);
      ctx.lineWidth = 2;
      ctx.strokeStyle = p.surface;
      ctx.stroke();

      ctx.globalAlpha = fillAlpha * (0.55 + 0.45 * t);
      ctx.fillStyle = hex;
      ctx.fill();
      ctx.globalAlpha = 1;

      if (m.role) {
        ctx.beginPath();
        ctx.arc(m.x, m.y, r + 3.5, 0, Math.PI * 2);
        ctx.lineWidth = 1;
        ctx.strokeStyle = alpha(hex, 0.45);
        ctx.stroke();
      }
      if (m.hovered) {
        ctx.beginPath();
        ctx.arc(m.x, m.y, r + 5.5, 0, Math.PI * 2);
        ctx.lineWidth = 1.5;
        ctx.strokeStyle = alpha(p.ink, 0.55);
        ctx.stroke();
      }
    }

    // ── labels: the named four always, the rest only if they fit ──────
    const priority = marks.filter((m) => m.role || m.hovered);
    const rest = marks.filter((m) => !m.role && !m.hovered).sort((u, v) => v.z - u.z);

    for (const m of [...priority, ...rest]) {
      const force = Boolean(m.role || m.hovered);
      const badge = m.role === 'a' ? 'A' : m.role === 'b' ? 'B' : m.role === 'probe' ? 'PROBE' : null;
      const text = fmt.trunc(m.text, m.kind === 'probe' ? 24 : 18);
      const wpx = labelWidth(ctx, F, badge, text);
      const rect = placeLabel(m.x, m.y, m.r, wpx, w, h, taken, force);
      if (!rect) continue;
      taken.push(rect);
      const badgeCol = m.role === 'a' ? p.a : m.role === 'b' ? p.b : p.probe;
      const textCol = force ? p.ink : alpha(p.ink2, 0.55 + 0.45 * depthT(m.z));
      drawLabel(ctx, F, rect, badge, text, badgeCol, textCol, halo);
    }

    // nearest first, so a click over a pile picks the point in front
    hits = marks.slice().sort((u, v) => v.z - u.z);
    syncChrome(dom);
  }

  function schedule() {
    if (frame) return;
    frame = requestAnimationFrame(() => { frame = 0; render(); });
  }

  /* ── hit testing + tooltip ──────────────────────────────────────────── */

  function hitAt(x, y) {
    for (const m of hits) {
      if (Math.hypot(x - m.x, y - m.y) <= m.r + 3) return m;
    }
    return null;
  }

  function tipFor(m, ev) {
    const labs = axisLabels();
    const src = m.kind === 'probe'
      ? (state.probe && state.probe.coords) || [0, 0, 0]
      : state.coords[m.i] || [0, 0, 0];
    const rows = labs.map((lab, k) => (
      `<dt class="num">${escapeHtml(lab)}</dt><dd>${fmt.signed(src[k] || 0, 3)}</dd>`
    ));

    const a = state.selection.a;
    if (m.kind === 'item' && a !== null && a !== m.i && state.similarity
        && state.similarity.cosine && state.similarity.cosine[a]
        && Number.isFinite(state.similarity.cosine[a][m.i])) {
      const aWord = state.items[a] ? fmt.trunc(state.items[a].text, 14) : '';
      rows.push(`<dt>cos to <span class="word">${escapeHtml(aWord)}</span></dt>`
        + `<dd>${fmt.n(state.similarity.cosine[a][m.i], 3)}</dd>`);
    }

    const role = m.role === 'a' ? 'slot A' : m.role === 'b' ? 'slot B'
      : m.role === 'probe' ? (state.probe && state.probe.kind === 'arithmetic' ? 'arithmetic probe' : 'probe') : null;

    tooltip.show(ev.clientX, ev.clientY,
      `<div class="tt-word">${escapeHtml(m.text)}</div>`
      + (role ? `<div class="tt-key">${escapeHtml(role)}</div>` : '')
      + `<dl>${rows.join('')}</dl>`);
  }

  /* ── view control ───────────────────────────────────────────────────── */

  function setView(next, animate) {
    const clamped = {
      yaw: next.yaw,
      pitch: clamp(next.pitch, -PITCH_LIMIT, PITCH_LIMIT),
      zoom: clamp(next.zoom, ZOOM_MIN, ZOOM_MAX),
    };
    cancelOrbit();
    if (!animate || prefersReducedMotion()) {
      view = clamped;
      schedule();
      return;
    }
    const from = { ...view };
    cancelOrbit = tween(MOVE_MS, (t) => {
      view = {
        yaw: lerp(from.yaw, clamped.yaw, t),
        pitch: lerp(from.pitch, clamped.pitch, t),
        zoom: lerp(from.zoom, clamped.zoom, t),
      };
      render();
    });
  }

  const nudge = (dyaw, dpitch) => setView({ ...view, yaw: view.yaw + dyaw, pitch: view.pitch + dpitch }, false);
  const zoomBy = (f) => setView({ ...view, zoom: view.zoom * f }, false);

  /* ── pointer ────────────────────────────────────────────────────────── */

  let drag = null;

  canvas.addEventListener('pointerdown', (ev) => {
    if (ev.button !== 0) return;
    canvas.focus();
    const at = localPoint(canvas, ev);
    drag = { id: ev.pointerId, x: ev.clientX, y: ev.clientY, moved: 0, hit: hitAt(at.x, at.y) };
    canvas.setPointerCapture(ev.pointerId);
    canvas.dataset.grabbing = 'true';
    tooltip.hide();
  });

  canvas.addEventListener('pointermove', (ev) => {
    const at = localPoint(canvas, ev);
    if (drag && drag.id === ev.pointerId) {
      const dx = ev.clientX - drag.x;
      const dy = ev.clientY - drag.y;
      drag.moved += Math.abs(dx) + Math.abs(dy);
      drag.x = ev.clientX;
      drag.y = ev.clientY;
      cancelOrbit();
      view = {
        yaw: view.yaw + dx * 0.0085,
        pitch: clamp(view.pitch + dy * 0.0085, -PITCH_LIMIT, PITCH_LIMIT),
        zoom: view.zoom,
      };
      schedule();
      return;
    }
    const m = hitAt(at.x, at.y);
    canvas.dataset.over = m ? 'point' : '';
    const wasProbe = hoverProbe;
    hoverProbe = Boolean(m && m.kind === 'probe');
    if (wasProbe !== hoverProbe) schedule();
    if (!m) {
      actions.setHover(null);
      tooltip.hide();
      return;
    }
    actions.setHover(m.kind === 'item' ? m.i : null);
    tipFor(m, ev);
  });

  function endDrag(ev) {
    if (!drag || drag.id !== ev.pointerId) return;
    const wasClick = drag.moved < 5;
    const hit = drag.hit;
    drag = null;
    canvas.dataset.grabbing = '';
    if (canvas.hasPointerCapture(ev.pointerId)) canvas.releasePointerCapture(ev.pointerId);
    if (wasClick && hit && hit.kind === 'item') actions.pick(hit.i);
  }

  canvas.addEventListener('pointerup', endDrag);
  canvas.addEventListener('pointercancel', (ev) => {
    if (drag && drag.id === ev.pointerId) { drag = null; canvas.dataset.grabbing = ''; }
  });

  canvas.addEventListener('pointerleave', () => {
    canvas.dataset.over = '';
    if (hoverProbe) { hoverProbe = false; schedule(); }
    actions.setHover(null);
    tooltip.hide();
  });

  canvas.addEventListener('dblclick', (ev) => {
    const at = localPoint(canvas, ev);
    if (!hitAt(at.x, at.y)) actions.clearSelection();
  });

  canvas.addEventListener('wheel', (ev) => {
    // This canvas is 60vh tall and sits in the middle of a scrolling page.
    // Swallowing every wheel event traps the page the instant the pointer
    // crosses it — you go to scroll past the projection and instead you zoom it.
    // So zoom is opt-in: focus the view (click it) or hold Ctrl/⌘. Otherwise
    // the wheel belongs to the page, and we don't preventDefault at all.
    const armed = document.activeElement === canvas || ev.ctrlKey || ev.metaKey;
    if (!armed) return;
    ev.preventDefault();
    const step = ev.deltaMode === 1 ? ev.deltaY * 16 : ev.deltaY;
    zoomBy(Math.exp(-clamp(step, -240, 240) * 0.0014));
  }, { passive: false });

  canvas.addEventListener('keydown', (ev) => {
    const step = ev.shiftKey ? 0.035 : 0.12;
    switch (ev.key) {
      case 'ArrowLeft': nudge(-step, 0); break;
      case 'ArrowRight': nudge(step, 0); break;
      case 'ArrowUp': nudge(0, -step); break;
      case 'ArrowDown': nudge(0, step); break;
      case '+': case '=': zoomBy(1.15); break;
      case '-': case '_': zoomBy(1 / 1.15); break;
      case 'r': case 'R': case 'Home': setView({ ...HOME }, true); break;
      case 'Escape': actions.setHover(null); tooltip.hide(); return;
      case 'Enter': case ' ':
        if (state.hover !== null) actions.pick(state.hover);
        else return;
        break;
      default: return;
    }
    ev.preventDefault();
  });

  resetBtn.addEventListener('click', () => { setView({ ...HOME }, true); canvas.focus(); });

  /* ── wiring ─────────────────────────────────────────────────────────── */

  on('projection', () => retarget(true));
  on('lexicon', () => { hoverProbe = false; retarget(false); });
  on('probe', () => retarget(true));
  on('selection', schedule);
  on('hover', schedule);
  on('similarity', schedule);
  on('view', schedule);
  on('theme', () => { _fonts = null; schedule(); });
  onResize(stage, schedule);

  if (document.fonts && document.fonts.ready) {
    document.fonts.ready.then(schedule).catch(() => {});
  }

  shown = targetFrame();
  schedule();
}
