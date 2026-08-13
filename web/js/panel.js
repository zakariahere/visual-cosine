/* ── COSINE · panel ──────────────────────────────────────────────────────
   The control column. Everything the user types lives here: the lexicon,
   the teaching presets, the projection controls, the colour rule, the probe
   and the arithmetic field.

   Nothing in this file computes linear algebra and nothing assigns to state —
   every change goes out through actions.* and comes back as an event.
   ───────────────────────────────────────────────────────────────────────── */

import { state, on, actions, SLOT } from './store.js';
import { el, fill, fmt, seqBlue, clamp, escapeHtml, tooltip } from './kit.js';

/* ── presets ──────────────────────────────────────────────────────────────
   Four sets, each one making a different point. The reason line is the
   teaching — it says what to go and look at once the words have landed. */

const PRESETS = [
  {
    name: 'Animals & vehicles',
    why: 'Two obvious clusters. PC1 splits them before you read a single number.',
    words: ['cat', 'dog', 'horse', 'rabbit', 'elephant', 'sparrow',
            'car', 'truck', 'bicycle', 'airplane', 'submarine', 'tractor'],
  },
  {
    name: 'Royalty & gender',
    why: 'Two parallel axes — rank and gender. Then try king − man + woman below.',
    words: ['king', 'queen', 'man', 'woman', 'prince', 'princess',
            'boy', 'girl', 'father', 'mother', 'actor', 'actress'],
  },
  {
    name: 'Polysemy',
    why: 'One string, two lives. Bare “bank” and “mouse” drift toward the company they keep.',
    words: ['bank', 'river bank', 'investment bank', 'river', 'money', 'loan',
            'mouse', 'computer mouse', 'field mouse', 'keyboard', 'cheese', 'barn'],
  },
  {
    name: 'Near-synonyms',
    why: 'Ten ways to say happy. Every cosine lands high — the matrix “range” scale earns its keep.',
    words: ['happy', 'glad', 'joyful', 'cheerful', 'delighted',
            'pleased', 'thrilled', 'elated', 'merry', 'upbeat'],
  },
];

const AXIS_LETTER = ['X', 'Y', 'Z'];
const MAX_TEXTS = 200;

export function mount(root) {
  /* ── module-local bookkeeping (never state) ─────────────────────────── */
  let busy = false;        // an action is in flight
  let pending = null;      // which of my fields owns the next status: embed|query|arith
  let lastSynced = '';     // the textarea value this module wrote itself

  const platform =
    (navigator.userAgentData && navigator.userAgentData.platform) ||
    navigator.platform || navigator.userAgent || '';
  const submitKey = (/mac|iphone|ipad/i.test(platform) ? '⌘' : 'Ctrl') + ' + Enter';

  /* ── small builders ─────────────────────────────────────────────────── */

  function section(title, hint, ...children) {
    return el('section', { class: 'pnl-sec' },
      el('div', { class: 'pnl-sec__head' },
        el('h3', { class: 'label pnl-sec__t', text: title }),
        hint ? el('p', { class: 'pnl-sec__hint', text: hint }) : null,
      ),
      ...children,
    );
  }

  function segControl(ariaLabel, options, isOn, choose) {
    const buttons = options.map(([value, label]) => el('button', {
      class: 'seg__opt', type: 'button', 'aria-pressed': 'false',
      onclick: () => choose(value),
    }, label));
    return {
      node: el('div', { class: 'seg', role: 'group', 'aria-label': ariaLabel }, buttons),
      sync() {
        buttons.forEach((b, i) => b.setAttribute('aria-pressed', String(isOn(options[i][0]))));
      },
    };
  }

  function errNode() {
    return el('p', { class: 'pnl-err', 'aria-live': 'polite', hidden: true });
  }

  function showErr(node, message) {
    node.textContent = message || '';
    node.hidden = !message;
  }

  /* ── 1 · lexicon ────────────────────────────────────────────────────── */

  const headCount = el('p', { class: 'card__hint num' });

  const ta = el('textarea', {
    class: 'field pnl-lex', id: 'pnl-lexicon', rows: '6',
    spellcheck: 'false', autocomplete: 'off', autocapitalize: 'off',
    placeholder: 'cat\ndog\nsubmarine\n\none word or phrase per line',
    'aria-label': 'Lexicon — one word or phrase per line',
    oninput: () => syncCount(),
    onkeydown: (e) => {
      if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) { e.preventDefault(); submitLexicon(); }
    },
  });

  const embedBtn = el('button', { class: 'btn', type: 'submit' }, 'Embed');
  const lexErr = errNode();
  const runLine = el('p', { class: 'num pnl-run' });
  const chipsWrap = el('div', { class: 'pnl-chips' });

  const lexForm = el('form', {
    class: 'pnl-form',
    onsubmit: (e) => { e.preventDefault(); submitLexicon(); },
  },
    ta,
    el('div', { class: 'pnl-submit' },
      embedBtn,
      el('span', { class: 'pnl-key', text: submitKey }),
    ),
    lexErr,
  );

  function lexiconTexts() {
    const seen = new Set();
    const out = [];
    for (const raw of ta.value.split('\n')) {
      const t = raw.trim();
      if (!t || seen.has(t)) continue;
      seen.add(t);
      out.push(t);
    }
    return out;
  }

  function syncCount() {
    const n = lexiconTexts().length;
    if (n) fill(embedBtn, 'Embed ', el('span', { class: 'num', text: String(n) }), n === 1 ? ' word' : ' words');
    else if (state.items.length) fill(embedBtn, 'Clear the lexicon');
    else fill(embedBtn, 'Embed');
    embedBtn.disabled = busy || (n === 0 && state.items.length === 0);
  }

  function submitLexicon() {
    const texts = lexiconTexts();
    if (texts.length > MAX_TEXTS) {
      showErr(lexErr, `That is ${texts.length} lines — the embedder takes ${MAX_TEXTS} at a time. Trim the list and try again.`);
      return;
    }
    showErr(lexErr, '');
    lastSynced = ta.value;
    pending = 'embed';
    actions.embed(texts);
  }

  function removeWord(index) {
    const texts = state.items.filter((_, j) => j !== index).map((it) => it.text);
    ta.value = texts.join('\n');
    lastSynced = ta.value;
    syncCount();
    showErr(lexErr, '');
    pending = 'embed';
    actions.embed(texts);
  }

  function syncTextarea() {
    const next = state.items.map((it) => it.text).join('\n');
    if (ta.value === lastSynced || ta.value.trim() === '') {
      ta.value = next;
      lastSynced = next;
    }
    syncCount();
  }

  function renderChips() {
    headCount.textContent = state.items.length
      ? `${state.items.length} ${state.items.length === 1 ? 'word' : 'words'}`
      : '';

    if (!state.items.length) {
      fill(chipsWrap, el('p', { class: 'empty' },
        'Nothing embedded yet. Add a few words that are obviously related — ',
        el('b', { text: 'and one that isn’t' }),
        '. Or start with a preset.',
      ));
      return;
    }

    const { a, b } = state.selection;
    fill(chipsWrap, state.items.map((it, i) => {
      const role = i === a ? 'a' : i === b ? 'b' : '';
      return el('span', { class: 'chip pnl-chip' + (role ? ' chip--' + role : ''), title: it.text },
        el('button', {
          class: 'pnl-chip__pick word', type: 'button',
          'aria-pressed': String(Boolean(role)),
          data: { focusKey: `chip-pick-${i}` },
          text: it.text,
          onclick: () => actions.pick(i),
          onmouseenter: () => actions.setHover(i),
          onmouseleave: () => actions.setHover(null),
          onfocus: () => actions.setHover(i),
          onblur: () => actions.setHover(null),
        }),
        // the hue never travels alone — the slot letter rides with it
        role ? el('span', { class: 'pnl-role', 'data-role': role, text: role.toUpperCase() }) : null,
        el('button', {
          class: 'chip__x', type: 'button', text: '✕',
          'aria-label': `Remove ${it.text} and re-embed`,
          onclick: () => removeWord(i),
        }),
      );
    }));
  }

  function renderRun() {
    if (!state.items.length || !state.model) { runLine.textContent = ''; return; }
    const ms = state.tookMs === null || state.tookMs === undefined ? null : `${state.tookMs} ms`;
    runLine.textContent = [state.model, `${state.dim} dims`, ms].filter(Boolean).join(' · ');
  }

  /* ── 2 · presets ────────────────────────────────────────────────────── */

  function applyPreset(p) {
    ta.value = p.words.join('\n');
    lastSynced = ta.value;
    syncCount();
    showErr(lexErr, '');
    pending = 'embed';
    actions.embed(p.words);
  }

  const presetList = el('div', { class: 'pnl-presets' },
    PRESETS.map((p) => el('button', {
      class: 'pnl-preset', type: 'button', onclick: () => applyPreset(p),
    },
      el('span', { class: 'pnl-preset__top' },
        el('span', { class: 'pnl-preset__name', text: p.name }),
        el('span', { class: 'num pnl-preset__n', text: String(p.words.length) }),
      ),
      el('span', { class: 'pnl-preset__why', text: p.why }),
    )),
  );

  /* ── 3 · projection ─────────────────────────────────────────────────── */

  const projSeg = segControl('Projection method',
    [['pca', 'PCA'], ['raw', 'raw dims']],
    (v) => state.projection.method === v,
    (v) => {
      if (state.projection.method === v) return;
      actions.setProjection({ method: v, axes: state.projection.axes });
      renderProjection();   // state.projection is set before the fetch — show it now
    },
  );

  const varBlock = el('div', { class: 'pnl-var' });

  const axisInputs = AXIS_LETTER.map((letter, k) => el('input', {
    class: 'field num pnl-axis__in', type: 'number', min: '0', max: '383', step: '1',
    id: `pnl-axis-${k}`, 'aria-label': `Dimension shown on the ${letter} axis`,
    onchange: () => commitAxis(k),
    onkeydown: (e) => { if (e.key === 'Enter') { e.preventDefault(); commitAxis(k); } },
  }));

  const rawBlock = el('div', { class: 'pnl-raw' },
    el('div', { class: 'pnl-axes' },
      AXIS_LETTER.map((letter, k) => el('div', { class: 'pnl-axis' },
        el('label', { class: 'label', for: `pnl-axis-${k}`, text: letter }),
        axisInputs[k],
      )),
    ),
    el('p', { class: 'pnl-note', text: 'or click a cell in the rail' }),
  );

  function commitAxis(k) {
    const input = axisInputs[k];
    const raw = Number(input.value);
    const current = state.projection.axes[k];
    if (!Number.isFinite(raw)) { input.value = String(current); return; }
    const next = clamp(Math.round(raw), 0, Math.max(0, state.dim - 1));
    input.value = String(next);
    if (next === current && state.projection.method === 'raw') return;
    actions.setAxis(k, next);
    renderProjection();
  }

  function renderProjection() {
    projSeg.sync();
    const pca = state.projection.method === 'pca';
    varBlock.hidden = !pca;
    rawBlock.hidden = pca;

    if (pca) {
      const ex = state.explained;
      if (!ex || !ex.length || !state.items.length) {
        fill(varBlock, el('p', { class: 'pnl-note', text: 'Embed some words and the three components appear here.' }));
      } else {
        fill(varBlock,
          ex.slice(0, 3).map((v, k) => el('div', { class: 'pnl-varrow' },
            el('span', { class: 'num pnl-varrow__k', text: state.axisLabels[k] || `PC${k + 1}` }),
            el('span', { class: 'pnl-varrow__track' },
              el('i', { class: 'pnl-varrow__fill', style: { width: (clamp(v, 0, 1) * 100).toFixed(1) + '%' } }),
            ),
            el('span', { class: 'num pnl-varrow__v', text: fmt.pct(v) }),
          )),
          el('p', { class: 'pnl-note' },
            el('span', { class: 'num', text: fmt.pct(state.totalExplained || 0) }),
            ' of the variance in ',
            el('span', { class: 'num', text: String(state.dim) }),
            ' dimensions',
          ),
        );
      }
    } else {
      axisInputs.forEach((input, k) => {
        input.max = String(Math.max(0, state.dim - 1));
        input.value = String(state.projection.axes[k]);
      });
    }
  }

  /* ── 4 · colour by ──────────────────────────────────────────────────── */

  const colorSeg = segControl('Point colour',
    [['role', 'role'], ['similarity', 'similarity to A']],
    (v) => state.colorBy === v,
    (v) => actions.setColorBy(v),
  );
  const colorNote = el('p', { class: 'pnl-note', hidden: true });

  function renderView() {
    colorSeg.sync();
    const needsA = state.colorBy === 'similarity' && state.selection.a === null;
    colorNote.textContent = needsA
      ? 'Pick a word as A — the ramp measures cosine to A.'
      : state.colorBy === 'similarity'
        ? 'Every point is shaded by its cosine to A.'
        : 'Only A, B and the probe carry a hue.';
    colorNote.hidden = false;
  }

  /* ── ranked neighbour lists (shared by probe + arithmetic) ──────────── */

  function neighborList(neighbors) {
    const rows = (neighbors || []).map((n, r) => {
      const item = state.items[n.index];
      if (!item) return null;
      const t = clamp(n.cosine, 0, 1);
      const isB = state.selection.b === n.index;
      const isA = state.selection.a === n.index;
      const tip =
        `<div class="tt-word">${escapeHtml(item.text)}</div>` +
        `<dl><dt>cosine</dt><dd>${fmt.n(n.cosine)}</dd>` +
        `<dt>dot</dt><dd>${fmt.n(n.dot)}</dd></dl>` +
        `<div class="tt-key">${isB ? 'Already B' : 'Click to set as B'}</div>`;
      return el('li', {},
        el('button', {
          class: 'pnl-nb', type: 'button',
          'data-role': isB ? 'b' : isA ? 'a' : '',
          'aria-pressed': String(isB),
          data: { focusKey: `nb-${n.index}` },
          onclick: () => actions.select(SLOT.B, n.index),
          onmousemove: (e) => tooltip.show(e.clientX, e.clientY, tip),
          onmouseenter: () => actions.setHover(n.index),
          onmouseleave: () => { tooltip.hide(); actions.setHover(null); },
          onfocus: () => actions.setHover(n.index),
          onblur: () => { tooltip.hide(); actions.setHover(null); },
        },
          el('span', { class: 'num pnl-nb__r', text: String(r + 1) }),
          el('span', { class: 'word pnl-nb__w', text: item.text }),
          el('span', {
            class: 'pnl-role pnl-nb__role', 'data-role': isB ? 'b' : isA ? 'a' : '',
            text: isB ? 'B' : isA ? 'A' : '',
          }),
          el('span', { class: 'num pnl-nb__c', text: fmt.n(n.cosine) }),
          el('span', { class: 'pnl-nb__bar' },
            el('i', { style: { width: (t * 100).toFixed(1) + '%', background: seqBlue(t) } }),
          ),
        ),
      );
    }).filter(Boolean);

    if (!rows.length) return el('p', { class: 'pnl-note', text: 'Nothing came back to rank.' });
    return el('ol', { class: 'pnl-nbs' }, rows);
  }

  // The result goes; whatever you typed stays, so you can nudge it and re-run.
  function clearButton(label) {
    return el('button', {
      class: 'btn btn--ghost btn--sm', type: 'button', text: label,
      onclick: () => actions.clearProbe(),
    });
  }

  /* ── 5 · probe ──────────────────────────────────────────────────────── */

  const probeIn = el('input', {
    class: 'field', type: 'text', id: 'pnl-probe',
    placeholder: 'a word that isn’t in the list',
    spellcheck: 'false', autocomplete: 'off',
    'aria-label': 'Probe word',
  });
  const probeBtn = el('button', { class: 'btn btn--ghost', type: 'submit', text: 'Find nearest' });
  const probeErr = errNode();
  const probeOut = el('div', { class: 'pnl-res', hidden: true });

  const probeForm = el('form', {
    class: 'pnl-form',
    onsubmit: (e) => {
      e.preventDefault();
      const q = probeIn.value.trim();
      if (!q) { showErr(probeErr, 'Type a word first — the probe needs something to embed.'); return; }
      showErr(probeErr, '');
      pending = 'query';
      actions.query(q);
    },
  },
    el('div', { class: 'pnl-inline' }, probeIn, probeBtn),
    probeErr,
  );

  /* ── 6 · arithmetic ─────────────────────────────────────────────────── */

  const arithIn = el('input', {
    class: 'field', type: 'text', id: 'pnl-arith',
    placeholder: 'king - man + woman',
    spellcheck: 'false', autocomplete: 'off',
    'aria-label': 'Vector arithmetic expression',
  });
  const arithBtn = el('button', { class: 'btn btn--ghost', type: 'submit', text: 'Compute' });
  const arithErr = errNode();
  const arithOut = el('div', { class: 'pnl-res', hidden: true });

  const arithForm = el('form', {
    class: 'pnl-form',
    onsubmit: (e) => {
      e.preventDefault();
      const expr = arithIn.value.trim();
      if (!expr) { showErr(arithErr, 'Write an expression first, like king − man + woman.'); return; }
      showErr(arithErr, '');
      pending = 'arith';
      actions.arithmetic(expr);
    },
  },
    el('div', { class: 'pnl-inline' }, arithIn, arithBtn),
    arithErr,
  );

  function renderProbe() {
    const p = state.probe;
    const query = p && p.kind === 'query' ? p : null;
    const arith = p && p.kind === 'arithmetic' ? p : null;

    probeOut.hidden = !query;
    if (query) {
      fill(probeOut,
        el('div', { class: 'pnl-res__head' },
          el('span', { class: 'chip chip--probe pnl-res__chip' },
            el('span', { class: 'word', text: query.label })),
          clearButton('Clear probe'),
        ),
        neighborList(query.neighbors),
      );
    } else {
      fill(probeOut);
    }

    arithOut.hidden = !arith;
    if (arith) {
      const terms = arith.terms || [];
      fill(arithOut,
        el('div', { class: 'pnl-res__head' },
          el('div', { class: 'pnl-terms' },
            terms.map((t) => el('span', { class: 'chip pnl-term' },
              el('span', {
                class: 'num pnl-term__sign', 'data-sign': t.sign < 0 ? 'neg' : 'pos',
                text: t.sign < 0 ? fmt.minus : '+',
              }),
              el('span', { class: 'word', text: t.text }),
            )),
          ),
          clearButton('Clear result'),
        ),
        el('p', { class: 'pnl-note' },
          'result vector, length ',
          el('span', { class: 'num', text: fmt.n(arith.norm) }),
        ),
        neighborList(arith.neighbors),
      );
    } else {
      fill(arithOut);
    }
  }

  /* ── status → button state + inline errors ──────────────────────────── */

  function onStatus({ status, message }) {
    busy = status === 'loading';
    probeBtn.disabled = busy;
    arithBtn.disabled = busy;
    syncCount();
    if (!pending) return;
    const node = pending === 'embed' ? lexErr : pending === 'query' ? probeErr : arithErr;
    if (status === 'error') { showErr(node, message); pending = null; }
    else if (status === 'ready') { showErr(node, ''); pending = null; }
  }

  /* ── assemble ───────────────────────────────────────────────────────── */

  fill(root,
    el('header', { class: 'card__head' },
      el('h2', { class: 'card__title', text: 'Controls' }),
      headCount,
    ),
    el('div', { class: 'card__body pnl' },

      section('Lexicon', 'one per line', lexForm, runLine, chipsWrap),

      el('hr', { class: 'hairline' }),
      section('Presets', 'each one shows something different', presetList),

      el('hr', { class: 'hairline' }),
      section('Projection', null, projSeg.node, varBlock, rawBlock),

      el('hr', { class: 'hairline' }),
      section('Colour by', null, colorSeg.node, colorNote),

      el('hr', { class: 'hairline' }),
      section('Probe', 'nearest words in your lexicon', probeForm, probeOut),

      el('hr', { class: 'hairline' }),
      section('Arithmetic', 'add and subtract meaning', arithForm, arithOut),
    ),
  );

  /* ── subscriptions ──────────────────────────────────────────────────── */

  on('lexicon', () => { syncTextarea(); renderChips(); renderRun(); renderProbe(); renderProjection(); });
  on('projection', renderProjection);
  /**
   * Rebuilding these lists with replaceChildren removes the node the user is
   * standing on. Press Enter on a chip to pick A and the button vanishes,
   * focus falls to <body>, and reaching B means tabbing in from the top of the
   * document again — on the panel's own designated keyboard path to A and B.
   * Re-find the equivalent node by its key afterwards and hand focus back.
   */
  function keepFocus(render) {
    const active = document.activeElement;
    const key = active && root.contains(active) ? active.dataset.focusKey : null;
    render();
    if (!key) return;
    const next = root.querySelector(`[data-focus-key="${CSS.escape(key)}"]`);
    if (next && next !== document.activeElement) next.focus({ preventScroll: true });
  }

  on('selection', () => keepFocus(() => { renderChips(); renderProbe(); renderView(); }));
  on('probe', renderProbe);
  on('view', renderView);
  on('status', onStatus);
  // The neighbour bars carry a palette hex inline — a theme flip must repaint them.
  on('theme', () => { renderProbe(); renderProjection(); });

  /* ── first paint, before any data exists ────────────────────────────── */

  syncCount();
  renderChips();
  renderRun();
  renderProjection();
  renderView();
  renderProbe();
}
