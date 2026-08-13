/* ── COSINE · store ──────────────────────────────────────────────────────
   One state object, one event bus, one set of actions. Modules read `state`
   and subscribe with `on()`; they never assign to state and never call fetch.
   Every piece of linear algebra here is a round trip to NumPy — that is the
   point of the tool, not an accident of the architecture.
   ───────────────────────────────────────────────────────────────────────── */

export const SLOT = Object.freeze({ A: 'a', B: 'b' });

export const state = {
  status: 'boot',
  message: '',

  model: '',
  dim: 384,

  items: [],            // [{ text, vector: number[], norm }]
  tookMs: null,

  coords: [],           // parallel to items
  axisLabels: ['PC1', 'PC2', 'PC3'],
  explained: null,
  totalExplained: null,
  loadings: null,       // [3][dim] signed, pca only
  center: null,
  scale: 1,
  projection: { method: 'pca', axes: [0, 1, 2] },

  similarity: null,     // { cosine, dot, norms, min, max }

  selection: { a: null, b: null },
  hover: null,
  pair: null,

  probe: null,          // { kind, label, vector, coords, neighbors, terms?, norm }

  matrixScale: 'signed',
  colorBy: 'role',
  theme: 'dark',
};

/* ── event bus ────────────────────────────────────────────────────────── */

const listeners = new Map();

export function on(event, handler) {
  if (!listeners.has(event)) listeners.set(event, new Set());
  listeners.get(event).add(handler);
  return () => listeners.get(event)?.delete(handler);
}

export function emit(event, payload = {}) {
  const set = listeners.get(event);
  if (!set) return;
  for (const fn of [...set]) {
    try {
      fn(payload);
    } catch (err) {
      // One broken module must not stop the others from redrawing.
      console.error(`[${event}]`, err);
    }
  }
}

/* ── http ─────────────────────────────────────────────────────────────── */

async function post(path, body) {
  const res = await fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({ error: `${res.status} ${res.statusText}` }));
  if (!res.ok) throw new Error(data.error || `${res.status} ${res.statusText}`);
  return data;
}

export const api = {
  async health() {
    const res = await fetch('/api/health');
    if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
    return res.json();
  },
  embed: (texts) => post('/api/embed', { texts }),
  project: (body) => post('/api/project', body),
  similarity: (vectors) => post('/api/similarity', { vectors }),
  pair: (a, b) => post('/api/pair', { a, b }),
  neighbors: (query, vectors, k = 10) => post('/api/neighbors', { query, vectors, k }),
  arithmetic: (expression, texts) => post('/api/arithmetic', { expression, texts }),
};

/* ── internals ────────────────────────────────────────────────────────── */

function setStatus(status, message = '') {
  state.status = status;
  state.message = message;
  emit('status', { status, message });
}

function fail(err) {
  setStatus('error', err && err.message ? err.message : String(err));
}

const vectorsOf = () => state.items.map((it) => it.vector);

/** Refetch the projection for the current lexicon + probe. */
async function reproject() {
  if (!state.items.length) {
    state.coords = [];
    state.loadings = null;
    state.center = null;
    emit('projection', {});
    return;
  }
  const body = {
    vectors: vectorsOf(),
    method: state.projection.method,
    axes: state.projection.axes,
    extra: state.probe ? [state.probe.vector] : null,
  };
  const p = await api.project(body);
  state.coords = p.coords;
  state.axisLabels = p.axisLabels;
  state.explained = p.explained;
  state.totalExplained = p.totalExplained;
  state.loadings = p.loadings;
  state.center = p.center;
  state.scale = p.scale || 1;
  if (state.probe) state.probe.coords = p.extraCoords ? p.extraCoords[0] : null;
  emit('projection', {});
}

/**
 * Refetch the pair decomposition when — and only when — both slots are filled.
 * Requests are stamped: two clicks in quick succession put two fetches in flight
 * over separate connections, and without this the slower one can land last and
 * leave state.pair describing a pair the user is no longer looking at.
 */
let pairSeq = 0;

async function refreshPair() {
  const { a, b } = state.selection;
  const seq = ++pairSeq;
  if (a === null || b === null || a === b || !state.items[a] || !state.items[b]) {
    if (state.pair !== null) {
      state.pair = null;
      emit('pair', { pair: null });
    }
    return;
  }
  try {
    const res = await api.pair(state.items[a].vector, state.items[b].vector);
    if (seq !== pairSeq) return; // superseded while in flight
    state.pair = res;
    emit('pair', { pair: state.pair });
  } catch (err) {
    if (seq !== pairSeq) return;
    state.pair = null;
    emit('pair', { pair: null });
    fail(err);
  }
}

/* ── actions ──────────────────────────────────────────────────────────── */

export const actions = {
  async boot() {
    try {
      const h = await api.health();
      state.model = h.model;
      state.dim = h.dim;
      setStatus('ready', h.warm ? 'Model loaded.' : 'Ready — the model loads on your first embed.');
      emit('lexicon', { items: state.items });
    } catch (err) {
      fail(new Error('No backend on :8777. Start it with  py backend/server.py'));
    }
  },

  async embed(texts) {
    const clean = (texts || []).map((t) => String(t).trim()).filter(Boolean);
    if (!clean.length) {
      state.items = [];
      state.coords = [];
      state.similarity = null;
      state.pair = null;
      state.probe = null;
      state.selection = { a: null, b: null };
      emit('lexicon', { items: state.items });
      emit('projection', {});
      emit('similarity', {});
      emit('selection', { a: null, b: null });
      emit('pair', { pair: null });
      emit('probe', { probe: null });
      setStatus('ready', 'Lexicon cleared.');
      return;
    }
    setStatus('loading', `Embedding ${clean.length} ${clean.length === 1 ? 'word' : 'words'}…`);
    try {
      const res = await api.embed(clean);
      state.model = res.model;
      state.dim = res.dim;
      state.tookMs = res.took_ms;
      state.items = res.items;
      state.selection = { a: null, b: null };
      state.pair = null;
      state.probe = null;
      pairSeq++;

      // Everything derived still describes the PREVIOUS lexicon, and will until
      // /api/project and /api/similarity land two awaits from now. Clear it
      // before anyone hears about the new words — otherwise a module with a
      // same-length lexicon hangs the right label on the wrong number, which is
      // the one failure an instrument must never have.
      state.coords = [];
      state.similarity = null;
      state.explained = null;
      state.totalExplained = null;
      state.loadings = null;
      state.center = null;

      emit('lexicon', { items: state.items });
      emit('projection', {});
      emit('similarity', {});
      emit('selection', { a: null, b: null });
      emit('pair', { pair: null });
      emit('probe', { probe: null });

      await reproject();
      state.similarity = await api.similarity(vectorsOf());
      emit('similarity', {});
      setStatus('ready', `${res.items.length} embedded in ${res.took_ms} ms.`);
    } catch (err) {
      fail(err);
    }
  },

  async setProjection({ method, axes }) {
    state.projection = {
      method: method || state.projection.method,
      axes: axes || state.projection.axes,
    };
    try {
      setStatus('loading', 'Reprojecting…');
      await reproject();
      setStatus('ready', state.projection.method === 'pca'
        ? `PCA — ${((state.totalExplained || 0) * 100).toFixed(1)}% of the variance in ${state.dim} dimensions.`
        : `Raw dimensions ${state.projection.axes.join(' · ')} — 3 of ${state.dim}.`);
    } catch (err) {
      fail(err);
    }
  },

  setAxis(slot, dim) {
    const axes = [...state.projection.axes];
    axes[slot] = Math.max(0, Math.min(state.dim - 1, Math.round(dim)));
    return actions.setProjection({ method: 'raw', axes });
  },

  select(slot, index) {
    if (state.selection[slot] === index) return;
    state.selection = { ...state.selection, [slot]: index };
    emit('selection', { ...state.selection });
    refreshPair();
  },

  /**
   * Set both slots in one shot. A matrix cell names a *pair*, not two words, so
   * selecting it as two sequential actions is wrong twice over: it emits a
   * transient a === b state that reads as "no pair", and it fires two /api/pair
   * requests that can resolve out of order.
   */
  selectPair(i, j) {
    if (state.selection.a === i && state.selection.b === j) return;
    state.selection = { a: i, b: j };
    emit('selection', { ...state.selection });
    refreshPair();
  },

  /** Click behaviour: fill A, then B, then replace B. Re-clicking clears that slot. */
  pick(index) {
    const { a, b } = state.selection;
    let next;
    if (index === a) next = { a: b, b: null };
    else if (index === b) next = { a, b: null };
    else if (a === null) next = { a: index, b };
    else if (b === null) next = { a, b: index };
    else next = { a, b: index };
    state.selection = next;
    emit('selection', { ...next });
    refreshPair();
  },

  clearSelection() {
    state.selection = { a: null, b: null };
    emit('selection', { a: null, b: null });
    refreshPair();
  },

  setHover(index) {
    const next = index === undefined ? null : index;
    if (state.hover === next) return;
    state.hover = next;
    emit('hover', { index: next });
  },

  async query(text) {
    const q = String(text || '').trim();
    if (!q) return actions.clearProbe();
    if (!state.items.length) {
      setStatus('error', 'Embed some words first — a probe needs a lexicon to rank against.');
      return;
    }
    setStatus('loading', 'Embedding the probe…');
    try {
      const res = await api.embed([q]);
      const vector = res.items[0].vector;
      const nb = await api.neighbors(vector, vectorsOf(), 10);
      state.probe = {
        kind: 'query',
        label: q,
        vector,
        coords: null,
        neighbors: nb.ranked,
        norm: res.items[0].norm,
      };
      emit('probe', { probe: state.probe });
      await reproject();
      setStatus('ready', `Nearest to “${q}”: ${state.items[nb.ranked[0].index].text}.`);
    } catch (err) {
      fail(err);
    }
  },

  async arithmetic(expression) {
    const expr = String(expression || '').trim();
    if (!expr) return actions.clearProbe();
    if (!state.items.length) {
      setStatus('error', 'Embed some words first — the result is ranked against your lexicon.');
      return;
    }
    setStatus('loading', 'Computing…');
    try {
      const res = await api.arithmetic(expr, state.items.map((it) => it.text));
      state.probe = {
        kind: 'arithmetic',
        label: res.expression,
        vector: res.vector,
        coords: null,
        neighbors: res.neighbors,
        terms: res.terms,
        norm: res.norm,
      };
      emit('probe', { probe: state.probe });
      await reproject();
      const top = res.neighbors[0];
      setStatus('ready', top
        ? `${expr}  ≈  ${state.items[top.index].text}  (cos ${top.cosine.toFixed(3)})`
        : 'Computed.');
    } catch (err) {
      fail(err);
    }
  },

  clearProbe() {
    if (!state.probe) return;
    state.probe = null;
    emit('probe', { probe: null });
    reproject().catch(fail);
    setStatus('ready', '');
  },

  setMatrixScale(scale) {
    if (state.matrixScale === scale) return;
    state.matrixScale = scale;
    emit('view', {});
  },

  setColorBy(mode) {
    if (state.colorBy === mode) return;
    state.colorBy = mode;
    emit('view', {});
  },

  setTheme(theme) {
    if (state.theme === theme) return;
    state.theme = theme;
    document.documentElement.dataset.theme = theme;
    try { localStorage.setItem('cosine.theme', theme); } catch { /* private mode */ }
    emit('theme', { theme });
  },
};
