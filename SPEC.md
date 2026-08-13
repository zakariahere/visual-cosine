# COSINE — build contract

> A local instrument for watching words land in 384-dimensional space.
> **This file is the contract.** Every module is written against it. If your
> module needs something not in here, it does not exist — do not invent an
> endpoint, an event, a CSS variable, or a global.

---

## 0. The one-paragraph pitch

You type words. A local ONNX model (`BAAI/bge-small-en-v1.5` via `fastembed`,
384 dims, no network) turns each into a vector. The app shows you where they
land — but you can only ever see **3 of 384 dimensions at a time**, and the whole
UI is built to make that limitation visible rather than hide it. Pick two words
and the app shows the dot product being *assembled*, one dimension at a time,
into a single cosine number.

---

## 1. Ground rules (non-negotiable)

1. **No dependencies.** No CDN scripts, no npm, no bundler, no framework. Plain
   ES modules, plain CSS, hand-rolled canvas. Fonts are the only network fetch
   and they degrade to system fallbacks.
2. **All numpy math lives in Python.** The browser renders; it does not compute
   PCA, similarity matrices, or dot decompositions. (Cheap local reads of
   already-fetched arrays are fine — recomputing linear algebra client-side is not.)
3. **Colour is roles, never identity-by-hue.** Three categorical slots exist
   (`--series-a`, `--series-b`, `--series-probe`) and they mean *A*, *B*, and
   *probe*. Never assign a hue per word. Never cycle hues.
4. **Every coloured mark carries a visible text label** (the relief rule — light-mode
   aqua sits at 2.74:1). Identity is never colour-alone.
5. **Both themes ship.** Read colours through CSS custom properties at draw time
   (`kit.palette()`), never hard-code a hex in JS.
6. **Canvas is DPR-aware.** Use `kit.fitCanvas()`. No blurry text.
7. **Hover layer by default.** Every plotted mark answers to the pointer with a
   tooltip via `kit.tooltip`.
8. **Accessibility floor.** Visible `:focus-visible`, keyboard reachable controls,
   `prefers-reduced-motion` respected, works down to 900px wide.
9. **Numbers wear mono, words wear the serif.** See §6.
10. **Never interpolate a user's word into HTML.** `tooltip.show()` takes an HTML
    string — pass every user-typed value through `escapeHtml()` from `kit.js`
    first. Everywhere else prefer `el(tag, { text })` over `{ html }`.

---

## 2. Files & ownership

Each implementer owns **exactly** the files listed on its row. Do not create,
edit, read-then-rewrite, or even format any file you do not own.

| Owner | Files |
|---|---|
| *(spine — already written, treat as read-only)* | `web/index.html`, `web/css/tokens.css`, `web/css/base.css`, `web/js/store.js`, `web/js/kit.js`, `web/js/main.js`, `run.ps1` |
| **backend** | `backend/__init__.py`, `backend/embedder.py`, `backend/mathkit.py`, `backend/server.py` |
| **space** | `web/js/space.js`, `web/css/space.css` |
| **rail** | `web/js/rail.js`, `web/css/rail.css` |
| **matrix** | `web/js/matrix.js`, `web/css/matrix.css` |
| **dotlab** | `web/js/dotlab.js`, `web/css/dotlab.css` |
| **panel** | `web/js/panel.js`, `web/css/panel.css` |
| **shell** | `web/css/shell.css` (masthead, page frame, panel chrome, empty states) |

All CSS files are already `<link>`ed from `index.html` — just create the file at
that path. All JS modules are already imported and mounted by `main.js`.

---

## 3. HTTP API

Server: Python stdlib `ThreadingHTTPServer`, `http://127.0.0.1:8777`.
Serves `web/` as static files at `/`, JSON API under `/api/`.
All POST bodies are JSON. All responses are JSON with `Content-Type:
application/json`. Errors return a non-2xx status and `{"error": "message"}`.

Vectors are plain `number[]` (JSON arrays of float). `dim` is 384.

### `GET /api/health`
```json
{ "ok": true, "model": "BAAI/bge-small-en-v1.5", "dim": 384, "warm": true }
```
`warm` is `false` until the model has embedded at least once.

### `POST /api/embed`
```json
// request
{ "texts": ["cat", "dog", "the sky at dusk"] }
// response
{ "model": "BAAI/bge-small-en-v1.5", "dim": 384, "took_ms": 41,
  "items": [ { "text": "cat", "vector": [0.01, ...384 floats], "norm": 1.0 } ] }
```
Order of `items` matches order of `texts`. Empty/whitespace texts are rejected
with 400. Max 200 texts.

### `POST /api/project`
```json
// request
{ "vectors": [[...],[...]], "method": "pca", "axes": null, "extra": null }
{ "vectors": [[...],[...]], "method": "raw", "axes": [12, 57, 300], "extra": [[...]] }
// response
{ "method": "pca",
  "coords": [[x,y,z], ...],            // one per input vector, mean-centred
  "extraCoords": [[x,y,z], ...] | null,// the `extra` vectors in the SAME basis
  "axisLabels": ["PC1", "PC2", "PC3"], // or ["dim 12","dim 57","dim 300"]
  "explained": [0.31, 0.18, 0.09],     // pca only; null for raw
  "totalExplained": 0.58,              // pca only; null for raw
  "loadings": [[384 floats],[...],[...]],  // pca only: SIGNED component vectors (Vt rows)
  "center": [384 floats],              // pca only: the mean that was subtracted
  "scale": 1.734 }                     // max abs coord over coords+extraCoords
```
PCA = mean-centre, then SVD (`numpy.linalg.svd`, `full_matrices=False`).
`coords[i][k] = U[i,k] * S[k]`, equivalently `(X - mean) @ Vt[k]`.
`explained[k] = S[k]**2 / sum(S**2)`.
With fewer than 4 vectors, PCA still returns 3 columns, zero-padding missing
components and reporting `explained` `0.0` for them.
`extra` vectors are projected through the **same** centre and components —
`extraCoords[j][k] = (extra[j] - center) @ Vt[k]` — so a probe point lands in a
frame comparable to the lexicon. They never influence the fit.
`raw` = literally `coords[i] = [v[axes[0]], v[axes[1]], v[axes[2]]]`; `loadings`
and `center` are `null`, and `extraCoords` follows the same index rule.
Out-of-range or non-integer `axes` → 400.

### `POST /api/similarity`
```json
// request  { "vectors": [[...], ...] }
{ "cosine": [[1.0, 0.72], [0.72, 1.0]],
  "dot":    [[1.0, 0.72], [0.72, 1.0]],
  "norms":  [1.0, 1.0],
  "min": 0.41, "max": 1.0 }   // min/max over off-diagonal cosine entries
```

### `POST /api/pair`  — the dot-product ledger
```json
// request  { "a": [...384], "b": [...384] }
{ "dot": 0.7213, "cosine": 0.7213, "angleDeg": 43.79,
  "normA": 1.0, "normB": 1.0,
  "products": [384 floats],        // a[i] * b[i], in dimension order
  "cumsum":   [384 floats],        // running sum; cumsum[383] === dot
  "top":    [ {"i":57,"product":0.0412,"a":0.21,"b":0.19}, ...8 ],  // most positive
  "bottom": [ {"i":12,"product":-0.0180,"a":0.30,"b":-0.06}, ...8 ], // most negative
  "posSum": 0.83, "negSum": -0.11,
  "maxAbsProduct": 0.0412 }
```

### `POST /api/neighbors`
```json
// request  { "query": [...384], "vectors": [[...], ...], "k": 10 }
{ "ranked": [ {"index": 3, "cosine": 0.81, "dot": 0.81}, ... ] }  // desc by cosine
```

### `POST /api/arithmetic`
```json
// request  { "expression": "king - man + woman", "texts": ["king","man",...] }
{ "expression": "king - man + woman",
  "terms": [ {"sign": 1, "text": "king"}, {"sign": -1, "text": "man"},
             {"sign": 1, "text": "woman"} ],
  "vector": [...384], "norm": 0.87,
  "neighbors": [ {"index": 0, "cosine": 0.78, "dot": 0.68}, ... ] }
```
Terms are split on top-level `+` / `-`; a leading term with no sign is `+`.
Term text is embedded fresh (it need not be in the lexicon). `neighbors` ranks
against the supplied `texts`' embeddings, descending cosine, capped at 10.
Malformed expression → 400 with a human-readable `error`.

---

## 4. Frontend spine (already written — import, don't modify)

### `js/store.js`

```js
import { state, on, emit, api, actions, SLOT } from './store.js';
```

**`state`** — a plain object. Read it freely; **never assign to it** from a
module. Shape:

```js
state = {
  status: 'boot'|'loading'|'ready'|'error',
  message: '',                 // human-readable status/error line
  model: '', dim: 384,
  items: [ { text, vector: number[], norm } ],   // [] before first embed
  coords: number[][],          // parallel to items; [] before projection
  axisLabels: ['PC1','PC2','PC3'],
  explained: number[]|null, totalExplained: number|null,
  loadings: number[][]|null,   // [3][dim] or null
  scale: 1,
  projection: { method: 'pca'|'raw', axes: [number,number,number] },
  similarity: { cosine: number[][], dot: number[][], norms: number[], min: 0, max: 1 } | null,
  selection: { a: number|null, b: number|null },  // indices into items
  hover: number|null,          // index into items, or null
  pair: PairResponse|null,     // §3 /api/pair payload, for (a,b)
  probe: { kind:'query'|'arithmetic', label, vector, coords:[x,y,z]|null,
           neighbors:[{index,cosine,dot}], terms?, norm } | null,
  matrixScale: 'signed'|'range',   // diverging over [-1,1] vs over [min,max]
  colorBy: 'role'|'similarity',    // point colouring in the space view
  theme: 'dark'|'light',
}
```

**Events** — `on(name, handler)` returns an unsubscribe function. Exact names:

| event | fires when | payload |
|---|---|---|
| `'status'` | status/message changed | `{status, message}` |
| `'lexicon'` | `items` replaced (new embeddings) | `{items}` |
| `'projection'` | `coords`/`axisLabels`/`loadings`/`scale` changed | `{}` |
| `'similarity'` | `similarity` loaded | `{}` |
| `'selection'` | `selection.a` or `.b` changed | `{a, b}` |
| `'hover'` | `hover` changed | `{index}` |
| `'pair'` | `pair` loaded or cleared | `{pair}` |
| `'probe'` | `probe` set or cleared | `{probe}` |
| `'view'` | `matrixScale`/`colorBy` changed | `{}` |
| `'theme'` | theme changed — **redraw every canvas** | `{theme}` |

**`actions`** — the only way to change state. All async ones set `status` and
emit as they go; none of them throw at the caller.

```js
actions.embed(texts: string[])         // replaces the lexicon, reprojects, re-similarities
actions.setProjection({ method, axes }) // axes optional; refetches /api/project
actions.setAxis(slot: 0|1|2, dim: number) // switches to 'raw' and sets one axis
actions.select(slot: 'a'|'b', index: number|null)
actions.selectPair(i: number, j: number)  // both slots, ONE emit, one /api/pair
actions.pick(index: number)            // smart: fills A, then B, then replaces B; re-click clears
actions.clearSelection()
actions.setHover(index: number|null)
actions.query(text: string)            // embeds text, sets probe(kind:'query')
actions.arithmetic(expression: string) // sets probe(kind:'arithmetic')
actions.clearProbe()
actions.setMatrixScale('signed'|'range')
actions.setColorBy('role'|'similarity')
actions.setTheme('dark'|'light')
```

**`SLOT`** — `{ A: 'a', B: 'b' }`. Use it instead of raw strings.

`api.*` mirrors §3 one-for-one (`api.embed`, `api.project`, …) and returns
parsed JSON or throws. You will rarely need it — go through `actions`.

### `js/kit.js` — shared helpers

```js
import { palette, fitCanvas, onResize, tooltip, fmt, lerp, clamp,
         seqBlue, diverging, prefersReducedMotion, el } from './kit.js';

palette()            // → { surface, surface2, ink, ink2, muted, grid, axis, border,
                     //     a, b, probe, posHi, negHi, midGray, seq: [..8 hex] }
                     //   reads live CSS vars; call it INSIDE draw(), not once at module load
fitCanvas(canvas)    // → { ctx, w, h, dpr }  sizes to clientRect × devicePixelRatio,
                     //   resets the transform, clears. Call at the top of every draw().
onResize(el, fn)     // ResizeObserver + rAF-debounced; returns unsubscribe
tooltip.show(x, y, html)   // fixed-position tooltip at viewport coords
tooltip.hide()
fmt.n(v, d = 3)      // 0.7213 → "0.721"
fmt.signed(v, d = 3) // → "+0.721" / "−0.180"  (U+2212 minus)
fmt.deg(v)           // → "43.8°"
fmt.pct(v, d = 1)    // 0.311 → "31.1%"
seqBlue(t)           // t∈[0,1] → hex from the sequential blue ramp
diverging(t)         // t∈[-1,1] → hex, blue at +1, gray at 0, red at −1
el(tag, props, ...children)  // tiny DOM builder
```

### Module shape

Every module file exports exactly one function:

```js
export function mount(root) { /* root is the HTMLElement from index.html */ }
```

`main.js` calls it once at boot. Inside, subscribe with `on(...)`, render, and
redraw on `'theme'`. No default exports. No globals. No top-level `await`.

---

## 5. DOM contract

`index.html` provides these mount points. Each is empty — its owner fills it.

| id | owner | role |
|---|---|---|
| `#panel` | panel | lexicon input, presets, projection controls, query, arithmetic |
| `#space` | space | the hero: 3D point cloud on canvas |
| `#pair` | dotlab | cosine readout, angle dial, dot-product ledger |
| `#rail` | rail | the 384-dimension rail |
| `#matrix` | matrix | similarity heatmap |

Shared classes available from `base.css` (use them, don't reinvent):
`.card` `.card__head` `.card__title` `.card__hint` `.card__body`
`.btn` `.btn--ghost` `.btn--sm` `.seg` `.seg__opt` (segmented control,
`aria-pressed`), `.chip` `.chip--a` `.chip--b` `.field` `.label` `.num`
`.word` `.empty` `.swatch` `.hairline` `.stack` `.row`

---

## 6. Design direction — "the instrument"

The subject is a space you can never actually see. The design's job is to make
the *shadow* honest: always show how much of the space you're looking at.

**Type carries the thesis: language vs. number.**
- **Words** (anything the user typed — chips, labels, point labels, neighbours)
  → `var(--font-word)` — Fraunces, a serif. Human.
- **Numbers** (every coordinate, cosine, degree, dimension index, axis tick)
  → `var(--font-num)` — IBM Plex Mono, `font-variant-numeric: tabular-nums`. Machine.
- **Chrome** (buttons, section titles, hints, legends)
  → `var(--font-ui)` — Hanken Grotesk.

This rule is absolute and it is the point. A cosine value never appears in the
sans. A user's word never appears in the mono.

**Signature element: the rail.** A full-width strip of 384 cells — the whole
vector, every dimension, at once. Three cells are lit because they are the three
you're currently looking at. It is the only place in the app where all 384
dimensions are on screen simultaneously, and it makes the other 381 feel present.

**Restraint.** The rail is the one bold move. Everything else is quiet: hairline
borders, muted grid, generous space, motion only on state change (≤240ms) and
never on hover.

**Copy voice.** Plain, active, specific. "Embed 12 words" not "Submit". Empty
states are invitations: "Nothing embedded yet. Add a few words that are obviously
related — and one that isn't." Errors say what happened and what to do.

### Token names (from `tokens.css` — these exist; use them)

```
--bg  --surface  --surface-2  --ink  --ink-2  --muted  --grid  --axis  --border
--series-a  --series-b  --series-probe
--div-pos  --div-mid  --div-neg
--seq-100 … --seq-700
--good --warn --crit
--font-word --font-num --font-ui
--sp-1 … --sp-8   (4 8 12 16 24 32 48 64 px)
--r-sm --r-md --r-lg   (radii: 4 8 14)
--t-fast --t-med   (120ms / 240ms, both wrapped by prefers-reduced-motion)
--shadow-1
```

Dark is the default theme; `:root[data-theme="light"]` carries the light values.
Both are already written. Do not add new tokens to `tokens.css` — if your module
needs a local value, define it in your own CSS file scoped to your component.

---

## 7. Module briefs

### space — `web/js/space.js` + `web/css/space.css`

The hero. A hand-rolled 3D scatter on `<canvas>` (no three.js, no WebGL — 2D
context, ~60 points max).

- Build a rotation from yaw/pitch, apply to `state.coords`, weak perspective
  divide, then screen transform. Frame the cloud using `state.scale`.
- Draw: a subtle ground grid on the XZ plane, the three axis lines out of the
  origin labelled with `state.axisLabels` (mono), then points back-to-front.
- Points: 8px radius minimum. Unselected = `--ink-2` at low alpha with a
  `--surface` 2px ring. A = `--series-a`, B = `--series-b`, probe = `--series-probe`,
  each drawn larger with a visible text label in `--font-word`.
- When `state.colorBy === 'similarity'` and A is set, unselected points take
  `seqBlue()` of their cosine-to-A read from `state.similarity.cosine[a][i]`,
  and a small legend appears with the ramp and its end values.
- Labels: always label A, B, probe, and the hovered point. Label the rest only
  when they don't collide (simple greedy rect test) — never a label on every point.
- Interaction: drag to orbit, wheel to zoom, click a point → `actions.pick(i)`,
  pointermove → `actions.setHover(i)` + `tooltip` showing the word and its three
  displayed coordinates. Double-click empty space → `actions.clearSelection()`.
  Keyboard: canvas is `tabindex="0"`; arrows orbit, `+`/`−` zoom, `r` resets.
- A caption under the canvas, in mono, always states the honest headline:
  `"PC1·PC2·PC3 — 58.4% of the variance in 384 dimensions"` for PCA, or
  `"dim 12 · dim 57 · dim 300 — 3 of 384 dimensions"` for raw.
- Redraw on `'projection'`, `'lexicon'`, `'selection'`, `'hover'`, `'probe'`,
  `'view'`, `'theme'`, and resize. Animate coordinate changes over `--t-med`
  (skip if `prefersReducedMotion()`).
- Empty state when `state.items.length === 0`.

### rail — `web/js/rail.js` + `web/css/rail.css`

The signature. One canvas strip, 384 cells wide, full container width.

- Row 1 is the **A** vector; if B is set, a second row appears beneath it, and a
  third row shows the elementwise product `a[i]*b[i]` (pull from
  `state.pair.products` when present).
- Cell fill = `diverging(v / maxAbs)` for that row. A hairline baseline marks 0.
- The three dimensions currently used as axes are **lit**: a bright
  `--ink` vertical marker above the cell plus its index in mono. In `pca` mode
  there are no single lit dims — instead shade the strip by `state.loadings`
  (take `Math.abs` of the PC1 row and normalise) as a faint overlay band above
  the cells, so you can see which dimensions the current view actually leans on.
- Hover a cell → tooltip with the dimension index and each row's value.
  Click a cell → `actions.setAxis(nextSlot, i)` cycling slots X→Y→Z, which
  switches the projection to `raw`. Show the next slot in the header so the
  click is predictable ("next click sets **Y**").
- Header line, mono: `"384 dimensions · showing 3"`. If nothing is selected,
  render the empty state: "Select a word to see its 384 numbers."
- Must stay legible at any width: cells are `floor(w/384)` px wide with the
  remainder distributed; if that's under 1px, fall back to 1px and let the strip
  scroll horizontally.

### matrix — `web/js/matrix.js` + `web/css/matrix.css`

The similarity heatmap, on canvas.

- n×n cells from `state.similarity.cosine`, `diverging()` fill, 2px `--surface`
  gap between cells, word labels along the top (rotated −45°) and left, both in
  `--font-word`, truncated with an ellipsis past 14 chars.
- Diagonal is drawn but visually inert (muted, no fill) — it's always 1.0 and
  carries no information.
- A segmented control switches `state.matrixScale`: **signed** maps the
  diverging ramp over [−1, 1] (orthogonal = gray, the honest default) and
  **range** maps it over `[min, max]` to pull apart a tight cluster. A one-line
  hint in mono states the active domain, e.g. `"domain −1.000 … 1.000"`.
- A colour legend with tick labels sits beside the control.
- Hover a cell → tooltip: both words, cosine, dot, angle in degrees. Highlight
  that row and column. Click a cell → `actions.select('a', i)` then
  `actions.select('b', j)`.
- Cells for the current A/B pair get a 2px `--ink` ring.
- The **table view** (the accessibility relief for the whole app) lives here: a
  `.btn--ghost` toggles a real `<table>` of the same numbers, `tabular-nums`,
  scrollable, with `<caption>` and proper `<th scope>`.
- Empty state under 2 words: "Embed at least two words to compare them."

### dotlab — `web/js/dotlab.js` + `web/css/dotlab.css`

Where the dot product gets assembled. Reads `state.pair`.

Three stacked blocks:
1. **Readout.** The cosine as a hero number (mono, ~48px), with `a·b`, `‖a‖`,
   `‖b‖`, and θ beneath it as a small definition row. Above it, the two words
   as `.chip--a` / `.chip--b`. One line of plain-language interpretation keyed
   to θ: `< 25°` "nearly the same direction", `25–60°` "clearly related",
   `60–85°` "loosely related", `85–95°` "essentially unrelated — orthogonal",
   `> 95°` "pointing apart".
2. **Angle dial.** A canvas arc: two rays from a shared origin at the true
   angle θ, A in `--series-a`, B in `--series-b`, the swept arc filled faintly,
   θ labelled in mono. Include the 90° reference tick, labelled "orthogonal".
   This is the geometric truth of the number above it — same data, second encoding.
3. **The ledger.** 384 thin bars, `state.pair.products[i]`, positive up /
   negative down from a centre baseline, `--div-pos` / `--div-neg`, scaled by
   `maxAbsProduct`. Over them, the cumulative sum as a 2px `--ink` line rising
   left→right, ending exactly at the dot product — annotated at the right edge
   with a direct label. A sort toggle (`by dimension` / `by contribution`)
   reorders both bars and cumsum. Beneath, the eight biggest positive and eight
   biggest negative contributors as a compact two-column list: dimension index
   (mono), the product, and a mini bar.
- Hover a bar → tooltip with dimension index, `a[i]`, `b[i]`, product, and the
  running total at that point.
- Empty state: "Pick two words — click them in the space, or in the matrix."

### panel — `web/js/panel.js` + `web/css/panel.css`

The control column. Everything the user types.

- **Lexicon.** A `<textarea>` (one word or phrase per line) plus an "Embed"
  button showing the live count: `Embed 12 words`. Ctrl/Cmd+Enter submits.
  Below it, the embedded words as `.chip`s — click to select, ✕ to remove
  (removing re-embeds). Show `model · 384 dims · 41 ms` in mono after a run.
- **Presets.** Three or four one-click word sets that *teach something*, each
  with a one-line reason. Suggested: `Animals & vehicles` (two obvious clusters),
  `Royalty & gender` (sets up the arithmetic), `Polysemy` (bank / river bank /
  investment bank — the same string in different company),
  `Near-synonyms` (a tight cluster where the diverging scale looks flat and the
  range scale earns its keep).
- **Projection.** Segmented control `PCA` / `raw dims`. In PCA mode show the
  three explained-variance figures as small labelled bars in mono. In raw mode
  show three number inputs (0–383) plus the hint "or click a cell in the rail".
- **Colour by.** Segmented `role` / `similarity to A` → `actions.setColorBy`.
- **Probe.** A text field + "Find nearest" → `actions.query(text)`. Results as a
  ranked list: rank (mono), word (serif), cosine (mono), and a mini sequential
  bar. Clicking a result selects it as B.
- **Arithmetic.** A text field, placeholder `king - man + woman`, → 
  `actions.arithmetic(expr)`. On success render the parsed terms as signed chips
  (`+ king` `− man` `+ woman`), then the ranked neighbours the same way as the
  probe. On a 400, show the server's `error` inline under the field, in the
  interface's voice.
- The probe/arithmetic result also shows a "clear" affordance →
  `actions.clearProbe()`.
- Theme toggle lives in the masthead (already wired in `main.js`) — not here.

### shell — `web/css/shell.css`

No JS. The page frame and every piece of chrome the modules sit inside:
masthead, the CSS grid that places `#panel` / `#space` / `#pair` / `#rail` /
`#matrix`, `.card` chrome, the status line, scrollbars, focus rings, selection
colour, print/`forced-colors` fallbacks, and the responsive collapse to a single
column under 1100px. Own the *frame*; never style a module's internals.

---

## 8. Backend brief

`backend/embedder.py`
- Lazy-loads `fastembed.TextEmbedding()` (default model = `BAAI/bge-small-en-v1.5`,
  384 dims) on first use, behind a `threading.Lock`, and caches it.
- `embed(texts: list[str]) -> np.ndarray` shape `(n, 384)`, `float32`.
- An LRU cache keyed by exact text string so repeat embeds are instant.
- Exposes `MODEL_NAME`, `DIM`, `is_warm()`.
- **Fail loudly and usefully**: if the model can't load, raise with a message
  naming the fix (`pip install fastembed`).

`backend/mathkit.py` — pure numpy, no I/O, no Flask-isms. One function per
endpoint payload: `project`, `similarity`, `pair`, `neighbors`. Deterministic.
Guard every division by a norm against zero. Return plain Python floats/lists
(JSON-serialisable — no `np.float32` leaking into `json.dumps`).
PCA sign convention: fix the sign of each component so its largest-magnitude
loading is positive, so the view doesn't flip between runs.

`backend/server.py`
- `ThreadingHTTPServer` on `127.0.0.1:8777` (`--port` to override).
- Static: `/` → `web/index.html`; any other path → that file under `web/`, with
  correct MIME types (`.js` → `text/javascript`, `.css`, `.html`, `.svg`, `.woff2`).
  **Reject path traversal.** `Cache-Control: no-store` so edits show on reload.
- API: the seven routes in §3. Validate input; return 400 with a helpful `error`
  string on bad input, 500 with the exception message on a crash (this is a
  localhost dev tool — a real traceback in the log is a feature).
- Log one line per request: method, path, status, ms.
- On start, print the URL and whether the model is cached.

---

## 9. Definition of done for a module

- The file runs with **zero console errors** on load with an empty lexicon, and
  again after embedding a preset.
- Empty state renders before any data arrives.
- Redraws correctly after a theme flip (no stale hexes).
- No horizontal overflow at 1100px or 1440px.
- Every number on screen is in the mono; every user word is in the serif.
- No `console.log` left behind.
