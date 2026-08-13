# Cosine

**384 dimensions, three at a time.**

A local instrument for watching words land in embedding space — and for watching a
dot product get *assembled*, one dimension at a time, into a single number.

![The projection: 12 words in 3 of 384 dimensions, with the dot product between cat and airplane broken down beside it](docs/projection.jpg)

Everything runs on your machine. The embeddings come from `BAAI/bge-small-en-v1.5`
through [fastembed](https://github.com/qdrant/fastembed) (ONNX, no PyTorch); the
linear algebra is NumPy; the frontend is plain ES modules and hand-rolled canvas
with **zero dependencies** — no npm, no bundler, no framework, no three.js, no CDN
scripts. The 3D scatter is rotation matrices and a perspective divide on a 2D canvas.

```powershell
.\run.ps1
```

Then open http://127.0.0.1:8777. First run loads the model in about a second.

---

## The rail

The signature element: all 384 dimensions on screen at once — vector **A**, vector
**B**, and their elementwise product, which sums to the cosine. The grey band on top
shows how much each dimension contributes to the PC1 axis you're currently looking
along. Click any cell to make that dimension an axis.

Below it, the same 66 pairs on the `range` scale — the structure that the honest
`signed` scale hides.

![The rail showing all 384 dimensions for two words, above the similarity matrix on the range scale](docs/rail-and-matrix.jpg)

---

## What you're looking at

| Panel | What it answers |
|---|---|
| **The projection** | Where do these words sit relative to each other? Orbit it. Click a point to select. |
| **The rail** | All 384 numbers of the selected vector, at once — and which 3 you're currently looking at. |
| **Pair analysis** | The dot product, built from 384 contributions, plus the true angle between the two words. |
| **Similarity matrix** | Every pair at once. |

The caption under the projection always tells you the truth about what you can see —
`PC1 · PC2 · PC3 — 58.4% of the variance in 384 dimensions`. You are never looking at
the space; you are looking at a shadow of it, and the app says so.

---

## Four things worth trying

**1. Watch the dot product assemble.** Pick two words. In the ledger, switch the sort
to *by contribution*. The cumulative line goes from a straight diagonal to a steep
curve that flattens — the same total, but now you can see that a few dozen dimensions
did most of the work and the remaining three hundred barely moved the needle.

**2. Find out that nothing is orthogonal.** Embed `cat`, `dog`, `helicopter`,
`the price of copper`. Every pair scores between roughly 0.40 and 0.88 — even the
unrelated ones. Sentence embeddings live in a narrow cone, not spread over a sphere.
On the matrix, the **signed** scale (honest, `−1 … 1`) looks almost flat; flip to
**range** to stretch `[min, max]` and see the structure that's actually there. Both
views are true; only one is useful, and knowing why is the point.

**3. Leave PCA.** Switch the projection to *raw dims* and click cells in the rail to
pick which three of the 384 axes you're looking at. Most triples show you nothing —
the cloud collapses into noise. That failure is informative: meaning in an embedding
isn't stored in individual dimensions, it's spread across all of them, which is why
you needed PCA in the first place.

**4. Watch the famous analogy not work.** Load the *Royalty & gender* preset and run
`king - man + woman` in the arithmetic field. The textbook answer is *queen*. What
you actually get is:

```
king    0.773
queen   0.713
woman   0.689
```

*king* wins. The analogy that made `word2vec` famous does not transfer cleanly to a
modern sentence-embedding model: subtracting `man` doesn't remove enough of `king`
for `queen` to overtake it, because these vectors encode whole-utterance meaning
rather than tidy, composable attribute directions. `queen` does jump from nowhere to
second place, so the direction is real — it just isn't the clean vector arithmetic
the diagrams promise. The tool shows you the ranking rather than the headline.

---

## How it fits together

```
run.ps1
└── backend/
    ├── embedder.py   lazy, thread-safe, cached fastembed loader
    ├── mathkit.py    pure NumPy — PCA/SVD, cosine, dot decomposition, neighbours
    └── server.py     stdlib ThreadingHTTPServer: static files + 7 JSON routes
└── web/
    ├── index.html    the DOM skeleton (mount points only)
    ├── css/tokens.css   design tokens; dark default, light under [data-theme]
    ├── css/base.css     shared primitives (.card .btn .seg .chip .field .num .word)
    ├── css/shell.css    page frame and grid
    └── js/
        ├── store.js  one state object, one event bus, one set of actions
        ├── kit.js    palette / canvas / tooltip / OKLab colour ramps / formatting
        ├── main.js   mounts each module independently
        ├── panel.js  everything you type
        ├── space.js  the 3D point cloud
        ├── rail.js   all 384 dimensions
        ├── dotlab.js the dot product, assembled
        └── matrix.js the similarity heatmap + the table view
```

The browser never does linear algebra. Every projection, similarity matrix and dot
decomposition is a round trip to NumPy — which is slightly wasteful over localhost
and entirely the point of the tool.

`SPEC.md` is the contract the whole thing was built against, if you want to extend it.

---

## Two design rules that shaped everything

**Words wear a serif, numbers wear a mono.** Anything you typed is set in Fraunces;
every coordinate, cosine, degree and dimension index is set in IBM Plex Mono. The
app is about text becoming number, so the typography says which is which, everywhere,
without exception.

**Colour means role, never identity.** There is no hue-per-word. Three validated
colours exist — A, B, and probe — and they pass colourblind separation gates in both
themes. Identity comes from labels; magnitude comes from a single-hue ramp; cosine,
which has a real zero, gets a diverging ramp with a neutral midpoint. A similarity
matrix in rainbow is a similarity matrix you can't read.

Every chart also has a table. It's the same numbers, keyboard-operable, with proper
`<th scope>` and a caption that states the scale — not a token gesture, but the view
a screen-reader or colourblind user actually reads.

![The table view: the full 12x12 cosine matrix as a real HTML table with tinted cells](docs/table-view.jpg)

---

## Requirements

Python 3.10+ with `fastembed` and `numpy` (`run.ps1` installs them if missing), and
a current browser. The model is ~130 MB and downloads once, on first use.
