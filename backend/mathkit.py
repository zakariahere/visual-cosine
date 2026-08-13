"""All of the linear algebra, and none of the plumbing.

Pure numpy. No I/O, no HTTP, no globals, no state — the same arguments always
give the same answer. One function per endpoint payload in SPEC.md §3:
`project`, `similarity`, `pair`, `neighbors` (plus `parse_expression`, which is
just string handling for /api/arithmetic).

Two rules hold everywhere in this file:

* **Nothing numpy escapes.** `np.float32` is not JSON-serialisable and would
  500 the endpoint, so every value that leaves is a plain `float` / `int` /
  `list` via `float()` and `.tolist()`.
* **Every division by a norm is guarded.** A zero vector has no direction; it
  gets a cosine of 0, not a NaN.

Bad input raises `ValueError` with a message aimed at a human; the server turns
that into a 400.
"""

from __future__ import annotations

import math

import numpy as np

EPS = 1e-12

# Operators a human can paste but a naive parser will not recognise: the real
# minus sign, en/em dashes, and their fullwidth cousins.
_OPERATOR_ALIASES = str.maketrans({
    "−": "-",  # − minus sign
    "–": "-",  # – en dash
    "—": "-",  # — em dash
    "－": "-",  # － fullwidth hyphen-minus
    "＋": "+",  # ＋ fullwidth plus
})

#: Generous ceilings so a typo can't ask for a 4 GB matrix.
MAX_VECTORS = 2048
MAX_TERMS = 32


# ── input validation ──────────────────────────────────────────────────────


def _kind(value) -> str:
    return "null" if value is None else type(value).__name__


def as_matrix(value, name: str = "vectors", *, max_rows: int = MAX_VECTORS) -> np.ndarray:
    """Coerce a JSON array-of-arrays into a finite `(n, d)` float64 matrix."""
    if value is None:
        raise ValueError(f"`{name}` is required — send an array of vectors.")
    if not isinstance(value, (list, tuple, np.ndarray)):
        raise ValueError(f"`{name}` must be an array of vectors, got {_kind(value)}.")
    if len(value) == 0:
        raise ValueError(f"`{name}` is empty — send at least one vector.")
    if len(value) > max_rows:
        raise ValueError(f"`{name}` has {len(value)} vectors; the limit is {max_rows}.")
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError(
            f"`{name}` must be an array of numbers, every vector the same length."
        ) from None
    if arr.ndim == 1:
        raise ValueError(
            f"`{name}` must be an array of vectors (nested arrays), not a flat list of numbers."
        )
    if arr.ndim != 2:
        raise ValueError(f"`{name}` must be 2-dimensional, got {arr.ndim} dimensions.")
    if arr.shape[1] == 0:
        raise ValueError(f"`{name}` contains empty vectors.")
    if not np.isfinite(arr).all():
        raise ValueError(f"`{name}` contains NaN or infinity.")
    return arr


def as_vector(value, name: str = "vector") -> np.ndarray:
    """Coerce a JSON array into a finite `(d,)` float64 vector."""
    if value is None:
        raise ValueError(f"`{name}` is required — send an array of numbers.")
    if not isinstance(value, (list, tuple, np.ndarray)):
        raise ValueError(f"`{name}` must be an array of numbers, got {_kind(value)}.")
    if len(value) == 0:
        raise ValueError(f"`{name}` is empty — send the vector's numbers.")
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError(f"`{name}` must be a flat array of numbers.") from None
    if arr.ndim != 1:
        raise ValueError(f"`{name}` must be a flat array of numbers, got {arr.ndim} dimensions.")
    if not np.isfinite(arr).all():
        raise ValueError(f"`{name}` contains NaN or infinity.")
    return arr


def _as_index(value, name: str, limit: int) -> int:
    """A whole number in [0, limit)."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(
            f"{name} must be a whole number between 0 and {limit - 1}, got {_kind(value)}."
        )
    number = float(value)
    if not number.is_integer():
        raise ValueError(f"{name} must be a whole number, got {value}.")
    index = int(number)
    if not 0 <= index < limit:
        raise ValueError(
            f"{name} = {index} is out of range — these vectors have {limit} "
            f"dimensions, so pick 0…{limit - 1}."
        )
    return index


def _as_axes(axes, dim: int) -> list[int]:
    if axes is None:
        raise ValueError(
            "A `raw` projection needs `axes` — three dimension indices, e.g. [12, 57, 300]."
        )
    if not isinstance(axes, (list, tuple)):
        raise ValueError(f"`axes` must be an array of three dimension indices, got {_kind(axes)}.")
    if len(axes) != 3:
        raise ValueError(f"`axes` must hold exactly three indices, got {len(axes)}.")
    return [_as_index(a, f"axes[{i}]", dim) for i, a in enumerate(axes)]


def _scale(*blocks) -> float:
    """Max |coordinate| across everything that will be drawn. Never 0."""
    peak = 0.0
    for block in blocks:
        if block is None or block.size == 0:
            continue
        peak = max(peak, float(np.abs(block).max()))
    return peak if peak > EPS else 1.0


# ── /api/project ──────────────────────────────────────────────────────────


def project(vectors, method: str = "pca", axes=None, extra=None) -> dict:
    """Squash d dimensions down to the 3 you can actually look at.

    `pca`  — mean-centre, SVD, take the first three components.
    `raw`  — literally read three coordinates out of each vector.

    `extra` (the probe) rides through the *same* centre and components, so it
    lands in a frame comparable to the lexicon, and it never influences the fit.
    """
    X = as_matrix(vectors, "vectors")
    dim = X.shape[1]

    E = None
    if extra is not None:
        E = as_matrix(extra, "extra")
        if E.shape[1] != dim:
            raise ValueError(
                f"`extra` vectors have {E.shape[1]} dimensions but `vectors` have {dim} — "
                "they must match."
            )

    if method is None:
        method = "pca"
    if not isinstance(method, str):
        raise ValueError(f'`method` must be "pca" or "raw", got {_kind(method)}.')
    name = method.strip().lower()
    if name == "pca":
        return _project_pca(X, E)
    if name == "raw":
        return _project_raw(X, E, axes)
    raise ValueError(f'`method` must be "pca" or "raw", got "{method}".')


def _project_raw(X: np.ndarray, E, axes) -> dict:
    picked = _as_axes(axes, X.shape[1])
    coords = X[:, picked]
    extra_coords = E[:, picked] if E is not None else None
    return {
        "method": "raw",
        "coords": coords.tolist(),
        "extraCoords": extra_coords.tolist() if extra_coords is not None else None,
        "axisLabels": [f"dim {i}" for i in picked],
        "explained": None,
        "totalExplained": None,
        "loadings": None,
        "center": None,
        "scale": _scale(coords, extra_coords),
    }


def _project_pca(X: np.ndarray, E) -> dict:
    n, dim = X.shape
    center = X.mean(axis=0)
    centred = X - center

    U, S, Vt = np.linalg.svd(centred, full_matrices=False)

    # Rank comes from the singular values, never from the array length.
    # Mean-centring costs a degree of freedom, so rank(centred) <= n - 1 and S
    # carries trailing near-zero entries whose Vt rows are arbitrary null-space
    # directions chosen by LAPACK. `coords` survives that (U*S zeroes them out),
    # but `extra` is projected through the components directly — so keeping one
    # would give a probe point a real-looking coordinate on an axis that
    # explains 0% of the variance. Three words and a probe was enough to make
    # the probe jump sides when the input order changed.
    tol = max(n, dim) * float(S[0]) * np.finfo(S.dtype).eps if S.size else 0.0
    rank = int(np.count_nonzero(S > tol))

    # Sign convention: the largest-magnitude loading of each component is
    # positive. SVD is only defined up to a sign, and without this the whole
    # view mirrors itself between runs on the same data.
    for k in range(rank):
        row = Vt[k]
        peak = int(np.argmax(np.abs(row)))
        if row[peak] < 0.0:
            Vt[k] = -row
            U[:, k] = -U[:, k]

    keep = min(rank, 3)

    # Fewer than 4 vectors still gets 3 columns — the missing ones are zeros.
    components = np.zeros((3, dim), dtype=np.float64)
    components[:keep] = Vt[:keep]

    coords = np.zeros((n, 3), dtype=np.float64)
    coords[:, :keep] = U[:, :keep] * S[:keep]

    explained = np.zeros(3, dtype=np.float64)
    total_energy = float(np.sum(S**2))
    if total_energy > EPS:
        explained[:keep] = (S[:keep] ** 2) / total_energy

    extra_coords = (E - center) @ components.T if E is not None else None

    explained_list = [float(v) for v in explained]
    return {
        "method": "pca",
        "coords": coords.tolist(),
        "extraCoords": extra_coords.tolist() if extra_coords is not None else None,
        "axisLabels": ["PC1", "PC2", "PC3"],
        "explained": explained_list,
        "totalExplained": float(sum(explained_list)),
        "loadings": components.tolist(),
        "center": center.tolist(),
        "scale": _scale(coords, extra_coords),
    }


# ── /api/similarity ───────────────────────────────────────────────────────


def similarity(vectors) -> dict:
    """The full n×n cosine and dot matrices, plus the off-diagonal range."""
    X = as_matrix(vectors, "vectors")
    n = X.shape[0]

    norms = np.linalg.norm(X, axis=1)
    safe = np.where(norms > EPS, norms, 1.0)
    unit = X / safe[:, None]

    cosine = unit @ unit.T
    cosine = (cosine + cosine.T) / 2.0  # kill the 1e-17 asymmetry from FP order
    np.clip(cosine, -1.0, 1.0, out=cosine)
    # A word is exactly itself; a zero vector has no direction at all.
    np.fill_diagonal(cosine, np.where(norms > EPS, 1.0, 0.0))

    dot = X @ X.T
    dot = (dot + dot.T) / 2.0

    if n >= 2:
        off = ~np.eye(n, dtype=bool)
        lo = float(cosine[off].min())
        hi = float(cosine[off].max())
    else:
        lo, hi = 0.0, 1.0  # nothing to compare yet — keep the ramp sane

    return {
        "cosine": cosine.tolist(),
        "dot": dot.tolist(),
        "norms": [float(v) for v in norms],
        "min": lo,
        "max": hi,
    }


# ── /api/pair ─────────────────────────────────────────────────────────────


def pair(a, b, top_n: int = 8) -> dict:
    """The dot product, taken apart one dimension at a time."""
    va = as_vector(a, "a")
    vb = as_vector(b, "b")
    if va.shape[0] != vb.shape[0]:
        raise ValueError(
            f"`a` has {va.shape[0]} dimensions but `b` has {vb.shape[0]} — they must match."
        )

    products = va * vb
    cumsum = np.cumsum(products)
    # Taken from the cumsum so the ledger's promise is literally true:
    # cumsum[-1] === dot, to the last bit.
    dot = float(cumsum[-1])

    norm_a = float(np.linalg.norm(va))
    norm_b = float(np.linalg.norm(vb))
    if norm_a > EPS and norm_b > EPS:
        cosine = float(np.clip(dot / (norm_a * norm_b), -1.0, 1.0))
    else:
        cosine = 0.0
    angle_deg = float(math.degrees(math.acos(max(-1.0, min(1.0, cosine)))))

    order = np.argsort(products, kind="stable")
    count = max(0, int(top_n))

    def entry(i: int) -> dict:
        return {
            "i": int(i),
            "product": float(products[i]),
            "a": float(va[i]),
            "b": float(vb[i]),
        }

    top = [entry(i) for i in order[::-1][:count]]  # most positive first
    bottom = [entry(i) for i in order[:count]]  # most negative first

    positives = products[products > 0]
    negatives = products[products < 0]

    return {
        "dot": dot,
        "cosine": cosine,
        "angleDeg": angle_deg,
        "normA": norm_a,
        "normB": norm_b,
        "products": products.tolist(),
        "cumsum": cumsum.tolist(),
        "top": top,
        "bottom": bottom,
        "posSum": float(positives.sum()) if positives.size else 0.0,
        "negSum": float(negatives.sum()) if negatives.size else 0.0,
        "maxAbsProduct": float(np.abs(products).max()),
    }


# ── /api/neighbors ────────────────────────────────────────────────────────


def neighbors(query, vectors, k: int = 10) -> dict:
    """Rank `vectors` against `query`, descending cosine. Ties keep input order."""
    q = as_vector(query, "query")
    X = as_matrix(vectors, "vectors")
    if X.shape[1] != q.shape[0]:
        raise ValueError(
            f"`query` has {q.shape[0]} dimensions but `vectors` have {X.shape[1]} — "
            "they must match."
        )

    n = X.shape[0]
    if k is None:
        k = 10
    if isinstance(k, bool) or not isinstance(k, (int, float, np.integer, np.floating)):
        raise ValueError(f"`k` must be a whole number, got {_kind(k)}.")
    if not float(k).is_integer():
        raise ValueError(f"`k` must be a whole number, got {k}.")
    k = int(k)
    if k < 1:
        raise ValueError(f"`k` must be at least 1, got {k}.")
    k = min(k, n)

    dots = X @ q
    norms = np.linalg.norm(X, axis=1)
    norm_q = float(np.linalg.norm(q))
    if norm_q > EPS:
        denom = np.where(norms > EPS, norms, 1.0) * norm_q
        cosine = np.where(norms > EPS, dots / denom, 0.0)
    else:
        cosine = np.zeros(n, dtype=np.float64)
    np.clip(cosine, -1.0, 1.0, out=cosine)

    order = np.argsort(-cosine, kind="stable")[:k]
    ranked = [
        {"index": int(i), "cosine": float(cosine[i]), "dot": float(dots[i])} for i in order
    ]
    return {"ranked": ranked}


# ── /api/arithmetic (parsing only — the embedding happens in server.py) ────


def parse_expression(expression) -> list[dict]:
    """Split `king - man + woman` into signed terms.

    Splits on top-level `+` / `-`; a leading term with no sign is `+`. The term
    text is whatever sits between the operators, whitespace-trimmed — it is a
    phrase to embed, not an identifier, so anything non-empty goes.
    """
    if expression is None:
        raise ValueError("`expression` is required — try  king - man + woman .")
    if not isinstance(expression, str):
        raise ValueError(f"`expression` must be a string, got {_kind(expression)}.")

    # The app's own preset copy reads "king − man + woman" with a typographic
    # minus (U+2212). Copy that string into the field and an ASCII-only parser
    # takes the whole line as a single positive term, then answers 200 with a
    # confident, meaningless ranking. Normalise the operators people can
    # actually paste before we split on them.
    expr = expression.strip().translate(_OPERATOR_ALIASES)
    if not expr:
        raise ValueError("The expression is empty — try  king - man + woman .")
    if "(" in expr or ")" in expr:
        raise ValueError(
            "Parentheses aren't supported — write it as a flat sum, like  king - man + woman ."
        )

    terms: list[dict] = []
    sign = 1
    buffer: list[str] = []
    started = False  # have we consumed anything at all yet?

    for char in expr:
        if char in "+-":
            text = "".join(buffer).strip()
            if text:
                terms.append({"sign": sign, "text": text})
            elif started:
                raise ValueError(
                    f"Nothing to add or subtract before “{char}” in “{expr}” — "
                    "each + or − needs a word on both sides."
                )
            sign = 1 if char == "+" else -1
            buffer = []
            started = True
        else:
            buffer.append(char)
            if not char.isspace():
                started = True

    tail = "".join(buffer).strip()
    if not tail:
        raise ValueError(
            f"“{expr}” ends on an operator — add the last word, like  king - man + woman ."
        )
    terms.append({"sign": sign, "text": tail})

    if not terms:
        raise ValueError("The expression has no terms — try  king - man + woman .")
    if len(terms) > MAX_TERMS:
        raise ValueError(f"That's {len(terms)} terms; the limit is {MAX_TERMS}.")
    return terms


def combine(terms: list[dict], term_vectors) -> np.ndarray:
    """Signed sum of the term vectors — the arithmetic itself."""
    M = np.asarray(term_vectors, dtype=np.float64)
    if M.ndim != 2 or M.shape[0] != len(terms):
        raise ValueError("Each term needs exactly one vector.")
    signs = np.array([float(t["sign"]) for t in terms], dtype=np.float64)
    return signs @ M
