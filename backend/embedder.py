"""The one place that talks to the model.

`BAAI/bge-small-en-v1.5` via fastembed — 384 dimensions, ONNX on the CPU, no
network once the weights are cached. Loading costs a second or two, so it is
lazy and guarded by a lock: `/api/health` must answer instantly at boot and
report `warm: false` until something has actually been embedded.

Every vector is cached by its *exact* text string, so repeating a word across
requests is free.
"""

from __future__ import annotations

import os
import tempfile
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np

MODEL_NAME = "BAAI/bge-small-en-v1.5"
DIM = 384

#: How many distinct strings to remember before evicting the least recently used.
CACHE_LIMIT = 4096

_model = None
_model_lock = threading.Lock()  # guards the (slow) one-time construction
_infer_lock = threading.Lock()  # one inference at a time — cheap, and no surprises
_warm = False

_cache: "OrderedDict[str, np.ndarray]" = OrderedDict()
_cache_lock = threading.Lock()


class EmbedderError(RuntimeError):
    """The model could not be loaded, or returned something unexpected.

    The message always names the fix — this is a local dev tool, not a service.
    """


# ── the model ─────────────────────────────────────────────────────────────


def _get_model():
    """Return the loaded TextEmbedding, constructing it exactly once."""
    global _model
    if _model is not None:
        return _model
    with _model_lock:
        if _model is not None:  # somebody else won the race while we waited
            return _model
        try:
            from fastembed import TextEmbedding
        except Exception as exc:  # pragma: no cover - depends on the machine
            raise EmbedderError(
                "fastembed is not installed. Fix it with:  pip install fastembed numpy"
                f"  (import failed: {exc.__class__.__name__}: {exc})"
            ) from exc
        try:
            _model = TextEmbedding(model_name=MODEL_NAME)
        except Exception as exc:  # pragma: no cover - depends on the machine
            raise EmbedderError(
                f"Could not load {MODEL_NAME} "
                f"({exc.__class__.__name__}: {exc}). "
                f"The weights live in {cache_dir()} — on a first run they download "
                "once (~130 MB), so check the network, or point FASTEMBED_CACHE_PATH "
                "at a writable folder that already has them."
            ) from exc
    return _model


def load() -> None:
    """Force the model in now instead of on the first embed. Blocking."""
    _get_model()


def is_loaded() -> bool:
    """True once the ONNX session exists in memory."""
    return _model is not None


def is_warm() -> bool:
    """True once at least one text has been embedded (SPEC §3 `warm`)."""
    return _warm


# ── the cache ─────────────────────────────────────────────────────────────


def _cache_get(text: str):
    with _cache_lock:
        vec = _cache.get(text)
        if vec is not None:
            _cache.move_to_end(text)
        return vec


def _cache_put(text: str, vec: np.ndarray) -> None:
    with _cache_lock:
        _cache[text] = vec
        _cache.move_to_end(text)
        while len(_cache) > CACHE_LIMIT:
            _cache.popitem(last=False)


def cache_size() -> int:
    """How many distinct strings we are holding vectors for."""
    with _cache_lock:
        return len(_cache)


def clear_cache() -> None:
    with _cache_lock:
        _cache.clear()


# ── embedding ─────────────────────────────────────────────────────────────


def embed(texts: list[str]) -> np.ndarray:
    """Embed `texts` in order.

    Returns a fresh `(len(texts), 384)` float32 array — one row per input, in
    input order, duplicates resolved from the cache. The caller owns the array
    and may scribble on it.
    """
    global _warm

    if texts is None:
        raise ValueError("`texts` is required.")
    items = list(texts)
    if not items:
        return np.empty((0, DIM), dtype=np.float32)
    for i, text in enumerate(items):
        if not isinstance(text, str):
            raise ValueError(f"texts[{i}] must be a string, got {type(text).__name__}.")

    resolved: dict[str, np.ndarray] = {}
    pending: list[str] = []
    for text in items:
        if text in resolved:
            continue
        hit = _cache_get(text)
        if hit is not None:
            resolved[text] = hit
        elif text not in pending:
            pending.append(text)

    if pending:
        model = _get_model()
        try:
            with _infer_lock:
                produced = list(model.embed(pending))
        except Exception as exc:  # pragma: no cover - runtime/ONNX failures
            raise EmbedderError(
                f"{MODEL_NAME} failed while embedding "
                f"{len(pending)} text(s): {exc.__class__.__name__}: {exc}"
            ) from exc
        if len(produced) != len(pending):
            raise EmbedderError(
                f"{MODEL_NAME} returned {len(produced)} vectors for "
                f"{len(pending)} texts — refusing to guess which is which."
            )
        for text, raw in zip(pending, produced):
            vec = np.array(raw, dtype=np.float32).ravel()
            if vec.shape[0] != DIM:
                raise EmbedderError(
                    f"{MODEL_NAME} returned {vec.shape[0]} dimensions, expected {DIM}. "
                    "A different model is cached under this name — clear "
                    f"{cache_dir()} and let it download again."
                )
            vec.flags.writeable = False  # the cache hands out shared references
            _cache_put(text, vec)
            resolved[text] = vec
        _warm = True

    out = np.empty((len(items), DIM), dtype=np.float32)
    for i, text in enumerate(items):
        out[i] = resolved[text]
    return out


def embed_one(text: str) -> np.ndarray:
    """One string in, one `(384,)` float32 vector out."""
    return embed([text])[0]


# ── where the weights live ────────────────────────────────────────────────


def cache_dir() -> Path:
    """fastembed's model directory (honours FASTEMBED_CACHE_PATH)."""
    default = os.path.join(tempfile.gettempdir(), "fastembed_cache")
    return Path(os.getenv("FASTEMBED_CACHE_PATH", default))


def is_model_cached() -> bool:
    """Best-effort: are the weights already on disk? Never raises.

    Used only for the line printed at startup, so a false negative costs
    nothing but a slightly pessimistic banner.
    """
    needle = "bge-small-en-v1.5"
    roots = [cache_dir()]
    hf_home = os.getenv("HF_HOME")
    if hf_home:
        roots.append(Path(hf_home) / "hub")
    hub = os.getenv("HUGGINGFACE_HUB_CACHE")
    if hub:
        roots.append(Path(hub))
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")

    for root in roots:
        try:
            if not root.is_dir():
                continue
            for child in root.iterdir():
                if needle not in child.name.lower() or not child.is_dir():
                    continue
                try:
                    if next(child.rglob("*.onnx"), None) is not None:
                        return True
                except OSError:
                    return True  # the directory is there; trust it
        except OSError:
            continue
    return False
