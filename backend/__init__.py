"""COSINE — the local backend.

Three modules, one job each:

    embedder  loads BAAI/bge-small-en-v1.5 through fastembed, lazily, once,
              and caches every vector it has ever produced.
    mathkit   pure numpy: projection, similarity, the pair ledger, neighbours.
              No I/O, no HTTP, no globals — just arrays in, plain floats out.
    server    a stdlib ThreadingHTTPServer that serves ../web and the seven
              JSON routes in SPEC.md §3.

Run it with:  py backend/server.py --port 8777
"""

from __future__ import annotations

__all__ = ["embedder", "mathkit", "server"]
__version__ = "1.0.0"


def __getattr__(name: str):
    """Import submodules on first touch — `import backend` stays cheap.

    fastembed costs ~600 ms to import; nothing should pay that just for
    `backend.__version__`.
    """
    if name in __all__:
        import importlib

        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
