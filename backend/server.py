"""COSINE — the local server.

Python stdlib only (plus numpy + fastembed behind `embedder`). Serves the
static app out of ../web and the seven JSON routes from SPEC.md §3 on
http://127.0.0.1:8777.

    py backend/server.py                 # from the project root
    py backend/server.py --port 9000
    py C:/path/to/visual-cosin/backend/server.py    # from anywhere

`web/` is resolved relative to this file, so the working directory never
matters. The model is loaded lazily on the first embed — /api/health answers
instantly at boot with `warm: false`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np

try:  # imported as a package: `python -m backend.server`
    from . import embedder, mathkit
except ImportError:  # run as a script: `py backend/server.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import embedder  # type: ignore[no-redef]
    import mathkit  # type: ignore[no-redef]

HERE = Path(__file__).resolve().parent
WEB_DIR = (HERE.parent / "web").resolve()

MAX_TEXTS = 200
MAX_BODY = 64 * 1024 * 1024  # a 200×384 float payload is ~1.5 MB; this is slack

MIME = {
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".map": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".woff2": "font/woff2",
    ".woff": "font/woff",
    ".ttf": "font/ttf",
    ".otf": "font/otf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
    ".txt": "text/plain; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
}


class BadRequest(ValueError):
    """Input the caller can fix. Becomes a 400 with the message attached."""


# ── payload validation ────────────────────────────────────────────────────


def _obj(payload) -> dict:
    if not isinstance(payload, dict):
        raise BadRequest("The request body must be a JSON object.")
    return payload


def _texts(payload: dict, key: str = "texts", *, allow_empty: bool = False) -> list[str]:
    value = payload.get(key)
    if value is None:
        raise BadRequest(f"`{key}` is required — send an array of strings.")
    if not isinstance(value, list):
        raise BadRequest(f"`{key}` must be an array of strings, got {type(value).__name__}.")
    if not value and not allow_empty:
        raise BadRequest(f"`{key}` is empty — send at least one word.")
    if len(value) > MAX_TEXTS:
        raise BadRequest(f"`{key}` has {len(value)} entries; the limit is {MAX_TEXTS}.")
    for i, text in enumerate(value):
        if not isinstance(text, str):
            raise BadRequest(f"{key}[{i}] must be a string, got {type(text).__name__}.")
        if not text.strip():
            raise BadRequest(f"{key}[{i}] is blank — every entry needs some text.")
    return value


# ── the routes ────────────────────────────────────────────────────────────


def route_health() -> dict:
    # Touches nothing slow on purpose: this answers while the model is cold.
    return {
        "ok": True,
        "model": embedder.MODEL_NAME,
        "dim": embedder.DIM,
        "warm": embedder.is_warm(),
    }


def route_embed(payload: dict) -> dict:
    texts = _texts(_obj(payload))
    started = time.perf_counter()
    matrix = embedder.embed(texts)
    took_ms = int(round((time.perf_counter() - started) * 1000))
    norms = np.linalg.norm(matrix.astype(np.float64), axis=1)
    items = [
        {"text": text, "vector": row.tolist(), "norm": float(norm)}
        for text, row, norm in zip(texts, matrix, norms)
    ]
    return {
        "model": embedder.MODEL_NAME,
        "dim": embedder.DIM,
        "took_ms": took_ms,
        "items": items,
    }


def route_project(payload: dict) -> dict:
    body = _obj(payload)
    return mathkit.project(
        body.get("vectors"),
        method=body.get("method") or "pca",
        axes=body.get("axes"),
        extra=body.get("extra"),
    )


def route_similarity(payload: dict) -> dict:
    body = _obj(payload)
    return mathkit.similarity(body.get("vectors"))


def route_pair(payload: dict) -> dict:
    body = _obj(payload)
    return mathkit.pair(body.get("a"), body.get("b"))


def route_neighbors(payload: dict) -> dict:
    body = _obj(payload)
    k = body.get("k", 10)
    return mathkit.neighbors(body.get("query"), body.get("vectors"), 10 if k is None else k)


def route_arithmetic(payload: dict) -> dict:
    body = _obj(payload)
    expression = body.get("expression")
    if expression is not None and not isinstance(expression, str):
        raise BadRequest(f"`expression` must be a string, got {type(expression).__name__}.")
    terms = mathkit.parse_expression(expression)

    # Terms are embedded fresh — they need not appear in the lexicon.
    term_vectors = embedder.embed([t["text"] for t in terms])
    vector = mathkit.combine(terms, term_vectors)

    ranked: list[dict] = []
    if body.get("texts") is not None:
        texts = _texts(body, "texts", allow_empty=True)
        if texts:
            lexicon = embedder.embed(texts)
            ranked = mathkit.neighbors(vector, lexicon, 10)["ranked"]

    norm = float(np.linalg.norm(vector))
    return {
        "expression": expression.strip(),
        "terms": terms,
        "vector": vector.tolist(),
        "norm": norm,
        "neighbors": ranked,
    }


POST_ROUTES = {
    "/api/embed": route_embed,
    "/api/project": route_project,
    "/api/similarity": route_similarity,
    "/api/pair": route_pair,
    "/api/neighbors": route_neighbors,
    "/api/arithmetic": route_arithmetic,
}


# ── static files ──────────────────────────────────────────────────────────


def resolve_static(url_path: str) -> Path | None:
    """Map a URL path to a file under web/, or None if it tries to escape."""
    raw = unquote(urlsplit(url_path).path)
    if "\x00" in raw:
        return None

    parts: list[str] = []
    for part in raw.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            return None  # no climbing out, ever
        if "\\" in part or ":" in part:
            return None  # no drive letters, no UNC, no Windows separators
        parts.append(part)
    if not parts:
        parts = ["index.html"]

    target = WEB_DIR.joinpath(*parts)
    try:
        resolved = target.resolve()
    except OSError:
        return None
    # Belt and braces: symlinks are resolved above, so this catches them too.
    if resolved != WEB_DIR and WEB_DIR not in resolved.parents:
        return None
    if resolved.is_dir():
        resolved = resolved / "index.html"
    return resolved


def content_type_for(path: Path) -> str:
    return MIME.get(path.suffix.lower(), "application/octet-stream")


# ── the handler ───────────────────────────────────────────────────────────


class CosineHandler(BaseHTTPRequestHandler):
    server_version = "cosine/1.0"
    sys_version = ""
    protocol_version = "HTTP/1.1"

    _body: bytes | None = None
    _body_error: str | None = None

    # ── responses ────────────────────────────────────────────────────────

    def _send(self, status: int, body: bytes, content_type: str) -> int:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if body and self.command != "HEAD":
            self.wfile.write(body)
        return status

    def _json(self, status: int, payload: dict) -> int:
        try:
            body = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8")
        except ValueError as exc:  # NaN/Infinity escaped a guard somewhere
            traceback.print_exc()
            body = json.dumps(
                {"error": f"The result was not JSON-serialisable: {exc}"},
                separators=(",", ":"),
            ).encode("utf-8")
            status = 500
        return self._send(status, body, "application/json; charset=utf-8")

    def _error(self, status: int, message: str) -> int:
        return self._json(status, {"error": message})

    # ── request body ─────────────────────────────────────────────────────

    def _consume_body(self) -> None:
        """Read the whole request body up front, whatever happens next.

        Keep-alive is unforgiving: if a 404 or a 405 answers a POST without
        draining its body, those leftover bytes become the next request line on
        this connection and every following request on it fails. So the body is
        always consumed here, before routing, and problems are recorded rather
        than raised.
        """
        self._body = None
        self._body_error = None

        if self.headers.get("Transfer-Encoding"):
            self.close_connection = True  # we cannot frame what we cannot parse
            self._body_error = "Chunked request bodies aren't supported — send Content-Length."
            return

        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            return
        try:
            length = int(raw_length)
            if length < 0:
                raise ValueError
        except ValueError:
            self.close_connection = True
            self._body_error = f"Content-Length is not a byte count: {raw_length!r}."
            return
        if length > MAX_BODY:
            self.close_connection = True
            self._body_error = f"The body is {length} bytes; the limit is {MAX_BODY}."
            return

        data = self.rfile.read(length) if length else b""
        if len(data) != length:
            self.close_connection = True
            self._body_error = "The request body ended early."
            return
        self._body = data

    def _read_json(self):
        if self._body_error:
            raise BadRequest(self._body_error)
        if self._body is None:
            raise BadRequest("This route needs a JSON body with a Content-Length header.")
        if not self._body:
            raise BadRequest("The request body is empty — send JSON.")
        try:
            return json.loads(self._body.decode("utf-8"))
        except UnicodeDecodeError:
            raise BadRequest("The request body must be UTF-8.") from None
        except json.JSONDecodeError as exc:
            raise BadRequest(
                f"The request body is not valid JSON: {exc.msg} (at character {exc.pos})."
            ) from None

    # ── dispatch ─────────────────────────────────────────────────────────

    def do_GET(self) -> None:
        self._dispatch()

    def do_HEAD(self) -> None:
        self._dispatch()

    def do_POST(self) -> None:
        self._dispatch()

    def _dispatch(self) -> None:
        started = time.perf_counter()
        path = urlsplit(self.path).path
        status = 500
        try:
            self._consume_body()
            if path.startswith("/api/"):
                status = self._api(path)
            elif self.command in ("GET", "HEAD"):
                status = self._static(path)
            else:
                status = self._error(405, f"{self.command} is not allowed on {path}.")
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True
            status = 499  # the browser walked away mid-response
        except Exception as exc:  # noqa: BLE001 - localhost dev tool: report everything
            traceback.print_exc()
            try:
                status = self._error(500, f"{exc.__class__.__name__}: {exc}")
            except Exception:  # pragma: no cover - the socket is gone
                self.close_connection = True
        finally:
            elapsed = (time.perf_counter() - started) * 1000.0
            self._log_line(self.command or "?", self.path, status, elapsed)

    def _api(self, path: str) -> int:
        if path == "/api/health":
            if self.command not in ("GET", "HEAD"):
                return self._error(405, "/api/health is a GET.")
            return self._json(200, route_health())

        handler = POST_ROUTES.get(path)
        if handler is None:
            known = ", ".join(["/api/health", *sorted(POST_ROUTES)])
            return self._error(404, f"No route {path}. Try one of: {known}.")
        if self.command != "POST":
            return self._error(405, f"{path} is a POST.")

        try:
            payload = self._read_json()
            result = handler(payload)
        except ValueError as exc:  # BadRequest + every mathkit validation error
            return self._error(400, str(exc))
        return self._json(200, result)

    def _static(self, path: str) -> int:
        target = resolve_static(path)
        if target is None:
            return self._send(403, b"403 forbidden\n", "text/plain; charset=utf-8")
        if not target.is_file():
            return self._send(
                404,
                f"404 not found: {path}\n".encode("utf-8"),
                "text/plain; charset=utf-8",
            )
        try:
            body = target.read_bytes()
        except OSError as exc:
            return self._send(
                500, f"500 {exc}\n".encode("utf-8"), "text/plain; charset=utf-8"
            )
        return self._send(200, body, content_type_for(target))

    # ── logging ──────────────────────────────────────────────────────────

    def _log_line(self, method: str, path: str, status: int, ms: float) -> None:
        stamp = time.strftime("%H:%M:%S")
        if len(path) > 44:
            path = path[:43] + "…"
        sys.stdout.write(f"{stamp}  {method:<4} {path:<44} {status:>3}  {ms:7.1f} ms\n")
        sys.stdout.flush()

    def log_request(self, code="-", size="-"):  # noqa: D102 - we log in _dispatch
        pass

    def log_message(self, fmt, *args):  # noqa: D102 - keep stderr for real errors
        sys.stderr.write(f"{time.strftime('%H:%M:%S')}  {self.address_string()}  {fmt % args}\n")


# ── entrypoint ────────────────────────────────────────────────────────────


def configure_console() -> None:
    """Console output is UTF-8 and never fatal.

    Windows still hands Python a cp1252 stdout, which cannot encode the `·`,
    `θ` or `−` that live in the banner and in several error messages — a
    UnicodeEncodeError while *reporting* an error would be a poor joke.

    Line buffering keeps the request log live when stdout is a pipe (run.ps1,
    a log file) instead of arriving 8 KB at a time.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except (AttributeError, OSError, ValueError):  # not a real console
            pass


def serve(host: str = "127.0.0.1", port: int = 8777) -> int:
    url = f"http://{host}:{port}"
    cached = embedder.is_model_cached()

    print()
    print("  cos θ   COSINE — 384 dimensions, three at a time")
    print(f"  serving {url}")
    print(f"  static  {WEB_DIR}")
    print(
        f"  model   {embedder.MODEL_NAME} · {embedder.DIM} dims · "
        + (
            "cached — loads on the first embed"
            if cached
            else f"NOT cached — the first embed downloads it into {embedder.cache_dir()}"
        )
    )
    if not WEB_DIR.is_dir():
        print(f"  ⚠  no web/ directory at {WEB_DIR} — only the API will answer.")
    print()

    try:
        httpd = ThreadingHTTPServer((host, port), CosineHandler)
    except OSError as exc:
        print(
            f"  Could not bind {host}:{port} — {exc}.\n"
            f"  Something else is probably on that port; try  --port {port + 1}.",
            file=sys.stderr,
        )
        return 1

    httpd.daemon_threads = True
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n  stopped.")
    finally:
        httpd.server_close()
    return 0


def main(argv: list[str] | None = None) -> int:
    configure_console()
    parser = argparse.ArgumentParser(
        prog="cosine",
        description="Serve the COSINE app and its numpy API on localhost.",
    )
    parser.add_argument("--port", type=int, default=8777, help="TCP port (default: 8777)")
    parser.add_argument(
        "--warm",
        action="store_true",
        help="load and exercise the model before serving, instead of on the first embed",
    )
    args = parser.parse_args(argv)

    if args.warm:
        print("  warming the model…", flush=True)
        started = time.perf_counter()
        embedder.load()
        embedder.embed(["cosine"])  # so /api/health can honestly say warm: true
        print(f"  warm in {(time.perf_counter() - started) * 1000:.0f} ms")

    # Loopback only, deliberately not configurable: there is no auth, `web/` is
    # served wholesale, and 500s carry raw exception text by design. All of that
    # is fine for a tool on your own machine and none of it belongs on a LAN.
    return serve("127.0.0.1", args.port)


if __name__ == "__main__":
    raise SystemExit(main())
