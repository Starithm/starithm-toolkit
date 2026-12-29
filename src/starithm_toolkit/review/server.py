"""The local review server: the paper PDF on the left, every value the study used on the right.

Standard library only. Binds 127.0.0.1, serves exactly three things: the bundled page and its assets (a fixed list
made at start-up), the one paper PDF, and a small JSON API over values.json / review.json. No other file can be read
through it, and it makes no outside requests (PDF.js is bundled).

    GET  /                  the page
    GET  /static/<file>     bundled assets (only files listed at start-up)
    GET  /paper.pdf         the paper
    GET  /api/values        values.json, checked, with links to each source
    GET  /api/review        review.json
    GET  /api/status        verdict summary (as review_status)
    POST /api/verdict       {"id", "verdict": "approved"|"wrong"|"unsure"|null, "correct_value"?, "note"?}
"""
from __future__ import annotations

import json
import mimetypes
import os
import shutil
import subprocess
import sys
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from .state import read_review, review_path, review_status, save_verdict
from .values import ValuesError, load_values

STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_PORT = 4330
PORT_TRIES = 20
MAX_BODY = 64 * 1024
_TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
          ".mjs": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml",
          ".json": "application/json", ".pdf": "application/pdf", ".png": "image/png"}

_servers: dict[tuple[str, str], "ReviewServer"] = {}
_servers_lock = threading.Lock()


def _static_files() -> dict[str, Path]:
    """Every bundled asset by its URL path. Requests are looked up in this dict, never joined onto a directory."""
    out = {}
    for p in STATIC_DIR.rglob("*"):
        if p.is_file() and not p.name.startswith("."):
            out["/static/" + p.relative_to(STATIC_DIR).as_posix()] = p
    return out


class _Handler(BaseHTTPRequestHandler):
    server: "_HTTPServer"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # quiet: an MCP server's stdout/stderr is not a log
        pass

    # Requests whose Host is not this server are refused: a web page cannot reach it through DNS rebinding.
    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").lower()
        port = self.server.server_address[1]
        return host in (f"127.0.0.1:{port}", f"localhost:{port}")

    def _send(self, status: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status: int, obj) -> None:
        self._send(status, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _error(self, status: int, msg: str) -> None:
        self._json(status, {"error": msg})

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if not self._host_ok():
            return self._error(HTTPStatus.FORBIDDEN, "wrong Host")
        path = urlsplit(self.path).path
        srv = self.server.review
        if path in ("/", "/index.html"):
            return self._file(STATIC_DIR / "index.html", extra={
                "Content-Security-Policy": "default-src 'self'; img-src 'self' data: blob:; font-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
                                           "worker-src 'self' blob:; connect-src 'self'; object-src 'none'; base-uri 'none'; "
                                           "frame-ancestors 'none'"})
        if path == "/paper.pdf":
            return self._file(srv.paper_path)
        if path in srv.static:
            return self._file(srv.static[path])
        if path == "/api/values":
            try:
                vals = load_values(srv.values_path)
            except ValuesError as e:
                return self._json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(e), "errors": e.errors})
            except (OSError, ValueError) as e:
                return self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(e).__name__}: {e}")
            vals["paper_name"] = srv.paper_path.name
            vals["values_name"] = srv.values_path.name
            vals["review_file"] = str(review_path(srv.values_path))
            return self._json(HTTPStatus.OK, vals)
        if path == "/api/review":
            try:
                return self._json(HTTPStatus.OK, read_review(srv.values_path))
            except (OSError, ValueError) as e:
                return self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(e).__name__}: {e}")
        if path == "/api/status":
            try:
                return self._json(HTTPStatus.OK, review_status(srv.values_path))
            except (OSError, ValueError) as e:
                return self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(e).__name__}: {e}")
        return self._error(HTTPStatus.NOT_FOUND, "not found")

    def do_POST(self):
        if not self._host_ok():
            return self._error(HTTPStatus.FORBIDDEN, "wrong Host")
        origin = self.headers.get("Origin")
        port = self.server.server_address[1]
        if origin and origin.lower() not in (f"http://127.0.0.1:{port}", f"http://localhost:{port}"):
            return self._error(HTTPStatus.FORBIDDEN, "cross-origin request refused")
        if urlsplit(self.path).path != "/api/verdict":
            return self._error(HTTPStatus.NOT_FOUND, "not found")
        if not (self.headers.get("Content-Type") or "").startswith("application/json"):
            return self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "send application/json")
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = -1
        if n <= 0 or n > MAX_BODY:
            return self._error(HTTPStatus.BAD_REQUEST, "missing or too large body")
        try:
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            if not isinstance(body, dict) or not isinstance(body.get("id"), str):
                raise ValueError("body must be an object with an 'id'")
            entry = save_verdict(self.server.review.values_path, body["id"], body.get("verdict"),
                                 body.get("correct_value"), body.get("note"))
        except KeyError as e:
            return self._error(HTTPStatus.NOT_FOUND, str(e.args[0]) if e.args else "unknown id")
        except (ValueError, UnicodeDecodeError) as e:
            return self._error(HTTPStatus.BAD_REQUEST, str(e))
        except OSError as e:
            return self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"could not save: {e}")
        return self._json(HTTPStatus.OK, {"ok": True, "entry": entry,
                                          "status": review_status(self.server.review.values_path)})

    def _file(self, p: Path, extra: dict | None = None) -> None:
        try:
            data = p.read_bytes()
        except OSError:
            return self._error(HTTPStatus.NOT_FOUND, "not found")
        ctype = _TYPES.get(p.suffix.lower()) or mimetypes.guess_type(p.name)[0] or "application/octet-stream"
        self._send(HTTPStatus.OK, data, ctype, extra)


class _HTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False
    review: "ReviewServer"


class ReviewServer:
    """One review screen for one paper + values.json, served from a background thread on 127.0.0.1."""

    def __init__(self, paper_path: str | Path, values_path: str | Path, port: int | None = None):
        self.paper_path = Path(paper_path).expanduser().resolve()
        self.values_path = Path(values_path).expanduser().resolve()
        if not self.paper_path.is_file():
            raise FileNotFoundError(f"paper not found: {self.paper_path}")
        if self.paper_path.suffix.lower() != ".pdf":
            raise ValueError(f"the paper must be a PDF: {self.paper_path.name}")
        if not self.values_path.is_file():
            raise FileNotFoundError(f"values file not found: {self.values_path}")
        load_values(self.values_path)  # fail now, with the list of problems, rather than in the page
        self.static = _static_files()
        self.httpd = self._bind(port)
        self.httpd.review = self
        self.thread = threading.Thread(target=self.httpd.serve_forever, name="starithm-review", daemon=True)
        self.thread.start()

    @staticmethod
    def _bind(port: int | None) -> _HTTPServer:
        ports = [port] if port else [*range(DEFAULT_PORT, DEFAULT_PORT + PORT_TRIES), 0]
        last: OSError | None = None
        for p in ports:
            try:
                return _HTTPServer(("127.0.0.1", p), _Handler)
            except OSError as e:
                last = e
        raise OSError(f"no free port to serve the review on ({last})")

    @property
    def port(self) -> int:
        return self.httpd.server_address[1]

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/"

    def alive(self) -> bool:
        return self.thread.is_alive()

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)


def start_review(paper_path: str | Path, values_path: str | Path, port: int | None = None,
                 open_browser: bool = False) -> tuple[ReviewServer, bool]:
    """Start (or reuse) the review server for these two files. Returns (server, reused)."""
    key = (str(Path(paper_path).expanduser().resolve()), str(Path(values_path).expanduser().resolve()))
    with _servers_lock:
        srv = _servers.get(key)
        reused = bool(srv and srv.alive() and (port is None or port == srv.port))
        if not reused:
            if srv:
                srv.stop()
            srv = ReviewServer(paper_path, values_path, port)
            _servers[key] = srv
        else:
            load_values(srv.values_path)  # still report a broken values.json
    if open_browser:
        open_url(srv.url)
    return srv, reused


def open_url(url: str) -> bool:
    """Open the page in the default browser. The child's output goes to /dev/null: under an MCP server, stdout is
    the protocol channel. False if there is no browser (e.g. a remote shell); the URL is returned anyway."""
    try:
        if sys.platform == "darwin":
            cmd = ["open", url]
        elif sys.platform.startswith("win"):
            os.startfile(url)  # type: ignore[attr-defined]
            return True
        elif shutil.which("xdg-open"):
            cmd = ["xdg-open", url]
        else:
            return webbrowser.open(url, new=2)
        subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
        return True
    except Exception:  # noqa: BLE001
        return False


def stop_all() -> None:
    with _servers_lock:
        for s in _servers.values():
            s.stop()
        _servers.clear()
