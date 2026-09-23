"""`laya-run dashboard`: a local page that polls the activity log once a second.

  GET /                 the page (dashboard.html)
  GET /events?offset=N  {"events": [...], "offset": M, "log": path}; omit offset to start near the end
"""

from __future__ import annotations

import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from urllib.parse import parse_qs, urlparse

from . import activity


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        url = urlparse(self.path)
        if url.path == "/":
            self._send(200, "text/html; charset=utf-8", files(__package__).joinpath("dashboard.html").read_bytes())
        elif url.path == "/events":
            raw = parse_qs(url.query).get("offset", [None])[0]
            try:
                offset = int(raw) if raw is not None else None
            except ValueError:
                offset = None
            events, offset = activity.read_since(offset)
            body = {"events": events, "offset": offset, "log": str(activity.LOG_PATH)}
            self._send(200, "application/json", json.dumps(body, ensure_ascii=False, default=str).encode())
        else:
            self._send(404, "text/plain", b"not found")

    def _send(self, code: int, ctype: str, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:  # one poll per second would flood the terminal
        pass


def serve(port: int = 8765, open_browser: bool = True) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)  # local only: the log holds text snippets
    url = f"http://localhost:{port}"
    print(f"Laya dashboard on {url}  (log: {activity.LOG_PATH})  Ctrl-C to stop", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
