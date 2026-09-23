"""`laya-run serve`: the engine behind a tiny localhost HTTP API, for apps that can't load Python.

  GET  /status   engine.status()
  POST /decide   {"state": ..., "questions": {...}, "profile"?: str}  ->  same result as laya_decide

The model is loaded once at start (cold load ~30-45 s). Predictions run one at a time: the MPS (Metal)
backend crashes the process when two threads use the model at once, and typing sends overlapping requests.
Binds to 127.0.0.1 only: requests carry user text and there is no auth.
"""

from __future__ import annotations

import errno
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import activity, core, runner

MAX_BODY = 256_000
_predict_lock = threading.Lock()  # one model call at a time (see module docstring)


def make_handler(engine: core.Engine) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/status":
                self._json(200, engine.status())
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/decide":
                self._json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_BODY:
                self._json(413 if length else 400, {"error": f"body must be 1..{MAX_BODY} bytes"})
                return
            try:
                body = json.loads(self.rfile.read(length))
                with _predict_lock:
                    res = runner.decide(engine, body["state"], body["questions"], body.get("profile"))
            except (json.JSONDecodeError, KeyError, TypeError):
                self._json(400, {"error": 'expected {"state": ..., "questions": {...}}'})
            except core.QuestionError as e:
                self._json(400, {"error": str(e)})
            except Exception as e:  # model errors: the caller falls back, so report and move on
                self._json(500, {"error": f"{type(e).__name__}: {e}"})
            else:
                self._json(200, res)

        def _json(self, code: int, body: dict) -> None:
            data = json.dumps(body, ensure_ascii=False, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args) -> None:  # one request per keystroke; the activity log has the details
            pass

    return Handler


def serve(engine: core.Engine, port: int = 8766) -> None:
    activity.SOURCE = "http"
    # Bind before the ~30 s model load, so a busy port fails immediately.
    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(engine))
    except OSError as e:
        if e.errno != errno.EADDRINUSE:
            raise
        raise SystemExit(f"Port {port} is in use: Laya is probably already serving "
                         f"(check: curl http://127.0.0.1:{port}/status). Use --port for another one.") from None
    print(f"Loading Laya ({engine.checkpoint})…", flush=True)
    engine.agent()
    print(f"Laya API on http://127.0.0.1:{port}  (POST /decide, GET /status)  Ctrl-C to stop", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
