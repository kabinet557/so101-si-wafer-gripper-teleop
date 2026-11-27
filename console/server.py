r"""HTTP front end for the controller: the page, a live state stream, commands.

  GET  /         the console page (console/web/index.html)
  GET  /state    one JSON snapshot
  GET  /stream   Server-Sent Events: a snapshot every 50 ms
  POST /cmd      {"type": ..., ...} -> controller queue

Only the control thread touches the arms; requests just queue commands.
Standard library only.
"""

from __future__ import annotations

import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WEB = Path(__file__).parent / "web"


def make_handler(controller):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):        # quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                return self._send(200, (WEB / "index.html").read_bytes(), "text/html; charset=utf-8")
            if self.path == "/state":
                return self._send(200, json.dumps(controller.state()).encode(), "application/json")
            if self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    while not controller.stop_flag.is_set():
                        data = json.dumps(controller.state())
                        self.wfile.write(f"data: {data}\n\n".encode())
                        self.wfile.flush()
                        time.sleep(0.05)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass
                return
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/cmd":
                return self._send(404, b"not found", "text/plain")
            n = int(self.headers.get("Content-Length", 0))
            try:
                cmd = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                return self._send(400, b"bad json", "text/plain")
            controller.submit(cmd)
            self._send(200, b"{}", "application/json")

    return Handler


class ExclusiveServer(ThreadingHTTPServer):
    """Refuse a port another program already has.

    Python's HTTPServer sets SO_REUSEADDR, which on Windows lets a second
    process bind the same port silently; then the browser reaches whichever
    answers. On 13 Oct litho-control's UI (also on 8765) did exactly that.
    """
    allow_reuse_address = False
    daemon_threads = True

    def server_bind(self):
        import socket
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def serve(controller, host: str, port: int) -> ThreadingHTTPServer:
    try:
        return ExclusiveServer((host, port), make_handler(controller))
    except OSError:
        raise SystemExit(f"port {port} is already in use by another program "
                         f"(litho-control's UI uses 8765). Use --port with a free one.")
