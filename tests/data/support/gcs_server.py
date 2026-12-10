"""テスト用の小さな HTTP サーバー（GCS 風: 全体を 200 で返し，``x-goog-hash`` を付ける）．"""

from __future__ import annotations

import base64
import hashlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def goog_hash(body: bytes) -> str:
    return "crc32c=AAAAAA==,md5=" + base64.b64encode(hashlib.md5(body).digest()).decode()


class GcsLikeServer:
    """全体を 200 で返し，``x-goog-hash`` を付ける小さなサーバー．``fail[path]`` が正の間は 503，``bad_hash`` のパスは md5 を取り違えて返す．"""

    def __init__(self, files: dict[str, bytes], *, bad_hash=(), omit_hash=(), short=()):
        self.files = files
        self.fail: dict[str, int] = {}
        self.bad_hash, self.omit_hash, self.short = set(bad_hash), set(omit_hash), set(short)
        self.requests: list[str] = []
        self._lock = threading.Lock()
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                with outer._lock:
                    outer.requests.append(self.path)
                    failing = outer.fail.get(self.path, 0) > 0
                    if failing:
                        outer.fail[self.path] -= 1
                body = outer.files.get(self.path)
                if body is None:
                    self.send_error(404)
                    return
                if failing:
                    self.send_error(503)
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                if self.path not in outer.omit_hash:
                    h = goog_hash(b"wrong" if self.path in outer.bad_hash else body)
                    self.send_header("x-goog-hash", h.split(",")[0])
                    self.send_header("x-goog-hash", h.split(",")[1])
                self.end_headers()
                payload = body[: len(body) // 2] if self.path in outer.short else body
                self.wfile.write(payload)
                if self.path in outer.short:
                    self.wfile.flush()
                    self.connection.close()

            def log_message(self, *a):
                pass

        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self._srv.daemon_threads = True
        self._t = threading.Thread(target=lambda: self._srv.serve_forever(poll_interval=0.02), daemon=True)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._srv.shutdown()
        self._srv.server_close()

    def url(self, path):
        host, port = self._srv.server_address[:2]
        return f"http://{host}:{port}{path}"

    def n(self, path):
        with self._lock:
            return sum(1 for p in self.requests if p == path)
