"""テスト用の小さな HTTP サーバー（Range 要求に対応）．ローカルのループバックだけで動く．"""

from __future__ import annotations

import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class RangeServer:
    """``files``（パス → バイト列）を配る．要求は ``requests`` に ``(パス, Range ヘッダ)`` で残る．

    ``failures[パス]`` が正の間は 503 を返す（再試行の試験用）．``fail_starts[パス][開始位置]`` が正の間は，その位置から始まる Range 要求だけ 503 を返す
    （ファイルの途中のチャンクだけ失敗させる）．``ignore_range`` が真なら Range を無視して 200 で全体を返す．
    """

    def __init__(self, files: dict[str, bytes], *, ignore_range: bool = False) -> None:
        self.files = dict(files)
        self.failures: dict[str, int] = {}
        self.fail_starts: dict[str, dict[int, int]] = {}
        self.ignore_range = ignore_range
        self.requests: list[tuple[str, str | None]] = []
        self._lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                body = outer.files.get(self.path)
                rng = self.headers.get("Range")
                m = re.fullmatch(r"bytes=(\d+)-(\d*)", rng or "")
                with outer._lock:
                    outer.requests.append((self.path, rng))
                    fail = outer.failures.get(self.path, 0) > 0
                    if fail:
                        outer.failures[self.path] -= 1
                    elif m:
                        starts = outer.fail_starts.get(self.path, {})
                        if starts.get(int(m.group(1)), 0) > 0:
                            starts[int(m.group(1))] -= 1
                            fail = True
                if body is None:
                    self.send_error(404)
                    return
                if fail:
                    self.send_error(503)
                    return
                if m and not outer.ignore_range:
                    start = int(m.group(1))
                    end = min(int(m.group(2)) if m.group(2) else len(body) - 1, len(body) - 1)
                    chunk = body[start : end + 1]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{end}/{len(body)}")
                else:
                    chunk = body
                    self.send_response(200)
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)

            def log_message(self, *args) -> None:  # 出力しない
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> RangeServer:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._server.shutdown()
        self._server.server_close()

    def url(self, path: str) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}{path}"

    def n_requests(self, path: str | None = None) -> int:
        with self._lock:
            return sum(1 for p, _ in self.requests if path is None or p == path)
