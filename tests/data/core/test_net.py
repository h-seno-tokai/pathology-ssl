import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from pathssl.data.core import net

BLOB = bytes(range(256)) * 400  # 102,400 バイト


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # 静かにする
        pass

    def _send(self, status, body=b"", headers=None):
        self.send_response(status)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        st = self.server.state
        path = self.path.split("?")[0]
        st["hits"][path] = st["hits"].get(path, 0) + 1
        if path == "/flaky":
            if st["hits"][path] <= 2:
                return self._send(503, b"busy", {"Retry-After": "0"})
            return self._send(200, b"finally")
        if path == "/missing":
            return self._send(404, b"nope")
        if path in ("/range-gdc", "/range-std", "/range-ignored", "/range-short"):
            rng = self.headers.get("Range", "")
            if path == "/range-ignored":
                return self._send(200, BLOB)
            start, end = (int(x) for x in rng.removeprefix("bytes=").split("-"))
            end = min(end, len(BLOB) - 1)
            body = BLOB[start : end + 1]
            if path == "/range-short" and st["hits"][path] == 1:
                body = body[: len(body) // 2]
                cr = f"bytes {start}-{end}/{len(BLOB)}"
                self.send_response(206)
                self.send_header("Content-Range", cr)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            prefix = "" if path == "/range-gdc" else "bytes "
            return self._send(206, body, {"Content-Range": f"{prefix}{start}-{end}/{len(BLOB)}"})
        if path == "/hash":
            return self._send(200, BLOB, {"x-goog-hash": "crc32c=AAAAAA==", })
        self._send(200, b"hello")

    def do_POST(self):  # noqa: N802
        n = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(n))
        self._send(200, json.dumps({"echo": payload}).encode(), {"Content-Type": "application/json"})


@pytest.fixture()
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    srv.state = {"hits": {}}
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", srv.state
    srv.shutdown()
    srv.server_close()


NO_SLEEP = {"sleep": lambda s: None}


def test_request_retries_transient_status(server):
    url, state = server
    resp = net.request(url + "/flaky", tries=5, **NO_SLEEP)
    assert resp.body == b"finally" and state["hits"]["/flaky"] == 3


def test_request_gives_up_after_tries(server):
    url, state = server
    with pytest.raises(net.NetworkError) as e:
        net.request(url + "/flaky", tries=2, **NO_SLEEP)
    assert e.value.status == 503 and state["hits"]["/flaky"] == 2


def test_request_does_not_retry_404(server):
    url, state = server
    with pytest.raises(net.NetworkError) as e:
        net.request(url + "/missing", tries=5, **NO_SLEEP)
    assert e.value.status == 404 and state["hits"]["/missing"] == 1


def test_request_connection_refused_is_retried_then_fails():
    with pytest.raises(net.NetworkError):
        net.request("http://127.0.0.1:9/x", tries=2, timeout=2, **NO_SLEEP)


def test_post_json(server):
    url, _ = server
    assert net.post_json(url + "/x", {"a": [1, 2]}) == {"echo": {"a": [1, 2]}}


@pytest.mark.parametrize("path", ["/range-gdc", "/range-std"])
def test_range_get_accepts_both_content_range_styles(server, path):
    url, _ = server
    body, total = net.range_get(url + path, 100, 50)
    assert body == BLOB[100:150] and total == len(BLOB)


def test_range_get_reads_only_the_prefix_when_range_is_ignored(server):
    url, _ = server
    body, total = net.range_get(url + "/range-ignored", 0, 64)
    assert body == BLOB[:64] and total is None
    with pytest.raises(net.NetworkError):
        net.range_get(url + "/range-ignored", 10, 64)


def test_range_get_retries_short_body(server):
    url, state = server
    body, _ = net.range_get(url + "/range-short", 0, 1000, **NO_SLEEP)
    assert body == BLOB[:1000] and state["hits"]["/range-short"] == 2


def test_range_get_at_end_of_file_may_be_short(server):
    url, _ = server
    body, total = net.range_get(url + "/range-gdc", len(BLOB) - 10, 100)
    assert body == BLOB[-10:] and total == len(BLOB)


def test_collect_headers_joins_duplicates():
    h = net._collect_headers([("X-Goog-Hash", "crc32c=AAA="), ("x-goog-hash", "md5=BBB="), ("Content-Type", "x")])
    assert h["x-goog-hash"] == "crc32c=AAA=, md5=BBB=" and h["content-type"] == "x"


def test_download_to_file_verifies_sha256_and_size(server, tmp_path):
    url, _ = server
    dest = tmp_path / "sub" / "blob.bin"
    net.download_to_file(url + "/hash", dest, sha256=hashlib.sha256(BLOB).hexdigest(), size=len(BLOB))
    assert dest.read_bytes() == BLOB
    assert not list(dest.parent.glob(".*part*"))
    bad = tmp_path / "bad.bin"
    with pytest.raises(net.NetworkError):
        net.download_to_file(url + "/hash", bad, sha256="0" * 64, tries=2, **NO_SLEEP)
    assert not bad.exists() and not list(tmp_path.glob(".*part*"))
