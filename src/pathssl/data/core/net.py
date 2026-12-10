"""標準ライブラリだけの HTTP クライアント（再試行・バックオフ・Range 取得）．

GDC，GitHub，Zenodo，GCS への小さな要求に使う．大きなファイルの取得は各サブコマンドが
ストリームで行い，ここの関数は本文をすべてメモリに読む前提の用途に限る．
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pathssl.data.core.log import get_logger

USER_AGENT = "pathssl-data/0.1"
# 一時的な失敗として再試行する HTTP ステータス
RETRY_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504})

_log = get_logger("net")


class NetworkError(RuntimeError):
    """再試行しても取得できなかった（ステータスが分かるときは ``status`` に入る）．"""

    def __init__(self, message: str, *, status: int | None = None, url: str = "") -> None:
        super().__init__(message)
        self.status = status
        self.url = url


@dataclass(frozen=True)
class Response:
    status: int
    headers: dict[str, str]  # キーは小文字
    body: bytes


def _collect_headers(items) -> dict[str, str]:
    """ヘッダを小文字キーの辞書にする．同じ名前が複数あれば ``, `` でつなぐ（``x-goog-hash`` は 2 行で来る）．"""
    out: dict[str, str] = {}
    for k, v in items:
        k = k.lower()
        out[k] = f"{out[k]}, {v}" if k in out else v
    return out


def _backoff(attempt: int, base: float, cap: float) -> float:
    return min(cap, base * (2**attempt)) * (0.5 + random.random() / 2)


def request(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    data: bytes | None = None,
    timeout: float = 60.0,
    tries: int = 6,
    base_wait: float = 2.0,
    max_wait: float = 60.0,
    ok: tuple[int, ...] = (200, 206),
    max_bytes: int | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> Response:
    """HTTP 要求を送る．接続失敗・タイムアウト・一時的なステータスは指数バックオフで ``tries`` 回まで再試行する．

    ``max_bytes`` を与えると本文の先頭からその長さだけ読んで接続を閉じる．
    """
    hdrs = {"User-Agent": USER_AGENT}
    hdrs.update(headers or {})
    last = "unknown error"
    last_status: int | None = None
    for attempt in range(max(1, tries)):
        wait = _backoff(attempt, base_wait, max_wait)
        try:
            req = urllib.request.Request(url, data=data, method=method, headers=hdrs)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                status = r.status
                body = r.read() if max_bytes is None else r.read(max_bytes)
                resp_headers = _collect_headers(r.headers.items())
            if status not in ok:
                raise NetworkError(f"unexpected status {status}", status=status, url=url)
            return Response(status, resp_headers, body)
        except urllib.error.HTTPError as e:
            last_status = e.code
            last = f"HTTP {e.code}"
            if e.code not in RETRY_STATUSES:
                detail = ""
                try:
                    detail = e.read(300).decode("utf-8", "replace")
                except Exception:  # noqa: BLE001
                    pass
                raise NetworkError(f"{last} for {url} {detail}".strip(), status=e.code, url=url) from e
            retry_after = e.headers.get("Retry-After") if e.headers else None
            if retry_after and retry_after.isdigit():
                wait = min(max_wait, float(retry_after) + 1)
        except NetworkError:
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException, OSError) as e:
            last = f"{type(e).__name__}: {e}"
            last_status = None
        if attempt + 1 < tries:
            _log.debug("retry %d/%d in %.1fs: %s (%s)", attempt + 1, tries, wait, last, url)
            sleep(wait)
    raise NetworkError(f"{last} for {url} (after {tries} tries)", status=last_status, url=url)


def get_text(url: str, **kw: Any) -> str:
    resp = request(url, **kw)
    return resp.body.decode("utf-8", "replace")


def get_json(url: str, **kw: Any) -> Any:
    return json.loads(request(url, **kw).body)


def post_json(url: str, payload: Any, **kw: Any) -> Any:
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    headers.update(kw.pop("headers", None) or {})
    resp = request(url, method="POST", headers=headers, data=json.dumps(payload).encode("utf-8"), **kw)
    return json.loads(resp.body)


# GDC の data エンドポイントは ``bytes `` を付けない（``0-16383/1847967389``）ので前置は任意にする
_CONTENT_RANGE = re.compile(r"(?:bytes\s+)?(\d+)-(\d+)/(\d+|\*)")


def range_get(url: str, start: int, length: int, **kw: Any) -> tuple[bytes, int | None]:
    """``[start, start+length)`` を Range 要求で取る．戻り値は (本文, 全体のバイト数)．

    206 以外は受け付けない．ただし ``start == 0`` で Range を無視して 200 が返ったときは先頭だけ読む．
    要求した範囲より短い本文は一時的な失敗として再試行する（ファイル末尾で切れたときを除く）．
    """
    if length <= 0:
        return b"", None
    headers = {"Range": f"bytes={start}-{start + length - 1}"}
    headers.update(kw.pop("headers", None) or {})
    tries = kw.pop("tries", 6)
    sleep = kw.pop("sleep", time.sleep)
    base_wait = kw.get("base_wait", 2.0)
    max_wait = kw.get("max_wait", 60.0)
    last = ""
    for attempt in range(max(1, tries)):
        resp = request(url, headers=headers, ok=(200, 206), max_bytes=length, tries=tries, sleep=sleep, **kw)
        total: int | None = None
        if resp.status == 206:
            m = _CONTENT_RANGE.match(resp.headers.get("content-range", ""))
            if not m or int(m.group(1)) != start:
                raise NetworkError(f"bad Content-Range {resp.headers.get('content-range')!r}", status=206, url=url)
            total = int(m.group(3)) if m.group(3) != "*" else None
        elif start != 0:
            raise NetworkError("server ignored the Range header", status=resp.status, url=url)
        if len(resp.body) == length or (total is not None and start + len(resp.body) >= total):
            return resp.body, total
        last = f"short read {len(resp.body)} < {length}"
        if attempt + 1 < tries:
            sleep(_backoff(attempt, base_wait, max_wait))
    raise NetworkError(f"{last} for {url} @{start}", url=url)


def download_to_file(
    url: str,
    dest,
    *,
    sha256: str | None = None,
    size: int | None = None,
    timeout: float = 120.0,
    tries: int = 4,
    chunk: int = 1 << 20,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """URL を ``dest`` へ保存する（``.part`` に書き，大きさと SHA-256 を確かめてから置き換える）．

    小さめのファイル（索引など）向けで，並列・再開はしない．検証に失敗したら再試行する．
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(f".{dest.name}.part-{os.getpid()}")
    last = ""
    for attempt in range(max(1, tries)):
        try:
            h = hashlib.sha256()
            n = 0
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r, open(part, "wb") as out:
                while True:
                    buf = r.read(chunk)
                    if not buf:
                        break
                    out.write(buf)
                    h.update(buf)
                    n += len(buf)
                out.flush()
                os.fsync(out.fileno())
            if size is not None and n != size:
                raise NetworkError(f"size mismatch: got {n}, expected {size}", url=url)
            if sha256 is not None and h.hexdigest() != sha256.lower():
                raise NetworkError(f"sha256 mismatch: got {h.hexdigest()}, expected {sha256}", url=url)
            os.replace(part, dest)
            return
        except (NetworkError, urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException, OSError) as e:
            last = f"{type(e).__name__}: {e}"
            if isinstance(e, urllib.error.HTTPError) and e.code not in RETRY_STATUSES:
                break
            if attempt + 1 < tries:
                sleep(_backoff(attempt, 2.0, 30.0))
        finally:
            part.unlink(missing_ok=True)
    raise NetworkError(f"{last} while downloading {url}", url=url)
