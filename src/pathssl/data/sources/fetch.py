"""取得: IDC の DICOM インスタンス（GCS）と GDC の SVS を，並列・再開可能・検証つきで取る．

- IDC: 1 ファイル 1 接続のストリーム．``<名前>.part`` に書き，大きさと md5（応答の ``x-goog-hash``）を確かめてから置き換える．
  ``BatchDownloader`` が接続数（8〜16）を上限に，スライドごとのファイル群を並列に取る．
- GDC: 1 ファイルを Range 要求で区切り，多数の接続（既定 64）で取る．md5 は GDC の ``md5sum``（組み上げたファイル全体）．
- 置き換えは検証のあとだけなので，最終的な名前のファイルは常に完全なものだけ．途中で止まったら ``.part`` が残る
  （``clean_stale_parts`` で片付ける）．同じ名前で大きさの合うファイルがあれば取り直さない．
- ``DiskGuard``: 空き容量が下限を割っている間は取り始めない．
"""

from __future__ import annotations

import hashlib
import http.client
import os
import shutil
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path

from pathssl.data.core import net
from pathssl.data.core.log import get_logger
from pathssl.data.core.progress import human_bytes
from pathssl.data.sources import idc

_log = get_logger("download")

PART_SUFFIX = ".part"
GDC_API = "https://api.gdc.cancer.gov"

# スライドの取得が済んだ印（gdc-download・idc-download が ``<置き場>/<slide_id>/`` に書く）
DONE_NAME = "DONE.json"


class DownloadError(RuntimeError):
    """取得に失敗した．``retryable`` が偽なら再試行しても無駄（404 など，または中断）．"""

    def __init__(self, message: str, *, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


class IntegrityError(DownloadError):
    """大きさか md5 が索引と合わない．1 回の試行の中では再試行するが（通信の乱れなら直る），試行を尽くしても合わなければ，
    取得元と索引の食い違いなので，後で取り直しても直らない失敗として扱う（``retryable`` が偽の ``DownloadError`` にして送出する）．"""


@dataclass(frozen=True)
class Fetch:
    """1 ファイルの取得依頼．``size`` と ``md5_hex`` は分かっていれば検査に使う（IDC の md5 は応答ヘッダから得る）．"""

    url: str
    dest: Path
    size: int | None = None
    md5_hex: str | None = None


@dataclass(frozen=True)
class FileResult:
    path: Path
    bytes: int
    seconds: float
    md5_hex: str | None
    attempts: int
    skipped: bool = False  # 同じ大きさのファイルが既にあって取らなかった


def part_path(dest: str | os.PathLike) -> Path:
    dest = Path(dest)
    return dest.with_name(dest.name + PART_SUFFIX)


def clean_stale_parts(root: str | os.PathLike) -> int:
    """``root`` の下の ``*.part`` を消す（前回の実行が途中で止まった跡）．戻り値は消した数．取得を始める前にだけ呼ぶ．"""
    n = 0
    root = Path(root)
    if not root.is_dir():
        return 0
    for p in root.rglob(f"*{PART_SUFFIX}"):
        if p.is_file():
            p.unlink(missing_ok=True)
            n += 1
    return n


def _sleep_interruptible(seconds: float, stop: threading.Event | None, sleep: Callable[[float], None]) -> None:
    if stop is not None:
        stop.wait(seconds)
    else:
        sleep(seconds)


# --------------------------------------------------------------------------- IDC（1 ファイル 1 接続）


def stream_download(
    url: str,
    dest: str | os.PathLike,
    *,
    size: int | None = None,
    md5_hex: str | None = None,
    timeout: float = 60.0,
    chunk: int = 4 << 20,
    tries: int = 6,
    base_wait: float = 2.0,
    max_wait: float = 60.0,
    sleep: Callable[[float], None] = time.sleep,
    stop: threading.Event | None = None,
    on_chunk: Callable[[int], None] | None = None,
) -> FileResult:
    """``url`` を ``dest`` に保存する．``.part`` に書いて検査し，合えば置き換える．失敗は指数バックオフで ``tries`` 回まで再試行する．

    検査: 本文の長さが ``Content-Length`` と，分かっていれば ``size`` と一致すること．md5 は ``md5_hex``，なければ応答の
    ``x-goog-hash`` の md5（含まれなければ大きさだけを見る）．404 など再試行しても無駄な応答は即座に諦める．
    ``on_chunk(n)`` は読んだバイト数を通知する（失敗した試行のぶんは負の値で取り消す）．
    """
    dest = Path(dest)
    if size is not None and dest.is_file() and dest.stat().st_size == size:
        return FileResult(dest, size, 0.0, None, 0, skipped=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = part_path(dest)
    last = "unknown error"
    last_integrity = False
    attempt = 0
    for attempt in range(1, max(1, tries) + 1):
        if stop is not None and stop.is_set():
            raise DownloadError("中断", retryable=False)
        got = 0
        ok = False
        t0 = time.monotonic()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": net.USER_AGENT, "Accept-Encoding": "identity"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status != 200:
                    raise DownloadError(f"想定外のステータス {resp.status}: {url}")
                length = resp.headers.get("Content-Length")
                expect_md5 = (md5_hex or idc.goog_md5_hex(", ".join(resp.headers.get_all("x-goog-hash") or []))) or None
                h = hashlib.md5()
                with open(part, "wb") as out:
                    while True:
                        if stop is not None and stop.is_set():
                            raise DownloadError("中断", retryable=False)
                        buf = resp.read(chunk)
                        if not buf:
                            break
                        out.write(buf)
                        h.update(buf)
                        got += len(buf)
                        if on_chunk:
                            on_chunk(len(buf))
                    out.flush()
                    os.fsync(out.fileno())
            if length is not None and got != int(length):
                raise DownloadError(f"本文が短い: {got} < Content-Length {length}: {url}")
            if size is not None and got != size:
                raise IntegrityError(f"大きさが索引と違う: {got} != {size}: {url}")
            digest = h.hexdigest()
            if expect_md5 and digest != expect_md5.lower():
                raise IntegrityError(f"md5 が違う: {digest} != {expect_md5}: {url}")
            os.replace(part, dest)
            ok = True
            return FileResult(dest, got, time.monotonic() - t0, digest, attempt)
        except urllib.error.HTTPError as e:
            last, last_integrity = f"HTTP {e.code}", False
            if e.code not in net.RETRY_STATUSES:
                raise DownloadError(f"{last}: {url}", retryable=False) from e
        except DownloadError as e:
            last, last_integrity = str(e), isinstance(e, IntegrityError)
            if not e.retryable:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException, OSError) as e:
            last, last_integrity = f"{type(e).__name__}: {e}", False
        finally:
            if not ok:  # 失敗した試行: 書きかけを捨て，数えたバイト数を取り消す
                part.unlink(missing_ok=True)
                if on_chunk and got:
                    on_chunk(-got)
        if attempt < tries:
            wait_s = min(max_wait, base_wait * 2 ** (attempt - 1))
            _log.debug("取り直し %d/%d（%.0fs 後）: %s", attempt, tries, wait_s, last)
            _sleep_interruptible(wait_s, stop, sleep)
    raise DownloadError(f"{last}（{tries} 回試した）: {url}", retryable=not last_integrity)


# --------------------------------------------------------------------------- 空き容量の見張り


class DiskGuard:
    """空き容量が ``min_free_bytes`` を下回る間は取り始めない．

    ``wait_for_room(need)`` は ``空き − need >= 下限`` になるまで ``poll_s`` 秒ごとに見直して待つ（待っている間は
    ``log_every_s`` 秒に 1 回だけ警告を出す）．``stop`` が立ったら False を返す．
    """

    def __init__(
        self,
        path: str | os.PathLike,
        min_free_bytes: int,
        *,
        poll_s: float = 15.0,
        log_every_s: float = 300.0,
        free_fn: Callable[[], int] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.path = Path(path)
        self.min_free = int(min_free_bytes)
        self.poll_s = poll_s
        self.log_every_s = log_every_s
        self._free_fn = free_fn or (lambda: shutil.disk_usage(self.path).free)
        self._sleep = sleep
        self._clock = clock
        self.waited_s = 0.0

    def free(self) -> int:
        return int(self._free_fn())

    def has_room(self, need: int = 0) -> bool:
        return self.free() - int(need) >= self.min_free

    def wait_for_room(self, need: int = 0, stop: threading.Event | None = None) -> bool:
        last_warn: float | None = None
        while not self.has_room(need):
            if stop is not None and stop.is_set():
                return False
            now = self._clock()
            if last_warn is None or now - last_warn >= self.log_every_s:
                last_warn = now
                _log.warning(
                    "ディスクの空きが足りないので取得を待つ: 空き %s，下限 %s（必要 %s）",
                    human_bytes(self.free()), human_bytes(self.min_free), human_bytes(need),
                )
            t0 = self._clock()
            _sleep_interruptible(self.poll_s, stop, self._sleep)
            self.waited_s += self._clock() - t0
        return True


def may_start_batch(n_raw_on_disk: int, max_raw_batches: int, guard: DiskGuard | None = None) -> tuple[bool, str]:
    """次のバッチの取得を始めてよいか．ディスク上の生データのバッチ数が上限未満で，空きが下限以上のときだけ許す．戻り値は (可否, 理由)．"""
    if n_raw_on_disk >= max_raw_batches:
        return False, f"ディスク上の生データが {n_raw_on_disk} バッチ（上限 {max_raw_batches}）"
    if guard is not None and not guard.has_room(0):
        return False, f"空き {human_bytes(guard.free())} が下限 {human_bytes(guard.min_free)} 未満"
    return True, ""


# --------------------------------------------------------------------------- バッチの取得（IDC）


@dataclass
class SlideFetch:
    slide_id: str
    files: list[Fetch]


@dataclass
class SlideOutcome:
    slide_id: str
    ok: bool
    error: str = ""
    bytes: int = 0  # 実際に取ったバイト数（既にあったファイルは数えない）
    n_files: int = 0
    n_skipped: int = 0
    seconds: float = 0.0
    retryable: bool = True  # 失敗したとき，あとで取り直せば直るかもしれないか（404 など，取り直しても無駄なものは偽）


@dataclass
class _SlideState:
    remaining: int
    lock: threading.Lock = field(default_factory=threading.Lock)
    error: str = ""
    retryable: bool = True
    bytes: int = 0
    n_skipped: int = 0
    t0: float | None = None


class BatchDownloader:
    """スライドごとのファイル群を ``streams`` 本の接続で並列に取る．

    ファイルはスライドの順に投入する．スライドの全ファイルが済んだ（または 1 つが失敗した）ところで ``on_slide(outcome)`` を
    ワーカースレッドから 1 度だけ呼ぶ．失敗したスライドの残りのファイルは取らない（済んだものは残す）．
    """

    def __init__(
        self,
        *,
        streams: int = 12,
        tries: int = 6,
        timeout: float = 60.0,
        chunk: int = 4 << 20,
        guard: DiskGuard | None = None,
        stop: threading.Event | None = None,
        on_chunk: Callable[[int], None] | None = None,
        on_slide: Callable[[SlideOutcome], None] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        base_wait: float = 2.0,
    ) -> None:
        self.streams = max(1, int(streams))
        self.tries = tries
        self.timeout = timeout
        self.chunk = chunk
        self.guard = guard
        self.stop = stop
        self.on_chunk = on_chunk
        self.on_slide = on_slide
        self.sleep = sleep
        self.base_wait = base_wait

    def run(self, slides: Sequence[SlideFetch]) -> list[SlideOutcome]:
        outcomes: dict[str, SlideOutcome] = {}
        lock = threading.Lock()
        states = {s.slide_id: _SlideState(remaining=len(s.files)) for s in slides}

        def finish(slide_id: str) -> None:
            st = states[slide_id]
            outcome = SlideOutcome(
                slide_id,
                ok=not st.error,
                error=st.error,
                retryable=st.retryable,
                bytes=st.bytes,
                n_files=len(next(s for s in slides if s.slide_id == slide_id).files),
                n_skipped=st.n_skipped,
                seconds=(time.monotonic() - st.t0) if st.t0 is not None else 0.0,
            )
            with lock:
                outcomes[slide_id] = outcome
            if self.on_slide:
                self.on_slide(outcome)

        def one(slide_id: str, f: Fetch) -> None:
            st = states[slide_id]
            try:
                with st.lock:
                    skip = bool(st.error)
                    if st.t0 is None:
                        st.t0 = time.monotonic()
                if skip:
                    return
                if self.guard is not None and not self.guard.wait_for_room(f.size or 0, self.stop):
                    raise DownloadError("中断", retryable=False)
                res = stream_download(
                    f.url, f.dest, size=f.size, md5_hex=f.md5_hex, timeout=self.timeout, chunk=self.chunk, tries=self.tries,
                    base_wait=self.base_wait, sleep=self.sleep, stop=self.stop, on_chunk=self.on_chunk,
                )
                with st.lock:
                    st.bytes += 0 if res.skipped else res.bytes
                    st.n_skipped += int(res.skipped)
            except DownloadError as e:
                with st.lock:
                    if not st.error:
                        st.error, st.retryable = str(e), e.retryable
            except BaseException as e:  # noqa: BLE001  想定外でもスライドの失敗として記録し，全体は止めない
                with st.lock:
                    st.error = st.error or f"{type(e).__name__}: {e}"
            finally:
                with st.lock:
                    st.remaining -= 1
                    last = st.remaining == 0
                if last:
                    finish(slide_id)

        with ThreadPoolExecutor(max_workers=self.streams, thread_name_prefix="dl") as ex:
            for s in slides:
                if not s.files:
                    finish(s.slide_id)
                    continue
                for f in s.files:
                    ex.submit(one, s.slide_id, f)
        return [outcomes[s.slide_id] for s in slides if s.slide_id in outcomes]


# --------------------------------------------------------------------------- GDC（1 ファイルを多数の接続で）


def _file_md5(path: Path, chunk: int = 8 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for buf in iter(lambda: fh.read(chunk), b""):
            h.update(buf)
    return h.hexdigest()


class _AttemptBytes:
    """1 回の試行で ``on_chunk`` に伝えたバイト数を数え，試行が失敗したら負の値でまとめて取り消す（スレッドから呼んでよい）．

    取り消さないと，ファイルを最初から取り直したぶん（md5 の不一致，チャンクの再試行を尽くしての失敗）が進捗に二重に数えられ，
    進捗のバイト数が全体を超えて，残り時間が 0 になる．
    """

    def __init__(self, on_chunk: Callable[[int], None] | None) -> None:
        self._on_chunk = on_chunk
        self._lock = threading.Lock()
        self._n = 0

    def add(self, n: int) -> None:
        if self._on_chunk is None:
            return
        with self._lock:
            self._n += n
        self._on_chunk(n)

    def cancel(self) -> None:
        with self._lock:
            n, self._n = self._n, 0
        if self._on_chunk is not None and n:
            self._on_chunk(-n)


def gdc_download_file(
    file_id: str,
    dest: str | os.PathLike,
    *,
    size: int,
    md5_hex: str,
    api: str = GDC_API,
    connections: int = 64,
    chunk_bytes: int = 8 << 20,
    tries: int = 6,
    timeout: float = 120.0,
    base_wait: float = 2.0,
    file_tries: int = 2,
    stop: threading.Event | None = None,
    on_chunk: Callable[[int], None] | None = None,
) -> FileResult:
    """GDC の ``data/<file_id>`` を ``dest`` に取る．``chunk_bytes`` ずつ Range 要求を ``connections`` 本で並列に出し，
    ``.part`` の所定の位置に書く．組み上げたファイルの md5 が ``md5_hex`` と合えば置き換える（合わなければ ``file_tries`` 回まで最初から）．
    ``on_chunk(n)`` は書いたバイト数を通知する（失敗した試行のぶんは負の値で取り消す．``stream_download`` と同じ）．
    """
    dest = Path(dest)
    if dest.is_file() and dest.stat().st_size == size:
        return FileResult(dest, size, 0.0, md5_hex, 0, skipped=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = part_path(dest)
    url = f"{api.rstrip('/')}/data/{file_id}"
    last = ""
    for attempt in range(1, max(1, file_tries) + 1):
        t0 = time.monotonic()
        counted = _AttemptBytes(on_chunk)
        fd = os.open(part, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
        try:
            os.ftruncate(fd, size)

            def fetch(start: int) -> int:
                if stop is not None and stop.is_set():
                    raise DownloadError("中断", retryable=False)
                length = min(chunk_bytes, size - start)
                body, total = net.range_get(url, start, length, tries=tries, timeout=timeout, base_wait=base_wait)
                if total is not None and total != size:
                    raise DownloadError(f"GDC のファイルの大きさが一覧と違う: {total} != {size}", retryable=False)
                if len(body) != length:
                    raise DownloadError(f"本文が短い: {start} から {len(body)} < {length}")
                os.pwrite(fd, body, start)
                counted.add(len(body))
                return len(body)

            starts = list(range(0, size, chunk_bytes))
            ex = ThreadPoolExecutor(max_workers=max(1, int(connections)), thread_name_prefix="gdc")
            try:
                pending = set()
                it = iter(starts)
                # 先に全部投入すると失敗しても残りが走り続けるので，接続数の 2 倍までの窓で投入する
                for start in it:
                    pending.add(ex.submit(fetch, start))
                    if len(pending) >= 2 * max(1, int(connections)):
                        done, pending = wait(pending, return_when=FIRST_COMPLETED)
                        for fu in done:
                            fu.result()
                for fu in pending:
                    fu.result()
            except BaseException:
                ex.shutdown(wait=True, cancel_futures=True)
                raise
            else:
                ex.shutdown(wait=True)
            os.fsync(fd)
        except DownloadError:
            part.unlink(missing_ok=True)  # 書きかけ（全体の大きさのまばらなファイル）を残さない
            counted.cancel()
            raise
        except (net.NetworkError, OSError) as e:  # 通信・ディスクの失敗も取得の失敗にする（呼び出し側が次のスライドへ進める）
            part.unlink(missing_ok=True)
            counted.cancel()
            raise DownloadError(f"GDC {file_id}: {type(e).__name__}: {e}") from e
        except BaseException:
            part.unlink(missing_ok=True)
            counted.cancel()
            raise
        finally:
            os.close(fd)
        digest = _file_md5(part)
        if digest == md5_hex.lower():
            os.replace(part, dest)
            return FileResult(dest, size, time.monotonic() - t0, digest, attempt)
        last = f"md5 が違う: {digest} != {md5_hex}"
        part.unlink(missing_ok=True)
        counted.cancel()
        _log.warning("GDC %s: %s（%d/%d）", file_id, last, attempt, file_tries)
    raise DownloadError(f"GDC {file_id}: {last}")
