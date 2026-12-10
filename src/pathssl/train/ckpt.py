"""再開用のチェックポイント（``full_<サンプル>.pt``）の残し方と，空きが足りないときの別の場所への逃がし．

- 残すもの: 新しい ``log.keep_full`` 個，最終，``log.keep_full_every``（サンプル）の各倍数 k·K を初めて超えた（または等しい）もの．
  保存の間隔を c サンプルとすると，サンプル数 s の full は s // K != (s − c) // K のとき残す（k ≥ 1．最初の保存 s = c は c ≥ K なら残す）．
- 逃がすもの: 残すもののうち，新しい ``log.keep_full`` 個と最終を除いたもの（再開に要らない古いもの）．
  ``ckpt/`` の file system の空きが ``log.offload_min_free_gb`` を下回ったときだけ，``<log.offload_dir>/<run の名前>/ckpt/`` へ
  背景のスレッド 1 本で 1 件ずつ移す．``ckpt/`` 直下の ``full_*.pt`` だけを扱い，サブディレクトリには触れない．
"""

from __future__ import annotations

import os
import queue
import shutil
import threading
import time
from collections.abc import Callable, Iterable
from pathlib import Path

GB = 10 ** 9
_CHUNK = 64 * 2 ** 20


def full_samples(path: Path) -> int:
    """``full_<サンプル>.pt`` のサンプル数．"""
    return int(Path(path).name[len("full_"):-len(".pt")])


def list_fulls(ck: Path) -> dict[int, Path]:
    """``ck`` の直下の ``full_*.pt``（サンプル数 → パス）．書きかけの ``.pt.part`` とサブディレクトリは含めない．"""
    return {full_samples(p): p for p in Path(ck).glob("full_*.pt") if p.is_file()}


def is_milestone(samples: int, interval: int, every: int | None) -> bool:
    """``samples`` が k·``every``（k ≥ 1）を初めて超えた（または等しい）保存か．保存の間隔は ``interval`` サンプル．"""
    if not every:
        return False
    return samples // every != max(samples - interval, 0) // every


def plan_fulls(samples: Iterable[int], interval: int, keep: int, final: int,
               every: int | None) -> tuple[list[int], list[int]]:
    """消すものと，逃がしてよいもの（残すもののうち，新しい ``keep`` 個と最終を除いたもの）のサンプル数を古い順に返す．"""
    old = sorted(samples)[:-keep]  # keep が 0 なら何も消さない（今までと同じ）
    remove = [s for s in old if s != final and not is_milestone(s, interval, every)]
    offload = [s for s in old if s != final and is_milestone(s, interval, every)]
    return remove, offload


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / GB


class Offloader:
    """ファイルを ``dest`` へ背景のスレッド 1 本で順に移す．

    ``<名前>.pt.part`` に書いて fsync し，大きさを確かめてから ``<名前>.pt`` に rename し，その後にだけ元を消す．
    失敗したら元を残してログに書く．スレッドは daemon なので，学習が途中で殺されても ``.part`` が残るだけで元は消えない．
    """

    def __init__(self, dest: Path, log: Callable[[str], None] | None = None):
        self.dest = Path(dest)
        self.log = log or (lambda m: print(m, flush=True))
        self._q: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._pending: set[Path] = set()
        self._lock = threading.Lock()

    def submit(self, path: Path) -> bool:
        """``path`` を移す予約をする．すでに予約していれば何もしない（False）．"""
        path = Path(path)
        with self._lock:
            if path in self._pending:
                return False
            self._pending.add(path)
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._work, name="ckpt-offload", daemon=True)
            self._thread.start()
        self._q.put(path)
        return True

    def close(self) -> None:
        """予約したものをすべて移し終えるまで待つ．"""
        if self._thread is None:
            return
        self._q.put(None)
        self._thread.join()
        self._thread = None

    def _work(self) -> None:
        while True:
            src = self._q.get()
            if src is None:
                return
            try:
                self._move(src)
            except Exception as e:  # noqa: BLE001  学習は止めない
                self.log(f"チェックポイントを逃がせなかった（ローカルに残す）: {src}: {type(e).__name__}: {e}")
            finally:
                with self._lock:
                    self._pending.discard(src)

    def _move(self, src: Path) -> None:
        if not src.is_file():
            return
        t0 = time.perf_counter()
        self.dest.mkdir(parents=True, exist_ok=True)
        dst = self.dest / src.name
        part = dst.with_name(dst.name + ".part")
        size = src.stat().st_size
        try:
            with open(src, "rb") as fi, open(part, "wb") as fo:
                shutil.copyfileobj(fi, fo, _CHUNK)
                fo.flush()
                os.fsync(fo.fileno())
            got = part.stat().st_size
            if got != size:
                raise OSError(f"写しの大きさが違う（{got} != {size} バイト）")
            os.replace(part, dst)
        except BaseException:
            part.unlink(missing_ok=True)
            raise
        try:
            fd = os.open(self.dest, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError:
            pass  # ディレクトリの fsync ができない file system もある
        src.unlink()
        self.log(f"チェックポイントを逃がした: {src} → {dst}（{size / GB:.2f} GB，{time.perf_counter() - t0:.0f} 秒）")
