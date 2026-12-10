"""``run`` の進捗（スライド・取得バイト・タイル）: ``MILESTONE`` の行と ``logs/progress.json``．"""

from __future__ import annotations

import threading
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pathssl.data.core.files import atomic_write_json
from pathssl.data.core.log import get_logger
from pathssl.data.core.progress import Progress

_log = get_logger("run")


class RunProgress:
    """スライド・取得バイト・タイルの進捗．``MILESTONE`` の行と ``logs/progress.json`` を出す（スレッドから呼んでよい）．

    割合は「対象のスライドのうち，タイル化が済んだか除外が決まったもの」．再開したときは，その前に済んでいた分を含める．
    """

    def __init__(
        self,
        path: Path | None,
        *,
        mode: str,
        total_slides: int,
        start_done: int,
        total_bytes: int,
        prior_bytes: int,
        n_batches: int,
        batches_done: int,
        milestones: Sequence[int],
        log=None,
        write_every_s: float = 5.0,
        clock=time.monotonic,
    ) -> None:
        self.path = path
        self.mode = mode
        self.slides = Progress(total_slides, label="スライド", milestones=milestones, log=log or _log, start_done=start_done, log_every_s=60.0, clock=clock)
        self.total_bytes = int(total_bytes)
        self.prior_bytes = int(prior_bytes)
        self.n_batches = n_batches
        self.batches_done = batches_done
        self.stage = ""
        self.current_batch: int | None = None
        self.download_batch: int | None = None
        self.dl_bytes = 0
        self.tiles = 0
        self.tile_seconds = 0.0
        self.excluded: Counter[str] = Counter()
        self.write_every_s = write_every_s
        self._clock = clock
        self._t0 = clock()
        self._last_write = float("-inf")
        self._lock = threading.Lock()

    def download_chunk(self, n: int) -> None:
        with self._lock:
            self.dl_bytes += n
        self.write()

    def slide_done(self, *, n_tiles: int = 0, tile_seconds: float = 0.0, reason: str = "") -> None:
        with self._lock:
            self.tiles += n_tiles
            self.tile_seconds += tile_seconds
            if reason:
                self.excluded[reason] += 1
        self.slides.advance(1, failed=bool(reason))
        self.write()

    def set_stage(self, stage: str, batch: int | None = None) -> None:
        """タイル化・シャード・後始末（メインのスレッド）の段階．"""
        with self._lock:
            self.stage = stage
            self.current_batch = batch
        self.write(force=True)

    def set_download(self, batch: int | None) -> None:
        """取得（先読みのスレッド）が今取っているバッチ．"""
        with self._lock:
            self.download_batch = batch
        self.write(force=True)

    def batch_finished(self) -> None:
        with self._lock:
            self.batches_done += 1
        self.write(force=True)

    def snapshot(self) -> dict[str, Any]:
        elapsed = max(self._clock() - self._t0, 1e-9)
        with self._lock:
            dl = self.dl_bytes
            tiles, tile_s = self.tiles, self.tile_seconds
            excluded = dict(self.excluded)
        s = self.slides.snapshot()
        done_bytes = self.prior_bytes + dl
        brate = dl / elapsed
        remaining = max(self.total_bytes - done_bytes, 0)
        dl_eta = 0.0 if remaining == 0 else (remaining / brate if brate > 0 else None)
        etas = [e for e in (dl_eta, s["eta_s"]) if e is not None]
        return {
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "mode": self.mode,
            "elapsed_s": round(elapsed, 1),
            "batches": {
                "total": self.n_batches, "done": self.batches_done, "stage": self.stage, "current": self.current_batch,
                "downloading": self.download_batch,
            },
            "slides": {
                "total": s["total"], "done": s["done"], "failed": s["failed"], "fraction": round(s["fraction"], 4),
                "rate_per_s": s["rate_per_s"], "eta_s": s["eta_s"],
            },
            "download": {
                "bytes_done": done_bytes, "bytes_total": self.total_bytes, "bytes_this_run": dl, "bytes_per_s": round(brate, 1),
                "eta_s": None if dl_eta is None else round(dl_eta, 1),
            },
            "tiles": {"written_this_run": tiles, "per_worker_s": round(tiles / tile_s, 2) if tile_s else None},
            "excluded_this_run": excluded,
            "eta_s": round(max(etas), 1) if etas else None,
        }

    def write(self, force: bool = False) -> None:
        if self.path is None:
            return
        now = self._clock()
        if not force and now - self._last_write < self.write_every_s:
            return
        self._last_write = now
        atomic_write_json(self.path, self.snapshot())

    def finish(self) -> dict[str, Any]:
        self.slides.finish()
        self.write(force=True)
        return self.snapshot()
