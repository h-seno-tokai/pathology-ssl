"""件数とバイト数の進捗（ログ・マイルストーン・進捗 JSON）と，表示用のバイト数・時間の整形．"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pathssl.data.core.files import atomic_write_json
from pathssl.data.core.log import get_logger


# --------------------------------------------------------------------------- 表示用


def human_bytes(n: float) -> str:
    """バイト数を 1000 進で読みやすくする（GB，TB はデータ量の感覚に合わせた十進）．"""
    x = float(n)
    for unit in ("B", "kB", "MB", "GB", "TB"):
        if abs(x) < 1000 or unit == "TB":
            return f"{x:.0f} {unit}" if unit == "B" else f"{x:.2f} {unit}"
        x /= 1000
    raise AssertionError("unreachable")


def human_duration(seconds: float) -> str:
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m{sec:02d}s"
    if m:
        return f"{m}m{sec:02d}s"
    return f"{sec}s"


# --------------------------------------------------------------------------- 進捗


class Progress:
    """件数とバイト数の進捗．ログへの定期出力，マイルストーン（``MILESTONE 25%`` など），進捗 JSON の書き出しをまとめる．

    スレッドから呼んでよい．JSON は ``write_every_s`` 秒より短い間隔では書き直さない（``finish`` では必ず書く）．
    ``start_done`` は，この実行の前に済んでいた件数（再開したとき）．割合はそれを含めて数え，速度と残り時間は含めずに求める．
    その件数で既に超えているマイルストーンは出し直さない．
    """

    def __init__(
        self,
        total: int,
        *,
        label: str,
        total_bytes: int | None = None,
        path: str | os.PathLike | None = None,
        milestones: Sequence[int] = (),
        log: logging.Logger | None = None,
        log_every_s: float = 30.0,
        write_every_s: float = 5.0,
        start_done: int = 0,
        clock=time.monotonic,
    ) -> None:
        self.total = int(total)
        self.label = label
        self.total_bytes = total_bytes
        self.path = Path(path) if path is not None else None
        self.milestones = sorted(int(m) for m in milestones)
        self.log = log or get_logger("progress")
        self.log_every_s = log_every_s
        self.write_every_s = write_every_s
        self._clock = clock
        self._lock = threading.Lock()
        self._t0 = clock()
        self._last_log = self._t0
        self._last_write = float("-inf")
        self.start_done = int(start_done)
        self._reached: set[int] = set()
        if self.total and self.start_done:
            self._reached = {m for m in self.milestones if self.start_done / self.total * 100 >= m}
        self.done = self.start_done
        self.bytes_done = 0
        self.failed = 0

    def snapshot(self) -> dict[str, Any]:
        elapsed = max(self._clock() - self._t0, 1e-9)
        rate = (self.done - self.start_done) / elapsed
        brate = self.bytes_done / elapsed
        remaining = max(self.total - self.done, 0)
        eta = 0.0 if remaining == 0 else (remaining / rate if rate > 0 else None)
        if self.total_bytes and brate > 0:
            eta = max(self.total_bytes - self.bytes_done, 0) / brate
        return {
            "label": self.label,
            "done": self.done,
            "failed": self.failed,
            "total": self.total,
            "fraction": (self.done / self.total) if self.total else 1.0,
            "bytes_done": self.bytes_done,
            "bytes_total": self.total_bytes,
            "elapsed_s": round(elapsed, 1),
            "rate_per_s": round(rate, 4),
            "bytes_per_s": round(brate, 1),
            "eta_s": None if eta is None else round(eta, 1),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }

    def advance(self, n: int = 1, nbytes: int = 0, *, failed: bool = False) -> None:
        with self._lock:
            self.done += n
            self.bytes_done += nbytes
            if failed:
                self.failed += n
            now = self._clock()
            frac = (self.done / self.total) if self.total else 1.0
            for m in self.milestones:
                if m not in self._reached and frac * 100 >= m:
                    self._reached.add(m)
                    self.log.info("MILESTONE %d%% (%s %d/%d)", m, self.label, self.done, self.total)
            if now - self._last_log >= self.log_every_s:
                self._last_log = now
                self.log.info("%s", self.format_line())
            if self.path is not None and now - self._last_write >= self.write_every_s:
                self._last_write = now
                atomic_write_json(self.path, self.snapshot())

    def format_line(self) -> str:
        s = self.snapshot()
        parts = [f"{self.label}: {s['done']}/{s['total']}（{s['fraction']:.1%}）"]
        if self.total_bytes:
            parts.append(f"{human_bytes(s['bytes_done'])}/{human_bytes(self.total_bytes)}，{human_bytes(s['bytes_per_s'])}/s")
        parts.append(f"{s['rate_per_s']:.2f}/s")
        if s["failed"]:
            parts.append(f"失敗 {s['failed']}")
        if s["eta_s"] is not None:
            parts.append(f"残り {human_duration(s['eta_s'])}")
        return "，".join(parts)

    def finish(self) -> dict[str, Any]:
        with self._lock:
            snap = self.snapshot()
            self.log.info("%s（経過 %s）", self.format_line(), human_duration(snap["elapsed_s"]))
            if self.path is not None:
                atomic_write_json(self.path, snap)
            return snap
