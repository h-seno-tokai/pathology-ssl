"""プロセスプール（spawn）の試験で使う仕事．ワーカーが読み込むので，標準ライブラリだけを import する．"""

from __future__ import annotations

import ctypes
import fcntl
import os
import time


def pdeathsig(_job) -> int:
    """このプロセスの親が死んだときに受ける信号の番号（``PR_GET_PDEATHSIG``）．"""
    value = ctypes.c_int(0)
    ctypes.CDLL("libc.so.6").prctl(2, ctypes.byref(value), 0, 0, 0)
    return value.value


def holds_shared_lock(path: str) -> bool:
    """このワーカーが ``path`` の共有ロックを持っているか（別の記述子で排他ロックを試して，取れなければ持っている）．"""
    fd = os.open(path, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return False
    except BlockingIOError:
        return True
    finally:
        os.close(fd)


def sleep_and_return(arg) -> int:
    seconds, value = arg
    time.sleep(seconds)
    return value


def sleep_then_crash_or_return(arg) -> int:
    """``arg = (秒, 値, 落ちるか)``．秒だけ待って，落ちる（``os._exit``）か値を返す．"""
    seconds, value, crash = arg
    time.sleep(seconds)
    if crash:
        os._exit(1)
    return value


def record_pid_and_sleep(arg) -> int:
    """``arg = (記録先のディレクトリ，秒)``．自分の PID を記録して，秒だけ待つ．"""
    directory, seconds = arg
    with open(os.path.join(directory, f"worker-{os.getpid()}"), "w"):
        pass
    time.sleep(seconds)
    return 0


class FakeTile:
    """``pathssl.data.tiles.render.tile_slide`` の代わり（ワーカーで動く．pickle できるようにクラスにしてある）．

    スライドの印（``state_path``）を書いて結果を返し，開始と終了の時刻を ``record_dir`` に残す．
    ``crash_ids`` のスライドはワーカーを異常終了させ，``hang_ids`` のスライドはいつまでも止まっている．
    """

    def __init__(self, record_dir: str, *, crash_ids=(), hang_ids=(), seconds: float = 1.0) -> None:
        self.record_dir = record_dir
        self.crash_ids = set(crash_ids)
        self.hang_ids = set(hang_ids)
        self.seconds = seconds

    def __call__(self, job):
        from pathssl.data.core.layout import write_mark

        stamp = os.path.join(self.record_dir, f"{job.slide_id}.{os.getpid()}.{time.monotonic_ns()}")
        with open(stamp + ".start", "w") as fh:
            fh.write(repr(time.time()))
        if job.slide_id in self.crash_ids:
            os._exit(1)
        if job.slide_id in self.hang_ids:
            time.sleep(3600)
        time.sleep(self.seconds)
        res = {
            "slide_id": job.slide_id, "slide_barcode": job.slide_barcode, "batch": job.batch, "status": "tiled", "reason": "", "error": "",
            "n_planned": {}, "n_written": {}, "n_failed": {}, "n_tiles": 0, "seconds": {"tile": 0.0, "total": 0.0}, "align": {"iou": 1.0},
        }
        write_mark(job.state_path, res)
        with open(stamp + ".end", "w") as fh:
            fh.write(repr(time.time()))
        return res
