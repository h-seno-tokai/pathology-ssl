"""原子的な書き込み（一時ファイルに書いてから置き換える）と，追記専用の JSON Lines キャッシュ．"""

from __future__ import annotations

import contextlib
import json
import os
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any


# --------------------------------------------------------------------------- 原子的な書き込み


@contextlib.contextmanager
def atomic_path(path: str | os.PathLike) -> Iterator[Path]:
    """一時ファイルのパスを渡し，ブロックが正常終了したら ``path`` へ置き換える．

    途中で止まっても ``path`` には完成したファイルか何もない状態しか現れない．
    一時ファイルは ``.<名前>.part-<pid>`` で，拡張子では拾われない．
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.part-{os.getpid()}-{threading.get_ident()}")
    try:
        yield tmp
        fd = os.open(tmp, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def atomic_write_bytes(path: str | os.PathLike, data: bytes) -> None:
    with atomic_path(path) as tmp:
        tmp.write_bytes(data)


def atomic_write_text(path: str | os.PathLike, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: str | os.PathLike, obj: Any, *, indent: int | None = 2) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=indent, sort_keys=True) + "\n")


def atomic_write_parquet(df, path: str | os.PathLike) -> None:
    """DataFrame を Parquet（zstd）として原子的に書く．"""
    with atomic_path(path) as tmp:
        df.to_parquet(tmp, index=False, compression="zstd")


# --------------------------------------------------------------------------- JSON Lines キャッシュ


class JsonlCache:
    """追記専用の JSON Lines キャッシュ．同じキーは後に書いた行が勝つ．

    途中終了で壊れた行は読み飛ばし，書き足すときは必ず行頭から始める．スレッドから呼んでよい．
    """

    def __init__(self, path: str | os.PathLike, key: str = "file_id") -> None:
        self.path = Path(path)
        self.key = key
        self._lock = threading.Lock()
        self._fh = None

    def load(self) -> dict[str, dict]:
        records: dict[str, dict] = {}
        if not self.path.exists():
            return records
        with open(self.path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(rec, dict) and self.key in rec:
                    records[rec[self.key]] = rec
        return records

    def _open(self):
        if self._fh is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            needs_newline = False
            if self.path.exists() and self.path.stat().st_size > 0:
                with open(self.path, "rb") as fh:
                    fh.seek(-1, os.SEEK_END)
                    needs_newline = fh.read(1) != b"\n"
            self._fh = open(self.path, "a", encoding="utf-8")
            if needs_newline:
                self._fh.write("\n")
        return self._fh

    def append(self, record: dict) -> None:
        line = json.dumps(record, ensure_ascii=False, sort_keys=True)
        with self._lock:
            fh = self._open()
            fh.write(line + "\n")
            fh.flush()

    def close(self) -> None:
        with self._lock:
            if self._fh is not None:
                self._fh.flush()
                with contextlib.suppress(OSError):
                    os.fsync(self._fh.fileno())
                self._fh.close()
                self._fh = None

    def __enter__(self) -> JsonlCache:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
