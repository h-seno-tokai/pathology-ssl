"""スライドを順にローカルの置き場に写しながら処理する．

元の置き場のスライドを処理より数枚先まで非同期に写し（``ahead`` 枚まで，``workers`` 本で並行），写したものを入力の順に渡す．
渡したスライドは，呼んだ側が処理を終えて次を求めた時点で消す．すべてのスライドを一度に置き場に写すことはしない．
"""

from __future__ import annotations

import shutil
from collections import deque
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Staged:
    case_id: str
    path: Path | None  # 写せなかったら None
    error: str = ""


def _copy(case_id: str, src: Path, dst_dir: Path) -> Staged:
    dst = dst_dir / src.name
    tmp = dst.with_name(dst.name + ".part")
    try:
        shutil.copyfile(src, tmp)
        tmp.replace(dst)
        return Staged(case_id, dst)
    except OSError as e:
        tmp.unlink(missing_ok=True)
        return Staged(case_id, None, f"{type(e).__name__}: {e}")


def staged(items: Sequence[tuple[str, Path]], stage_dir: Path, ahead: int = 4, workers: int = 2,
           keep: bool = False) -> Iterator[Staged]:
    """``(症例 ID, 元のパス)`` の列を順に写して渡す．渡したものは次を求めたときに消す（``keep`` なら残す）．"""
    stage_dir = Path(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    queue: deque[Future] = deque()
    it = iter(items)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        def fill():
            while len(queue) < max(1, ahead):
                try:
                    cid, src = next(it)
                except StopIteration:
                    return
                queue.append(pool.submit(_copy, cid, Path(src), stage_dir))

        fill()
        while queue:
            item = queue.popleft().result()
            fill()
            try:
                yield item
            finally:
                if item.path is not None and not keep:
                    item.path.unlink(missing_ok=True)
