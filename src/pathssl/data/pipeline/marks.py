"""スライド・バッチの印（``state/``）の読み取りと，除外理由の分類（取り直せば直るかもしれないか），エラー文に混ざるこの計算機のパスの置き換え．"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from pathssl.data.core.config import Workspace
from pathssl.data.core.layout import RunLayout, read_json
from pathssl.data.tiles import render

DOWNLOAD_FAILED = "download_failed"
# 取り直せば直るかもしれない除外
RETRYABLE_REASONS = frozenset({DOWNLOAD_FAILED, render.OPEN_FAILED, render.TILE_FAILED, render.TILE_CRASHED, render.TILE_TIMEOUT})
FINAL_STATUSES = ("tiled", "excluded")


def stage_done(layout: RunLayout, batch: int, stage: str) -> bool:
    return read_json(layout.batch_mark(batch, stage)) is not None


def mark_logged(e: BaseException) -> None:
    """この例外はログに記録した，という印を付ける（主のスレッドで送出し直したときに，同じ失敗を二重に記録しない）．"""
    try:
        e._pathssl_logged = True  # type: ignore[attr-defined]
    except AttributeError:
        pass


def already_logged(e: BaseException) -> bool:
    return bool(getattr(e, "_pathssl_logged", False) or getattr(e.__cause__, "_pathssl_logged", False))


def redaction_pairs(ws: Workspace, layout: RunLayout) -> list[tuple[str, str]]:
    """実行時のエラー文に混ざる，この計算機のパスの置き換え（スライドの表と報告に載せる前に使う）．

    マスクの置き場は作業ディレクトリの中にありうるので，先に置き換える（``<masks-dir>``，次に ``<work-dir>``．試験運転の出力は
    ``<work-dir>/pilot`` の下になる）．
    """
    pairs = [(str(ws.masks_dir).rstrip("/"), "<masks-dir>"), (str(layout.base).rstrip("/"), "<work-dir>")]
    return [(p, r) for p, r in pairs if len(p) > 1]


def redact_paths(text: str, pairs: Sequence[tuple[str, str]]) -> str:
    """``text`` の中の ``pairs``（パス，置き換え）のパスを置き換える．

    パスの直後が名前の続き（``work2``，``work-old``，``work.bak``）なら別のパスなので置き換えない．文末の「.」は名前の続きではない．
    """
    for path, placeholder in pairs:
        text = re.sub(re.escape(path) + r"(?![\w\-]|\.\w)", placeholder, text)
    return text


def slide_mark(layout: RunLayout, slide_id: str) -> dict[str, Any] | None:
    mark = read_json(layout.slide_state(slide_id))
    return mark if mark and mark.get("status") in FINAL_STATUSES else None
