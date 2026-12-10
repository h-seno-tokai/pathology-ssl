"""スライドの指定: ``--slides`` のファイルの読み込みと，``slides.parquet`` からの選択（gdc-download の既定の対象を含む）．"""

from __future__ import annotations

import csv
import io
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from pathssl.data.core.layout import RunLayout, read_json

# --slides の CSV で，スライドを指す列（先のものを優先）
_LIST_COLUMNS = ("slide_id", "slide_barcode", "barcode")


def pending_gdc_slides(layout: RunLayout, slides: pd.DataFrame, *, only: list[str] | None = None) -> pd.DataFrame:
    """取るべきスライド（取得元が gdc の対象で，まだ処理が済んでいないもの）．"""
    df = slides[slides["included"].astype(bool) & (slides["source"] == "gdc")]
    if only:
        df = df[df["slide_id"].isin(only)]
    keep = []
    for sid in df["slide_id"]:
        mark = read_json(layout.slide_state(sid))
        keep.append(not (mark and mark.get("status") in ("tiled", "excluded")))
    # 空のリストをそのまま渡すと列の選択になるので，行の真偽の Series にする（対象が 0 枚のとき）
    return df[pd.Series(keep, index=df.index, dtype=bool)].sort_values("slide_id", kind="stable").reset_index(drop=True)


def read_slide_list(path: str | Path) -> list[str]:
    """``--slides`` のファイルから，スライドの指定（バーコードか slide_id）を順に読む（重複は最初のものだけ）．

    1 行目に ``slide_id``・``slide_barcode``・``barcode`` のいずれかがあれば CSV として，その列を読む（複数あれば先の名前を優先）．
    なければ 1 行に 1 つ（CSV なら先頭の列）．空行と ``#`` で始まる行は飛ばす．
    """
    text = Path(path).read_text(encoding="utf-8-sig")
    rows = [r for r in csv.reader(io.StringIO(text)) if r and any(c.strip() for c in r) and not r[0].lstrip().startswith("#")]
    if not rows:
        return []
    header = [c.strip().lower() for c in rows[0]]
    col = 0
    for name in _LIST_COLUMNS:
        if name in header:
            col = header.index(name)
            rows = rows[1:]
            break
    out: list[str] = []
    seen: set[str] = set()
    for r in rows:
        tok = r[col].strip() if col < len(r) else ""
        if tok and tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def select_listed_slides(slides: pd.DataFrame, tokens: Sequence[str]) -> pd.DataFrame:
    """``tokens``（バーコードか slide_id）に当たる行を，``tokens`` の順に返す．一覧にないものがあれば，何も取らずに止める．"""
    ids = set(slides["slide_id"])
    by_barcode = dict(zip(slides["slide_barcode"], slides["slide_id"], strict=True))
    order: list[str] = []
    unknown: list[str] = []
    for tok in tokens:
        sid = tok if tok in ids else by_barcode.get(tok)
        if sid is None:
            unknown.append(tok)
        elif sid not in order:
            order.append(sid)
    if unknown:
        raise SystemExit(f"--slides のスライド {len(unknown)} 枚が slides.parquet にない: {', '.join(unknown[:5])}{' ...' if len(unknown) > 5 else ''}")
    return slides.set_index("slide_id", drop=False).loc[order].reset_index(drop=True)
