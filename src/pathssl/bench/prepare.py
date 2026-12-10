"""手順 1: 症例の表とタイルの選択．

- 症例: ラベルの表のすべての症例．マスクの記録がない，マスクの大きさが式の予想と合わない（座標が確かでない）症例は除いて記録する．
- 症例の分類: タイルの候補が ``tiles`` 枚に満たない症例を除いた後，クラスをそろえて選び（``balanced_selection``），5 つに分ける．
  タイルは候補から ``select_indices("tile20-v1", 症例 ID, "t20", 番号, tiles)`` で選ぶ．
- 数の回帰: 除く症例の一覧（``paths.exclude``）にない症例を，症例の分類とは別に 5 つに分ける．
- 出力（``paths.work``）: ``cases.parquet``（症例ごとの値，除いた理由，選んだか，2 つの課題の分割），
  ``tiles20.parquet``（選んだタイルの症例 ID，番号（0 から），候補の番号，左上の位置）．
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from pathssl.bench import cases as C
from pathssl.bench import grid as G


def _one_case(args: tuple[str, Path, int]) -> dict:
    case_id, record_path, n_tiles = args
    row: dict = {"case_id": case_id}
    if not record_path.is_file():
        row["excluded"] = "no_record"
        return row
    rec = C.read_record(record_path)
    scale, exact = G.mask_scale(rec.w0, rec.h0, rec.mpp0, rec.mask_mpp, rec.mask_size)
    row.update(mpp0=rec.mpp0, w0=rec.w0, h0=rec.h0, mpp_x=rec.mpp_x, scan_group=C.scan_group(rec.mpp_x, rec.scan_date),
               mask_exact=exact, mask_scale=scale)
    if not exact:
        row["excluded"] = "mask_not_exact"
        return row
    mask = G.load_mask(rec.mask_file)
    row["tissue_mm2"] = G.tissue_area_mm2(mask, rec.mask_mpp)
    cands = G.tile_candidates(mask, rec.w0, rec.h0, scale)
    row["n_tile_cand"] = len(cands)
    if len(cands) >= n_tiles:
        idx = G.choose(cands, case_id, n_tiles, G.TILE_SALT, G.TILE_CODE)
        row["tiles"] = (idx, cands.x[idx], cands.y[idx])
    return row


def build_cases(labels: pd.Series, records_dir: Path, n_tiles: int = 100, subgroups: pd.Series | None = None,
                exclude: set[str] = frozenset(), workers: int = 8) -> tuple[pd.DataFrame, pd.DataFrame]:
    ids = sorted(labels.index)
    jobs = [(cid, Path(records_dir) / f"{cid}.json", n_tiles) for cid in ids]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            rows = list(pool.map(_one_case, jobs, chunksize=4))
    else:
        rows = [_one_case(j) for j in jobs]
    tiles = []
    for r in rows:
        t = r.pop("tiles", None)
        if t is not None:
            idx, x, y = t
            tiles.append(pd.DataFrame({"case_id": r["case_id"], "tile": np.arange(len(idx)), "cand": idx, "x": x, "y": y}))
    df = pd.DataFrame(rows)
    df.insert(1, "label", labels.reindex(df.case_id).to_numpy())
    if subgroups is not None:
        df.insert(2, "subgroup", subgroups.reindex(df.case_id).to_numpy())
    for col in ("excluded", "n_tile_cand"):
        if col not in df:
            df[col] = None
    df["excluded"] = df["excluded"].fillna("")
    ok = df.excluded.eq("").to_numpy()

    # 症例の分類
    eligible = ok & (df.n_tile_cand.fillna(0).to_numpy() >= n_tiles)
    df["cls_selected"] = C.balanced_selection(df.case_id.tolist(), df.label.astype(str).tolist(), eligible)
    df["cls_fold"] = 0
    sel = df.cls_selected.to_numpy()
    df.loc[sel, "cls_fold"] = C.assign_folds(df.case_id[sel].tolist(), df.label[sel].astype(str).tolist())

    # 数の回帰
    df["in_exclude_list"] = df.case_id.isin(exclude)
    use = ok & ~df.in_exclude_list.to_numpy()
    df["cnt_fold"] = 0
    df.loc[use, "cnt_fold"] = C.assign_folds(df.case_id[use].tolist(), df.label[use].astype(str).tolist())

    tiles_df = pd.concat(tiles, ignore_index=True) if tiles else pd.DataFrame(columns=["case_id", "tile", "cand", "x", "y"])
    tiles_df = tiles_df[tiles_df.case_id.isin(df.case_id[sel])].reset_index(drop=True)
    return df, tiles_df
