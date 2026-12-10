"""マスクからの候補の計算と選択．

- タイル（症例の分類）: 左上が (448i, 448j)（レベル 0 の画素）でスライドに収まるマス．マスクの上の足跡
  （``pathssl.data.tiles.grid.footprint``．事前学習のタイルと同じ丸め方）の画素がすべて値 1 のものを候補とする．
  マスクの外の画素は値 1 でないとみなす．
- 領域（数の回帰）: 左上が (224i, 224j) で，周りを含めた [x-32, x+256) × [y-32, y+256) がスライドに収まるマス．
  その 288×288 の足跡の画素がすべて値 1 で，足跡がかかる 960×960 のマス（左上 (960c, 960r)）がすべて「許されたマス」
  であるものを候補とする．許されたマスは，マスクとは別の方法（例: サムネイルの二値化）で組織を含むと判定したマスで，
  2 つの判定がともに組織とする所だけから領域を取るために使う．与えないときは，この条件を課さない．
- 番号: 候補に，格子の行の順（y の昇順，同じ y では x の昇順）で 0 から番号を付ける．
- 選択: ``select_indices(ソルト, 症例 ID, コード, 番号, 枚数)``（キーの小さい順に取る決定的な乱数）．
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pathssl.data.masks import geometry
from pathssl.data.tiles.allocate import select_indices
from pathssl.data.tiles.grid import Grid, footprint, grid_counts, grid_positions

TILE_L0 = 448
REGION_L0 = 224
REGION_PAD = 32
CELL_L0 = 960

TILE_SALT, TILE_CODE = "tile20-v1", "t20"
REGION_SALT, REGION_CODE = "region40-v1", "r40"


def load_mask(path: Path) -> np.ndarray:
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None  # マスクは大きい（1 µm/px でスライド全体）
    with Image.open(path) as im:
        return np.asarray(im.convert("L") if im.mode not in ("L", "P") else im, dtype=np.uint8)


def tissue_area_mm2(mask: np.ndarray, mask_mpp: float) -> float:
    return float((mask == geometry.TISSUE).sum()) * mask_mpp ** 2 / 1e6


@dataclass(frozen=True)
class Candidates:
    """候補の左上（レベル 0）．番号 i の候補は ``(x[i], y[i])``．"""

    x: np.ndarray
    y: np.ndarray

    def __len__(self) -> int:
        return len(self.x)


def _all_tissue(mask: np.ndarray, xs: np.ndarray, ys: np.ndarray, start_dx: int, side: int, scale: float) -> np.ndarray:
    """左上 (xs + start_dx, ys + start_dx) で一辺 side の足跡がすべて値 1 か（[len(ys), len(xs)] の真偽）．"""
    xa, xb = footprint(xs + start_dx, float(side), scale)
    ya, yb = footprint(ys + start_dx, float(side), scale)
    g = Grid("c", 0.0, float(side), xs, ys, xa, xb, ya, yb)
    h, w = mask.shape
    counts, _ = grid_counts(lambda a, b: mask[a:b], w, h, [g])
    tissue = counts["c"][0].astype(np.int64)
    area = g.area()
    return (area > 0) & (tissue == area)


def tile_candidates(mask: np.ndarray, w0: int, h0: int, scale: float) -> Candidates:
    xs, ys = grid_positions(w0, float(TILE_L0)), grid_positions(h0, float(TILE_L0))
    if len(xs) == 0 or len(ys) == 0:
        return Candidates(np.zeros(0, np.int64), np.zeros(0, np.int64))
    ok = _all_tissue(mask, xs, ys, 0, TILE_L0, scale)
    j, i = np.nonzero(ok)  # 行の順
    return Candidates(xs[i], ys[j])


def _region_positions(extent: int) -> np.ndarray:
    x = np.arange(0, extent + 1, REGION_L0, dtype=np.int64)
    return x[(x - REGION_PAD >= 0) & (x + REGION_L0 + REGION_PAD <= extent)]


def allowed_grid(cells: Iterable[tuple[int, int]]) -> np.ndarray:
    """許されたマス (行, 列) の一覧から，真偽の配列 [行, 列]．"""
    rc = np.asarray(list(cells), dtype=np.int64).reshape(-1, 2)
    if len(rc) == 0:
        return np.zeros((0, 0), dtype=bool)
    a = np.zeros((rc[:, 0].max() + 1, rc[:, 1].max() + 1), dtype=bool)
    a[rc[:, 0], rc[:, 1]] = True
    return a


def _cells_all_allowed(allowed: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """領域の足跡がかかるマスがすべて許されているか（[len(ys), len(xs)]）．"""
    c0, c1 = (xs - REGION_PAD) // CELL_L0, (xs + REGION_L0 + REGION_PAD - 1) // CELL_L0
    r0, r1 = (ys - REGION_PAD) // CELL_L0, (ys + REGION_L0 + REGION_PAD - 1) // CELL_L0
    nr, nc = allowed.shape
    pad = np.zeros((max(nr, int(r1.max(initial=0)) + 1) + 1, max(nc, int(c1.max(initial=0)) + 1) + 1), dtype=np.int64)
    pad[1:nr + 1, 1:nc + 1] = allowed
    s = pad.cumsum(0).cumsum(1)

    # [r0, r1] × [c0, c1] の許されたマスの数（累積和の差）
    inside = s[np.ix_(r1 + 1, c1 + 1)] - s[np.ix_(r0, c1 + 1)] - s[np.ix_(r1 + 1, c0)] + s[np.ix_(r0, c0)]
    return inside == np.outer(r1 - r0 + 1, c1 - c0 + 1)


def region_candidates(mask: np.ndarray, w0: int, h0: int, scale: float, allowed: np.ndarray | None = None) -> Candidates:
    xs, ys = _region_positions(w0), _region_positions(h0)
    if len(xs) == 0 or len(ys) == 0:
        return Candidates(np.zeros(0, np.int64), np.zeros(0, np.int64))
    side = REGION_L0 + 2 * REGION_PAD
    ok = _all_tissue(mask, xs, ys, -REGION_PAD, side, scale)
    if allowed is not None:
        ok &= _cells_all_allowed(allowed, xs, ys)
    j, i = np.nonzero(ok)
    return Candidates(xs[i], ys[j])


def choose(cands: Candidates, case_id: str, k: int, salt: str, code: str) -> np.ndarray:
    """候補から k 個の番号を選ぶ（番号の昇順）．候補が k に満たなければすべて．"""
    return select_indices(salt, case_id, code, np.arange(len(cands), dtype=np.int64), k)


def mask_scale(w0: int, h0: int, mpp0: float, mask_mpp: float, mask_size: tuple[int, int]) -> tuple[float, bool]:
    """レベル 0 → マスクの倍率と，マスクの大きさが式の予想と一致したか．"""
    g = geometry.mask_geometry(w0, h0, mpp0, mask_mpp, actual_size=mask_size)
    return g.scale, bool(g.exact)
