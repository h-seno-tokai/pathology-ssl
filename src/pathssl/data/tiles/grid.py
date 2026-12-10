"""候補タイルの格子: スライドを目標 MPP の正方形で敷く位置と，マスクの座標に写した足跡，足跡ごとの組織・アーチファクトの画素数の数え上げ．"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from pathssl.data.masks import geometry


# --------------------------------------------------------------------------- 候補の格子


def target_available(mpp0: float, target: float, tolerance: float) -> bool:
    """拡大なしで作れるか．``mpp0 <= target * tolerance``（目標より細かい，または少しだけ粗い）．"""
    return mpp0 <= target * tolerance


def tile_side_l0(tile: int, target: float, mpp0: float) -> float:
    """タイルの一辺（レベル 0 の px，実数）．"""
    return tile * target / mpp0


def grid_positions(extent: int, side: float) -> np.ndarray:
    """``x_i = round(i * side)``（i = 0, 1, ...）のうち ``x_i + side <= extent`` を満たすもの（int64）．丸めは偶数丸め（Python の round と同じ）．"""
    if not side > 0 or extent < side:
        return np.zeros(0, dtype=np.int64)
    n = int(extent // side) + 2
    x = np.rint(np.arange(n) * side)
    ok = x + side <= extent
    k = len(ok) if ok.all() else int(np.argmin(ok))
    return x[:k].astype(np.int64)


def footprint(pos: np.ndarray, side: float, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """レベル 0 の位置 ``pos`` から始まる一辺 ``side`` の候補を，マスクの座標 ``[round(x*scale), round((x+side)*scale))`` に写す．"""
    a = np.rint(pos * scale).astype(np.int64)
    b = np.rint((pos + side) * scale).astype(np.int64)
    return a, b


@dataclass(frozen=True)
class Grid:
    """1 枚のスライドの 1 つの目標 MPP の候補の格子．``xs`` ``ys`` はレベル 0 の左上，``xa..yb`` はマスクの座標の足跡（はみ出しも含む）．"""

    code: str
    target: float
    side0: float
    xs: np.ndarray
    ys: np.ndarray
    xa: np.ndarray
    xb: np.ndarray
    ya: np.ndarray
    yb: np.ndarray

    @property
    def n_x(self) -> int:
        return len(self.xs)

    @property
    def n_y(self) -> int:
        return len(self.ys)

    @property
    def n_cells(self) -> int:
        return self.n_x * self.n_y

    def area(self) -> np.ndarray:
        """足跡の画素数（int64，``[n_y, n_x]``）．マスクの外にはみ出す分も数える．"""
        return np.outer(self.yb - self.ya, self.xb - self.xa)


def make_grid(code: str, target: float, *, tile: int, mpp0: float, width: int, height: int, scale: float) -> Grid:
    side = tile_side_l0(tile, target, mpp0)
    xs, ys = grid_positions(width, side), grid_positions(height, side)
    xa, xb = footprint(xs, side, scale)
    ya, yb = footprint(ys, side, scale)
    return Grid(code, float(target), float(side), xs, ys, xa, xb, ya, yb)


# --------------------------------------------------------------------------- 画素数の数え上げ


def _column_counts(indicator: np.ndarray) -> np.ndarray:
    """指示配列（bool，2 次元）の列ごとの和．高さが 65535 以下なら uint16 で足す（速い）．"""
    if indicator.shape[0] <= 0xFFFF:
        return np.add.reduce(indicator.view(np.uint8), axis=0, dtype=np.uint16)
    return indicator.sum(axis=0, dtype=np.int32)


def grid_counts(
    read_rows: Callable[[int, int], np.ndarray],
    mask_w: int,
    mask_h: int,
    grids: Sequence[Grid],
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], int]:
    """各格子の各候補の足跡にある組織（値 1）とアーチファクト（値 2〜6）の画素数を数える．

    ``read_rows(y0, y1)`` はマスクの行 ``[y0, y1)``（``uint8``，形は ``(y1 - y0, mask_w)``）を返す．足跡の行の境目を集めて
    境目の間の行だけを 1 度ずつ読み，境目ごとの「そこまでの列和」（int32）を作る．足跡の高さの範囲の列和は境目の差で，
    候補ごとの数は列方向の累積和の差で得る．戻り値は ``({コード: (組織, アーチファクト)}, 読んだ行の最大値)``．
    組織・アーチファクトは ``uint32`` の ``[n_y, n_x]``．足跡のマスクの外にはみ出す分は数えない（背景として扱う）．
    """
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {
        g.code: (np.zeros((g.n_y, g.n_x), dtype=np.uint32), np.zeros((g.n_y, g.n_x), dtype=np.uint32)) for g in grids
    }
    live = [g for g in grids if g.n_cells > 0]
    if not live or mask_w <= 0 or mask_h <= 0:
        return out, 0

    ya_c = {g.code: np.clip(g.ya, 0, mask_h) for g in live}
    yb_c = {g.code: np.clip(g.yb, 0, mask_h) for g in live}
    bounds = np.unique(np.concatenate([a for a in ya_c.values()] + [b for b in yb_c.values()]))
    nb = len(bounds)
    p_tissue = np.zeros((nb, mask_w), dtype=np.int32)
    p_artifact = np.zeros((nb, mask_w), dtype=np.int32)
    vmax = 0
    for k in range(nb - 1):
        strip = read_rows(int(bounds[k]), int(bounds[k + 1]))
        vmax = max(vmax, int(strip.max()))
        p_tissue[k + 1] = p_tissue[k] + _column_counts(strip == geometry.TISSUE)
        art = (strip >= geometry.ARTIFACT_MIN) & (strip <= geometry.ARTIFACT_MAX)
        p_artifact[k + 1] = p_artifact[k] + _column_counts(art)

    cs = np.zeros(mask_w + 1, dtype=np.int64)
    for g in live:
        xa, xb = np.clip(g.xa, 0, mask_w), np.clip(g.xb, 0, mask_w)
        ka = np.searchsorted(bounds, ya_c[g.code])
        kb = np.searchsorted(bounds, yb_c[g.code])
        tissue, artifact = out[g.code]
        for j in range(g.n_y):
            for dst, p in ((tissue, p_tissue), (artifact, p_artifact)):
                np.cumsum(p[kb[j]] - p[ka[j]], out=cs[1:])
                dst[j] = cs[xb] - cs[xa]
    return out, vmax
