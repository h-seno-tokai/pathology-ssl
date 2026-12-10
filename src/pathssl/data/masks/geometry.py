"""GrandQC マスクの座標: マスクの画素とスライドのレベル 0 の画素の対応．

マスクは 512 × 512 px のパッチごとに作られている．1 パッチはレベル 0 の ``p × p`` px に当たり，

    p = int(mask_mpp / mpp0 * 512)        （切り捨て）

である．左上から ``n = W0 // p``（高さも同様）個の完全なパッチを並べ，右と下に残るレベル 0 の端数
（``p`` px 未満）は処理されず，値 0 の余白（``int(端数 * mpp0 / mask_mpp)`` px）になる．よってマスクの大きさは

    W_m = n * 512 + int((W0 - n * p) * mpp0 / mask_mpp)

で，確かめた TCGA の診断スライドのすべて（マスクの MPP は 1.5 か 1.0 µm/px）で 1 px の狂いもなく一致する．
このとき，処理済みの領域でのレベル 0 → マスクの倍率は ``mpp0 / mask_mpp`` ではなく ``512 / p``
（``p`` の切り捨てのぶん，最大 0.1% ほど大きい）で，右端・下端ではレベル 0 で数十〜百 px のずれになる．
実際のスライド画像との重ね合わせでも，この倍率のとき一致度が最大になる．

- ``mask_geometry``: スライドとマスクの大きさ・MPP から，倍率・処理済みの領域・式から求めたマスクの大きさを返す．
- 式が合わない（マスクの大きさが予想と違う）ときは，名目の倍率 ``mpp0 / mask_mpp`` に戻す．
"""

from __future__ import annotations

from dataclasses import dataclass

MODEL_PATCH = 512  # マスクを作るパッチの一辺（マスクの px）

# マスクの値
BACKGROUND_PAD = 0  # 処理されなかった余白
TISSUE = 1
ARTIFACT_MIN, ARTIFACT_MAX = 2, 6  # 2 fold，3 dark spot・foreign object，4 pen marking，5 edge・air bubble，6 out of focus
BACKGROUND = 7

GEOMETRIES = ("patch_grid", "nominal")


def patch_size_l0(mpp0: float, mask_mpp: float) -> int:
    """マスクの 1 パッチ（512 px）に当たるレベル 0 の一辺（px，切り捨て）．"""
    if not (mpp0 > 0 and mask_mpp > 0):
        raise ValueError(f"MPP は正の数: mpp0={mpp0}, mask_mpp={mask_mpp}")
    p = int(mask_mpp / mpp0 * MODEL_PATCH)
    if p < 1:
        raise ValueError(f"マスクの MPP が小さすぎる: mpp0={mpp0}, mask_mpp={mask_mpp}")
    return p


def canvas_size(extent_l0: int, mpp0: float, mask_mpp: float) -> int:
    """レベル 0 の一辺 ``extent_l0``（px）に対するマスクの一辺（px）の予想値（完全なパッチ + 0 の余白）．"""
    p = patch_size_l0(mpp0, mask_mpp)
    n = extent_l0 // p
    return n * MODEL_PATCH + int((extent_l0 - n * p) * mpp0 / mask_mpp)


def n_patches(extent_l0: int, mpp0: float, mask_mpp: float) -> int:
    """処理された完全なパッチの数（一辺）．"""
    return extent_l0 // patch_size_l0(mpp0, mask_mpp)


@dataclass(frozen=True)
class MaskGeometry:
    """マスクの座標の決め方．マスクの座標 = レベル 0 の座標 × ``scale``（x，y 共通）．

    ``mode``: 実際に使う倍率の種類．``patch_grid``（``512 / p``）か ``nominal``（``mpp0 / mask_mpp``）．
    ``exact``: 実際のマスクの大きさが式の予想と一致した（マスクの大きさが分からないときは None）．
    ``valid_w`` ``valid_h``: 処理済みの領域（マスクの px）．これより右・下は値 0 の余白（``nominal`` のときは不明なのでマスクの大きさ）．
    ``canvas_w`` ``canvas_h``: 式から求めたマスクの大きさ．
    """

    mode: str
    scale: float
    patch_l0: int
    valid_w: int
    valid_h: int
    canvas_w: int
    canvas_h: int
    exact: bool | None

    def to_mask(self, x_l0: float) -> float:
        return x_l0 * self.scale

    def to_level0(self, x_mask: float) -> float:
        return x_mask / self.scale


def mask_geometry(
    width: int,
    height: int,
    mpp0: float,
    mask_mpp: float,
    *,
    actual_size: tuple[int, int] | None = None,
    mode: str = "patch_grid",
) -> MaskGeometry:
    """レベル 0 の大きさ ``(width, height)``，MPP，マスクの MPP から，マスクの座標の決め方を求める．

    ``mode="patch_grid"`` は倍率 ``512 / p``．ただし ``actual_size``（マスクの実際の大きさ）が分かっていて
    式の予想と違うときは信用せず ``nominal``（``mpp0 / mask_mpp``）に戻す．``mode="nominal"`` は常に後者．
    """
    if mode not in GEOMETRIES:
        raise ValueError(f"mode は {GEOMETRIES} のどれか: {mode!r}")
    p = patch_size_l0(mpp0, mask_mpp)
    cw, ch = canvas_size(width, mpp0, mask_mpp), canvas_size(height, mpp0, mask_mpp)
    exact = None if actual_size is None else (int(actual_size[0]), int(actual_size[1])) == (cw, ch)
    nw, nh = width // p, height // p
    if mode == "patch_grid" and exact is not False:
        return MaskGeometry("patch_grid", MODEL_PATCH / p, p, nw * MODEL_PATCH, nh * MODEL_PATCH, cw, ch, exact)
    vw, vh = (actual_size if actual_size is not None else (cw, ch))
    return MaskGeometry("nominal", mpp0 / mask_mpp, p, int(vw), int(vh), cw, ch, exact)
