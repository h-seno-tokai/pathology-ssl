"""マスクの位置合わせの検査: 画像から求めた組織と GrandQC の非背景の IoU・precision・recall を求め，位置が合っているとして通す規則と，色の取り違えの検査を当てはめる．"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from pathssl.data.masks import geometry
from pathssl.data.tiles.slide import pick_analysis_level, read_overview


# --------------------------------------------------------------------------- 位置合わせの検査


@dataclass(frozen=True)
class AlignParams:
    iou_min: float = 0.5
    min_side: int = 1000  # 検査に使うレベル: 長辺がこれ以上の最も粗いレベル
    max_side: int = 4096  # それでも大きいときは帯ごとに読んで縮める
    thumb_side: int = 800  # 報告用のサムネイルの長辺
    geometry: str = "patch_grid"
    max_bg_spread: int = 80  # 背景（明るい 10%）の色の成分の差がこれを超えたら色の異常として除外する（正常は 20 前後，色の取り違えは 100 超）
    precision_min: float | None = None  # IoU が基準未満でも，マスクの非背景の precision がこれ以上なら通す（None なら IoU だけで判定）
    min_mask_frac: float = 0.01  # precision で通すには，マスクの非背景が検査の範囲のこの割合以上であること
    empty_mask_frac: float = 0.001  # マスクの非背景がこの割合未満なら mask_empty
    variants: tuple[str, ...] = ("sat", "hue", "loose")  # IoU の判定に使う画像の組織の求め方（既定は 3 通りの最大．("sat",) なら彩度の大津の二値化だけ）
    pen_free: bool = True  # IoU が基準未満のとき，ペン（値 4）を除いたマスクでも比べる（False なら比べない．彩度だけの規則に合わせるとき）
    # recall の規則: IoU・precision が基準未満でも，画像の組織のほぼ全部をマスクが覆っていれば通す（組織の検出が脂肪や薄い染色を取りこぼして
    # precision・IoU が低くなるスライド）．recall_min が None なら無効．確かめるのはマスクが画像の組織を覆っていることだけで，覆う範囲のうち
    # 画像の組織でない部分が組織かガラスかは見ない．画像の組織が小さくマスクがそれより広いと，別のスライドのマスクでも recall は高くなる．
    # recall はマスクが検査の範囲の大半を非背景にしていても 1 に近くなるので，下の 2 つで，そのような（組織でないものを覆う）マスクを外す．
    recall_min: float | None = None
    recall_precision_floor: float = 0.03  # recall で通すには，マスクの非背景の precision がこれ以上であること
    recall_max_mask_frac: float = 0.80  # recall で通すには，マスクの非背景が検査の範囲のこの割合以下であること


@dataclass
class AlignResult:
    iou: float  # 判定に使う値（``variants`` の画像の組織 × マスクの 2 通りのうち最大．既定は 3 通り．ペンを除くマスクは，基準未満のときだけ）
    level: int
    grid: tuple[int, int]  # 検査の格子（画像の大きさ）
    valid: tuple[int, int]  # 比べた範囲（マスクが処理した領域に入る分）
    thr: int  # 彩度の大津のしきい値（全画素）
    img_frac: float
    mask_frac: float
    geometry: str
    exact: bool | None
    iou_sat: float = 0.0  # 彩度だけの組織 × 非背景のマスク（値 1〜6）
    iou_hue: float = 0.0  # 色相がピンク〜紫の画素で決めたしきい値で絞った組織 × 非背景
    iou_loose: float = 0.0  # 同・しきい値を半分にした組織 × 非背景
    iou_nopen: float | None = None  # ペン（値 4）を除いたマスクとの IoU の最大（基準未満のときだけ求める）
    variant: str = "sat"  # IoU が最大だった組み合わせ
    bad_blocks: int = 0  # 検査用の画像で読めなかった領域の数（白にした）
    precision: float = 0.0  # マスクの非背景のうち，画像の組織（sat か loose）に載っている割合
    recall: float = 0.0  # 画像の組織（IoU が最大だったもの）のうち，マスクが覆っている割合
    bg_spread: float = 0.0  # 背景の色の成分の差（無彩色なら小さい）
    corr_rg: float = 1.0  # 検査用の画像の R と G の相関（正しい H&E は 0.85 以上）
    corr_gb: float = 1.0
    rule: str = ""  # 位置が合っているとして通した規則（``ALIGN_RULES``）．どれにも当たらなければ空
    thumb: Image.Image | None = None
    classes: Image.Image | None = None
    img_tissue: np.ndarray | None = None
    mask_nonbg: np.ndarray | None = None

    def summary(self) -> str:
        nopen = "" if self.iou_nopen is None else f"，ペン除く {self.iou_nopen:.3f}"
        return (f"IoU {self.iou:.3f}（sat {self.iou_sat:.3f}，hue {self.iou_hue:.3f}，loose {self.iou_loose:.3f}{nopen}）"
                f"，precision {self.precision:.3f}，recall {self.recall:.3f}")

    def to_json(self) -> dict[str, Any]:
        return {
            "iou": round(float(self.iou), 4),
            "iou_sat": round(float(self.iou_sat), 4),
            "iou_hue": round(float(self.iou_hue), 4),
            "iou_loose": round(float(self.iou_loose), 4),
            "iou_nopen": None if self.iou_nopen is None else round(float(self.iou_nopen), 4),
            "variant": self.variant,
            "precision": round(float(self.precision), 4),
            "recall": round(float(self.recall), 4),
            "bad_blocks": int(self.bad_blocks),
            "bg_spread": round(float(self.bg_spread), 1),
            "corr_rg": round(float(self.corr_rg), 3),
            "corr_gb": round(float(self.corr_gb), 3),
            "level": int(self.level),
            "grid": list(self.grid),
            "valid": list(self.valid),
            "otsu": int(self.thr),
            "img_frac": round(float(self.img_frac), 4),
            "mask_frac": round(float(self.mask_frac), 4),
            "rule": self.rule,
            "geometry": self.geometry,
            "exact": self.exact,
        }


ALIGN_PARAM_NAMES = frozenset(f.name for f in fields(AlignParams))

# 位置が合っているとして通した規則．判定は上から順に当てはめ，最初に当たったものを記録する
RULE_IOU = "iou"
RULE_PRECISION = "precision"
RULE_RECALL = "recall"
ALIGN_RULES = (RULE_IOU, RULE_PRECISION, RULE_RECALL)


def align_rule(params: AlignParams, *, iou: float, precision: float, recall: float, mask_frac: float) -> str:
    """マスクの位置が合っているとして通す規則．どれにも当たらなければ空文字（``mask_misaligned``）．

    - ``iou``: IoU が ``iou_min`` 以上．
    - ``precision``: ``precision_min`` があり，precision がそれ以上で，マスクの非背景が検査の範囲の ``min_mask_frac`` 以上．
    - ``recall``: ``recall_min`` があり，recall がそれ以上で，precision が ``recall_precision_floor`` 以上，
      マスクの非背景が検査の範囲の ``recall_max_mask_frac`` 以下．

    ``recall_min`` が None なら，``iou`` と ``precision`` だけで判定する（recall の規則を足す前と同じ）．
    """
    if iou >= params.iou_min:
        return RULE_IOU
    if params.precision_min is not None and precision >= params.precision_min and mask_frac >= params.min_mask_frac:
        return RULE_PRECISION
    if (
        params.recall_min is not None
        and recall >= params.recall_min
        and precision >= params.recall_precision_floor
        and mask_frac <= params.recall_max_mask_frac
    ):
        return RULE_RECALL
    return ""


def recall_shortfalls(params: AlignParams, *, precision: float, recall: float, mask_frac: float) -> list[str]:
    """recall の規則が有効なとき，満たしていない条件（除外の理由に添える）．無効なら空．"""
    if params.recall_min is None:
        return []
    out = []
    if recall < params.recall_min:
        out.append(f"recall {recall:.3f} < {params.recall_min}")
    if precision < params.recall_precision_floor:
        out.append(f"precision {precision:.3f} < {params.recall_precision_floor}")
    if mask_frac > params.recall_max_mask_frac:
        out.append(f"マスクの非背景 {mask_frac:.3f} > {params.recall_max_mask_frac}")
    return out


def align_params_of_recipe(align: dict[str, Any]) -> AlignParams | None:
    """印の recipe の ``align``（``recipe_of`` が記録した辞書）から ``AlignParams`` を作る．

    recall の規則の 3 項目がない recipe（規則を足す前，または規則が無効のとき）は，規則が無効の設定になる．読めなければ None．
    """
    kw = {k: v for k, v in align.items() if k in ALIGN_PARAM_NAMES}
    try:
        if "variants" in kw:
            kw["variants"] = tuple(kw["variants"])
        return AlignParams(**kw)
    except (TypeError, ValueError):
        return None


def mark_align_rule(mark: dict[str, Any]) -> str:
    """スライドの印（``tile_slide`` の結果）が示す，位置合わせを通した規則．タイル化したスライドだけ（それ以外は空）．

    印の ``align.rule`` があればそれ．規則を記録する前に処理した印は，印の recipe の設定と指標（IoU・precision・recall・マスクの割合）に
    ``align_rule`` を当てはめて求める（そのとき通した規則と同じになる）．recipe か指標がなく求められなければ空．
    """
    if mark.get("status") != "tiled":
        return ""
    a = mark.get("align") or {}
    if a.get("rule"):
        return str(a["rule"])
    recipe_align = (mark.get("recipe") or {}).get("align")
    params = align_params_of_recipe(recipe_align) if isinstance(recipe_align, dict) else None
    keys = ("iou", "precision", "recall", "mask_frac")
    if params is None or any(a.get(k) is None for k in keys):
        return ""
    try:
        return align_rule(params, **{k: float(a[k]) for k in keys})
    except (TypeError, ValueError):
        return ""


PEN = 4  # GrandQC の値: 4 pen marking
NON_BACKGROUND_LUT = [255 if geometry.TISSUE <= v <= geometry.ARTIFACT_MAX else 0 for v in range(256)]
NO_PEN_LUT = [255 if (geometry.TISSUE <= v <= geometry.ARTIFACT_MAX and v != PEN) else 0 for v in range(256)]


def otsu_threshold(hist: np.ndarray) -> int:
    """256 階調のヒストグラムから大津のしきい値（クラス 0 は ``<= t``）を求める．"""
    hist = np.asarray(hist, dtype=np.float64)
    total = hist.sum()
    if total <= 0:
        return 0
    p = hist / total
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(len(p)))
    denom = omega * (1.0 - omega)
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b = np.where(denom > 0, (mu[-1] * omega - mu) ** 2 / denom, 0.0)
    return int(np.argmax(sigma_b))


# H&E のピンク〜紫の色相（度）．青（約 210〜240°）・緑のインクを外す．ヘマトキシリンの濃い核は 250° 付近
HUE_FROM, HUE_TO = 245.0, 30.0
LOW_SATURATION = 25  # 背景（白）の彩度．色相は意味を持たないので，しきい値を決める画素に含める


def _clean(binary: np.ndarray) -> np.ndarray:
    """3×3 の開（点の除去）と閉（穴埋め）を 1 回ずつかける．"""
    m = Image.fromarray((binary * 255).astype(np.uint8), "L")
    m = m.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
    m = m.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
    return np.asarray(m) > 127


def tissue_variants(img: Image.Image) -> tuple[dict[str, np.ndarray], int]:
    """画像から求めた組織の bool 配列 3 通りと，彩度の大津のしきい値（全画素）．いずれも 3×3 の開閉をかける．

    ``sat``: 彩度（HSV の S）を大津の二値化．``hue``: 色相がピンク〜紫の画素に絞り，しきい値も（ピンク〜紫か背景の画素だけで）決め直す
    （インクがしきい値を押し上げて薄い組織が欠けるのを避ける）．``loose``: ``hue`` のしきい値を半分にしたもの（薄い染色）．
    """
    hsv = np.asarray(img.convert("HSV"))
    sat = hsv[..., 1]
    thr = otsu_threshold(np.bincount(sat.ravel(), minlength=256))
    hue = hsv[..., 0].astype(np.float32) * (360.0 / 256.0)
    pink = (hue >= HUE_FROM) | (hue <= HUE_TO)
    thr_pink = otsu_threshold(np.bincount(sat[pink | (sat <= LOW_SATURATION)].ravel(), minlength=256))
    return {
        "sat": _clean(sat > thr),
        "hue": _clean((sat > thr_pink) & pink),
        "loose": _clean((sat > thr_pink * 0.5) & pink),
    }, thr


def channel_correlations(img: Image.Image, step: int = 7) -> tuple[float, float]:
    """画素の R-G と G-B の相関（間引いて求める）．画像全体が一様（白紙など）なら相関は決まらないので 1.0（問題なしとする）．

    一部の成分だけが一定なら，変換で飽和した異常な画像なので 0.0 を返す．
    """
    a = np.asarray(img).reshape(-1, 3)[::step].astype(np.float64)
    if len(a) < 16:
        return 1.0, 1.0
    flat = a.std(axis=0) < 1e-6
    if flat.all():
        return 1.0, 1.0
    if flat.any():
        return 0.0, 0.0
    c = np.corrcoef(a.T)
    return float(c[0, 1]), float(c[1, 2])


def color_problem(res: AlignResult, params: AlignParams) -> str:
    """色の取り違え（YCbCr のまま，二重の変換）の疑い．問題なければ空．

    R-G か G-B の相関が 0.3 未満（正しい画像は 0.85 以上，成分が YCbCr のままだと R-G が -0.87），または背景が無彩色でなく（成分の差が
    ``max_bg_spread`` 超）かつ相関が 0.8 未満（青いインクがあるスライドを二重に変換すると相関は 0.5 台）．
    """
    low = min(res.corr_rg, res.corr_gb)
    if low < 0.3 or (res.bg_spread > params.max_bg_spread and low < 0.8):
        return f"色が不自然（R-G 相関 {res.corr_rg:.2f}，G-B 相関 {res.corr_gb:.2f}，背景の成分の差 {res.bg_spread:.0f}）"
    return ""


def background_spread(img: Image.Image) -> float:
    """明るい 10% の画素（背景）の色の中央値の成分の差（最大 − 最小）．無彩色の背景なら小さい．"""
    arr = np.asarray(img)
    gray = arr.mean(axis=2)
    cut = np.percentile(gray, 90)
    pix = arr[gray >= cut]
    if not len(pix):
        return 0.0
    med = np.median(pix, axis=0)
    return float(med.max() - med.min())


def _valid_cells(geom: geometry.MaskGeometry, grid: tuple[int, int], sx: float, sy: float) -> tuple[int, int]:
    """マスクが処理した領域に完全に入る検査の格子の列数・行数．"""
    vu = int(geom.valid_w / geom.scale / sx)
    vv = int(geom.valid_h / geom.scale / sy)
    return max(0, min(grid[0], vu)), max(0, min(grid[1], vv))


def mask_non_background(
    mask: Image.Image, geom: geometry.MaskGeometry, valid: tuple[int, int], sx: float, sy: float, lut: list[int] | None = None
) -> np.ndarray:
    """検査の格子（処理済みの領域の ``valid``）に，マスクの非背景（既定は値 1〜6）の割合を箱平均で写して 0.5 以上を真とする．"""
    vu, vv = valid
    if vu < 1 or vv < 1:
        return np.zeros((max(vv, 0), max(vu, 0)), dtype=bool)
    mw, mh = mask.size
    box = (0.0, 0.0, min(vu * sx * geom.scale, float(mw)), min(vv * sy * geom.scale, float(mh)))
    small = mask.point(lut or NON_BACKGROUND_LUT).resize((vu, vv), Image.BOX, box=box)
    return np.asarray(small) >= 128


def class_map(mask: Image.Image, geom: geometry.MaskGeometry, size: tuple[int, int], sx: float, sy: float) -> Image.Image:
    """サムネイルと同じ格子に写したマスクの値（最近傍）．処理されなかった余白は 0．"""
    tw, th = size
    canvas = Image.new("L", (tw, th), 0)
    vu, vv = _valid_cells(geom, size, sx, sy)
    if vu >= 1 and vv >= 1:
        mw, mh = mask.size
        box = (0.0, 0.0, min(vu * sx * geom.scale, float(mw)), min(vv * sy * geom.scale, float(mh)))
        canvas.paste(mask.resize((vu, vv), Image.NEAREST, box=box), (0, 0))
    return canvas


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = int(np.logical_or(a, b).sum())
    return int(np.logical_and(a, b).sum()) / union if union else 0.0


def check_alignment(slide, mask: Image.Image, *, mpp0: float, mask_mpp: float, params: AlignParams, ycc: bool = False) -> AlignResult:
    """画像から求めた組織とマスクの非背景の IoU を求める．サムネイルとマスクの値の格子も返す（報告用）．"""
    w0, h0 = slide.dimensions
    geom = geometry.mask_geometry(w0, h0, mpp0, mask_mpp, actual_size=mask.size, mode=params.geometry)
    level = pick_analysis_level(slide.level_dimensions, params.min_side)
    img, sx, sy, bad_blocks = read_overview(slide, level, params.max_side, ycc=ycc)
    variants, thr = tissue_variants(img)
    valid = _valid_cells(geom, img.size, sx, sy)
    vu, vv = valid
    nonbg = mask_non_background(mask, geom, valid, sx, sy)
    ious = {name: _iou(t[:vv, :vu], nonbg) for name, t in variants.items()}  # 3 通りすべて求めて記録する（判定に使うのは ``params.variants``）
    used = {name: v for name, v in ious.items() if name in params.variants}
    best = max(used, key=used.__getitem__)
    iou, mask_grid = ious[best], nonbg
    iou_nopen = None
    if iou < params.iou_min and params.pen_free:  # ペンを除いたマスクでも比べる（インクの輪をマスクが一部だけペンとして覆っている）
        nopen = mask_non_background(mask, geom, valid, sx, sy, NO_PEN_LUT)
        ious_np = {name: _iou(t[:vv, :vu], nopen) for name, t in variants.items() if name in params.variants}
        best_np = max(ious_np, key=ious_np.__getitem__)
        iou_nopen = ious_np[best_np]
        if iou_nopen > iou:
            iou, best, mask_grid = iou_nopen, f"{best_np}/nopen", nopen
    tissue = variants[best.split("/")[0]]
    a = tissue[:vv, :vu]
    evidence = variants["sat"][:vv, :vu] | variants["loose"][:vv, :vu]
    n_mask = int(mask_grid.sum())
    precision = float(np.logical_and(evidence, mask_grid).sum()) / n_mask if n_mask else 0.0
    recall = float(np.logical_and(a, mask_grid).sum()) / int(a.sum()) if int(a.sum()) else 0.0
    mask_frac = float(mask_grid.mean()) if mask_grid.size else 0.0
    corr = channel_correlations(img)
    thumb = img.copy()
    thumb.thumbnail((params.thumb_side, params.thumb_side), Image.LANCZOS)
    tsx, tsy = w0 / thumb.size[0], h0 / thumb.size[1]
    classes = class_map(mask, geom, thumb.size, tsx, tsy)
    return AlignResult(
        iou=iou,
        level=level,
        grid=img.size,
        valid=valid,
        thr=thr,
        img_frac=float(a.mean()) if a.size else 0.0,
        mask_frac=mask_frac,
        geometry=geom.mode,
        exact=geom.exact,
        iou_sat=ious["sat"],
        iou_hue=ious["hue"],
        iou_loose=ious["loose"],
        iou_nopen=iou_nopen,
        variant=best,
        precision=precision,
        recall=recall,
        bad_blocks=bad_blocks,
        bg_spread=background_spread(img),
        corr_rg=corr[0],
        corr_gb=corr[1],
        rule=align_rule(params, iou=iou, precision=precision, recall=recall, mask_frac=mask_frac),
        thumb=thumb,
        classes=classes,
        img_tissue=tissue,
        mask_nonbg=mask_grid,
    )
