"""タイル化．スライドを OpenSlide で開き，plan が選んだ候補を 392 px の JPEG にして，スライドごとの一時 tar と Parquet に書く．

1 スライドを 1 プロセスが処理する（``tile_slide``）．流れ:

1. 開く（IDC の DICOM は，ディレクトリの中のどの ``.dcm`` を指しても全レベルが開く．GDC の SVS は ``.svs``）．
   レベル 0 の大きさがマニフェスト（SVS ヘッダ）と違えば ``dims_mismatch`` で除外する．
   色: OpenSlide 4.0.1 の DICOM は，JPEG 2000 で ``PhotometricInterpretation`` が ``YBR_ICT`` のスライド（Aperio の JPEG 2000 YCC）の成分を
   変換せずに RGB として返す（背景が (244, 127, 127) になる）．GDC の SVS（Aperio ドライバ）と画素を突き合わせて確かめた: 変換しないと
   平均で 59 階調ずれ，YCbCr → RGB に変換すると 0.4 階調に収まる．よって ``YBR_ICT`` のときは読んだ成分を YCbCr として RGB に直す．
   ``RGB`` の JPEG・JPEG 2000 は変換不要（SVS と一致）．変換の取り違えに備え，検査用の画像で色を確かめる: 正しい H&E の画像は R-G・G-B の
   相関が高い（0.85 以上）が，成分が YCbCr のままだと R-G が負（-0.87），二重に変換すると背景がマゼンタになる．これに当たる
   スライドは ``color_check_failed`` で除外する．
2. マスクの位置合わせの検査．患者 ID だけの名前で割り当てたマスクがあるので，全スライドで，画像から求めた組織と GrandQC の非背景（値 1〜6）を
   同じ格子で比べる．画像の組織は HSV の彩度の大津の二値化 + 小さな開閉（``sat``）．ただし彩度だけでは，ペンのインク（青・緑）が組織に入って
   しきい値も狂い，薄い染色は欠けるので，色相がピンク〜紫の画素だけで大津のしきい値を求めて絞った組織（``hue``）と，そのしきい値を半分にした
   組織（``loose``）でも比べ，IoU の大きい方を採る．それでも ``mask_iou_min`` 未満のときだけ，ペン（値 4）を除いたマスクでも比べる
   （インクの輪をマスクが一部だけペンとして覆っていることがある）．それでも未満なら ``mask_misaligned`` で除外し，並べた PNG を残す．
   位置がずれたマスクは，どの組み合わせでも IoU が低い．ただし，位置は合っているのにマスクが組織の一部しか覆っていない（検出の取りこぼし）と
   IoU は低くなる（実測: 平行移動を ±2500 px 探しても最良は 0 のまま）．そこで，マスクの非背景のうち画像の組織に載っている割合
   （``precision``）と，画像の組織のうちマスクが覆う割合（``recall``）も記録する．``tiling.mask_precision_min`` を設定すると，IoU が基準未満でも
   precision がそれ以上なら位置が合っているとして通す（既定は無効）．逆に，画像の組織の検出が脂肪や薄い染色を取りこぼすと，マスクが組織を覆っていても
   precision と IoU が低くなるが，画像の組織はほぼ全部がマスクに覆われる（recall が高い）．``tiling.align.recall_min`` を設定すると，recall がそれ以上で，
   precision が ``recall_precision_floor`` 以上，マスクの非背景が検査の範囲の ``recall_max_mask_frac`` 以下のものも通す（既定は無効）．
   この規則が確かめるのは，マスクが画像の組織を覆っていることだけ．大きくずれたマスクは画像の組織を覆わないので recall が低く，検査の範囲の大半を非背景にした
   マスクは precision の下限とマスクの割合の上限で外す．画像の組織が小さくマスクがそれより広いと，別のスライドのマスクや少しずれたマスクでも recall は高くなる．
   マスクが覆う範囲のうち画像の組織でない部分が，組織かガラスかは確かめない．通した規則（``align_rule``: iou・precision・recall）は印に記録する（``align_rule`` 関数）．
   マスクの非背景がほぼ無い（白紙に近い）スライドは ``mask_empty``．
   IoU はすべてのスライドで記録する．マスクとスライドの対応は ``pathssl.data.masks.geometry`` の倍率を使い，処理されなかった余白は比べない．
3. 倍率（目標 MPP）ごとに，選んだ候補を読む．レベルは ``mpp0 × 縮小率 <= 目標`` を満たす最も粗いもの（なければレベル 0）．
   ``read_region`` でレベル 0 の位置から ``ceil(side0 / 縮小率)`` px 四方を読み，RGBA を白に重ねて RGB にし，必要なら LANCZOS で 392 px に縮める
   （読んだ領域のうち候補の足跡の ``side0 / 縮小率`` px 四方だけを使う）．JPEG は品質 90，クロマ 4:2:0．
4. ``<out_dir>/<magcode>.tar`` と ``<out_dir>/tiles.parquet``（タイルごとの行．tar の中の位置つき）を書き，最後に ``state/slides/<slide_id>.json``
   に結果を書く．印があれば出力は完全．

タイルのキーは ``<slide_id>_<magcode>_<x>_<y>``（x，y はレベル 0 の左上．ドットを含まない）．
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image

from pathssl.data.core.files import atomic_path, atomic_write_parquet
from pathssl.data.core.layout import write_mark
from pathssl.data.core.memory import release_memory
from pathssl.data.shards import tario
from pathssl.data.tiles.align import AlignParams, check_alignment, color_problem, recall_shortfalls
from pathssl.data.tiles.qc import render_misaligned, save_qc
from pathssl.data.tiles.slide import (
    UNSUPPORTED_PHOTOMETRICS,
    YCC_PHOTOMETRICS,
    SlideHandle,
    choose_level,
    open_slide,
    photometric_of,
    read_size,
    to_rgb_on_white,
)

MIN_FAILED_TILES = 3  # 読めないタイルがこの数までなら，割合に依らず除外しない（候補が少ないスライドで 1 枚の失敗で除外しないように）

# 除外理由（タイル化の段階）
DIMS_MISMATCH = "dims_mismatch"
MASK_MISALIGNED = "mask_misaligned"
MASK_UNREADABLE = "mask_unreadable"
OPEN_FAILED = "open_failed"
TILE_FAILED = "tile_failed"
NO_PLAN = "no_plan"
TILE_CRASHED = "tile_crashed"
TILE_TIMEOUT = "tile_timeout"
MASK_EMPTY = "mask_empty"
UNSUPPORTED_COLOR = "unsupported_color"
COLOR_CHECK_FAILED = "color_check_failed"


def tile_key(slide_id: str, magcode: str, x: int, y: int) -> str:
    key = f"{slide_id}_{magcode}_{int(x)}_{int(y)}"
    if "." in key:
        raise ValueError(f"キーにドットは使えない: {key}")
    return key


def encode_jpeg(img: Image.Image, quality: int = 90, subsampling: str = "4:2:0") -> bytes:
    import io

    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality, subsampling=subsampling)
    return buf.getvalue()


@dataclass(frozen=True)
class TileParams:
    size: int = 392
    quality: int = 90
    subsampling: str = "4:2:0"
    level_slack: float = 1.0
    max_failed_frac: float = 0.02  # 読めなかったタイルがこの割合を超えたらスライドごと除外する


def render_tile(slide, x: int, y: int, side0: float, level: int, downsample: float, p: TileParams, *, ycc: bool = False) -> bytes:
    """候補 1 つを JPEG のバイト列にする．レベル ``level`` で ``read_size`` px 四方を読み，足跡の範囲だけを ``p.size`` px に縮める．"""
    w = read_size(side0, downsample)
    img = to_rgb_on_white(slide.read_region((int(x), int(y)), level, (w, w)), ycc=ycc)
    if w != p.size:
        foot = min(float(w), side0 / downsample)
        img = img.resize((p.size, p.size), Image.LANCZOS, box=(0.0, 0.0, foot, foot))
    return encode_jpeg(img, p.quality, p.subsampling)


# --------------------------------------------------------------------------- 1 スライド


RECALL_RECIPE_KEYS = ("recall_min", "recall_precision_floor", "recall_max_mask_frac")


def recipe_of(tile: TileParams, align: AlignParams) -> dict[str, Any]:
    """出力の中身を決める設定（タイル化と位置合わせ）．スライドの印・バッチの印・計画に記録して，途中から変わっていないことを確かめる．

    recall の規則（``recall_min``）が無効なら，その 3 項目は載せない（判定に効かないので，規則を足す前の設定と同じ recipe・同じ ``recipe_sha256`` になる）．
    """
    a = asdict(align)
    if align.recall_min is None:
        for key in RECALL_RECIPE_KEYS:
            a.pop(key)
    return json.loads(json.dumps({"tile": asdict(tile), "align": a}))  # JSON に書いて読み戻した値と等しくなる型（タプルはリスト）にする


def recipe_sha256(recipe: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(recipe, sort_keys=True).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class TileJob:
    slide_id: str
    slide_barcode: str
    batch: int
    slide_path: str
    width: int
    height: int
    mpp0: float
    mask_path: str
    mask_mpp: float
    mask_size: tuple[int, int] | None
    selected_path: str
    out_dir: str
    state_path: str
    qc_thumb: str
    qc_classes: str
    misaligned_png: str
    tile: TileParams
    align: AlignParams
    codes: tuple[tuple[str, float], ...]  # (倍率コード，目標 MPP)（設定の順）


class _Excluded(Exception):
    def __init__(self, reason: str, message: str = "") -> None:
        super().__init__(message or reason)
        self.reason = reason


class _Reader:
    """タイルを読む．``SlideHandle`` を持ち，失敗したら 1 度だけ再試行する（開き直しはハンドルが行う）．

    ``ycc``: 成分を YCbCr として RGB に直す必要があるか（``YBR_ICT`` の DICOM）．
    """

    def __init__(self, path: str, opener=None) -> None:
        self.path = path
        self.handle = SlideHandle(opener or (lambda: open_slide(path)))
        self.photometric = photometric_of(self.handle)
        self.ycc = self.photometric in YCC_PHOTOMETRICS

    @property
    def slide(self) -> SlideHandle:
        return self.handle

    def render(self, x: int, y: int, side0: float, level: int, ds: float, p: TileParams) -> bytes | None:
        for _ in range(2):
            try:
                return render_tile(self.handle, x, y, side0, level, ds, p, ycc=self.ycc)
            except Exception:  # noqa: BLE001
                continue
        return None

    def close(self) -> None:
        self.handle.close()


TILE_COLUMNS = (
    "key", "magcode", "target_mpp", "x", "y", "side0", "level", "level_mpp", "mpp0", "tissue_frac", "artifact_frac",
    "background_frac", "jpeg_bytes", "tar", "offset",
)


def _tile_rows(job: TileJob, rd: _Reader, sel: pd.DataFrame, res: dict[str, Any], out_dir: Path) -> list[dict[str, Any]]:
    """倍率ごとに選んだ候補を読んで JPEG にし，``<magcode>.tar`` に書く．戻り値はタイルごとの行．"""
    rows: list[dict[str, Any]] = []
    ds_list = list(rd.slide.level_downsamples)
    for code, target in job.codes:
        sub = sel[sel["magcode"] == code].sort_values(["y", "x"], kind="stable")
        n = len(sub)
        res["n_planned"][code] = n
        res["n_written"][code] = 0
        res["n_failed"][code] = 0
        res["bytes"][code] = 0
        if n == 0:
            continue
        level = choose_level(ds_list, job.mpp0, target, job.tile.level_slack)
        ds = float(ds_list[level])
        res["levels_used"][code] = level
        tar_name = f"{code}.tar"
        failed = 0
        with atomic_path(out_dir / tar_name) as tmp:
            with tario.TarWriter(tmp) as tw:
                for r in sub.itertuples(index=False):
                    data = rd.render(int(r.x), int(r.y), float(r.side0), level, ds, job.tile)
                    if data is None:
                        failed += 1
                        if failed > max(MIN_FAILED_TILES, job.tile.max_failed_frac * n):
                            raise _Excluded(TILE_FAILED, f"{code}: 読めないタイルが多すぎる（{failed}/{n}）")
                        continue
                    key = tile_key(job.slide_id, code, int(r.x), int(r.y))
                    off = tw.add(tario.member_name(key), data)
                    rows.append(
                        {
                            "key": key, "magcode": code, "target_mpp": float(target), "x": int(r.x), "y": int(r.y),
                            "side0": float(r.side0), "level": int(level), "level_mpp": float(job.mpp0 * ds), "mpp0": float(job.mpp0),
                            "tissue_frac": float(r.tissue_frac), "artifact_frac": float(r.artifact_frac),
                            "background_frac": float(r.background_frac), "jpeg_bytes": len(data), "tar": tar_name, "offset": int(off),
                        }
                    )
                    res["bytes"][code] += len(data)
                    res["n_written"][code] += 1
        res["n_failed"][code] = failed
    return rows


def _process(job: TileJob, res: dict[str, Any]) -> None:
    out_dir = Path(job.out_dir)
    shutil.rmtree(out_dir, ignore_errors=True)
    t = time.perf_counter()
    try:
        rd = _Reader(job.slide_path)
    except Exception as e:  # noqa: BLE001
        raise _Excluded(OPEN_FAILED, f"{type(e).__name__}: {e}") from e
    try:
        slide = rd.slide
        w0, h0 = slide.dimensions
        res["opened"] = {
            "width": int(w0),
            "height": int(h0),
            "levels": [[int(w), int(h), round(float(d), 5)] for (w, h), d in zip(slide.level_dimensions, slide.level_downsamples)],
        }
        res["seconds"]["open"] = round(time.perf_counter() - t, 3)
        if (w0, h0) != (job.width, job.height):
            raise _Excluded(DIMS_MISMATCH, f"開いたレベル 0 が {w0}x{h0}，マニフェストは {job.width}x{job.height}")
        res["color"] = {"photometric": rd.photometric, "ycc_converted": bool(rd.ycc)}
        if rd.photometric in UNSUPPORTED_PHOTOMETRICS:
            raise _Excluded(UNSUPPORTED_COLOR, f"PhotometricInterpretation {rd.photometric} は変換に対応していない")
        # マスクの位置合わせ
        t = time.perf_counter()
        Image.MAX_IMAGE_PIXELS = None  # 取得時に md5 を確かめたマスクだけを読む
        try:
            mask = Image.open(job.mask_path)
            if mask.mode != "L":
                raise ValueError(f"マスクが 8 bit グレースケールでない（{mask.mode}）")
            if job.mask_size is not None and tuple(mask.size) != tuple(job.mask_size):
                raise ValueError(f"マスクの大きさ {mask.size} がマニフェストの {tuple(job.mask_size)} と違う")
            mask.load()
        except Exception as e:  # noqa: BLE001
            raise _Excluded(MASK_UNREADABLE, f"{type(e).__name__}: {e}") from e
        try:
            align = check_alignment(slide, mask, mpp0=job.mpp0, mask_mpp=job.mask_mpp, params=job.align, ycc=rd.ycc)
        finally:
            mask.close()
            del mask
            release_memory()
        res["align"] = align.to_json()
        res["seconds"]["align"] = round(time.perf_counter() - t, 3)
        save_qc(align, job.qc_thumb, job.qc_classes)
        problem = color_problem(align, job.align)
        if problem:
            raise _Excluded(COLOR_CHECK_FAILED, f"{problem}（{rd.photometric or '-'}，変換 {'あり' if rd.ycc else 'なし'}）")
        if align.mask_frac < job.align.empty_mask_frac:
            render_misaligned(align, job.misaligned_png)
            raise _Excluded(MASK_EMPTY, f"マスクの非背景がほぼない（検査の範囲の {align.mask_frac:.2%}）．{align.summary()}")
        if not align.rule:
            render_misaligned(align, job.misaligned_png)
            why = f"IoU < {job.align.iou_min}"
            short = recall_shortfalls(job.align, precision=align.precision, recall=align.recall, mask_frac=align.mask_frac)
            if short:
                why += f"．recall の規則を満たさない（{'，'.join(short)}）"
            raise _Excluded(MASK_MISALIGNED, f"{align.summary()}．{why}")
        # タイル
        t = time.perf_counter()
        sel = pd.read_parquet(job.selected_path)
        out_dir.mkdir(parents=True, exist_ok=True)
        rows = _tile_rows(job, rd, sel, res, out_dir)
        df = pd.DataFrame(rows, columns=list(TILE_COLUMNS))
        atomic_write_parquet(df, out_dir / "tiles.parquet")
        res["seconds"]["tile"] = round(time.perf_counter() - t, 3)
    finally:
        rd.close()


def tile_slide(job: TileJob) -> dict[str, Any]:
    """1 枚のスライドを処理する（ワーカーで実行）．結果を ``state_path`` に書いて返す．

    例外は除外として記録する（``status = excluded``）．想定外の例外は ``tile_failed``．除外のときは一時出力を残さない．
    """
    t_all = time.perf_counter()
    res: dict[str, Any] = {
        "slide_id": job.slide_id,
        "slide_barcode": job.slide_barcode,
        "batch": job.batch,
        "status": "tiled",
        "reason": "",
        "error": "",
        "n_planned": {},
        "n_written": {},
        "n_failed": {},
        "bytes": {},
        "levels_used": {},
        "seconds": {},
    }
    res["recipe"] = recipe_of(job.tile, job.align)
    res["recipe_sha256"] = recipe_sha256(res["recipe"])
    try:
        _process(job, res)
    except _Excluded as e:
        res.update(status="excluded", reason=e.reason, error=str(e))
    except Exception as e:  # noqa: BLE001  想定外でも 1 枚の失敗で全体を止めない
        res.update(status="excluded", reason=TILE_FAILED, error=f"{type(e).__name__}: {e}")
    if res["status"] != "tiled":
        shutil.rmtree(job.out_dir, ignore_errors=True)
    res["n_tiles"] = int(sum(res["n_written"].values()))
    res["seconds"]["total"] = round(time.perf_counter() - t_all, 3)
    tile_s = res["seconds"].get("tile")
    res["tiles_per_s"] = round(res["n_tiles"] / tile_s, 2) if tile_s else None
    res["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    write_mark(job.state_path, res)
    release_memory()
    return res
