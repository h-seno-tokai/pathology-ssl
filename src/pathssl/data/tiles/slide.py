"""スライドの読み込み: レベルの選び方，OpenSlide のハンドル，読めない領域を許す読み出し，色の変換（YBR_ICT の DICOM）と RGBA の白への重ね合わせ．"""

from __future__ import annotations

import math
import os
from pathlib import Path

from PIL import Image

LEVEL_EPS = 1e-9  # MPP の比較の丸め誤差
READ_EPS = 1e-6  # ceil(side0 / 縮小率) の丸め誤差
# 検査用の画像を帯ごとに読むとき，1 帯（レベルの幅 × 行数）の画素数の上限．ピラミッドのない巨大なスライド（レベル 0 だけで数百億画素．幅が 20 万 px を超える）で，
# 幅の広い帯を丸ごと読んでメモリを使い切らないようにする（RGBA で 1 帯 約 256 MB まで）．普通のスライドの帯は，この上限に届かない
MAX_BAND_PIXELS = 64_000_000

# OpenSlide 4.0.1 の DICOM が成分を変換せずに返す PhotometricInterpretation（JPEG 2000 の ICT）と，対応していないもの
YCC_PHOTOMETRICS = frozenset({"YBR_ICT"})
UNSUPPORTED_PHOTOMETRICS = frozenset({"YBR_RCT"})


def choose_level(downsamples: list[float] | tuple[float, ...], mpp0: float, target: float, slack: float = 1.0) -> int:
    """``mpp0 × 縮小率 <= 目標 × slack`` を満たす最も粗いレベル（拡大しない）．なければレベル 0．

    ``slack`` が 1.0 より大きいと，目標よりわずかに粗いレベルも許す（読む量が減る代わりに，その割合だけ拡大する）．
    """
    limit = target * slack * (1 + LEVEL_EPS)
    best, best_ds = 0, -1.0
    found = False
    for i, ds in enumerate(downsamples):
        if mpp0 * ds <= limit and ds > best_ds:
            best, best_ds, found = i, float(ds), True
    return best if found else 0


def read_size(side0: float, downsample: float) -> int:
    """レベル ``downsample`` で読む一辺（px）．``ceil(side0 / downsample)``（浮動小数の誤差は丸める）．"""
    return max(1, math.ceil(side0 / downsample - READ_EPS))


def photometric_of(slide) -> str:
    """DICOM の ``PhotometricInterpretation``（DICOM でなければ空）．"""
    try:
        return str(slide.properties.get("dicom.PhotometricInterpretation", "") or "").strip().upper()
    except Exception:  # noqa: BLE001
        return ""


def ycc_to_rgb(rgb: Image.Image) -> Image.Image:
    """3 成分を (Y, Cb, Cr) として RGB に直す（JPEG 2000 の ICT の逆変換．係数は JFIF の YCbCr と同じ）．"""
    y, cb, cr = rgb.split()
    return Image.merge("YCbCr", (y, cb, cr)).convert("RGB")


def to_rgb_on_white(img: Image.Image, *, ycc: bool = False) -> Image.Image:
    """OpenSlide が返した画像を RGB にする．RGBA（ストレートアルファ）は白に重ねる．``ycc`` なら成分を YCbCr として RGB に直してから重ねる．"""
    alpha = None
    if img.mode == "RGBA":
        alpha = img.getchannel("A")
        if alpha.getextrema()[0] == 255:
            alpha = None  # 不透明
    rgb = img if img.mode == "RGB" else img.convert("RGB")
    if ycc:
        rgb = ycc_to_rgb(rgb)
    if alpha is None:
        return rgb
    bg = Image.new("RGB", rgb.size, (255, 255, 255))
    bg.paste(rgb, mask=alpha)
    return bg


def find_slide_path(directory: str | os.PathLike) -> Path | None:
    """スライドのディレクトリの中の，OpenSlide に渡すパス（DICOM は任意の ``.dcm``，なければ ``.svs``）．"""
    d = Path(directory)
    for pattern in ("*.dcm", "*.svs"):
        found = sorted(d.glob(pattern))
        if found:
            return found[0]
    return None


def open_slide(path: str | os.PathLike):
    import openslide

    return openslide.OpenSlide(os.fspath(path))


def pick_analysis_level(level_dimensions, min_side: int) -> int:
    """長辺が ``min_side`` 以上の最も粗いレベル．どれも届かなければ（小さなスライド）レベル 0．"""
    best, best_size = 0, None
    for i, (w, h) in enumerate(level_dimensions):
        size = max(w, h)
        if size >= min_side and (best_size is None or size <= best_size):
            best, best_size = i, size
    return best


class SlideHandle:
    """OpenSlide のハンドルの包み．読み出しに失敗したあとのハンドルは使えない（以後の読み出しも，``level_count`` などの属性の参照も
    すべて失敗する）ので，大きさ・レベル・プロパティは開いたときに控えておき，失敗したら次の読み出しの前に開き直す．
    ``opener`` は開く関数．
    """

    def __init__(self, opener) -> None:
        self._opener = opener
        self._broken = False
        self._open()

    def _open(self) -> None:
        self.slide = self._opener()
        s = self.slide
        self.dimensions = tuple(s.dimensions)
        self.level_count = int(s.level_count)
        self.level_dimensions = tuple(tuple(d) for d in s.level_dimensions)
        self.level_downsamples = tuple(float(d) for d in s.level_downsamples)
        self.properties = dict(s.properties)
        self._broken = False

    def reopen(self) -> None:
        try:
            self.slide.close()
        except Exception:  # noqa: BLE001
            pass
        self._open()

    def read_region(self, location, level, size):
        if self._broken:
            self.reopen()
        try:
            return self.slide.read_region(location, level, size)
        except Exception:
            self._broken = True
            raise

    def close(self) -> None:
        try:
            self.slide.close()
        except Exception:  # noqa: BLE001
            pass


def read_region_tolerant(slide, location: tuple[int, int], level: int, size: tuple[int, int], block: int = 256) -> tuple[Image.Image, int]:
    """領域を読む．失敗したら ``block`` px 四方ずつに分けて読み，読めなかった所は透明のまま（白に重なる）にする．戻り値は (画像，読めなかった数)．

    DICOM の JPEG 2000 には，端のタイルが JP2 のファイル形式（``0000000c 6a502020`` で始まる）で入っていて OpenSlide が復号できないものがある
    （右端・下端の部分的なタイル）．そのせいで検査用の全体の読み出しが丸ごと失敗しないようにする．
    """
    try:
        return slide.read_region(location, level, size), 0
    except Exception:  # noqa: BLE001
        pass
    ds = slide.level_downsamples[level]
    out = Image.new("RGBA", size, (0, 0, 0, 0))
    bad = 0
    for by in range(0, size[1], block):
        for bx in range(0, size[0], block):
            w, h = min(block, size[0] - bx), min(block, size[1] - by)
            try:
                piece = slide.read_region((int(round(location[0] + bx * ds)), int(round(location[1] + by * ds))), level, (w, h))
            except Exception:  # noqa: BLE001
                bad += 1
                continue
            out.paste(piece, (bx, by))
    return out, bad


def band_rows(level_width: int, f: int, max_pixels: int | None = None) -> int:
    """検査用の画像を帯ごとに読むときの 1 帯の高さ（レベルの行数）．``f`` の倍数で，基本は ``256 * f``．

    レベルの幅が広くて 1 帯が ``max_pixels``（既定は ``MAX_BAND_PIXELS``）を超えるなら，``f`` の倍数のまま減らす（最低 ``f``）．
    帯の境目はいつも ``f`` の倍数なので，縮めた結果は帯の高さに依らない（全体を縮めたものと同じ）．
    """
    limit = MAX_BAND_PIXELS if max_pixels is None else max_pixels
    rows = 256 * f
    if level_width * rows > limit:
        rows = max(f, (limit // max(level_width, 1)) // f * f)
    return rows


def read_overview(slide, level: int, max_side: int, *, ycc: bool = False) -> tuple[Image.Image, float, float, int]:
    """レベル ``level`` の全体を RGB で読む（長辺が ``max_side`` を超えるときは帯ごとに読んで整数倍に縮める）．

    戻り値は (画像，画像の 1 px に当たるレベル 0 の px（x，y），読めなかった領域の数）．読めなかった領域は白にする．
    """
    lw, lh = slide.level_dimensions[level]
    w0, h0 = slide.dimensions
    f = max(1, math.ceil(max(lw, lh) / max_side))
    if f == 1:
        raw, bad = read_region_tolerant(slide, (0, 0), level, (lw, lh))
        return to_rgb_on_white(raw, ycc=ycc), w0 / lw, h0 / lh, bad
    ds = slide.level_downsamples[level]
    out = Image.new("RGB", (-(-lw // f), -(-lh // f)), (255, 255, 255))
    band = band_rows(lw, f)
    bad = 0
    for y in range(0, lh, band):
        rows = min(band, lh - y)
        raw, n_bad = read_region_tolerant(slide, (0, int(round(y * ds))), level, (lw, rows))
        bad += n_bad
        out.paste(to_rgb_on_white(raw, ycc=ycc).reduce(f), (0, y // f))
    return out, w0 / lw * f, h0 / lh * f, bad
